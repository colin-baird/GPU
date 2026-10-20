#!/usr/bin/env python3
"""End-to-end GPT-2 completion on the simulator: text in, text out.

    python3 tools/gpt2_generate.py --text "The capital of France is" --steps 8

Chains the three pieces that already exist:

    1. tools/gpt2_model.py's BPE tokenizer      text -> int32 token ids
    2. gpt2_generate_cc_bench (the simulator)   ids  -> generated ids + cycles
    3. the same tokenizer, in reverse           ids  -> the completion text

The simulator run is the real thing: full GPT-2 124M prefill of the prompt
through the tensor-core kernels, then greedy KV-cached decode steps, all in
the cycle-accurate performance model.  Expect minutes of wall clock per token
(~43.8M simulated cycles for the prefill, ~10.1M per decode token at 8 warps);
`--steps` is what you tune.

LIMITS (budgets, not kernel shapes -- the decode side's T is runtime):
    prompt      1..1024 tokens       (the wpe position-embedding extent), and the
                                     prefill scratch map must fit 512 MiB
    prompt+gen  the KV cache + score/P scratch must fit above the pinned cache
                base; the bench fails loudly with the numbers if not
A prompt of 64 or fewer tokens is padded to the fused attention tile's 64 rows;
a longer one prefills at its exact length on the decomposed attention arm.

--verify additionally runs `gpt2_model.py gen-ref` — the fixed-point
reference model's free-running greedy trace for the SAME prompt, computed
from the committed artifacts — and requires the simulator's ids to match it
exactly.
That is the standing gate on the short-prompt (pad-to-64) path, which has no
committed golden of its own.  --verify-logits strengthens it to EVERY step's raw
int32 logits row (gen-ref --logits-trace-out vs the bench's --ref-logits-trace),
which is what the long free-running gate (prompt 200 + 100 steps) runs.

Exit codes: 0 ok, 1 error, 4 verify mismatch, 77 skip (no weights / no bench).
"""

import argparse
import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile

EXIT_OK, EXIT_ERROR, EXIT_MISMATCH, EXIT_SKIP = 0, 1, 4, 77

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_MODEL_PY = os.path.join(_ROOT, 'tools', 'gpt2_model.py')


def _run(cmd, **kw):
    return subprocess.run(cmd, capture_output=True, text=True, **kw)


def _model_py(args):
    """Run a gpt2_model.py subcommand, returning its stdout (or exiting)."""
    r = _run([sys.executable, _MODEL_PY] + args)
    if r.returncode != 0:
        sys.stderr.write(r.stdout + r.stderr)
        sys.exit(EXIT_ERROR)
    return r.stdout


def _ids_line(stdout, prefix):
    """Parse a `<prefix> <n>: id id id` line emitted by gpt2_model.py."""
    for line in stdout.splitlines():
        if line.startswith(prefix):
            body = line.split(':', 1)[1].strip()
            return [int(x) for x in body.split()] if body else []
    raise RuntimeError(f"no {prefix!r} line in:\n{stdout}")


def _find_bench(build_dir):
    cand = os.path.join(build_dir, 'tests', 'gpt2_decode_cc', 'gpt2_generate_cc_bench')
    return cand if os.path.isfile(cand) and os.access(cand, os.X_OK) else None


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument('--text', help='the prompt')
    src.add_argument('--text-file', help='file holding the prompt')
    ap.add_argument('--steps', type=int, default=8,
                    help='tokens to generate, including the prefill argmax (default 8)')
    ap.add_argument('--build-dir', default=os.path.join(_ROOT, 'build'))
    ap.add_argument('--model-dir', default=os.path.join(_ROOT, 'models', 'gpt2'))
    ap.add_argument('--num-warps', type=int, default=8)
    ap.add_argument('--num-sms', type=int, default=1,
                    help='SMs the simulated machine runs the chain on (1-8)')
    ap.add_argument('--bench-arg', action='append', default=[],
                    help='extra argument forwarded to the bench (repeatable), '
                         'e.g. --bench-arg=--no-place-weights')
    ap.add_argument('--memory-backend', default='fixed',
                    choices=('fixed', 'dramsim3', 'hbm_f2'))
    ap.add_argument('--prompt-len', type=int, default=0,
                    help='truncate the tokenized prompt to its first L ids '
                         '(0 = the whole prompt); the reference sees the same ids')
    ap.add_argument('--pad-id', type=int, default=50256,
                    help='id used to pad a prompt of <= 64 tokens out to the '
                         'fused-attention prefill tile')
    ap.add_argument('--verify', action='store_true',
                    help="require the ids to match gpt2_model.py's fixed-point trace")
    ap.add_argument('--verify-logits', action='store_true',
                    help='also require every step\'s raw int32 logits row to match '
                         '(implies --verify)')
    ap.add_argument('--refresh-ref', action='store_true',
                    help='ignore any cached gen-ref output and regenerate it '
                         '(the cache lives in <model-dir>/artifacts/gen_ref_cache, '
                         'keyed on the exact prompt ids and step count)')
    ap.add_argument('--json', action='store_true',
                    help='emit one JSON object (ids, text, cycles) instead of a report')
    args = ap.parse_args()

    bench = _find_bench(args.build_dir)
    if bench is None:
        print(f"SKIP: gpt2_generate_cc_bench not built under {args.build_dir} "
              f"(cmake --build build --target gpt2_generate_cc_bench)")
        return EXIT_SKIP
    if not os.path.isfile(os.path.join(args.model_dir, 'artifacts', 'gpt2_artifacts.bin')):
        print(f"SKIP: no GPT-2 artifacts under {args.model_dir}/artifacts "
              f"(tools/gpt2_model.py emit {args.model_dir})")
        return EXIT_SKIP
    try:
        import numpy  # noqa: F401  (gpt2_model.py needs it for the tokenizer/ref)
    except ImportError:
        print("SKIP: numpy is required by tools/gpt2_model.py")
        return EXIT_SKIP

    if args.verify_logits:
        args.verify = True
    text_args = ['--text', args.text] if args.text else ['--text-file', args.text_file]
    tmp = tempfile.mkdtemp(prefix='gpt2_generate_')
    try:
        ids_bin = os.path.join(tmp, 'prompt_ids.bin')
        # --max-len is the tokenizer subcommand's own guard rail; the LENGTH policy
        # lives in the bench (context extent + map budget), so lift it here and let
        # --prompt-len / the bench do the bounding.
        enc = _model_py(['prompt', args.model_dir] + text_args +
                        ['--out', ids_bin, '--max-len', '100000'])
        prompt_ids = _ids_line(enc, 'tokens')
        # --prompt-len truncates BOTH sides from the same file, so the reference is
        # computed for exactly the ids the simulator reads.
        if args.prompt_len:
            if args.prompt_len > len(prompt_ids):
                sys.stderr.write(f"--prompt-len {args.prompt_len} exceeds the "
                                 f"{len(prompt_ids)} tokenized ids\n")
                return EXIT_ERROR
            prompt_ids = prompt_ids[:args.prompt_len]
            with open(ids_bin, 'wb') as f:
                f.write(struct.pack(f'<{len(prompt_ids)}i', *prompt_ids))

        # The reference runs FIRST when logits are gated: the bench needs the trace
        # file as an input, and a bad reference should fail in seconds rather than
        # after the (minutes-to-hours) simulated run.
        #
        # gen-ref re-forwards the whole sequence in numpy once per step (~77 min at
        # prompt 200 / 100 steps), but its output is a pure function of (prompt ids,
        # steps), so it is CACHED under <model-dir>/artifacts/gen_ref_cache keyed on
        # exactly that pair. --refresh-ref forces regeneration.
        ref_ids, ref_ids_bin, trace_bin = None, None, None
        if args.verify:
            import hashlib
            with open(ids_bin, 'rb') as f:
                ids_bytes = f.read()
            key = (f"{hashlib.sha256(ids_bytes).hexdigest()[:16]}"
                   f"_s{args.steps}")
            cache_dir = os.path.join(args.model_dir, 'artifacts', 'gen_ref_cache')
            c_ids = os.path.join(cache_dir, f'{key}.ids.bin')
            c_trace = os.path.join(cache_dir, f'{key}.trace.bin')
            hit = (not args.refresh_ref and os.path.exists(c_ids)
                   and (not args.verify_logits or os.path.exists(c_trace)))
            if hit:
                with open(c_ids, 'rb') as f:
                    d = f.read()
                ref_ids = list(struct.unpack(f'<{len(d) // 4}i', d))
                if args.verify_logits:
                    ref_ids_bin, trace_bin = c_ids, c_trace
                if not args.json:
                    print(f"reference: cache hit ({key})", flush=True)
            else:
                ref_args = ['gen-ref', args.model_dir, '--ids-file', ids_bin,
                            '--steps', str(args.steps),
                            '--artifacts-dir',
                            os.path.join(args.model_dir, 'artifacts')]
                if args.verify_logits:
                    trace_bin = os.path.join(tmp, 'ref_logits_trace.bin')
                    ref_args += ['--logits-trace-out', trace_bin]
                ref = _model_py(ref_args)
                ref_ids = _ids_line(ref, 'generated')
                if args.verify_logits:
                    ref_ids_bin = os.path.join(tmp, 'ref_ids.bin')
                    with open(ref_ids_bin, 'wb') as f:
                        f.write(struct.pack(f'<{len(ref_ids)}i', *ref_ids))
                os.makedirs(cache_dir, exist_ok=True)
                with open(c_ids + '.part', 'wb') as f:
                    f.write(struct.pack(f'<{len(ref_ids)}i', *ref_ids))
                os.replace(c_ids + '.part', c_ids)
                if args.verify_logits:
                    shutil.copyfile(trace_bin, c_trace + '.part')
                    os.replace(c_trace + '.part', c_trace)

        cmd = [bench, f'--prompt-file={ids_bin}', f'--steps={args.steps}',
               f'--pad-id={args.pad_id}', f'--num-warps={args.num_warps}',
               f'--num-sms={args.num_sms}',
               *args.bench_arg,
               f'--memory-backend={args.memory_backend}',
               f'--artifacts-dir={os.path.join(args.model_dir, "artifacts")}', '--json']
        if trace_bin:
            cmd += [f'--ref-ids-file={ref_ids_bin}', f'--ref-logits-trace={trace_bin}']
        if not args.json:
            print(f"prompt: {len(prompt_ids)} tokens -> simulating "
                  f"{args.steps} generated token(s) at {args.num_sms} SM(s) x {args.num_warps} warps "
                  f"({args.memory_backend} memory); this takes minutes...",
                  flush=True)
        r = _run(cmd)
        if r.returncode == EXIT_SKIP:
            sys.stdout.write(r.stdout)
            return EXIT_SKIP
        if r.returncode != 0:
            sys.stderr.write(r.stdout + r.stderr)
            return EXIT_ERROR
        report = json.loads(r.stdout)
        gen_ids = report['generated_ids']

        completion = _model_py(['detokenize', args.model_dir,
                                '--ids', ' '.join(str(i) for i in gen_ids)])
        prompt_text = _model_py(['detokenize', args.model_dir,
                                 '--ids', ' '.join(str(i) for i in prompt_ids)])

        verdict = None if ref_ids is None else (ref_ids == gen_ids)
        if args.verify_logits and verdict:
            verdict = (report.get('ref_logit_mismatches', -1) == 0
                       and report.get('ref_id_mismatches', -1) == 0)

        if args.json:
            report['prompt_text'] = prompt_text.rstrip('\n')
            report['completion_text'] = completion.rstrip('\n')
            if verdict is not None:
                report['matches_reference'] = verdict
            print(json.dumps(report, indent=2))
        else:
            cyc = report['total_cycles']
            print()
            print(prompt_text.rstrip('\n') + completion.rstrip('\n'))
            print()
            print(f"  prompt ids     : {' '.join(str(i) for i in prompt_ids)}")
            print(f"  generated ids  : {' '.join(str(i) for i in gen_ids)}")
            print(f"  prefill cycles : {report['prefill_cycles']:,}")
            print(f"  decode cycles  : {report['generation_cycles']:,} "
                  f"({report['cycles_per_decode_token']:,.0f}/token, "
                  f"~{report['decode_tokens_per_second']:.2f} tok/s "
                  f"@ {report['fabric_mhz']:.0f} MHz)")
            print(f"  total cycles   : {cyc:,}")
            split = report['class_cycles']
            order = sorted(split, key=lambda k: -split[k])
            print("  stage classes  : " + ", ".join(
                f"{k} {100.0 * split[k] / cyc:.1f}%" for k in order))
            if verdict is not None:
                what = 'ids + every step\'s int32 logits row' if args.verify_logits \
                       else 'ids'
                print(f"  vs fixed-point reference: "
                      f"{'MATCH (bit-exact ' + what + ')' if verdict else 'MISMATCH'}")
        if verdict is False:
            sys.stderr.write("gpt2_generate: simulator ids differ from the "
                             "fixed-point reference trace\n")
            return EXIT_MISMATCH
        return EXIT_OK
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == '__main__':
    sys.exit(main())
