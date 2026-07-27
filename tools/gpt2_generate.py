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

LIMITS inherited from the shipped kernel shapes (see the bench header):
    prompt      1..64 tokens         (the prefill attention tile is T=64)
    prompt+gen  <= 96 tokens         (the pinned KV cache depth)

--verify additionally runs `gpt2_model.py gen-ref` — the Phase-0 fixed-point
model's free-running greedy trace for the SAME prompt, computed from the
committed artifacts — and requires the simulator's ids to match it exactly.
That is the standing gate on the short-prompt (pad-to-64) path, which has no
committed golden of its own.

Exit codes: 0 ok, 1 error, 4 verify mismatch, 77 skip (no weights / no bench).
"""

import argparse
import json
import os
import shutil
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
    ap.add_argument('--memory-backend', default='fixed', choices=('fixed', 'dramsim3'))
    ap.add_argument('--pad-id', type=int, default=50256,
                    help='id used to pad a short prompt out to the T=64 prefill tile')
    ap.add_argument('--verify', action='store_true',
                    help="require the ids to match gpt2_model.py's fixed-point trace")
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

    text_args = ['--text', args.text] if args.text else ['--text-file', args.text_file]
    tmp = tempfile.mkdtemp(prefix='gpt2_generate_')
    try:
        ids_bin = os.path.join(tmp, 'prompt_ids.bin')
        enc = _model_py(['prompt', args.model_dir] + text_args + ['--out', ids_bin])
        prompt_ids = _ids_line(enc, 'tokens')

        cmd = [bench, f'--prompt-file={ids_bin}', f'--steps={args.steps}',
               f'--pad-id={args.pad_id}', f'--num-warps={args.num_warps}',
               f'--memory-backend={args.memory_backend}',
               f'--artifacts-dir={os.path.join(args.model_dir, "artifacts")}', '--json']
        if not args.json:
            print(f"prompt: {len(prompt_ids)} tokens -> simulating "
                  f"{args.steps} generated token(s) at {args.num_warps} warps "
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

        verdict = None
        if args.verify:
            ref = _model_py(['gen-ref', args.model_dir] + text_args +
                            ['--steps', str(args.steps),
                             '--artifacts-dir', os.path.join(args.model_dir, 'artifacts')])
            ref_ids = _ids_line(ref, 'generated')
            verdict = (ref_ids == gen_ids)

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
                print(f"  vs fixed-point reference: "
                      f"{'MATCH (bit-exact ids)' if verdict else 'MISMATCH'}")
        if verdict is False:
            sys.stderr.write("gpt2_generate: simulator ids differ from the "
                             "fixed-point reference trace\n")
            return EXIT_MISMATCH
        return EXIT_OK
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == '__main__':
    sys.exit(main())
