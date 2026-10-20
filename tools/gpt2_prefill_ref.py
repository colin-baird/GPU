#!/usr/bin/env python3
"""Gate an ARBITRARY-LENGTH GPT-2 prefill run on the simulator against the
fixed-point reference.

    python3 tools/gpt2_prefill_ref.py --text-file prompt.txt --prompt-len 200

Chains three pieces that already exist:

    1. tools/gpt2_model.py prompt     text -> int32 token ids (truncated to
                                      --prompt-len so the length is EXACT)
    2. tools/gpt2_model.py gen-ref    those ids -> the fixed-point model's
       --ids-file --steps 1           int32 last-token logits row + argmax
       --logits-out                   (from the committed artifacts alone)
    3. gpt2_prefill_cc_bench --real   the same ids through the full 12-layer
       --prompt-file --ref-logits     prefill on the cycle-accurate simulator,
       --expect-first                 gated BIT-EXACT against (2)

The committed per-stage goldens cover only the 64-token study prompt, so this
is the standing gate for every other length.  The prompt pads internally to a
64-granular T_padM (matmul M) and a 128-granular T_padN (score columns);
padding is exact because attention is causal and every other stage is
per-row, and the logits are read at row L-1.

LIMITS: 1 <= prompt <= 1024 ids (the wpe position-embedding extent), and the
length must fit the fixed 512 MiB memory map (the bench fails loudly if not).

Exit codes: 0 ok, 1 error, 4 verify mismatch, 77 skip (no weights / no bench).
"""

import argparse
import os
import shutil
import subprocess
import sys
import tempfile

EXIT_OK, EXIT_ERROR, EXIT_MISMATCH, EXIT_SKIP = 0, 1, 4, 77

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_MODEL_PY = os.path.join(_ROOT, 'tools', 'gpt2_model.py')

# A deterministic default prompt long enough for any tested length. It is a
# COMMITTED ASSET rather than an inline literal because the long free-running
# generation gate (tools/gpt2_generate.py, prompt 200 + 100 steps) uses the same
# text, and two copies of a paragraph is exactly what drifts.
_DEFAULT_TEXT_FILE = os.path.join(_ROOT, 'tests', 'common', 'gpt2_long_prompt.txt')


def _run(cmd, **kw):
    return subprocess.run(cmd, capture_output=True, text=True, **kw)


def _model_py(args):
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
    cand = os.path.join(build_dir, 'tests', 'gpt2_prefill_cc',
                        'gpt2_prefill_cc_bench')
    return cand if os.path.isfile(cand) and os.access(cand, os.X_OK) else None


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group()
    src.add_argument('--text', help='the prompt (default: a built-in paragraph)')
    src.add_argument('--text-file', help='file holding the prompt')
    ap.add_argument('--prompt-len', type=int, required=True,
                    help='exact prompt length in tokens (the text must encode '
                         'to at least this many ids)')
    ap.add_argument('--build-dir', default=os.path.join(_ROOT, 'build'))
    ap.add_argument('--model-dir', default=os.path.join(_ROOT, 'models', 'gpt2'))
    ap.add_argument('--num-warps', type=int, default=8)
    ap.add_argument('--num-sms', type=int, default=1,
                    help='SMs the simulated machine runs the chain on (1-8)')
    ap.add_argument('--memory-backend', default='fixed',
                    choices=('fixed', 'dramsim3', 'hbm_f2'))
    args = ap.parse_args()

    bench = _find_bench(args.build_dir)
    if bench is None:
        print(f"SKIP: gpt2_prefill_cc_bench not built under {args.build_dir}")
        return EXIT_SKIP
    art_dir = os.path.join(args.model_dir, 'artifacts')
    if not os.path.isfile(os.path.join(art_dir, 'gpt2_artifacts.bin')):
        print(f"SKIP: no GPT-2 artifacts under {art_dir} "
              f"(tools/gpt2_model.py emit {args.model_dir})")
        return EXIT_SKIP
    try:
        import numpy as np
    except ImportError:
        print("SKIP: numpy is required by tools/gpt2_model.py")
        return EXIT_SKIP

    tmp = tempfile.mkdtemp(prefix='gpt2_prefill_ref_')
    try:
        # ---- 1. text -> ids, truncated to EXACTLY --prompt-len ---------------
        text_file = os.path.join(tmp, 'prompt.txt')
        if args.text_file:
            shutil.copyfile(args.text_file, text_file)
        elif args.text:
            with open(text_file, 'w', encoding='utf-8') as f:
                f.write(args.text)
        else:
            shutil.copyfile(_DEFAULT_TEXT_FILE, text_file)
        full_bin = os.path.join(tmp, 'prompt_full.bin')
        enc = _model_py(['prompt', args.model_dir, '--text-file', text_file,
                         '--out', full_bin, '--max-len', '100000'])
        all_ids = _ids_line(enc, 'tokens')
        if len(all_ids) < args.prompt_len:
            sys.stderr.write(f"prompt encodes to {len(all_ids)} ids, "
                             f"need {args.prompt_len}\n")
            return EXIT_ERROR
        ids = all_ids[:args.prompt_len]
        ids_bin = os.path.join(tmp, 'prompt_ids.bin')
        np.asarray(ids, np.int32).tofile(ids_bin)

        # ---- 2. the fixed-point reference for exactly those ids --------------
        ref_bin = os.path.join(tmp, 'ref_logits_i32.bin')
        ref = _model_py(['gen-ref', args.model_dir, '--ids-file', ids_bin,
                         '--steps', '1', '--logits-out', ref_bin,
                         '--artifacts-dir', art_dir])
        ref_ids = _ids_line(ref, 'generated')
        if len(ref_ids) != 1:
            sys.stderr.write(f"gen-ref returned {len(ref_ids)} ids, expected 1\n")
            return EXIT_ERROR
        print(f"prompt: {len(ids)} tokens -> reference argmax {ref_ids[0]}; "
              f"simulating the full 12-layer prefill at {args.num_sms} SM(s) x "
              f"{args.num_warps} warps ({args.memory_backend} memory)...",
              flush=True)

        # ---- 3. the simulator, gated bit-exact against (2) ------------------
        cmd = [bench, '--real', f'--prompt-file={ids_bin}',
               f'--prompt-len={len(ids)}', f'--ref-logits={ref_bin}',
               f'--expect-first={ref_ids[0]}', f'--num-warps={args.num_warps}',
               f'--num-sms={args.num_sms}',
               f'--memory-backend={args.memory_backend}',
               f'--artifacts-dir={art_dir}']
        r = _run(cmd)
        sys.stdout.write(r.stdout)
        if r.returncode == EXIT_SKIP:
            return EXIT_SKIP
        if r.returncode == EXIT_MISMATCH:
            sys.stderr.write(r.stderr)
            sys.stderr.write("gpt2_prefill_ref: simulator differs from the "
                             "fixed-point reference\n")
            return EXIT_MISMATCH
        if r.returncode != 0:
            sys.stderr.write(r.stderr)
            return EXIT_ERROR
        print(f"  RESULT gpt2_prefill_ref PASS (T={len(ids)} last-token logits "
              f"bit-exact vs gen-ref; argmax {ref_ids[0]})")
        return EXIT_OK
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == '__main__':
    sys.exit(main())
