#!/usr/bin/env python3
"""Capture real special-function inputs from open LLMs for SFU validation.

Runs HuggingFace causal LMs over a text corpus plus adversarial prompts with
hooks at every special-function site the SFU serves:

  - attention softmax rows   (pre-softmax logits -> (max - x) per row)
  - RMSNorm / LayerNorm      (input vectors -> sum-of-squares / rsqrt domain)
  - SiLU / GELU              (pre-activation values -> clamp/format domain)

and streams distribution statistics + curated worst-case tensors into a
compact .npz per model (a few MB), for bit-exact replay by
tools/sfu_tablegen.py.  torch/transformers are needed only for THIS script;
the replay stays numpy-only.

Typical use (Apple Silicon, from the repo root):

  python3 -m venv .venv-capture
  .venv-capture/bin/pip install -r tools/capture-requirements.txt
  .venv-capture/bin/python tools/sfu_capture.py --device mps --out captures/

Notes:
  - Models are loaded with attn_implementation='eager' so the pre-softmax
    logits actually pass through nn.functional.softmax (sdpa fuses it away).
  - RoPE sites are not captured: the phase inputs are deterministic in
    position, already covered analytically by the synthetic study.
"""

import argparse
import json
import math
import os
import random

import numpy as np

# ---------------------------------------------------------------------------
# Streaming statistics keepers (numpy only; torch tensors arrive as float32
# numpy arrays, already subsampled on-device to bound transfer cost)
# ---------------------------------------------------------------------------


class RowKeeper:
    """Keep the K rows with the highest score, as float16 ragged storage."""

    def __init__(self, k):
        self.k = k
        self.items = []  # (score, np.float16 row)

    def offer(self, score, row):
        self.items.append((float(score), row.astype(np.float16)))
        if len(self.items) > 2 * self.k:
            self.items.sort(key=lambda t: -t[0])
            del self.items[self.k:]

    def result(self):
        self.items.sort(key=lambda t: -t[0])
        rows = [r for _, r in self.items[:self.k]]
        scores = np.array([s for s, _ in self.items[:self.k]], np.float32)
        if not rows:
            return np.zeros(0, np.float16), np.zeros(0, np.int64), scores
        return (np.concatenate(rows),
                np.array([len(r) for r in rows], np.int64), scores)


class RandomRowKeeper:
    """Uniform reservoir sample of K rows (algorithm R)."""

    def __init__(self, k, seed=17):
        self.k, self.n = k, 0
        self.rng = random.Random(seed)
        self.rows = []

    def offer(self, row):
        self.n += 1
        if len(self.rows) < self.k:
            self.rows.append(row.astype(np.float16))
        else:
            j = self.rng.randrange(self.n)
            if j < self.k:
                self.rows[j] = row.astype(np.float16)

    def result(self):
        if not self.rows:
            return np.zeros(0, np.float16), np.zeros(0, np.int64)
        return (np.concatenate(self.rows),
                np.array([len(r) for r in self.rows], np.int64))


class ValueSample:
    """Reservoir of scalar values + running top-|v| keeper."""

    def __init__(self, k=200_000, ktop=2048, seed=23):
        self.k, self.ktop = k, ktop
        self.rng = np.random.default_rng(seed)
        self.sample = np.zeros(0, np.float32)
        self.top = np.zeros(0, np.float32)
        self.n = 0

    def offer(self, vals):
        self.n += vals.size
        take = min(vals.size, max(1, self.k // 50))
        idx = self.rng.choice(vals.size, take, replace=False)
        self.sample = np.concatenate([self.sample, vals[idx]])
        if self.sample.size > 2 * self.k:
            keep = self.rng.choice(self.sample.size, self.k, replace=False)
            self.sample = self.sample[keep]
        cand = np.concatenate([self.top, vals])
        if cand.size > self.ktop:
            part = np.argpartition(-np.abs(cand), self.ktop)[:self.ktop]
            cand = cand[part]
        self.top = cand


class SoftmaxStats:
    """Rows arrive as dx = (rowmax - x) over the *valid* (unmasked) entries.
    Curates: flattest long rows (the RECIP/flat-P hazard), most peaked rows,
    and a uniform random sample."""

    BINS = np.linspace(0.0, 64.0, 513)

    def __init__(self):
        self.hist = np.zeros(512, np.int64)
        self.over64 = 0
        self.rows_seen = 0
        self.len_hist = {}
        self.flat = RowKeeper(64)      # score: norm-entropy, rows n >= 256
        self.peaked = RowKeeper(64)    # score: -norm-entropy
        self.random = RandomRowKeeper(128)

    def observe(self, dx_rows):
        for dx in dx_rows:
            n = dx.size
            if n < 2:
                continue
            self.rows_seen += 1
            h, _ = np.histogram(dx, bins=self.BINS)
            self.hist += h
            self.over64 += int((dx > 64.0).sum())
            b = int(math.log2(n))
            self.len_hist[b] = self.len_hist.get(b, 0) + 1
            p = np.exp(-np.minimum(dx, 80.0))
            p /= p.sum()
            ent = float(-(p * np.log(np.maximum(p, 1e-30))).sum())
            nent = ent / math.log(n)
            if n >= 256:
                self.flat.offer(nent, dx)
            self.peaked.offer(-nent, dx)
            self.random.offer(dx)

    def dump(self, out, pre):
        out[pre + "hist"] = self.hist
        out[pre + "hist_edges"] = self.BINS
        out[pre + "over64"] = np.int64(self.over64)
        out[pre + "rows_seen"] = np.int64(self.rows_seen)
        out[pre + "len_hist"] = np.array(
            sorted(self.len_hist.items()), np.int64).reshape(-1, 2)
        for name, keeper in (("flat", self.flat), ("peaked", self.peaked)):
            vals, lens, scores = keeper.result()
            out[pre + name + "_vals"] = vals
            out[pre + name + "_lens"] = lens
            out[pre + name + "_scores"] = scores
        vals, lens = self.random.result()
        out[pre + "random_vals"] = vals
        out[pre + "random_lens"] = lens


class ActStats:
    """Pre-activation scalar distribution for SiLU/GELU."""

    BINS = np.linspace(-64.0, 64.0, 2049)

    def __init__(self):
        self.hist = np.zeros(2048, np.int64)
        self.out_lo = self.out_hi = 0
        self.vmin, self.vmax = np.inf, -np.inf
        self.samples = ValueSample()

    def observe(self, vals):
        h, _ = np.histogram(vals, bins=self.BINS)
        self.hist += h
        self.out_lo += int((vals < -64.0).sum())
        self.out_hi += int((vals > 64.0).sum())
        self.vmin = min(self.vmin, float(vals.min()))
        self.vmax = max(self.vmax, float(vals.max()))
        self.samples.offer(vals)

    def dump(self, out, pre):
        out[pre + "hist"] = self.hist
        out[pre + "hist_edges"] = self.BINS
        out[pre + "outside"] = np.array([self.out_lo, self.out_hi], np.int64)
        out[pre + "minmax"] = np.array([self.vmin, self.vmax], np.float32)
        out[pre + "sample"] = self.samples.sample.astype(np.float16)
        out[pre + "topmag"] = self.samples.top.astype(np.float32)
        out[pre + "n_seen"] = np.int64(self.samples.n)


class NormStats:
    """Norm-input rows: rms and outlier-ratio distributions plus curated
    extreme rows (highest absmax/rms — the int8-quantization stressors)."""

    def __init__(self):
        self.rms_log2 = np.zeros(0, np.float32)
        self.ratio = np.zeros(0, np.float32)
        self.ext = RowKeeper(32)       # score: absmax/rms
        self.random = RandomRowKeeper(32)
        self.d = None
        self.rng = np.random.default_rng(29)

    def observe(self, rows):
        self.d = rows.shape[1]
        rms = np.sqrt((rows.astype(np.float64) ** 2).mean(axis=1)) + 1e-30
        ratio = np.abs(rows).max(axis=1) / rms
        self.rms_log2 = np.concatenate(
            [self.rms_log2, np.log2(rms).astype(np.float32)])[-500_000:]
        self.ratio = np.concatenate(
            [self.ratio, ratio.astype(np.float32)])[-500_000:]
        for i in np.argsort(-ratio)[:2]:
            self.ext.offer(ratio[i], rows[i])
        for i in self.rng.choice(len(rows), min(2, len(rows)), replace=False):
            self.random.offer(rows[i])

    def dump(self, out, pre):
        out[pre + "rms_log2"] = self.rms_log2
        out[pre + "ratio"] = self.ratio
        out[pre + "d"] = np.int64(self.d or 0)
        vals, lens, scores = self.ext.result()
        out[pre + "ext_vals"] = vals
        out[pre + "ext_lens"] = lens
        out[pre + "ext_scores"] = scores
        vals, lens = self.random.result()
        out[pre + "random_vals"] = vals
        out[pre + "random_lens"] = lens


# ---------------------------------------------------------------------------
# Torch-side plumbing
# ---------------------------------------------------------------------------

MAX_ROWS_PER_CALL = 96      # subsample of softmax rows / norm rows per call
MAX_VALS_PER_CALL = 100_000


def make_hooks(stats, rng):
    import torch

    def act_pre_hook(kind):
        st = stats.setdefault("act/" + kind + "/", ActStats())

        def hook(module, args):
            x = args[0].detach()
            flat = x.reshape(-1)
            if flat.numel() > MAX_VALS_PER_CALL:
                idx = torch.randint(0, flat.numel(), (MAX_VALS_PER_CALL,),
                                    device=flat.device)
                flat = flat[idx]
            st.observe(flat.float().cpu().numpy())
        return hook

    def norm_pre_hook(kind):
        st = stats.setdefault("norm/" + kind + "/", NormStats())

        def hook(module, args):
            x = args[0].detach()
            rows = x.reshape(-1, x.shape[-1])
            if rows.shape[0] > MAX_ROWS_PER_CALL:
                idx = torch.randint(0, rows.shape[0], (MAX_ROWS_PER_CALL,),
                                    device=rows.device)
                rows = rows[idx]
            st.observe(rows.float().cpu().numpy())
        return hook

    def softmax_wrapper(orig):
        st = stats.setdefault("softmax/", SoftmaxStats())

        def wrapped(input, dim=None, *args, **kwargs):
            try:
                d = dim if dim is not None else kwargs.get("dim", -1)
                if input.dim() >= 2 and d in (-1, input.dim() - 1) \
                        and input.shape[-1] > 1:
                    x = input.detach()
                    rows = x.reshape(-1, x.shape[-1])
                    take = min(rows.shape[0], MAX_ROWS_PER_CALL)
                    import torch as _t
                    idx = _t.randint(0, rows.shape[0], (take,),
                                     device=rows.device)
                    sub = rows[idx].float().cpu().numpy()
                    dx_rows = []
                    for r in sub:
                        m = np.max(r)
                        if not np.isfinite(m):
                            continue
                        dx = m - r
                        dx_rows.append(dx[np.isfinite(dx) & (dx < 1e4)])
                    st.observe(dx_rows)
            except Exception:
                pass  # never let stats break the forward pass
            return orig(input, dim, *args, **kwargs)
        return wrapped

    return act_pre_hook, norm_pre_hook, softmax_wrapper


def install_module_hooks(model, act_pre_hook, norm_pre_hook):
    import torch.nn as nn
    handles, tagged = [], []
    for name, mod in model.named_modules():
        cls = type(mod).__name__
        if isinstance(mod, nn.SiLU) or "SiLU" in cls:
            handles.append(mod.register_forward_pre_hook(act_pre_hook("silu")))
            tagged.append((name, "act:silu"))
        elif isinstance(mod, nn.GELU) or "GELU" in cls:
            handles.append(mod.register_forward_pre_hook(act_pre_hook("gelu")))
            tagged.append((name, "act:gelu"))
        elif "RMSNorm" in cls:
            handles.append(
                mod.register_forward_pre_hook(norm_pre_hook("rmsnorm")))
            tagged.append((name, "norm:rmsnorm"))
        elif isinstance(mod, nn.LayerNorm):
            handles.append(
                mod.register_forward_pre_hook(norm_pre_hook("layernorm")))
            tagged.append((name, "norm:layernorm"))
    return handles, tagged


# ---------------------------------------------------------------------------
# Corpus
# ---------------------------------------------------------------------------

BUILTIN_TEXT = (
    "The performance simulator models a single streaming multiprocessor "
    "executing SIMT warps of thirty-two threads over a RISC-V base "
    "instruction set with custom tensor extensions. Quantized inference "
    "workloads stress the nonlinear function pipeline through softmax "
    "attention, gated activations, and normalization layers whose dynamic "
    "range depends on the depth and width of the network. " * 400
)


def corpus_windows(tok, corpus, max_ctx, budget):
    if corpus == "wikitext2":
        from datasets import load_dataset
        # datasets>=5 / huggingface_hub>=1 require a namespaced repo id; the
        # bare "wikitext" alias only resolves on older stacks.
        try:
            ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1",
                              split="validation")
        except Exception:
            ds = load_dataset("wikitext", "wikitext-2-raw-v1",
                              split="validation")
        text = "\n\n".join(t for t in ds["text"] if t.strip())
    else:
        text = BUILTIN_TEXT
    ids = tok(text, return_tensors=None)["input_ids"]
    used = 0
    for i in range(0, len(ids) - 1, max_ctx):
        chunk = ids[i:i + max_ctx]
        if len(chunk) < 32:
            break
        yield chunk, "corpus"
        used += len(chunk)
        if used >= budget:
            break


def adversarial_windows(tok, max_ctx):
    """Prompts engineered toward the known hazards: flat attention rows
    (repetition), peaked rows, and full-context length."""
    common = tok(" the", add_special_tokens=False)["input_ids"]
    phrase = tok(" the cat sat on the mat.",
                 add_special_tokens=False)["input_ids"]
    yield (common * max_ctx)[:max_ctx], "adv:repeat-token"
    yield (phrase * (max_ctx // len(phrase) + 1))[:max_ctx], "adv:repeat-phrase"
    mixed = tok(BUILTIN_TEXT, return_tensors=None)["input_ids"][:max_ctx]
    yield mixed, "adv:builtin-full-ctx"


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def capture_model(model_id, args):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = args.device
    if device == "auto":
        device = ("mps" if torch.backends.mps.is_available() else
                  "cuda" if torch.cuda.is_available() else "cpu")
    # bfloat16, not float16: modern LLMs (Qwen2.5 among them) are trained in
    # bf16 and their attention logits overflow fp16's 65504 range, which turns
    # every downstream stat into inf/NaN.  bf16 keeps the exponent range at the
    # cost of mantissa bits we do not need for distribution capture.
    if args.dtype != "auto":
        dtype = getattr(torch, args.dtype)
    elif device in ("mps", "cuda"):
        dtype = torch.bfloat16
    else:
        dtype = torch.float32

    print(f"[{model_id}] loading (device={device}, dtype={dtype}) ...",
          flush=True)
    tok = AutoTokenizer.from_pretrained(model_id)
    try:
        model = AutoModelForCausalLM.from_pretrained(
            model_id, torch_dtype=dtype, attn_implementation="eager")
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(model_id,
                                                     torch_dtype=dtype)
    model.eval().to(device)

    model_max = getattr(model.config, "max_position_embeddings", 2048)
    max_ctx = min(args.max_ctx, model_max)

    stats = {}
    rng = np.random.default_rng(31)
    act_h, norm_h, softmax_wrap = make_hooks(stats, rng)
    handles, tagged = install_module_hooks(model, act_h, norm_h)
    kinds = sorted(set(k for _, k in tagged))
    print(f"[{model_id}] hooked {len(tagged)} modules: {kinds}; "
          f"max_ctx={max_ctx}", flush=True)

    import torch.nn.functional as F
    orig_softmax = F.softmax
    F.softmax = softmax_wrap(orig_softmax)
    torch.nn.functional.softmax = F.softmax
    try:
        windows = list(adversarial_windows(tok, max_ctx)) + \
            list(corpus_windows(tok, args.corpus, max_ctx, args.tokens))
        total = 0
        for i, (ids, tag) in enumerate(windows):
            x = torch.tensor([ids], dtype=torch.long, device=device)
            with torch.no_grad():
                model(x)
            total += len(ids)
            print(f"[{model_id}] window {i + 1}/{len(windows)} ({tag}, "
                  f"{len(ids)} tok, cum {total})", flush=True)
    finally:
        F.softmax = orig_softmax
        torch.nn.functional.softmax = orig_softmax
        for h in handles:
            h.remove()

    out = {}
    for prefix, st in stats.items():
        st.dump(out, prefix.replace("/", "__"))
    out["meta"] = np.frombuffer(json.dumps({
        "model": model_id, "device": device, "dtype": str(dtype),
        "max_ctx": max_ctx, "tokens": total, "corpus": args.corpus,
        "sites": tagged[:200],
    }).encode(), dtype=np.uint8)

    # Numeric-overflow guard: a model run in too narrow a dtype still exits
    # cleanly, it just fills every stat with inf/NaN.  Fail loudly instead of
    # writing a well-formed but meaningless capture.
    bad = []
    for k, v in out.items():
        if k == "meta" or getattr(v, "dtype", None) is None:
            continue
        if v.dtype.kind == "f" and v.size:
            frac = float((~np.isfinite(v.astype(np.float32))).mean())
            if frac > 0.01:
                bad.append(f"{k} ({frac:.1%} non-finite)")
    if bad:
        raise RuntimeError(
            f"[{model_id}] capture is numerically corrupt in dtype {dtype}: "
            + ", ".join(bad[:6])
            + (f" (+{len(bad) - 6} more)" if len(bad) > 6 else "")
            + " -- rerun with --dtype bfloat16 (or float32 on cpu).")

    os.makedirs(args.out, exist_ok=True)
    fname = os.path.join(args.out,
                         model_id.replace("/", "_") + ".npz")
    np.savez_compressed(fname, **out)
    size = os.path.getsize(fname) / 1e6
    print(f"[{model_id}] wrote {fname} ({size:.1f} MB)", flush=True)
    del model
    if device == "mps":
        import torch.mps
        torch.mps.empty_cache()


DEFAULT_MODELS = "HuggingFaceTB/SmolLM-135M,gpt2,Qwen/Qwen2.5-1.5B"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--models", default=DEFAULT_MODELS,
                    help="comma-separated HF model ids")
    ap.add_argument("--device", default="auto",
                    choices=["auto", "mps", "cuda", "cpu"])
    ap.add_argument("--dtype", default="auto",
                    choices=["auto", "bfloat16", "float16", "float32"],
                    help="override the compute dtype (default: bf16 on "
                         "mps/cuda, fp32 on cpu)")
    ap.add_argument("--tokens", type=int, default=100_000,
                    help="corpus token budget per model")
    ap.add_argument("--max-ctx", type=int, default=4096)
    ap.add_argument("--corpus", default="wikitext2",
                    choices=["wikitext2", "builtin"])
    ap.add_argument("--out", default="captures/")
    args = ap.parse_args()
    for mid in [m.strip() for m in args.models.split(",") if m.strip()]:
        capture_model(mid, args)


if __name__ == "__main__":
    main()
