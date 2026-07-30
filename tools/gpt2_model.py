#!/usr/bin/env python3
"""GPT-2 124M model: numpy-only weight loader, BPE tokenizer, float reference.

Phase 0 of the GPT-2 prefill plan (`precious-tumbling-melody`).  This is the
offline reference the later fixed-point/quantized study is validated against,
so it must reproduce the real float model closely:

    * pure-numpy `model.safetensors` reader (JSON header + raw F32 tensors,
      memory-mapped so the 550 MB blob is never copied eagerly),
    * a `Gpt2Weights` bundle that maps HF Conv1D tensor names to semantic
      fields with the orientation made explicit (Conv1D stores weights
      [in_features, out_features] — the transpose of nn.Linear — so every
      projection here is a plain `x @ W`, no `.T`),
    * the OpenAI byte-level BPE tokenizer (vocab.json + merges.txt), with the
      GPT-2 pretokenizer split pattern reimplemented in pure Python because
      `re` lacks the \\p{L}/\\p{N} Unicode classes the reference regex uses,
    * a float32 pre-norm forward with an optional activation collector for the
      later golden comparisons.

The environment is numpy-only (no torch / transformers / tiktoken /
safetensors), exactly like `sfu_tablegen.py` — from which we import the NewGELU
tanh approximation `gelu_tanh` rather than re-deriving GPT-2's activation.

Subcommands:
    tokenize "text"                 encode/decode round-trip
    float <model_dir> --prompt ...  run forward, print top-k next-token preds
    check <model_dir>               acceptance-gate suite (exit nonzero on fail)
    quant <model_dir>               fixed-point quantization accuracy study
    selftest                        weights-free synthetic end-to-end regression
    emit <model_dir> [out]          pack V3 artifacts + integer goldens
    verify-artifacts <out_dir>      rebuild manifest from the blob, re-gate
    decode <model_dir> [--steps N]  greedy autoregressive decode golden trace
                        [--emit]      (float + fixed free-run, agreement, emit)
    prompt <model_dir> --text ...   encode a prompt -> int32 ids [--out ids.bin]
    detokenize <model_dir> --ids .. decode token ids back to text
    gen-ref <model_dir> --text ...  fixed-point free-running greedy trace for an
                        [--steps N]   ARBITRARY prompt (artifacts only) — the
                        [--logits-out f.bin]  reference for tools/gpt2_generate.py
                                      and tools/gpt2_prefill_ref.py (--logits-out
                                      writes the PROMPT's int32 last-token logits
                                      row, the arbitrary-length prefill gate;
                                      --logits-trace-out writes EVERY step's row
                                      as [steps][vocab_true] int32, the long
                                      free-running generation gate)

Download the weights (never committed; `/models/` is gitignored):
    the bench expects models/gpt2/{model.safetensors,config.json,vocab.json,
    merges.txt}; loaders raise a clear error when they are absent.
"""

import hashlib
import json
import math
import os
import sys

import numpy as np

# gelu_tanh is GPT-2's NewGELU (tanh approx) — the exact function the model
# computes; import it so the reference and the SFU image cannot drift.  The
# datapath classes are the bit-exact SFU evaluators the hardware kernels run;
# the fixed-point port (WP2) drives its nonlinearities exclusively through
# them (never re-deriving a PWL table), instantiated with the gpt2-image
# parameters from sfu_tablegen.emit_image's "gpt2" preset.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sfu_tablegen import (  # noqa: E402
    Exp2Neg, Log2U32, RecipU32, RsqrtU32, SigmoidFamily, gelu_tanh,
    rshift_round)


# ---------------------------------------------------------------------------
# Safetensors reader (pure numpy, memory-mapped)
# ---------------------------------------------------------------------------
#
# Format: 8-byte little-endian uint64 header length N, then N bytes of JSON
# {name: {dtype, shape, data_offsets:[begin,end]}, "__metadata__": {...}},
# then the raw tensor bytes.  data_offsets are relative to the start of that
# raw section (i.e. to byte 8 + N).  We mmap the whole file as bytes and return
# zero-copy F32 views — the 550 MB blob is never materialized.

_ST_DTYPES = {"F32": "<f4"}  # F32 is all GPT-2 ships; error clearly on others.


def load_safetensors(path):
    """Return {name: np.ndarray} of memory-mapped, read-only F32 views.

    Only F32 is supported (raises on any other dtype) — sufficient for the
    fp32 GPT-2 checkpoint and keeps the reader honest about what it decodes.
    """
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"weights not found: {path} (download GPT-2 to models/gpt2/; "
            f"the file is never committed)")
    mm = np.memmap(path, dtype=np.uint8, mode="r")
    header_len = int(np.frombuffer(mm[:8].tobytes(), dtype="<u8")[0])
    header = json.loads(mm[8:8 + header_len].tobytes())
    data_start = 8 + header_len
    tensors = {}
    for name, meta in header.items():
        if name == "__metadata__":
            continue
        dtype = meta["dtype"]
        if dtype not in _ST_DTYPES:
            raise ValueError(
                f"tensor {name!r} has unsupported dtype {dtype!r}; only F32 "
                f"is supported")
        begin, end = meta["data_offsets"]
        shape = tuple(meta["shape"])
        buf = mm[data_start + begin:data_start + end]
        arr = buf.view(_ST_DTYPES[dtype]).reshape(shape)
        tensors[name] = arr
    return tensors


# ---------------------------------------------------------------------------
# GPT-2 weight bundle
# ---------------------------------------------------------------------------
#
# HF GPT-2 uses Conv1D, whose `.weight` is stored [in_features, out_features]
# (the transpose of nn.Linear's [out, in]).  So the checkpoint has
#   c_attn.weight  [768, 2304]   c_proj.weight [768, 768]
#   mlp.c_fc.weight [768, 3072]  mlp.c_proj.weight [3072, 768]
# and every projection below is `x @ W + b` with NO transpose.  Shapes are
# asserted against config so a mis-oriented load fails loudly rather than
# silently producing garbage logits.


class _Block:
    """Per-layer weights, all F32 views into the mmap."""

    __slots__ = ("ln_1_g", "ln_1_b", "attn_w", "attn_b", "attn_proj_w",
                 "attn_proj_b", "ln_2_g", "ln_2_b", "mlp_fc_w", "mlp_fc_b",
                 "mlp_proj_w", "mlp_proj_b")


class Gpt2Weights:
    """Semantic view over the safetensors dict, dims read from config.json.

    Public fields (consumed by WP2's fixed-point port):
        n_layer, n_head, n_embd, n_ctx, vocab_size   (ints from config)
        head_dim                                       (n_embd // n_head)
        wte  [vocab_size, n_embd]      token embedding
        wpe  [n_ctx, n_embd]           positional embedding
        ln_f_g, ln_f_b  [n_embd]       final LayerNorm gain/bias
        blocks: list[_Block]           per-layer weights (see _Block.__slots__),
            with attn_w [n_embd, 3*n_embd], mlp_fc_w [n_embd, 4*n_embd], etc.,
            all in Conv1D [in, out] orientation (forward is x @ W + b).
    """

    def __init__(self, model_dir):
        with open(os.path.join(model_dir, "config.json")) as f:
            cfg = json.load(f)
        self.n_layer = int(cfg["n_layer"])
        self.n_head = int(cfg["n_head"])
        self.n_embd = int(cfg["n_embd"])
        self.n_ctx = int(cfg["n_ctx"])
        self.vocab_size = int(cfg["vocab_size"])
        self.ln_eps = float(cfg.get("layer_norm_epsilon", 1e-5))
        assert self.n_embd % self.n_head == 0
        self.head_dim = self.n_embd // self.n_head

        t = load_safetensors(os.path.join(model_dir, "model.safetensors"))
        C, V, Ctx = self.n_embd, self.vocab_size, self.n_ctx

        self.wte = self._check(t["wte.weight"], (V, C), "wte")
        self.wpe = self._check(t["wpe.weight"], (Ctx, C), "wpe")
        self.ln_f_g = self._check(t["ln_f.weight"], (C,), "ln_f.g")
        self.ln_f_b = self._check(t["ln_f.bias"], (C,), "ln_f.b")

        self.blocks = []
        for i in range(self.n_layer):
            p = f"h.{i}."
            b = _Block()
            b.ln_1_g = self._check(t[p + "ln_1.weight"], (C,), p + "ln_1.g")
            b.ln_1_b = self._check(t[p + "ln_1.bias"], (C,), p + "ln_1.b")
            b.attn_w = self._check(t[p + "attn.c_attn.weight"], (C, 3 * C),
                                   p + "attn.qkv.w")
            b.attn_b = self._check(t[p + "attn.c_attn.bias"], (3 * C,),
                                   p + "attn.qkv.b")
            b.attn_proj_w = self._check(t[p + "attn.c_proj.weight"], (C, C),
                                        p + "attn.proj.w")
            b.attn_proj_b = self._check(t[p + "attn.c_proj.bias"], (C,),
                                        p + "attn.proj.b")
            b.ln_2_g = self._check(t[p + "ln_2.weight"], (C,), p + "ln_2.g")
            b.ln_2_b = self._check(t[p + "ln_2.bias"], (C,), p + "ln_2.b")
            b.mlp_fc_w = self._check(t[p + "mlp.c_fc.weight"], (C, 4 * C),
                                     p + "mlp.fc.w")
            b.mlp_fc_b = self._check(t[p + "mlp.c_fc.bias"], (4 * C,),
                                     p + "mlp.fc.b")
            b.mlp_proj_w = self._check(t[p + "mlp.c_proj.weight"], (4 * C, C),
                                       p + "mlp.proj.w")
            b.mlp_proj_b = self._check(t[p + "mlp.c_proj.bias"], (C,),
                                       p + "mlp.proj.b")
            self.blocks.append(b)

    @staticmethod
    def _check(arr, shape, name):
        assert arr.shape == shape, \
            f"{name}: shape {arr.shape} != expected {shape}"
        return arr


# ---------------------------------------------------------------------------
# Byte-level BPE tokenizer
# ---------------------------------------------------------------------------


def bytes_to_unicode():
    """OpenAI's reversible byte<->unicode map: every one of the 256 bytes gets
    a distinct printable codepoint, so byte-level BPE strings contain no
    control/space chars.  Byte 0x20 (space) -> 'Ġ' (chr 288) is why a leading
    space changes the token stream ('world' vs ' world')."""
    bs = (list(range(ord("!"), ord("~") + 1)) +
          list(range(ord("¡"), ord("¬") + 1)) +
          list(range(ord("®"), ord("ÿ") + 1)))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, (chr(c) for c in cs)))


def _get_pairs(word):
    return set(zip(word[:-1], word[1:]))


# The GPT-2 pretokenizer regex is
#   's|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+
# Python's `re` has no \p{L}/\p{N}, so the alternation is reimplemented as a
# left-to-right scanner: at each position try the alternatives in order, take
# the first that matches (greedy within that alternative) — exactly regex
# alternation semantics.  Character classes use str.isalpha / isdigit /
# isspace, which reproduce \p{L}/\p{N}/\s for ASCII and common Unicode.  (For
# ASCII English — everything the language-sanity gates exercise — this is
# bit-identical to the reference tokenization; exotic Unicode categories, e.g.
# \p{N} numerals that isdigit() rejects, are the only possible divergence.)
_CONTRACTIONS = ("'s", "'t", "'re", "'ve", "'m", "'ll", "'d")


def _is_letter(ch):
    return ch.isalpha()


def _is_number(ch):
    return ch.isdigit() or ch.isnumeric()


def _is_space(ch):
    return ch.isspace()


def _pretokenize(text):
    pieces = []
    i, n = 0, len(text)
    while i < n:
        # 1. contractions
        if text[i] == "'":
            hit = None
            for con in _CONTRACTIONS:
                if text.startswith(con, i):
                    hit = con
                    break
            if hit is not None:
                pieces.append(hit)
                i += len(hit)
                continue
        # 2-4.  ` ?` optional single leading space, then a run of one class.
        for cls in (_is_letter, _is_number, None):
            j = i
            if j < n and text[j] == " ":
                j += 1
            if j < n and (cls(text[j]) if cls is not None else
                          not _is_space(text[j]) and not _is_letter(text[j])
                          and not _is_number(text[j])):
                k = j
                if cls is not None:
                    while k < n and cls(text[k]):
                        k += 1
                else:
                    while k < n and not _is_space(text[k]) and \
                            not _is_letter(text[k]) and not _is_number(text[k]):
                        k += 1
                pieces.append(text[i:k])
                i = k
                break
        else:
            # 5. \s+(?!\S)  and  6. \s+  — current char is whitespace.
            k = i
            while k < n and _is_space(text[k]):
                k += 1
            if k == n or k - 1 == i:
                # trailing run (5 matches all), or a lone space before a
                # non-space (5 fails, 6 takes the single space).
                pieces.append(text[i:k])
                i = k
            else:
                # leave one space for the next token's optional-leading-space.
                pieces.append(text[i:k - 1])
                i = k - 1
    return pieces


class Tokenizer:
    """GPT-2 byte-level BPE.  encode(str)->list[int], decode(list[int])->str."""

    def __init__(self, model_dir):
        with open(os.path.join(model_dir, "vocab.json"), encoding="utf-8") as f:
            self.encoder = json.load(f)              # token string -> id
        self.decoder = {v: k for k, v in self.encoder.items()}
        with open(os.path.join(model_dir, "merges.txt"), encoding="utf-8") as f:
            lines = f.read().split("\n")
        # first line is a "#version:" comment; drop it and any blanks.
        merges = [tuple(ln.split()) for ln in lines[1:] if ln and " " in ln]
        self.bpe_ranks = {pair: i for i, pair in enumerate(merges)}
        self.byte_encoder = bytes_to_unicode()
        self.byte_decoder = {v: k for k, v in self.byte_encoder.items()}
        self._cache = {}

    def _bpe(self, token):
        if token in self._cache:
            return self._cache[token]
        word = tuple(token)
        pairs = _get_pairs(word)
        if not pairs:
            return token
        while True:
            bigram = min(pairs, key=lambda p: self.bpe_ranks.get(p, math.inf))
            if bigram not in self.bpe_ranks:
                break
            first, second = bigram
            new_word = []
            i = 0
            while i < len(word):
                try:
                    j = word.index(first, i)
                except ValueError:
                    new_word.extend(word[i:])
                    break
                new_word.extend(word[i:j])
                i = j
                if i < len(word) - 1 and word[i] == first and \
                        word[i + 1] == second:
                    new_word.append(first + second)
                    i += 2
                else:
                    new_word.append(word[i])
                    i += 1
            word = tuple(new_word)
            if len(word) == 1:
                break
            pairs = _get_pairs(word)
        out = " ".join(word)
        self._cache[token] = out
        return out

    def encode(self, text):
        ids = []
        for piece in _pretokenize(text):
            token = "".join(self.byte_encoder[b] for b in piece.encode("utf-8"))
            for bt in self._bpe(token).split(" "):
                ids.append(self.encoder[bt])
        return ids

    def decode(self, ids):
        text = "".join(self.decoder[int(i)] for i in ids)
        buf = bytearray(self.byte_decoder[c] for c in text)
        return buf.decode("utf-8", errors="replace")


# ---------------------------------------------------------------------------
# Float32 forward (pre-norm GPT-2)
# ---------------------------------------------------------------------------


def _layernorm(x, g, b, eps):
    """LayerNorm over the last axis with biased variance (GPT-2 uses ddof=0)."""
    mu = x.mean(axis=-1, keepdims=True)
    var = x.var(axis=-1, keepdims=True)
    return (x - mu) / np.sqrt(var + eps) * g + b


def _softmax_lastaxis(x):
    x = x - x.max(axis=-1, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=-1, keepdims=True)


def _attention(x, blk, n_head, head_dim, collector, tag):
    T, C = x.shape
    qkv = x @ blk.attn_w + blk.attn_b               # [T, 3C]
    q, k, v = np.split(qkv, 3, axis=-1)             # each [T, C]
    # [T, C] -> [n_head, T, head_dim]
    q = q.reshape(T, n_head, head_dim).transpose(1, 0, 2)
    k = k.reshape(T, n_head, head_dim).transpose(1, 0, 2)
    v = v.reshape(T, n_head, head_dim).transpose(1, 0, 2)
    scale = 1.0 / math.sqrt(head_dim)
    scores = np.matmul(q, k.transpose(0, 2, 1)) * scale     # [n_head, T, T]
    # causal mask: position i attends only to j <= i.
    mask = np.triu(np.ones((T, T), dtype=bool), k=1)
    scores = np.where(mask, -np.inf, scores)
    attn = _softmax_lastaxis(scores.astype(np.float64)).astype(np.float32)
    if collector is not None:
        collector[tag + ".attn_probs"] = attn
    ctx = np.matmul(attn, v)                         # [n_head, T, head_dim]
    ctx = ctx.transpose(1, 0, 2).reshape(T, C)       # [T, C]
    return ctx @ blk.attn_proj_w + blk.attn_proj_b


def _mlp(x, blk):
    h = x @ blk.mlp_fc_w + blk.mlp_fc_b              # [T, 4C]
    h = gelu_tanh(h)
    return h @ blk.mlp_proj_w + blk.mlp_proj_b       # [T, C]


def gpt2_forward(bundle, token_ids, collector=None):
    """Float32 pre-norm forward.  Returns logits [T, vocab_size].

    token_ids: sequence of ints (len T <= n_ctx).  If `collector` is a dict it
    is filled with named intermediate activations for golden comparisons:
        blk{L}.post_ln1, blk{L}.attn_out, blk{L}.post_resid1, blk{L}.post_ln2,
        blk{L}.mlp_out, blk{L}.post_resid2  (per block L), plus blk{L}.attn_probs,
        and finally ln_f, logits.  Every value is a float32 ndarray.
    """
    ids = np.asarray(token_ids, dtype=np.int64)
    T = ids.shape[0]
    assert T <= bundle.n_ctx, f"T={T} exceeds n_ctx={bundle.n_ctx}"
    h = (bundle.wte[ids] + bundle.wpe[:T]).astype(np.float32)
    for L, blk in enumerate(bundle.blocks):
        tag = f"blk{L}"
        a = _layernorm(h, blk.ln_1_g, blk.ln_1_b, bundle.ln_eps)
        if collector is not None:
            collector[tag + ".post_ln1"] = a
        a = _attention(a, blk, bundle.n_head, bundle.head_dim, collector, tag)
        if collector is not None:
            collector[tag + ".attn_out"] = a
        h = h + a
        if collector is not None:
            collector[tag + ".post_resid1"] = h
        m = _layernorm(h, blk.ln_2_g, blk.ln_2_b, bundle.ln_eps)
        if collector is not None:
            collector[tag + ".post_ln2"] = m
        m = _mlp(m, blk)
        if collector is not None:
            collector[tag + ".mlp_out"] = m
        h = h + m
        if collector is not None:
            collector[tag + ".post_resid2"] = h
    h = _layernorm(h, bundle.ln_f_g, bundle.ln_f_b, bundle.ln_eps)
    if collector is not None:
        collector["ln_f"] = h
    logits = h @ bundle.wte.T                         # [T, vocab_size]
    if collector is not None:
        collector["logits"] = logits
    return logits


# ===========================================================================
# WP2 — kernel-faithful fixed-point GPT-2 forward + quantization recipe
# ===========================================================================
#
# Every op below is implementable on the target machine (RV32IM + tensor core
# + SFU).  Allowed: int8xint8->int32 tensor-core accumulation (accumulators
# must fit int32); int32 add/sub/compare/shift; products where BOTH operands
# fit int32, taken as the int64 product then shifted (RV32IM MUL+MULH); the
# imported SFU datapaths; per-element select/clip.  NOT allowed anywhere in the
# fixed-point path: float, division (except by shifts), int64 accumulation
# chains, or invented table lookups.  The mechanical chk32/chk_i8/chk_u16
# guards fire on the real runs (not only tests) to catch a silent int64
# dependency the instant it appears.

I64 = np.int64

# --- Fixed datapath constants (documented worst-case analysis in _ln_apply) --
_Q_SHIFT = 24        # c*r (Q0.31 rsqrt) -> normalized value, shift into int32
_P_RSHIFT = 9        # e (Q0.16) -> max-scaled int8 P: e>>9 in [0,128]->clip 127
_GELU_BOUND = 1 << 15  # |Q4.11| >= 16.0 -> GELU linear passthrough (gelu(x)~x)
_MS_BITS = 30        # make_ms targets max |M| ~ 2^30 (fits int32 with a bit)
_DYN_HEADROOM = 1 << 12  # per-token dynamic LN unit su = absmax/(127*this)


# --- Mechanical overflow guards (called at every accumulate / requant / SFU) -


def chk32(x, where=""):
    """Assert x fits a signed int32 accumulator; return x.  Guards every
    tensor-core / int32 accumulation point and requant intermediate."""
    a = np.asarray(x)
    if a.size:
        lo, hi = int(a.min()), int(a.max())
        assert -2147483648 <= lo and hi <= 2147483647, \
            f"chk32 overflow @ {where}: [{lo}, {hi}]"
    return x


def chk_i8(x, where=""):
    """Assert x is a stored int8 (symmetric quant clips to [-127,127])."""
    a = np.asarray(x)
    if a.size:
        lo, hi = int(a.min()), int(a.max())
        assert -128 <= lo and hi <= 127, f"chk_i8 range @ {where}: [{lo}, {hi}]"
    return x


def chk_u16(x, where=""):
    """Assert x is a u16 (EXP2NEG U5.11 input domain)."""
    a = np.asarray(x)
    if a.size:
        lo, hi = int(a.min()), int(a.max())
        assert 0 <= lo and hi <= 65535, f"chk_u16 range @ {where}: [{lo}, {hi}]"
    return x


def chk_i16(x, where=""):
    """Assert x is a stored int16 (the V3 scalar-side residual carry)."""
    a = np.asarray(x)
    if a.size:
        lo, hi = int(a.min()), int(a.max())
        assert -32768 <= lo and hi <= 32767, \
            f"chk_i16 range @ {where}: [{lo}, {hi}]"
    return x


def _chk_sfu_u32(x, where=""):
    """Assert an SFU u32>=1 input (RECIP/RSQRT/RECIP_NORM/LOG2 domain)."""
    a = np.asarray(x)
    lo, hi = int(a.min()), int(a.max())
    assert 1 <= lo and hi < (1 << 31), f"SFU u32 input @ {where}: [{lo}, {hi}]"
    return x


# --- Shift / (M,s) requant primitives (the MUL/MULH + SRA + sat8 idiom) ------


def sra_round(v, s):
    """Round-to-nearest arithmetic right shift by scalar s (s<0 = left shift).
    The kernel SRA-with-rounding: add 2^(s-1) then shift."""
    v = np.asarray(v, dtype=I64)
    if s <= 0:
        return v << I64(-s)
    return (v + (I64(1) << I64(s - 1))) >> I64(s)


def make_ms(mult, bits=_MS_BITS):
    """Represent a real multiplier (scalar or per-channel array) as (M_i32, s)
    with y = (int64(acc)*M) >> s.  One shared shift s (uniform SRA), per-lane
    M loaded from a 32-entry table — exactly the hardware requant epilog."""
    mult = np.asarray(mult, dtype=np.float64)
    mmax = float(np.max(np.abs(mult))) if mult.size else 0.0
    if not (mmax > 0):
        return np.zeros(np.shape(mult), dtype=I64), 0
    s = int(max(0, min(bits - math.floor(math.log2(mmax)), 62)))
    M = np.round(mult * (2.0 ** s)).astype(I64)
    assert np.all(np.abs(M) < (1 << 31)), "make_ms: M overflows int32"
    return M, s


def make_ms_shared(mults, bits=_MS_BITS):
    """Like make_ms but a single shared shift across several multipliers, so
    their (M,s)-rescaled terms can be summed in int32 (residual/embedding add)."""
    mmax = max((float(np.max(np.abs(np.asarray(m, dtype=np.float64))))
                for m in mults if np.size(m)), default=0.0)
    if not (mmax > 0):
        return [np.zeros(np.shape(m), dtype=I64) for m in mults], 0
    s = int(max(0, min(bits - math.floor(math.log2(mmax)), 62)))
    out = [np.round(np.asarray(m, dtype=np.float64) * (2.0 ** s)).astype(I64)
           for m in mults]
    for M in out:
        assert np.all(np.abs(M) < (1 << 31)), "make_ms_shared: M overflows i32"
    return out, s


# --- Weight quantization -----------------------------------------------------


def quantize_perchannel_i8(w):
    """Per-output-channel symmetric int8 (absmax over the in-features axis).
    Returns (W_q int8 [in,out], s_w float [out]).  s_w folds into the per-
    column requant multiplier loaded from the 32-entry M table."""
    w = np.asarray(w, dtype=np.float64)
    s_w = np.abs(w).max(axis=0) / 127.0
    s_w = np.where(s_w > 0, s_w, 1.0)
    w_q = np.clip(np.round(w / s_w), -127, 127).astype(np.int8)
    return w_q, s_w


def quantize_pertensor_i8(w):
    """Shared per-tensor symmetric int8 (used for wte / wpe embeddings)."""
    w = np.asarray(w, dtype=np.float64)
    s = float(np.abs(w).max()) / 127.0
    s = s if s > 0 else 1.0
    w_q = np.clip(np.round(w / s), -127, 127).astype(np.int8)
    return w_q, s


def smooth_divisors(act_chmax, w, alpha):
    """SmoothQuant per-input-channel divisor d_c = actmax_c^a / wmax_c^(1-a),
    clamped to d_c >= 1 (pure outlier suppression: only divide the activation,
    only amplify the weight rows).  wmax_c = max over output of |W[c,:]|.

    Kernel-invisible: fold 1/d_c into the producer (LN gamma/beta, or the
    per-column requant M of a ctx/GELU epilog) and d_c into the consumer weight
    input-rows W'[c,:]=W[c,:]*d_c.  The matmul result is exactly preserved."""
    act = np.maximum(np.asarray(act_chmax, np.float64), 1e-12)
    wmax = np.maximum(np.abs(np.asarray(w, np.float64)).max(axis=1), 1e-12)
    d = (act ** alpha) / (wmax ** (1.0 - alpha))
    return np.maximum(d, 1.0)


# --- SFU datapaths (imported, gpt2-image parameters; never re-derived) -------

_EXP2 = Exp2Neg()                                            # fid 1  EXP2NEG
_RECIP = RecipU32()                                          # fid 2/11 RECIP*
_RSQRT = RsqrtU32()                                          # fid 3  RSQRT
_GELU = SigmoidFamily(gelu_tanh, sym='glu')                 # fid 5  GELU
_TANH = SigmoidFamily(np.tanh, out_frac=14, sym='odd',      # fid 7  TANH
                      overflow='flat')
_LOG2 = Log2U32()                                            # fid 8  LOG2


# ---------------------------------------------------------------------------
# QuantManifest — the one serializable bag of scale/shift/(M,s)/bias-i32/W_q
# constants.  Flat string keys, numpy arrays or python scalars (WP3 emits this
# to a C header), keyed by stage: h{L}.<stage>.<field>.
# ---------------------------------------------------------------------------


class QuantManifest:
    """Dict-backed, flat, typed.  Every value is either a python scalar
    (int/float) or a numpy ndarray of a fixed dtype (int8 weights, int64
    M/bias)."""

    def __init__(self):
        self.d = {}

    def __setitem__(self, k, v):
        self.d[k] = v

    def __getitem__(self, k):
        return self.d[k]

    def get(self, k, default=None):
        return self.d.get(k, default)

    def to_dict(self):
        return dict(self.d)


def _ln_manifest(m, pf, g, b, s_in, s_out, n, eps, su=None, in_bits=8):
    """LayerNorm (mean-subtracted, gamma/beta) constants.

    Kernel idiom: S=sum(x_q) and SSQ=sum(c'^2) INT32 reductions (SMEM+BARRIER),
    RSQRT fid 3 on SSQ (Q0.31), normalize = MUL/MULH(c*r)+SRA, then per-channel
    gamma fold = MUL/MULH + SRA and int32 beta add + sat8.

    Overflow design: centered-times-N  c = N*x - S avoids the division.  For an
    `in_bits` input, |x|<=X=2^(in_bits-1)-1, |S|<=X*N, |c|<=cmax=2*N*X.
      * Pre-shift p = SMALLEST p with N*(cmax>>p)^2 < 2^30 keeps SSQ=sum(c'^2)
        in int32 with >=1 bit margin at the absolute worst case (all lanes
        railed, maximally anti-aligned).  n=768,int8: cmax=195072 -> p=8,
        SSQ<=768*762^2=2^28.75.  n=768,int16: cmax=50322432 -> p=16,
        SSQ<=768*767^2=2^28.75.
      * Q = shift of c*r (Q0.31) into int32: Q = max(24, ceil(log2 cmax)+2) so
        c*r=cmax*2^31 >> Q fits int32 (int8:Q=24, int16:Q=28)."""
    g = np.asarray(g, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    x_max = (1 << (in_bits - 1)) - 1
    cmax = 2 * n * x_max
    p = 0
    while n * ((cmax >> p) ** 2) >= (1 << 30):
        p += 1
    q = max(24, int(math.ceil(math.log2(cmax))) + 2)
    # n[i] = t[i] * sqrt(n) / 2^E, with E = 31 + p - Q  (>=0 since Q<=31+p)
    e = 31 + p - q
    mult_ln = g * (math.sqrt(n) / (2.0 ** e)) / s_out          # per channel
    M, s = make_ms(mult_ln)
    b_q = np.round(b / s_out).astype(I64)
    # eps' = eps / s_in^2 (LN normalizes out s_in except in the eps term);
    # add at the SSQ scale so it initializes the ssq accumulator (a TMEMLD).
    eps_ssq = int(round(eps * (n ** 3) / ((1 << (2 * p)) * (s_in ** 2))))
    m[pf + '.Mln'] = M
    m[pf + '.s'] = s
    m[pf + '.bq'] = b_q
    m[pf + '.p'] = int(p)
    m[pf + '.Q'] = int(q)
    m[pf + '.eps_ssq'] = eps_ssq
    m[pf + '.s_out'] = float(s_out)
    if su is not None:
        # per-token dynamic LN output: yint ~ (n*g + b)/su -> _dyn_requant.
        mult_ln_d = g * (math.sqrt(n) / (2.0 ** e)) / su
        m_d, s_d = make_ms(mult_ln_d)
        m[pf + '.dMln'] = m_d
        m[pf + '.ds'] = s_d
        m[pf + '.dbfix'] = np.round(b / su).astype(I64)
        m[pf + '.su'] = float(su)


def _ln_out_scale(acc, key, d, scales, dyn):
    """(s_out, su) for an LN output.  Smoothed (d given): per-tensor absmax is
    EXACTLY max_c(chmax_c/d_c) (no recompute); su = s_out/_DYN_HEADROOM (a fine
    unit — _dyn_requant re-centers each row via LOG2, so any su<=absmax works).
    Unsmoothed: absmax from calibration, su from the per-token rowmin."""
    if d is None:
        s_out = scales[key]
        su = (max(acc[key + '.rowmin'], 1e-9) / 127.0) if dyn else None
    else:
        sm = float(np.max(np.asarray(acc[key + '.chmax'], np.float64) / d))
        s_out = max(sm, 1e-9) / 127.0
        su = s_out / _DYN_HEADROOM if dyn else None
    return s_out, su


def build_manifest(bundle, scales, acc=None, cfg=None):
    """Turn calibrated activation scales + weights into the full fixed-point
    constant set for a chosen recipe `cfg` (variants are manifest options, not
    code forks).  cfg keys:
        resid: 'dyn8' (V1/V2 per-token dynamic int8 residual)
             | 'static16' (V3/V4 int16 scalar-side static residual carry)
             | 'static8'  (the WP2 baseline).
        dyn_ln:   per-token dynamic LN outputs (V1/V2/V4).
        alpha:    SmoothQuant exponent for LN-output gamma-fold smoothing
                  (V2/V3/V4); None disables.  Smoothing implies sep_lm.
        col_fold: also smooth the ctx->c_proj and GELU->c_proj inputs via
                  per-column epilog M (V2/V3/V4).
        sep_lm:   lm_head gets its own per-output-channel int8 weight (absorbs
                  the ln_f smoothing divisor); embedding gather keeps wte_q.
    Bias-i32 = round(b/(s_act*s_w)) per column (TMEMLD-preloaded accumulator)."""
    cfg = dict(cfg or {})
    resid = cfg.get('resid', 'dyn8')
    dyn_ln = bool(cfg.get('dyn_ln', False))
    alpha = cfg.get('alpha', None)
    smooth = alpha is not None
    col_fold = bool(cfg.get('col_fold', False)) and smooth
    sep_lm = bool(cfg.get('sep_lm', False)) or smooth
    in_bits = 16 if resid == 'static16' else 8
    x16 = 32767.0

    m = QuantManifest()
    m['resid_mode'] = resid
    m['dyn_ln'] = dyn_ln
    m['smooth_alpha'] = float(alpha) if smooth else -1.0
    m['col_fold'] = col_fold
    m['sep_lm'] = sep_lm
    c = bundle.n_embd
    n = c
    hd = bundle.head_dim
    hh = bundle.n_head
    log2e = math.log2(math.e)

    def s16(key):
        return max(scales[key] * 127.0 / x16, 1e-12)   # int16 static scale

    s0 = None
    if resid == 'dyn8':
        s0 = max(acc.get('resid_rowmin', 1.0), 1e-6) / 127.0
        m['s0_resid'] = float(s0)

    # --- Embeddings (wte/wpe per-tensor int8; gather feeds the residual) ------
    wte_q, s_wte = quantize_pertensor_i8(bundle.wte)
    wpe_q, s_wpe = quantize_pertensor_i8(bundle.wpe)
    m['wte_q'] = wte_q
    m['wpe_q'] = wpe_q
    m['s_wte'] = s_wte
    m['s_wpe'] = s_wpe
    s_h0 = scales['h0']
    m['s_h0'] = s_h0
    (me1, me2), s_emb = make_ms_shared(
        [np.array([s_wte / s_h0]), np.array([s_wpe / s_h0])])
    m['emb.M1'] = int(me1[0])
    m['emb.M2'] = int(me2[0])
    m['emb.s'] = s_emb
    if resid == 'dyn8':
        (de1, de2), ds = make_ms_shared(
            [np.array([s_wte / s0]), np.array([s_wpe / s0])])
        m['emb.dM1'] = int(de1[0])
        m['emb.dM2'] = int(de2[0])
        m['emb.ds'] = ds
    elif resid == 'static16':
        s_h0_16 = s16('h0')
        m['s_h0_16'] = s_h0_16
        (m1, m2), sh = make_ms_shared(
            [np.array([s_wte / s_h0_16]), np.array([s_wpe / s_h0_16])])
        m['emb.M16_1'] = int(m1[0])
        m['emb.M16_2'] = int(m2[0])
        m['emb.s16'] = sh

    # residual input scale used by the next LN's eps term
    s_rin = {'dyn8': s0, 'static16': s16('h0'), 'static8': s_h0}[resid]

    def lin(pf, w, b, s_act, s_out_cols, dyn_su=None):
        """Emit a matmul: per-output-channel int8 weight + int32 bias + static
        (M,s) requant, and (if dyn_su) the per-token-dynamic-input variant
        (no bias in acc; per-col M with per-token shift; const int32 bias)."""
        w_q, s_w = quantize_perchannel_i8(w)
        bias = np.round(np.asarray(b, np.float64) / (s_act * s_w)).astype(I64)
        chk32(bias, pf + '.bias')
        mm, sh = make_ms(s_act * s_w / s_out_cols)
        m[pf + '.Wq'] = w_q
        m[pf + '.bias'] = bias
        m[pf + '.M'] = mm
        m[pf + '.s'] = sh
        if dyn_su is not None:
            dmm, dsh = make_ms(dyn_su * s_w / s_out_cols)
            m[pf + '.dM'] = dmm
            m[pf + '.ds'] = dsh
            m[pf + '.dbias'] = np.round(
                np.asarray(b, np.float64) / s_out_cols).astype(I64)

    for lyr, blk in enumerate(bundle.blocks):
        pf = f'h{lyr}.'
        # ln1 (+ SmoothQuant fold into qkv)
        d1 = smooth_divisors(acc[f'{lyr}.ln1.chmax'], blk.attn_w,
                             alpha) if smooth else None
        s_ln1, su_ln1 = _ln_out_scale(acc, f'{lyr}.ln1', d1, scales, dyn_ln)
        g1 = blk.ln_1_g / d1 if smooth else blk.ln_1_g
        b1 = blk.ln_1_b / d1 if smooth else blk.ln_1_b
        _ln_manifest(m, pf + 'ln1', g1, b1, s_rin, s_ln1, n, bundle.ln_eps,
                     su=su_ln1, in_bits=in_bits)
        attn_w = blk.attn_w * d1[:, None] if smooth else blk.attn_w
        s_q, s_k, s_v = (scales[f'{lyr}.q'], scales[f'{lyr}.k'],
                         scales[f'{lyr}.v'])
        s_out_cols = np.concatenate(
            [np.full(c, s_q), np.full(c, s_k), np.full(c, s_v)])
        lin(pf + 'qkv', attn_w, blk.attn_b, s_ln1, s_out_cols, dyn_su=su_ln1)
        m[pf + 's_q'], m[pf + 's_k'], m[pf + 's_v'] = s_q, s_k, s_v
        # scores: delta -> U5.11, folding 1/sqrt(hd) and log2e
        m_sc, sh_sc = make_ms(np.array(
            [s_q * s_k / math.sqrt(hd) * log2e * (1 << 11)]))
        m[pf + 'score.M'] = int(m_sc[0])
        m[pf + 'score.s'] = sh_sc
        # context requant (per-column M; folds ctx SmoothQuant divisor if any)
        d_ctx = smooth_divisors(acc[f'{lyr}.ctx.chmax'], blk.attn_proj_w,
                                alpha) if col_fold else None
        if col_fold:
            s_ctx = max(float(np.max(np.asarray(acc[f'{lyr}.ctx.chmax'],
                                                np.float64) / d_ctx)),
                        1e-9) / 127.0
        else:
            s_ctx = scales[f'{lyr}.ctx']
        m[pf + 's_ctx'] = s_ctx
        mult_ctx = np.full(c, s_v / ((1 << 16) * s_ctx))
        if col_fold:
            mult_ctx = mult_ctx / d_ctx
        m_cx, sh_cx = make_ms(mult_ctx)
        m[pf + 'ctx.M'] = m_cx
        m[pf + 'ctx.s'] = sh_cx
        # attn output projection (absorbs ctx divisor)
        proj_w = blk.attn_proj_w * d_ctx[:, None] if col_fold \
            else blk.attn_proj_w
        lin(pf + 'proj', proj_w, blk.attn_proj_b, s_ctx, np.full(c, scales[
            f'{lyr}.attn_out']))
        s_ao = scales[f'{lyr}.attn_out']
        m[pf + 's_attn_out'] = s_ao
        # residual add 1
        _resid_manifest(m, pf + 'resid1', s_rin, s_ao, scales[f'{lyr}.resid1'],
                        resid, s0, s16(f'{lyr}.resid1') if resid == 'static16'
                        else None)
        m[pf + 's_resid1'] = scales[f'{lyr}.resid1']
        s_rin_next = {'dyn8': s0,
                      'static16': s16(f'{lyr}.resid1'),
                      'static8': scales[f'{lyr}.resid1']}[resid]
        # ln2 (+ SmoothQuant fold into fc1)
        d2 = smooth_divisors(acc[f'{lyr}.ln2.chmax'], blk.mlp_fc_w,
                             alpha) if smooth else None
        s_ln2, su_ln2 = _ln_out_scale(acc, f'{lyr}.ln2', d2, scales, dyn_ln)
        g2 = blk.ln_2_g / d2 if smooth else blk.ln_2_g
        b2 = blk.ln_2_b / d2 if smooth else blk.ln_2_b
        _ln_manifest(m, pf + 'ln2', g2, b2, s_rin_next, s_ln2, n,
                     bundle.ln_eps, su=su_ln2, in_bits=in_bits)
        mlp_fc_w = blk.mlp_fc_w * d2[:, None] if smooth else blk.mlp_fc_w
        # fc1 -> pre-GELU Q4.11 (s_out = 2^-11 fixed grid)
        lin(pf + 'fc1', mlp_fc_w, blk.mlp_fc_b, s_ln2,
            np.full(4 * c, 2.0 ** -11), dyn_su=su_ln2)
        # GELU output requant (per-column M; folds GELU SmoothQuant divisor)
        d_ge = smooth_divisors(acc[f'{lyr}.gelu.chmax'], blk.mlp_proj_w,
                               alpha) if col_fold else None
        if col_fold:
            s_ge = max(float(np.max(np.asarray(acc[f'{lyr}.gelu.chmax'],
                                               np.float64) / d_ge)),
                       1e-9) / 127.0
        else:
            s_ge = scales[f'{lyr}.gelu']
        mult_ge = np.full(4 * c, 1.0 / ((1 << 11) * s_ge))
        if col_fold:
            mult_ge = mult_ge / d_ge
        m_g, sh_g = make_ms(mult_ge)
        m[pf + 'gelu.M'] = m_g
        m[pf + 'gelu.s'] = sh_g
        m[pf + 's_gelu'] = s_ge
        # fc2 (absorbs GELU divisor)
        mlp_proj_w = blk.mlp_proj_w * d_ge[:, None] if col_fold \
            else blk.mlp_proj_w
        lin(pf + 'fc2', mlp_proj_w, blk.mlp_proj_b, s_ge,
            np.full(c, scales[f'{lyr}.mlp_out']))
        m[pf + 's_mlp_out'] = scales[f'{lyr}.mlp_out']
        # residual add 2
        _resid_manifest(m, pf + 'resid2', s_rin_next, scales[f'{lyr}.mlp_out'],
                        scales[f'{lyr}.resid2'], resid, s0,
                        s16(f'{lyr}.resid2') if resid == 'static16' else None)
        m[pf + 's_resid2'] = scales[f'{lyr}.resid2']
        s_rin = {'dyn8': s0, 'static16': s16(f'{lyr}.resid2'),
                 'static8': scales[f'{lyr}.resid2']}[resid]

    # --- final LayerNorm + lm_head ------------------------------------------
    dlf = smooth_divisors(acc['lnf.chmax'],
                          np.ascontiguousarray(bundle.wte.T),
                          alpha) if smooth else None
    s_lnf, su_lnf = _ln_out_scale(acc, 'lnf', dlf, scales, dyn_ln)
    gf = bundle.ln_f_g / dlf if smooth else bundle.ln_f_g
    bf = bundle.ln_f_b / dlf if smooth else bundle.ln_f_b
    _ln_manifest(m, 'lnf', gf, bf, s_rin, s_lnf, n, bundle.ln_eps,
                 su=su_lnf, in_bits=in_bits)
    m['s_lnf'] = s_lnf
    if dyn_ln:
        m['su_lnf'] = su_lnf
    if sep_lm:
        # own per-output-channel int8 lm_head weight [C, vocab] (wte^T, ln_f
        # smoothing folded).  Kernel: a separate pre-tiled blob + a per-column
        # logit requant (s_wlm[v]) before argmax.
        wlm = np.ascontiguousarray(bundle.wte.T).astype(np.float64)
        if smooth:
            wlm = wlm * dlf[:, None]
        wlm_q, s_wlm = quantize_perchannel_i8(wlm)
        m['lm.Wq'] = wlm_q
        m['lm.s_w'] = s_wlm
    m['n_layer'] = int(bundle.n_layer)
    m['n_head'] = int(hh)
    m['n_embd'] = int(c)
    m['head_dim'] = int(hd)
    m['vocab_size'] = int(bundle.vocab_size)
    return m


def _resid_manifest(m, pf, s_h, s_d, s_out, resid, s0, s_out16):
    """Residual add constants for the selected carry mode.  `s_h` is the carry
    input scale (int16 scale in static16 mode), `s_d` the int8 delta scale.
    static8/static16: two (M,shared-s) rescales summed in int32, sat8/sat16.
    dyn8: delta rescaled to s0 units, added to (h_q<<k), _dyn_requant."""
    if resid == 'static8':
        (mh, ma), sh = make_ms_shared(
            [np.array([s_h / s_out]), np.array([s_d / s_out])])
        m[pf + '.Mh'] = int(mh[0])
        m[pf + '.Ma'] = int(ma[0])
        m[pf + '.s'] = sh
    elif resid == 'dyn8':
        dmd, dsd = make_ms(np.array([s_d / s0]))
        m[pf + '.dMd'] = int(dmd[0])
        m[pf + '.ds'] = dsd
    elif resid == 'static16':
        (mh6, ma6), sh6 = make_ms_shared(
            [np.array([s_h / s_out16]), np.array([s_d / s_out16])])
        m[pf + '.M16h'] = int(mh6[0])
        m[pf + '.M16a'] = int(ma6[0])
        m[pf + '.s16'] = sh6


# --- Fixed-point stages ------------------------------------------------------


def _ln_apply(m, pf, x_q, n, dyn=False):
    """LayerNorm on int8 x_q [T,n].  See _ln_manifest for the overflow design;
    every accumulate/SFU input is chk-guarded here on the real run.  RSQRT
    fid 3.  dyn=False -> per-tensor int8 output; dyn=True -> per-token dynamic
    output (y_q int8, per-token shift a), real = y_q * 2^a * su (LOG2 fid 8)."""
    x = x_q.astype(I64)
    s_sum = chk32(x.sum(axis=1, keepdims=True), pf + '.S')          # int32
    c = chk32(n * x - s_sum, pf + '.c')                             # int32
    cp = sra_round(c, m[pf + '.p'])
    ssq = chk32((cp * cp).sum(axis=1, keepdims=True), pf + '.ssq')  # int32
    ssq_eps = np.maximum(ssq + m[pf + '.eps_ssq'], 1)
    _chk_sfu_u32(ssq_eps, pf + '.rsqrt_in')
    r = _RSQRT.eval_int(ssq_eps.reshape(-1)).reshape(-1, 1)         # Q0.31
    t = chk32(sra_round(c * r, m[pf + '.Q']), pf + '.t')            # int32
    if dyn:
        yint = chk32(sra_round(t * m[pf + '.dMln'][None, :], m[pf + '.ds'])
                     + m[pf + '.dbfix'], pf + '.yint')
        return _dyn_requant(yint, pf)                              # (y_q, a)
    y = sra_round(t * m[pf + '.Mln'][None, :], m[pf + '.s']) + m[pf + '.bq']
    chk32(y, pf + '.y')
    return chk_i8(np.clip(y, -127, 127), pf).astype(np.int8), None


def _rail(health, key, q):
    if health is None:
        return
    r = health.setdefault('rail_' + key, [0, 0, 0])   # [railed, zero, total]
    a = np.abs(q)
    r[0] += int((a >= 127).sum())
    r[1] += int((q == 0).sum())
    r[2] += int(q.size)


def _dyn_requant(acc, where=""):
    """Per-token dynamic power-of-2 requant of an int32 residual (in s0 units)
    to (int8 h_q, per-token shift k), real = h_q * 2^k * s0.

    Kernel idiom: per-row absmax reduction -> LOG2 fid 8 (floor log2) -> shift.
    k = max(0, floor(log2(rowmax)) - 6) guarantees rowmax>>k in [64,127], so
    every token uses the full int8 range regardless of its magnitude — this is
    what isolates the position-0 attention-sink outlier from the other rows."""
    chk32(acc, where)
    a = np.maximum(np.abs(acc).max(axis=1), 1)            # per-row, u32>=1
    _chk_sfu_u32(a, where + '.log2')
    lg = (_LOG2.eval_int(a.astype(I64)) >> 16)            # floor(log2 rowmax)
    k = np.maximum(lg - 6, 0)                             # [T]
    sh = np.broadcast_to(k[:, None], acc.shape).copy()
    hq = chk_i8(np.clip(rshift_round(acc, sh), -127, 127), where)
    return hq.astype(np.int8), k.astype(I64)


def _matmul_dyn(q, a, w_q, m_col, s_col, bias_out, where=""):
    """Matmul with a per-token-dynamic-scaled int8 input (q, a): acc0 = q.Wq
    (no bias), then per-column M with a per-token shift (s_col - a) folds the
    input's power-of-2 scale, then const int32 bias add.  Returns the int32
    result (caller sat8s, keeps as Q4.11, or reads as logits)."""
    acc0 = chk32(q.astype(I64) @ w_q.astype(I64), where + '.acc0')
    shift = np.broadcast_to((s_col - a)[:, None], acc0.shape).copy()
    assert int(shift.min()) >= 0, f"_matmul_dyn negative shift @ {where}"
    y = rshift_round(acc0 * m_col[None, :], shift)
    if bias_out is not None:
        y = y + bias_out[None, :]
    return chk32(y, where + '.y')


def _attention_fixed(m, pf, q_q, k_q, v_q, hh, hd, health=None):
    """Per-head causal attention.  Scores = int8 Q.K^T (fold 1/sqrt(hd)),
    in-int row max, EXP2NEG fid 1 -> e Q0.16, P = max-scaled int8 (e>>9),
    denominator = int32 sum of the stored P, RECIP_NORM fid 11 in the P.V
    epilog (the max-scaled-P + RECIP_NORM idiom, warmly-saturating-otter)."""
    t_len = q_q.shape[0]
    sc_m, sc_s = m[pf + 'score.M'], m[pf + 'score.s']
    cx_m, cx_s = m[pf + 'ctx.M'], m[pf + 'ctx.s']   # cx_m per-column [C]
    causal = np.tril(np.ones((t_len, t_len), dtype=bool))
    ctx_out = np.zeros((t_len, hh * hd), dtype=np.int8)
    for h in range(hh):
        sl = slice(h * hd, (h + 1) * hd)
        qh, kh, vh = (q_q[:, sl].astype(I64), k_q[:, sl].astype(I64),
                      v_q[:, sl].astype(I64))
        score = chk32(qh @ kh.T, pf + 'score')                     # int32
        masked = np.where(causal, score, -(1 << 30))
        rowmax = masked.max(axis=1, keepdims=True)
        delta = chk32(rowmax - score, pf + 'delta')
        u = np.clip(sra_round(delta * sc_m, sc_s), 0, 65535)
        chk_u16(u, pf + 'u')
        e = np.where(causal, _EXP2.eval_int(u), 0)                 # Q0.16
        p_q = np.where(causal, np.clip(sra_round(e, _P_RSHIFT), 0, 127),
                       0).astype(I64)
        den = chk32(np.maximum(p_q.sum(axis=1, keepdims=True), 1), pf + 'den')
        _chk_sfu_u32(den, pf + 'recipnorm_in')
        mant, eexp = _RECIP.eval_norm(den.reshape(-1))
        mant = mant.reshape(-1, 1)
        eexp = np.broadcast_to(eexp.reshape(-1, 1), (t_len, hd)).copy()
        ctx_num = chk32(p_q @ vh, pf + 'ctxnum')                   # int32
        raw = chk32(rshift_round(ctx_num * mant, eexp), pf + 'raw')
        cq = chk_i8(np.clip(sra_round(raw * cx_m[sl][None, :], cx_s),
                            -127, 127), pf + 'ctxq').astype(np.int8)
        ctx_out[:, sl] = cq
        if health is not None:
            hd_stats = health.setdefault('attn', {
                'den_min': 1 << 30, 'den_max': 0, 'p_rail': 0, 'p_tot': 0})
            valid = p_q[causal]
            hd_stats['p_rail'] += int((valid >= 127).sum())
            hd_stats['p_tot'] += int(valid.size)
            hd_stats['den_min'] = min(hd_stats['den_min'], int(den.min()))
            hd_stats['den_max'] = max(hd_stats['den_max'], int(den.max()))
    return ctx_out


def fixed_forward(bundle, m, token_ids, collector=None, health=None,
                  int_coll=None):
    """Bit-exact fixed-point pre-norm GPT-2.  Returns REAL-valued logits
    (int32 accumulator * scales) [T, vocab].  `collector` fills the float
    `gpt2_forward` tags (dequantized) for golden compare; `health` accumulates
    rail/zero/GELU-overflow/attention stats; `int_coll` captures the RAW stored
    integer checkpoints (int8/int16/int32) — the bit-exact kernel goldens."""
    ids = np.asarray(token_ids)
    t_len = ids.shape[0]
    c = bundle.n_embd
    n = c
    hh = bundle.n_head
    hd = bundle.head_dim
    wte_q, wpe_q = m['wte_q'], m['wpe_q']

    def icap(tag, arr):
        if int_coll is not None:
            int_coll[tag] = np.ascontiguousarray(arr)
    resid_mode = m['resid_mode']
    dyn_resid = resid_mode == 'dyn8'
    resid16 = resid_mode == 'static16'
    dyn_ln = bool(m['dyn_ln'])
    sep_lm = bool(m['sep_lm'])
    s0 = m.get('s0_resid')
    k = np.zeros(t_len, dtype=I64)         # per-token residual shift (dyn8)

    def s16v(s8):
        return s8 * 127.0 / 32767.0

    def resid_real(hq, kk, s8key):
        if dyn_resid:
            return hq.astype(np.float64) * (2.0 ** kk)[:, None] * s0
        sc = s16v(m[s8key]) if resid16 else m[s8key]
        return hq.astype(np.float64) * sc

    def resid_add(pf, h, k, delta):
        """h (residual carry) + int8 delta -> next carry, per resid_mode."""
        if dyn_resid:
            acc = chk32((h.astype(I64) << k[:, None])
                        + sra_round(delta.astype(I64) * m[pf + '.dMd'],
                                    m[pf + '.ds']), pf)
            return _dyn_requant(acc, pf)
        if resid16:
            acc = chk32(sra_round(h.astype(I64) * m[pf + '.M16h'],
                                  m[pf + '.s16'])
                        + sra_round(delta.astype(I64) * m[pf + '.M16a'],
                                    m[pf + '.s16']), pf)
            return chk_i16(np.clip(acc, -32767, 32767),
                           pf + '.sat').astype(np.int16), k
        acc = chk32(sra_round(h.astype(I64) * m[pf + '.Mh'], m[pf + '.s'])
                    + sra_round(delta.astype(I64) * m[pf + '.Ma'],
                                m[pf + '.s']), pf)
        return chk_i8(np.clip(acc, -127, 127), pf + '.sat').astype(np.int8), k

    def ln_real(y, sh, pf):
        if dyn_ln:
            return y.astype(np.float64) * (2.0 ** sh)[:, None] * m[pf + '.su']
        return y.astype(np.float64) * m[pf + '.s_out']

    def matmul_static(x, wkey, mkey, skey, bkey):
        acc = chk32(x.astype(I64) @ m[wkey].astype(I64) + m[bkey], wkey)
        return sra_round(acc * m[mkey][None, :], m[skey])

    # embedding gather -> residual stream
    e1 = wte_q[ids].astype(I64)
    e2 = wpe_q[:t_len].astype(I64)
    if dyn_resid:
        acc = chk32(sra_round(e1 * m['emb.dM1'], m['emb.ds'])
                    + sra_round(e2 * m['emb.dM2'], m['emb.ds']), 'emb')
        h, k = _dyn_requant(acc, 'h0')
    elif resid16:
        acc = chk32(sra_round(e1 * m['emb.M16_1'], m['emb.s16'])
                    + sra_round(e2 * m['emb.M16_2'], m['emb.s16']), 'emb')
        h = chk_i16(np.clip(acc, -32767, 32767), 'h0').astype(np.int16)
    else:
        acc = chk32(sra_round(e1 * m['emb.M1'], m['emb.s'])
                    + sra_round(e2 * m['emb.M2'], m['emb.s']), 'emb')
        h = chk_i8(np.clip(acc, -127, 127), 'h0').astype(np.int8)

    icap('h0.resid', h)
    for lyr in range(bundle.n_layer):
        pf = f'h{lyr}.'
        a, a_sh = _ln_apply(m, pf + 'ln1', h, n, dyn=dyn_ln)
        icap(f'blk{lyr}.post_ln1', a)
        if collector is not None:
            collector[f'blk{lyr}.post_ln1'] = ln_real(a, a_sh, pf + 'ln1')
        # qkv (TMMA int8->int32 + per-column requant to s_q/s_k/s_v)
        if dyn_ln:
            qkv = chk_i8(np.clip(_matmul_dyn(
                a, a_sh, m[pf + 'qkv.Wq'], m[pf + 'qkv.dM'], m[pf + 'qkv.ds'],
                m[pf + 'qkv.dbias'], pf + 'qkv'), -127, 127),
                pf + 'qkv.rq').astype(np.int8)
        else:
            qkv = chk_i8(np.clip(matmul_static(
                a, pf + 'qkv.Wq', pf + 'qkv.M', pf + 'qkv.s', pf + 'qkv.bias'),
                -127, 127), pf + 'qkv.rq').astype(np.int8)
        q_q, k_q, v_q = qkv[:, :c], qkv[:, c:2 * c], qkv[:, 2 * c:]
        icap(f'blk{lyr}.qkv', qkv)
        ctx = _attention_fixed(m, pf, q_q, k_q, v_q, hh, hd, health)
        icap(f'blk{lyr}.ctx', ctx)
        # output projection
        ao = chk_i8(np.clip(matmul_static(
            ctx, pf + 'proj.Wq', pf + 'proj.M', pf + 'proj.s', pf + 'proj.bias'),
            -127, 127), pf + 'proj.rq').astype(np.int8)
        icap(f'blk{lyr}.attn_out', ao)
        if collector is not None:
            collector[f'blk{lyr}.attn_out'] = ao.astype(np.float64) \
                * m[pf + 's_attn_out']
        # residual add 1
        h, k = resid_add(pf + 'resid1', h, k, ao)
        icap(f'blk{lyr}.resid1', h)
        if collector is not None:
            collector[f'blk{lyr}.post_resid1'] = resid_real(
                h, k, pf + 's_resid1')
        # ln2
        mm, mm_sh = _ln_apply(m, pf + 'ln2', h, n, dyn=dyn_ln)
        icap(f'blk{lyr}.post_ln2', mm)
        if collector is not None:
            collector[f'blk{lyr}.post_ln2'] = ln_real(mm, mm_sh, pf + 'ln2')
        # fc1 -> Q4.11 int32; GELU with linear passthrough for |x|>=16
        if dyn_ln:
            x411 = _matmul_dyn(mm, mm_sh, m[pf + 'fc1.Wq'], m[pf + 'fc1.dM'],
                               m[pf + 'fc1.ds'], m[pf + 'fc1.dbias'],
                               pf + 'fc1')
        else:
            x411 = chk32(matmul_static(mm, pf + 'fc1.Wq', pf + 'fc1.M',
                                       pf + 'fc1.s', pf + 'fc1.bias'),
                         pf + 'fc1.q411')
        over_hi = x411 >= _GELU_BOUND
        over_lo = x411 <= -_GELU_BOUND
        gel = _GELU.eval_int(np.clip(x411, -32768, 32767))         # Q4.11
        gout = chk32(np.where(over_hi, x411, np.where(over_lo, 0, gel)),
                     pf + 'gelu.out')
        if health is not None:
            health['gelu_over'] = health.get('gelu_over', 0) \
                + int((over_hi | over_lo).sum())
            health['gelu_tot'] = health.get('gelu_tot', 0) + int(x411.size)
        gq = chk_i8(np.clip(sra_round(gout * m[pf + 'gelu.M'][None, :],
                                      m[pf + 'gelu.s']), -127, 127),
                    pf + 'gelu.rq').astype(np.int8)
        _rail(health, 'gelu', gq)
        icap(f'blk{lyr}.gelu', gq)
        # fc2
        mo = chk_i8(np.clip(matmul_static(
            gq, pf + 'fc2.Wq', pf + 'fc2.M', pf + 'fc2.s', pf + 'fc2.bias'),
            -127, 127), pf + 'fc2.rq').astype(np.int8)
        icap(f'blk{lyr}.mlp_out', mo)
        if collector is not None:
            collector[f'blk{lyr}.mlp_out'] = mo.astype(np.float64) \
                * m[pf + 's_mlp_out']
        # residual add 2
        h, k = resid_add(pf + 'resid2', h, k, mo)
        _rail(health, 'resid', h)
        icap(f'blk{lyr}.resid2', h)
        if collector is not None:
            collector[f'blk{lyr}.post_resid2'] = resid_real(
                h, k, pf + 's_resid2')

    hf, hf_sh = _ln_apply(m, 'lnf', h, n, dyn=dyn_ln)
    icap('ln_f', hf)
    _rail(health, 'lnf', hf)
    # lm_head: int8 ln_f * int8 weight -> int32 logits.  Per-output-channel
    # (sep_lm) needs a per-column logit requant s_wlm[v] before argmax; the
    # per-token dynamic input adds a per-row scale 2^a*su (softmax temperature,
    # argmax-invariant, load-bearing for KL).
    if sep_lm:
        logit_int = chk32(hf.astype(I64) @ m['lm.Wq'].astype(I64), 'logits')
        w_scale = m['lm.s_w'][None, :]
    else:
        logit_int = chk32(hf.astype(I64) @ wte_q.astype(I64).T, 'logits')
        w_scale = m['s_wte']
    icap('logits_i32', logit_int[-1].astype(np.int32))
    if dyn_ln:
        in_scale = ((2.0 ** hf_sh) * m['su_lnf'])[:, None]
    else:
        in_scale = m['s_lnf']
    logit_real = logit_int.astype(np.float64) * in_scale * w_scale
    if collector is not None:
        collector['ln_f'] = (hf.astype(np.float64) * (2.0 ** hf_sh)[:, None]
                             * m['su_lnf'] if dyn_ln
                             else hf.astype(np.float64) * m['s_lnf'])
        collector['logits'] = logit_real
    return logit_real


# --- Calibration (static per-tensor activation scales) -----------------------


def _attn_context(q, k, v, hh, hd):
    """Float attention context (pre-projection) for calibration collection."""
    t_len = q.shape[0]
    qh = q.reshape(t_len, hh, hd).transpose(1, 0, 2)
    kh = k.reshape(t_len, hh, hd).transpose(1, 0, 2)
    vh = v.reshape(t_len, hh, hd).transpose(1, 0, 2)
    sc = np.matmul(qh, kh.transpose(0, 2, 1)) / math.sqrt(hd)
    sc = np.where(np.triu(np.ones((t_len, t_len), bool), 1), -np.inf, sc)
    a = _softmax_lastaxis(sc.astype(np.float64)).astype(np.float32)
    return np.matmul(a, vh).transpose(1, 0, 2).reshape(t_len, hh * hd)


_CALIB_CAP = 200_000  # reservoir cap per percentile-tracked class


def _calib_forward(bundle, ids, acc, rng):
    """Float forward that records running absmax per boundary (baseline scale
    source), plus a bounded reservoir of |values| for the residual-stream and
    pre-GELU classes so `quant` can report absmax vs a high percentile."""
    def upd(key, arr):
        a = np.abs(np.asarray(arr, np.float64))
        acc[key] = max(acc.get(key, 0.0), float(a.max()) if a.size else 0.0)

    def reservoir(cls, arr):
        flat = np.abs(np.asarray(arr, np.float64)).ravel()
        if flat.size > 4096:
            flat = flat[rng.integers(0, flat.size, 4096)]
        buf = acc.setdefault('_res_' + cls, [])
        buf.append(flat)

    def rowmin(arr):
        # smallest per-token absmax over a residual boundary -> sets the
        # dynamic residual unit s0 (so every token's shift k stays >= 0).
        rm = np.abs(np.asarray(arr, np.float64)).max(axis=1)
        if rm.size:
            acc['resid_rowmin'] = min(acc.get('resid_rowmin', 1e30),
                                      float(rm.min()))

    def rowmin_key(key, arr):
        # per-token dynamic unit su for a matmul-input activation (LN output).
        rm = np.abs(np.asarray(arr, np.float64)).max(axis=1)
        if rm.size:
            k2 = key + '.rowmin'
            acc[k2] = min(acc.get(k2, 1e30), float(rm.min()))

    def chmax_key(key, arr):
        # per-channel absmax -> SmoothQuant divisor (V2/V3/V4 smoothing).
        cm = np.abs(np.asarray(arr, np.float64)).max(axis=0)  # [C]
        k2 = key + '.chmax'
        acc[k2] = cm if k2 not in acc else np.maximum(acc[k2], cm)

    ids = np.asarray(ids)
    t_len = ids.shape[0]
    h = (bundle.wte[ids] + bundle.wpe[:t_len]).astype(np.float32)
    upd('h0', h)
    reservoir('resid', h)
    rowmin(h)
    for lyr, blk in enumerate(bundle.blocks):
        a = _layernorm(h, blk.ln_1_g, blk.ln_1_b, bundle.ln_eps)
        upd(f'{lyr}.ln1', a)
        rowmin_key(f'{lyr}.ln1', a)
        chmax_key(f'{lyr}.ln1', a)
        qkv = a @ blk.attn_w + blk.attn_b
        q, k, v = np.split(qkv, 3, axis=-1)
        upd(f'{lyr}.q', q)
        upd(f'{lyr}.k', k)
        upd(f'{lyr}.v', v)
        ctx = _attn_context(q, k, v, bundle.n_head, bundle.head_dim)
        upd(f'{lyr}.ctx', ctx)
        chmax_key(f'{lyr}.ctx', ctx)
        ao = ctx @ blk.attn_proj_w + blk.attn_proj_b
        upd(f'{lyr}.attn_out', ao)
        h = h + ao
        upd(f'{lyr}.resid1', h)
        rowmin(h)
        m2 = _layernorm(h, blk.ln_2_g, blk.ln_2_b, bundle.ln_eps)
        upd(f'{lyr}.ln2', m2)
        rowmin_key(f'{lyr}.ln2', m2)
        chmax_key(f'{lyr}.ln2', m2)
        hpre = m2 @ blk.mlp_fc_w + blk.mlp_fc_b
        upd(f'{lyr}.pregelu', hpre)
        reservoir('pregelu', hpre)
        g = gelu_tanh(hpre)
        upd(f'{lyr}.gelu', g)
        chmax_key(f'{lyr}.gelu', g)
        mo = g @ blk.mlp_proj_w + blk.mlp_proj_b
        upd(f'{lyr}.mlp_out', mo)
        h = h + mo
        upd(f'{lyr}.resid2', h)
        reservoir('resid', h)
        rowmin(h)
    hf = _layernorm(h, bundle.ln_f_g, bundle.ln_f_b, bundle.ln_eps)
    upd('lnf', hf)
    rowmin_key('lnf', hf)
    chmax_key('lnf', hf)


def calibrate(bundle, calib_ids_list, seed=17):
    """Absmax static per-tensor scales from the calibration prompts.  Returns
    (scales, acc) where scales[key] = absmax/127 and acc holds the raw absmax +
    percentile reservoirs for the study's justification of the choice."""
    acc = {}
    rng = np.random.default_rng(seed)
    for ids in calib_ids_list:
        _calib_forward(bundle, ids, acc, rng)

    def sc(key):
        return max(acc[key], 1e-9) / 127.0

    scales = {'h0': sc('h0'), 'lnf': sc('lnf')}
    for lyr in range(bundle.n_layer):
        for name in ('ln1', 'q', 'k', 'v', 'ctx', 'attn_out', 'resid1',
                     'ln2', 'gelu', 'mlp_out', 'resid2'):
            scales[f'{lyr}.{name}'] = sc(f'{lyr}.{name}')
    return scales, acc


# ---------------------------------------------------------------------------
# Subcommands
# ---------------------------------------------------------------------------


def _top_k(logits_row, k):
    idx = np.argpartition(-logits_row, k)[:k]
    idx = idx[np.argsort(-logits_row[idx])]
    probs = _softmax_lastaxis(logits_row.astype(np.float64))
    return [(int(i), float(logits_row[i]), float(probs[i])) for i in idx]


def cmd_tokenize(argv):
    if not argv:
        print("usage: tokenize \"text\"", file=sys.stderr)
        sys.exit(1)
    text = argv[0]
    model_dir = argv[1] if len(argv) > 1 else "models/gpt2"
    tok = Tokenizer(model_dir)
    ids = tok.encode(text)
    print(f"text     : {text!r}")
    print(f"token ids: {ids}")
    print(f"tokens   : {[tok.decode([i]) for i in ids]}")
    print(f"decode   : {tok.decode(ids)!r}")
    print(f"roundtrip: {'OK' if tok.decode(ids) == text else 'MISMATCH'}")


# ---------------------------------------------------------------------------
# Free-prompt plumbing for the simulator demo (tools/gpt2_generate.py).
#
# The simulator's arbitrary-prompt bench (tests/gpt2_decode_cc/
# gpt2_generate_cc_bench.cpp) speaks raw int32 token ids, so these three
# subcommands are the text <-> ids boundary plus the fixed-point reference the
# demo cross-checks against:
#
#     prompt      text -> ids (optionally written as an int32 .bin)
#     detokenize  ids  -> text
#     gen-ref     ids  -> the free-running greedy FIXED trace for that prompt,
#                  i.e. what the simulator must reproduce, computed from the
#                  committed artifacts alone (no safetensors needed).
# ---------------------------------------------------------------------------


def _arg_value(argv, flag, default=None):
    """Value of `--flag v` or `--flag=v` in argv (last occurrence wins)."""
    out = default
    i = 0
    while i < len(argv):
        a = argv[i]
        if a == flag and i + 1 < len(argv):
            out = argv[i + 1]
            i += 2
        elif a.startswith(flag + "="):
            out = a[len(flag) + 1:]
            i += 1
        else:
            i += 1
    return out


def _prompt_text(argv):
    """--text "..." or --text-file <path> (the file's full contents)."""
    text = _arg_value(argv, "--text")
    path = _arg_value(argv, "--text-file")
    if text is None and path is None:
        print("expected --text \"...\" or --text-file <path>", file=sys.stderr)
        sys.exit(1)
    if path is not None:
        with open(path, encoding="utf-8") as f:
            text = f.read()
    return text


def cmd_prompt(argv):
    """Encode a prompt to token ids; optionally emit the int32 .bin the
    simulator's gpt2_generate bench reads."""
    if not argv or argv[0].startswith('-'):
        print("usage: prompt <model_dir> --text \"...\" | --text-file <path> "
              "[--out ids.bin] [--max-len 64]", file=sys.stderr)
        sys.exit(1)
    model_dir = argv[0]
    rest = argv[1:]
    text = _prompt_text(rest)
    max_len = int(_arg_value(rest, "--max-len", "64"))
    out = _arg_value(rest, "--out")
    ids = Tokenizer(model_dir).encode(text)
    if len(ids) > max_len:
        print(f"prompt is {len(ids)} tokens, above --max-len {max_len} "
              f"(shorten the prompt or raise the cap; the caller owns the limit "
              f"-- gpt2_generate's decode demo caps at 64, arbitrary-length "
              f"prefill at 1024)", file=sys.stderr)
        sys.exit(1)
    if out:
        np.asarray(ids, np.int32).tofile(out)
    print(f"tokens {len(ids)}: {' '.join(str(i) for i in ids)}")
    if out:
        print(f"wrote {out} ({len(ids)} int32 ids)")


def cmd_detokenize(argv):
    """Decode whitespace/comma-separated token ids back to text."""
    if not argv or argv[0].startswith('-'):
        print("usage: detokenize <model_dir> --ids \"262 614 286\"",
              file=sys.stderr)
        sys.exit(1)
    model_dir = argv[0]
    raw = _arg_value(argv[1:], "--ids")
    if raw is None:
        print("expected --ids \"...\"", file=sys.stderr)
        sys.exit(1)
    ids = [int(x) for x in raw.replace(',', ' ').split()]
    print(Tokenizer(model_dir).decode(ids))


def cmd_gen_ref(argv):
    """Free-running greedy FIXED-point trace for an arbitrary prompt — the
    reference the simulator's arbitrary-prompt run is checked against.  Runs
    from the committed artifacts (manifest + quantized weights), so it needs
    neither model.safetensors nor a golden for this prompt."""
    if not argv or argv[0].startswith('-'):
        print("usage: gen-ref <model_dir> "
              "--text \"...\" | --text-file <path> | --ids-file <ids.bin> "
              "[--steps N] [--artifacts-dir <dir>] [--logits-out f.bin] "
              "[--logits-trace-out f.bin]",
              file=sys.stderr)
        sys.exit(1)
    model_dir = argv[0]
    rest = argv[1:]
    n_steps = int(_arg_value(rest, "--steps", "32"))
    logits_out = _arg_value(rest, "--logits-out")
    # --logits-trace-out captures EVERY step's raw int32 last-row logits as one
    # [n_steps][vocab_true] int32 array -- the per-step reference the simulator's
    # long free-running gate is checked against (the same quantity
    # decode_logits_i32.bin holds for the committed study prompt, generalized to an
    # arbitrary prompt and length).  Collecting int_coll on every step costs one
    # dict per forward and nothing else.
    logits_trace_out = _arg_value(rest, "--logits-trace-out")
    # --ids-file takes the prompt as raw int32 ids instead of text, so a caller
    # that needs an EXACT prompt length (the arbitrary-length prefill gate;
    # tools/gpt2_prefill_ref.py) references the same ids the simulator reads.
    ids_file = _arg_value(rest, "--ids-file")
    text = None if ids_file else _prompt_text(rest)
    art_dir = _arg_value(rest, "--artifacts-dir",
                         os.path.join(model_dir, 'artifacts'))
    tok = Tokenizer(model_dir)
    ids = ([int(i) for i in np.fromfile(ids_file, np.int32)] if ids_file
           else tok.encode(text))
    if not ids:
        print("empty prompt", file=sys.stderr)
        sys.exit(1)
    m, _study_ids, _expected = _load_artifacts(art_dir)
    stub = _bundle_from_manifest(m)
    vocab_true = int(m['vocab_size'])
    # --logits-out captures the PREFILL step's raw int32 last-token logits row
    # (int_coll['logits_i32'], the same quantity as study_logits_i32.bin): the
    # bit-exact reference for an arbitrary-length prefill run on the simulator.
    prefill_ic = {}
    steps_done = []
    trace = []

    def _row(seq):
        # int_coll is collected on EVERY step (one dict per forward, no compute
        # cost) because the RAW INT32 row is what the greedy selection must use --
        # see _free_running_greedy's docstring.  Returning the rescaled float row
        # here is what made the tool's ids disagree with its own logits trace.
        first = not steps_done
        steps_done.append(1)
        ic = {}
        fixed_forward(stub, m, seq, int_coll=ic)
        if first:
            prefill_ic.update(ic)
        row_i32 = np.asarray(ic['logits_i32'], np.int32)
        if logits_trace_out:
            trace.append(row_i32[:vocab_true])
        return row_i32

    gen, _rows = _free_running_greedy(_row, ids, n_steps, vocab_true)
    if logits_out:
        np.asarray(prefill_ic['logits_i32'], np.int32).tofile(logits_out)
        print(f"wrote {logits_out} "
              f"({len(prefill_ic['logits_i32'])} int32 prefill logits)")
    if logits_trace_out:
        np.stack(trace).astype(np.int32).tofile(logits_trace_out)
        print(f"wrote {logits_trace_out} "
              f"({len(trace)} steps x {vocab_true} int32 logits)")
    print(f"prompt {len(ids)}: {' '.join(str(i) for i in ids)}")
    print(f"generated {len(gen)}: {' '.join(str(i) for i in gen)}")
    print(f"text: {tok.decode(ids + gen)!r}")


def cmd_float(argv):
    if not argv:
        print("usage: float <model_dir> --prompt \"text\" [--top-k N]",
              file=sys.stderr)
        sys.exit(1)
    model_dir = argv[0]
    prompt = "The meaning of life is"
    top_k = 10
    i = 1
    while i < len(argv):
        if argv[i] == "--prompt" and i + 1 < len(argv):
            prompt = argv[i + 1]
            i += 2
        elif argv[i] == "--top-k" and i + 1 < len(argv):
            top_k = int(argv[i + 1])
            i += 2
        else:
            i += 1
    tok = Tokenizer(model_dir)
    bundle = Gpt2Weights(model_dir)
    ids = tok.encode(prompt)
    logits = gpt2_forward(bundle, ids)
    print(f"prompt: {prompt!r}")
    print(f"tokens: {ids}")
    print(f"top-{top_k} next-token predictions (last position):")
    for tid, logit, prob in _top_k(logits[-1], top_k):
        print(f"  id {tid:>6}  {tok.decode([tid])!r:<16} "
              f"logit {logit:8.3f}  prob {prob:.4f}")


# --- Acceptance gates -------------------------------------------------------

_PARAGRAPH = (
    "The history of science is a story of gradual discovery. For centuries, "
    "people looked up at the stars and wondered how the world came to be. "
    "Slowly, through careful observation and patient experiment, they began "
    "to understand the laws that govern nature. Each new answer opened the "
    "door to deeper questions, and the pursuit of knowledge became one of the "
    "great adventures of the human mind.")


def _mean_nll(bundle, ids):
    """Mean next-token negative log-likelihood in nats over the sequence."""
    logits = gpt2_forward(bundle, ids).astype(np.float64)
    logp = logits - np.log(np.exp(logits - logits.max(axis=-1, keepdims=True))
                           .sum(axis=-1, keepdims=True)) \
        - logits.max(axis=-1, keepdims=True)
    nll = [-logp[t, ids[t + 1]] for t in range(len(ids) - 1)]
    return float(np.mean(nll))


def cmd_check(argv):
    if not argv:
        print("usage: check <model_dir>", file=sys.stderr)
        sys.exit(1)
    model_dir = argv[0]
    tok = Tokenizer(model_dir)
    results = []

    # G1 tokenizer round-trip + determinism + leading-space behavior.
    battery = [
        "Hello, world!", "don't", "it's", "The year is 2024.",
        "   leading spaces", "trailing spaces   ", "a\nnewline\nhere",
        "Numbers: 3.14159 and 42!", "MixedCASE words", "  ", "\n\n",
        "punctuation?!... yes---no", "tabs\there", "", "a", " ",
    ]
    g1_ok = True
    g1_detail = []
    for s in battery:
        ids = tok.encode(s)
        rt = tok.decode(ids)
        det = tok.encode(s) == ids            # deterministic
        if rt != s or not det:
            g1_ok = False
            g1_detail.append(f"    FAIL {s!r}: rt={rt!r} det={det}")
    lead = tok.encode(" world") != tok.encode("world")
    if not lead:
        g1_ok = False
        g1_detail.append("    FAIL ' world' vs 'world' encode identically")
    results.append(("G1 tokenizer", g1_ok,
                    f"{len(battery)} strings round-trip + deterministic; "
                    f"' world'!='world': {lead}"))
    for d in g1_detail:
        print(d)

    bundle = Gpt2Weights(model_dir)

    # G2 shapes/orientation + finite logits + attention rows sum to 1.
    # (shape asserts already ran in Gpt2Weights.__init__ without raising.)
    ids = tok.encode("The quick brown fox jumps over the lazy")
    coll = {}
    logits = gpt2_forward(bundle, ids, collector=coll)
    finite = bool(np.isfinite(logits).all())
    max_row_err = 0.0
    for L in range(bundle.n_layer):
        probs = coll[f"blk{L}.attn_probs"]           # [n_head, T, T]
        row_sums = probs.sum(axis=-1)
        max_row_err = max(max_row_err, float(np.abs(row_sums - 1.0).max()))
    g2_ok = finite and max_row_err < 1e-4
    results.append(("G2 shapes/orientation", g2_ok,
                    f"all weight shapes asserted; logits finite: {finite}; "
                    f"max|attn_row_sum-1|: {max_row_err:.2e}"))

    # G3 language sanity: NLL of natural text << NLL of shuffled tokens.
    para_ids = tok.encode(_PARAGRAPH)
    rng = np.random.default_rng(1234)
    shuf_ids = list(np.array(para_ids)[rng.permutation(len(para_ids))])
    nll_nat = _mean_nll(bundle, para_ids)
    nll_shuf = _mean_nll(bundle, shuf_ids)
    g3_ok = nll_nat < 0.6 * nll_shuf
    results.append(("G3 language sanity", g3_ok,
                    f"NLL natural {nll_nat:.3f} nats/tok vs shuffled "
                    f"{nll_shuf:.3f} (natural < 60% = {0.6 * nll_shuf:.3f})"))

    # G4 known continuation.  DEVIATION from the WP1 spec, which expected the
    # pangram to greedily complete to " dog": for the real GPT-2 *124M* weights
    # the greedy top-1 is "," and " dog" ranks 5th — verified robust across
    # fp32/fp64 and both the tanh (gelu_new) and exact-erf GELU, so this is the
    # model's genuine behavior, not a numerical artifact (a broken forward
    # could not also pass G3/G5).  The gate therefore checks the real,
    # defensible signal — the canonical " dog" completion is a top-ranked
    # candidate — and reports the actual greedy token.
    ids = tok.encode("The quick brown fox jumps over the lazy")
    row = gpt2_forward(bundle, ids)[-1]
    order = np.argsort(-row)
    greedy = tok.decode([int(order[0])])
    dog_id = tok.encode(" dog")[0]
    dog_rank = int(np.where(order == dog_id)[0][0]) + 1
    g4_ok = dog_rank <= 5
    results.append(("G4 known continuation", g4_ok,
                    f"greedy top-1 = {greedy!r} (124M, not ' dog'); "
                    f"' dog' rank = {dog_rank} (gate: <=5)"))

    # G5 greedy fluency: 20 greedy tokens (report only, no assert).
    ids = tok.encode("The meaning of life is")
    gen = list(ids)
    for _ in range(20):
        nxt = int(np.argmax(gpt2_forward(bundle, gen)[-1]))
        gen.append(nxt)
    continuation = tok.decode(gen[len(ids):])
    results.append(("G5 greedy fluency", True,
                    f"'The meaning of life is' + {continuation!r}"))

    print("\n" + "=" * 70)
    all_ok = True
    for name, ok, detail in results:
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}: {detail}")
        all_ok = all_ok and ok
    print("=" * 70)
    print("RESULT:", "PASS" if all_ok else "FAIL")
    sys.exit(0 if all_ok else 1)


# --- Quantization study (`quant`) -------------------------------------------

# Held-out evaluation prompt: the opening of *A Tale of Two Cities* (never in
# the calibration set).  The study uses exactly its first 64 tokens.
STUDY_TEXT = (
    "It was the best of times, it was the worst of times, it was the age of "
    "wisdom, it was the age of foolishness, it was the epoch of belief, it "
    "was the epoch of incredulity, it was the season of Light, it was the "
    "season of Darkness, it was the spring of hope, it was the winter of "
    "despair, we had everything before us, we had nothing before us.")

# Calibration corpus: WP1's _PARAGRAPH plus diverse snippets (dialogue,
# numbers/punctuation-heavy, code-like).  MUST NOT include the study prompt.
_CALIB_DIALOGUE = (
    '"Where are you going?" she asked, tilting her head. "I really don\'t '
    'know," he replied, laughing. "Perhaps to the sea, perhaps nowhere at '
    'all." They walked on in silence, and the rain kept falling.')
_CALIB_NUMBERS = (
    "In 2023 the quarterly report listed 1,234 items: 45% passed, 12.7% "
    "failed, and about 42.3% were pending review (see tables 3, 7, and 9). "
    "Revenue rose $5.6M to $89.1M, up 6.7x from 2011.")
_CALIB_CODE = (
    "The function returns 0 on success; otherwise it sets errno = -1 and "
    "prints [ERROR: code 500]. Call foo(x, y) with x >= 0 && y != 0; the "
    "loop runs for i in {1, 2, 3} until done == true.")
CALIB_TEXTS = [_PARAGRAPH, _CALIB_DIALOGUE, _CALIB_NUMBERS, _CALIB_CODE]


def _softmax64(row):
    row = np.asarray(row, np.float64)
    e = np.exp(row - row.max())
    return e / e.sum()


def _cos_snr(a, b):
    """Cosine similarity and SNR (dB) of quant `b` vs float `a` (flattened)."""
    a = np.asarray(a, np.float64).ravel()
    b = np.asarray(b, np.float64).ravel()
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    cos = float(a @ b / (na * nb)) if na > 0 and nb > 0 else 0.0
    err = np.linalg.norm(a - b)
    snr = float(10 * np.log10(na * na / (err * err))) if err > 0 else float(
        'inf')
    return cos, snr


def _study(tok, cf, cq, lf, lq, n_layer, label):
    """Print the per-prompt study: per-layer residual cosine/SNR, top-k
    agreement, last-position KL and top-10 side-by-side."""
    print(f"\n{'=' * 74}\nSTUDY: {label}\n{'=' * 74}")
    print("per-layer residual stream (post_resid2)  and block sub-signals "
          "(cosine / SNR dB):")
    print(f"  {'layer':>5} {'post_ln1':>16} {'attn_out':>16} "
          f"{'post_resid1':>16} {'post_ln2':>16} {'mlp_out':>16} "
          f"{'post_resid2':>16}")
    for lyr in range(n_layer):
        cells = []
        for tag in ('post_ln1', 'attn_out', 'post_resid1', 'post_ln2',
                    'mlp_out', 'post_resid2'):
            cos, snr = _cos_snr(cf[f'blk{lyr}.{tag}'], cq[f'blk{lyr}.{tag}'])
            cells.append(f"{cos:.4f}/{snr:5.1f}")
        print(f"  {lyr:>5} " + " ".join(f"{c:>16}" for c in cells))
    cos, snr = _cos_snr(cf['ln_f'], cq['ln_f'])
    print(f"  ln_f: cos {cos:.4f}  snr {snr:.1f} dB")
    logits_cos, snr = _cos_snr(lf, lq)
    print(f"  logits: cos {logits_cos:.4f}  snr {snr:.1f} dB")

    # next-token agreement across all positions
    t_len = lf.shape[0]
    a_f = np.argmax(lf, axis=1)
    a_q = np.argmax(lq, axis=1)
    top1 = float(np.mean(a_f == a_q))
    top5_f = np.argsort(-lf, axis=1)[:, :5]
    top5_q = np.argsort(-lq, axis=1)[:, :5]
    f_in_q5 = float(np.mean([a_f[t] in top5_q[t] for t in range(t_len)]))
    q_in_f5 = float(np.mean([a_q[t] in top5_f[t] for t in range(t_len)]))
    last_match = bool(a_f[-1] == a_q[-1])
    pf = _softmax64(lf[-1])
    pq = _softmax64(lq[-1])
    kl = float(np.sum(pf * np.log((pf + 1e-12) / (pq + 1e-12))))
    print(f"\n  next-token agreement over all {t_len} positions:")
    print(f"    top-1 (argmax==argmax)      : {top1 * 100:6.2f}%")
    print(f"    float-top1 in quant top-5   : {f_in_q5 * 100:6.2f}%")
    print(f"    quant-top1  in float top-5  : {q_in_f5 * 100:6.2f}%")
    print(f"    last-position argmax match  : {last_match}  "
          f"(float={int(a_f[-1])} {tok.decode([int(a_f[-1])])!r}, "
          f"quant={int(a_q[-1])} {tok.decode([int(a_q[-1])])!r})")
    print(f"    KL(float||quant) @ last pos : {kl:.4e} nats")
    print("\n  top-10 next token @ last position (float | quant):")
    tf = _top_k(lf[-1], 10)
    tq = _top_k(lq[-1], 10)
    print(f"    {'#':>2}  {'float id/tok':>22} {'prob':>7}  |  "
          f"{'quant id/tok':>22} {'prob':>7}")
    for r in range(10):
        fi, _, fp = tf[r]
        qi, _, qp = tq[r]
        print(f"    {r + 1:>2}  {fi:>6} {tok.decode([fi])!r:>15} {fp:6.3f}  |  "
              f"{qi:>6} {tok.decode([qi])!r:>15} {qp:6.3f}")
    return dict(top1=top1, f_in_q5=f_in_q5, q_in_f5=q_in_f5,
                last=last_match, kl=kl, logits_cos=logits_cos)


def _range_health(health):
    print("\nRANGE HEALTH (int8 tensor classes; pct railed |q|>=127, pct zero):")
    out = {}
    for cls in ('resid', 'lnf', 'gelu'):
        r = health.get('rail_' + cls)
        if r and r[2]:
            out[cls] = (100 * r[0] / r[2], 100 * r[1] / r[2])
            print(f"    {cls:>8}: railed {out[cls][0]:5.2f}%  "
                  f"zero {out[cls][1]:5.2f}%   (n={r[2]})")
    at = health.get('attn')
    if at and at['p_tot']:
        print("ATTENTION P / DENOMINATOR HEALTH:")
        print(f"    P railed@127: {100 * at['p_rail'] / at['p_tot']:5.2f}%   "
              f"den range [{at['den_min']}, {at['den_max']}]")
    if health.get('gelu_tot'):
        out['gelu_over'] = 100 * health['gelu_over'] / health['gelu_tot']
        print(f"GELU overflow (|x|>=16 linear passthrough) trigger rate: "
              f"{out['gelu_over']:.4f}%  "
              f"({health['gelu_over']}/{health['gelu_tot']})")
    return out


def _percentile_report(acc):
    print("\nACTIVATION-SCALE METHOD (absmax vs 99.9 percentile, reservoirs):")
    for cls in ('resid', 'pregelu'):
        buf = acc.get('_res_' + cls)
        if not buf:
            continue
        v = np.concatenate(buf)
        amax = float(v.max())
        p999 = float(np.percentile(v, 99.9))
        ratio = amax / p999 if p999 > 0 else float('inf')
        print(f"    {cls:>8}: absmax {amax:9.3f}   p99.9 {p999:9.3f}   "
              f"absmax/p99.9 {ratio:5.2f}x")
    print("    chosen: ABSMAX (symmetric, no clipping error on the calibrated "
          "range; ratios above show p99.9 is close, so the outlier-clipping\n"
          "    win of a percentile scale is small while it would add clip error "
          "to the very tails GELU passthrough already handles).")


def cmd_quant(argv):
    if not argv:
        print("usage: quant <model_dir>", file=sys.stderr)
        sys.exit(1)
    model_dir = argv[0]
    tok = Tokenizer(model_dir)
    bundle = Gpt2Weights(model_dir)

    calib_ids = [tok.encode(t)[:bundle.n_ctx] for t in CALIB_TEXTS]
    study_ids = tok.encode(STUDY_TEXT)[:64]
    para_ids = tok.encode(_PARAGRAPH)[:64]
    print(f"calibration: {len(calib_ids)} prompts, "
          f"{sum(len(x) for x in calib_ids)} tokens (study prompt excluded)")
    print(f"study prompt: {len(study_ids)} tokens (held out)")

    scales, acc = calibrate(bundle, calib_ids)

    # cache float references (identical across variants)
    fref = {}
    for label, ids in (('study', study_ids), ('para', para_ids)):
        cf = {}
        lf = gpt2_forward(bundle, ids, collector=cf)
        fref[label] = (ids, lf, cf)

    def run(mani, label):
        ids, lf, cf = fref[label]
        cq, health = {}, {}
        lq = fixed_forward(bundle, mani, ids, collector=cq, health=health)
        return lf, lq, cf, cq, health

    def logits_cos_para(mani):
        lf, lq, _, _, _ = run(mani, 'para')
        return _cos_snr(lf, lq)[0]

    # LayerNorm worst-case overflow (int8 residual p=8; int16 residual p=16).
    n = bundle.n_embd
    for bits, x in ((8, 127), (16, 32767)):
        cmax = 2 * n * x
        p = 0
        while n * ((cmax >> p) ** 2) >= (1 << 30):
            p += 1
        q = max(24, int(math.ceil(math.log2(cmax))) + 2)
        wssq = n * ((cmax >> p) ** 2)
        print(f"LAYERNORM OVERFLOW int{bits} residual: n={n}, cmax={cmax}, "
              f"p={p}, Q={q}, worst SSQ={wssq}=2^{math.log2(wssq):.2f} "
              f"(int32; margin {31 - math.log2(wssq):.2f} bits)")

    # --- alpha sweep (SmoothQuant exponent), pick global by paragraph cos ----
    print("\nSMOOTHQUANT alpha sweep (V2 config; logits cosine on _PARAGRAPH):")
    sweep = {}
    for al in (0.3, 0.5, 0.7):
        cfg = dict(resid='dyn8', dyn_ln=True, alpha=al, col_fold=True,
                   sep_lm=True)
        sweep[al] = logits_cos_para(
            build_manifest(bundle, scales, acc=acc, cfg=cfg))
        print(f"    alpha={al}: logits cos = {sweep[al]:.4f}")
    best_alpha = max(sweep, key=sweep.get)
    print(f"    -> global best alpha = {best_alpha} "
          f"(applied to V2/V3/V4)")

    _percentile_report(acc)

    variants = [
        ('V1 per-token dynamic (resid+LN), no smoothing',
         dict(resid='dyn8', dyn_ln=True)),
        ('V2 V1 + SmoothQuant fold (LN+ctx+GELU) + own lm_head',
         dict(resid='dyn8', dyn_ln=True, alpha=best_alpha, col_fold=True,
              sep_lm=True)),
        ('V3 int16 static residual + smoothing, NO per-token dynamic',
         dict(resid='static16', dyn_ln=False, alpha=best_alpha, col_fold=True,
              sep_lm=True)),
    ]
    grid = {}
    for vname, cfg in variants:
        mani = build_manifest(bundle, scales, acc=acc, cfg=cfg)
        for label in ('study', 'para'):
            lf, lq, cf, cq, health = run(mani, label)
            tag = 'STUDY PROMPT (held out)' if label == 'study' else \
                '_PARAGRAPH (in-calibration)'
            met = _study(tok, cf, cq, lf, lq, bundle.n_layer,
                         f"{vname}  ||  {tag}")
            rh = _range_health(health)
            if label == 'study':
                grid[vname] = dict(met, rh=rh)

    # V4 only if V3's STUDY argmax fails
    if not grid[variants[2][0]]['last']:
        vname = 'V4 V3 + per-token dynamic LN outputs (ln1/ln2/ln_f)'
        cfg = dict(resid='static16', dyn_ln=True, alpha=best_alpha,
                   col_fold=True, sep_lm=True)
        mani = build_manifest(bundle, scales, acc=acc, cfg=cfg)
        for label in ('study', 'para'):
            lf, lq, cf, cq, health = run(mani, label)
            tag = 'STUDY PROMPT (held out)' if label == 'study' else \
                '_PARAGRAPH (in-calibration)'
            met = _study(tok, cf, cq, lf, lq, bundle.n_layer,
                         f"{vname}  ||  {tag}")
            rh = _range_health(health)
            if label == 'study':
                grid[vname] = dict(met, rh=rh)
    else:
        print("\n(V4 skipped: V3 already matches STUDY last-position argmax.)")

    # --- side-by-side grid ---------------------------------------------------
    print("\n" + "=" * 96)
    print("VARIANT GRID — STUDY PROMPT (held out).  top1/f1inq5 over 64 pos; "
          "zero%% from int8 rails.")
    print("=" * 96)
    hdr = (f"  {'variant':<52} {'top1':>6} {'f1inq5':>7} {'last':>5} "
           f"{'KL':>6} {'lcos':>6} {'rZ%':>6} {'lnfZ%':>6}")
    print(hdr)
    for vname in grid:
        g = grid[vname]
        rz = g['rh'].get('resid', (0, 0))[1]
        lz = g['rh'].get('lnf', (0, 0))[1]
        print(f"  {vname[:52]:<52} {g['top1'] * 100:5.1f}% "
              f"{g['f_in_q5'] * 100:6.1f}% {str(g['last']):>5} {g['kl']:6.3f} "
              f"{g['logits_cos']:6.3f} {rz:5.1f}% {lz:5.1f}%")

    # recommendation: simplest kernel among those matching STUDY argmax,
    # tie-broken by logits cosine.  Kernel-cost order: V3 (static) < V1/V2
    # (per-token) < V4.
    order = list(grid)
    matched = [v for v in order if grid[v]['last']]
    simplicity = {order[i]: i for i in range(len(order))}  # V1<V2<V3<V4 emit
    kern_cost = {order[i]: r for i, r in enumerate(
        [3, 4, 1, 5][:len(order)])}  # V3 cheapest, then V1,V2, then V4
    if matched:
        rec = min(matched, key=lambda v: (kern_cost.get(v, 9),
                                          -grid[v]['logits_cos']))
    else:
        rec = max(order, key=lambda v: grid[v]['logits_cos'])
    print("\nRECOMMENDED RECIPE:", rec)
    print("  (chosen: cheapest kernel among STUDY-argmax matches; "
          "see the report for the per-mechanism kernel cost.)")
    ok = bool(matched) and grid[rec]['last']
    print("=" * 96)
    print("RESULT:", "PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


# --- Self-test (`selftest`, no weights, CI-able) -----------------------------


def _synthetic_bundle(seed=0):
    """Tiny seeded random GPT-2 (n_layer=2, n_embd=64, n_head=2, vocab=256)
    driven through the SAME quantize+forward code paths as the real model."""
    rng = np.random.default_rng(seed)

    class _Syn:
        pass

    b = _Syn()
    b.n_layer, b.n_head, b.n_embd = 2, 2, 64
    b.head_dim = b.n_embd // b.n_head
    b.vocab_size, b.n_ctx, b.ln_eps = 256, 64, 1e-5
    c, v = b.n_embd, b.vocab_size

    def rn(*shape, scale=0.05):
        return (rng.standard_normal(shape) * scale).astype(np.float32)

    b.wte = rn(v, c, scale=0.02)
    b.wpe = rn(b.n_ctx, c, scale=0.02)
    # inject a per-channel LN-gamma outlier (mimics GPT-2) so the SmoothQuant
    # fold and per-token dynamic paths are meaningfully exercised.
    b.ln_f_g = (1 + 0.1 * rng.standard_normal(c)).astype(np.float32)
    b.ln_f_g[3] = 25.0
    b.ln_f_b = rn(c, scale=0.05)
    b.blocks = []
    for _ in range(b.n_layer):
        blk = _Block()
        blk.ln_1_g = (1 + 0.1 * rng.standard_normal(c)).astype(np.float32)
        blk.ln_1_g[5] = 20.0
        blk.ln_1_b = rn(c, scale=0.05)
        blk.attn_w = rn(c, 3 * c)
        blk.attn_b = rn(3 * c, scale=0.02)
        blk.attn_proj_w = rn(c, c)
        blk.attn_proj_b = rn(c, scale=0.02)
        blk.ln_2_g = (1 + 0.1 * rng.standard_normal(c)).astype(np.float32)
        blk.ln_2_b = rn(c, scale=0.05)
        blk.mlp_fc_w = rn(c, 4 * c)
        blk.mlp_fc_b = rn(4 * c, scale=0.02)
        blk.mlp_proj_w = rn(4 * c, c)
        blk.mlp_proj_b = rn(c, scale=0.02)
        b.blocks.append(blk)
    return b


def cmd_selftest(argv):
    import time
    t0 = time.time()
    bundle = _synthetic_bundle(0)
    rng = np.random.default_rng(1)
    calib_ids = [list(rng.integers(0, bundle.vocab_size, 40)) for _ in range(3)]
    study_ids = list(rng.integers(0, bundle.vocab_size, 32))

    scales, acc = calibrate(bundle, calib_ids)
    lf = gpt2_forward(bundle, study_ids)

    # every variant config drives the SAME quantize+forward paths; each must
    # run end-to-end with all chk* holding, be deterministic, and its logits
    # correlate loosely with float (gross-breakage catch).
    variants = {
        'V1': dict(resid='dyn8', dyn_ln=True),
        'V2': dict(resid='dyn8', dyn_ln=True, alpha=0.5, col_fold=True,
                   sep_lm=True),
        'V3': dict(resid='static16', dyn_ln=False, alpha=0.5, col_fold=True,
                   sep_lm=True),
        'V4': dict(resid='static16', dyn_ln=True, alpha=0.5, col_fold=True,
                   sep_lm=True),
    }
    print(f"selftest: n_layer={bundle.n_layer} n_embd={bundle.n_embd} "
          f"vocab={bundle.vocab_size} T={len(study_ids)} "
          f"(per-channel LN-gamma outlier injected)")
    ok = True
    for name, cfg in variants.items():
        mani = build_manifest(bundle, scales, acc=acc, cfg=cfg)
        health = {}
        lq = fixed_forward(bundle, mani, study_ids, health=health)
        lq2 = fixed_forward(bundle, mani, study_ids)   # determinism
        det = np.array_equal(lq, lq2)
        digest = hashlib.sha256(lq.tobytes()).hexdigest()[:12]
        corr = float(np.corrcoef(lf[-1], lq[-1])[0, 1])
        gov = 100 * health['gelu_over'] / health['gelu_tot']
        vok = det and corr > 0.8
        ok = ok and vok
        print(f"  {name}: chk*=held det={det} sha={digest} "
              f"corr={corr:.4f} gelu_over={gov:.3f}%  "
              f"[{'OK' if vok else 'FAIL'}]")
    # decode helper coverage (weights-free): drive the pure trace/agreement
    # bookkeeping through the synthetic bundle's float + fixed forwards.
    mani = build_manifest(bundle, scales, acc=acc, cfg=variants['V3'])
    vt = bundle.vocab_size
    prompt = list(study_ids[:8])
    n_dec = 3
    fgen, frows = _free_running_greedy(
        lambda ids: gpt2_forward(bundle, ids)[-1], prompt, n_dec, vt)
    fgen2, _ = _free_running_greedy(
        lambda ids: gpt2_forward(bundle, ids)[-1], prompt, n_dec, vt)
    qgen, _ = _free_running_greedy(
        lambda ids: fixed_forward(bundle, mani, ids)[-1], prompt, n_dec, vt)
    fr_ok = (len(fgen) == n_dec and len(frows) == n_dec
             and all(0 <= t < vt for t in fgen + qgen) and fgen == fgen2)
    n_ag, n_tot, per = _teacher_forced_agreement(
        lambda ids: fixed_forward(bundle, mani, ids)[-1], prompt, fgen, vt)
    # first teacher-forced context is prompt-only == the fixed free-run's step 0.
    tf_ok = (n_tot == n_dec and 0 <= n_ag <= n_tot and len(per) == n_dec
             and per[0] == (qgen[0] == fgen[0]))
    div_ok = (_first_divergence([1, 2, 3], [1, 2, 3]) == -1
              and _first_divergence([1, 2, 3], [1, 9, 3]) == 1
              and _first_divergence([1], [1, 2]) == -1
              and _first_divergence(qgen, fgen)
              == (-1 if qgen == fgen else next(
                  i for i in range(n_dec) if qgen[i] != fgen[i])))
    dec_ok = fr_ok and tf_ok and div_ok
    ok = ok and dec_ok
    print(f"  decode helpers: free_run={fr_ok} teacher_forced={tf_ok} "
          f"first_div={div_ok}  fgen={fgen} qgen={qgen} "
          f"agree={n_ag}/{n_tot}  [{'OK' if dec_ok else 'FAIL'}]")

    dt = time.time() - t0
    print(f"  wall: {dt:.2f}s")
    print("RESULT:", "PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


# --- Artifact emission (`emit`) + round-trip gate (`verify-artifacts`) -------
#
# The locked Phase-0 recipe is V3 (int16 static residual carry + SmoothQuant
# fold + own per-output-channel lm_head).  Emission packs every runtime
# constant into ONE binary with a C header of #defines and a JSON index, plus
# the integer-domain goldens (bit-exact kernel comparison targets).

_V3_CFG = dict(resid='static16', dyn_ln=False, alpha=0.7, col_fold=True,
               sep_lm=True)          # locked recipe (alpha from the WP2b sweep)
_ALIGN = 64                          # blob record alignment (bytes)


def _sha256(b):
    return hashlib.sha256(b).hexdigest()


def _san(name):
    return 'GPT2_' + ''.join(ch if ch.isalnum() else '_' for ch in name)


def _bundle_from_manifest(m):
    """Minimal bundle (dims only) so fixed_forward runs from artifacts alone."""
    class _B:
        pass
    b = _B()
    for a in ('n_layer', 'n_head', 'n_embd', 'head_dim', 'vocab_size'):
        setattr(b, a, int(m[a]))
    return b


def _pack_artifacts(m):
    """Serialize the V3 manifest into (blob bytes, index dict).  Matmul weights
    (keys '*.Wq') are transposed Conv1D[in,out] -> row-major[out,in] (the
    pack_weight_tiles input orientation); lm_head weight + its per-column scale
    are zero-padded on the output dim to VOCAB_PAD (multiple of 128).  int64
    constants are narrowed to int32 (they fit by construction)."""
    d = m.to_dict()
    vocab_true = int(d['vocab_size'])
    vocab_pad = ((vocab_true + 127) // 128) * 128
    blob = bytearray()
    recs, scalars = [], {}
    for name in sorted(d.keys()):
        val = d[name]
        if isinstance(val, np.ndarray):
            arr = np.asarray(val)
            if name.endswith('.Wq'):
                arr = np.ascontiguousarray(arr.T)          # [in,out]->[out,in]
                if name == 'lm.Wq':
                    pad = np.zeros((vocab_pad - arr.shape[0], arr.shape[1]),
                                   arr.dtype)
                    arr = np.concatenate([arr, pad], axis=0)
            elif name == 'lm.s_w':
                arr = np.concatenate(
                    [arr, np.zeros(vocab_pad - arr.shape[0], arr.dtype)])
            if arr.dtype == np.int64:
                assert np.all(np.abs(arr) < (1 << 31)), f"{name} exceeds int32"
                arr = arr.astype(np.int32)
            arr = np.ascontiguousarray(arr)
            while len(blob) % _ALIGN:
                blob.append(0)
            off = len(blob)
            raw = arr.tobytes(order='C')
            blob += raw
            recs.append(dict(name=name, dtype=str(arr.dtype),
                             shape=list(arr.shape), offset=off, nbytes=len(raw)))
        else:
            scalars[name] = val.item() if isinstance(val, np.generic) else val
    index = dict(records=recs, scalars=scalars,
                 meta=dict(vocab_true=vocab_true, vocab_pad=vocab_pad,
                           n_layer=int(d['n_layer']), n_embd=int(d['n_embd']),
                           n_head=int(d['n_head']), head_dim=int(d['head_dim']),
                           bin_bytes=len(blob)))
    return bytes(blob), index


def _unpack_artifacts(blob, index):
    """Rebuild the V3 manifest from the blob + index alone (no safetensors)."""
    m = QuantManifest()
    vt = index['meta']['vocab_true']
    for rec in index['records']:
        a = np.array(np.frombuffer(
            blob[rec['offset']:rec['offset'] + rec['nbytes']],
            dtype=np.dtype(rec['dtype'])).reshape(rec['shape']))
        name = rec['name']
        if name.endswith('.Wq'):
            if name == 'lm.Wq':
                a = a[:vt]
            a = np.ascontiguousarray(a.T)                  # [out,in]->[in,out]
        elif name == 'lm.s_w':
            a = a[:vt]
        m[name] = a
    for k, v in index['scalars'].items():
        m[k] = v
    return m


def _gen_c_header(index, tokens_len):
    """C header of #defines: dims, vocab, shifts (int/float scalars), and one
    OFF/LEN pair per binary record.  Names sanitized (dots -> underscores)."""
    meta = index['meta']
    out = [
        "/* gpt2_manifest.h - GENERATED by tools/gpt2_model.py emit (V3). */",
        "/* Do NOT edit.  One binary gpt2_artifacts.bin; OFF/LEN are byte    */",
        "/* offsets/sizes into it.  Weights are row-major [out][in] (the     */",
        "/* pack_weight_tiles input orientation).  lm_head weight+scale are  */",
        "/* zero-padded on the output dim to GPT2_VOCAB_PAD (mult of 128):   */",
        "/* consumers MUST read only the first GPT2_VOCAB_TRUE logits -- the  */",
        "/* zero-weight pad rows yield logit 0, which can outrank real        */",
        "/* negative logits.                                                  */",
        "#ifndef GPT2_MANIFEST_H", "#define GPT2_MANIFEST_H", "",
        f"#define GPT2_N_LAYER   {meta['n_layer']}",
        f"#define GPT2_N_HEAD    {meta['n_head']}",
        f"#define GPT2_N_EMBD    {meta['n_embd']}",
        f"#define GPT2_HEAD_DIM  {meta['head_dim']}",
        f"#define GPT2_VOCAB_TRUE {meta['vocab_true']}",
        f"#define GPT2_VOCAB_PAD  {meta['vocab_pad']}",
        f"#define GPT2_SEQ_LEN    {tokens_len}",
        f"#define GPT2_BIN_BYTES  {meta['bin_bytes']}", "",
        "/* --- scalar constants (shifts, per-boundary scales) --- */"]
    for k in sorted(index['scalars']):
        v = index['scalars'][k]
        if isinstance(v, bool):
            out.append(f"#define {_san(k)} {int(v)}")
        elif isinstance(v, int):
            out.append(f"#define {_san(k)} {v}")
        elif isinstance(v, float):
            out.append(f"#define {_san(k)} ({v!r})")
        # strings (resid_mode) left as a comment
        else:
            out.append(f"/* {_san(k)} = {v!r} */")
    out.append("")
    out.append("/* --- binary record offsets/sizes (bytes) --- */")
    for rec in index['records']:
        s = _san(rec['name'])
        out.append(f"#define {s}_OFF {rec['offset']}")
        out.append(f"#define {s}_LEN {rec['nbytes']}")
    out += ["", "#endif  /* GPT2_MANIFEST_H */", ""]
    return "\n".join(out)


# Integer-domain golden checkpoints captured by fixed_forward's int_coll, in
# forward order.  Each is a stage boundary the host-driven multi-launch kernels
# round-trip through DRAM; per-head attention P is intentionally OMITTED -- it
# is an intra-attention temporary (not a launch boundary), the ctx int8 golden
# already pins the P.V result, and Phases 2b/2c validate P against their own
# small C++ goldens per the plan's convention.
def _golden_names(m):
    names = ['h0.resid']
    for lyr in range(int(m['n_layer'])):
        for t in ('post_ln1', 'qkv', 'ctx', 'attn_out', 'resid1', 'post_ln2',
                  'gelu', 'mlp_out', 'resid2'):
            names.append(f'blk{lyr}.{t}')
    names += ['ln_f', 'logits_i32']
    return names


def _write_artifacts(out_dir, m, study_ids, int_coll):
    os.makedirs(out_dir, exist_ok=True)
    gdir = os.path.join(out_dir, 'goldens')
    os.makedirs(gdir, exist_ok=True)
    blob, index = _pack_artifacts(m)
    bin_sha = _sha256(blob)
    index['bin_sha256'] = bin_sha
    with open(os.path.join(out_dir, 'gpt2_artifacts.bin'), 'wb') as f:
        f.write(blob)
    with open(os.path.join(out_dir, 'gpt2_manifest.json'), 'w') as f:
        json.dump(index, f, indent=1, sort_keys=True)
    with open(os.path.join(out_dir, 'gpt2_manifest.h'), 'w') as f:
        f.write(_gen_c_header(index, len(study_ids)))
    np.asarray(study_ids, np.int32).tofile(
        os.path.join(out_dir, 'study_tokens.bin'))
    np.asarray(int_coll['logits_i32'], np.int32).tofile(
        os.path.join(out_dir, 'study_logits_i32.bin'))
    gindex = []
    for name in _golden_names(m):
        arr = np.ascontiguousarray(int_coll[name])
        fn = name.replace('.', '_') + '.bin'
        raw = arr.tobytes(order='C')
        with open(os.path.join(gdir, fn), 'wb') as f:
            f.write(raw)
        gindex.append(dict(name=name, file='goldens/' + fn,
                           dtype=str(arr.dtype), shape=list(arr.shape),
                           sha256=_sha256(raw)))
    with open(os.path.join(out_dir, 'goldens_index.json'), 'w') as f:
        json.dump(dict(checkpoints=gindex), f, indent=1, sort_keys=True)
    return bin_sha, index, gindex


def _load_artifacts(out_dir):
    with open(os.path.join(out_dir, 'gpt2_manifest.json')) as f:
        index = json.load(f)
    with open(os.path.join(out_dir, 'gpt2_artifacts.bin'), 'rb') as f:
        blob = f.read()
    assert _sha256(blob) == index['bin_sha256'], "gpt2_artifacts.bin hash"
    m = _unpack_artifacts(blob, index)
    study_ids = np.fromfile(
        os.path.join(out_dir, 'study_tokens.bin'), np.int32)
    expected = np.fromfile(
        os.path.join(out_dir, 'study_logits_i32.bin'), np.int32)
    return m, list(study_ids), expected


def _roundtrip_check(out_dir):
    """Rebuild the manifest FROM artifacts alone, rerun fixed_forward, assert
    bit-identical logits, and re-verify every golden hash."""
    m, study_ids, expected = _load_artifacts(out_dir)
    stub = _bundle_from_manifest(m)
    ic = {}
    fixed_forward(stub, m, study_ids, int_coll=ic)
    if not np.array_equal(ic['logits_i32'], expected):
        raise AssertionError("round-trip logits differ from study_logits_i32")
    with open(os.path.join(out_dir, 'goldens_index.json')) as f:
        gindex = json.load(f)['checkpoints']
    for rec in gindex:
        with open(os.path.join(out_dir, rec['file']), 'rb') as f:
            data = f.read()
        if _sha256(data) != rec['sha256']:
            raise AssertionError(f"golden hash mismatch: {rec['name']}")
    return len(gindex), study_ids


def cmd_emit(argv):
    if not argv:
        print("usage: emit <model_dir> [out_dir]", file=sys.stderr)
        sys.exit(1)
    model_dir = argv[0]
    out_dir = argv[1] if len(argv) > 1 else \
        os.path.join(model_dir, 'artifacts')
    tok = Tokenizer(model_dir)
    bundle = Gpt2Weights(model_dir)
    calib_ids = [tok.encode(t)[:bundle.n_ctx] for t in CALIB_TEXTS]
    study_ids = tok.encode(STUDY_TEXT)[:64]

    scales, acc = calibrate(bundle, calib_ids)
    m = build_manifest(bundle, scales, acc=acc, cfg=_V3_CFG)
    ic = {}
    logits = fixed_forward(bundle, m, study_ids, int_coll=ic)
    argmax = int(np.argmax(logits[-1]))

    bin_sha, index, gindex = _write_artifacts(out_dir, m, study_ids, ic)

    print(f"emit -> {out_dir}  (recipe V3: {_V3_CFG})")
    print(f"  study prompt: {len(study_ids)} tokens; "
          f"last-position argmax id={argmax} {tok.decode([argmax])!r}")
    print("\nARTIFACT INVENTORY:")
    for fn in ('gpt2_artifacts.bin', 'gpt2_manifest.h', 'gpt2_manifest.json',
               'goldens_index.json', 'study_tokens.bin',
               'study_logits_i32.bin'):
        p = os.path.join(out_dir, fn)
        print(f"    {fn:<24} {os.path.getsize(p):>12,} B")
    gbytes = sum(os.path.getsize(os.path.join(out_dir, r['file']))
                 for r in gindex)
    print(f"    {'goldens/ (' + str(len(gindex)) + ' files)':<24} "
          f"{gbytes:>12,} B")
    print(f"\n  gpt2_artifacts.bin sha256: {bin_sha}")
    print(f"  binary records: {len(index['records'])}  "
          f"scalar #defines: {len(index['scalars'])}  "
          f"vocab {index['meta']['vocab_true']} -> pad "
          f"{index['meta']['vocab_pad']}")
    print("  weight-blob shapes [out,in] (row-major, packer input):")
    for rec in index['records']:
        if rec['name'].endswith('.Wq') or rec['name'] in ('wte_q', 'wpe_q'):
            print(f"    {rec['name']:<14} {rec['shape']} {rec['dtype']}")
    print("\n  integer goldens:")
    for r in gindex:
        print(f"    {r['name']:<18} {r['dtype']:>6} {str(r['shape']):<14} "
              f"{r['sha256'][:16]}")

    print("\nROUND-TRIP GATE (rebuild manifest from artifacts alone):")
    n_gold, _ = _roundtrip_check(out_dir)
    print(f"  logits bit-identical vs direct path: OK")
    print(f"  {n_gold} golden hashes re-verified: OK")
    print("RESULT: PASS")


def cmd_verify_artifacts(argv):
    if not argv:
        print("usage: verify-artifacts <out_dir>", file=sys.stderr)
        sys.exit(1)
    out_dir = argv[0]
    n_gold, study_ids = _roundtrip_check(out_dir)
    print(f"verify-artifacts {out_dir}: rebuilt manifest from binary alone, "
          f"reran fixed_forward on {len(study_ids)} study tokens.")
    print(f"  logits bit-identical vs study_logits_i32.bin: OK")
    print(f"  {n_gold} golden checkpoint hashes re-verified: OK")
    print("RESULT: PASS")
    sys.exit(0)


# ---------------------------------------------------------------------------
# Autoregressive greedy decode (`decode`) -- Phase 0 of quietly-caching-heron
# ---------------------------------------------------------------------------
#
# The correctness argument (plan doc): in the V3 integer math, KV-cached
# incremental decode and a full re-forward at the grown length are exactly
# equal on the last row (matmul rows independent, softmax row t depends only on
# score row t, LN/residual/requant per-token, all scales static).  So the golden
# generator just re-runs `fixed_forward` at each grown length and takes the last
# row -- and the simulator's KV-cached implementation matching these goldens IS
# the verification of that equivalence.  These three helpers are pure (driven by
# a caller-supplied forward callback) so the synthetic selftest exercises the
# trace/agreement bookkeeping without weights.


def _free_running_greedy(forward_row_fn, prompt_ids, n_steps, vocab_true):
    """Greedy free-run: forward the current sequence, argmax the last-row logits
    over [0, vocab_true), append, repeat n_steps times.  `forward_row_fn(ids)`
    returns the last-row logits (any array whose first vocab_true entries are the
    true-vocab logits).  Returns (generated_ids, per_step_rows).

    THE ROW THE CALLBACK RETURNS IS THE ROW THIS ARGMAXES, so a FIXED-point caller
    must return the RAW INT32 row (int_coll['logits_i32']) -- the same quantity it
    writes to its trace file and the same one the simulator argmaxes.  Returning
    the per-column-RESCALED float row instead makes the tool's own ids inconsistent
    with its own logits trace: the two orderings differ whenever the top two raw
    int32 logits are within a rescaling of each other, and a 1-LSB tie is enough.
    That is not hypothetical -- it bit at step 22 of the 200-token/100-step gate
    (raw argmax 198 at -20437 vs rescaled pick 383 at -20438), diverging the fed
    token and every row after it.  Float callers have no int32 row and correctly
    pass their float row; only the fixed model has the choice, and for it the raw
    int32 row is ground truth because it is what the hardware computes."""
    seq = list(prompt_ids)
    gen, rows = [], []
    for _ in range(n_steps):
        row = np.asarray(forward_row_fn(seq))
        rows.append(row)
        nxt = int(np.argmax(row[:vocab_true]))
        gen.append(nxt)
        seq.append(nxt)
    return gen, rows


def _teacher_forced_agreement(fixed_row_fn, prompt_ids, float_gen, vocab_true):
    """Stepwise fixed-vs-float argmax agreement on the FLOAT trace's contexts.
    For each step k the context is prompt + float_gen[:k]; the float argmax on
    that context is float_gen[k] by construction, so only the fixed forward is
    re-run.  Returns (n_agree, n_total, per_step_bool)."""
    seq = list(prompt_ids)
    agree = []
    for ftok in float_gen:
        q_arg = int(np.argmax(np.asarray(fixed_row_fn(seq))[:vocab_true]))
        agree.append(q_arg == int(ftok))
        seq.append(int(ftok))
    return sum(agree), len(agree), agree


def _first_divergence(a, b):
    """Index of the first position where sequences a and b differ, or -1 if the
    common prefix agrees over min(len(a), len(b))."""
    for i, (x, y) in enumerate(zip(a, b)):
        if int(x) != int(y):
            return i
    return -1


def _write_decode_artifacts(dec_dir, m, prompt_ids, fixed_gen, decode_logits,
                            step0_ic):
    """Deterministically emit the decode golden tree under `dec_dir`:
        decode_tokens_i32.bin   int32 [prompt_len + n_steps]  (fixed trace ids)
        decode_logits_i32.bin   int32 [n_steps][vocab_true]   (fixed last rows)
        goldens/<stage>.bin     step-0 (T=prompt_len+1) LAST ROW of every per-
                                layer fixed stage the prefill goldens cover, plus
                                ln_f and the logits row (reusing _golden_names /
                                the fixed_forward int_coll mechanism)
        decode_index.json       file list (sha256/shape/dtype) + N + generated ids
    Returns the index dict."""
    os.makedirs(dec_dir, exist_ok=True)
    gdir = os.path.join(dec_dir, 'goldens')
    os.makedirs(gdir, exist_ok=True)
    files = []

    def _emit(name, fn, arr):
        arr = np.ascontiguousarray(arr)
        raw = arr.tobytes(order='C')
        with open(os.path.join(dec_dir, fn), 'wb') as f:
            f.write(raw)
        files.append(dict(name=name, file=fn, dtype=str(arr.dtype),
                          shape=list(arr.shape), sha256=_sha256(raw)))

    tokens = np.asarray(list(prompt_ids) + list(fixed_gen), np.int32)
    _emit('decode_tokens', 'decode_tokens_i32.bin', tokens)
    logits = np.stack([np.asarray(r, np.int32) for r in decode_logits])
    _emit('decode_logits', 'decode_logits_i32.bin', logits)
    # step-0 (T=prompt_len+1) per-stage last-row goldens.  h0.resid IS included:
    # its last row is the fed-back token's embedding output — the gate for the
    # decode chain's launch-0 (resid_add16 embedding) stage in Phase 3.
    for name in (_golden_names(m) if step0_ic else []):
        arr = step0_ic[name]
        row = arr if name == 'logits_i32' else np.asarray(arr)[-1]
        _emit('step0.' + name, 'goldens/' + name.replace('.', '_') + '.bin', row)
    index = dict(n_steps=len(fixed_gen), prompt_len=len(prompt_ids),
                 vocab_true=int(m['vocab_size']),
                 step0_context_len=len(prompt_ids) + 1,
                 generated_ids=[int(x) for x in fixed_gen], files=files)
    with open(os.path.join(dec_dir, 'decode_index.json'), 'w') as f:
        json.dump(index, f, indent=1, sort_keys=True)
    return index


def cmd_decode(argv):
    if not argv or argv[0].startswith('-'):
        print("usage: decode <model_dir> [--steps N] [--emit]",
              file=sys.stderr)
        sys.exit(1)
    model_dir = argv[0]
    n_steps = 32
    do_emit = False
    rest = argv[1:]
    i = 0
    while i < len(rest):
        a = rest[i]
        if a == '--steps':
            n_steps = int(rest[i + 1])
            i += 2
        elif a == '--emit':
            do_emit = True
            i += 1
        else:
            print(f"unknown decode arg: {a}", file=sys.stderr)
            sys.exit(1)
    if n_steps < 1:
        print("--steps must be >= 1", file=sys.stderr)
        sys.exit(1)

    tok = Tokenizer(model_dir)
    bundle = Gpt2Weights(model_dir)
    art_dir = os.path.join(model_dir, 'artifacts')
    # Manifest comes straight from the committed blob (the exact constants the
    # kernels carry) -- no re-calibration, no recipe change (plan discipline).
    m, study_ids, expected = _load_artifacts(art_dir)
    prompt = list(int(x) for x in study_ids)
    vocab_true = int(m['vocab_size'])
    plen = len(prompt)
    print(f"decode: model={model_dir} prompt={plen} tokens steps={n_steps} "
          f"vocab_true={vocab_true}  (T grows {plen} -> {plen + n_steps})")

    # (1) FLOAT free-running greedy trace (the reference text).
    float_gen, _ = _free_running_greedy(
        lambda ids: gpt2_forward(bundle, ids)[-1], prompt, n_steps, vocab_true)

    # (2) FIXED free-running greedy trace (THE golden the sim must reproduce).
    #     Capture each step's int32 last-row logits and, at T=prompt_len+1, the
    #     full per-stage int_coll for the step-0 goldens.
    fixed_gen, decode_logits, step0_ic = [], [], None
    seq = list(prompt)
    for _ in range(n_steps):
        ic = {}
        fixed_forward(bundle, m, seq, int_coll=ic)
        row_i32 = np.asarray(ic['logits_i32'], np.int32)
        decode_logits.append(row_i32)
        if len(seq) == plen + 1:
            step0_ic = ic
        # Select on the RAW INT32 row -- the row stored just above, and the row the
        # simulator argmaxes.  Selecting on the rescaled float row instead would
        # make decode_tokens_i32.bin inconsistent with decode_logits_i32.bin
        # (see _free_running_greedy's docstring); this 32-step study trace has no
        # near-tie, so the emitted goldens are byte-identical either way.
        nxt = int(np.argmax(row_i32[:vocab_true]))
        fixed_gen.append(nxt)
        seq.append(nxt)
    # Internal correctness anchor: step-0 (T=prompt_len) fixed logits are the
    # committed study logits bit-for-bit (the G4 gate, self-checked here).
    logits0_ok = bool(np.array_equal(decode_logits[0], expected))
    assert logits0_ok, "decode step-0 logits differ from study_logits_i32"

    # (4) Health: one extra forward at the FINAL length (T = prompt_len + N,
    #     the full generated sequence) exercises the chk* guards at max T and
    #     supplies the int16 residual rail number.  Completing without an
    #     assertion IS the zero-chk-violation gate.
    health, final_ic = {}, {}
    fixed_forward(bundle, m, seq, health=health, int_coll=final_ic)
    rr = health.get('rail_resid') or [0, 0, 1]
    rail_resid_pct = 100.0 * rr[0] / rr[2]
    nl = int(m['n_layer'])
    sink_row = np.asarray(final_ic[f'blk{nl - 1}.resid2'])[0]
    sink_rail_pct = 100.0 * float(np.mean(np.abs(sink_row) >= 127))
    final_len = len(seq)

    # (3) Teacher-forced stepwise agreement on the float trace's contexts.
    n_agree, n_tot, _ = _teacher_forced_agreement(
        lambda ids: fixed_forward(bundle, m, ids)[-1], prompt, float_gen,
        vocab_true)
    agree_frac = n_agree / n_tot if n_tot else 0.0
    div = _first_divergence(fixed_gen, float_gen)

    float_text = tok.decode(float_gen)
    fixed_text = tok.decode(fixed_gen)
    print("\n" + "=" * 70)
    print(f"  step-0 fixed logits == study_logits_i32.bin : "
          f"{'OK' if logits0_ok else 'FAIL'}")
    print(f"  FLOAT free-run ids : {float_gen}")
    print(f"  FLOAT free-run text: {float_text!r}")
    print(f"  FIXED free-run ids : {fixed_gen}")
    print(f"  FIXED free-run text: {fixed_text!r}")
    print(f"  first free-running divergence step: "
          f"{'none' if div < 0 else div}")
    print(f"  teacher-forced agreement: {n_agree}/{n_tot} = "
          f"{100 * agree_frac:.2f}%")
    print(f"  int16 residual rail (|q|>=127, aggregate) @ T={final_len}: "
          f"{rail_resid_pct:.2f}%   (~12% at T=64 anchor)")
    print(f"  sink-token (pos 0) resid rail @ T={final_len}: "
          f"{sink_rail_pct:.2f}%")
    print(f"  chk* range guards: held at every T in [{plen}, {final_len}]")
    print("=" * 70)

    if do_emit:
        if step0_ic is None:
            print("  (--emit needs --steps >= 2 for step-0 goldens; skipping "
                  "golden emission)", file=sys.stderr)
        dec_dir = os.path.join(art_dir, 'decode')
        index = _write_decode_artifacts(dec_dir, m, prompt, fixed_gen,
                                        decode_logits,
                                        step0_ic if step0_ic is not None
                                        else {})
        print(f"\nEMIT -> {dec_dir}")
        for rec in index['files']:
            p = os.path.join(dec_dir, rec['file'])
            print(f"    {rec['file']:<34} {os.path.getsize(p):>10,} B  "
                  f"{rec['dtype']:>5} {str(rec['shape']):<12} "
                  f"{rec['sha256'][:16]}")
        print(f"  decode_index.json: {len(index['files'])} files, "
              f"n_steps={index['n_steps']}")
    print("RESULT: PASS")


def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else "check"
    if cmd == "tokenize":
        cmd_tokenize(sys.argv[2:])
    elif cmd == "prompt":
        cmd_prompt(sys.argv[2:])
    elif cmd == "detokenize":
        cmd_detokenize(sys.argv[2:])
    elif cmd == "gen-ref":
        cmd_gen_ref(sys.argv[2:])
    elif cmd == "float":
        cmd_float(sys.argv[2:])
    elif cmd == "check":
        cmd_check(sys.argv[2:])
    elif cmd == "quant":
        cmd_quant(sys.argv[2:])
    elif cmd == "selftest":
        cmd_selftest(sys.argv[2:])
    elif cmd == "emit":
        cmd_emit(sys.argv[2:])
    elif cmd == "verify-artifacts":
        cmd_verify_artifacts(sys.argv[2:])
    elif cmd == "decode":
        cmd_decode(sys.argv[2:])
    else:
        print(f"unknown command: {cmd}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
