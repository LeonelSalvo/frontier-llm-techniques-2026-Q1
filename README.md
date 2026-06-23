# frontier-llm-techniques-2026-Q1

From-scratch PyTorch implementations of techniques that are at the **frontier of open LLMs as of
2026‑Q1** — each a self-contained, self-checking module. The date is a snapshot: a technique earns
"frontier" by still shipping in the newest models, not by when it was invented.

- **Muon optimizer** — used to train **Kimi K2 / K2.5** (Moonshot, trillion-param MoE, Jan 2026).
- **Multi-Token Prediction** — shipped in **DeepSeek‑V3/V4, Gemma 4, GLM‑5.1, Qwen 3.x** (2026).
- **BPE tokenizer** — included as a **foundational base technique** (universal since GPT‑2), not a
  frontier item; it's here because the other two are studied alongside a tokenizer.

Each module runs on its own with no cross-imports, executes a small self-test on `python <module>.py`,
and asserts that the technique does what it claims.

## Frontier

### Muon optimizer — `muon.py`

Muon orthogonalizes the momentum of 2D weight matrices before each step, pushing the update's singular
values toward 1 via a few Newton-Schulz iterations (no SVD). This spreads the update across directions
instead of letting a few dominate. Non-matrix parameters fall back to a plain momentum step.

```
python muon.py              # self-test, then write the benchmark plot
python muon.py --benchmark  # benchmark only
```

The benchmark trains the same MLP regression task twice — once with AdamW, once with Muon — for ~300
steps each and saves `muon_vs_adamw.png` comparing the two loss curves on the same axes.

### Multi-Token Prediction — `mtp.py`

A normal language-model head predicts the next token (t+1). MTP adds a second head that predicts the
token two ahead (t+2) from the same hidden state, giving a denser training signal (and, at inference,
draft tokens for speculative decoding). The module inlines the small transformer pieces it needs
(RMSNorm, GQA attention, SwiGLU FFN, RoPE) so it has no external dependencies.

```
python mtp.py
```

## Base technique

### BPE tokenizer — `bpe.py`

Byte-pair encoding starts from the 256 raw bytes and repeatedly merges the most frequent adjacent pair
into a new token, packing common chunks into single tokens for shorter sequences. Foundational rather
than frontier, but included as the from-scratch reference (the "how it works" receipt). The self-test
trains on an embedded text sample, verifies the encode/decode round-trip is exact, and reports the
compression ratio against raw bytes.

```
python bpe.py
```

## Artifacts

Runs save what they produce, so nothing is lost: `muon.py` writes `muon_vs_adamw.png` (the AdamW-vs-Muon
loss curves) and `mtp.py` writes `mtp_losses.png` (both heads' losses dropping). PNGs are kept; any
checkpoints (`.pt`) are gitignored.

## Setup

```
pip install -r requirements.txt
```

---

These modules were factored out of the companion repos **modern-nanoGPT** (dense transformer) and
**nano-moe-mla** (sparse MoE+MLA + measurement). This repo is meant as a series: a new
`frontier-llm-techniques-YYYY-Qn` can snapshot whatever is at the frontier in a later period.
