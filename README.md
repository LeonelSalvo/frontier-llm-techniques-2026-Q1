# llm-techniques-from-scratch

From-scratch PyTorch implementations of three modern LLM techniques, each a self-contained,
self-checking module: the Muon optimizer (orthogonalized-momentum, Newton-Schulz),
Multi-Token Prediction (a 2nd head predicting t+2), and a byte-pair-encoding tokenizer.

Each module runs on its own with no cross-imports, executes a small self-test on
`python <module>.py`, and asserts that the technique does what it claims.

## Muon optimizer — `muon.py`

Muon orthogonalizes the momentum of 2D weight matrices before each step, pushing the
update's singular values toward 1 via a few Newton-Schulz iterations (no SVD). This spreads
the update across directions instead of letting a few dominate. Non-matrix parameters fall
back to a plain momentum step.

```
python muon.py            # self-test, then write the benchmark plot
python muon.py --benchmark  # benchmark only
```

The benchmark trains the same MLP regression task twice — once with AdamW, once with Muon —
for ~300 steps each and saves `muon_vs_adamw.png` comparing the two loss curves on the same
axes.

## Multi-Token Prediction — `mtp.py`

A normal language-model head predicts the next token (t+1). MTP adds a second head that
predicts the token two ahead (t+2) from the same hidden state, giving a denser training
signal. The module inlines the small transformer pieces it needs (RMSNorm, GQA attention,
SwiGLU FFN, RoPE) so it has no external dependencies.

```
python mtp.py
```

## BPE tokenizer — `bpe.py`

Byte-pair encoding starts from the 256 raw bytes and repeatedly merges the most frequent
adjacent pair into a new token, packing common chunks into single tokens for shorter
sequences. The self-test trains on an embedded text sample, verifies the encode/decode
round-trip is exact, and reports the compression ratio against raw bytes.

```
python bpe.py
```

## Setup

```
pip install -r requirements.txt
```

---

These modules were factored out of the companion repos modern-nanoGPT (dense transformer)
and nano-moe-mla (sparse MoE+MLA).
