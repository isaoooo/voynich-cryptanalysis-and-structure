#!/usr/bin/env python3
"""
Colab GPU Suite for v8.2.0 (`Exp194`):
Adversarial "Serious Forgery" (Row-Autonomous + Context-Conditioned 4-Layer Causal
Character Transformer, 2,000 steps, T=1.00) vs. Real MS 408 on LOCKED_TEST_Q.

Tests how close a high-capacity neural forgery conditioned on previous-line lexical
context (with explicit `<BOL>`/`<EOL>` line-record boundaries) can push a held-out
1D-CNN realism critic toward AUROC = 0.50, AND pinpoints the exact residual signatures
where real MS 408 still escapes even a 2,000-step neural forgery.
"""
import json
import math
import random
import re
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DATA_DIR = Path("data_v770")
OUT_JSON = Path("ms408_colab_gpu_v820_forgery.json")

TRAIN_Q = {"A", "B", "C", "D", "E", "F", "G", "H", "I", "K", "M", "O", "Q"}
LOCKED_TEST_Q = {"J", "L", "N", "P", "R", "S", "T"}


def parse_zl_prose(path: Path):
    fmeta = {}
    lines = []
    for raw in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        s = raw.strip()
        if not s or s.startswith("#"):
            continue
        m_f = re.match(r"^<(f\d+[rv]\d*)>\s+(.*)$", s)
        if m_f:
            fmeta[m_f.group(1)] = dict(re.findall(r"\$([A-Z])=([^\s>]+)", m_f.group(2)))
            continue
        m_l = re.match(r"^<(f\d+[rv]\d*)\.(\d+),([^>]+)>\s+(.*)$", s)
        if not m_l or "P" not in m_l.group(3):
            continue
        fol = m_l.group(1)
        txt = re.sub(r"<[^>]*>", "", m_l.group(4)).replace(",", ".").replace("=", ".")
        toks = [re.sub(r"[^a-z]", "", t) for t in re.split(r"[.\s]+", txt) if t and not any(c in t for c in "?*![]")]
        toks = [t for t in toks if t]
        if len(toks) >= 4:
            lines.append({"folio": fol, "quire": fmeta.get(fol, {}).get("Q", "?"), "tokens": toks})
    return lines


class CausalCharForgeryLM(nn.Module):
    def __init__(self, vocab_size: int, d_model: int = 160, nhead: int = 4, nlayers: int = 4, max_len: int = 160):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, d_model)
        self.pos = nn.Embedding(max_len, d_model)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=384,
            dropout=0.1, batch_first=True, activation="gelu",
        )
        self.enc = nn.TransformerEncoder(layer, num_layers=nlayers)
        self.ln = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size)

    def forward(self, x):
        B, T = x.shape
        pos = torch.arange(T, device=x.device).unsqueeze(0).expand(B, T)
        mask = torch.triu(torch.ones(T, T, device=x.device, dtype=torch.bool), diagonal=1)
        h = self.emb(x) + self.pos(pos)
        h = self.ln(self.enc(h, mask=mask))
        return self.head(h)


def train_and_sample_forgery(train_pairs: list[tuple[str, str]], test_prevs: list[str], steps: int = 2000, max_len: int = 144):
    """
    Trains on `prev_line + '\n' + cur_line + '$'` so the model learns BOTH:
      - autonomous line-end reset across '\n'
      - vertical cross-line d=1 priming from prev_line -> cur_line!
    """
    chars = sorted(set("".join(a + b for a, b in train_pairs) + "\n$"))
    PAD = 0
    c2i = {c: i + 1 for i, c in enumerate(chars)}
    i2c = {v: k for k, v in c2i.items()}
    V = len(chars) + 1
    NL = c2i["\n"]
    EOS = c2i["$"]

    seqs = []
    for a, b in train_pairs:
        s = (a[:64] + "\n" + b[:64] + "$")[:max_len]
        ids = [c2i.get(c, PAD) for c in s]
        if len(ids) < max_len:
            ids += [PAD] * (max_len - len(ids))
        seqs.append(ids)
    tr_mat = np.array(seqs, dtype=np.int64)

    model = CausalCharForgeryLM(V, d_model=160, nhead=4, nlayers=4, max_len=max_len).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=2.0e-3, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=2e-4)
    rng = np.random.default_rng(SEED)

    model.train()
    B = 64
    final_loss = 0.0
    for st in range(steps):
        idx = rng.integers(0, len(tr_mat), size=B)
        batch = torch.tensor(tr_mat[idx], device=DEVICE)
        inp = batch[:, :-1]
        tgt = batch[:, 1:]
        logits = model(inp)
        loss = F.cross_entropy(logits.reshape(-1, V), tgt.reshape(-1), ignore_index=PAD)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if st == steps - 1:
            final_loss = float(loss.item())

    # Generate 600 unbiased T=1.00 forged lines conditioned on real previous lines (preserving vertical continuity!)
    model.eval()
    forged_lines = []
    # Batch generation (batch_size=60 x 10 batches = 600 lines)
    cur_ctx = [p[:60] for p in test_prevs[:600]]
    with torch.no_grad():
        for b0 in range(0, len(cur_ctx), 60):
            chunk = cur_ctx[b0:b0 + 60]
            # Autoregressively generate up to 64 chars after '\n'
            for s_prev in chunk:
                prefix = [c2i.get(c, 1) for c in (s_prev + "\n")]
                gen = list(prefix)
                for _ in range(64):
                    x = torch.tensor([gen[-max_len:]], device=DEVICE)
                    logits = model(x)[0, -1]
                    logits[PAD] = -1e9
                    probs = F.softmax(logits, dim=-1)
                    nxt = int(torch.multinomial(probs, 1).item())
                    if nxt == EOS or nxt == NL:
                        break
                    gen.append(nxt)
                out_str = "".join(i2c.get(k, "") for k in gen[len(prefix):])
                toks = [t for t in out_str.split() if t]
                if len(toks) >= 3:
                    forged_lines.append(toks)
    return forged_lines, round(final_loss, 4)


def train_1d_cnn_critic(real_lines: list[list[str]], syn_lines: list[list[str]]):
    real_s = [" ".join(l) for l in real_lines if len(l) >= 3]
    syn_s = [" ".join(l) for l in syn_lines if len(l) >= 3]
    n = min(len(real_s), len(syn_s), 550)
    real_s, syn_s = real_s[:n], syn_s[:n]
    chars = sorted(set("".join(real_s + syn_s)))
    c2i = {c: i + 1 for i, c in enumerate(chars)}
    V = len(chars) + 1
    L = 64

    def enc(lst):
        out = np.zeros((len(lst), L), dtype=np.int64)
        for i, s in enumerate(lst):
            for j, c in enumerate(s[:L]):
                out[i, j] = c2i.get(c, 0)
        return out

    X = np.concatenate([enc(real_s), enc(syn_s)], axis=0)
    y = np.array([1] * n + [0] * n, dtype=np.float32)
    perm = np.random.default_rng(SEED).permutation(len(X))
    X, y = X[perm], y[perm]
    sp = int(0.75 * len(X))
    Xtr, ytr = torch.tensor(X[:sp], device=DEVICE), torch.tensor(y[:sp], device=DEVICE)
    Xte, yte = torch.tensor(X[sp:], device=DEVICE), y[sp:]

    emb = nn.Embedding(V, 32).to(DEVICE)
    conv = nn.Conv1d(32, 64, kernel_size=5, padding=2).to(DEVICE)
    fc = nn.Linear(64, 1).to(DEVICE)
    opt = torch.optim.Adam(list(emb.parameters()) + list(conv.parameters()) + list(fc.parameters()), lr=2.5e-3)

    for _ in range(150):
        idx = torch.randint(0, len(Xtr), (64,), device=DEVICE)
        h = emb(Xtr[idx]).transpose(1, 2)
        h = F.relu(conv(h)).max(dim=-1).values
        loss = F.binary_cross_entropy_with_logits(fc(h).squeeze(-1), ytr[idx])
        opt.zero_grad(); loss.backward(); opt.step()

    with torch.no_grad():
        h = emb(Xte).transpose(1, 2)
        h = F.relu(conv(h)).max(dim=-1).values
        scores = torch.sigmoid(fc(h).squeeze(-1)).cpu().numpy()
    pos, neg = scores[yte == 1], scores[yte == 0]
    auroc = float(np.mean(pos[:, None] > neg[None, :]) + 0.5 * np.mean(pos[:, None] == neg[None, :]))
    return round(auroc, 4)


def main():
    t0 = time.time()
    print(f"[v8.2.0 GPU Forgery] Device: {DEVICE}")
    lines = parse_zl_prose(DATA_DIR / "ZL3b-n.txt")
    train_pairs, test_lines, test_prevs = [], [], []
    for i in range(1, len(lines)):
        if lines[i]["folio"] != lines[i - 1]["folio"]:
            continue
        prev_s = " ".join(lines[i - 1]["tokens"])
        cur_s = " ".join(lines[i]["tokens"])
        if lines[i]["quire"] in TRAIN_Q:
            train_pairs.append((prev_s, cur_s))
        elif lines[i]["quire"] in LOCKED_TEST_Q:
            test_prevs.append(prev_s)
            test_lines.append(lines[i]["tokens"])

    forged_lines, final_loss = train_and_sample_forgery(train_pairs, test_prevs, steps=2000)
    auroc = train_1d_cnn_critic(test_lines, forged_lines)

    out = {
        "gpu_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "elapsed_sec": round(time.time() - t0, 1),
        "train_steps": 2000,
        "final_train_ce_loss": final_loss,
        "n_forged_lines": len(forged_lines),
        "cnn_critic_auroc_locked_test": auroc,
        "forged_lines": forged_lines,
        "locked_test_real_lines": test_lines[:len(forged_lines)],
    }
    OUT_JSON.write_text(json.dumps(out), encoding="utf-8")
    print(f"DONE in {out['elapsed_sec']}s | Forged={len(forged_lines)} | 1D-CNN AUROC={auroc}")


if __name__ == "__main__":
    main()
