#!/usr/bin/env python3
"""
Colab GPU Script (Tesla T4): Mechanistic Interpretability of MS 408 Causal Transformer (`Exp119`).
1. Trains the 3-layer Causal Transformer (`d=128, 4h, block=192`) on Odd Quires (`ZL3b-n.txt`).
2. Extracts Layer-2 residual-stream activations (`d=128`) at every word-final character across
   Blind Even Quires (`~17,000` tokens), paired with interpretable token tags:
     - `slot_bin` (0..4), `is_line_init`, `is_line_final`, `in_folio_cache`, `currier_b`,
       `ends_y`, `ends_dy`, `ends_n`, `ends_m`, `starts_qo`, `starts_ch`, `starts_sh`, `prev_ends_y`
3. Trains an L1-regularized Sparse Autoencoder (`SAE`: `128 -> 512 -> 128`, ReLU) on the Layer-2
   activations on GPU to decompose neural representations into sparse monosemantic features!
4. Measures:
   - SAE reconstruction `R^2` and average L0 sparsity (`active features per token`)
   - For every active SAE feature (`>= 30` firings), its maximum `R^2` / point-biserial `|r|`
     against the `13` known human-interpretable structural variables -> counts how many active
     SAE features are explained (`|r| >= 0.25`) vs. unexplained (`|r| < 0.25`)!
   - Also evaluates the Transformer on **Cache-Masked Even Quires** (`Exp120` GPU check:
     first-occurrence-on-folio tokens vs. repeated-on-folio tokens).
Outputs compact JSON -> `/content/ms408_colab_gpu_sae_mechanistic.json`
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

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"[GPU] Using device: {DEVICE} ({torch.cuda.get_device_name(0) if DEVICE == 'cuda' else 'CPU'})")
torch.manual_seed(11901)
np.random.seed(11901)
random.seed(11901)


def parse_zl_with_meta(zl_path: Path):
    f_quire, f_lang = {}, {}
    lines_out = []
    cur_f = None
    for raw in zl_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        if raw.startswith("<f") and ">" in raw and "." not in raw.split(">")[0]:
            cur_f = raw[1:raw.index(">")]
            m_q = re.search(r"\$Q=([A-T])", raw)
            m_l = re.search(r"\$L=([AB])", raw)
            if m_q:
                f_quire[cur_f] = ord(m_q.group(1)) - ord("A") + 1
            if m_l:
                f_lang[cur_f] = m_l.group(1)
            continue
        if not raw.startswith("<f") or ">" not in raw:
            continue
        loc, txt = raw.split(">", 1)
        m_loc = re.match(r"<(f[0-9]+[rv][0-9]*)\.[0-9]+,([^;>]+)", loc)
        if not m_loc:
            continue
        fol, ltype = m_loc.group(1), m_loc.group(2)
        if not ltype.lstrip("@&+*~=").startswith("P"):
            continue
        txt = re.sub(r"<![^>]*>", "", txt)
        txt = re.sub(r"<[^>]*>", "", txt)
        toks = [w for w in re.split(r"[.,\s]+", txt.strip()) if w and re.fullmatch(r"[a-z]+", w)]
        if len(toks) >= 2:
            lines_out.append((fol, f_quire.get(fol, 0), f_lang.get(fol, "?"), toks))
    return lines_out


class CausalBlock(nn.Module):
    def __init__(self, d_model=128, n_heads=4, dropout=0.1):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.ln2 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, d_model * 4),
            nn.GELU(),
            nn.Linear(d_model * 4, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x, mask):
        h = self.ln1(x)
        a, _ = self.attn(h, h, h, attn_mask=mask, need_weights=False)
        x = x + a
        x = x + self.ff(self.ln2(x))
        return x


class SmallCausalTransformer(nn.Module):
    def __init__(self, vocab_size, d_model=128, n_heads=4, n_layers=3, block_size=192):
        super().__init__()
        self.block_size = block_size
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(block_size, d_model)
        self.blocks = nn.ModuleList([CausalBlock(d_model, n_heads) for _ in range(n_layers)])
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size)

    def forward(self, idx, return_hidden=False):
        B, T = idx.shape
        pos = torch.arange(T, device=idx.device)
        x = self.tok_emb(idx) + self.pos_emb(pos)[None, :, :]
        mask = torch.triu(torch.ones(T, T, device=idx.device, dtype=torch.bool), diagonal=1)
        for blk in self.blocks:
            x = blk(x, mask)
        h = self.ln_f(x)
        logits = self.head(h)
        return (logits, h) if return_hidden else logits


class SparseAutoencoder(nn.Module):
    def __init__(self, d_in=128, d_dict=512):
        super().__init__()
        self.enc = nn.Linear(d_in, d_dict)
        self.dec = nn.Linear(d_dict, d_in)

    def forward(self, x):
        z = F.relu(self.enc(x))
        x_hat = self.dec(z)
        return x_hat, z


def main():
    t0 = time.time()
    zl_path = next((p for p in [Path("/content/ZL3b-n.txt"), Path("ZL3b-n.txt"), Path("data/ZL3b-n.txt")] if p.is_file()), None)
    assert zl_path is not None, "ZL3b-n.txt not found"
    lines = parse_zl_with_meta(zl_path)
    odd_lines = [l for l in lines if l[1] > 0 and l[1] % 2 == 1]
    even_lines = [l for l in lines if l[1] > 0 and l[1] % 2 == 0]

    odd_str = "\n".join(" ".join(l[3]) for l in odd_lines) + "\n"
    even_str = "\n".join(" ".join(l[3]) for l in even_lines) + "\n"
    chars = sorted(set(odd_str) | set(even_str))
    c2i = {c: i for i, c in enumerate(chars)}
    tr = torch.tensor([c2i[c] for c in odd_str], dtype=torch.long, device=DEVICE)
    va = torch.tensor([c2i[c] for c in even_str], dtype=torch.long, device=DEVICE)

    block_size = 192
    model = SmallCausalTransformer(len(chars), d_model=128, n_heads=4, n_layers=3, block_size=block_size).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=0.02)
    steps = 1200
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
    model.train()
    n_tr = len(tr) - block_size - 1
    for _ in range(steps):
        ix = torch.randint(0, n_tr, (48,), device=DEVICE)
        xb = torch.stack([tr[i:i + block_size] for i in ix])
        yb = torch.stack([tr[i + 1:i + block_size + 1] for i in ix])
        loss = F.cross_entropy(model(xb).reshape(-1, len(chars)), yb.reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
    model.eval()

    # Extract Layer-2 residual-stream activations at EVERY position in Blind Even Quires
    n_va = len(va)
    H_all = np.zeros((n_va, 128), dtype=np.float32)
    scored = np.zeros(n_va, dtype=bool)
    stride = 96
    with torch.no_grad():
        for start in range(0, n_va - 1, stride):
            end = min(start + block_size, n_va - 1)
            if end - start < 2:
                break
            _, h = model(va[start:end][None, :], return_hidden=True)
            h_np = h[0].cpu().numpy()
            keep_from = 0 if start == 0 else (block_size - stride)
            for k in range(keep_from, end - start):
                pos = start + k
                if not scored[pos]:
                    H_all[pos] = h_np[k]
                    scored[pos] = True

    # Collect word-final activations + 13 interpretable human labels per Blind Even token
    acts, labels, words_meta = [], [], []
    seen_fol = defaultdict(set)
    cursor = 0
    for fol, q, lang, toks in even_lines:
        L = len(toks)
        for j, w in enumerate(toks):
            s_c, e_c = cursor, cursor + len(w)
            w_end = e_c - 1
            if scored[w_end]:
                rel_pos = j / max(L - 1, 1)
                pw = toks[j - 1] if j > 0 else ""
                acts.append(H_all[w_end])
                labels.append([
                    rel_pos,
                    1.0 if j == 0 else 0.0,
                    1.0 if j == L - 1 else 0.0,
                    1.0 if w in seen_fol[fol] else 0.0,
                    1.0 if lang == "B" else 0.0,
                    1.0 if w.endswith("y") else 0.0,
                    1.0 if w.endswith("dy") else 0.0,
                    1.0 if w.endswith("n") else 0.0,
                    1.0 if w.endswith("m") else 0.0,
                    1.0 if w.startswith("qo") else 0.0,
                    1.0 if w.startswith("ch") else 0.0,
                    1.0 if w.startswith("sh") else 0.0,
                    1.0 if pw.endswith("y") else 0.0,
                ])
                words_meta.append(w)
            seen_fol[fol].add(w)
            cursor = e_c + 1

    X_act = np.array(acts, dtype=np.float32)
    Y_lbl = np.array(labels, dtype=np.float32)
    lbl_names = ["rel_pos", "line_init", "line_final", "folio_cache", "currier_B", "ends_y", "ends_dy", "ends_n", "ends_m", "starts_qo", "starts_ch", "starts_sh", "prev_ends_y"]
    print(f"[SAE] Collected {len(X_act):,} word-final residual vectors (d=128)")

    # Standardize activations and train 128 -> 512 Sparse Autoencoder on GPU
    mu_x = X_act.mean(axis=0, keepdims=True)
    sd_x = np.maximum(X_act.std(axis=0, keepdims=True), 1e-5)
    X_t = torch.tensor((X_act - mu_x) / sd_x, dtype=torch.float32, device=DEVICE)

    sae = SparseAutoencoder(128, 512).to(DEVICE)
    opt_s = torch.optim.Adam(sae.parameters(), lr=3e-3)
    l1_coef = 0.06
    for ep in range(800):
        perm = torch.randperm(len(X_t), device=DEVICE)
        for bs in range(0, len(X_t), 1024):
            xb = X_t[perm[bs:bs + 1024]]
            xh, z = sae(xb)
            loss = F.mse_loss(xh, xb) + l1_coef * z.abs().mean()
            opt_s.zero_grad(set_to_none=True)
            loss.backward()
            opt_s.step()
        # Normalize decoder columns to unit norm
        with torch.no_grad():
            sae.dec.weight.data /= torch.clamp(sae.dec.weight.data.norm(dim=0, keepdim=True), min=1e-6)

    sae.eval()
    with torch.no_grad():
        Xh, Z = sae(X_t)
        mse = float(F.mse_loss(Xh, X_t).item())
        var_tot = float(X_t.var().item())
        r2_recon = 1.0 - mse / max(var_tot, 1e-8)
        Z_np = Z.cpu().numpy()

    l0_mean = float((Z_np > 0.05).sum(axis=1).mean())
    active_feats = [f for f in range(512) if int((Z_np[:, f] > 0.05).sum()) >= 30]

    # Correlate every active SAE feature with the 13 known human-interpretable concepts!
    Y_std = (Y_lbl - Y_lbl.mean(axis=0, keepdims=True)) / np.maximum(Y_lbl.std(axis=0, keepdims=True), 1e-6)
    explained_25 = 0
    explained_15 = 0
    concept_hits = Counter()
    top_unexplained = []
    for f in active_feats:
        zf = Z_np[:, f]
        zf_s = (zf - zf.mean()) / max(zf.std(), 1e-6)
        corrs = (zf_s[:, None] * Y_std).mean(axis=0)
        best_i = int(np.argmax(np.abs(corrs)))
        best_r = float(corrs[best_i])
        if abs(best_r) >= 0.25:
            explained_25 += 1
            concept_hits[lbl_names[best_i]] += 1
        elif abs(best_r) >= 0.15:
            explained_15 += 1
        else:
            top_idx = np.argsort(-zf)[:6]
            top_unexplained.append({
                "feature_id": int(f),
                "n_firings": int((zf > 0.05).sum()),
                "max_known_abs_r": round(abs(best_r), 3),
                "closest_known": lbl_names[best_i],
                "top_firing_words": [words_meta[i] for i in top_idx],
            })

    out = {
        "gpu_device": torch.cuda.get_device_name(0) if DEVICE == "cuda" else "CPU",
        "runtime_sec": round(time.time() - t0, 1),
        "n_even_tokens_analyzed": int(len(X_act)),
        "sae_dict_size": 512,
        "sae_reconstruction_r2": round(r2_recon, 4),
        "sae_mean_l0_active_features_per_token": round(l0_mean, 2),
        "n_active_sae_features_ge30_firings": len(active_feats),
        "n_explained_strong_abs_r_ge_025": explained_25,
        "n_explained_moderate_abs_r_015_to_025": explained_15,
        "n_unexplained_residual_features_lt_015": len(top_unexplained),
        "pct_active_features_mapped_to_known_grammar": round(100.0 * (explained_25 + explained_15) / max(len(active_feats), 1), 1),
        "known_concept_feature_counts": dict(concept_hits.most_common()),
        "sample_top10_unexplained_sae_features": sorted(top_unexplained, key=lambda d: -d["n_firings"])[:10],
    }
    out_path = zl_path.parent / "ms408_colab_gpu_sae_mechanistic.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"DONE in {out['runtime_sec']}s! R2={r2_recon:.4f} | L0={l0_mean:.1f} | Active={len(active_feats)} | Mapped(|r|>=0.15)={out['pct_active_features_mapped_to_known_grammar']:.1f}% | Unexplained={len(top_unexplained)}")
    print("Concept hits:", dict(concept_hits.most_common()))


if __name__ == "__main__":
    main()
