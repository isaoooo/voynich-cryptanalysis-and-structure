#!/usr/bin/env python3
"""
Colab GPU Script (Tesla T4): Causal Activation Steering & Feature Ablation on MS 408
Transformer Sparse Autoencoder (`Exp123`).

1. Trains the 3-layer Causal Transformer (`d=128, 4h, block=192`) on Odd Quires + `128 -> 512`
   ReLU Sparse Autoencoder on Layer-2 word-final activations (`Blind Even Quires`).
2. Identifies monosemantic SAE feature groups (`rel_pos`, `currier_B`, `ends_y/-dy`, `random_ctrl`).
3. Performs **3 Causal Interventions** on Blind Even Quires:
   - **Intervention A (Causal Feature Ablation)**: Zero-ablates each SAE feature group in Layer-2
     residual stream during forward pass and measures exact `Δ b/ch` degradation on Blind Even Quires.
   - **Intervention B (Currier A -> B Causal Activation Steering)**: On Blind Even Currier-A lines,
     injects `+α * v_CurrierB` into Layer 2 and measures whether next-character probability causally
     shifts toward Currier-B characteristic suffixes (`-edy` / `d` after `e`) vs. random steering!
   - **Intervention C (`rel_pos` Line-End Causal Steering)**: On strictly line-interior positions,
     injects `+α * v_rel_pos` into Layer 2 and measures whether line-closing character probabilities
     (`m`, `\n`) causally jump vs. negative `-α` and random steering!
Outputs compact JSON -> `/content/ms408_colab_gpu_sae_causal_steering.json`
"""
import json
import math
import random
import re
import time
from collections import defaultdict
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"[GPU-123] Using device: {DEVICE} ({torch.cuda.get_device_name(0) if DEVICE == 'cuda' else 'CPU'})")
torch.manual_seed(12301)
np.random.seed(12301)
random.seed(12301)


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

    def forward_hidden(self, idx):
        B, T = idx.shape
        pos = torch.arange(T, device=idx.device)
        x = self.tok_emb(idx) + self.pos_emb(pos)[None, :, :]
        mask = torch.triu(torch.ones(T, T, device=idx.device, dtype=torch.bool), diagonal=1)
        for blk in self.blocks:
            x = blk(x, mask)
        return self.ln_f(x)

    def forward(self, idx):
        return self.head(self.forward_hidden(idx))


class SparseAutoencoder(nn.Module):
    def __init__(self, d_in=128, d_dict=512):
        super().__init__()
        self.enc = nn.Linear(d_in, d_dict)
        self.dec = nn.Linear(d_dict, d_in)

    def forward(self, x):
        z = F.relu(self.enc(x))
        return self.dec(z), z


def main():
    t0 = time.time()
    zl_path = next((p for p in [Path("/content/ZL3b-n.txt"), Path("ZL3b-n.txt"), Path("data/ZL3b-n.txt")] if p.is_file()), None)
    assert zl_path is not None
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

    # Extract Layer-2 hidden states across Blind Even Quires
    n_va = len(va)
    H_all = np.zeros((n_va, 128), dtype=np.float32)
    scored = np.zeros(n_va, dtype=bool)
    stride = 96
    with torch.no_grad():
        for start in range(0, n_va - 1, stride):
            end = min(start + block_size, n_va - 1)
            if end - start < 2:
                break
            h_np = model.forward_hidden(va[start:end][None, :])[0].cpu().numpy()
            keep_from = 0 if start == 0 else (block_size - stride)
            for k in range(keep_from, end - start):
                pos = start + k
                if not scored[pos]:
                    H_all[pos] = h_np[k]
                    scored[pos] = True

    # Collect word-final activations + labels for SAE
    acts, labels = [], []
    cursor = 0
    for fol, q, lang, toks in even_lines:
        L = len(toks)
        for j, w in enumerate(toks):
            w_end = cursor + len(w) - 1
            if scored[w_end]:
                acts.append(H_all[w_end])
                labels.append([
                    j / max(L - 1, 1),
                    1.0 if lang == "B" else 0.0,
                    1.0 if w.endswith(("y", "dy")) else 0.0,
                    1.0 if w.endswith(("m", "g")) else 0.0,
                ])
            cursor += len(w) + 1

    X_act = np.array(acts, dtype=np.float32)
    Y_lbl = np.array(labels, dtype=np.float32)
    mu_x = torch.tensor(X_act.mean(axis=0, keepdims=True), dtype=torch.float32, device=DEVICE)
    sd_x = torch.tensor(np.maximum(X_act.std(axis=0, keepdims=True), 1e-5), dtype=torch.float32, device=DEVICE)
    X_t = (torch.tensor(X_act, dtype=torch.float32, device=DEVICE) - mu_x) / sd_x

    sae = SparseAutoencoder(128, 512).to(DEVICE)
    opt_s = torch.optim.Adam(sae.parameters(), lr=3e-3)
    for _ in range(700):
        perm = torch.randperm(len(X_t), device=DEVICE)
        for bs in range(0, len(X_t), 1024):
            xb = X_t[perm[bs:bs + 1024]]
            xh, z = sae(xb)
            loss = F.mse_loss(xh, xb) + 0.06 * z.abs().mean()
            opt_s.zero_grad(set_to_none=True)
            loss.backward()
            opt_s.step()
        with torch.no_grad():
            sae.dec.weight.data /= torch.clamp(sae.dec.weight.data.norm(dim=0, keepdim=True), min=1e-6)
    sae.eval()

    with torch.no_grad():
        _, Z_t = sae(X_t)
        Z_np = Z_t.cpu().numpy()

    Y_std = (Y_lbl - Y_lbl.mean(axis=0, keepdims=True)) / np.maximum(Y_lbl.std(axis=0, keepdims=True), 1e-6)
    groups = {"rel_pos": [], "currier_B": [], "ends_y_dy": [], "ends_m_g": []}
    g_names = ["rel_pos", "currier_B", "ends_y_dy", "ends_m_g"]
    # Also compute signed steering directions in residual space (d=128)
    steer_dirs = {}
    for gi, gn in enumerate(g_names):
        corrs = np.zeros(512, dtype=np.float64)
        for f in range(512):
            zf = Z_np[:, f]
            if (zf > 0.05).sum() >= 30:
                corrs[f] = float(((zf - zf.mean()) / max(zf.std(), 1e-6) * Y_std[:, gi]).mean())
        top_f = [int(f) for f in np.argsort(-np.abs(corrs))[:12] if abs(corrs[f]) >= 0.18]
        groups[gn] = top_f
        # Signed weighted sum of decoder columns in original unstandardized hidden space
        dec_W = sae.dec.weight.detach().cpu().numpy()  # (128, 512)
        v = np.zeros(128, dtype=np.float32)
        for f in top_f:
            v += float(np.sign(corrs[f]) * abs(corrs[f])) * dec_W[:, f]
        v = v / max(float(np.linalg.norm(v)), 1e-6)
        steer_dirs[gn] = torch.tensor(v, dtype=torch.float32, device=DEVICE) * sd_x[0]

    # Random orthogonal-ish control direction & random feature group
    rng = np.random.default_rng(12305)
    active_all = [f for f in range(512) if (Z_np[:, f] > 0.05).sum() >= 30]
    groups["random_12_ctrl"] = [int(x) for x in rng.choice(active_all, size=min(12, len(active_all)), replace=False)]
    v_rand = rng.normal(size=128).astype(np.float32)
    v_rand /= np.linalg.norm(v_rand)
    steer_dirs["random_ctrl"] = torch.tensor(v_rand, dtype=torch.float32, device=DEVICE) * sd_x[0]

    # --- INTERVENTION A: Causal SAE Feature-Group Zero-Ablation on Blind Even Quires ---
    def _eval_with_sae_ablation(ablate_idxs: list[int] | None) -> float:
        tot_bits, tot_n = 0.0, 0
        with torch.no_grad():
            for start in range(0, min(n_va - 1, 60000), stride):
                end = min(start + block_size, n_va - 1)
                if end - start < 2:
                    break
                h = model.forward_hidden(va[start:end][None, :])  # (1, T, 128)
                if ablate_idxs is not None:
                    h_std = (h - mu_x) / sd_x
                    _, z = sae(h_std)
                    if len(ablate_idxs) > 0:
                        z[:, :, ablate_idxs] = 0.0
                    h = sae.dec(z) * sd_x + mu_x
                logits = model.head(h)[0]
                yb = va[start + 1:end + 1]
                lp = F.log_softmax(logits, dim=-1)
                nll = -lp[torch.arange(end - start, device=DEVICE), yb] / math.log(2.0)
                kf = 0 if start == 0 else (block_size - stride)
                tot_bits += float(nll[kf:].sum().item())
                tot_n += int(end - start - kf)
        return tot_bits / max(tot_n, 1)

    base_bpc = _eval_with_sae_ablation(None)
    sae_recon_bpc = _eval_with_sae_ablation([])
    ablation_res = {"baseline_no_sae_bpc": round(base_bpc, 5), "sae_passthrough_bpc": round(sae_recon_bpc, 5)}
    for gn, idxs in groups.items():
        b_ab = _eval_with_sae_ablation(idxs)
        ablation_res[f"ablate_{gn}"] = {
            "n_features_ablated": len(idxs),
            "bpc": round(b_ab, 5),
            "delta_bpc_vs_sae_passthrough": round(b_ab - sae_recon_bpc, 5),
        }

    # --- INTERVENTION B: Currier A -> B Causal Activation Steering (`+α * v_CurrierB`) ---
    # Measure P(next char == 'd' | current char == 'e') and P(next char == 'y' | current char == 'd') on Blind Even Currier-A lines!
    ev_a_str = "\n".join(" ".join(l[3]) for l in even_lines if l[2] == "A") + "\n"
    va_a = torch.tensor([c2i[c] for c in ev_a_str], dtype=torch.long, device=DEVICE)
    id_e, id_d, id_y, id_m, id_nl, id_sp = c2i["e"], c2i["d"], c2i["y"], c2i["m"], c2i["\n"], c2i[" "]

    def _steer_currier_a(vec: torch.Tensor, alpha: float) -> dict:
        p_d_after_e, p_y_after_d = [], []
        with torch.no_grad():
            for start in range(0, min(len(va_a) - 1, 35000), stride):
                end = min(start + block_size, len(va_a) - 1)
                if end - start < 2:
                    break
                xb = va_a[start:end]
                h = model.forward_hidden(xb[None, :]) + alpha * vec[None, None, :]
                probs = F.softmax(model.head(h)[0], dim=-1)
                kf = 0 if start == 0 else (block_size - stride)
                for k in range(kf, end - start):
                    ch_i = int(xb[k].item())
                    if ch_i == id_e:
                        p_d_after_e.append(float(probs[k, id_d].item()))
                    elif ch_i == id_d:
                        p_y_after_d.append(float(probs[k, id_y].item()))
        return {
            "p_d_after_e": round(float(np.mean(p_d_after_e)), 5),
            "p_y_after_d": round(float(np.mean(p_y_after_d)), 5),
        }

    steer_b_res = {
        "alpha_0_baseline": _steer_currier_a(steer_dirs["currier_B"], 0.0),
        "alpha_pos1_5_currierB": _steer_currier_a(steer_dirs["currier_B"], 1.5),
        "alpha_neg1_5_currierA": _steer_currier_a(steer_dirs["currier_B"], -1.5),
        "alpha_pos1_5_random_ctrl": _steer_currier_a(steer_dirs["random_ctrl"], 1.5),
    }

    # --- INTERVENTION C: `rel_pos` Line-End Causal Steering (`+α * v_rel_pos`) on Interior Words ---
    def _steer_rel_pos(vec: torch.Tensor, alpha: float) -> dict:
        p_m, p_nl = [], []
        with torch.no_grad():
            for start in range(0, min(n_va - 1, 35000), stride):
                end = min(start + block_size, n_va - 1)
                if end - start < 2:
                    break
                xb = va[start:end]
                h = model.forward_hidden(xb[None, :]) + alpha * vec[None, None, :]
                probs = F.softmax(model.head(h)[0], dim=-1)
                kf = 0 if start == 0 else (block_size - stride)
                for k in range(kf, end - start):
                    ch_i = int(xb[k].item())
                    if ch_i not in (id_sp, id_nl):
                        p_m.append(float(probs[k, id_m].item()))
                        p_nl.append(float(probs[k, id_nl].item()))
        return {
            "mean_p_m": round(float(np.mean(p_m)), 5),
            "mean_p_newline": round(float(np.mean(p_nl)), 5),
        }

    steer_pos_res = {
        "alpha_0_baseline": _steer_rel_pos(steer_dirs["rel_pos"], 0.0),
        "alpha_pos1_5_toward_line_end": _steer_rel_pos(steer_dirs["rel_pos"], 1.5),
        "alpha_neg1_5_toward_line_start": _steer_rel_pos(steer_dirs["rel_pos"], -1.5),
        "alpha_pos1_5_random_ctrl": _steer_rel_pos(steer_dirs["random_ctrl"], 1.5),
    }

    out = {
        "gpu_device": torch.cuda.get_device_name(0) if DEVICE == "cuda" else "CPU",
        "runtime_sec": round(time.time() - t0, 1),
        "intervention_A_causal_sae_ablation": ablation_res,
        "intervention_B_currierA_to_B_steering": steer_b_res,
        "intervention_C_rel_pos_line_end_steering": steer_pos_res,
    }
    out_path = zl_path.parent / "ms408_colab_gpu_sae_causal_steering.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[GPU-123] DONE in {out['runtime_sec']}s -> {out_path}")
    print("  Ablation:", json.dumps(ablation_res))
    print("  Currier A->B Steer:", json.dumps(steer_b_res))
    print("  RelPos Steer:", json.dumps(steer_pos_res))


if __name__ == "__main__":
    main()
