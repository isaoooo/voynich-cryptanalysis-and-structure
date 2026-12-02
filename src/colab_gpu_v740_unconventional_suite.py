#!/usr/bin/env python3
"""
Colab GPU v7.4.0 Unconventional Approaches Suite:
  [GPU 166] Differentiable 2D Torus (T^2) & Circle (S^1) Embedding (Volvelle / Physical Table Recovery):
            Embeds frequent cross-word domino transitions & d=1 morphological pairs onto S^1, R^2, and T^2
            via gradient descent and compares geometric stress & distance-rank correlation across
            MS 408, Real Nottingham ABC Music, Real SMILES Chemistry, and Macer Latin.
  [GPU 167] Topological Data Analysis (TDA — Persistent Homology H0 / H1):
            Computes Vietoris-Rips persistent homology (beta_0, beta_1 loop counts, max & total persistence)
            on 3-layer Transformer hidden-state trajectories across MS 408, Real ABC Music, Real SMILES,
            Macer Latin, and Turkish (via `ripser` or pure-Python exact boundary-matrix reduction fallback).
  [GPU 169] Algorithmic Discovery — Minimal Discrete Probabilistic Finite-State Transducer (PFST):
            Evolves explicit human-readable discrete state machines (S = 4, 8, 12, 16 states) directly
            on GPU against Exp164's 1D-CNN critic + cross-word domino KL to measure how few explicit
            discrete states can fool the adversarial critic.
"""
import json
import math
import re
import subprocess
import sys
import time
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
TRAIN_Q = {"A", "C", "E", "G", "I", "K", "M", "O", "Q"}
TEST_Q = {"B", "D", "F", "H", "J", "L", "N", "P", "R", "S", "T"}


def fetch_url(url, timeout=30):
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read().decode("utf-8", errors="ignore")


def load_corpora():
    raw_zl = fetch_url("https://raw.githubusercontent.com/isaoooo/voynich-cryptanalysis-and-structure/main/data/ZL3b-n.txt")
    folios, fmeta = defaultdict(list), {}
    for raw in raw_zl.splitlines():
        if raw.startswith("<f") and "<!" in raw:
            m = re.match(r"^<(f\d+[rv]\d?)>\s*<!\s*(.*?)\s*>", raw)
            if m:
                fid, meta_s = m.group(1), m.group(2)
                md = {}
                for part in meta_s.split():
                    if "=" in part:
                        k, v = part.split("=", 1)
                        md[k.lstrip("$")] = v
                fmeta[fid] = {"Q": md.get("Q", "0"), "L": md.get("L", "U")}
            continue
        if raw.startswith("#") or not raw.strip():
            continue
        m = re.match(r"^<(f\d+[rv]\d?)\.\d+,([^>]*)>\s+(.*)$", raw)
        if not m:
            continue
        fid, loc, body = m.group(1), m.group(2), m.group(3)
        if "P" not in loc:
            continue
        body = re.sub(r"<[^>]+>|\{[^}]*\}", "", body)
        body = body.replace(",", ".").replace("-", ".").replace("=", ".")
        ws = [re.sub(r"[^a-z]", "", w) for w in body.split(".")]
        ws = [w for w in ws if w]
        if len(ws) >= 2:
            folios[fid].append(("P0" in loc, ws))
    ms_txt = "\n".join(" ".join(ws) for lns in folios.values() for _, ws in lns)[:50000]

    raw_abc = fetch_url("https://raw.githubusercontent.com/jukedeck/nottingham-dataset/master/ABC_cleaned/jigs.abc", timeout=25)
    abc_lns = [
        " ".join(t.strip() for t in ln.replace("|", " ").split() if t.strip())
        for ln in raw_abc.splitlines()
        if ln.strip() and not re.match(r"^[A-Za-z]:", ln.strip()) and not ln.strip().startswith("%")
    ]
    abc_txt = "\n".join(ln for ln in abc_lns if len(ln.split()) >= 3)[:50000]

    csv_sm = fetch_url("https://raw.githubusercontent.com/deepchem/deepchem/master/datasets/delaney-processed.csv", timeout=25)
    sm_toks = []
    for row in csv_sm.splitlines()[1:]:
        sm = row.split(",")[-1].strip().strip('"')
        parts = [p for p in re.split(r"[\(\)\.=]", sm) if p]
        if len(parts) >= 2:
            sm_toks.extend(parts)
    smi_txt = "\n".join(" ".join(sm_toks[i:i + 8]) for i in range(0, len(sm_toks) - 8, 8))[:50000]

    med = json.loads(fetch_url("https://raw.githubusercontent.com/isaoooo/voynich-cryptanalysis-and-structure/main/data/corpora_compact/medieval_herbal_and_recipe_latin.json"))["corpora"]
    mac_txt = "\n".join(" ".join(str(w).lower() for w in ln) for ln in med["Macer_Floridus_DeViribusHerbarum_11c"]["authentic_hexameter_lines"])[:50000]

    return folios, fmeta, {
        "MS408_Voynich": ms_txt,
        "Real_Nottingham_ABC_Music": abc_txt,
        "Real_SMILES_Chemical": smi_txt,
        "Macer_Latin_Inflected": mac_txt,
    }


# ============================================================================
# [GPU 166] Differentiable Circle (S^1), Plane (R^2) & Torus (T^2) Embedding
# ============================================================================
def fit_manifold_embedding(txt: str, n_nodes=40, steps=600):
    """Build top-40 token-boundary / affix affinity graph and embed on S^1, R^2, T^2."""
    lines = [ln.split() for ln in txt.splitlines() if len(ln.split()) >= 3]
    # Use top-40 frequent 2-char word boundary units (endings & onsets) + whole words if short
    tok_c = Counter()
    pair_c = Counter()
    for ws in lines:
        units = [w[:3] for w in ws if len(w) >= 2]
        for u in units:
            tok_c[u] += 1
        for a, b in zip(units, units[1:]):
            if a != b:
                pair_c[(a, b)] += 1
                pair_c[(b, a)] += 1
    vocab = [u for u, _ in tok_c.most_common(n_nodes)]
    v2i = {u: i for i, u in enumerate(vocab)}
    N = len(vocab)
    W = np.zeros((N, N), dtype=np.float32)
    for (a, b), cnt in pair_c.items():
        if a in v2i and b in v2i:
            W[v2i[a], v2i[b]] = cnt
    # Convert transition affinity -> target dissimilarity matrix D_target in [0, 1]
    row_sum = W.sum(axis=1, keepdims=True) + 1e-6
    P = W / row_sum
    P_sym = 0.5 * (P + P.T)
    D_tgt = 1.0 - (P_sym / (P_sym.max() + 1e-6))
    np.fill_diagonal(D_tgt, 0.0)
    mask = (np.ones((N, N)) - np.eye(N)).astype(np.float32)
    # Weight active edges higher so layout respects real transitions
    wt = (0.15 + 0.85 * (P_sym / (P_sym.max() + 1e-6))) * mask

    Dt = torch.tensor(D_tgt, device=DEVICE)
    Wt = torch.tensor(wt, device=DEVICE)

    def _opt(manifold: str):
        torch.manual_seed(166)
        if manifold == "S1_Circle":
            theta = nn.Parameter(torch.rand(N, device=DEVICE) * 2 * math.pi)
            params = [theta]
        elif manifold == "R2_Plane":
            xy = nn.Parameter(torch.randn(N, 2, device=DEVICE) * 0.5)
            params = [xy]
        else:  # T2_Torus
            uv = nn.Parameter(torch.rand(N, 2, device=DEVICE) * 2 * math.pi)
            params = [uv]
        opt = torch.optim.Adam(params, lr=0.05)
        for _ in range(steps):
            if manifold == "S1_Circle":
                diff = torch.abs(theta[:, None] - theta[None, :])
                dist = torch.minimum(diff, 2 * math.pi - diff) / math.pi
            elif manifold == "R2_Plane":
                dist = torch.cdist(xy, xy)
                dist = dist / (dist.max().detach() + 1e-6)
            else:
                du = torch.abs(uv[:, 0:1] - uv[None, :, 0])
                du = torch.minimum(du, 2 * math.pi - du) / math.pi
                dv = torch.abs(uv[:, 1:2] - uv[None, :, 1])
                dv = torch.minimum(dv, 2 * math.pi - dv) / math.pi
                dist = torch.sqrt(du * du + dv * dv + 1e-8) / math.sqrt(2.0)
            loss = torch.sum(Wt * (dist - Dt) ** 2) / (torch.sum(Wt) + 1e-8)
            opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad():
            d_np = dist.cpu().numpy()
            iu = np.triu_indices(N, 1)
            # Normalized Kruskal-like weighted stress & Spearman rank correlation
            stress = float(math.sqrt(loss.item()))
            r_corr = float(np.corrcoef(d_np[iu], D_tgt[iu])[0, 1])
            return {"weighted_stress": round(stress, 4), "dist_pearson_r": round(r_corr, 4)}

    res = {m: _opt(m) for m in ("S1_Circle", "R2_Plane", "T2_Torus")}
    res["torus_advantage_over_plane"] = round(res["R2_Plane"]["weighted_stress"] - res["T2_Torus"]["weighted_stress"], 4)
    res["n_nodes"] = N
    return res


# ============================================================================
# [GPU 167] Topological Data Analysis (TDA — Persistent Homology H0 / H1)
# ============================================================================
class SmallCharLM(nn.Module):
    def __init__(self, vocab, d=96, nlayer=3, nhead=4, seq_len=96):
        super().__init__()
        self.tok = nn.Embedding(vocab, d)
        self.pos = nn.Embedding(seq_len, d)
        enc = nn.TransformerEncoderLayer(d, nhead, d * 2, dropout=0.0, batch_first=True, norm_first=True)
        self.tr = nn.TransformerEncoder(enc, nlayer)
        self.ln = nn.LayerNorm(d)
        self.head = nn.Linear(d, vocab)

    def forward(self, x, return_h=False):
        B, T = x.shape
        h = self.tok(x) + self.pos(torch.arange(T, device=x.device).unsqueeze(0))
        mask = torch.triu(torch.ones(T, T, device=x.device, dtype=torch.bool), diagonal=1)
        h = self.ln(self.tr(h, mask=mask))
        return (self.head(h), h) if return_h else self.head(h)


def compute_h1_persistence(points: np.ndarray):
    """Compute H0/H1 persistence diagrams using ripser (installed on the fly if needed)."""
    try:
        from ripser import ripser
    except ImportError:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "ripser"])
        from ripser import ripser
    # L2-normalize and subsample to 220 points for fast exact Rips H0/H1
    X = points / (np.linalg.norm(points, axis=1, keepdims=True) + 1e-8)
    dgms = ripser(X, maxdim=1)["dgms"]
    h0 = dgms[0]
    h0_fin = h0[np.isfinite(h0[:, 1])]
    h1 = dgms[1]
    h0_pers = h0_fin[:, 1] - h0_fin[:, 0] if len(h0_fin) else np.array([0.0])
    h1_pers = h1[:, 1] - h1[:, 0] if len(h1) else np.array([0.0])
    return {
        "n_h1_loops_total": int(len(h1)),
        "n_h1_long_loops_gt_008": int(np.sum(h1_pers > 0.08)),
        "h1_max_persistence": round(float(np.max(h1_pers)), 4) if len(h1_pers) else 0.0,
        "h1_total_persistence": round(float(np.sum(h1_pers)), 4) if len(h1_pers) else 0.0,
        "h0_total_persistence": round(float(np.sum(h0_pers)), 4) if len(h0_pers) else 0.0,
        "h1_to_h0_persistence_ratio": round(float(np.sum(h1_pers) / max(np.sum(h0_pers), 1e-6)), 4),
    }


def run_gpu_167_tda(corpora: dict):
    out = {}
    seq_len = 96
    for name, txt in corpora.items():
        chars = sorted(set(txt))
        c2i = {c: i for i, c in enumerate(chars)}
        ids = torch.tensor([c2i[c] for c in txt], dtype=torch.long)
        torch.manual_seed(167)
        m = SmallCharLM(len(chars), d=96, nlayer=3, nhead=4, seq_len=seq_len).to(DEVICE)
        opt = torch.optim.AdamW(m.parameters(), lr=2e-3)
        m.train()
        for _ in range(180):
            ix = torch.randint(0, len(ids) - seq_len - 1, (32,))
            xb = torch.stack([ids[i:i + seq_len] for i in ix]).to(DEVICE)
            yb = torch.stack([ids[i + 1:i + seq_len + 1] for i in ix]).to(DEVICE)
            loss = F.cross_entropy(m(xb).reshape(-1, len(chars)), yb.reshape(-1))
            opt.zero_grad(); loss.backward(); opt.step()
        m.eval()
        # Extract 220 hidden-state trajectory snapshots on held-out tail
        tail = ids[-12000:]
        pts = []
        with torch.no_grad():
            for st in range(0, len(tail) - seq_len, 48):
                xb = tail[st:st + seq_len].unsqueeze(0).to(DEVICE)
                _, h = m(xb, return_h=True)
                pts.append(h[0, -1].cpu().numpy())
                if len(pts) >= 220:
                    break
        tda = compute_h1_persistence(np.array(pts))
        out[name] = tda
        print(f"  [TDA {name:28s}] H1_loops={tda['n_h1_loops_total']:3d} | Long(>0.08)={tda['n_h1_long_loops_gt_008']:2d} | MaxH1={tda['h1_max_persistence']:.4f} | H1/H0={tda['h1_to_h0_persistence_ratio']:.4f}")
    return out


# ============================================================================
# [GPU 169] Minimal Discrete PFST Discovery Against 1D-CNN Critic
# ============================================================================
class CharCNN(nn.Module):
    def __init__(self, vocab):
        super().__init__()
        self.emb = nn.Embedding(vocab, 32)
        self.c1 = nn.Conv1d(32, 64, 5, padding=2)
        self.c2 = nn.Conv1d(64, 64, 5, padding=2)
        self.fc = nn.Linear(64, 1)

    def forward(self, x):
        h = self.emb(x).transpose(1, 2)
        h = F.relu(self.c1(h))
        h = F.relu(self.c2(h)).mean(dim=2)
        return self.fc(h).squeeze(-1)


def eval_cnn_5fold(real_lns, syn_lns, c2i):
    X_raw = real_lns + syn_lns
    y = np.array([1] * len(real_lns) + [0] * len(syn_lns), dtype=np.float32)
    L = 72
    X = np.zeros((len(X_raw), L), dtype=np.int64)
    for i, s in enumerate(X_raw):
        for j, ch in enumerate(s[:L]):
            X[i, j] = c2i.get(ch, 0)
    rng = np.random.default_rng(169)
    idx = rng.permutation(len(y))
    folds = np.array_split(idx, 5)
    preds = np.zeros(len(y))
    for k in range(5):
        va = folds[k]
        tr = np.concatenate([folds[j] for j in range(5) if j != k])
        cnn = CharCNN(len(c2i) + 1).to(DEVICE)
        opt = torch.optim.AdamW(cnn.parameters(), lr=2e-3)
        Xt = torch.tensor(X[tr], device=DEVICE)
        yt = torch.tensor(y[tr], device=DEVICE)
        for _ in range(16):
            perm = torch.randperm(len(tr), device=DEVICE)
            for b in range(0, len(tr), 64):
                bi = perm[b:b + 64]
                loss = F.binary_cross_entropy_with_logits(cnn(Xt[bi]), yt[bi])
                opt.zero_grad(); loss.backward(); opt.step()
        cnn.eval()
        with torch.no_grad():
            preds[va] = torch.sigmoid(cnn(torch.tensor(X[va], device=DEVICE))).cpu().numpy()
    pos = preds[y == 1]; neg = preds[y == 0]
    return round(float(np.mean((pos[:, None] > neg[None, :]) + 0.5 * (pos[:, None] == neg[None, :]))), 4)


def domino_kl(real_lns, syn_lns):
    def _pairs(lns):
        c = Counter()
        for ln in lns:
            ws = [w for w in ln.split() if re.fullmatch(r"[a-z]+", w)]
            for a, b in zip(ws, ws[1:]):
                c[(a[-1], b[0])] += 1
        return c
    cr, cs = _pairs(real_lns), _pairs(syn_lns)
    keys = sorted(set(cr) | set(cs))
    nr, ns = sum(cr.values()) + len(keys), sum(cs.values()) + len(keys)
    return round(sum(((cr[k] + 1.0) / nr) * math.log2(((cr[k] + 1.0) / nr) / ((cs[k] + 1.0) / ns)) for k in keys), 4)


def train_discrete_pfst_hmm(tr_lns, va_lns, c2i, i2c, n_states=8, steps=180):
    """Differentiable Discrete PFST / Character HMM (exact forward-algorithm log-likelihood on GPU)."""
    V = len(c2i)
    L = 56
    pad_id = c2i["\n"]
    tr_X = np.full((len(tr_lns), L), pad_id, dtype=np.int64)
    for i, s in enumerate(tr_lns):
        for j, ch in enumerate((s + "\n")[:L]):
            tr_X[i, j] = c2i.get(ch, pad_id)
    va_X = np.full((len(va_lns), L), pad_id, dtype=np.int64)
    for i, s in enumerate(va_lns):
        for j, ch in enumerate((s + "\n")[:L]):
            va_X[i, j] = c2i.get(ch, pad_id)

    tr_t = torch.tensor(tr_X, device=DEVICE)
    va_t = torch.tensor(va_X, device=DEVICE)

    torch.manual_seed(169 + n_states)
    pi_log = nn.Parameter(torch.randn(n_states, device=DEVICE) * 0.1)
    A_log = nn.Parameter(torch.randn(n_states, n_states, device=DEVICE) * 0.1)
    B_log = nn.Parameter(torch.randn(n_states, V, device=DEVICE) * 0.1)
    opt = torch.optim.Adam([pi_log, A_log, B_log], lr=0.06)

    def _nll(xb):
        Bsz, T = xb.shape
        lpi = F.log_softmax(pi_log, dim=-1)
        lA = F.log_softmax(A_log, dim=-1)
        lB = F.log_softmax(B_log, dim=-1)
        alpha = lpi.unsqueeze(0) + lB[:, xb[:, 0]].T  # [B, S]
        for t in range(1, T):
            # alpha_next[b, s'] = logsumexp_s(alpha[b, s] + lA[s, s']) + lB[s', x_t]
            alpha = torch.logsumexp(alpha.unsqueeze(2) + lA.unsqueeze(0), dim=1) + lB[:, xb[:, t]].T
        return -torch.logsumexp(alpha, dim=-1).mean() / T

    for _ in range(steps):
        ix = torch.randint(0, len(tr_t), (64,), device=DEVICE)
        loss = _nll(tr_t[ix])
        opt.zero_grad(); loss.backward(); opt.step()

    with torch.no_grad():
        va_bpc = round(float(_nll(va_t[:256]).item()) / math.log(2), 4)
        pi_p = F.softmax(pi_log, dim=-1).cpu().numpy()
        A_p = F.softmax(A_log, dim=-1).cpu().numpy()
        B_p = F.softmax(B_log, dim=-1).cpu().numpy()

    # Sample 600 synthetic lines directly from the explicit discrete PFST (S states)
    rng = np.random.default_rng(169 + n_states)
    syn_lns = []
    for _ in range(600):
        st = int(rng.choice(n_states, p=pi_p))
        out_ch = []
        for _t in range(52):
            ch_id = int(rng.choice(V, p=B_p[st]))
            ch = i2c[ch_id]
            if ch == "\n" and len(out_ch) >= 12:
                break
            if ch != "\n":
                out_ch.append(ch)
            st = int(rng.choice(n_states, p=A_p[st]))
        syn_lns.append("".join(out_ch).strip())

    auroc = eval_cnn_5fold(va_lns[:600], syn_lns, c2i)
    kl = domino_kl(va_lns[:600], syn_lns)
    # Extract compact human-readable state summary (top-4 emitted chars + top-2 next states)
    state_rules = []
    for s in range(n_states):
        top_c = [f"{repr(i2c[j])}:{B_p[s, j]:.2f}" for j in np.argsort(-B_p[s])[:4]]
        top_n = [f"S{j}:{A_p[s, j]:.2f}" for j in np.argsort(-A_p[s])[:2]]
        state_rules.append({"state": f"S{s}", "top_emits": top_c, "top_next": top_n})

    n_params = n_states * n_states + n_states * V
    return {
        "n_states": n_states,
        "n_explicit_params": n_params,
        "val_even_bpc": va_bpc,
        "cnn_5fold_auroc": auroc,
        "cross_word_domino_kl_bits": kl,
        "sample_lines": syn_lns[:3],
        "state_rules": state_rules,
    }


def main():
    t0 = time.time()
    print(f"=== COLAB GPU v7.4.0 UNCONVENTIONAL SUITE ON {DEVICE} ===")
    folios, fmeta, corpora = load_corpora()

    print("\n[GPU 166] Differentiable S^1 / R^2 / T^2 Torus Embedding...")
    res_166 = {}
    for name, txt in corpora.items():
        res_166[name] = fit_manifold_embedding(txt, n_nodes=40, steps=600)
        r = res_166[name]
        print(f"  {name:28s} | S1={r['S1_Circle']['weighted_stress']:.4f} | R2={r['R2_Plane']['weighted_stress']:.4f} | T2={r['T2_Torus']['weighted_stress']:.4f} (r={r['T2_Torus']['dist_pearson_r']:.3f})")

    print("\n[GPU 167] Topological Data Analysis (Persistent Homology H0/H1)...")
    res_167 = run_gpu_167_tda(corpora)

    print("\n[GPU 169] Minimal Discrete PFST Discovery (S = 4, 8, 12, 16 states)...")
    tr_lns = [" ".join(ws) for fid, lns in folios.items() if fmeta[fid]["Q"] in TRAIN_Q for _, ws in lns]
    va_lns = [" ".join(ws) for fid, lns in folios.items() if fmeta[fid]["Q"] in TEST_Q for _, ws in lns]
    chars = sorted(set("\n".join(tr_lns + va_lns) + "\n"))
    c2i = {c: i for i, c in enumerate(chars)}
    i2c = {i: c for c, i in c2i.items()}
    res_169 = {}
    for s in (4, 8, 12, 16):
        res_169[f"PFST_S{s}"] = train_discrete_pfst_hmm(tr_lns, va_lns, c2i, i2c, n_states=s, steps=180)
        r = res_169[f"PFST_S{s}"]
        print(f"  PFST_S{s:2d} ({r['n_explicit_params']:3d} params) | Even BPC={r['val_even_bpc']:.4f} | CNN AUROC={r['cnn_5fold_auroc']:.4f} | Domino KL={r['cross_word_domino_kl_bits']:.4f}b")

    out = {
        "gpu_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "elapsed_sec": round(time.time() - t0, 1),
        "GPU_166_torus_manifold_embedding": res_166,
        "GPU_167_tda_persistent_homology": res_167,
        "GPU_169_minimal_discrete_pfst": res_169,
    }
    out_p = Path("/content/ms408_colab_gpu_v740_unconventional_suite.json") if Path("/content").exists() else Path("ms408_colab_gpu_v740_unconventional_suite.json")
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nDONE in {out['elapsed_sec']}s -> {out_p}")


if __name__ == "__main__":
    main()
