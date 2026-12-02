#!/usr/bin/env python3
"""
Colab Tesla T4 GPU Suite for v6.7.0 (Exp135, Exp136, Exp137).
Runs 3 GPU workloads cleanly in a single T4 session (~3-4 min):
  1. GPU-135: Strictly Binarized & Height-Normalized Zero-EVA Visual Glyphs (DINOv2-ViT-S/14)
              -> zero illumination/tint/line-height leak -> line-break reset + Odd->Even Visual Slot & Visual OOV!
  2. GPU-136: Entropic Gromov-Wasserstein (GW) Optimal Transport Graph Geometry on GPU
              comparing MS 408 residual co-occurrence graph vs Macer/Pliny/Apicius/Isidore/Vitruvius
  3. GPU-137: Single RoPE Causal Transformer (4L d=192) Inference-Window Scaling
              W in {16, 32, 64, 128, 256, 512, 1024} (ZERO training-budget confound!)
Output: /content/ms408_colab_gpu_v670_suite.json
"""
import io
import json
import math
import re
import time
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from scipy.stats import spearmanr

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.manual_seed(670)
np.random.seed(670)


def parse_zl_prose(path: str):
    fmeta = {}
    lines = []
    for raw in Path(path).read_text(encoding="utf-8", errors="ignore").splitlines():
        if raw.startswith("<f") and ">" in raw and "<!" in raw:
            m = re.match(r"<(f\d+[rv]\d*)>\s*<!(.*?)>", raw)
            if m:
                meta = {}
                for k, v in re.findall(r"\$([A-Z])=([A-Za-z0-9]+)", m.group(2)):
                    meta[k] = v
                fmeta[m.group(1)] = meta
        elif raw.startswith("<f") and ("P0" in raw or ",P" in raw or "+P" in raw or "@P" in raw):
            m = re.match(r"<(f\d+[rv]\d*)\.(\d+),([^>]+)>\s+(.*)", raw)
            if not m:
                continue
            fol, txt = m.group(1), m.group(4)
            txt = re.sub(r"<!.*?>", "", txt)
            txt = re.sub(r"<[^>]+>", "", txt)
            ws = [w for w in re.split(r"[.,=\-\s]+", txt.strip()) if w and "?" not in w and "*" not in w and "[" not in w]
            if len(ws) >= 2:
                lines.append((fol, fmeta.get(fol, {}), ws))
    return lines, fmeta


# ==============================================================================
# GPU-135: Strictly Binarized + Height-Normalized Zero-EVA Visual Grammar & OOV
# ==============================================================================
def run_gpu_135(folio_pdf_map: dict, fmeta: dict):
    t0 = time.time()
    print("\n[GPU-135] Strictly Binarized & Height-Normalized Zero-EVA Visual Glyphs (ZERO illumination/height leak)...")
    pdf_path = Path("/content/ms408_beinecke.pdf")
    if not pdf_path.exists():
        urllib.request.urlretrieve("https://collections.library.yale.edu/pdfs/2002046.pdf", str(pdf_path))
    raw = pdf_path.read_bytes()
    jpegs = []
    pos = 0
    while True:
        s = raw.find(b"\xff\xd8\xff", pos)
        if s == -1:
            break
        e = raw.find(b"\xff\xd9", s + 3)
        if e == -1:
            break
        if e - s > 20000:
            jpegs.append(raw[s : e + 2])
        pos = e + 2

    dinov2 = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14", verbose=False).to(DEVICE).eval()
    mean = torch.tensor([0.485, 0.456, 0.406], device=DEVICE).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=DEVICE).view(1, 3, 1, 1)

    odd_q = {chr(ord("A") + i) for i in range(0, 20, 2)}
    even_q = {chr(ord("A") + i) for i in range(1, 20, 2)}

    # Pick balanced Odd + Even prose folios
    odd_fols = sorted([f for f in folio_pdf_map if fmeta.get(f, {}).get("Q", "") in odd_q and fmeta.get(f, {}).get("I") in ("H", "B", "P")])[:32]
    even_fols = sorted([f for f in folio_pdf_map if fmeta.get(f, {}).get("Q", "") in even_q and fmeta.get(f, {}).get("I") in ("H", "S", "P")])[:32]
    target_fols = odd_fols + even_fols

    glyph_imgs = []
    glyph_meta = []  # (fol, split, line_idx, word_idx, glyph_idx)
    for fol in target_fols:
        pidx = folio_pdf_map[fol]
        if pidx < 0 or pidx >= len(jpegs):
            continue
        split = "ODD" if fmeta.get(fol, {}).get("Q", "") in odd_q else "EVEN"
        im = Image.open(io.BytesIO(jpegs[pidx])).convert("RGB")
        W, H = im.size
        arr = np.asarray(im, dtype=np.float32)
        gray = arr.mean(axis=2)
        sat = np.abs(arr[:, :, 0] - arr[:, :, 1]) + np.abs(arr[:, :, 1] - arr[:, :, 2])
        roi_g = gray[int(H * 0.10) : int(H * 0.88), int(W * 0.12) : int(W * 0.88)]
        roi_s = sat[int(H * 0.10) : int(H * 0.88), int(W * 0.12) : int(W * 0.88)]
        # Adaptive local threshold per folio (15th percentile gray) -> pure binary ink
        thr = min(float(np.percentile(roi_g, 18)) + 15.0, 155.0)
        ink = (roi_g < thr) & (roi_s < 30.0)
        row_ink = ink.mean(axis=1)
        in_line, l_start, line_bands = False, 0, []
        for r in range(len(row_ink)):
            if row_ink[r] > 0.018 and not in_line:
                in_line, l_start = True, r
            elif row_ink[r] <= 0.012 and in_line:
                in_line = False
                if 12 <= r - l_start <= 65:
                    line_bands.append((l_start, r))

        for li, (ls, le) in enumerate(line_bands[:28]):
            band = ink[ls:le, :]
            col_ink = band.mean(axis=0)
            runs = []
            in_r, rs = False, 0
            for c in range(len(col_ink)):
                if col_ink[c] > 0.03 and not in_r:
                    in_r, rs = True, c
                elif col_ink[c] <= 0.03 and in_r:
                    in_r = False
                    if 4 <= c - rs <= 42:
                        runs.append((rs, c))
            if len(runs) < 6:
                continue
            words_runs = [[runs[0]]]
            for prev_r, cur_r in zip(runs, runs[1:]):
                if cur_r[0] - prev_r[1] >= 7:
                    words_runs.append([cur_r])
                else:
                    words_runs[-1].append(cur_r)
            if len(words_runs) < 3:
                continue
            for wi, wr in enumerate(words_runs):
                for gi, (cs, ce) in enumerate(wr):
                    # STRICT BINARY + HEIGHT-NORMALIZED CANVAS (ZERO illumination/tint/height leak!)
                    sub_bin = band[:, cs:ce]
                    ys = np.where(sub_bin.any(axis=1))[0]
                    if len(ys) < 3:
                        continue
                    tight = sub_bin[ys[0] : ys[-1] + 1, :]
                    # Convert to pure black (0) on white (255) PIL image
                    bw = np.where(tight, 0, 255).astype(np.uint8)
                    pil_bw = Image.fromarray(bw, mode="L")
                    # Normalize height to fixed 140px preserving aspect ratio, centered on 224x224 pure white
                    tw, th = pil_bw.size
                    nh = 140
                    nw = max(12, min(180, int(round(tw * nh / max(th, 1)))))
                    pil_rs = pil_bw.resize((nw, nh), Image.NEAREST)
                    canvas = Image.new("RGB", (224, 224), (255, 255, 255))
                    canvas.paste(pil_rs.convert("RGB"), ((224 - nw) // 2, (224 - nh) // 2))
                    glyph_imgs.append(canvas)
                    glyph_meta.append((fol, split, li, wi, gi))

    if len(glyph_imgs) > 8500:
        glyph_imgs = glyph_imgs[:8500]
        glyph_meta = glyph_meta[:8500]
    print(f"  Extracted {len(glyph_imgs)} STRICTLY BINARIZED & HEIGHT-NORMALIZED ink glyphs across {len(target_fols)} folios")

    vecs = []
    with torch.no_grad():
        for i in range(0, len(glyph_imgs), 256):
            arrs = [np.asarray(im, dtype=np.float32) / 255.0 for im in glyph_imgs[i : i + 256]]
            x = torch.from_numpy(np.stack(arrs)).permute(0, 3, 1, 2).to(DEVICE)
            x = (x - mean) / std
            vecs.append(dinov2(x).cpu().numpy())
    g_t = F.normalize(torch.from_numpy(np.vstack(vecs)).to(DEVICE), dim=1)

    # K=40 GPU K-Means
    K = 40
    idx = torch.randperm(g_t.shape[0], device=DEVICE)[:K]
    C = g_t[idx].clone()
    for _ in range(25):
        labels = (g_t @ C.T).argmax(dim=1)
        for k in range(K):
            m = labels == k
            if m.any():
                C[k] = F.normalize(g_t[m].mean(dim=0, keepdim=True), dim=1)
    labels = labels.cpu().numpy()

    # Reconstruct visual lines & visual words
    by_fol_line = defaultdict(lambda: defaultdict(list))
    fol_split = {}
    for lbl, (fol, split, li, wi, gi) in zip(labels, glyph_meta):
        by_fol_line[(fol, li)][wi].append(int(lbl))
        fol_split[fol] = split

    # (A) Binarized Line-Break Reset
    in_pairs, wrap_pairs = [], []
    by_fol = defaultdict(list)
    odd_lines_v, even_lines_v = [], []
    for (fol, li), wdict in sorted(by_fol_line.items()):
        wlist = [wdict[wi] for wi in sorted(wdict)]
        if len(wlist) >= 3:
            by_fol[fol].append(wlist)
            if fol_split[fol] == "ODD":
                odd_lines_v.append(wlist)
            else:
                even_lines_v.append(wlist)
            for w1, w2 in zip(wlist, wlist[1:]):
                in_pairs.append((w1[-1], w2[0]))
    for fol, llist in by_fol.items():
        for l1, l2 in zip(llist, llist[1:]):
            wrap_pairs.append((l1[-1][-1], l2[0][0]))

    def excess_mi(pairs, n_perm=400):
        a = np.array([p[0] for p in pairs])
        b = np.array([p[1] for p in pairs])
        def _mi(x, y):
            n = len(x)
            ca, cb, cab = Counter(x), Counter(y), Counter(zip(x, y))
            return sum((v / n) * math.log2((v * n) / (ca[k[0]] * cb[k[1]])) for k, v in cab.items())
        obs = _mi(a, b)
        rng = np.random.default_rng(13501)
        nulls = [_mi(a, rng.permutation(b)) for _ in range(n_perm)]
        p = float((1 + sum(v >= obs for v in nulls)) / (n_perm + 1))
        return round(obs - float(np.mean(nulls)), 5), round(p, 5)

    in_ex, in_p = excess_mi(in_pairs)
    wr_ex, wr_p = excess_mi(wrap_pairs)
    ret_pct = round(100.0 * wr_ex / max(in_ex, 1e-6), 2)

    # (B) Zero-EVA Visual Morphology -> Blind Even-Quire Slot Prediction (Ridge on visual glyph unigrams+boundaries!)
    def _feat(w):
        f = np.zeros(K * 3 + 1, dtype=np.float64)
        f[w[0]] += 1.0          # visual onset glyph
        f[K + w[-1]] += 1.0     # visual coda glyph
        for g in w:
            f[2 * K + g] += 1.0 / len(w)
        f[3 * K] = min(len(w), 10) / 10.0
        return f

    X_tr, y_tr, odd_vwords = [], [], set()
    for wlist in odd_lines_v:
        L = len(wlist)
        for j, w in enumerate(wlist):
            X_tr.append(_feat(w))
            y_tr.append(j / (L - 1))
            odd_vwords.add(tuple(w))
    X_tr = np.vstack(X_tr)
    y_tr = np.array(y_tr)
    # Ridge regression closed form
    lam = 5.0
    w_ridge = np.linalg.solve(X_tr.T @ X_tr + lam * np.eye(X_tr.shape[1]), X_tr.T @ (y_tr - y_tr.mean()))
    b_ridge = float(y_tr.mean())

    ev_pred_all, ev_true_all = [], []
    ev_pred_oov, ev_true_oov = [], []
    for wlist in even_lines_v:
        L = len(wlist)
        for j, w in enumerate(wlist):
            p = float(_feat(w) @ w_ridge + b_ridge)
            y = j / (L - 1)
            ev_pred_all.append(p)
            ev_true_all.append(y)
            if tuple(w) not in odd_vwords:
                ev_pred_oov.append(p)
                ev_true_oov.append(y)
    r_all, p_all = spearmanr(ev_pred_all, ev_true_all)
    r_oov, p_oov = spearmanr(ev_pred_oov, ev_true_oov)
    print(f"  [Binarized Zero-EVA K=40] InLine MI={in_ex:+.4f}b (p={in_p:.4f}) | Wrap MI={wr_ex:+.4f}b (p={wr_p:.4f}) | Ret={ret_pct:.1f}%")
    print(f"  [Visual Slot Odd->Even] All n={len(ev_true_all)}: r={r_all:+.4f} (p={p_all:.2e}) | Visual OOV n={len(ev_true_oov)}: r={r_oov:+.4f} (p={p_oov:.2e})")
    print(f"  [GPU-135] Done in {time.time() - t0:.1f}s")
    return {
        "n_binarized_glyphs": len(glyph_imgs),
        "n_folios": len(target_fols),
        "K": K,
        "within_line_excess_mi_bits": in_ex,
        "within_line_perm_p": in_p,
        "line_wrap_excess_mi_bits": wr_ex,
        "line_wrap_perm_p": wr_p,
        "wrap_retention_pct": ret_pct,
        "visual_slot_all_even_n": len(ev_true_all),
        "visual_slot_all_even_r": round(float(r_all), 4),
        "visual_slot_all_even_p": float(p_all),
        "visual_slot_oov_even_n": len(ev_true_oov),
        "visual_slot_oov_even_r": round(float(r_oov), 4),
        "visual_slot_oov_even_p": float(p_oov),
    }


# ==============================================================================
# GPU-136: Entropic Gromov-Wasserstein Optimal Transport Graph Geometry
# ==============================================================================
def run_gpu_136(lines):
    t0 = time.time()
    print("\n[GPU-136] Entropic Gromov-Wasserstein (GW) Graph Geometry vs Medieval Corpora...")

    def build_dist_matrix(seq_ws, top_n=45):
        cnt = Counter(w for ws in seq_ws for w in ws)
        vocab = [w for w, _ in cnt.most_common(top_n)]
        vi = {w: i for i, w in enumerate(vocab)}
        co = np.zeros((top_n, top_n), dtype=np.float32)
        for ws in seq_ws:
            L = len(ws)
            for j, w in enumerate(ws):
                if w not in vi:
                    continue
                i1 = vi[w]
                for k in range(max(0, j - 2), min(L, j + 3)):
                    if k != j and ws[k] in vi:
                        co[i1, vi[ws[k]]] += 1.0
        # Cosine distance matrix in [0, 1]
        norms = np.linalg.norm(co, axis=1, keepdims=True) + 1e-8
        co_n = co / norms
        D = 1.0 - (co_n @ co_n.T)
        D = np.clip(D, 0.0, 1.0)
        np.fill_diagonal(D, 0.0)
        return torch.tensor(D, dtype=torch.float32, device=DEVICE)

    def gw_distance(C1, C2, eps=0.05, n_outer=25, n_sink=25):
        n, m = C1.shape[0], C2.shape[0]
        p = torch.full((n,), 1.0 / n, device=DEVICE)
        q = torch.full((m,), 1.0 / m, device=DEVICE)
        T = torch.outer(p, q)
        c1_sq = (C1 ** 2) @ p.view(-1, 1)
        c2_sq = (C2 ** 2) @ q.view(-1, 1)
        constC = c1_sq + c2_sq.T
        for _ in range(n_outer):
            M = constC - 2.0 * (C1 @ T @ C2.T)
            K_mat = torch.exp(-M / eps).clamp(min=1e-30)
            u = torch.ones_like(p)
            for _ in range(n_sink):
                v = q / (K_mat.T @ u + 1e-12)
                u = p / (K_mat @ v + 1e-12)
            T = u.view(-1, 1) * K_mat * v.view(1, -1)
        M = constC - 2.0 * (C1 @ T @ C2.T)
        return float((M * T).sum().item())

    ms_b_lines = [ws for _, meta, ws in lines if meta.get("L") == "B"]
    D_ms = build_dist_matrix(ms_b_lines, 45)
    med = json.loads(Path("/content/medieval_herbal_and_recipe_latin.json").read_text(encoding="utf-8"))["corpora"]
    targets = {
        "Macer_Floridus_11c": med["Macer_Floridus_DeViribusHerbarum_11c"]["authentic_hexameter_lines"],
        "Apicius_Recipes": med["Apicius_DeReCoquinaria_LibriI_III"]["authentic_recipe_clause_lines"],
        "Pliny_NatHist": [med["Pliny_NaturalisHistoria_XXV_XXVI"]["words"][i : i + 9] for i in range(0, len(med["Pliny_NaturalisHistoria_XXV_XXVI"]["words"]), 9)],
        "Isidore_Herbs": [med["Isidore_Etymologiae_LiberXVII_Herbs"]["words"][i : i + 9] for i in range(0, len(med["Isidore_Etymologiae_LiberXVII_Herbs"]["words"]), 9)],
        "Vitruvius_Arch_NegCtrl": [med["Vitruvius_DeArchitectura_LiberII_NegCtrl"]["words"][i : i + 9] for i in range(0, len(med["Vitruvius_DeArchitectura_LiberII_NegCtrl"]["words"]), 9)],
    }
    # Random rewired null graph (shuffled MS408 tokens across lines!)
    rng = np.random.default_rng(13601)
    flat_ms = [w for ws in ms_b_lines for w in ws]
    rng.shuffle(flat_ms)
    targets["Null_Shuffled_MS408"] = [flat_ms[i : i + 8] for i in range(0, len(flat_ms), 8)]

    gw_res = {}
    for name, seq in targets.items():
        D_t = build_dist_matrix(seq, 45)
        d_gw = gw_distance(D_ms, D_t)
        gw_res[name] = {"gw_distance_vs_ms408": round(d_gw, 6), "mean_pairwise_dist": round(float(D_t.mean().item()), 4)}
        print(f"  [GW] MS408 <-> {name:24s} : GW_dist = {d_gw:.6f} (mean_D={D_t.mean().item():.3f})")
    print(f"  [GPU-136] Done in {time.time() - t0:.1f}s")
    return gw_res


# ==============================================================================
# GPU-137: Single RoPE Causal Transformer Inference-Window Scaling (16 -> 1024)
# ==============================================================================
class RoPEBlock(nn.Module):
    def __init__(self, d_model=192, n_heads=6, dropout=0.15):
        super().__init__()
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.ln1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, d_model * 3, bias=False)
        self.proj = nn.Linear(d_model, d_model)
        self.drop = nn.Dropout(dropout)
        self.ln2 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(nn.Linear(d_model, d_model * 4), nn.GELU(), nn.Dropout(dropout), nn.Linear(d_model * 4, d_model), nn.Dropout(dropout))

    def _apply_rope(self, x, cos, sin):
        x1, x2 = x[..., ::2], x[..., 1::2]
        return torch.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1).flatten(-2)

    def forward(self, x, cos, sin, attn_mask):
        B, T, C = x.shape
        qkv = self.qkv(self.ln1(x)).view(B, T, 3, self.n_heads, self.d_head).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        q = self._apply_rope(q, cos, sin)
        k = self._apply_rope(k, cos, sin)
        att = (q @ k.transpose(-2, -1)) / math.sqrt(self.d_head)
        att = att.masked_fill(attn_mask, float("-inf"))
        w = self.drop(F.softmax(att, dim=-1))
        out = (w @ v).transpose(1, 2).contiguous().view(B, T, C)
        x = x + self.drop(self.proj(out))
        return x + self.ff(self.ln2(x))


class RoPETransformer(nn.Module):
    def __init__(self, vocab_size, d_model=192, n_heads=6, n_layers=4, max_len=1024, dropout=0.15):
        super().__init__()
        self.tok = nn.Embedding(vocab_size, d_model)
        self.blocks = nn.ModuleList([RoPEBlock(d_model, n_heads, dropout) for _ in range(n_layers)])
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size)
        d_head = d_model // n_heads
        inv_freq = 1.0 / (10000.0 ** (torch.arange(0, d_head, 2).float() / d_head))
        t = torch.arange(max_len).float()
        freqs = torch.outer(t, inv_freq)
        self.register_buffer("cos", freqs.cos()[None, None, :, :])
        self.register_buffer("sin", freqs.sin()[None, None, :, :])

    def forward(self, x, window=None):
        B, T = x.shape
        cos = self.cos[:, :, :T, :]
        sin = self.sin[:, :, :T, :]
        idx = torch.arange(T, device=x.device)
        diff = idx.view(T, 1) - idx.view(1, T)
        if window is None:
            mask = diff < 0
        else:
            mask = (diff < 0) | (diff >= window)
        h = self.tok(x)
        for blk in self.blocks:
            h = blk(h, cos, sin, mask)
        return self.head(self.ln_f(h))


def run_gpu_137(lines):
    t0 = time.time()
    print("\n[GPU-137] Training Single RoPE Causal Transformer (4L d=192) & Evaluating Inference Windows W=16..1024...")
    odd_q = {chr(ord("A") + i) for i in range(0, 20, 2)}
    even_q = {chr(ord("A") + i) for i in range(1, 20, 2)}
    by_o, by_e = defaultdict(list), defaultdict(list)
    for fol, meta, ws in lines:
        q = meta.get("Q", "")
        if q in odd_q: by_o[fol].append(" ".join(ws))
        elif q in even_q: by_e[fol].append(" ".join(ws))
    odd_txt = "\n".join("\n".join(v) for _, v in sorted(by_o.items())) + "\n"
    even_pages = ["\n".join(v) + "\n" for _, v in sorted(by_e.items())]
    chars = sorted(set(odd_txt + "".join(even_pages)))
    c2i = {c: i for i, c in enumerate(chars)}
    V = len(chars)
    odd_ids = np.array([c2i[c] for c in odd_txt], dtype=np.int64)
    even_ids = [[c2i[c] for c in p] for p in even_pages]

    model = RoPETransformer(V, d_model=192, n_heads=6, n_layers=4, max_len=1024, dropout=0.15).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=8e-4, weight_decay=0.03)
    # Train ONCE on ctx=512 with RoPE (generalizes cleanly to W=16..1024!)
    model.train()
    for step in range(420):
        ix = np.random.randint(0, len(odd_ids) - 513, size=16)
        x = torch.from_numpy(np.stack([odd_ids[i : i + 512] for i in ix])).to(DEVICE)
        y = torch.from_numpy(np.stack([odd_ids[i + 1 : i + 513] for i in ix])).to(DEVICE)
        logits = model(x, window=None)
        loss = F.cross_entropy(logits.reshape(-1, V), y.reshape(-1))
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

    model.eval()
    win_res = {}
    for W in (16, 32, 64, 128, 256, 512, 1024):
        tot_nll, tot_ch = 0.0, 0
        with torch.no_grad():
            for seq in even_ids:
                if len(seq) < 10:
                    continue
                for start in range(0, len(seq) - 1, 512):
                    end = min(start + 1024, len(seq) - 1)
                    x = torch.tensor(seq[start:end], dtype=torch.long, device=DEVICE).unsqueeze(0)
                    y = torch.tensor(seq[start + 1 : end + 1], dtype=torch.long, device=DEVICE).unsqueeze(0)
                    logits = model(x, window=W)
                    # Score only positions >= max(0, start_offset) to avoid double counting
                    s_off = 0 if start == 0 else min(512, logits.shape[1] - 1)
                    if start > 0 and end - start <= 512:
                        continue
                    sl = logits[:, s_off:, :]
                    sy = y[:, s_off:]
                    tot_nll += float(F.cross_entropy(sl.reshape(-1, V), sy.reshape(-1), reduction="sum").item())
                    tot_ch += sy.numel()
        bpc = (tot_nll / math.log(2.0)) / max(tot_ch, 1)
        win_res[f"W={W}"] = round(bpc, 5)
        print(f"  [RoPE Single Model W={W:4d}] Blind Even BPC = {bpc:.5f} b/ch")
    print(f"  [GPU-137] Done in {time.time() - t0:.1f}s")
    return {"n_params": sum(p.numel() for p in model.parameters()), "window_bpc": win_res}


def main():
    t_all = time.time()
    print(f"[GPU-v670] Using device: {DEVICE} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")
    lines, fmeta = parse_zl_prose("/content/ZL3b-n.txt")
    folio_pdf_map = json.loads(Path("/content/folio_pdf_map.json").read_text())

    r135 = run_gpu_135(folio_pdf_map, fmeta)
    r136 = run_gpu_136(lines)
    r137 = run_gpu_137(lines)

    out = {
        "gpu_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "total_runtime_sec": round(time.time() - t_all, 1),
        "GPU_135_binarized_zero_eva_visual_grammar": r135,
        "GPU_136_gromov_wasserstein_graph_geometry": r136,
        "GPU_137_rope_single_model_window_scaling": r137,
    }
    Path("/content/ms408_colab_gpu_v670_suite.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\n[GPU-v670] ALL 3 GPU JOBS DONE in {out['total_runtime_sec']}s -> /content/ms408_colab_gpu_v670_suite.json")


if __name__ == "__main__":
    main()
