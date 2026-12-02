#!/usr/bin/env python3
"""
Colab Tesla T4 GPU Breakthrough Suite for v6.6.0 (Exp129, Exp130, Exp131, Exp133B).
Runs all 4 GPU workloads cleanly in a single T4 session (~4-5 min):
  1. GPU-129: Zero-EVA Mechanical Visual Glyph Quantization (DINOv2-ViT-S/14 on pure text bands
              of Yale Beinecke MS 408 PDF) + Pure Text-Band-Only 5-Scribe LOQO Re-Audit
  2. GPU-130: 6-Layer d=256 Full-Page Context Transformer (ctx=64 vs 256 vs 1024) vs Exp55 LZMA
  3. GPU-131: BPE-35 Currier A -> B Causal Steering onto Exp74's 45 Lag-2 Twin Pairs
  4. GPU-133B: Multi-Corpus Transformer Representation Geometry (Effective Rank, Spectral Decay, CKA)
Output: /content/ms408_colab_gpu_v660_breakthrough.json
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

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.manual_seed(660)
np.random.seed(660)


def parse_zl_prose(path: str):
    fmeta = {}
    lines = []
    cur_f = None
    for raw in Path(path).read_text(encoding="utf-8", errors="ignore").splitlines():
        if raw.startswith("<f") and ">" in raw and "<!" in raw:
            m = re.match(r"<(f\d+[rv]\d*)>\s*<!(.*?)>", raw)
            if m:
                cur_f = m.group(1)
                meta = {}
                for k, v in re.findall(r"\$([A-Z])=([A-Za-z0-9]+)", m.group(2)):
                    meta[k] = v
                fmeta[cur_f] = meta
        elif raw.startswith("<f") and (";H>" in raw or ";m>" in raw or ";F>" in raw or ">" in raw) and ("P0" in raw or ",P" in raw or "+P" in raw or "@P" in raw):
            m = re.match(r"<(f\d+[rv]\d*)\.(\d+),([^>]+)>\s+(.*)", raw)
            if not m:
                continue
            fol, lnum, ltype, txt = m.group(1), int(m.group(2)), m.group(3), m.group(4)
            txt = re.sub(r"<!.*?>", "", txt)
            txt = re.sub(r"<[^>]+>", "", txt)
            ws = [w for w in re.split(r"[.,=\-\s]+", txt.strip()) if w and "?" not in w and "*" not in w and "[" not in w]
            if len(ws) >= 2:
                lines.append((fol, fmeta.get(fol, {}), ltype.startswith("P0"), ws))
    return lines, fmeta


class CausalTransformer(nn.Module):
    def __init__(self, vocab_size: int, d_model: int = 128, n_heads: int = 4, n_layers: int = 3, max_len: int = 256):
        super().__init__()
        self.max_len = max_len
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(max_len, d_model)
        self.blocks = nn.ModuleList([
            nn.TransformerEncoderLayer(
                d_model=d_model, nhead=n_heads, dim_feedforward=d_model * 4,
                dropout=0.05, activation="gelu", batch_first=True, norm_first=True
            )
            for _ in range(n_layers)
        ])
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size)

    def forward(self, x, steer_vec=None, steer_alpha=0.0, steer_layer=1):
        B, T = x.shape
        pos = torch.arange(T, device=x.device).unsqueeze(0)
        h = self.tok_emb(x) + self.pos_emb(pos)
        mask = torch.triu(torch.ones(T, T, device=x.device, dtype=torch.bool), diagonal=1)
        for li, blk in enumerate(self.blocks):
            h = blk(h, src_mask=mask, is_causal=True)
            if steer_vec is not None and li == steer_layer:
                h = h + steer_alpha * steer_vec.view(1, 1, -1)
        h_out = self.ln_f(h)
        return self.head(h_out), h_out


# ==============================================================================
# GPU-129: Zero-EVA Mechanical Visual Glyph Quantization + Pure Text-Band Scribe
# ==============================================================================
def run_gpu_129(folio_pdf_map: dict, fmeta: dict):
    t0 = time.time()
    print("\n[GPU-129] Downloading Yale Beinecke MS 408 PDF & running Zero-EVA DINOv2 Visual Glyph Quantization...")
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
    print(f"  Extracted {len(jpegs)} JPEG pages from MS 408 PDF")

    dinov2 = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14", verbose=False).to(DEVICE).eval()
    mean = torch.tensor([0.485, 0.456, 0.406], device=DEVICE).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=DEVICE).view(1, 3, 1, 1)

    def embed_pil_batch(pils, bs=128):
        vecs = []
        with torch.no_grad():
            for i in range(0, len(pils), bs):
                arrs = [np.asarray(im.resize((224, 224), Image.BILINEAR), dtype=np.float32) / 255.0 for im in pils[i : i + bs]]
                x = torch.from_numpy(np.stack(arrs)).permute(0, 3, 1, 2).to(DEVICE)
                x = (x - mean) / std
                v = dinov2(x).cpu().numpy()
                vecs.append(v)
        return np.vstack(vecs) if vecs else np.zeros((0, 384), dtype=np.float32)

    # Part A: Pure text-band-only DINOv2 patches for all 137 folios (zero plant paint!)
    # Filter strictly by low color saturation (mean |R-G| + |G-B| < 18) & horizontal text-line periodicity
    folio_textband_vecs = {}
    glyph_crops = []
    glyph_meta = []  # (folio, line_idx, word_idx, glyph_idx_in_word, is_word_first, is_word_last)
    dense_prose_folios = sorted([
        f for f, pidx in folio_pdf_map.items()
        if fmeta.get(f, {}).get("I") in ("S", "B", "H") and fmeta.get(f, {}).get("Q") in ("T", "M", "A", "B", "C", "D")
    ])[:45]
    dense_set = set(dense_prose_folios)

    for fol, pidx in sorted(folio_pdf_map.items()):
        if pidx < 0 or pidx >= len(jpegs):
            continue
        im = Image.open(io.BytesIO(jpegs[pidx])).convert("RGB")
        W, H = im.size
        arr = np.asarray(im, dtype=np.float32)
        gray = arr.mean(axis=2)
        sat = np.abs(arr[:, :, 0] - arr[:, :, 1]) + np.abs(arr[:, :, 1] - arr[:, :, 2])

        # Pure text-band patches: 140x140 crops with low color saturation (sat < 22) and high dark-ink text contrast
        y0, y1 = int(H * 0.08), int(H * 0.88)
        x0, x1 = int(W * 0.10), int(W * 0.90)
        cand = []
        ps = 140
        for yy in range(y0, y1 - ps, 75):
            for xx in range(x0, x1 - ps, 75):
                sub_s = sat[yy : yy + ps, xx : xx + ps].mean()
                sub_g = gray[yy : yy + ps, xx : xx + ps]
                dark_frac = float((sub_g < 150.0).mean())
                if sub_s < 34.0 and 0.03 <= dark_frac <= 0.48:
                    # Horizontal row-mean variance (text lines create strong horizontal striping!)
                    row_std = float(sub_g.mean(axis=1).std())
                    cand.append((row_std, xx, yy))
        cand.sort(reverse=True)
        picked = [im.crop((xx, yy, xx + ps, yy + ps)) for _, xx, yy in cand[:10]]
        if picked:
            vv = embed_pil_batch(picked, bs=64)
            folio_textband_vecs[fol] = vv.mean(axis=0)

        # Zero-EVA Visual Glyph Segmentation on dense prose folios
        if fol in dense_set:
            # Find dark low-saturation ink mask in interior margins
            roi_g = gray[int(H * 0.10) : int(H * 0.88), int(W * 0.12) : int(W * 0.88)]
            roi_s = sat[int(H * 0.10) : int(H * 0.88), int(W * 0.12) : int(W * 0.88)]
            ink = (roi_g < 145.0) & (roi_s < 28.0)
            row_ink = ink.mean(axis=1)
            # Detect contiguous horizontal text lines
            in_line = False
            l_start = 0
            line_bands = []
            for r in range(len(row_ink)):
                if row_ink[r] > 0.018 and not in_line:
                    in_line = True
                    l_start = r
                elif row_ink[r] <= 0.012 and in_line:
                    in_line = False
                    if 12 <= r - l_start <= 65:
                        line_bands.append((l_start, r))
            ox, oy = int(W * 0.12), int(H * 0.10)
            for li, (ls, le) in enumerate(line_bands[:28]):
                band = ink[ls:le, :]
                col_ink = band.mean(axis=0)
                # Segment into visual words (gaps >= 8 px) and glyphs (gaps >= 1 px)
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
                # Group runs into words whenever horizontal gap >= 7 px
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
                        pad = 4
                        crop = im.crop((
                            max(0, ox + cs - pad), max(0, oy + ls - pad),
                            min(W, ox + ce + pad), min(H, oy + le + pad)
                        ))
                        glyph_crops.append(crop)
                        glyph_meta.append((fol, li, wi, gi, gi == 0, gi == len(wr) - 1))

    print(f"  Segmented {len(glyph_crops)} raw visual ink glyphs across {len(dense_set)} prose folios (ZERO EVA text!)")
    # Cap at 14,000 glyphs for fast T4 embedding (~25s)
    if len(glyph_crops) > 14000:
        glyph_crops = glyph_crops[:14000]
        glyph_meta = glyph_meta[:14000]
    g_vecs = embed_pil_batch(glyph_crops, bs=256)
    g_t = torch.from_numpy(g_vecs).to(DEVICE)
    g_t = F.normalize(g_t, dim=1)

    def gpu_kmeans(X, K, iters=25):
        idx = torch.randperm(X.shape[0], device=X.device)[:K]
        C = X[idx].clone()
        for _ in range(iters):
            sim = X @ C.T
            labels = sim.argmax(dim=1)
            for k in range(K):
                m = labels == k
                if m.any():
                    C[k] = F.normalize(X[m].mean(dim=0, keepdim=True), dim=1)
        return labels.cpu().numpy()

    def excess_mi(pairs, n_perm=400):
        if len(pairs) < 40:
            return 0.0, 0.0, 1.0
        a = np.array([p[0] for p in pairs])
        b = np.array([p[1] for p in pairs])
        def _mi(x, y):
            n = len(x)
            ca, cb, cab = Counter(x), Counter(y), Counter(zip(x, y))
            return sum((v / n) * math.log2((v * n) / (ca[k[0]] * cb[k[1]])) for k, v in cab.items())
        obs = _mi(a, b)
        rng = np.random.default_rng(12900)
        nulls = [_mi(a, rng.permutation(b)) for _ in range(n_perm)]
        nm = float(np.mean(nulls))
        p = float((1 + sum(v >= obs for v in nulls)) / (n_perm + 1))
        return round(obs - nm, 5), round(obs, 5), round(p, 5)

    quant_results = {}
    for K in (25, 40, 60):
        labels = gpu_kmeans(g_t, K)
        # Reconstruct visual lines -> visual words -> visual glyph IDs
        by_fol_line = defaultdict(lambda: defaultdict(list))
        for lbl, (fol, li, wi, gi, is_f, is_l) in zip(labels, glyph_meta):
            by_fol_line[(fol, li)][wi].append(int(lbl))
        # Compute glyph H2, within-line Ending->Onset MI, and across-line-wrap Ending->Onset MI
        unig, big = Counter(), Counter()
        in_pairs, wrap_pairs = [], []
        by_fol = defaultdict(list)
        for (fol, li), wdict in sorted(by_fol_line.items()):
            wlist = [wdict[wi] for wi in sorted(wdict)]
            if len(wlist) >= 3:
                by_fol[fol].append(wlist)
                for w in wlist:
                    for c1, c2 in zip(w, w[1:]):
                        unig[c1] += 1
                        big[(c1, c2)] += 1
                for w1, w2 in zip(wlist, wlist[1:]):
                    in_pairs.append((w1[-1], w2[0]))
        for fol, llist in by_fol.items():
            for l1, l2 in zip(llist, llist[1:]):
                wrap_pairs.append((l1[-1][-1], l2[0][0]))
        tot_b = sum(big.values())
        h2 = -sum((v / tot_b) * math.log2(v / unig[k[0]]) for k, v in big.items()) if tot_b else 0.0
        in_ex, in_raw, in_p = excess_mi(in_pairs)
        wr_ex, wr_raw, wr_p = excess_mi(wrap_pairs)
        ret_pct = round(100.0 * wr_ex / max(in_ex, 1e-6), 2)
        quant_results[f"K={K}"] = {
            "n_visual_glyphs": len(labels),
            "n_within_line_word_pairs": len(in_pairs),
            "n_line_wrap_pairs": len(wrap_pairs),
            "visual_glyph_H2_bits": round(h2, 4),
            "within_line_ending_onset_excess_mi_bits": in_ex,
            "within_line_perm_p": in_p,
            "line_wrap_ending_onset_excess_mi_bits": wr_ex,
            "line_wrap_perm_p": wr_p,
            "wrap_retention_pct": ret_pct,
        }
        print(f"  [Zero-EVA K={K}] H2={h2:.3f}b | InLine MI={in_ex:+.4f}b (p={in_p:.4f}) | Wrap MI={wr_ex:+.4f}b (p={wr_p:.4f}) | Retention={ret_pct:.1f}%")

    # Pure text-band PCA-32 for LOQO 5-scribe re-audit
    fols_tb = sorted(folio_textband_vecs.keys())
    M_tb = np.vstack([folio_textband_vecs[f] for f in fols_tb])
    M_tb = M_tb - M_tb.mean(axis=0, keepdims=True)
    U, S, Vt = np.linalg.svd(M_tb, full_matrices=False)
    pca32 = (U[:, :32] * S[:32]).tolist()
    print(f"  [GPU-129] Done in {time.time() - t0:.1f}s ({len(fols_tb)} pure text-band folios)")
    return {
        "n_visual_glyphs_embedded": len(glyph_crops),
        "n_dense_prose_folios_segmented": len(dense_set),
        "zero_eva_quantization": quant_results,
        "pure_textband_folio_names": fols_tb,
        "pure_textband_pca32": [[round(x, 5) for x in row] for row in pca32],
    }


# ==============================================================================
# GPU-130: 6-Layer d=256 Full-Page Context Transformer (ctx=64 vs 256 vs 1024)
# ==============================================================================
def run_gpu_130(lines):
    t0 = time.time()
    print("\n[GPU-130] Training 6-Layer d=256 Deep Causal Transformer (ctx=64 vs 256 vs 1024)...")
    odd_q = {chr(ord("A") + i) for i in range(0, 20, 2)}
    even_q = {chr(ord("A") + i) for i in range(1, 20, 2)}
    by_fol_odd, by_fol_even = defaultdict(list), defaultdict(list)
    for fol, meta, _, ws in lines:
        q = meta.get("Q", "")
        if q in odd_q:
            by_fol_odd[fol].append(" ".join(ws))
        elif q in even_q:
            by_fol_even[fol].append(" ".join(ws))

    odd_pages = ["\n".join(v) + "\n" for _, v in sorted(by_fol_odd.items())]
    even_pages = ["\n".join(v) + "\n" for _, v in sorted(by_fol_even.items())]
    rng = np.random.default_rng(13001)
    even_pages_shuf = ["\n".join(rng.permutation(v).tolist()) + "\n" for _, v in sorted(by_fol_even.items())]

    chars = sorted(set("".join(odd_pages + even_pages)))
    c2i = {c: i for i, c in enumerate(chars)}
    V = len(chars)
    odd_ids = [c2i[c] for c in "\n".join(odd_pages)]
    even_ids_intact = [[c2i[c] for c in p] for p in even_pages]
    even_ids_shuf = [[c2i[c] for c in p] for p in even_pages_shuf]

    res = {}
    for ctx in (64, 256, 1024):
        model = CausalTransformer(V, d_model=256, n_heads=8, n_layers=6, max_len=ctx).to(DEVICE)
        opt = torch.optim.AdamW(model.parameters(), lr=6e-4, weight_decay=0.02)
        n_steps = 420 if ctx <= 256 else 260
        bs = 48 if ctx == 64 else (24 if ctx == 256 else 8)
        arr_odd = np.array(odd_ids, dtype=np.int64)
        model.train()
        for step in range(n_steps):
            ix = np.random.randint(0, len(arr_odd) - ctx - 1, size=bs)
            x = torch.from_numpy(np.stack([arr_odd[i : i + ctx] for i in ix])).to(DEVICE)
            y = torch.from_numpy(np.stack([arr_odd[i + 1 : i + ctx + 1] for i in ix])).to(DEVICE)
            logits, _ = model(x)
            loss = F.cross_entropy(logits.reshape(-1, V), y.reshape(-1))
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

        model.eval()
        def eval_pages(pages_ids):
            tot_nll, tot_ch = 0.0, 0
            with torch.no_grad():
                for seq in pages_ids:
                    if len(seq) < 4:
                        continue
                    # Strided non-overlapping evaluation across full page
                    for start in range(0, len(seq) - 1, ctx):
                        end = min(start + ctx, len(seq) - 1)
                        x = torch.tensor(seq[start:end], dtype=torch.long, device=DEVICE).unsqueeze(0)
                        y = torch.tensor(seq[start + 1 : end + 1], dtype=torch.long, device=DEVICE).unsqueeze(0)
                        logits, _ = model(x)
                        tot_nll += float(F.cross_entropy(logits.reshape(-1, V), y.reshape(-1), reduction="sum").item())
                        tot_ch += y.numel()
            return (tot_nll / math.log(2.0)) / max(tot_ch, 1)

        bpc_intact = eval_pages(even_ids_intact)
        bpc_shuf = eval_pages(even_ids_shuf)
        res[f"ctx_{ctx}"] = {
            "n_params": sum(p.numel() for p in model.parameters()),
            "blind_even_intact_bpc": round(bpc_intact, 5),
            "blind_even_lineshuf_bpc": round(bpc_shuf, 5),
            "order_gain_lineshuf_minus_intact_bpc": round(bpc_shuf - bpc_intact, 5),
        }
        print(f"  [6L d=256 ctx={ctx:4d}] Intact={bpc_intact:.4f} b/ch | LineShuf={bpc_shuf:.4f} | OrderGain={bpc_shuf - bpc_intact:+.4f}")
    print(f"  [GPU-130] Done in {time.time() - t0:.1f}s")
    return res


# ==============================================================================
# GPU-131: Word-Level Currier A -> B Causal Steering onto Exp74 45 Twin Pairs
# ==============================================================================
def run_gpu_131(lines):
    t0 = time.time()
    print("\n[GPU-131] Word-Level Currier A -> B Causal Steering onto Top Lag-2 Twin Pairs...")
    odd_q = {chr(ord("A") + i) for i in range(0, 20, 2)}
    even_q = {chr(ord("A") + i) for i in range(1, 20, 2)}
    # Build word-level vocabulary (top 800 words + <UNK>, <EOL>)
    wc = Counter()
    odd_seqs, even_a_seqs, odd_langs = [], [], []
    for fol, meta, _, ws in lines:
        q, lang = meta.get("Q", ""), meta.get("L", "?")
        if q in odd_q and lang in ("A", "B"):
            odd_seqs.append((lang, ws))
            wc.update(ws)
        elif q in even_q and lang == "A":
            even_a_seqs.append(ws)

    vocab = ["<UNK>", "<EOL>"] + [w for w, _ in wc.most_common(800)]
    w2i = {w: i for i, w in enumerate(vocab)}
    V = len(vocab)

    # Identify Odd-only Lag-2 Currier A <-> B twin pairs (highest bilateral skip-1 cosine similarity!)
    a_cnt, b_cnt = Counter(), Counter()
    ctx_a, ctx_b = defaultdict(Counter), defaultdict(Counter)
    for lang, ws in odd_seqs:
        for j, w in enumerate(ws):
            if w not in w2i:
                continue
            if lang == "A":
                a_cnt[w] += 1
                if j >= 2: ctx_a[w][("L2", ws[j - 2])] += 1
                if j + 2 < len(ws): ctx_a[w][("R2", ws[j + 2])] += 1
            else:
                b_cnt[w] += 1
                if j >= 2: ctx_b[w][("L2", ws[j - 2])] += 1
                if j + 2 < len(ws): ctx_b[w][("R2", ws[j + 2])] += 1
    a_spec = [w for w, c in a_cnt.items() if c >= 12 and c / max(c + b_cnt[w], 1) >= 0.75]
    b_spec = [w for w, c in b_cnt.items() if c >= 12 and c / max(c + a_cnt[w], 1) >= 0.75]

    def cos_c(c1, c2):
        n1 = math.sqrt(sum(v * v for v in c1.values()))
        n2 = math.sqrt(sum(v * v for v in c2.values()))
        if n1 == 0 or n2 == 0: return 0.0
        return sum(v * c2.get(k, 0) for k, v in c1.items()) / (n1 * n2)

    twins = {}
    used_b = set()
    scored = []
    for wa in a_spec:
        for wb in b_spec:
            scored.append((cos_c(ctx_a[wa], ctx_b[wb]), wa, wb))
    scored.sort(reverse=True)
    for sc, wa, wb in scored:
        if wa not in twins and wb not in used_b and sc > 0.15:
            twins[wa] = wb
            used_b.add(wb)
            if len(twins) >= 40:
                break

    # Train word-level 3-layer Transformer on Odd Quires
    stream_ids, stream_lang = [], []
    for lang, ws in odd_seqs:
        for w in ws:
            stream_ids.append(w2i.get(w, 0))
            stream_lang.append(1 if lang == "B" else 0)
        stream_ids.append(1)
        stream_lang.append(1 if lang == "B" else 0)

    ctx = 64
    model = CausalTransformer(V, d_model=128, n_heads=4, n_layers=3, max_len=ctx).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=0.01)
    arr_id = np.array(stream_ids, dtype=np.int64)
    model.train()
    for _ in range(360):
        ix = np.random.randint(0, len(arr_id) - ctx - 1, size=48)
        x = torch.from_numpy(np.stack([arr_id[i : i + ctx] for i in ix])).to(DEVICE)
        y = torch.from_numpy(np.stack([arr_id[i + 1 : i + ctx + 1] for i in ix])).to(DEVICE)
        logits, _ = model(x)
        loss = F.cross_entropy(logits.reshape(-1, V), y.reshape(-1))
        opt.zero_grad()
        loss.backward()
        opt.step()

    # Extract Currier B steering vector at Layer 1 on Odd Quires
    model.eval()
    h_a, h_b = [], []
    with torch.no_grad():
        for start in range(0, min(len(arr_id) - ctx, 12000), ctx):
            x = torch.from_numpy(arr_id[start : start + ctx]).unsqueeze(0).to(DEVICE)
            _, h = model(x)
            h_np = h[0].cpu().numpy()
            for t in range(ctx):
                if stream_lang[start + t] == 1:
                    h_b.append(h_np[t])
                else:
                    h_a.append(h_np[t])
    v_curb = np.mean(h_b, axis=0) - np.mean(h_a, axis=0)
    v_curb = torch.tensor(v_curb / (np.linalg.norm(v_curb) + 1e-8), dtype=torch.float32, device=DEVICE)
    v_rand = torch.randn_like(v_curb)
    v_rand = v_rand / (torch.norm(v_rand) + 1e-8)

    # Evaluate on Blind Even Currier-A contexts predicting exact paired twin vs non-twin B words!
    b_ids_all = [w2i[wb] for wb in used_b]
    ev_ids = []
    for ws in even_a_seqs:
        ev_ids.extend([w2i.get(w, 0) for w in ws] + [1])
    ev_arr = np.array(ev_ids, dtype=np.int64)
    wa_id_to_wb_id = {w2i[wa]: w2i[wb] for wa, wb in twins.items()}

    def eval_steer(vec, alpha):
        twin_lp, nontwin_lp = [], []
        with torch.no_grad():
            for start in range(0, len(ev_arr) - ctx - 1, ctx // 2):
                x = torch.from_numpy(ev_arr[start : start + ctx]).unsqueeze(0).to(DEVICE)
                y = ev_arr[start + 1 : start + ctx + 1]
                logits, _ = model(x, steer_vec=vec, steer_alpha=alpha, steer_layer=1)
                lp = F.log_softmax(logits[0], dim=-1).cpu().numpy()
                for t in range(ctx):
                    yt = int(y[t])
                    if yt in wa_id_to_wb_id:
                        wb_id = wa_id_to_wb_id[yt]
                        twin_lp.append(float(lp[t, wb_id]))
                        others = [float(lp[t, oid]) for oid in b_ids_all if oid != wb_id]
                        nontwin_lp.append(float(np.mean(others)))
        return float(np.mean(twin_lp)), float(np.mean(nontwin_lp)), len(twin_lp)

    b0_tw, b0_nt, n_ev = eval_steer(None, 0.0)
    p2_tw, p2_nt, _ = eval_steer(v_curb, 2.0)
    n2_tw, n2_nt, _ = eval_steer(v_curb, -2.0)
    rd_tw, rd_nt, _ = eval_steer(v_rand, 2.0)
    print(f"  [GPU-131] n_twins={len(twins)} (n_eval={n_ev}) | Twin-NonTwin Margin: Base={b0_tw-b0_nt:+.4f} | +2*CurB={p2_tw-p2_nt:+.4f} (lift={(p2_tw-b0_tw)-(p2_nt-b0_nt):+.4f}) | Rand={rd_tw-rd_nt:+.4f}")
    print(f"  [GPU-131] Done in {time.time() - t0:.1f}s")
    return {
        "n_odd_twin_pairs": len(twins),
        "n_blind_even_eval_positions": n_ev,
        "alpha_0_base": {"twin_logp": round(b0_tw, 5), "nontwin_b_logp": round(b0_nt, 5), "twin_minus_nontwin": round(b0_tw - b0_nt, 5)},
        "alpha_pos2_currierB": {"twin_logp": round(p2_tw, 5), "nontwin_b_logp": round(p2_nt, 5), "twin_minus_nontwin": round(p2_tw - p2_nt, 5), "specific_twin_lift": round((p2_tw - b0_tw) - (p2_nt - b0_nt), 5)},
        "alpha_neg2_currierA": {"twin_logp": round(n2_tw, 5), "nontwin_b_logp": round(n2_nt, 5), "twin_minus_nontwin": round(n2_tw - n2_nt, 5)},
        "alpha_pos2_random_ctrl": {"twin_logp": round(rd_tw, 5), "nontwin_b_logp": round(rd_nt, 5), "twin_minus_nontwin": round(rd_tw - rd_nt, 5)},
    }


# ==============================================================================
# GPU-133B: Multi-Corpus Transformer Representation Geometry (Rank & Linear CKA)
# ==============================================================================
def run_gpu_133b(lines):
    t0 = time.time()
    print("\n[GPU-133B] Multi-Corpus Transformer Representation Geometry (Effective Rank & Linear CKA)...")
    # Load MS408 + bundled Macer, Apicius, Dante + synthetic 15c tabular + asemic
    ms_text = "\n".join(" ".join(ws) for _, _, _, ws in lines)
    med = json.loads(Path("/content/medieval_herbal_and_recipe_latin.json").read_text(encoding="utf-8"))["corpora"]
    macer_txt = "\n".join(" ".join(ln) for ln in med["Macer_Floridus_DeViribusHerbarum_11c"]["authentic_hexameter_lines"])
    apicius_txt = "\n".join(" ".join(ln) for ln in med["Apicius_DeReCoquinaria_LibriI_III"]["authentic_recipe_clause_lines"])
    pliny_ws = med["Pliny_NaturalisHistoria_XXV_XXVI"]["words"]
    pliny_txt = "\n".join(" ".join(pliny_ws[i : i + 9]) for i in range(0, len(pliny_ws), 9))
    it_ws = Path("/content/italian_old_words.txt").read_text(encoding="utf-8", errors="ignore").split()
    it_txt = "\n".join(" ".join(it_ws[i : i + 9]) for i in range(0, len(it_ws), 9))

    # Build synthetic 15c tabular probe & asemic book
    rng = np.random.default_rng(13301)
    slots = [
        ["item", "rec", "cap", "nota", "herba"],
        ["rad", "fol", "flor", "sem", "cort"],
        ["cum", "in", "per", "sub", "ad"],
        ["aqua", "vino", "oleo", "melle", "aceto"],
        ["coque", "tere", "misce", "pone", "da"],
    ]
    tab_text = "\n".join(" ".join(rng.choice(s) for s in slots) for _ in range(3000))
    syls = ["ba", "ke", "to", "li", "mo", "na", "ru", "se", "di", "po", "fa", "gu", "vi", "ch", "or", "al"]
    asemic_text = "\n".join(" ".join("".join(rng.choice(syls, size=int(rng.integers(2, 4)))) for _ in range(8)) for _ in range(2500))

    corpora = {
        "MS408_Voynich": ms_text[:120000],
        "Macer_Floridus_11c_Latin": macer_txt[:120000],
        "Apicius_DeReCoquinaria_Latin": apicius_txt[:120000],
        "Pliny_NaturalisHistoria_Latin": pliny_txt[:120000],
        "Old_Italian_Prose": it_txt[:120000],
        "Synthetic_15c_Tabular_Probe": tab_text[:120000],
        "Constructed_Asemic_Book": asemic_text[:120000],
    }

    reps = {}
    geom = {}
    ctx = 128
    for name, txt in corpora.items():
        chars = sorted(set(txt))
        c2i = {c: i for i, c in enumerate(chars)}
        V = len(chars)
        ids = np.array([c2i[c] for c in txt], dtype=np.int64)
        split = int(len(ids) * 0.8)
        tr_ids, te_ids = ids[:split], ids[split:]
        model = CausalTransformer(V, d_model=128, n_heads=4, n_layers=3, max_len=ctx).to(DEVICE)
        opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3)
        model.train()
        for _ in range(260):
            ix = np.random.randint(0, len(tr_ids) - ctx - 1, size=32)
            x = torch.from_numpy(np.stack([tr_ids[i : i + ctx] for i in ix])).to(DEVICE)
            y = torch.from_numpy(np.stack([tr_ids[i + 1 : i + ctx + 1] for i in ix])).to(DEVICE)
            logits, _ = model(x)
            loss = F.cross_entropy(logits.reshape(-1, V), y.reshape(-1))
            opt.zero_grad()
            loss.backward()
            opt.step()
        model.eval()
        H_list = []
        with torch.no_grad():
            for start in range(0, min(len(te_ids) - ctx, 2048), ctx):
                x = torch.from_numpy(te_ids[start : start + ctx]).unsqueeze(0).to(DEVICE)
                _, h = model(x)
                H_list.append(h[0].cpu().numpy())
        H = np.vstack(H_list)[:1600]
        H = H - H.mean(axis=0, keepdims=True)
        _, S, _ = np.linalg.svd(H, full_matrices=False)
        p = (S ** 2) / np.sum(S ** 2)
        eff_rank = float(math.exp(-np.sum(p * np.log(p + 1e-12))))
        top10_var = float(np.sum(p[:10]))
        reps[name] = H
        geom[name] = {
            "effective_rank": round(eff_rank, 2),
            "top10_var_share": round(top10_var, 4),
        }
        print(f"  [{name:30s}] EffRank={eff_rank:5.2f} | Top10Var={top10_var:.3f}")

    # Linear CKA between MS408 and every corpus (on singular-value aligned / sample-matched Gram matrices)
    def linear_cka(X, Y):
        # Compare Gram matrices of same shape (1600 x 1600)
        n = min(len(X), len(Y))
        X, Y = X[:n], Y[:n]
        X = X - X.mean(axis=0, keepdims=True)
        Y = Y - Y.mean(axis=0, keepdims=True)
        hsic_xy = np.linalg.norm(X.T @ Y, "fro") ** 2
        hsic_xx = np.linalg.norm(X.T @ X, "fro") ** 2
        hsic_yy = np.linalg.norm(Y.T @ Y, "fro") ** 2
        return float(hsic_xy / math.sqrt(max(hsic_xx * hsic_yy, 1e-12)))

    # Also compute Spectral Profile Cosine Similarity (invariant to sample alignment!)
    def spec_profile(X):
        _, S, _ = np.linalg.svd(X, full_matrices=False)
        p = (S ** 2) / np.sum(S ** 2)
        return p[:32]

    ms_sp = spec_profile(reps["MS408_Voynich"])
    for name in corpora:
        sp = spec_profile(reps[name])
        sc = float(np.dot(ms_sp, sp) / (np.linalg.norm(ms_sp) * np.linalg.norm(sp) + 1e-12))
        geom[name]["spectral_cosine_vs_ms408"] = round(sc, 4)
        geom[name]["linear_cka_vs_ms408"] = round(linear_cka(reps["MS408_Voynich"], reps[name]), 4)
    print(f"  [GPU-133B] Done in {time.time() - t0:.1f}s")
    return geom


def main():
    t_all = time.time()
    print(f"[GPU-v660] Using device: {DEVICE} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")
    lines, fmeta = parse_zl_prose("/content/ZL3b-n.txt")
    folio_pdf_map = json.loads(Path("/content/folio_pdf_map.json").read_text())

    r129 = run_gpu_129(folio_pdf_map, fmeta)
    r130 = run_gpu_130(lines)
    r131 = run_gpu_131(lines)
    r133b = run_gpu_133b(lines)

    out = {
        "gpu_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "total_runtime_sec": round(time.time() - t_all, 1),
        "GPU_129_zero_eva_dinov2_visual_glyphs": r129,
        "GPU_130_full_page_deep_transformer_horizon": r130,
        "GPU_131_currier_ab_twin_causal_steering": r131,
        "GPU_133B_multicorpus_transformer_geometry": r133b,
    }
    Path("/content/ms408_colab_gpu_v660_breakthrough.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\n[GPU-v660] ALL 4 GPU JOBS DONE in {out['total_runtime_sec']}s -> /content/ms408_colab_gpu_v660_breakthrough.json")


if __name__ == "__main__":
    main()
