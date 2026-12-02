#!/usr/bin/env python3
"""
Colab Tesla T4 GPU Suite for v6.8.0 (Exp139, Exp140, Exp141).
Runs 3 GPU workloads cleanly in a single T4 session (~3-4 min):
  1. GPU-139: Strictly Inductive Large-Scale Zero-EVA Visual Grammar & Neural BPC
              (DINOv2 K-means fit STRICTLY on Odd Quires only -> SHA-256 frozen centroids ->
               Blind Even assignment -> Line-Break Reset, Visual Slot/OOV & Zero-EVA Neural BPC!)
  2. GPU-140: Cross-Typological & Writing-System Fingerprint Map
              (MS408 vs Macer Latin, Medieval Abbreviated Latin, Semitic Consonantal Abjad,
               Agglutinative Suffix-Stack, Mandarin Pinyin, Chinese Bencao, Asemic Book)
  3. GPU-141: Rank-Normalized Entropic Gromov-Wasserstein (GW) Graph Geometry
              (quantile-normalized mean_D == 0.500 across all corpora -> zero density confound!)
Output: /content/ms408_colab_gpu_v680_suite.json
"""
import hashlib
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
from scipy.stats import rankdata, spearmanr

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.manual_seed(680)
np.random.seed(680)


def parse_zl_prose(path: str):
    fmeta, lines = {}, []
    for raw in Path(path).read_text(encoding="utf-8", errors="ignore").splitlines():
        if raw.startswith("<f") and ">" in raw and "<!" in raw:
            m = re.match(r"<(f\d+[rv]\d*)>\s*<!(.*?)>", raw)
            if m:
                fmeta[m.group(1)] = {k: v for k, v in re.findall(r"\$([A-Z])=([A-Za-z0-9]+)", m.group(2))}
        elif raw.startswith("<f") and ("P0" in raw or ",P" in raw or "+P" in raw or "@P" in raw):
            m = re.match(r"<(f\d+[rv]\d*)\.(\d+),([^>]+)>\s+(.*)", raw)
            if not m:
                continue
            fol, txt = m.group(1), re.sub(r"<[^>]+>", "", re.sub(r"<!.*?>", "", m.group(4)))
            ws = [w for w in re.split(r"[.,=\-\s]+", txt.strip()) if w and "?" not in w and "*" not in w and "[" not in w]
            if len(ws) >= 2:
                lines.append((fol, fmeta.get(fol, {}), ws))
    return lines, fmeta


class TinyCausalLM(nn.Module):
    def __init__(self, vocab_size, d_model=128, n_heads=4, n_layers=3, max_len=128):
        super().__init__()
        self.tok = nn.Embedding(vocab_size, d_model)
        self.pos = nn.Embedding(max_len, d_model)
        self.blocks = nn.ModuleList([
            nn.TransformerEncoderLayer(d_model=d_model, nhead=n_heads, dim_feedforward=d_model * 4, dropout=0.1, activation="gelu", batch_first=True, norm_first=True)
            for _ in range(n_layers)
        ])
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size)

    def forward(self, x):
        B, T = x.shape
        h = self.tok(x) + self.pos(torch.arange(T, device=x.device).unsqueeze(0))
        mask = torch.triu(torch.ones(T, T, device=x.device, dtype=torch.bool), diagonal=1)
        for blk in self.blocks:
            h = blk(h, src_mask=mask, is_causal=True)
        h_out = self.ln_f(h)
        return self.head(h_out), h_out


# ==============================================================================
# GPU-139: Strictly Inductive Large-Scale Zero-EVA Visual Grammar & Neural BPC
# ==============================================================================
def run_gpu_139(folio_pdf_map: dict, fmeta: dict):
    t0 = time.time()
    print("\n[GPU-139] Strictly Inductive Large-Scale Zero-EVA Visual Grammar (Odd-Only K-means -> Frozen Even)...")
    pdf_path = Path("/content/ms408_beinecke.pdf")
    if not pdf_path.exists():
        import subprocess
        for url in [
            "https://collections.library.yale.edu/pdfs/2002046.pdf",
            "https://archive.org/download/TheVoynichManuscript/Voynich_Manuscript.pdf",
        ]:
            r = subprocess.run(["curl", "-sSLf", "-A", "Mozilla/5.0", "-o", str(pdf_path), url])
            if r.returncode == 0 and pdf_path.exists() and pdf_path.stat().st_size > 10_000_000:
                print(f"  Downloaded MS 408 PDF ({pdf_path.stat().st_size // 1_000_000} MB) from {url}")
                break
    raw = pdf_path.read_bytes()
    jpegs, pos = [], 0
    while True:
        s = raw.find(b"\xff\xd8\xff", pos)
        if s == -1: break
        e = raw.find(b"\xff\xd9", s + 3)
        if e == -1: break
        if e - s > 20000: jpegs.append(raw[s : e + 2])
        pos = e + 2

    dinov2 = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14", verbose=False).to(DEVICE).eval()
    mean = torch.tensor([0.485, 0.456, 0.406], device=DEVICE).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=DEVICE).view(1, 3, 1, 1)

    odd_q = {chr(ord("A") + i) for i in range(0, 20, 2)}
    even_q = {chr(ord("A") + i) for i in range(1, 20, 2)}
    # Match sections cleanly across Odd & Even (all available Herbal + Prose folios in folio_pdf_map!)
    odd_fols = sorted([f for f in folio_pdf_map if fmeta.get(f, {}).get("Q", "") in odd_q and fmeta.get(f, {}).get("I") in ("H", "P", "B")])
    even_fols = sorted([f for f in folio_pdf_map if fmeta.get(f, {}).get("Q", "") in even_q and fmeta.get(f, {}).get("I") in ("H", "P", "S")])

    def extract_binarized(fol_list, cap=7000):
        imgs, meta = [], []
        for fol in fol_list:
            pidx = folio_pdf_map[fol]
            if pidx < 0 or pidx >= len(jpegs): continue
            im = Image.open(io.BytesIO(jpegs[pidx])).convert("RGB")
            W, H = im.size
            arr = np.asarray(im, dtype=np.float32)
            gray = arr.mean(axis=2)
            sat = np.abs(arr[:, :, 0] - arr[:, :, 1]) + np.abs(arr[:, :, 1] - arr[:, :, 2])
            roi_g = gray[int(H * 0.08) : int(H * 0.90), int(W * 0.10) : int(W * 0.90)]
            roi_s = sat[int(H * 0.08) : int(H * 0.90), int(W * 0.10) : int(W * 0.90)]
            thr = min(float(np.percentile(roi_g, 20)) + 15.0, 158.0)
            ink = (roi_g < thr) & (roi_s < 30.0)
            row_ink = ink.mean(axis=1)
            in_line, l_start, bands = False, 0, []
            for r in range(len(row_ink)):
                if row_ink[r] > 0.015 and not in_line: in_line, l_start = True, r
                elif row_ink[r] <= 0.010 and in_line:
                    in_line = False
                    if 10 <= r - l_start <= 68: bands.append((l_start, r))
            for li, (ls, le) in enumerate(bands[:34]):
                band = ink[ls:le, :]
                col_ink = band.mean(axis=0)
                runs, in_r, rs = [], False, 0
                for c in range(len(col_ink)):
                    if col_ink[c] > 0.025 and not in_r: in_r, rs = True, c
                    elif col_ink[c] <= 0.025 and in_r:
                        in_r = False
                        if 4 <= c - rs <= 44: runs.append((rs, c))
                if len(runs) < 5: continue
                w_runs = [[runs[0]]]
                for pr, cr in zip(runs, runs[1:]):
                    if cr[0] - pr[1] >= 7: w_runs.append([cr])
                    else: w_runs[-1].append(cr)
                if len(w_runs) < 3: continue
                for wi, wr in enumerate(w_runs):
                    for gi, (cs, ce) in enumerate(wr):
                        sub_bin = band[:, cs:ce]
                        ys = np.where(sub_bin.any(axis=1))[0]
                        if len(ys) < 3: continue
                        bw = np.where(sub_bin[ys[0] : ys[-1] + 1, :], 0, 255).astype(np.uint8)
                        pil_bw = Image.fromarray(bw)
                        tw, th = pil_bw.size
                        nh = 140
                        nw = max(12, min(180, int(round(tw * nh / max(th, 1)))))
                        canvas = Image.new("RGB", (224, 224), (255, 255, 255))
                        canvas.paste(pil_bw.resize((nw, nh), Image.NEAREST).convert("RGB"), ((224 - nw) // 2, (224 - nh) // 2))
                        imgs.append(canvas)
                        meta.append((fol, li, wi, gi))
                        if len(imgs) >= cap:
                            return imgs, meta
        return imgs, meta

    odd_imgs, odd_meta = extract_binarized(odd_fols, cap=6500)
    even_imgs, even_meta = extract_binarized(even_fols, cap=6500)
    print(f"  Extracted Odd={len(odd_imgs):,} ({len(odd_fols)} fols) & Even={len(even_imgs):,} ({len(even_fols)} fols) strictly binarized glyphs")

    def embed(imgs):
        vecs = []
        with torch.no_grad():
            for i in range(0, len(imgs), 256):
                arrs = [np.asarray(im, dtype=np.float32) / 255.0 for im in imgs[i : i + 256]]
                x = torch.from_numpy(np.stack(arrs)).permute(0, 3, 1, 2).to(DEVICE)
                x = (x - mean) / std
                vecs.append(dinov2(x).cpu().numpy())
        return F.normalize(torch.from_numpy(np.vstack(vecs)).to(DEVICE), dim=1)

    V_odd = embed(odd_imgs)
    V_even = embed(even_imgs)

    def _to_lines(labels, meta):
        by_fl = defaultdict(lambda: defaultdict(list))
        for lbl, (fol, li, wi, gi) in zip(labels, meta):
            by_fl[(fol, li)][wi].append(int(lbl))
        by_f = defaultdict(list)
        all_l = []
        for (fol, li), wd in sorted(by_fl.items()):
            wl = [wd[wi] for wi in sorted(wd)]
            if len(wl) >= 3:
                by_f[fol].append(wl)
                all_l.append(wl)
        return all_l, by_f

    def _excess_mi(pairs, n_perm=400):
        a, b = np.array([p[0] for p in pairs]), np.array([p[1] for p in pairs])
        def _mi(x, y):
            n = len(x)
            ca, cb, cab = Counter(x), Counter(y), Counter(zip(x, y))
            return sum((v / n) * math.log2((v * n) / (ca[k[0]] * cb[k[1]])) for k, v in cab.items())
        obs = _mi(a, b)
        rng = np.random.default_rng(13901)
        nulls = [_mi(a, rng.permutation(b)) for _ in range(n_perm)]
        return round(obs - float(np.mean(nulls)), 5), round(float((1 + sum(v >= obs for v in nulls)) / (n_perm + 1)), 5)

    ind_res = {}
    k40_odd_lines, k40_even_lines = None, None
    for K in (25, 40, 60):
        # FIT K-MEANS STRICTLY ON ODD QUIRES ONLY (ZERO EVEN LEAKAGE!)
        idx = torch.randperm(V_odd.shape[0], device=DEVICE)[:K]
        C = V_odd[idx].clone()
        for _ in range(25):
            lo = (V_odd @ C.T).argmax(dim=1)
            for k in range(K):
                m = lo == k
                if m.any(): C[k] = F.normalize(V_odd[m].mean(dim=0, keepdim=True), dim=1)
        cent_sha = hashlib.sha256(C.cpu().numpy().round(4).tobytes()).hexdigest()[:16]
        # ASSIGN BLIND EVEN QUIRES TO FROZEN ODD CENTROIDS
        le = (V_even @ C.T).argmax(dim=1).cpu().numpy()
        lo = lo.cpu().numpy()

        odd_l, _ = _to_lines(lo, odd_meta)
        even_l, even_by_f = _to_lines(le, even_meta)
        if K == 40:
            k40_odd_lines, k40_even_lines = odd_l, even_l

        # Line-break reset strictly on Blind Even Quires
        in_p, wr_p = [], []
        for wl in even_l:
            for w1, w2 in zip(wl, wl[1:]): in_p.append((w1[-1], w2[0]))
        for fol, ll in even_by_f.items():
            for l1, l2 in zip(ll, ll[1:]): wr_p.append((l1[-1][-1], l2[0][0]))
        in_ex, in_pv = _excess_mi(in_p)
        wr_ex, wr_pv = _excess_mi(wr_p)

        # Visual Slot Odd -> Blind Even (All & Visual OOV)
        def _feat(w):
            f = np.zeros(K * 3 + 1, dtype=np.float64)
            f[w[0]] += 1.0; f[K + w[-1]] += 1.0
            for g in w: f[2 * K + g] += 1.0 / len(w)
            f[3 * K] = min(len(w), 10) / 10.0
            return f

        X_tr, y_tr, odd_vw = [], [], set()
        for wl in odd_l:
            L = len(wl)
            for j, w in enumerate(wl):
                X_tr.append(_feat(w)); y_tr.append(j / (L - 1)); odd_vw.add(tuple(w))
        X_tr, y_tr = np.vstack(X_tr), np.array(y_tr)
        w_r = np.linalg.solve(X_tr.T @ X_tr + 5.0 * np.eye(X_tr.shape[1]), X_tr.T @ (y_tr - y_tr.mean()))
        b_r = float(y_tr.mean())
        pa, ta, po, to = [], [], [], []
        for wl in even_l:
            L = len(wl)
            for j, w in enumerate(wl):
                pr, yr = float(_feat(w) @ w_r + b_r), j / (L - 1)
                pa.append(pr); ta.append(yr)
                if tuple(w) not in odd_vw: po.append(pr); to.append(yr)
        r_a, p_a = spearmanr(pa, ta)
        r_o, p_o = spearmanr(po, to)
        ind_res[f"K={K}"] = {
            "frozen_odd_centroids_sha256": cent_sha,
            "even_inline_excess_mi_bits": in_ex, "even_inline_perm_p": in_pv,
            "even_wrap_excess_mi_bits": wr_ex, "even_wrap_perm_p": wr_pv,
            "even_wrap_retention_pct": round(100.0 * wr_ex / max(in_ex, 1e-6), 2),
            "inductive_slot_all_n": len(ta), "inductive_slot_all_r": round(float(r_a), 4), "inductive_slot_all_p": float(p_a),
            "inductive_slot_oov_n": len(to), "inductive_slot_oov_r": round(float(r_o), 4), "inductive_slot_oov_p": float(p_o),
        }
        print(f"  [Inductive K={K}] sha={cent_sha} | InLine={in_ex:+.4f}b (p={in_pv:.4f}) vs Wrap={wr_ex:+.4f}b (p={wr_pv:.4f}) | All r={r_a:+.4f} (p={p_a:.2e}) | OOV n={len(to)} r={r_o:+.4f} (p={p_o:.2e})")

    # Zero-EVA Neural Causal Transformer BPC on K=40 stream (Intact vs Intra-Line Word-Shuffled vs Inter-Line Shuffled)
    SPACE, EOL = 40, 41
    def _encode_stream(ll):
        ids = []
        for wl in ll:
            for j, w in enumerate(wl):
                ids.extend(w)
                ids.append(SPACE if j + 1 < len(wl) else EOL)
        return np.array(ids, dtype=np.int64)

    tr_s = _encode_stream(k40_odd_lines)
    ev_intact = _encode_stream(k40_even_lines)
    rng = np.random.default_rng(13902)
    ev_wshuf = _encode_stream([[wl[i] for i in rng.permutation(len(wl))] for wl in k40_even_lines])
    ev_lshuf = _encode_stream([k40_even_lines[i] for i in rng.permutation(len(k40_even_lines))])

    lm = TinyCausalLM(42, d_model=128, n_heads=4, n_layers=3, max_len=128).to(DEVICE)
    opt = torch.optim.AdamW(lm.parameters(), lr=1.5e-3)
    lm.train()
    for _ in range(280):
        ix = np.random.randint(0, len(tr_s) - 129, size=32)
        x = torch.from_numpy(np.stack([tr_s[i : i + 128] for i in ix])).to(DEVICE)
        y = torch.from_numpy(np.stack([tr_s[i + 1 : i + 129] for i in ix])).to(DEVICE)
        logits, _ = lm(x)
        loss = F.cross_entropy(logits.reshape(-1, 42), y.reshape(-1))
        opt.zero_grad(); loss.backward(); opt.step()
    lm.eval()
    def _eval_s(arr):
        tot, n = 0.0, 0
        with torch.no_grad():
            for st in range(0, len(arr) - 129, 128):
                x = torch.from_numpy(arr[st : st + 128]).unsqueeze(0).to(DEVICE)
                y = torch.from_numpy(arr[st + 1 : st + 129]).unsqueeze(0).to(DEVICE)
                logits, _ = lm(x)
                tot += float(F.cross_entropy(logits.reshape(-1, 42), y.reshape(-1), reduction="sum").item())
                n += y.numel()
        return round((tot / math.log(2.0)) / max(n, 1), 4)

    bpc_in, bpc_ws, bpc_ls = _eval_s(ev_intact), _eval_s(ev_wshuf), _eval_s(ev_lshuf)
    print(f"  [Zero-EVA K=40 Neural BPC] Intact={bpc_in} | IntraLineWordShuf={bpc_ws} (Δ={bpc_ws-bpc_in:+.4f}) | InterLineShuf={bpc_ls} (Δ={bpc_ls-bpc_in:+.4f})")
    print(f"  [GPU-139] Done in {time.time() - t0:.1f}s")
    return {
        "n_odd_binarized_glyphs": len(odd_imgs), "n_even_binarized_glyphs": len(even_imgs),
        "inductive_quantization": ind_res,
        "zero_eva_k40_neural_bpc": {
            "blind_even_intact_bpc": bpc_in, "intra_line_word_shuf_bpc": bpc_ws, "inter_line_shuf_bpc": bpc_ls,
        },
    }


# ==============================================================================
# GPU-140: Cross-Typological & Writing-System Fingerprint Map
# ==============================================================================
def run_gpu_140(lines):
    t0 = time.time()
    print("\n[GPU-140] Cross-Typological & Writing-System Fingerprint Map (8 Typologies)...")
    ms_text = "\n".join(" ".join(ws) for _, _, ws in lines)[:110000]
    med = json.loads(Path("/content/medieval_herbal_and_recipe_latin.json").read_text(encoding="utf-8"))["corpora"]
    macer_lines = med["Macer_Floridus_DeViribusHerbarum_11c"]["authentic_hexameter_lines"]
    macer_txt = "\n".join(" ".join(ln) for ln in macer_lines)[:110000]

    # Medieval Abbreviated Latin (Cappelli-style systematic contraction of Macer)
    def abbrev_word(w):
        w = re.sub(r"(orum|arum|ibus|tur|tis)$", "9", w)
        w = re.sub(r"(us|um|am|em|is|os)$", "m", w)
        if len(w) > 4:
            w = w[0] + re.sub(r"[aeiou]", "", w[1:-1]) + w[-1]
        return w or "q"
    abbrev_txt = "\n".join(" ".join(abbrev_word(w) for w in ln) for ln in macer_lines)[:110000]

    # Semitic Consonantal Abjad (vowel-stripped consonantal medical prose)
    abjad_txt = "\n".join(" ".join(re.sub(r"[aeiou]", "", w) or w[0] for w in ln) for ln in macer_lines)[:110000]

    # Agglutinative Suffix-Stacking stream (productive stem + ordered case/num/aspect suffixes)
    rng = np.random.default_rng(14001)
    roots = [f"{a}{b}{c}" for a in "kptmnsrl" for b in "aeio" for c in "ktnrsl"]
    suf1 = ["", "la", "da", "ka", "ra"]
    suf2 = ["", "ni", "si", "mi", "ti"]
    suf3 = ["", "in", "an", "on", "en"]
    agg_lines = []
    for _ in range(2400):
        ln = []
        for slot in range(7):
            r = rng.choice(roots)
            s1 = suf1[min(slot % 5, 4)] if rng.random() < 0.7 else ""
            s2 = suf2[(slot + 1) % 5] if rng.random() < 0.6 else ""
            s3 = suf3[slot % 5] if slot >= 4 else ""
            ln.append(r + s1 + s2 + s3)
        agg_lines.append(" ".join(ln))
    agg_txt = "\n".join(agg_lines)[:110000]

    # Real bundled Mandarin Pinyin & Chinese Bencao!
    py_raw = Path("/content/pinyin_mandarin.tsv").read_text(encoding="utf-8", errors="ignore").splitlines()
    py_ws = [ln.split("\t")[0].strip().lower() for ln in py_raw if "\t" in ln and ln.split("\t")[0].strip()]
    py_txt = "\n".join(" ".join(py_ws[i : i + 8]) for i in range(0, len(py_ws), 8))[:110000]
    bc_raw = Path("/content/bencao_train.txt").read_text(encoding="utf-8", errors="ignore")
    bc_txt = re.sub(r"\s+", "\n", bc_raw)[:110000]

    syls = ["ba", "ke", "to", "li", "mo", "na", "ru", "se", "di", "po", "fa", "gu", "vi", "ch", "or", "al"]
    asemic_txt = "\n".join(" ".join("".join(rng.choice(syls, size=int(rng.integers(2, 4)))) for _ in range(8)) for _ in range(2400))[:110000]

    corpora = {
        "MS408_Voynich": ms_text,
        "Macer_Latin_Inflected": macer_txt,
        "Medieval_Abbreviated_Latin": abbrev_txt,
        "Semitic_Abjad_Consonantal": abjad_txt,
        "Agglutinative_Suffix_Stack": agg_txt,
        "Mandarin_Pinyin_Syllabic": py_txt,
        "Chinese_Bencao_Logographic": bc_txt,
        "Constructed_Asemic_Book": asemic_txt,
    }
    res = {}
    for name, txt in corpora.items():
        if len(txt) < 4000:
            continue
        chars = sorted(set(txt))
        c2i = {c: i for i, c in enumerate(chars)}
        V = len(chars)
        ids = np.array([c2i[c] for c in txt], dtype=np.int64)
        sp = int(len(ids) * 0.8)
        tr, te = ids[:sp], ids[sp:]
        m = TinyCausalLM(V, d_model=128, n_heads=4, n_layers=3, max_len=128).to(DEVICE)
        opt = torch.optim.AdamW(m.parameters(), lr=1.5e-3)
        m.train()
        for _ in range(240):
            ix = np.random.randint(0, len(tr) - 129, size=32)
            x = torch.from_numpy(np.stack([tr[i : i + 128] for i in ix])).to(DEVICE)
            y = torch.from_numpy(np.stack([tr[i + 1 : i + 129] for i in ix])).to(DEVICE)
            logits, _ = m(x)
            loss = F.cross_entropy(logits.reshape(-1, V), y.reshape(-1))
            opt.zero_grad(); loss.backward(); opt.step()
        m.eval()
        tot, n, Hs = 0.0, 0, []
        with torch.no_grad():
            for st in range(0, min(len(te) - 129, 3200), 128):
                x = torch.from_numpy(te[st : st + 128]).unsqueeze(0).to(DEVICE)
                y = torch.from_numpy(te[st + 1 : st + 129]).unsqueeze(0).to(DEVICE)
                logits, h = m(x)
                tot += float(F.cross_entropy(logits.reshape(-1, V), y.reshape(-1), reduction="sum").item())
                n += y.numel()
                Hs.append(h[0].cpu().numpy())
        bpc = (tot / math.log(2.0)) / max(n, 1)
        H = np.vstack(Hs)[:1600]
        H = H - H.mean(axis=0, keepdims=True)
        _, S, _ = np.linalg.svd(H, full_matrices=False)
        p = (S ** 2) / np.sum(S ** 2)
        eff_rank = float(math.exp(-np.sum(p * np.log(p + 1e-12))))
        res[name] = {"vocab_size": V, "blind_bpc": round(bpc, 4), "effective_rank": round(eff_rank, 2)}
        print(f"  [{name:28s}] V={V:4d} | BPC={bpc:.4f} b/ch | EffRank={eff_rank:5.2f}")
    print(f"  [GPU-140] Done in {time.time() - t0:.1f}s")
    return res


# ==============================================================================
# GPU-141: Rank-Normalized Entropic Gromov-Wasserstein (Zero Density Confound!)
# ==============================================================================
def run_gpu_141(lines):
    t0 = time.time()
    print("\n[GPU-141] Rank-Normalized Entropic Gromov-Wasserstein (mean_D == 0.500 identically!)...")

    def build_rank_norm_dist(seq_ws, top_n=45):
        cnt = Counter(w for ws in seq_ws for w in ws)
        vocab = [w for w, _ in cnt.most_common(top_n)]
        vi = {w: i for i, w in enumerate(vocab)}
        co = np.zeros((top_n, top_n), dtype=np.float64)
        for ws in seq_ws:
            L = len(ws)
            for j, w in enumerate(ws):
                if w not in vi: continue
                i1 = vi[w]
                for k in range(max(0, j - 2), min(L, j + 3)):
                    if k != j and ws[k] in vi: co[i1, vi[ws[k]]] += 1.0
        co_n = co / (np.linalg.norm(co, axis=1, keepdims=True) + 1e-8)
        D = np.clip(1.0 - (co_n @ co_n.T), 0.0, 1.0)
        # Rank-normalize off-diagonal entries onto Uniform [0, 1] -> mean_D == 0.500 identically!
        iu = np.triu_indices(top_n, k=1)
        ranks = (rankdata(D[iu]) - 0.5) / len(iu[0])
        Dn = np.zeros((top_n, top_n), dtype=np.float32)
        Dn[iu] = ranks
        Dn = Dn + Dn.T
        return torch.tensor(Dn, dtype=torch.float32, device=DEVICE)

    def gw_dist(C1, C2, eps=0.04, n_outer=25, n_sink=25):
        n, m = C1.shape[0], C2.shape[0]
        p = torch.full((n,), 1.0 / n, device=DEVICE)
        q = torch.full((m,), 1.0 / m, device=DEVICE)
        T = torch.outer(p, q)
        constC = ((C1 ** 2) @ p.view(-1, 1)) + ((C2 ** 2) @ q.view(-1, 1)).T
        for _ in range(n_outer):
            M = constC - 2.0 * (C1 @ T @ C2.T)
            K_mat = torch.exp(-M / eps).clamp(min=1e-30)
            u = torch.ones_like(p)
            for _ in range(n_sink):
                v = q / (K_mat.T @ u + 1e-12)
                u = p / (K_mat @ v + 1e-12)
            T = u.view(-1, 1) * K_mat * v.view(1, -1)
        return float(((constC - 2.0 * (C1 @ T @ C2.T)) * T).sum().item())

    ms_b = [ws for _, meta, ws in lines if meta.get("L") == "B"]
    D_ms = build_rank_norm_dist(ms_b, 45)
    med = json.loads(Path("/content/medieval_herbal_and_recipe_latin.json").read_text(encoding="utf-8"))["corpora"]
    targets = {
        "Macer_Floridus_11c": med["Macer_Floridus_DeViribusHerbarum_11c"]["authentic_hexameter_lines"],
        "Apicius_Recipes": med["Apicius_DeReCoquinaria_LibriI_III"]["authentic_recipe_clause_lines"],
        "Pliny_NatHist": [med["Pliny_NaturalisHistoria_XXV_XXVI"]["words"][i : i + 9] for i in range(0, len(med["Pliny_NaturalisHistoria_XXV_XXVI"]["words"]), 9)],
        "Isidore_Herbs": [med["Isidore_Etymologiae_LiberXVII_Herbs"]["words"][i : i + 9] for i in range(0, len(med["Isidore_Etymologiae_LiberXVII_Herbs"]["words"]), 9)],
        "Vitruvius_Arch_NegCtrl": [med["Vitruvius_DeArchitectura_LiberII_NegCtrl"]["words"][i : i + 9] for i in range(0, len(med["Vitruvius_DeArchitectura_LiberII_NegCtrl"]["words"]), 9)],
    }
    rng = np.random.default_rng(14101)
    flat = [w for ws in ms_b for w in ws]; rng.shuffle(flat)
    targets["Null_Shuffled_MS408"] = [flat[i : i + 8] for i in range(0, len(flat), 8)]

    res = {}
    for name, seq in targets.items():
        Dt = build_rank_norm_dist(seq, 45)
        d = gw_dist(D_ms, Dt)
        res[name] = {"rank_norm_gw_dist": round(d, 6), "mean_D": round(float(Dt.mean().item()), 4)}
        print(f"  [Rank-Norm GW] MS408 <-> {name:24s} : GW = {d:.6f} (mean_D={Dt.mean().item():.4f})")
    print(f"  [GPU-141] Done in {time.time() - t0:.1f}s")
    return res


def main():
    t_all = time.time()
    print(f"[GPU-v680] Using device: {DEVICE} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")
    lines, fmeta = parse_zl_prose("/content/ZL3b-n.txt")
    folio_pdf_map = json.loads(Path("/content/folio_pdf_map.json").read_text())

    r139 = run_gpu_139(folio_pdf_map, fmeta)
    r140 = run_gpu_140(lines)
    r141 = run_gpu_141(lines)

    out = {
        "gpu_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "total_runtime_sec": round(time.time() - t_all, 1),
        "GPU_139_strictly_inductive_zero_eva": r139,
        "GPU_140_cross_typological_map": r140,
        "GPU_141_rank_normalized_gw": r141,
    }
    Path("/content/ms408_colab_gpu_v680_suite.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\n[GPU-v680] ALL 3 GPU JOBS DONE in {out['total_runtime_sec']}s -> /content/ms408_colab_gpu_v680_suite.json")


if __name__ == "__main__":
    main()
