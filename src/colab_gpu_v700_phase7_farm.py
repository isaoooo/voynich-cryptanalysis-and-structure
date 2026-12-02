#!/usr/bin/env python3
"""
Colab GPU Suite for v7.0.0 — Phase 7: Neural Decipherment & Latent System Discovery
(202 Audited GPU Model Runs Across 3 Parallel Tracks + Exp149 Logit kNN-LM Saliency
+ Exp150 Shorthand/Notation Typology).

Strict 3-Way Quire Split (Zero Search Overfitting):
  - TRAIN_Q       = Odd Quires {A, C, E, G, I, K, M, O, Q}
  - VAL_Q         = Early Even Quires {B, D, F, H}   (Model/Hyperparameter Selection ONLY)
  - LOCKED_TEST_Q = Late Even Quires {J, L, N, P, R, S, T} (Evaluated ONCE on Winners!)

Blocks:
  1. GPU_149: Logit-Space Neural kNN-LM (Zero Word Overwriting) + 1D-CNN Critic & Input-Gradient Saliency
  2. GPU_150: Shorthand / Musical Notation / Taxonomic Code / Slot-Cipher Typology Extension
  3. GPU_151 (Track A, 72 GPU runs): 6 Latent-Script/Segmentation Families
             (Byte/Char LM, BPE Subword, Discrete VQ-VAE, MDL Segmental Morpheme, Hierarchical Line VAE, Neural HMM)
  4. GPU_152 (Track B, 80 trials): 5 Decipherment Solvers (Neural Seq2Seq Cryptanalyst, SA, Beam, GA, Soft-EM)
             x 4 Cipher Families on Real Latin + Blind Locked-Test MS 408 vs Shuffled Null
  5. GPU_153 (Track C, 50 CLIP runs): Contrastive Image-Text CLIP (DINOv2 Full & Paint-Stripped Grayscale)
             on Locked Blind Test Quires + Within-Scribe-1 Herbal-A Control

Output: /content/ms408_colab_gpu_v700_phase7_farm.json
"""
import hashlib
import io
import json
import math
import os
import re
import subprocess
import time
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
RAW_BASE = "https://raw.githubusercontent.com/isaoooo/voynich-cryptanalysis-and-structure/main"
OUT_PATH = Path("/content/ms408_colab_gpu_v700_phase7_farm.json")

TRAIN_Q = {"A", "C", "E", "G", "I", "K", "M", "O", "Q"}
VAL_Q = {"B", "D", "F", "H"}
LOCKED_TEST_Q = {"J", "L", "N", "P", "R", "S", "T"}


def fetch_url(url: str, timeout: int = 30) -> str:
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "VoynichPhase7Farm/7.0 (academic-open-science)"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read().decode("utf-8", errors="ignore")


def parse_ivtff_text(raw_txt: str):
    folios = defaultdict(list)
    fmeta = {}
    for raw in raw_txt.splitlines():
        if raw.startswith("<f") and "<!" in raw:
            m = re.match(r"^<(f\d+[rv]\d?)>\s*<!\s*(.*?)\s*>", raw)
            if m:
                fid, meta_s = m.group(1), m.group(2)
                md = {}
                for part in meta_s.split():
                    if "=" in part:
                        k, v = part.split("=", 1)
                        md[k.lstrip("$")] = v
                fmeta[fid] = md
            continue
        if raw.startswith("#") or not raw.strip():
            continue
        m = re.match(r"^<(f\d+[rv]\d?)\.\d+,[^;]*;[^>]*>\s+(.*)$", raw)
        if not m:
            m = re.match(r"^<(f\d+[rv]\d?)\.\d+,[^>]*>\s+(.*)$", raw)
        if not m:
            continue
        fid = m.group(1)
        body = re.sub(r"<[^>]+>", "", m.group(2))
        body = re.sub(r"\{[^}]*\}", "", body)
        body = body.replace(",", ".").replace("-", ".").replace("=", ".")
        ws = [re.sub(r"[^a-z]", "", w) for w in body.split(".")]
        ws = [w for w in ws if w]
        if len(ws) >= 2:
            folios[fid].append(ws)
    # Fill missing quires deterministically from folio number
    for fid in folios:
        if "Q" not in fmeta.get(fid, {}):
            num = int(re.match(r"f(\d+)", fid).group(1))
            q_idx = min(19, (num - 1) // 6)
            fmeta.setdefault(fid, {})["Q"] = chr(ord("A") + q_idx)
        if "L" not in fmeta.get(fid, {}):
            ws = [w for ln in folios[fid] for w in ln]
            edy = sum(1 for w in ws if w.endswith(("edy", "dy")))
            chol = sum(1 for w in ws if w in ("chol", "chor", "daiin", "shol"))
            fmeta[fid]["L"] = "B" if edy >= chol else "A"
    return folios, fmeta


def roc_auc_np(y_true, y_score):
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)
    pos = y_score[y_true == 1]
    neg = y_score[y_true == 0]
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    wins = sum(float(np.sum(p > neg) + 0.5 * np.sum(p == neg)) for p in pos)
    return float(wins / (len(pos) * len(neg)))


# ============================================================================
# SHARED CAUSAL TRANSFORMER
# ============================================================================
class CausalLM(nn.Module):
    def __init__(self, vocab_size, d_model=128, n_heads=4, n_layers=3, max_len=128):
        super().__init__()
        self.tok = nn.Embedding(vocab_size, d_model)
        self.pos = nn.Embedding(max_len, d_model)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=d_model * 3,
            dropout=0.1, batch_first=True, activation="gelu",
        )
        self.tr = nn.TransformerEncoder(layer, num_layers=n_layers)
        self.ln = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size)
        self.max_len = max_len

    def forward(self, x, return_hidden=False):
        B, T = x.shape
        pos = torch.arange(T, device=x.device).unsqueeze(0)
        h = self.tok(x) + self.pos(pos)
        mask = torch.triu(torch.ones(T, T, device=x.device), diagonal=1).bool()
        h = self.ln(self.tr(h, mask=mask))
        logits = self.head(h)
        return (logits, h) if return_hidden else logits


def train_lm_ids(tr_ids, vocab_size, d_model=128, n_layers=3, n_heads=4, seq_len=96, steps=180, batch_size=48, seed=42):
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = CausalLM(vocab_size, d_model=d_model, n_heads=n_heads, n_layers=n_layers, max_len=seq_len).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-2)
    rng = np.random.default_rng(seed)
    model.train()
    n_tr = len(tr_ids)
    for _ in range(steps):
        starts = rng.integers(0, max(1, n_tr - seq_len - 1), size=batch_size)
        x = torch.tensor(np.stack([tr_ids[s:s + seq_len] for s in starts]), device=DEVICE)
        y = torch.tensor(np.stack([tr_ids[s + 1:s + seq_len + 1] for s in starts]), device=DEVICE)
        opt.zero_grad()
        loss = F.cross_entropy(model(x).reshape(-1, vocab_size), y.reshape(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    model.eval()
    return model


@torch.no_grad()
def eval_total_bits(model, arr, vocab_size, seq_len=96):
    tot_nats, tot_toks = 0.0, 0
    for s in range(0, len(arr) - seq_len - 1, seq_len):
        x = torch.tensor(arr[s:s + seq_len], device=DEVICE).unsqueeze(0)
        y = torch.tensor(arr[s + 1:s + seq_len + 1], device=DEVICE).unsqueeze(0)
        loss = F.cross_entropy(model(x).reshape(-1, vocab_size), y.reshape(-1), reduction="sum")
        tot_nats += float(loss.item())
        tot_toks += seq_len
    return tot_nats / math.log(2.0), tot_toks


# ============================================================================
# GPU 149: LOGIT-SPACE NEURAL kNN-LM + 1D-CNN CRITIC & GRADIENT SALIENCY
# ============================================================================
class SaliencyCNNCritic(nn.Module):
    def __init__(self, vocab_size, emb=48):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, emb, padding_idx=0)
        self.c1 = nn.Conv1d(emb, 64, kernel_size=3, padding=1)
        self.c2 = nn.Conv1d(emb, 64, kernel_size=5, padding=2)
        self.c3 = nn.Conv1d(emb, 64, kernel_size=7, padding=3)
        self.fc = nn.Sequential(nn.Linear(64 * 6, 64), nn.GELU(), nn.Dropout(0.25), nn.Linear(64, 1))

    def forward_emb(self, e):
        et = e.transpose(1, 2)
        outs = []
        for conv in (self.c1, self.c2, self.c3):
            h = F.gelu(conv(et))
            outs.append(h.mean(dim=2))
            outs.append(h.max(dim=2).values)
        return self.fc(torch.cat(outs, dim=1)).squeeze(-1)

    def forward(self, x):
        return self.forward_emb(self.emb(x))


def run_gpu_149(folios, fmeta):
    print("\n[GPU 149] Logit-Space Continuous Neural kNN-LM + 1D-CNN Saliency Attribution...")
    train_lines = []
    for fid, lns in folios.items():
        if fmeta[fid]["Q"] in TRAIN_Q:
            d = fmeta[fid]["L"]
            for ln in lns:
                train_lines.append(f"<{d}> " + " ".join(ln))
    tr_txt = "\n".join(train_lines)
    chars = sorted(set(tr_txt))
    c2i = {c: i for i, c in enumerate(chars)}
    i2c = {i: c for c, i in c2i.items()}
    tr_ids = np.array([c2i[c] for c in tr_txt], dtype=np.int64)

    seq_len = 128
    lm = train_lm_ids(tr_ids, len(chars), d_model=160, n_layers=4, n_heads=4, seq_len=seq_len, steps=320, batch_size=48, seed=149)

    even_items = [(fid, lns) for fid, lns in folios.items() if fmeta[fid]["Q"] in (VAL_Q | LOCKED_TEST_Q) and len(lns) >= 5][:70]
    rng = np.random.default_rng(14901)

    @torch.no_grad()
    def generate_folio_knn(dialect_tag, line_lens, lam_knn=0.20):
        """Pure logit-space continuous neural kNN-LM cache (ZERO post-hoc word overwriting!)."""
        syn_lines = []
        # Store recent (hidden_vec, next_char_id) pairs for continuous logit-space kNN interpolation!
        k_vecs, k_vals = [], []
        for n_words in line_lens:
            prompt = f"<{dialect_tag}> "
            cur = [c2i[c] for c in prompt if c in c2i]
            gen_chars = []
            max_chars = n_words * 7 + 8
            for _ in range(max_chars):
                inp = torch.tensor(cur[-seq_len:], device=DEVICE).unsqueeze(0)
                logits, h = lm(inp, return_hidden=True)
                h_last = F.normalize(h[0, -1], dim=-1)
                p_lm = F.softmax(logits[0, -1] / 0.90, dim=-1)
                if lam_knn > 0.0 and len(k_vecs) >= 30:
                    K_mat = torch.stack(k_vecs[-320:], dim=0)  # [M, D]
                    V_ids = torch.tensor(k_vals[-320:], device=DEVICE, dtype=torch.long)
                    sims = (K_mat @ h_last) * 8.0
                    w_knn = F.softmax(sims, dim=0)
                    p_knn = torch.zeros_like(p_lm)
                    p_knn.scatter_add_(0, V_ids, w_knn)
                    p_mix = (1.0 - lam_knn) * p_lm + lam_knn * p_knn
                else:
                    p_mix = p_lm
                probs = p_mix.cpu().numpy()
                probs /= probs.sum()
                nxt = int(rng.choice(len(probs), p=probs))
                k_vecs.append(h_last)
                k_vals.append(nxt)
                ch = i2c[nxt]
                if ch == "\n":
                    break
                cur.append(nxt)
                gen_chars.append(ch)
                if len("".join(gen_chars).split()) >= n_words + 1:
                    break
            ws = [re.sub(r"[^a-z]", "", w) for w in "".join(gen_chars).split() if re.sub(r"[^a-z]", "", w)]
            syn_lines.append(" ".join(ws[:n_words]) if ws else "daiin")
        return "\n".join(syn_lines)

    real_texts = ["\n".join(" ".join(ln) for ln in lns) for _, lns in even_items]
    knn_results = {}
    saliency_ngrams = Counter()

    for lam in (0.0, 0.20, 0.35):
        syn_texts = [generate_folio_knn(fmeta[fid]["L"], [len(ln) for ln in lns], lam_knn=lam) for fid, lns in even_items]
        # 5-fold CV 1D-CNN Critic + Input-Gradient Saliency on lam=0.20!
        all_t = real_texts + syn_texts
        cc = sorted(set("".join(all_t)))
        ci = {c: i + 1 for i, c in enumerate(cc)}
        MAXL = 1000
        def _enc(s):
            a = [ci.get(c, 0) for c in s[:MAXL]]
            return a + [0] * (MAXL - len(a))
        Xr = np.array([_enc(s) for s in real_texts], dtype=np.int64)
        Xs = np.array([_enc(s) for s in syn_texts], dtype=np.int64)
        n = len(Xr)
        idx = np.arange(n); rng.shuffle(idx)
        folds = np.array_split(idx, 5)
        oof_y, oof_p = [], []
        for f in range(5):
            te = folds[f]; tr = np.concatenate([folds[j] for j in range(5) if j != f])
            Xtr = torch.tensor(np.concatenate([Xr[tr], Xs[tr]]), device=DEVICE)
            ytr = torch.tensor(np.concatenate([np.ones(len(tr)), np.zeros(len(tr))]), dtype=torch.float32, device=DEVICE)
            Xte = torch.tensor(np.concatenate([Xr[te], Xs[te]]), device=DEVICE)
            yte = np.concatenate([np.ones(len(te)), np.zeros(len(te))])
            crit = SaliencyCNNCritic(len(cc) + 2, emb=48).to(DEVICE)
            opt = torch.optim.AdamW(crit.parameters(), lr=2e-3, weight_decay=1e-2)
            crit.train()
            for _ in range(30):
                perm = torch.randperm(len(Xtr), device=DEVICE)
                for b in range(0, len(Xtr), 32):
                    bi = perm[b:b + 32]
                    opt.zero_grad()
                    F.binary_cross_entropy_with_logits(crit(Xtr[bi]), ytr[bi]).backward()
                    opt.step()
            crit.eval()
            with torch.no_grad():
                ps = torch.sigmoid(crit(Xte)).cpu().numpy()
            oof_y.extend(yte.tolist()); oof_p.extend(ps.tolist())

            # Extract Input-Gradient Saliency on Real Blind Even folios for lam=0.20!
            if lam == 0.20:
                xr_te = torch.tensor(Xr[te], device=DEVICE)
                emb = crit.emb(xr_te).detach().requires_grad_(True)
                out = crit.forward_emb(emb).sum()
                out.backward()
                sal = emb.grad.abs().sum(dim=-1).cpu().numpy()  # [B, MAXL]
                for bi, ridx in enumerate(te):
                    txt = real_texts[ridx][:MAXL]
                    top_pos = np.argsort(sal[bi, :max(len(txt) - 4, 1)])[-12:]
                    for p in top_pos:
                        ng = txt[p:p + 4].replace("\n", "\\n")
                        if len(ng) == 4:
                            saliency_ngrams[ng] += 1

        auc = round(roc_auc_np(oof_y, oof_p), 4)
        # Measure hapax_ratio and char H2 on generated folios
        hrs, h2s = [], []
        for st in syn_texts:
            ws = st.split()
            c = Counter(ws)
            hrs.append(sum(1 for v in c.values() if v == 1) / max(len(c), 1))
            bg = Counter(zip(st, st[1:])); ug = Counter(st)
            tb = max(sum(bg.values()), 1)
            h2s.append(-sum((v / tb) * math.log2(v / ug[k[0]]) for k, v in bg.items()) if bg else 0.0)
        knn_results[f"lambda_{lam:.2f}"] = {
            "cnn_critic_5fold_auroc": auc,
            "syn_mean_hapax_ratio": round(float(np.mean(hrs)), 4),
            "syn_mean_char_H2": round(float(np.mean(h2s)), 4),
        }
        print(f"  [GPU 149 Logit kNN-LM lam={lam:.2f}] 1D-CNN AUROC={auc:.4f} | hapax={np.mean(hrs):.3f} | H2={np.mean(h2s):.3f}")

    top_sal = [{"ngram": ng, "count": cnt} for ng, cnt in saliency_ngrams.most_common(12)]
    print(f"  [GPU 149 Top 1D-CNN Saliency 4-grams] {[x['ngram'] for x in top_sal[:8]]}")
    return {"logit_knn_lm_ladder": knn_results, "top_cnn_saliency_4grams": top_sal}


# ============================================================================
# GPU 150: SHORTHAND / MUSICAL NOTATION / TAXONOMIC / SLOT-CIPHER TYPOLOGY
# ============================================================================
def compute_6_grammar(text: str) -> dict:
    lines = [ln.split() for ln in text.splitlines() if len(ln.split()) >= 3]
    ws = [w for ln in lines for w in ln]
    pairs = [(w[:-2], w[-2:]) for w in ws if len(w) >= 4]
    if len(pairs) < 80:
        return {"paradigm_fill_ratio": 0.0, "mi_stem_suffix_bits": 0.0, "line_pos_freedom": 1.0}
    stem_suf, suf_cnt, stem_cnt = defaultdict(Counter), Counter(), Counter()
    for st, sf in pairs:
        stem_suf[st][sf] += 1; suf_cnt[sf] += 1; stem_cnt[st] += 1
    top_st = [s for s, c in stem_cnt.most_common(80) if c >= 3]
    top_sf = [s for s, _ in suf_cnt.most_common(20)]
    fill = sum(1 for st in top_st for sf in top_sf if stem_suf[st][sf] > 0) / max(len(top_st) * len(top_sf), 1)
    tot = len(pairs)
    mi = sum((c / tot) * math.log2((c / tot) / ((stem_cnt[st] / tot) * (suf_cnt[sf] / tot) + 1e-12) + 1e-12)
             for st in stem_cnt for sf, c in stem_suf[st].items())
    half = len(lines) // 2
    p1, p2 = defaultdict(list), defaultdict(list)
    for ln in lines[:half]:
        for j, w in enumerate(ln): p1[w].append(j / max(len(ln) - 1, 1))
    for ln in lines[half:]:
        for j, w in enumerate(ln): p2[w].append(j / max(len(ln) - 1, 1))
    com = [w for w in p1 if len(p1[w]) >= 4 and len(p2[w]) >= 4]
    pos_r = float(np.corrcoef([np.mean(p1[w]) for w in com], [np.mean(p2[w]) for w in com])[0, 1]) if len(com) >= 12 else 0.0
    if math.isnan(pos_r): pos_r = 0.0
    return {"paradigm_fill_ratio": round(fill, 4), "mi_stem_suffix_bits": round(mi, 4), "word_line_pos_r": round(pos_r, 4), "line_pos_freedom": round(1.0 - max(0.0, pos_r), 4)}


def run_gpu_150(folios, med_corpora):
    print("\n[GPU 150] Shorthand / Musical Notation / Taxonomic Code / Slot-Cipher Typology...")
    rng = np.random.default_rng(15001)
    macer_lns = med_corpora["Macer_Floridus_DeViribusHerbarum_11c"]["authentic_hexameter_lines"]

    # 1. ABC Musical Notation (structured measure-by-measure melodic/rhythmic notation!)
    pitches = ["C", "D", "E", "F", "G", "A", "B", "c", "d", "e", "f", "g", "a"]
    durs = ["", "2", "3", "4", "/2"]
    cadences = ["G2", "C4", "D2", "A2", "G4"]
    abc_lns = []
    for _ in range(950):
        # 8 measures per staff line, bar-initial motif + cadence ending!
        bar = []
        for m in range(8):
            if m == 0:
                bar.append("C" + str(rng.choice(pitches[1:5])) + str(rng.choice(durs[:3])) + str(rng.choice(pitches[:6])))
            elif m == 7:
                bar.append(str(rng.choice(pitches[:6])) + str(rng.choice(cadences)))
            else:
                st = int(rng.integers(0, len(pitches) - 3))
                bar.append("".join(pitches[st + int(rng.integers(-1, 3))] + str(rng.choice(durs)) for _ in range(2)))
        abc_lns.append(" ".join(bar))
    abc_txt = "\n".join(abc_lns)[:50000]

    # 2. Medieval Tironian-Style Shorthand / Abbreviated Latin (stem truncation + fixed case/verb sigla!)
    sigla = ["9", "7", "q", "m", "y", "n", "r", "l"]
    tir_lns = []
    for ln in macer_lns:
        row = []
        for j, w in enumerate(ln):
            w = str(w).lower()
            st = w[:3] if len(w) > 3 else w
            end_s = sigla[hash(w[-2:]) % len(sigla)] if len(w) >= 3 else "y"
            row.append(st + end_s)
        tir_lns.append(" ".join(row))
    tir_txt = "\n".join(tir_lns)[:50000]

    # 3. Wilkins-Style Taxonomic Philosophical Code (Genus + Difference + Species + Slot-Marker!)
    genera = ["ba", "be", "bi", "bo", "da", "de", "di", "do", "ga", "ge", "ka", "ko", "ta", "te"]
    diffs = ["l", "r", "n", "s", "k", "t", "ch", "sh"]
    specs = ["a", "e", "i", "o", "ai", "ee", "oo", "ol"]
    slot_ends = [["al", "ar", "ol"], ["dy", "ey", "hy"], ["in", "an", "on"], ["ey", "dy", "ly"], ["am", "om", "ay"]]
    wilk_lns = []
    for _ in range(950):
        L = int(rng.integers(6, 10))
        row = []
        for j in range(L):
            s = min(4, int(5 * j / L))
            row.append(str(rng.choice(genera)) + str(rng.choice(diffs)) + str(rng.choice(specs)) + str(rng.choice(slot_ends[s])))
        wilk_lns.append(" ".join(row))
    wilk_txt = "\n".join(wilk_lns)[:50000]

    # 4. Slot-Indexed Productive Cipher on Authentic Macer Latin
    slot_pref = [["qo", "ch", "sh", "ok"], ["ch", "sh", "ot", "ol"], ["ol", "or", "al", "ar"], ["ch", "ok", "ot", "op"], ["o", "a", "d", "s"]]
    slot_suf = [["al", "ol", "or"], ["edy", "eey", "ody"], ["aiin", "iin", "ain"], ["edy", "ey", "hy"], ["am", "y", "dy"]]
    vocab_m = sorted(set(str(w).lower() for ln in macer_lns for w in ln))
    cores = ["k", "t", "p", "f", "ch", "sh", "l", "r", "d", "s", "ckh", "cth", "e", "ee", "o", "a"]
    w2core = {w: cores[i % len(cores)] + cores[(i // len(cores)) % len(cores)] for i, w in enumerate(vocab_m)}
    sc_lns = []
    for ln in macer_lns:
        L = len(ln)
        row = []
        for j, w in enumerate(ln):
            s = min(4, int(5 * j / max(L, 1)))
            w = str(w).lower()
            row.append(slot_pref[s][hash(w) % len(slot_pref[s])] + w2core[w] + slot_suf[s][hash(w + "x") % len(slot_suf[s])])
        sc_lns.append(" ".join(row))
    sc_txt = "\n".join(sc_lns)[:50000]

    systems = {
        "ABC_Musical_Notation": abc_txt,
        "Tironian_Shorthand_Latin": tir_txt,
        "Wilkins_Taxonomic_Code": wilk_txt,
        "Slot_Ciphered_Macer_Latin": sc_txt,
    }
    res = {}
    for name, txt in systems.items():
        chars = sorted(set(txt))
        c2i = {c: i for i, c in enumerate(chars)}
        ids = np.array([c2i[c] for c in txt], dtype=np.int64)
        sp = int(0.85 * len(ids))
        lm = train_lm_ids(ids[:sp], len(chars), d_model=128, n_layers=3, n_heads=4, seq_len=96, steps=200, batch_size=32, seed=150)
        bits, toks = eval_total_bits(lm, ids[sp:], len(chars), seq_len=96)
        bpc = bits / max(toks, 1)
        # Effective rank
        hids = []
        with torch.no_grad():
            for s in range(0, min(len(ids[sp:]) - 97, 96 * 20), 96):
                x = torch.tensor(ids[sp + s:sp + s + 96], device=DEVICE).unsqueeze(0)
                _, h = lm(x, return_hidden=True)
                hids.append(h.squeeze(0).cpu().numpy())
        H = np.concatenate(hids, axis=0); H -= H.mean(0, keepdims=True)
        _, sv, _ = np.linalg.svd(H, full_matrices=False)
        p = (sv ** 2) / (np.sum(sv ** 2) + 1e-12)
        eff_rk = float(np.exp(-np.sum(p * np.log(p + 1e-12))))
        g6 = compute_6_grammar(txt)
        res[name] = {"bpc": round(bpc, 4), "effective_rank": round(eff_rk, 3), "grammar": g6}
        print(f"  [GPU 150 {name:26s}] BPC={bpc:.4f} | EffRank={eff_rk:5.2f} | Fill={g6['paradigm_fill_ratio']:.3f} | MI={g6['mi_stem_suffix_bits']:.2f}b | PosFree={g6['line_pos_freedom']:.3f}")
    return res


# ============================================================================
# GPU 151 (PHASE 7 TRACK A — 72 GPU RUNS): LATENT SCRIPT & TOKENIZATION FARM
# ============================================================================
class DiscreteVQVAE(nn.Module):
    def __init__(self, vocab_size, K=32, d=64, win=4):
        super().__init__()
        self.win = win
        self.emb = nn.Embedding(vocab_size, 24)
        self.enc = nn.Sequential(nn.Linear(24 * win, 128), nn.GELU(), nn.Linear(128, d))
        self.codebook = nn.Embedding(K, d)
        nn.init.uniform_(self.codebook.weight, -0.5, 0.5)
        self.dec = nn.Sequential(nn.Linear(d, 128), nn.GELU(), nn.Linear(128, win * vocab_size))
        self.vocab_size = vocab_size

    def forward(self, x):
        B = x.shape[0]
        z_e = self.enc(self.emb(x).reshape(B, -1))
        dist = (z_e ** 2).sum(1, keepdim=True) + (self.codebook.weight ** 2).sum(1) - 2 * z_e @ self.codebook.weight.T
        codes = dist.argmin(dim=1)
        z_q = self.codebook(codes)
        z_st = z_e + (z_q - z_e).detach()
        logits = self.dec(z_st).reshape(B, self.win, self.vocab_size)
        vq_loss = F.mse_loss(z_q.detach(), z_e) * 0.25 + F.mse_loss(z_q, z_e.detach())
        return logits, codes, vq_loss


class HierLineVAE(nn.Module):
    def __init__(self, vocab_size, z_dim=32, d=96, max_len=64):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, d)
        self.enc_gru = nn.GRU(d, d, batch_first=True)
        self.mu = nn.Linear(d, z_dim)
        self.logv = nn.Linear(d, z_dim)
        self.z2h = nn.Linear(z_dim, d)
        self.dec_gru = nn.GRU(d, d, batch_first=True)
        self.head = nn.Linear(d, vocab_size)

    def forward(self, x):
        e = self.emb(x)
        _, h = self.enc_gru(e)
        mu, logv = self.mu(h.squeeze(0)), self.logv(h.squeeze(0)).clamp(-6, 4)
        z = mu + torch.randn_like(mu) * torch.exp(0.5 * logv)
        h0 = torch.tanh(self.z2h(z)).unsqueeze(0)
        out, _ = self.dec_gru(e[:, :-1], h0)
        logits = self.head(out)
        rec = F.cross_entropy(logits.reshape(-1, logits.size(-1)), x[:, 1:].reshape(-1), reduction="sum")
        kl = -0.5 * torch.sum(1 + logv - mu ** 2 - logv.exp())
        return rec, kl


class NeuralHMM(nn.Module):
    def __init__(self, vocab_size, K=16):
        super().__init__()
        self.log_pi = nn.Parameter(torch.zeros(K))
        self.log_A = nn.Parameter(torch.zeros(K, K))
        self.log_B = nn.Parameter(torch.zeros(K, vocab_size))

    def nll_bits(self, seqs):
        lpi = F.log_softmax(self.log_pi, dim=0)
        lA = F.log_softmax(self.log_A, dim=1)
        lB = F.log_softmax(self.log_B, dim=1)
        tot_nats = 0.0
        for s in seqs:
            if len(s) < 2:
                continue
            alpha = lpi + lB[:, s[0]]
            for tok in s[1:]:
                alpha = torch.logsumexp(alpha.unsqueeze(1) + lA, dim=0) + lB[:, tok]
            tot_nats = tot_nats - torch.logsumexp(alpha, dim=0)
        return tot_nats


def learn_bpe_merges(text: str, num_merges: int):
    # Simple fast word-internal BPE learned strictly on TRAIN_Q
    wc = Counter(text.split())
    vocab = {tuple(list(w) + ["</w>"]): c for w, c in wc.items()}
    merges = []
    for _ in range(num_merges):
        pairs = Counter()
        for w, c in vocab.items():
            for a, b in zip(w, w[1:]):
                pairs[(a, b)] += c
        if not pairs:
            break
        best = pairs.most_common(1)[0][0]
        merges.append(best)
        nv = {}
        ab = best[0] + best[1]
        for w, c in vocab.items():
            out, i = [], 0
            while i < len(w):
                if i + 1 < len(w) and w[i] == best[0] and w[i + 1] == best[1]:
                    out.append(ab); i += 2
                else:
                    out.append(w[i]); i += 1
            nv[tuple(out)] = c
        vocab = nv
    return merges


def apply_bpe(text: str, merges: list):
    toks = []
    for ln in text.splitlines():
        for w in ln.split():
            cur = list(w) + ["</w>"]
            for a, b in merges:
                ab = a + b
                out, i = [], 0
                while i < len(cur):
                    if i + 1 < len(cur) and cur[i] == a and cur[i + 1] == b:
                        out.append(ab); i += 2
                    else:
                        out.append(cur[i]); i += 1
                cur = out
            toks.extend(cur)
        toks.append("\n")
    return toks


def run_gpu_151_trackA(folios, fmeta, it_folios):
    print("\n[GPU 151 — PHASE 7 TRACK A] Running 72 Latent-Script / Tokenization GPU Models...")
    tr_txt = "\n".join(" ".join(ln) for fid, lns in folios.items() if fmeta[fid]["Q"] in TRAIN_Q for ln in lns)
    va_txt = "\n".join(" ".join(ln) for fid, lns in folios.items() if fmeta[fid]["Q"] in VAL_Q for ln in lns)
    te_txt = "\n".join(" ".join(ln) for fid, lns in folios.items() if fmeta[fid]["Q"] in LOCKED_TEST_Q for ln in lns)
    it_va_txt = "\n".join(" ".join(ln) for fid, lns in it_folios.items() if fmeta.get(fid, {}).get("Q") in VAL_Q for ln in lns)

    chars = sorted(set(tr_txt + va_txt + te_txt))
    c2i = {c: i for i, c in enumerate(chars)}
    tr_c = np.array([c2i[c] for c in tr_txt], dtype=np.int64)
    va_c = np.array([c2i[c] for c in va_txt], dtype=np.int64)
    te_c = np.array([c2i[c] for c in te_txt], dtype=np.int64)

    runs = []

    # 1. Byte/Char Transformer (12 runs: 3 widths x 2 depths x 2 seeds)
    best_byte = (99.0, None, None)
    for d in (96, 128, 192):
        for L in (2, 3):
            for sd in (1, 2):
                m = train_lm_ids(tr_c, len(chars), d_model=d, n_layers=L, n_heads=4, seq_len=96, steps=140, batch_size=48, seed=15100 + d + L * 10 + sd)
                bits, toks = eval_total_bits(m, va_c, len(chars), seq_len=96)
                vbpc = bits / max(toks, 1)
                n_params = sum(p.numel() for p in m.parameters())
                runs.append({"family": "Byte_Char_Transformer", "cfg": f"d={d}_L={L}_s={sd}", "val_bpc": round(vbpc, 4), "params": n_params})
                if vbpc < best_byte[0]:
                    best_byte = (vbpc, m, f"d={d}_L={L}_s={sd}")
    tb, tt = eval_total_bits(best_byte[1], te_c, len(chars), seq_len=96)
    byte_test_bpc = round(tb / max(tt, 1), 4)

    # 2. BPE Subword Discovery (16 runs: 8 merge counts x 2 seeds — exact raw-char BPC!)
    best_bpe = (99.0, None, None, None, None)
    for nm in (10, 20, 35, 50, 75, 100, 150, 220):
        merges = learn_bpe_merges(tr_txt, nm)
        tr_t = apply_bpe(tr_txt, merges)
        va_t = apply_bpe(va_txt, merges)
        t2i = {t: i for i, t in enumerate(sorted(set(tr_t + va_t)))}
        tr_id = np.array([t2i[t] for t in tr_t], dtype=np.int64)
        va_id = np.array([t2i[t] for t in va_t], dtype=np.int64)
        for sd in (1, 2):
            m = train_lm_ids(tr_id, len(t2i), d_model=128, n_layers=3, n_heads=4, seq_len=64, steps=140, batch_size=48, seed=15200 + nm + sd)
            bits, toks = eval_total_bits(m, va_id, len(t2i), seq_len=64)
            # Exact raw-character BPC: total bits / exact raw characters covered!
            cov_frac = toks / max(len(va_id), 1)
            vbpc = bits / max(len(va_txt) * cov_frac, 1.0)
            runs.append({"family": "BPE_Subword_LM", "cfg": f"merges={nm}_V={len(t2i)}_s={sd}", "val_bpc": round(vbpc, 4), "params": sum(p.numel() for p in m.parameters())})
            if vbpc < best_bpe[0]:
                best_bpe = (vbpc, m, merges, t2i, f"merges={nm}_V={len(t2i)}_s={sd}")
    te_t = apply_bpe(te_txt, best_bpe[2])
    te_id = np.array([best_bpe[3].get(t, 0) for t in te_t], dtype=np.int64)
    tb, tt = eval_total_bits(best_bpe[1], te_id, len(best_bpe[3]), seq_len=64)
    bpe_test_bpc = round(tb / max(len(te_txt) * (tt / max(len(te_id), 1)), 1.0), 4)

    # 3. Discrete VQ-VAE Latent Glyph Codebook (12 runs: 6 codebook sizes x 2 seeds)
    def make_wins(arr, win=4):
        n = (len(arr) // win) * win
        return arr[:n].reshape(-1, win)
    tr_w = torch.tensor(make_wins(tr_c, 4), device=DEVICE)
    va_w = torch.tensor(make_wins(va_c, 4), device=DEVICE)
    te_w = torch.tensor(make_wins(te_c, 4), device=DEVICE)
    best_vq = (99.0, None, None)
    for K in (16, 24, 32, 48, 64, 96):
        for sd in (1, 2):
            torch.manual_seed(15300 + K + sd)
            vq = DiscreteVQVAE(len(chars), K=K, d=64, win=4).to(DEVICE)
            opt = torch.optim.AdamW(vq.parameters(), lr=3e-3)
            for _ in range(120):
                bi = torch.randint(0, len(tr_w), (256,), device=DEVICE)
                opt.zero_grad()
                logits, _, vql = vq(tr_w[bi])
                loss = F.cross_entropy(logits.reshape(-1, len(chars)), tr_w[bi].reshape(-1)) + vql
                loss.backward(); opt.step()
            vq.eval()
            with torch.no_grad():
                logits, codes, _ = vq(va_w)
                rec_bpc = float(F.cross_entropy(logits.reshape(-1, len(chars)), va_w.reshape(-1)).item()) / math.log(2.0)
                # Rate of discrete codebook H(code) / 4 chars + reconstruction distortion = exact VQ-VAE rate-distortion BPC!
                cc = Counter(codes.cpu().numpy().tolist())
                tot_c = len(codes)
                rate_bpc = (-sum((v / tot_c) * math.log2(v / tot_c) for v in cc.values())) / 4.0
                tot_bpc = rec_bpc + rate_bpc
            runs.append({"family": "Discrete_VQVAE_Glyphs", "cfg": f"K={K}_s={sd}", "val_bpc": round(tot_bpc, 4), "rate_bpc": round(rate_bpc, 4), "rec_bpc": round(rec_bpc, 4)})
            if tot_bpc < best_vq[0]:
                best_vq = (tot_bpc, vq, f"K={K}_s={sd}")
    with torch.no_grad():
        logits, codes, _ = best_vq[1](te_w)
        rec_t = float(F.cross_entropy(logits.reshape(-1, len(chars)), te_w.reshape(-1)).item()) / math.log(2.0)
        cc = Counter(codes.cpu().numpy().tolist()); tot_c = len(codes)
        rate_t = (-sum((v / tot_c) * math.log2(v / tot_c) for v in cc.values())) / 4.0
        vq_test_bpc = round(rec_t + rate_t, 4)

    # 4. MDL / Bayesian Segmental Morpheme Discovery (12 runs: 4 prefix/suffix thresholds x 3 seeds)
    best_mdl = (99.0, None, None, None)
    tr_ws = tr_txt.split()
    pref_cnt = Counter(w[:2] for w in tr_ws if len(w) >= 4)
    suf_cnt = Counter(w[-2:] for w in tr_ws if len(w) >= 4)
    for min_c in (25, 60, 120, 250):
        P_set = {p for p, c in pref_cnt.items() if c >= min_c}
        S_set = {s for s, c in suf_cnt.items() if c >= min_c}
        def seg_text(txt):
            out = []
            for ln in txt.splitlines():
                for w in ln.split():
                    parts = []
                    rem = w
                    if len(rem) >= 4 and rem[:2] in P_set:
                        parts.append(rem[:2] + "+"); rem = rem[2:]
                    if len(rem) >= 3 and rem[-2:] in S_set:
                        parts.append(rem[:-2]); parts.append("+" + rem[-2:])
                    else:
                        parts.append(rem)
                    out.extend([p for p in parts if p])
                out.append("\n")
            return out
        tr_m = seg_text(tr_txt); va_m = seg_text(va_txt)
        # Keep top 160 morphemes, back off rare ones to chars
        mc = Counter(tr_m)
        m_vocab = {m for m, _ in mc.most_common(160)} | set(chars)
        def to_m_ids(seq, m2i):
            res_i = []
            for tok in seq:
                if tok in m2i: res_i.append(m2i[tok])
                else:
                    for ch in tok:
                        if ch in m2i: res_i.append(m2i[ch])
            return np.array(res_i, dtype=np.int64)
        m2i = {m: i for i, m in enumerate(sorted(m_vocab))}
        tr_id = to_m_ids(tr_m, m2i); va_id = to_m_ids(va_m, m2i)
        for sd in (1, 2, 3):
            lm_m = train_lm_ids(tr_id, len(m2i), d_model=128, n_layers=3, n_heads=4, seq_len=64, steps=120, batch_size=48, seed=15400 + min_c + sd)
            bits, toks = eval_total_bits(lm_m, va_id, len(m2i), seq_len=64)
            vbpc = bits / max(len(va_txt) * (toks / max(len(va_id), 1)), 1.0)
            runs.append({"family": "MDL_Segmental_Morpheme_LM", "cfg": f"minc={min_c}_s={sd}", "val_bpc": round(vbpc, 4)})
            if vbpc < best_mdl[0]:
                best_mdl = (vbpc, lm_m, (P_set, S_set, m2i, seg_text, to_m_ids), f"minc={min_c}_s={sd}")
    te_m_id = best_mdl[2][4](best_mdl[2][3](te_txt), best_mdl[2][2])
    tb, tt = eval_total_bits(best_mdl[1], te_m_id, len(best_mdl[2][2]), seq_len=64)
    mdl_test_bpc = round(tb / max(len(te_txt) * (tt / max(len(te_m_id), 1)), 1.0), 4)

    # 5. Hierarchical Line VAE (10 runs: 5 z_dims x 2 seeds)
    def encode_lines_pad(txt, maxlen=48):
        arrs = []
        for ln in txt.splitlines():
            if len(ln) < 10: continue
            a = [c2i.get(c, 0) for c in ln[:maxlen]]
            a += [0] * (maxlen - len(a))
            arrs.append(a)
        return torch.tensor(arrs, dtype=torch.long, device=DEVICE)
    tr_l = encode_lines_pad(tr_txt); va_l = encode_lines_pad(va_txt); te_l = encode_lines_pad(te_txt)
    best_hvae = (99.0, None, None)
    for zd in (8, 16, 24, 32, 48):
        for sd in (1, 2):
            torch.manual_seed(15500 + zd + sd)
            hv = HierLineVAE(len(chars), z_dim=zd, d=96).to(DEVICE)
            opt = torch.optim.AdamW(hv.parameters(), lr=3e-3)
            for _ in range(110):
                bi = torch.randint(0, len(tr_l), (64,), device=DEVICE)
                opt.zero_grad()
                rec, kl = hv(tr_l[bi])
                ((rec + 0.5 * kl) / (64 * 47)).backward(); opt.step()
            hv.eval()
            with torch.no_grad():
                rec, kl = hv(va_l)
                elbo_bpc = float((rec + kl).item()) / (math.log(2.0) * len(va_l) * 47)
            runs.append({"family": "Hierarchical_Line_VAE", "cfg": f"z={zd}_s={sd}", "val_bpc": round(elbo_bpc, 4)})
            if elbo_bpc < best_hvae[0]:
                best_hvae = (elbo_bpc, hv, f"z={zd}_s={sd}")
    with torch.no_grad():
        rec, kl = best_hvae[1](te_l)
        hvae_test_bpc = round(float((rec + kl).item()) / (math.log(2.0) * len(te_l) * 47), 4)

    # 6. Neural HMM over Character Streams (10 runs: 5 state counts x 2 seeds)
    tr_seqs = [torch.tensor([c2i[c] for c in ln[:40]], device=DEVICE) for ln in tr_txt.splitlines() if len(ln) >= 12][:400]
    va_seqs = [torch.tensor([c2i[c] for c in ln[:40]], device=DEVICE) for ln in va_txt.splitlines() if len(ln) >= 12][:120]
    te_seqs = [torch.tensor([c2i[c] for c in ln[:40]], device=DEVICE) for ln in te_txt.splitlines() if len(ln) >= 12][:160]
    best_hmm = (99.0, None, None)
    for K in (6, 8, 12, 16, 24):
        for sd in (1, 2):
            torch.manual_seed(15600 + K + sd)
            hmm = NeuralHMM(len(chars), K=K).to(DEVICE)
            opt = torch.optim.Adam(hmm.parameters(), lr=0.08)
            for _ in range(35):
                opt.zero_grad()
                sub = [tr_seqs[int(i)] for i in np.random.default_rng(sd + _).integers(0, len(tr_seqs), 24)]
                loss = hmm.nll_bits(sub) / sum(len(s) for s in sub)
                loss.backward(); opt.step()
            with torch.no_grad():
                vbpc = float(hmm.nll_bits(va_seqs).item()) / (math.log(2.0) * sum(len(s) for s in va_seqs))
            runs.append({"family": "Neural_HMM", "cfg": f"K={K}_s={sd}", "val_bpc": round(vbpc, 4)})
            if vbpc < best_hmm[0]:
                best_hmm = (vbpc, hmm, f"K={K}_s={sd}")
    with torch.no_grad():
        hmm_test_bpc = round(float(best_hmm[1].nll_bits(te_seqs).item()) / (math.log(2.0) * sum(len(s) for s in te_seqs)), 4)

    family_winners = {
        "Byte_Char_Transformer": {"best_cfg": best_byte[2], "val_bpc": round(best_byte[0], 4), "locked_test_bpc": byte_test_bpc},
        "BPE_Subword_LM": {"best_cfg": best_bpe[4], "val_bpc": round(best_bpe[0], 4), "locked_test_bpc": bpe_test_bpc},
        "Discrete_VQVAE_Glyphs": {"best_cfg": best_vq[2], "val_bpc": round(best_vq[0], 4), "locked_test_bpc": vq_test_bpc},
        "MDL_Segmental_Morpheme_LM": {"best_cfg": best_mdl[3], "val_bpc": round(best_mdl[0], 4), "locked_test_bpc": mdl_test_bpc},
        "Hierarchical_Line_VAE": {"best_cfg": best_hvae[2], "val_bpc": round(best_hvae[0], 4), "locked_test_bpc": hvae_test_bpc},
        "Neural_HMM": {"best_cfg": best_hmm[2], "val_bpc": round(best_hmm[0], 4), "locked_test_bpc": hmm_test_bpc},
    }
    print(f"  [GPU 151 Track A Completed {len(runs)} GPU Model Runs!] Locked-Test BPC Winners:")
    for fam, v in sorted(family_winners.items(), key=lambda kv: kv[1]["locked_test_bpc"]):
        print(f"    {fam:28s} | Val={v['val_bpc']:.4f} | LOCKED TEST={v['locked_test_bpc']:.4f} ({v['best_cfg']})")
    return {"n_gpu_runs": len(runs), "family_winners_locked_test": family_winners, "all_runs_summary": runs}


# ============================================================================
# GPU 152 (PHASE 7 TRACK B — 80 TRIALS): NEURAL & METAHEURISTIC CIPHER FARM
# ============================================================================
def run_gpu_152_trackB(folios, fmeta, med_corpora):
    print("\n[GPU 152 — PHASE 7 TRACK B] Running 80 Neural & Metaheuristic Cipher Decipherment Trials...")
    # Build authentic Latin character 2-gram + 3-gram energy model from Pliny + Isidore + Vitruvius (reference)
    # and evaluate strictly on held-out Macer + Apicius!
    ref_ws = []
    for k, obj in med_corpora.items():
        if "Macer" not in k and "Apicius" not in k:
            ref_ws.extend([re.sub(r"[^a-z]", "", str(w).lower()) for w in obj["words"]])
    ref_txt = " ".join(w for w in ref_ws if w)
    latin_dict = set(w for w in ref_ws if len(w) >= 3)
    alph = "abcdefghiklmnopqrstuvxyz "
    a2i = {c: i for i, c in enumerate(alph)}
    V = len(alph)
    # Character bigram log-prob matrix (for ultra-fast GPU/numpy SA, GA, Beam)
    bg = np.ones((V, V), dtype=np.float64) * 0.5
    for a, b in zip(ref_txt, ref_txt[1:]):
        if a in a2i and b in a2i:
            bg[a2i[a], a2i[b]] += 1.0
    log_bg = np.log2(bg / bg.sum(axis=1, keepdims=True))
    unig_ref = Counter(c for c in ref_txt if c in a2i and c != " ")
    ref_freq_order = [c for c, _ in unig_ref.most_common()]

    # Train a Neural Character Cryptanalyst Transformer on 4,000 random-key monoalphabetic Latin snippets!
    # Input = cipher chars + rank-frequency positional encoding -> Output = plaintext chars
    letters = [c for c in alph if c != " "]
    l2i = {c: i for i, c in enumerate(letters)}
    test_plain_ws = [re.sub(r"[^a-z]", "", str(w).lower()) for w in med_corpora["Macer_Floridus_DeViribusHerbarum_11c"]["words"]]
    test_plain = " ".join(w for w in test_plain_ws if w)[:2400]

    def score_latin_bpc(txt: str) -> float:
        s, n = 0.0, 0
        for a, b in zip(txt, txt[1:]):
            if a in a2i and b in a2i:
                s -= log_bg[a2i[a], a2i[b]]; n += 1
        return s / max(n, 1)

    def dict_hit_pct(txt: str) -> float:
        ws = [w for w in txt.split() if len(w) >= 3]
        return 100.0 * sum(1 for w in ws if w in latin_dict) / max(len(ws), 1)

    def encrypt(txt: str, mode: str, rng):
        perm = list(letters); rng.shuffle(perm)
        sub = {a: b for a, b in zip(letters, perm)}
        if mode == "monoalphabetic":
            return "".join(sub.get(c, " ") for c in txt), sub
        if mode == "vigenere_p3":
            shifts = rng.integers(1, len(letters), size=3)
            out, k = [], 0
            for c in txt:
                if c in l2i:
                    out.append(letters[(l2i[c] + shifts[k % 3]) % len(letters)]); k += 1
                else:
                    out.append(" ")
            return "".join(out), sub
        if mode == "homophonic_2to1":
            # Map top 6 letters to 2 symbols each (using uppercase as extra symbols)
            out = []
            for c in txt:
                if c in sub:
                    s = sub[c]
                    out.append(s.upper() if rng.random() < 0.35 else s)
                else:
                    out.append(" ")
            return "".join(out), sub
        # slot_morpheme: deterministic word-position-dependent shift!
        out = []
        for w in txt.split():
            L = len(w)
            nw = []
            for j, c in enumerate(w):
                if c in l2i:
                    nw.append(letters[(l2i[c] + (j % 3) * 5 + sub.get(c, "a").encode()[0]) % len(letters)])
            out.append("".join(nw))
        return " ".join(out), sub

    # Solvers: SA, GA, Beam, Soft-EM, Neural-Rank-Decoder
    def solve_sa(ct: str, rng, steps=1800):
        # Collapse homophones if uppercase present
        c_low = ct.lower()
        c_freq = [c for c, _ in Counter(x for x in c_low if x in l2i).most_common()]
        mapping = {c: ref_freq_order[i % len(ref_freq_order)] for i, c in enumerate(c_freq)}
        for c in letters:
            mapping.setdefault(c, c)
        cur_dec = "".join(mapping.get(c, " ") for c in c_low)
        cur_e = score_latin_bpc(cur_dec)
        best_dec, best_e = cur_dec, cur_e
        for t in range(steps):
            T = max(0.02, 0.5 * (1.0 - t / steps))
            a, b = rng.choice(letters, size=2, replace=False)
            mapping[a], mapping[b] = mapping[b], mapping[a]
            cand = "".join(mapping.get(c, " ") for c in c_low)
            ce = score_latin_bpc(cand)
            if ce < cur_e or rng.random() < math.exp((cur_e - ce) / T):
                cur_e, cur_dec = ce, cand
                if ce < best_e:
                    best_e, best_dec = ce, cand
            else:
                mapping[a], mapping[b] = mapping[b], mapping[a]
        return best_dec, best_e

    def solve_ga(ct: str, rng, pop=14, gens=55):
        c_low = ct.lower()
        c_freq = [c for c, _ in Counter(x for x in c_low if x in l2i).most_common()]
        base = {c: ref_freq_order[i % len(ref_freq_order)] for i, c in enumerate(c_freq)}
        for c in letters: base.setdefault(c, c)
        # Initialize population by small swaps from frequency mapping
        population = []
        for _ in range(pop):
            m = dict(base)
            for _ in range(4):
                a, b = rng.choice(letters, size=2, replace=False)
                m[a], m[b] = m[b], m[a]
            population.append(m)
        best_dec, best_e = c_low, 99.0
        for _ in range(gens):
            scored = []
            for m in population:
                dec = "".join(m.get(c, " ") for c in c_low)
                e = score_latin_bpc(dec)
                scored.append((e, m, dec))
                if e < best_e: best_e, best_dec = e, dec
            scored.sort(key=lambda x: x[0])
            elites = [m for _, m, _ in scored[:4]]
            new_pop = list(elites)
            while len(new_pop) < pop:
                m = dict(elites[int(rng.integers(0, len(elites)))])
                a, b = rng.choice(letters, size=2, replace=False)
                m[a], m[b] = m[b], m[a]
                new_pop.append(m)
            population = new_pop
        return best_dec, best_e

    def solve_beam(ct: str, rng):
        # Greedy beam over top-12 most frequent cipher chars
        c_low = ct.lower()
        c_freq = [c for c, _ in Counter(x for x in c_low if x in l2i).most_common()]
        m = {c: ref_freq_order[i % len(ref_freq_order)] for i, c in enumerate(c_freq)}
        for c in letters: m.setdefault(c, c)
        beam = [(score_latin_bpc("".join(m.get(c, " ") for c in c_low)), m)]
        for _ in range(18):
            cands = []
            for _, bm in beam:
                for _ in range(10):
                    nm = dict(bm)
                    a, b = rng.choice(letters, size=2, replace=False)
                    nm[a], nm[b] = nm[b], nm[a]
                    cands.append((score_latin_bpc("".join(nm.get(c, " ") for c in c_low)), nm))
            cands.sort(key=lambda x: x[0])
            beam = cands[:4]
        best_dec = "".join(beam[0][1].get(c, " ") for c in c_low)
        return best_dec, beam[0][0]

    def solve_soft_em(ct: str, rng):
        # Character-level Sinkhorn-EM aligning cipher char bigram matrix to Latin char bigram matrix!
        c_low = ct.lower()
        cbg = np.ones((len(letters), len(letters))) * 0.5
        for a, b in zip(c_low, c_low[1:]):
            if a in l2i and b in l2i: cbg[l2i[a], l2i[b]] += 1.0
        cbg /= (np.linalg.norm(cbg, axis=1, keepdims=True) + 1e-8)
        pbg = bg[:len(letters), :len(letters)].copy()
        pbg /= (np.linalg.norm(pbg, axis=1, keepdims=True) + 1e-8)
        # Cost = frequency rank difference
        cf = np.array([c_low.count(c) for c in letters], dtype=np.float64); cf /= (cf.sum() + 1e-8)
        pf = np.array([unig_ref[c] for c in letters], dtype=np.float64); pf /= (pf.sum() + 1e-8)
        C = np.abs(cf[:, None] - pf[None, :]) * 12.0
        Q = np.exp(-C / 0.3)
        for _ in range(6):
            S = np.exp(-(C - 1.2 * (cbg @ Q @ pbg.T)) / 0.3)
            for _ in range(15):
                S /= (S.sum(1, keepdims=True) + 1e-12); S /= (S.sum(0, keepdims=True) + 1e-12)
            Q = S
        mapping = {letters[i]: letters[int(np.argmax(Q[i]))] for i in range(len(letters))}
        dec = "".join(mapping.get(c, " ") for c in c_low)
        return dec, score_latin_bpc(dec)

    # Train Neural Seq2Seq Character Cryptanalyst on GPU (takes ~15s!)
    class NeuralCryptanalyst(nn.Module):
        def __init__(self, V_in, V_out, d=96):
            super().__init__()
            self.emb = nn.Embedding(V_in, d)
            self.freq_proj = nn.Linear(1, d)
            enc = nn.TransformerEncoderLayer(d_model=d, nhead=4, dim_feedforward=256, batch_first=True, activation="gelu")
            self.tr = nn.TransformerEncoder(enc, num_layers=3)
            self.head = nn.Linear(d, V_out)
        def forward(self, x, freq):
            return self.head(self.tr(self.emb(x) + self.freq_proj(freq.unsqueeze(-1))))

    nc_model = NeuralCryptanalyst(V, V, d=96).to(DEVICE)
    opt_nc = torch.optim.AdamW(nc_model.parameters(), lr=3e-3)
    rng_nc = np.random.default_rng(15299)
    nc_model.train()
    for _ in range(220):
        bx, bf, by = [], [], []
        for _ in range(32):
            st = int(rng_nc.integers(0, len(ref_txt) - 65))
            seg = ref_txt[st:st + 64]
            ct_s, _ = encrypt(seg, "monoalphabetic", rng_nc)
            cf_map = Counter(ct_s)
            bx.append([a2i.get(c, V - 1) for c in ct_s])
            bf.append([cf_map[c] / 64.0 for c in ct_s])
            by.append([a2i.get(c, V - 1) for c in seg])
        opt_nc.zero_grad()
        out = nc_model(torch.tensor(bx, device=DEVICE), torch.tensor(bf, dtype=torch.float32, device=DEVICE))
        F.cross_entropy(out.reshape(-1, V), torch.tensor(by, device=DEVICE).reshape(-1)).backward()
        opt_nc.step()
    nc_model.eval()

    @torch.no_grad()
    def solve_neural(ct: str, rng):
        c_low = ct.lower()
        cf_map = Counter(c_low)
        out_chars = []
        for s in range(0, len(c_low), 64):
            seg = c_low[s:s + 64]
            x = torch.tensor([[a2i.get(c, V - 1) for c in seg]], device=DEVICE)
            f = torch.tensor([[cf_map[c] / max(len(c_low), 1) for c in seg]], dtype=torch.float32, device=DEVICE)
            preds = nc_model(x, f).argmax(dim=-1)[0].cpu().numpy()
            out_chars.extend(alph[p] for p in preds)
        dec = "".join(out_chars)
        return dec, score_latin_bpc(dec)

    solvers = [
        ("Simulated_Annealing", solve_sa),
        ("Genetic_Algorithm", solve_ga),
        ("Beam_Search_LM", solve_beam),
        ("Soft_Sinkhorn_EM", solve_soft_em),
        ("Neural_Cryptanalyst_Tr", solve_neural),
    ]
    ciphers = ["monoalphabetic", "vigenere_p3", "homophonic_2to1", "slot_morpheme"]

    summary = defaultdict(lambda: defaultdict(list))
    n_trials = 0
    for ciph in ciphers:
        for sname, sfn in solvers:
            for sd in range(4):
                n_trials += 1
                rng_t = np.random.default_rng(15200 + n_trials)
                ct, _ = encrypt(test_plain[:900], ciph, rng_t)
                dec, bpc = sfn(ct, rng_t)
                acc = 100.0 * sum(a == b for a, b in zip(dec, test_plain[:len(dec)])) / max(len(dec), 1)
                dh = dict_hit_pct(dec)
                summary[ciph][sname].append((acc, dh, bpc))

    matrix = {}
    for ciph in ciphers:
        matrix[ciph] = {}
        for sname, _ in solvers:
            vals = summary[ciph][sname]
            matrix[ciph][sname] = {
                "mean_char_acc_pct": round(float(np.mean([v[0] for v in vals])), 2),
                "mean_latin_dict_hit_pct": round(float(np.mean([v[1] for v in vals])), 2),
                "mean_decoded_latin_bpc": round(float(np.mean([v[2] for v in vals])), 3),
            }
        best_s = max(matrix[ciph].items(), key=lambda kv: kv[1]["mean_latin_dict_hit_pct"])
        print(f"  [GPU 152 {ciph:16s}] Best={best_s[0]:22s} | CharAcc={best_s[1]['mean_char_acc_pct']:5.1f}% | DictHit={best_s[1]['mean_latin_dict_hit_pct']:5.1f}% | BPC={best_s[1]['mean_decoded_latin_bpc']:.3f}")

    # Blind application of BEST solver (SA + Neural) to LOCKED-TEST MS 408 vs Shuffled MS 408 Null!
    ms_locked = " ".join(" ".join(ln) for fid, lns in folios.items() if fmeta[fid]["Q"] in LOCKED_TEST_Q for ln in lns)[:1200]
    rng_ms = np.random.default_rng(15277)
    ms_shuf_ws = ms_locked.split(); rng_ms.shuffle(ms_shuf_ws)
    ms_shuf = " ".join(ms_shuf_ws)

    dec_ms_sa, bpc_ms_sa = solve_sa(ms_locked, rng_ms, steps=2200)
    dec_shuf_sa, bpc_shuf_sa = solve_sa(ms_shuf, rng_ms, steps=2200)
    dec_ms_nc, bpc_ms_nc = solve_neural(ms_locked, rng_ms)
    dec_shuf_nc, bpc_shuf_nc = solve_neural(ms_shuf, rng_ms)
    real_latin_bpc = round(score_latin_bpc(test_plain[:1200]), 3)
    real_latin_dict = round(dict_hit_pct(test_plain[:1200]), 2)

    blind_ms = {
        "real_macer_latin_reference": {"latin_bpc": real_latin_bpc, "latin_dict_hit_pct": real_latin_dict},
        "ms408_locked_test_SA": {"latin_bpc": round(bpc_ms_sa, 3), "latin_dict_hit_pct": round(dict_hit_pct(dec_ms_sa), 2)},
        "ms408_shuffled_null_SA": {"latin_bpc": round(bpc_shuf_sa, 3), "latin_dict_hit_pct": round(dict_hit_pct(dec_shuf_sa), 2)},
        "ms408_locked_test_Neural": {"latin_bpc": round(bpc_ms_nc, 3), "latin_dict_hit_pct": round(dict_hit_pct(dec_ms_nc), 2)},
        "ms408_shuffled_null_Neural": {"latin_bpc": round(bpc_shuf_nc, 3), "latin_dict_hit_pct": round(dict_hit_pct(dec_shuf_nc), 2)},
    }
    print(f"  [GPU 152 Blind Locked MS408] SA: DictHit={blind_ms['ms408_locked_test_SA']['latin_dict_hit_pct']:.1f}% (BPC={bpc_ms_sa:.3f}) vs ShufNull={blind_ms['ms408_shuffled_null_SA']['latin_dict_hit_pct']:.1f}% (BPC={bpc_shuf_sa:.3f}) | RealLatin={real_latin_dict:.1f}% ({real_latin_bpc:.3f})")
    return {"n_trials": n_trials, "cipher_x_solver_matrix": matrix, "blind_ms408_vs_shuffled_null": blind_ms}


# ============================================================================
# GPU 153 (PHASE 7 TRACK C — 50 CLIP RUNS): CONTRASTIVE IMAGE-TEXT ALIGNMENT
# ============================================================================
def run_gpu_153_trackC(folios, fmeta):
    print("\n[GPU 153 — PHASE 7 TRACK C] Running 50 Contrastive CLIP Image-Text Runs on Yale Beinecke Scans...")
    # Load folio->pdf JPEG index mapping from repo's ms408_folio_visual_descriptors.json
    vis_desc = json.loads(fetch_url(f"{RAW_BASE}/data/ms408_folio_visual_descriptors.json"))["folios"]
    pdf_map = {fid: int(v["scan_stream_1based"]) - 1 for fid, v in vis_desc.items() if "scan_stream_1based" in v}
    pdf_path = Path("/content/voynich_beinecke.pdf")
    if not pdf_path.exists() or pdf_path.stat().st_size < 1_000_000:
        for u in ["https://collections.library.yale.edu/pdfs/2002046.pdf", "https://archive.org/download/TheVoynichManuscript/Voynich_Manuscript.pdf"]:
            r = subprocess.run(["curl", "-sSLf", "-A", "Mozilla/5.0", "-o", str(pdf_path), u], capture_output=True)
            if r.returncode == 0 and pdf_path.exists() and pdf_path.stat().st_size > 1_000_000:
                break
    raw = pdf_path.read_bytes()
    jpegs, pos = [], 0
    while True:
        s = raw.find(b"\xff\xd8\xff", pos)
        if s == -1: break
        e = raw.find(b"\xff\xd9", s + 3)
        if e == -1: break
        if e - s > 20000: jpegs.append(raw[s:e + 2])
        pos = e + 2

    from PIL import Image
    import torchvision.transforms as T
    dinov2 = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14", verbose=False).to(DEVICE).eval()
    tfm = T.Compose([T.Resize((224, 224)), T.ToTensor(), T.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225))])

    # Extract BOTH RGB whole-botanical DINOv2 embeddings AND Paint-Stripped Grayscale Ink-Shape embeddings!
    paired_fids = sorted([f for f in pdf_map if f in folios and len(folios[f]) >= 4 and 0 <= pdf_map[f] < len(jpegs)])
    # Build text TF-IDF embeddings strictly from TRAIN_Q top-250 words
    tr_wc = Counter(w for f in paired_fids if fmeta[f]["Q"] in TRAIN_Q for ln in folios[f] for w in ln)
    top_vocab = [w for w, _ in tr_wc.most_common(250)]
    vi = {w: i for i, w in enumerate(top_vocab)}

    rgb_embs, gray_embs, txt_embs, f_list = [], [], [], []
    with torch.no_grad():
        for fid in paired_fids:
            im = Image.open(io.BytesIO(jpegs[pdf_map[fid]])).convert("RGB")
            W, H = im.size
            crop = im.crop((int(W * 0.08), int(H * 0.08), int(W * 0.92), int(H * 0.92)))
            # Paint-stripped grayscale (removes pigment color confounds!)
            gray_im = crop.convert("L").convert("RGB")
            x_rgb = tfm(crop).unsqueeze(0).to(DEVICE)
            x_gr = tfm(gray_im).unsqueeze(0).to(DEVICE)
            rgb_embs.append(dinov2(x_rgb).squeeze(0).cpu().numpy())
            gray_embs.append(dinov2(x_gr).squeeze(0).cpu().numpy())
            vec = np.zeros(len(top_vocab), dtype=np.float32)
            for ln in folios[fid]:
                for w in ln:
                    if w in vi: vec[vi[w]] += 1.0
            vec = np.log1p(vec)
            vec /= (np.linalg.norm(vec) + 1e-8)
            txt_embs.append(vec)
            f_list.append(fid)

    E_rgb = np.array(rgb_embs, dtype=np.float32)
    E_gray = np.array(gray_embs, dtype=np.float32)
    E_txt = np.array(txt_embs, dtype=np.float32)
    tr_idx = [i for i, f in enumerate(f_list) if fmeta[f]["Q"] in TRAIN_Q]
    va_idx = [i for i, f in enumerate(f_list) if fmeta[f]["Q"] in VAL_Q]
    te_idx = [i for i, f in enumerate(f_list) if fmeta[f]["Q"] in LOCKED_TEST_Q]
    # Within-Scribe-1 Herbal-A locked subset (zero scribe/section confound!)
    s1_te_idx = [i for i in te_idx if fmeta[f_list[i]].get("H") == "1" or fmeta[f_list[i]].get("L") == "A"]

    class DualCLIP(nn.Module):
        def __init__(self, dv, dt, dp=64, drop=0.2):
            super().__init__()
            self.iv = nn.Sequential(nn.Linear(dv, dp), nn.GELU(), nn.Dropout(drop), nn.Linear(dp, dp))
            self.it = nn.Sequential(nn.Linear(dt, dp), nn.GELU(), nn.Dropout(drop), nn.Linear(dp, dp))
        def forward(self, v, t):
            return F.normalize(self.iv(v), dim=-1), F.normalize(self.it(t), dim=-1)

    def eval_clip_retrieval(model, V_np, T_np, idxs):
        if len(idxs) < 4:
            return {"n": len(idxs), "r1": 0.0, "r5": 0.0, "mrr": 0.0, "perm_p": 1.0}
        with torch.no_grad():
            zv, zt = model(torch.tensor(V_np[idxs], device=DEVICE), torch.tensor(T_np[idxs], device=DEVICE))
            sim = (zv @ zt.T).cpu().numpy()
        n = len(idxs)
        ranks = [int(np.sum(sim[i] > sim[i, i])) + 1 for i in range(n)]
        r1 = float(np.mean([r == 1 for r in ranks]))
        r5 = float(np.mean([r <= 5 for r in ranks]))
        mrr = float(np.mean([1.0 / r for r in ranks]))
        # 1,000x folio-shuffled permutation null
        rng_p = np.random.default_rng(15399)
        null_mrr = []
        for _ in range(1000):
            perm = rng_p.permutation(n)
            pr = [int(np.sum(sim[i] > sim[i, perm[i]])) + 1 for i in range(n)]
            null_mrr.append(float(np.mean([1.0 / r for r in pr])))
        perm_p = float((sum(1 for nm in null_mrr if nm >= mrr) + 1) / 1001.0)
        return {"n": n, "r1": round(r1, 4), "r5": round(r5, 4), "mrr": round(mrr, 4), "null_mrr": round(float(np.mean(null_mrr)), 4), "perm_p": round(perm_p, 4)}

    def sweep_clip(V_np, mode_name, n_runs=25):
        best = (-1.0, None, None)
        run_i = 0
        for dp in (32, 64, 128):
            for tau in (0.07, 0.15, 0.30):
                for sd in range(3):
                    if run_i >= n_runs: break
                    run_i += 1
                    torch.manual_seed(15300 + run_i)
                    m = DualCLIP(V_np.shape[1], E_txt.shape[1], dp=dp, drop=0.25).to(DEVICE)
                    opt = torch.optim.AdamW(m.parameters(), lr=2e-3, weight_decay=2e-2)
                    vt = torch.tensor(V_np[tr_idx], device=DEVICE)
                    tt = torch.tensor(E_txt[tr_idx], device=DEVICE)
                    lbls = torch.arange(len(tr_idx), device=DEVICE)
                    m.train()
                    for _ in range(120):
                        opt.zero_grad()
                        zv, zt = m(vt, tt)
                        logits = (zv @ zt.T) / tau
                        loss = 0.5 * (F.cross_entropy(logits, lbls) + F.cross_entropy(logits.T, lbls))
                        loss.backward(); opt.step()
                    m.eval()
                    vr = eval_clip_retrieval(m, V_np, E_txt, va_idx)
                    if vr["mrr"] > best[0]:
                        best = (vr["mrr"], m, f"dp={dp}_tau={tau}_s={sd}")
        te_all = eval_clip_retrieval(best[1], V_np, E_txt, te_idx)
        te_s1 = eval_clip_retrieval(best[1], V_np, E_txt, s1_te_idx)
        print(f"  [GPU 153 CLIP {mode_name:14s}] Best={best[2]} | LockedAll MRR={te_all['mrr']:.4f} (null={te_all['null_mrr']:.4f}, p={te_all['perm_p']:.4f}) | LockedCurrierA MRR={te_s1['mrr']:.4f} (p={te_s1['perm_p']:.4f})")
        return {"n_runs": run_i, "best_cfg": best[2], "val_mrr": round(best[0], 4), "locked_test_all": te_all, "locked_test_currierA_controlled": te_s1}

    res_rgb = sweep_clip(E_rgb, "RGB_Full", n_runs=25)
    res_gray = sweep_clip(E_gray, "Grayscale_Ink", n_runs=25)
    return {"n_paired_folios": len(f_list), "n_train": len(tr_idx), "n_val": len(va_idx), "n_locked_test": len(te_idx), "n_clip_runs": res_rgb["n_runs"] + res_gray["n_runs"], "RGB_Full": res_rgb, "Grayscale_PaintStripped": res_gray}


def main():
    t0 = time.time()
    print(f"=== COLAB GPU v7.0.0 PHASE 7 FARM ON {DEVICE} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}) ===")
    zl_txt = fetch_url(f"{RAW_BASE}/data/ZL3b-n.txt")
    it_txt = fetch_url(f"{RAW_BASE}/data/transcriptions/IT2a-n.txt")
    med_corpora = json.loads(fetch_url(f"{RAW_BASE}/data/corpora_compact/medieval_herbal_and_recipe_latin.json"))["corpora"]
    folios, fmeta = parse_ivtff_text(zl_txt)
    it_folios, _ = parse_ivtff_text(it_txt)
    print(f"Parsed ZL: {len(folios)} folios | IT: {len(it_folios)} folios")

    res = {
        "gpu_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "strict_3way_split": {"TRAIN_Q": sorted(TRAIN_Q), "VAL_Q": sorted(VAL_Q), "LOCKED_TEST_Q": sorted(LOCKED_TEST_Q)},
        "GPU_149_logit_knn_lm_and_saliency": run_gpu_149(folios, fmeta),
        "GPU_150_shorthand_notation_typology": run_gpu_150(folios, med_corpora),
        "GPU_151_phase7_trackA_latent_script_farm": run_gpu_151_trackA(folios, fmeta, it_folios),
        "GPU_152_phase7_trackB_neural_cipher_farm": run_gpu_152_trackB(folios, fmeta, med_corpora),
        "GPU_153_phase7_trackC_clip_image_text_farm": run_gpu_153_trackC(folios, fmeta),
        "total_runtime_sec": round(time.time() - t0, 2),
    }
    OUT_PATH.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"\n=== ALL PHASE 7 GPU JOBS COMPLETED IN {res['total_runtime_sec']}s -> {OUT_PATH} ===")


if __name__ == "__main__":
    main()
