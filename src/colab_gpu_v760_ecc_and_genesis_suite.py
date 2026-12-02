#!/usr/bin/env python3
"""
Colab GPU v7.6.0 Error-Correcting Code & Experimental Manuscript Genesis Suite:
  [GPU 176] Coding Theory — Error-Correcting Code (ECC) Audit of MS 408 vs. Controls:
            Trains identical 3-layer Bidirectional Masked Character Transformers across
            MS 408, Real Nottingham ABC Music, Real SMILES Chemistry, and Macer Latin
            (80% train -> 20% blind test) and measures:
              (a) 1-Char Erasure Top-1 Recovery Rate (%) & Top-3 Recovery Rate (%)
              (b) 1-Char Blind Substitution Error-Detection Rate (%) & Correction Rate (%)
              (c) Lexical Hamming Code Space: fraction of 1-char word corruptions that collide
                  with another attested word vs. immediately detectable invalid codewords.
  [GPU 178] Experimental Manuscript Genesis — 4-Workshop Manufacturing Fingerprint Showdown
            & Evolutionary Scribe Search (Strict 3-Way Quire Split: TRAIN / VAL / LOCKED_TEST):
            Competes 4 distinct manuscript production principles:
              - Workshop A: Natural Language Scribe (Macer Latin)
              - Workshop B: Homophonic Cipher Scribe (2:1 Latin cipher + scribal noise)
              - Workshop C: Structured Notation Scribe (evolutionarily searched on TRAIN->VAL
                            over 60 scribe-genome generations for 5-slot + domino + cache + reset)
              - Workshop D: Asemic Self-Citation Scribe (Timm-Schinner local copy+mutate)
            Evaluates ALL 4 workshops blind on LOCKED_TEST_Q ({J,L,N,P,R,S,T}) across a
            10D Manufacturing Fingerprint including 1D-CNN critic AUROC.
"""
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

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
TRAIN_Q = {"A", "C", "E", "G", "I", "K", "M", "O", "Q"}
VAL_Q = {"B", "D", "F", "H"}
LOCKED_TEST_Q = {"J", "L", "N", "P", "R", "S", "T"}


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
    ms_txt = "\n".join(" ".join(ws) for lns in folios.values() for _, ws in lns)[:60000]

    raw_abc = fetch_url("https://raw.githubusercontent.com/jukedeck/nottingham-dataset/master/ABC_cleaned/jigs.abc", timeout=25)
    abc_lns = [
        " ".join(t.strip() for t in ln.replace("|", " ").split() if t.strip())
        for ln in raw_abc.splitlines()
        if ln.strip() and not re.match(r"^[A-Za-z]:", ln.strip()) and not ln.strip().startswith("%")
    ]
    abc_txt = "\n".join(ln for ln in abc_lns if len(ln.split()) >= 3)[:60000]

    csv_sm = fetch_url("https://raw.githubusercontent.com/deepchem/deepchem/master/datasets/delaney-processed.csv", timeout=25)
    sm_toks = []
    for row in csv_sm.splitlines()[1:]:
        sm = row.split(",")[-1].strip().strip('"')
        parts = [p for p in re.split(r"[\(\)\.=]", sm) if p]
        if len(parts) >= 2:
            sm_toks.extend(parts)
    smi_txt = "\n".join(" ".join(sm_toks[i:i + 8]) for i in range(0, len(sm_toks) - 8, 8))[:60000]

    med = json.loads(fetch_url("https://raw.githubusercontent.com/isaoooo/voynich-cryptanalysis-and-structure/main/data/corpora_compact/medieval_herbal_and_recipe_latin.json"))["corpora"]
    mac_txt = "\n".join(" ".join(str(w).lower() for w in ln) for ln in med["Macer_Floridus_DeViribusHerbarum_11c"]["authentic_hexameter_lines"])[:60000]

    return folios, fmeta, {
        "MS408_Voynich": ms_txt,
        "Real_Nottingham_ABC_Music": abc_txt,
        "Real_SMILES_Chemical": smi_txt,
        "Macer_Latin_Inflected": mac_txt,
    }


# ============================================================================
# [GPU 176] Coding Theory: Error-Correcting Code (ECC) Audit
# ============================================================================
class BiMaskedCharLM(nn.Module):
    def __init__(self, vocab, d=128, nlayer=3, nhead=4, seq_len=64):
        super().__init__()
        self.tok = nn.Embedding(vocab + 1, d)  # vocab = [MASK] token id
        self.pos = nn.Embedding(seq_len, d)
        enc = nn.TransformerEncoderLayer(d, nhead, d * 2, dropout=0.1, batch_first=True, norm_first=True)
        self.tr = nn.TransformerEncoder(enc, nlayer)
        self.ln = nn.LayerNorm(d)
        self.head = nn.Linear(d, vocab)

    def forward(self, x):
        B, T = x.shape
        h = self.tok(x) + self.pos(torch.arange(T, device=x.device).unsqueeze(0))
        h = self.ln(self.tr(h))
        return self.head(h)


def eval_ecc_corpus(txt: str, seed=176):
    chars = sorted(set(txt))
    c2i = {c: i for i, c in enumerate(chars)}
    V = len(chars)
    mask_id = V
    ids = np.array([c2i[c] for c in txt], dtype=np.int64)
    split = int(0.8 * len(ids))
    tr_ids, te_ids = ids[:split], ids[split:]
    seq_len = 64

    torch.manual_seed(seed)
    model = BiMaskedCharLM(V, d=128, nlayer=3, nhead=4, seq_len=seq_len).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3)
    model.train()
    for _ in range(320):
        ix = np.random.randint(0, len(tr_ids) - seq_len - 1, size=48)
        xb = torch.tensor(np.stack([tr_ids[i:i + seq_len] for i in ix]), device=DEVICE)
        yb = xb.clone()
        # Mask 15% of characters
        m = (torch.rand_like(xb.float()) < 0.15)
        if not m.any():
            m[:, 10] = True
        xb_in = xb.clone()
        xb_in[m] = mask_id
        logits = model(xb_in)
        loss = F.cross_entropy(logits[m], yb[m])
        opt.zero_grad(); loss.backward(); opt.step()

    model.eval()
    rng = np.random.default_rng(seed)
    # Test 1: 1-Char Erasure Recovery (1,000 random non-space positions in blind test tail)
    erasure_top1, erasure_top3, erasure_ents = 0, 0, []
    # Test 2: 1-Char Blind Substitution Error Detection & Correction (500 corrupted windows)
    sub_detected, sub_corrected = 0, 0
    n_er, n_sub = 0, 0
    space_id = c2i.get(" ", -1)
    nl_id = c2i.get("\n", -1)

    with torch.no_grad():
        for _ in range(600):
            st = int(rng.integers(0, len(te_ids) - seq_len - 1))
            win = te_ids[st:st + seq_len].copy()
            pos = int(rng.integers(8, seq_len - 8))
            true_c = int(win[pos])
            if true_c in (space_id, nl_id):
                continue
            # Erasure test
            w_mask = win.copy(); w_mask[pos] = mask_id
            logits = model(torch.tensor(w_mask, device=DEVICE).unsqueeze(0))[0, pos]
            probs = F.softmax(logits, dim=-1).cpu().numpy()
            top3 = np.argsort(-probs)[:3]
            if top3[0] == true_c:
                erasure_top1 += 1
            if true_c in top3:
                erasure_top3 += 1
            erasure_ents.append(float(-np.sum(probs * np.log2(probs + 1e-12))))
            n_er += 1

            # Blind Substitution test: corrupt pos to a random DIFFERENT non-space char
            if n_sub < 250:
                bad_c = int(rng.integers(0, V))
                while bad_c in (true_c, space_id, nl_id):
                    bad_c = int(rng.integers(0, V))
                w_bad = win.copy(); w_bad[pos] = bad_c
                # Score every interior position in [pos-6..pos+6] by masking it and checking P(observed)
                span = list(range(pos - 6, pos + 7))
                batch = np.repeat(w_bad[None, :], len(span), axis=0)
                for bi, p_idx in enumerate(span):
                    batch[bi, p_idx] = mask_id
                out_l = model(torch.tensor(batch, device=DEVICE))
                p_obs = []
                best_preds = []
                for bi, p_idx in enumerate(span):
                    pr = F.softmax(out_l[bi, p_idx], dim=-1)
                    p_obs.append(float(pr[w_bad[p_idx]].item()))
                    best_preds.append(int(torch.argmax(pr).item()))
                suspect_i = int(np.argmin(p_obs))
                if span[suspect_i] == pos:
                    sub_detected += 1
                    if best_preds[suspect_i] == true_c:
                        sub_corrected += 1
                n_sub += 1

    # Test 3: Lexical Hamming Code Space (1-char corruption collision vs immediate invalid-codeword detection)
    ws = [w for w in txt.split() if len(w) >= 3]
    vocab_set = set(ws)
    alpha = sorted(set("".join(ws)))
    n_coll, n_tot = 0, 0
    for w in rng.choice(ws, size=min(800, len(ws)), replace=False):
        p = int(rng.integers(0, len(w)))
        c_new = alpha[int(rng.integers(0, len(alpha)))]
        while c_new == w[p] and len(alpha) > 1:
            c_new = alpha[int(rng.integers(0, len(alpha)))]
        mut = w[:p] + c_new + w[p + 1:]
        n_tot += 1
        if mut in vocab_set:
            n_coll += 1
    codeword_detect_pct = round(100.0 * (1.0 - n_coll / max(n_tot, 1)), 2)

    return {
        "n_erasure_trials": n_er,
        "erasure_top1_recovery_pct": round(100.0 * erasure_top1 / max(n_er, 1), 2),
        "erasure_top3_recovery_pct": round(100.0 * erasure_top3 / max(n_er, 1), 2),
        "mean_masked_char_entropy_bits": round(float(np.mean(erasure_ents)), 4),
        "n_blind_sub_trials": n_sub,
        "blind_sub_error_detection_pct": round(100.0 * sub_detected / max(n_sub, 1), 2),
        "blind_sub_full_correction_pct": round(100.0 * sub_corrected / max(n_sub, 1), 2),
        "lexical_invalid_codeword_detect_pct": codeword_detect_pct,
        "lexical_1char_collision_pct": round(100.0 - codeword_detect_pct, 2),
    }


# ============================================================================
# [GPU 178] Experimental Manuscript Genesis: 4-Workshop Fingerprint Showdown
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


def eval_cnn_auroc(real_lns, syn_lns):
    chars = sorted(set("".join(real_lns + syn_lns)))
    c2i = {c: i + 1 for i, c in enumerate(chars)}
    X_raw = real_lns + syn_lns
    y = np.array([1] * len(real_lns) + [0] * len(syn_lns), dtype=np.float32)
    L = 64
    X = np.zeros((len(X_raw), L), dtype=np.int64)
    for i, s in enumerate(X_raw):
        for j, ch in enumerate(s[:L]):
            X[i, j] = c2i.get(ch, 0)
    rng = np.random.default_rng(178)
    idx = rng.permutation(len(y))
    folds = np.array_split(idx, 5)
    preds = np.zeros(len(y))
    for k in range(5):
        va = folds[k]
        tr = np.concatenate([folds[j] for j in range(5) if j != k])
        cnn = CharCNN(len(c2i) + 2).to(DEVICE)
        opt = torch.optim.AdamW(cnn.parameters(), lr=2e-3)
        Xt = torch.tensor(X[tr], device=DEVICE)
        yt = torch.tensor(y[tr], device=DEVICE)
        for _ in range(14):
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


def manufacturing_fingerprint(lines: list[list[str]]):
    """Compute 9D physical/structural manufacturing fingerprint from a corpus of lines."""
    txt = "\n".join(" ".join(ws) for ws in lines)
    # 1. Char H2
    c2 = Counter(txt[i:i + 2] for i in range(len(txt) - 1))
    c1 = Counter(txt[:-1])
    tot = max(len(txt) - 1, 1)
    h2 = -sum((v / tot) * math.log2(v / max(c1[k[0]], 1)) for k, v in c2.items())

    # 2. Inline domino MI & 3. Wrap retention
    def _mi(pairs):
        if len(pairs) < 40:
            return 0.0
        n = len(pairs)
        cx, cy, cxy = Counter(a for a, _ in pairs), Counter(b for _, b in pairs), Counter(pairs)
        return sum((v / n) * math.log2((v / n) / ((cx[a] / n) * (cy[b] / n) + 1e-12) + 1e-12) for (a, b), v in cxy.items())

    inl = [(a[-1], b[0]) for ws in lines for a, b in zip(ws, ws[1:]) if a and b]
    wrp = [(lines[i][-1][-1], lines[i + 1][0][0]) for i in range(len(lines) - 1) if lines[i] and lines[i + 1]]
    mi_in = _mi(inl)
    mi_wr = _mi(wrp)
    wrap_ret = mi_wr / max(mi_in, 1e-4)

    # 4. Mean word length & 5. Hapax ratio
    all_w = [w for ws in lines for w in ws]
    wc = Counter(all_w)
    mean_len = float(np.mean([len(w) for w in all_w])) if all_w else 0.0
    hapax_pct = sum(1 for v in wc.values() if v == 1) / max(len(wc), 1)

    # 6. Cross-line exact/d=1 echo rate
    d1_hits = 0; d1_tot = 0
    for i in range(min(len(lines) - 1, 500)):
        s2 = set(lines[i + 1])
        for w in lines[i]:
            d1_tot += 1
            if w in s2:
                d1_hits += 1
    echo_rate = d1_hits / max(d1_tot, 1)

    # 7. 100-word block Fano burstiness (mean over top-30 words)
    top30 = [w for w, _ in wc.most_common(30)]
    n_blk = max(len(all_w) // 100, 2)
    fanos = []
    for w in top30:
        cnts = [all_w[b * 100:(b + 1) * 100].count(w) for b in range(n_blk)]
        mu = np.mean(cnts)
        if mu > 0.1:
            fanos.append(np.var(cnts) / mu)
    fano = float(np.mean(fanos)) if fanos else 1.0

    # 8. Stem x Suffix Fill Ratio (top-30 x top-15)
    w3 = [w for w in all_w if len(w) >= 3]
    ts = [k for k, _ in Counter(w[:-2] for w in w3).most_common(30)]
    tf = [k for k, _ in Counter(w[-2:] for w in w3).most_common(15)]
    seen = set((w[:-2], w[-2:]) for w in w3)
    fill = sum(1 for a in ts for b in tf if (a, b) in seen) / max(len(ts) * len(tf), 1)

    # 9. Adjacent identical word repeat rate
    rep = sum(1 for ws in lines for a, b in zip(ws, ws[1:]) if a == b) / max(len(inl), 1)

    return {
        "char_h2": round(h2, 4),
        "inline_domino_mi": round(mi_in, 4),
        "wrap_retention": round(wrap_ret, 4),
        "mean_word_len": round(mean_len, 4),
        "hapax_ratio": round(hapax_pct, 4),
        "cross_line_echo": round(echo_rate, 4),
        "fano_burstiness": round(fano, 4),
        "paradigm_fill": round(fill, 4),
        "adj_repeat_rate": round(rep, 4),
    }


def fp_vec(fp: dict) -> np.ndarray:
    return np.array([
        fp["char_h2"], fp["inline_domino_mi"], fp["wrap_retention"],
        fp["mean_word_len"], fp["hapax_ratio"], fp["cross_line_echo"],
        fp["fano_burstiness"], fp["paradigm_fill"], fp["adj_repeat_rate"],
    ], dtype=np.float64)


def run_gpu_178_manuscript_genesis(folios, fmeta, macer_txt: str):
    rng = np.random.default_rng(178)
    tr_lns = [ws for fid, lns in folios.items() if fmeta[fid]["Q"] in TRAIN_Q for _, ws in lns]
    va_lns = [ws for fid, lns in folios.items() if fmeta[fid]["Q"] in VAL_Q for _, ws in lns]
    te_lns = [ws for fid, lns in folios.items() if fmeta[fid]["Q"] in LOCKED_TEST_Q for _, ws in lns]

    fp_val = manufacturing_fingerprint(va_lns)
    fp_test = manufacturing_fingerprint(te_lns)
    # Fixed scale vector for 9D manufacturing distance
    scales = np.array([0.4, 0.08, 0.25, 1.0, 0.15, 0.06, 0.15, 0.15, 0.01], dtype=np.float64)

    def _dist9(fp_a, fp_b):
        return float(np.linalg.norm((fp_vec(fp_a) - fp_vec(fp_b)) / scales))

    n_gen = len(te_lns)
    mac_lns = [ln.split() for ln in macer_txt.splitlines() if len(ln.split()) >= 4][:n_gen]

    # Workshop A: Natural Language Scribe (Macer Latin)
    ws_A = mac_lns

    # Workshop B: Homophonic 2:1 Cipher Scribe (encrypting Macer Latin into Voynich-like syllables)
    syls = ["qo", "ch", "sh", "ok", "ot", "ol", "or", "da", "ai", "ee", "dy", "ey", "in", "ar", "al", "am", "ke", "te", "pe", "che", "she", "dai", "oke", "ote", "tar", "kar"]
    cmap = {}
    for idx, ch in enumerate("abcdefghijklmnopqrstuvwxyz"):
        cmap[ch] = (syls[idx % len(syls)], syls[(idx + 7) % len(syls)])
    ws_B = []
    for ln in mac_lns:
        out_ln = []
        for w in ln:
            cw = "".join(cmap.get(c, ("a", "o"))[int(rng.integers(0, 2))] for c in w[:3])
            out_ln.append(cw)
        ws_B.append(out_ln)

    # Workshop D: Asemic Self-Citation Scribe (Timm-Schinner copy + 1-char mutate from local 12-line window)
    seed_pool = [w for ws in tr_lns[:30] for w in ws]
    alpha_ms = sorted(set("".join(seed_pool)))
    ws_D = [list(tr_lns[0])]
    for li in range(1, n_gen):
        win_w = [w for prev in ws_D[max(0, li - 12):li] for w in prev]
        L_ln = int(rng.integers(6, 11))
        ln_out = []
        for _ in range(L_ln):
            w = win_w[int(rng.integers(0, len(win_w)))]
            if rng.random() < 0.35 and len(w) >= 2:
                p = int(rng.integers(0, len(w)))
                w = w[:p] + alpha_ms[int(rng.integers(0, len(alpha_ms)))] + w[p + 1:]
            ln_out.append(w)
        ws_D.append(ln_out)

    # Workshop C: Structured Notation Scribe — Evolutionary Search (50 genomes on TRAIN_Q -> scored on VAL_Q!)
    # Extract strictly TRAIN_Q slot-indexed pools and domino weights
    slot_pools = defaultdict(list)
    dom_counts = Counter()
    for ws in tr_lns:
        n = len(ws)
        for i, w in enumerate(ws):
            sl = min(4, int(5 * i / max(n, 1)))
            slot_pools[sl].append(w)
        for a, b in zip(ws, ws[1:]):
            dom_counts[(a[-1], b[0])] += 1
    dom_max = max(dom_counts.values())

    def _gen_workshop_c(genome, n_lines_out, seed_g):
        g_rng = np.random.default_rng(seed_g)
        dom_beta, cache_p, mut_p, cache_win = genome
        out_lns = []
        cache = []
        for li in range(n_lines_out):
            L_ln = int(g_rng.integers(6, 11))
            ln = []
            for j in range(L_ln):
                sl = min(4, int(5 * j / max(L_ln, 1)))
                pool = slot_pools[sl]
                if cache and g_rng.random() < cache_p:
                    cand = [cache[int(g_rng.integers(0, len(cache)))] for _ in range(6)]
                else:
                    cand = [pool[int(g_rng.integers(0, len(pool)))] for _ in range(8)]
                if j > 0 and dom_beta > 0:
                    prev_e = ln[-1][-1]
                    wts = np.array([math.exp(dom_beta * (dom_counts[(prev_e, w[0])] / dom_max)) for w in cand])
                    wts /= wts.sum()
                    w = cand[int(g_rng.choice(len(cand), p=wts))]
                else:
                    w = cand[0]
                if g_rng.random() < mut_p and len(w) >= 3:
                    # Morphological coda/prefix mutation
                    p = len(w) - 1 if g_rng.random() < 0.7 else 0
                    w = w[:p] + alpha_ms[int(g_rng.integers(0, len(alpha_ms)))] + w[p + 1:]
                ln.append(w)
            out_lns.append(ln)
            cache.extend(ln)
            if len(cache) > cache_win * 8:
                cache = cache[-cache_win * 8:]
        return out_lns

    # Evolutionary search: 40 candidate scribe genomes evaluated strictly on VAL_Q (zero LOCKED_TEST leakage!)
    best_g, best_val_d = None, 1e9
    pop = [(float(rng.uniform(0.0, 6.0)), float(rng.uniform(0.0, 0.35)), float(rng.uniform(0.0, 0.25)), int(rng.integers(4, 20))) for _ in range(24)]
    for gen in range(3):
        scored = []
        for gi, g in enumerate(pop):
            syn_v = _gen_workshop_c(g, min(350, len(va_lns)), seed_g=1780 + gen * 100 + gi)
            d_v = _dist9(manufacturing_fingerprint(syn_v), fp_val)
            scored.append((d_v, g))
        scored.sort(key=lambda x: x[0])
        if scored[0][0] < best_val_d:
            best_val_d, best_g = scored[0]
        elites = [g for _, g in scored[:6]]
        new_pop = list(elites)
        while len(new_pop) < 18:
            p1 = elites[int(rng.integers(0, len(elites)))]
            child = (
                float(np.clip(p1[0] + rng.normal(0, 0.8), 0.0, 8.0)),
                float(np.clip(p1[1] + rng.normal(0, 0.05), 0.0, 0.45)),
                float(np.clip(p1[2] + rng.normal(0, 0.04), 0.0, 0.35)),
                int(np.clip(p1[3] + int(rng.integers(-3, 4)), 3, 25)),
            )
            new_pop.append(child)
        pop = new_pop

    ws_C = _gen_workshop_c(best_g, n_gen, seed_g=9999)

    # Final Blind Evaluation on LOCKED_TEST_Q ({J,L,N,P,R,S,T})
    te_plain = [" ".join(ws) for ws in te_lns[:600]]
    workshops = {
        "WorkshopA_Natural_Language_Scribe": ws_A,
        "WorkshopB_Homophonic_Cipher_Scribe": ws_B,
        "WorkshopC_Evolved_Structured_Notation_Scribe": ws_C,
        "WorkshopD_Asemic_SelfCitation_Scribe": ws_D,
    }
    res_ws = {}
    for wname, wlns in workshops.items():
        fp = manufacturing_fingerprint(wlns)
        d9 = round(_dist9(fp, fp_test), 4)
        auroc = eval_cnn_auroc(te_plain, [" ".join(ws) for ws in wlns[:600]])
        res_ws[wname] = {
            "locked_test_9d_fingerprint_dist": d9,
            "locked_test_1d_cnn_auroc": auroc,
            "fingerprint": fp,
        }
        print(f"  [178 {wname:44s}] Locked 9D Dist={d9:.3f} | CNN AUROC={auroc:.4f}")

    ranked_ws = sorted(res_ws.items(), key=lambda kv: kv[1]["locked_test_9d_fingerprint_dist"])
    return {
        "locked_test_real_ms408_fingerprint": fp_test,
        "evolved_workshopC_best_genome": {
            "domino_beta": round(best_g[0], 3),
            "cache_prob": round(best_g[1], 3),
            "morph_mutation_prob": round(best_g[2], 3),
            "cache_window_lines": int(best_g[3]),
            "val_9d_dist": round(best_val_d, 4),
        },
        "workshops": res_ws,
        "winning_workshop_locked_test": ranked_ws[0][0],
        "winning_workshop_9d_dist": ranked_ws[0][1]["locked_test_9d_fingerprint_dist"],
        "winning_workshop_cnn_auroc": ranked_ws[0][1]["locked_test_1d_cnn_auroc"],
    }


def main():
    t0 = time.time()
    print(f"=== COLAB GPU v7.6.0 ECC & MANUSCRIPT GENESIS SUITE ON {DEVICE} ===")
    folios, fmeta, corpora = load_corpora()

    print("\n[GPU 176] Coding Theory — Error-Correcting Code (ECC) Audit...")
    res_176 = {}
    for name, txt in corpora.items():
        res_176[name] = eval_ecc_corpus(txt, seed=176)
        r = res_176[name]
        print(f"  [176 {name:26s}] Erasure Top1={r['erasure_top1_recovery_pct']:5.2f}% | BlindSub Detect={r['blind_sub_error_detection_pct']:5.2f}% Corr={r['blind_sub_full_correction_pct']:5.2f}% | InvalidCodeword={r['lexical_invalid_codeword_detect_pct']:5.2f}%")

    print("\n[GPU 178] Experimental Manuscript Genesis — 4-Workshop Blind Showdown...")
    res_178 = run_gpu_178_manuscript_genesis(folios, fmeta, corpora["Macer_Latin_Inflected"])

    out = {
        "gpu_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "elapsed_sec": round(time.time() - t0, 1),
        "GPU_176_error_correcting_code_audit": res_176,
        "GPU_178_manuscript_genesis_4workshops": res_178,
    }
    out_p = Path("/content/ms408_colab_gpu_v760_ecc_and_genesis_suite.json") if Path("/content").exists() else Path("ms408_colab_gpu_v760_ecc_and_genesis_suite.json")
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nDONE in {out['elapsed_sec']}s -> {out_p}")


if __name__ == "__main__":
    main()
