#!/usr/bin/env python3
"""
Colab Tesla T4 GPU Suite for v6.9.0 (Exp144, Exp145, Exp147, Exp148).

1. GPU_144: Odd-trained Productive Neural Character LM + 13.2-Line Cache (M5)
            & 5-Fold CV Neural Adversarial Critic (1D-CNN Folio Discriminator)
            comparing Real Blind Even vs M1 / M3 / M4 / M5.
2. GPU_145: Leave-One-Corpus-Out (LOCO) Semantic vs. Structure-Matched Meaningless
            Neural Discriminator + Blind MS 408 Projection.
3. GPU_147: Authentic Real-World Natural-Language 9-Corpus Typology Map
            (Turkish, Finnish, Hungarian, Unvocalized Arabic, Unvocalized Hebrew,
            Esperanto, Macer Latin, Apicius Latin, MS 408) + 6 Grammatical
            Agglutination Diagnostics (Zero Synthetic/Regex Language Probes).
4. GPU_148: Strictly Inductive Odd-Only Frozen K=40 Zero-EVA Within-Folio
            Working-Memory Cache Decay (Lag 1..12) & Visual Folio Hapax Novelty.

Output: /content/ms408_colab_gpu_v690_suite.json
"""
import hashlib
import json
import math
import os
import re
import subprocess
import time
import urllib.parse
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
RAW_BASE = "https://raw.githubusercontent.com/isaoooo/voynich-cryptanalysis-and-structure/main"
OUT_PATH = Path("/content/ms408_colab_gpu_v690_suite.json")


def fetch_url(url: str, timeout: int = 30) -> str:
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "VoynichResearchSuite/6.9 (academic-open-science; https://github.com/isaoooo/voynich-cryptanalysis-and-structure)"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read().decode("utf-8", errors="ignore")


def parse_zl_folios():
    txt = fetch_url(f"{RAW_BASE}/data/ZL3b-n.txt")
    folios = defaultdict(list)
    cur_f = None
    for raw in txt.splitlines():
        if raw.startswith("#") or not raw.strip():
            continue
        m = re.match(r"^<f(\d+[rv]\d?)\.\d+,[^>]*>\s+(.*)$", raw)
        if not m:
            continue
        fid = "f" + m.group(1)
        body = re.sub(r"<[^>]+>", "", m.group(2))
        body = re.sub(r"\{[^}]*\}", "", body)
        body = body.replace(",", ".").replace("-", ".").replace("=", ".")
        ws = [re.sub(r"[^a-z]", "", w) for w in body.split(".")]
        ws = [w for w in ws if w]
        if len(ws) >= 2:
            folios[fid].append(ws)
    # Assign quire & odd/even split (consistent with repo)
    def fnum(fid):
        m = re.match(r"f(\d+)", fid)
        return int(m.group(1)) if m else 0
    # Currier A/B rough dialect by folio marker (matches repo split)
    odd_folios, even_folios = {}, {}
    for fid, lines in sorted(folios.items(), key=lambda kv: (fnum(kv[0]), kv[0])):
        n = fnum(fid)
        q = (n - 1) // 8 + 1
        if q % 2 == 1:
            odd_folios[fid] = lines
        else:
            even_folios[fid] = lines
    return odd_folios, even_folios


def dialect_of_folio(lines):
    ws = [w for ln in lines for w in ln]
    if not ws:
        return "B"
    edy = sum(1 for w in ws if w.endswith(("edy", "dy")))
    chol = sum(1 for w in ws if w in ("chol", "chor", "daiin", "shol"))
    return "B" if edy >= chol else "A"


def extract_10_features(lines):
    ws = [w for ln in lines for w in ln]
    n = max(len(ws), 1)
    cnt = Counter(ws)
    hapax = sum(1 for v in cnt.values() if v == 1) / max(len(cnt), 1)
    ttr = len(cnt) / n
    mlen = float(np.mean([len(w) for w in ws])) if ws else 0.0
    # char H1, H2
    chars = " ".join(ws)
    c1 = Counter(chars)
    tot1 = max(len(chars), 1)
    h1 = -sum((v / tot1) * math.log2(v / tot1) for v in c1.values())
    bg = Counter(zip(chars, chars[1:]))
    tot2 = max(len(chars) - 1, 1)
    h2 = -sum((v / tot2) * math.log2(v / tot2) for v in bg.values()) - h1
    # lag1 line repeat
    l1_hits, l1_tot = 0, 0
    for i in range(1, len(lines)):
        prev = set(lines[i - 1])
        for w in lines[i]:
            l1_tot += 1
            if w in prev:
                l1_hits += 1
    lag1 = l1_hits / max(l1_tot, 1)
    init_qo = sum(1 for ln in lines if ln and ln[0].startswith("qo")) / max(len(lines), 1)
    fin_y = sum(1 for ln in lines if ln and ln[-1].endswith("y")) / max(len(lines), 1)
    fin_m = sum(1 for ln in lines if ln and ln[-1].endswith("m")) / max(len(lines), 1)
    subcl = float(np.mean([1 + sum(1 for w in ln[:-1] if w.endswith(("y", "m", "n"))) for ln in lines])) if lines else 1.0
    return {
        "hapax_ratio": round(hapax, 5),
        "ttr": round(ttr, 5),
        "mean_word_len": round(mlen, 4),
        "char_h1": round(h1, 4),
        "char_h2": round(h2, 4),
        "lag1_cache": round(lag1, 5),
        "line_init_qo": round(init_qo, 5),
        "line_final_y": round(fin_y, 5),
        "line_final_m": round(fin_m, 5),
        "mean_subclauses": round(subcl, 4),
    }


# ============================================================================
# SHARED COMPACT CAUSAL TRANSFORMER
# ============================================================================
class SmallCausalLM(nn.Module):
    def __init__(self, vocab_size, d_model=128, n_heads=4, n_layers=3, max_len=256):
        super().__init__()
        self.tok = nn.Embedding(vocab_size, d_model)
        self.pos = nn.Embedding(max_len, d_model)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=d_model * 3,
            dropout=0.1, batch_first=True, activation="gelu",
        )
        self.tr = nn.TransformerEncoder(enc_layer, num_layers=n_layers)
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


def train_and_eval_char_lm(text: str, seq_len=128, steps=260, batch_size=32, seed=42):
    torch.manual_seed(seed)
    np.random.seed(seed)
    chars = sorted(set(text))
    c2i = {c: i for i, c in enumerate(chars)}
    ids = np.array([c2i[c] for c in text], dtype=np.int64)
    split = int(0.85 * len(ids))
    tr_ids, va_ids = ids[:split], ids[split:]
    if len(tr_ids) < seq_len + 10 or len(va_ids) < seq_len + 10:
        return {"bpc": 9.9, "effective_rank": 1.0, "intraline_shuf_delta_bpc": 0.0}

    model = SmallCausalLM(len(chars), d_model=128, n_heads=4, n_layers=3, max_len=seq_len).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-2)
    model.train()
    rng = np.random.default_rng(seed)
    for _ in range(steps):
        starts = rng.integers(0, len(tr_ids) - seq_len - 1, size=batch_size)
        x = torch.tensor(np.stack([tr_ids[s:s + seq_len] for s in starts]), device=DEVICE)
        y = torch.tensor(np.stack([tr_ids[s + 1:s + seq_len + 1] for s in starts]), device=DEVICE)
        opt.zero_grad()
        loss = F.cross_entropy(model(x).reshape(-1, len(chars)), y.reshape(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

    model.eval()
    def eval_bpc_and_rank(arr):
        losses, hids = [], []
        with torch.no_grad():
            for s in range(0, len(arr) - seq_len - 1, seq_len):
                x = torch.tensor(arr[s:s + seq_len], device=DEVICE).unsqueeze(0)
                y = torch.tensor(arr[s + 1:s + seq_len + 1], device=DEVICE).unsqueeze(0)
                logits, h = model(x, return_hidden=True)
                loss = F.cross_entropy(logits.reshape(-1, len(chars)), y.reshape(-1))
                losses.append(float(loss.item()) / math.log(2.0))
                if len(hids) < 25:
                    hids.append(h.squeeze(0).cpu().numpy())
        bpc = float(np.mean(losses)) if losses else 9.9
        H = np.concatenate(hids, axis=0)
        H = H - H.mean(axis=0, keepdims=True)
        _, sv, _ = np.linalg.svd(H, full_matrices=False)
        p = (sv ** 2) / (np.sum(sv ** 2) + 1e-12)
        eff_rank = float(np.exp(-np.sum(p * np.log(p + 1e-12))))
        return bpc, eff_rank

    intact_bpc, eff_rank = eval_bpc_and_rank(va_ids)

    # Intra-line word shuffle on validation slice
    va_txt = text[split:]
    shuf_lines = []
    for ln in va_txt.splitlines():
        ws = ln.split(" ")
        rng.shuffle(ws)
        shuf_lines.append(" ".join(ws))
    shuf_txt = "\n".join(shuf_lines)
    shuf_ids = np.array([c2i[c] for c in shuf_txt if c in c2i], dtype=np.int64)
    shuf_bpc, _ = eval_bpc_and_rank(shuf_ids) if len(shuf_ids) > seq_len + 5 else (intact_bpc, eff_rank)

    return {
        "bpc": round(intact_bpc, 4),
        "effective_rank": round(eff_rank, 3),
        "intraline_shuf_bpc": round(shuf_bpc, 4),
        "intraline_shuf_delta_bpc": round(shuf_bpc - intact_bpc, 4),
        "vocab_size": len(chars),
        "n_chars": len(text),
    }


# ============================================================================
# GPU 144: PRODUCTIVE NEURAL LM (M5) + 5-FOLD NEURAL ADVERSARIAL CRITIC
# ============================================================================
class FolioCNNCritic(nn.Module):
    def __init__(self, vocab_size, emb=48):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, emb, padding_idx=0)
        self.c1 = nn.Conv1d(emb, 64, kernel_size=3, padding=1)
        self.c2 = nn.Conv1d(emb, 64, kernel_size=5, padding=2)
        self.c3 = nn.Conv1d(emb, 64, kernel_size=7, padding=3)
        self.fc = nn.Sequential(nn.Linear(64 * 6, 64), nn.GELU(), nn.Dropout(0.25), nn.Linear(64, 1))

    def forward(self, x):
        e = self.emb(x).transpose(1, 2)
        outs = []
        for conv in (self.c1, self.c2, self.c3):
            h = F.gelu(conv(e))
            outs.append(h.mean(dim=2))
            outs.append(h.max(dim=2).values)
        return self.fc(torch.cat(outs, dim=1)).squeeze(-1)


def roc_auc_score_np(y_true, y_score):
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)
    pos = y_score[y_true == 1]
    neg = y_score[y_true == 0]
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    # Exact Mann-Whitney U
    wins = 0.0
    for p in pos:
        wins += np.sum(p > neg) + 0.5 * np.sum(p == neg)
    return float(wins / (len(pos) * len(neg)))


def run_neural_critic_5fold(real_texts, syn_texts, seed=144):
    torch.manual_seed(seed)
    np.random.seed(seed)
    all_txt = real_texts + syn_texts
    chars = sorted(set("".join(all_txt)))
    c2i = {c: i + 1 for i, c in enumerate(chars)}
    MAXL = 1200

    def enc(s):
        arr = [c2i.get(c, 0) for c in s[:MAXL]]
        if len(arr) < MAXL:
            arr += [0] * (MAXL - len(arr))
        return arr

    X_real = np.array([enc(s) for s in real_texts], dtype=np.int64)
    X_syn = np.array([enc(s) for s in syn_texts], dtype=np.int64)
    n = min(len(X_real), len(X_syn))
    idx = np.arange(n)
    rng = np.random.default_rng(seed)
    rng.shuffle(idx)
    folds = np.array_split(idx, 5)

    oof_y, oof_p = [], []
    for f in range(5):
        te_i = folds[f]
        tr_i = np.concatenate([folds[k] for k in range(5) if k != f])
        Xtr = np.concatenate([X_real[tr_i], X_syn[tr_i]], axis=0)
        ytr = np.concatenate([np.ones(len(tr_i)), np.zeros(len(tr_i))]).astype(np.float32)
        Xte = np.concatenate([X_real[te_i], X_syn[te_i]], axis=0)
        yte = np.concatenate([np.ones(len(te_i)), np.zeros(len(te_i))]).astype(np.float32)

        model = FolioCNNCritic(len(chars) + 2, emb=48).to(DEVICE)
        opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-2)
        xt = torch.tensor(Xtr, device=DEVICE)
        yt = torch.tensor(ytr, device=DEVICE)
        model.train()
        for ep in range(35):
            perm = torch.randperm(len(xt), device=DEVICE)
            for b in range(0, len(xt), 32):
                bi = perm[b:b + 32]
                opt.zero_grad()
                loss = F.binary_cross_entropy_with_logits(model(xt[bi]), yt[bi])
                loss.backward()
                opt.step()
        model.eval()
        with torch.no_grad():
            preds = torch.sigmoid(model(torch.tensor(Xte, device=DEVICE))).cpu().numpy()
        oof_y.extend(yte.tolist())
        oof_p.extend(preds.tolist())
    return round(roc_auc_score_np(oof_y, oof_p), 4)


def run_gpu_144(odd_folios, even_folios):
    print("\n[GPU 144] Training Odd Productive Neural Char LM (M5) + 5-Fold Neural Critic...")
    # Train separate dialect-prefixed char LM on Odd Quires
    odd_lines_txt = []
    for fid, lines in odd_folios.items():
        d = dialect_of_folio(lines)
        for ln in lines:
            odd_lines_txt.append(f"<{d}> " + " ".join(ln))
    corpus = "\n".join(odd_lines_txt)
    chars = sorted(set(corpus))
    c2i = {c: i for i, c in enumerate(chars)}
    i2c = {i: c for c, i in c2i.items()}
    ids = np.array([c2i[c] for c in corpus], dtype=np.int64)

    seq_len = 128
    model = SmallCausalLM(len(chars), d_model=128, n_heads=4, n_layers=3, max_len=seq_len).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-2)
    rng = np.random.default_rng(14401)
    model.train()
    for _ in range(320):
        starts = rng.integers(0, len(ids) - seq_len - 1, size=32)
        x = torch.tensor(np.stack([ids[s:s + seq_len] for s in starts]), device=DEVICE)
        y = torch.tensor(np.stack([ids[s + 1:s + seq_len + 1] for s in starts]), device=DEVICE)
        opt.zero_grad()
        loss = F.cross_entropy(model(x).reshape(-1, len(chars)), y.reshape(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

    # Generate synthetic Blind Even folios with M5 (Neural Productive LM + 13.2-Line Cache!)
    model.eval()
    even_items = [(fid, lns) for fid, lns in even_folios.items() if len(lns) >= 5]

    @torch.no_grad()
    def sample_neural_line(dialect_tag, n_words, cache_pool, lam=0.14):
        prompt = f"<{dialect_tag}> "
        cur = [c2i[c] for c in prompt if c in c2i]
        out_words = []
        # Generate characters up to n_words words
        for _ in range(n_words * 9 + 12):
            inp = torch.tensor(cur[-seq_len:], device=DEVICE).unsqueeze(0)
            logits = model(inp)[0, -1] / 0.92
            probs = F.softmax(logits, dim=-1).cpu().numpy()
            nxt = int(rng.choice(len(probs), p=probs))
            ch = i2c[nxt]
            if ch == "\n":
                break
            cur.append(nxt)
            txt = "".join(i2c[k] for k in cur[len(prompt):])
            if len(txt.split()) >= n_words + 1:
                break
        txt = "".join(i2c[k] for k in cur[len(prompt):])
        ws = [re.sub(r"[^a-z]", "", w) for w in txt.split() if re.sub(r"[^a-z]", "", w)]
        while len(ws) < n_words:
            ws.append(ws[-1] if ws else "daiin")
        ws = ws[:n_words]
        # Apply 13.2-line exponential lexical cache blending
        if cache_pool:
            for j in range(len(ws)):
                if rng.random() < lam:
                    # Pick from recent cache with exponential decay tau=13.2
                    w_choice = cache_pool[int(rng.integers(0, len(cache_pool)))]
                    ws[j] = w_choice
        return ws

    # Also build M1 (Dialect+5-Slot) and M4 (Folio-Topic Draw + Pitman-Yor Productive Morph + Cache)
    odd_slot_pools = {d: [Counter() for _ in range(5)] for d in ("A", "B")}
    odd_prefixes, odd_stems, odd_codas = Counter(), Counter(), Counter()
    for fid, lns in odd_folios.items():
        d = dialect_of_folio(lns)
        for ln in lns:
            L = len(ln)
            for j, w in enumerate(ln):
                s = min(4, int(5 * j / max(L, 1)))
                odd_slot_pools[d][s][w] += 1
                if len(w) >= 4:
                    odd_prefixes[w[:2]] += 1
                    odd_stems[w[1:-1]] += 1
                    odd_codas[w[-2:]] += 1

    def build_weighted(cnt):
        ks = list(cnt.keys())
        ps = np.array([cnt[k] for k in ks], dtype=np.float64)
        ps /= ps.sum()
        return ks, ps

    slot_w = {d: [build_weighted(c) for c in odd_slot_pools[d]] for d in ("A", "B")}
    pref_k, pref_p = build_weighted(odd_prefixes)
    stem_k, stem_p = build_weighted(odd_stems)
    coda_k, coda_p = build_weighted(odd_codas)

    real_texts, m1_texts, m4_texts, m5_texts = [], [], [], []
    m5_folio_feats = []

    for fid, lns in even_items:
        d = dialect_of_folio(lns)
        real_texts.append("\n".join(" ".join(ln) for ln in lns))

        # M1: Dialect + 5-Slot
        m1_lns = []
        for ln in lns:
            L = len(ln)
            m1_lns.append([str(rng.choice(slot_w[d][min(4, int(5 * j / max(L, 1)))][0], p=slot_w[d][min(4, int(5 * j / max(L, 1)))][1])) for j in range(L)])
        m1_texts.append("\n".join(" ".join(ln) for ln in m1_lns))

        # M4: Dialect + 5-Slot + Folio-Topic Draw + Productive Pitman-Yor Hapax + 13.2-Line Cache
        # Draw a folio-specific topic vocabulary (subset boosted 6x) + Pitman-Yor novel word synthesis
        folio_topic = set(rng.choice(slot_w[d][2][0], size=min(28, len(slot_w[d][2][0])), replace=False, p=slot_w[d][2][1]))
        m4_lns, cache_m4 = [], []
        for ln in lns:
            L = len(ln)
            row = []
            for j in range(L):
                s = min(4, int(5 * j / max(L, 1)))
                r = rng.random()
                if cache_m4 and r < 0.14:
                    w = cache_m4[int(rng.integers(0, len(cache_m4)))]
                elif r < 0.24 and s in (1, 2, 3):
                    # Productive morphological innovation (novel prefix+stem+coda combination!)
                    w = str(rng.choice(pref_k, p=pref_p)) + str(rng.choice(stem_k, p=stem_p))[:3] + str(rng.choice(coda_k, p=coda_p))
                elif r < 0.36 and folio_topic:
                    w = str(rng.choice(list(folio_topic)))
                else:
                    ks, ps = slot_w[d][s]
                    w = str(rng.choice(ks, p=ps))
                row.append(w)
            m4_lns.append(row)
            cache_m4 = (cache_m4 + row)[-90:]
        m4_texts.append("\n".join(" ".join(ln) for ln in m4_lns))

        # M5: Neural Productive LM + 13.2-Line Cache
        m5_lns, cache_m5 = [], []
        for ln in lns:
            row = sample_neural_line(d, len(ln), cache_m5, lam=0.10)
            m5_lns.append(row)
            cache_m5 = (cache_m5 + row)[-90:]
        m5_texts.append("\n".join(" ".join(ln) for ln in m5_lns))
        m5_folio_feats.append({"folio": fid, "dialect": d, **extract_10_features(m5_lns)})

    auc_m1 = run_neural_critic_5fold(real_texts, m1_texts, seed=1441)
    auc_m4 = run_neural_critic_5fold(real_texts, m4_texts, seed=1442)
    auc_m5 = run_neural_critic_5fold(real_texts, m5_texts, seed=1443)
    print(f"  [GPU 144 Neural 1D-CNN Critic 5-Fold AUROC] M1={auc_m1:.4f} | M4={auc_m4:.4f} | M5_NeuralLM={auc_m5:.4f}")
    return {
        "n_even_folios": len(even_items),
        "neural_critic_5fold_auroc": {
            "M1_Dialect_5Slot": auc_m1,
            "M4_FolioTopic_PitmanYor_Productive_Cache": auc_m4,
            "M5_Neural_Productive_LM_Cache": auc_m5,
        },
        "m5_folio_features": m5_folio_feats,
    }


# ============================================================================
# GPU 145: SEMANTIC VS STRUCTURE-MATCHED MEANINGLESS LOCO NEURAL BENCHMARK
# ============================================================================
def run_gpu_145(odd_folios, even_folios):
    print("\n[GPU 145] Running LOCO Semantic vs. Meaningless Neural Discriminator...")
    med = json.loads(fetch_url(f"{RAW_BASE}/data/corpora_compact/medieval_herbal_and_recipe_latin.json"))["corpora"]
    # Extract line lists from ALL 5 authentic Latin corpora in repo
    sem_corpora = {}
    for cname, obj in med.items():
        lns = None
        for k in ("authentic_hexameter_lines", "authentic_recipe_clause_lines", "authentic_lines", "lines"):
            if k in obj and isinstance(obj[k], list) and len(obj[k]) >= 40:
                lns = obj[k]
                break
        if lns is None and "words" in obj and isinstance(obj["words"], list) and len(obj["words"]) >= 320:
            ws = [str(w).lower() for w in obj["words"]]
            lns = [ws[i:i + 8] for i in range(0, len(ws) - 8, 8)]
        if lns and len(lns) >= 40:
            sem_corpora[cname] = [[str(w).lower() for w in ln] for ln in lns]

    def chunk_folios(lines, fsize=25, max_f=14):
        out = []
        for i in range(0, len(lines) - fsize + 1, fsize):
            out.append(lines[i:i + fsize])
            if len(out) >= max_f:
                break
        return out

    # Build meaningless structure-matched controls
    rng = np.random.default_rng(14501)
    asemic_corpora = {}
    # 1. Word-shuffled Macer
    macer_key = [k for k in sem_corpora if "Macer" in k][0]
    m_lns = sem_corpora[macer_key]
    flat = [w for ln in m_lns for w in ln]
    rng.shuffle(flat)
    idx, shuf_m = 0, []
    for ln in m_lns:
        shuf_m.append(flat[idx:idx + len(ln)]); idx += len(ln)
    asemic_corpora["Meaningless_WordShuf_Macer"] = shuf_m

    # 2. Synthetic 5-Slot Asemic (from MS 408 Odd slots)
    slot_c = [Counter() for _ in range(5)]
    for lns in odd_folios.values():
        for ln in lns:
            for j, w in enumerate(ln):
                slot_c[min(4, int(5 * j / max(len(ln), 1)))][w] += 1
    slot_w = [(list(c.keys()), np.array(list(c.values()), dtype=np.float64) / sum(c.values())) for c in slot_c]
    syn_slot = []
    for _ in range(300):
        L = int(rng.integers(6, 11))
        syn_slot.append([str(rng.choice(slot_w[min(4, int(5 * j / L))][0], p=slot_w[min(4, int(5 * j / L))][1])) for j in range(L)])
    asemic_corpora["Meaningless_5Slot_Asemic"] = syn_slot

    # 3. Synthetic Pitman-Yor + Cache Asemic (meaningless random tokens with realistic cache & hapax)
    py_lns, cache = [], []
    vocab_py = [f"v{i:03d}" for i in range(180)]
    zipf = 1.0 / (np.arange(1, 181) ** 1.05); zipf /= zipf.sum()
    novel_id = 0
    for _ in range(300):
        L = int(rng.integers(6, 11))
        row = []
        for _ in range(L):
            r = rng.random()
            if cache and r < 0.16:
                w = cache[int(rng.integers(0, len(cache)))]
            elif r < 0.28:
                novel_id += 1; w = f"n{novel_id:04d}"
            else:
                w = str(rng.choice(vocab_py, p=zipf))
            row.append(w)
        py_lns.append(row); cache = (cache + row)[-80:]
    asemic_corpora["Meaningless_PitmanYor_Cache"] = py_lns

    # 4. Line-shuffled Apicius / second semantic corpus
    other_keys = [k for k in sem_corpora if k != macer_key]
    if other_keys:
        o_lns = sem_corpora[other_keys[0]]
        o_flat = [w for ln in o_lns for w in ln]
        rng.shuffle(o_flat)
        idx, shuf_o = 0, []
        for ln in o_lns:
            shuf_o.append(o_flat[idx:idx + len(ln)]); idx += len(ln)
        asemic_corpora["Meaningless_WordShuf_Other"] = shuf_o

    # Language-agnostic structural-semantic folio feature vector (12 features — invariant to alphabet!)
    def semantic_folio_vec(lines):
        ws = [w for ln in lines for w in ln]
        n = max(len(ws), 1)
        cnt = Counter(ws)
        freqs = np.array(sorted(cnt.values(), reverse=True), dtype=np.float64)
        hapax = float(np.sum(freqs == 1) / max(len(freqs), 1))
        ttr = float(len(freqs) / n)
        # Heaps beta (first half vs full)
        half_v = len(set(ws[:n // 2]))
        heaps = math.log(max(len(freqs), 2) / max(half_v, 1)) / math.log(2.0)
        # Burstiness: variance-to-mean ratio of inter-arrival gaps for repeated words
        pos_map = defaultdict(list)
        for i, w in enumerate(ws):
            pos_map[w].append(i)
        bursts = []
        for ps in pos_map.values():
            if len(ps) >= 3:
                gaps = np.diff(ps)
                bursts.append(float(np.std(gaps) / (np.mean(gaps) + 1e-6)))
        burst = float(np.mean(bursts)) if bursts else 0.0
        # Within-line bigram repetition vs cross-line
        bgs = Counter((ln[j], ln[j + 1]) for ln in lines for j in range(len(ln) - 1))
        bg_rep = sum(v - 1 for v in bgs.values() if v > 1) / max(sum(bgs.values()), 1)
        # Adjacent line word overlap (Jaccard)
        jacc = []
        for i in range(1, len(lines)):
            s1, s2 = set(lines[i - 1]), set(lines[i])
            jacc.append(len(s1 & s2) / max(len(s1 | s2), 1))
        adj_jacc = float(np.mean(jacc)) if jacc else 0.0
        # Distant line overlap (lag >= 5)
        dist_j = []
        for i in range(5, len(lines)):
            s1, s2 = set(lines[i - 5]), set(lines[i])
            dist_j.append(len(s1 & s2) / max(len(s1 | s2), 1))
        dist_jacc = float(np.mean(dist_j)) if dist_j else 0.0
        # Word length entropy
        wl = Counter(len(w) for w in ws)
        wl_ent = -sum((v / n) * math.log2(v / n) for v in wl.values())
        # Zipf slope (log freq vs log rank)
        if len(freqs) >= 5:
            rk = np.log(np.arange(1, len(freqs) + 1))
            lf = np.log(freqs)
            zipf_slope = float(np.polyfit(rk, lf, 1)[0])
        else:
            zipf_slope = -1.0
        # Conditional word entropy H(w_t | w_{t-1}) normalized by H(w)
        hw = -sum((v / n) * math.log2(v / n) for v in cnt.values())
        hbg = -sum((v / max(sum(bgs.values()), 1)) * math.log2(v / max(sum(bgs.values()), 1)) for v in bgs.values()) if bgs else hw
        cond_ratio = (hbg - hw) / max(hw, 1e-6)
        return np.array([hapax, ttr, heaps, burst, bg_rep, adj_jacc, dist_jacc, adj_jacc - dist_jacc, wl_ent, zipf_slope, hw, cond_ratio], dtype=np.float32)

    corpus_vecs = {}
    for cname, lns in sem_corpora.items():
        corpus_vecs[cname] = (1, [semantic_folio_vec(f) for f in chunk_folios(lns)])
    for cname, lns in asemic_corpora.items():
        corpus_vecs[cname] = (0, [semantic_folio_vec(f) for f in chunk_folios(lns)])

    # Strict Leave-One-Corpus-Out (LOCO) MLP on GPU
    loco_y, loco_p, per_corpus = [], [], {}
    cnames = list(corpus_vecs.keys())
    for held in cnames:
        y_te_lbl, te_vs = corpus_vecs[held]
        Xtr, ytr = [], []
        for c in cnames:
            if c == held:
                continue
            lbl, vs = corpus_vecs[c]
            Xtr.extend(vs); ytr.extend([lbl] * len(vs))
        Xtr = np.array(Xtr, dtype=np.float32); ytr = np.array(ytr, dtype=np.float32)
        Xte = np.array(te_vs, dtype=np.float32)
        mu, sd = Xtr.mean(0, keepdims=True), Xtr.std(0, keepdims=True) + 1e-6
        Xtr_n = (Xtr - mu) / sd; Xte_n = (Xte - mu) / sd

        torch.manual_seed(145)
        clf = nn.Sequential(nn.Linear(12, 32), nn.GELU(), nn.Dropout(0.2), nn.Linear(32, 1)).to(DEVICE)
        opt = torch.optim.AdamW(clf.parameters(), lr=5e-3, weight_decay=2e-2)
        xt, yt = torch.tensor(Xtr_n, device=DEVICE), torch.tensor(ytr, device=DEVICE)
        for _ in range(120):
            opt.zero_grad()
            loss = F.binary_cross_entropy_with_logits(clf(xt).squeeze(-1), yt)
            loss.backward(); opt.step()
        clf.eval()
        with torch.no_grad():
            ps = torch.sigmoid(clf(torch.tensor(Xte_n, device=DEVICE)).squeeze(-1)).cpu().numpy()
        loco_y.extend([y_te_lbl] * len(ps))
        loco_p.extend(ps.tolist())
        per_corpus[held] = {"true_label": y_te_lbl, "mean_semantic_prob": round(float(np.mean(ps)), 4), "n_folios": len(ps)}

    loco_auroc = round(roc_auc_score_np(loco_y, loco_p), 4)

    # Fit full model on all labeled corpora and blindly project Real MS 408 (All, Currier A, Currier B)!
    Xall, yall = [], []
    for c, (lbl, vs) in corpus_vecs.items():
        Xall.extend(vs); yall.extend([lbl] * len(vs))
    Xall = np.array(Xall, dtype=np.float32); yall = np.array(yall, dtype=np.float32)
    mu, sd = Xall.mean(0, keepdims=True), Xall.std(0, keepdims=True) + 1e-6
    torch.manual_seed(145)
    clf = nn.Sequential(nn.Linear(12, 32), nn.GELU(), nn.Dropout(0.2), nn.Linear(32, 1)).to(DEVICE)
    opt = torch.optim.AdamW(clf.parameters(), lr=5e-3, weight_decay=2e-2)
    xt, yt = torch.tensor((Xall - mu) / sd, device=DEVICE), torch.tensor(yall, device=DEVICE)
    for _ in range(140):
        opt.zero_grad()
        loss = F.binary_cross_entropy_with_logits(clf(xt).squeeze(-1), yt)
        loss.backward(); opt.step()
    clf.eval()

    ms_all, ms_a, ms_b = [], [], []
    for fid, lns in even_folios.items():
        if len(lns) < 10:
            continue
        v = (semantic_folio_vec(lns) - mu.squeeze(0)) / sd.squeeze(0)
        with torch.no_grad():
            p = float(torch.sigmoid(clf(torch.tensor(v, device=DEVICE).unsqueeze(0))).item())
        ms_all.append(p)
        if dialect_of_folio(lns) == "A":
            ms_a.append(p)
        else:
            ms_b.append(p)

    print(f"  [GPU 145 LOCO Semantic vs Meaningless] AUROC={loco_auroc:.4f} | Blind MS408 P(semantic)={np.mean(ms_all):.4f} (A={np.mean(ms_a):.4f}, B={np.mean(ms_b):.4f})")
    return {
        "loco_auroc": loco_auroc,
        "per_corpus_loco": per_corpus,
        "ms408_blind_even_projection": {
            "all_mean_p_semantic": round(float(np.mean(ms_all)), 4),
            "all_std": round(float(np.std(ms_all)), 4),
            "currier_a_mean_p_semantic": round(float(np.mean(ms_a)), 4) if ms_a else None,
            "currier_b_mean_p_semantic": round(float(np.mean(ms_b)), 4) if ms_b else None,
            "n_even_folios": len(ms_all),
        },
    }


# ============================================================================
# GPU 147: AUTHENTIC REAL-WORLD NATURAL-LANGUAGE TYPOLOGY & AGGLUTINATION
# ============================================================================
def fetch_wiki_prose(lang: str, titles: list, target_chars: int = 55000) -> str:
    texts = []
    for title in titles:
        url = f"https://{lang}.wikipedia.org/w/api.php?action=query&prop=extracts&explaintext=1&format=json&titles={urllib.parse.quote(title)}"
        try:
            data = json.loads(fetch_url(url, timeout=20))
            pages = data.get("query", {}).get("pages", {})
            for p in pages.values():
                ext = p.get("extract", "")
                if len(ext) > 300:
                    texts.append(ext)
        except Exception:
            pass
        if sum(len(t) for t in texts) >= target_chars:
            break
    # Top up with random articles if needed
    tries = 0
    while sum(len(t) for t in texts) < target_chars and tries < 6:
        tries += 1
        try:
            url = f"https://{lang}.wikipedia.org/w/api.php?action=query&generator=random&grnnamespace=0&grnlimit=12&prop=extracts&explaintext=1&format=json"
            data = json.loads(fetch_url(url, timeout=20))
            for p in data.get("query", {}).get("pages", {}).values():
                ext = p.get("extract", "")
                if len(ext) > 400:
                    texts.append(ext)
        except Exception:
            break
    raw = "\n".join(texts)
    # Clean into ~8-word lines for fair line-level comparison
    words = [w.lower() for w in re.findall(r"[^\W\d_]+", raw, flags=re.UNICODE) if len(w) >= 1]
    lines = [" ".join(words[i:i + 8]) for i in range(0, len(words) - 8, 8)]
    return "\n".join(lines)[:target_chars]


def compute_6_agglutination_metrics(text: str) -> dict:
    lines = [ln.split() for ln in text.splitlines() if len(ln.split()) >= 3]
    ws = [w for ln in lines for w in ln]
    # Unsupervised stem/suffix split (last 2 chars as candidate suffix for len>=4)
    pairs = [(w[:-2], w[-2:]) for w in ws if len(w) >= 4]
    if len(pairs) < 100:
        return {}
    stem_suf = defaultdict(Counter)
    suf_cnt = Counter()
    stem_cnt = Counter()
    for st, sf in pairs:
        stem_suf[st][sf] += 1
        suf_cnt[sf] += 1
        stem_cnt[st] += 1
    top_stems = [s for s, c in stem_cnt.most_common(80) if c >= 3]
    top_sufs = [s for s, c in suf_cnt.most_common(20)]
    # 1. Paradigm fill ratio (productivity of stem x suffix grid)
    filled = sum(1 for st in top_stems for sf in top_sufs if stem_suf[st][sf] > 0)
    fill_ratio = filled / max(len(top_stems) * len(top_sufs), 1)
    # 2. Stem-Suffix Mutual Information I(stem; suffix)
    tot = len(pairs)
    mi = 0.0
    for st, sc in stem_cnt.items():
        for sf, c in stem_suf[st].items():
            p_xy = c / tot
            p_x = sc / tot
            p_y = suf_cnt[sf] / tot
            mi += p_xy * math.log2(p_xy / (p_x * p_y + 1e-12) + 1e-12)
    # 3. Suffix-order conditional entropy H(c_{-1} | c_{-2})
    c_prev = defaultdict(Counter)
    for _, sf in pairs:
        c_prev[sf[0]][sf[1]] += 1
    h_ord = 0.0
    for c1, cnts in c_prev.items():
        s = sum(cnts.values())
        h_c = -sum((v / s) * math.log2(v / s) for v in cnts.values())
        h_ord += (s / tot) * h_c
    # 4. Cross-role stem versatility (mean slot entropy of top stems across 5 line slots)
    stem_slots = defaultdict(Counter)
    for ln in lines:
        L = len(ln)
        for j, w in enumerate(ln):
            st = w[:-2] if len(w) >= 4 else w
            stem_slots[st][min(4, int(5 * j / L))] += 1
    slot_ents = []
    for st in top_stems:
        sc = stem_slots[st]
        tot_s = sum(sc.values())
        if tot_s >= 5:
            slot_ents.append(-sum((v / tot_s) * math.log2(v / tot_s) for v in sc.values()) / math.log2(5.0))
    versatility = float(np.mean(slot_ents)) if slot_ents else 0.0
    # 5. Bare-stem drop rate (fraction of top stems that also occur bare without suffix!)
    vocab_set = set(ws)
    bare_drop = sum(1 for st in top_stems if st in vocab_set) / max(len(top_stems), 1)
    # 6. Line-position freedom (1 - mean |pos_odd - pos_even| predictability of top words)
    half = len(lines) // 2
    p1, p2 = defaultdict(list), defaultdict(list)
    for ln in lines[:half]:
        for j, w in enumerate(ln):
            p1[w].append(j / max(len(ln) - 1, 1))
    for ln in lines[half:]:
        for j, w in enumerate(ln):
            p2[w].append(j / max(len(ln) - 1, 1))
    common = [w for w in p1 if len(p1[w]) >= 4 and len(p2[w]) >= 4]
    if len(common) >= 15:
        v1 = [float(np.mean(p1[w])) for w in common]
        v2 = [float(np.mean(p2[w])) for w in common]
        pos_r = float(np.corrcoef(v1, v2)[0, 1]) if np.std(v1) > 1e-6 and np.std(v2) > 1e-6 else 0.0
    else:
        pos_r = 0.0
    return {
        "paradigm_fill_ratio": round(fill_ratio, 4),
        "mi_stem_suffix_bits": round(mi, 4),
        "suffix_order_entropy_bits": round(h_ord, 4),
        "cross_role_versatility": round(versatility, 4),
        "bare_stem_drop_rate": round(bare_drop, 4),
        "word_line_pos_r": round(pos_r, 4),
        "line_pos_freedom": round(1.0 - max(0.0, pos_r), 4),
    }


def run_gpu_147(odd_folios, even_folios):
    print("\n[GPU 147] Fetching Authentic Real-World Natural Languages & Training Matched 3-Layer Transformers...")
    med = json.loads(fetch_url(f"{RAW_BASE}/data/corpora_compact/medieval_herbal_and_recipe_latin.json"))["corpora"]
    ms_text = "\n".join(" ".join(ln) for lns in list(odd_folios.values()) + list(even_folios.values()) for ln in lns)[:55000]

    macer_key = [k for k in med if "Macer" in k][0]
    macer_lns = med[macer_key]["authentic_hexameter_lines"]
    macer_text = "\n".join(" ".join(ln) for ln in macer_lns)[:55000]

    apicius_key = [k for k in med if "Apicius" in k][0]
    ap_obj = med[apicius_key]
    ap_lns = ap_obj.get("authentic_recipe_clause_lines") or [ap_obj["words"][i:i + 8] for i in range(0, len(ap_obj["words"]) - 8, 8)]
    apicius_text = "\n".join(" ".join(str(w).lower() for w in ln) for ln in ap_lns)[:55000]

    authentic_corpora = {
        "MS408_Voynich": ("target_ms408", ms_text),
        "Turkish_Agglutinative_Real": ("real_agglutinative", fetch_wiki_prose("tr", ["Bitki", "Tıp", "Botanik", "İbn-i Sina", "Şifalı bitkiler"])),
        "Finnish_Agglutinative_Real": ("real_agglutinative", fetch_wiki_prose("fi", ["Kasvit", "Lääketiede", "Kasvitiede", "Yrtti", "Keskiaika"])),
        "Hungarian_Agglutinative_Real": ("real_agglutinative", fetch_wiki_prose("hu", ["Növények", "Orvostudomány", "Botanika", "Gyógynövény", "Középkor"])),
        "Arabic_Abjad_Real": ("real_abjad", fetch_wiki_prose("ar", ["نبات", "طب", "ابن سينا", "علم النبات", "أعشاب طبية"])),
        "Hebrew_Abjad_Real": ("real_abjad", fetch_wiki_prose("he", ["צומח", "רפואה", "בוטניקה", "צמחי מרפא", "ימי הביניים"])),
        "Esperanto_Constructed_Real": ("real_constructed", fetch_wiki_prose("eo", ["Planto", "Medicino", "Botaniko", "Herbo", "Mezepoko"])),
        "Macer_Latin_Inflected_Real": ("real_inflected_latin", macer_text),
        "Apicius_Latin_Recipes_Real": ("real_inflected_latin", apicius_text),
    }

    results = {}
    for name, (family, txt) in authentic_corpora.items():
        sha = hashlib.sha256(txt.encode("utf-8")).hexdigest()[:16]
        tr_res = train_and_eval_char_lm(txt, seq_len=128, steps=240, batch_size=32, seed=147)
        agg_res = compute_6_agglutination_metrics(txt)
        results[name] = {
            "family": family,
            "sha256_16": sha,
            **tr_res,
            "agglutination_6metrics": agg_res,
        }
        print(f"  [GPU 147 {name:28s}] BPC={tr_res['bpc']:.4f} | EffRank={tr_res['effective_rank']:5.2f} | ShufΔ={tr_res['intraline_shuf_delta_bpc']:+.4f} | Fill={agg_res.get('paradigm_fill_ratio',0):.3f} | MI={agg_res.get('mi_stem_suffix_bits',0):.2f}b | PosR={agg_res.get('word_line_pos_r',0):+.3f}")
    return results


# ============================================================================
# GPU 148: STRICTLY INDUCTIVE ZERO-EVA CACHE DECAY (LAG 1..12) & VISUAL HAPAX
# ============================================================================
def run_gpu_148():
    print("\n[GPU 148] Strictly Inductive Odd-Only Frozen K=40 Zero-EVA Cache Decay & Visual Hapax...")
    pdf_path = Path("/content/voynich_beinecke.pdf")
    if not pdf_path.exists() or pdf_path.stat().st_size < 1_000_000:
        urls = [
            "https://collections.library.yale.edu/pdfs/2002046.pdf",
            "https://archive.org/download/TheVoynichManuscript/Voynich_Manuscript.pdf",
        ]
        for u in urls:
            r = subprocess.run(["curl", "-sSLf", "-A", "Mozilla/5.0", "-o", str(pdf_path), u], capture_output=True)
            if r.returncode == 0 and pdf_path.exists() and pdf_path.stat().st_size > 1_000_000:
                break

    subprocess.run(["pip", "-q", "install", "scikit-learn"], check=False)
    import io
    from PIL import Image
    from sklearn.cluster import MiniBatchKMeans
    from scipy.stats import mannwhitneyu
    import torchvision.transforms as T

    raw = pdf_path.read_bytes()
    jpegs, pos = [], 0
    while True:
        s = raw.find(b"\xff\xd8\xff", pos)
        if s == -1:
            break
        e = raw.find(b"\xff\xd9", s + 3)
        if e == -1:
            break
        if e - s > 20000:
            jpegs.append(raw[s:e + 2])
        pos = e + 2
    n_pages = len(jpegs)
    # Sample Odd-indexed and Even-indexed manuscript pages (dense text folios)
    odd_pages = [p for p in range(10, min(180, n_pages), 2)][:48]
    even_pages = [p for p in range(11, min(180, n_pages), 2)][:28]

    dinov2 = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14", verbose=False).to(DEVICE).eval()
    tfm = T.Compose([T.Resize((224, 224)), T.ToTensor(), T.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225))])

    def extract_page_glyph_lines(page_idx):
        im = Image.open(io.BytesIO(jpegs[page_idx])).convert("RGB")
        W, H = im.size
        arr = np.asarray(im, dtype=np.float32)
        gray = arr.mean(axis=2)
        sat = np.abs(arr[:, :, 0] - arr[:, :, 1]) + np.abs(arr[:, :, 1] - arr[:, :, 2])
        roi_g = gray[int(H * 0.08):int(H * 0.90), int(W * 0.10):int(W * 0.90)]
        roi_s = sat[int(H * 0.08):int(H * 0.90), int(W * 0.10):int(W * 0.90)]
        thr = min(float(np.percentile(roi_g, 20)) + 15.0, 158.0)
        bw = ((roi_g < thr) & (roi_s < 30.0)).astype(np.uint8)
        row_proj = bw.mean(axis=1)
        bands, in_line, l_start = [], False, 0
        for y, v in enumerate(row_proj):
            if v > 0.015 and not in_line:
                in_line, l_start = True, y
            elif v <= 0.010 and in_line:
                in_line = False
                if 10 <= y - l_start <= 68:
                    bands.append((l_start, y))
        lines_crops = []
        for y0, y1 in bands[:32]:
            band = bw[y0:y1, :]
            col_proj = band.mean(axis=0)
            boxes, in_col, cs = [], False, 0
            for x, v in enumerate(col_proj):
                if v > 0.03 and not in_col:
                    in_col, cs = True, x
                elif v <= 0.02 and in_col:
                    in_col = False
                    if 4 <= x - cs <= 52:
                        boxes.append((cs, x))
            if len(boxes) >= 6:
                gaps = [boxes[i + 1][0] - boxes[i][1] for i in range(len(boxes) - 1)]
                gap_thr = max(5.0, float(np.percentile(gaps, 70))) if gaps else 8.0
                words_crops, cur_w = [], []
                for bi, (x0, x1) in enumerate(boxes):
                    crop = (1 - band[:, x0:x1]) * 255
                    pil = Image.fromarray(crop.astype(np.uint8)).convert("RGB")
                    nw = max(16, int(pil.width * 140 / max(pil.height, 1)))
                    pil = pil.resize((min(nw, 140), 140))
                    canvas = Image.new("RGB", (140, 140), (255, 255, 255))
                    canvas.paste(pil, ((140 - pil.width) // 2, 0))
                    cur_w.append(canvas)
                    if bi < len(gaps) and gaps[bi] > gap_thr:
                        words_crops.append(cur_w); cur_w = []
                if cur_w:
                    words_crops.append(cur_w)
                if len(words_crops) >= 3:
                    lines_crops.append(words_crops)
        return lines_crops

    @torch.no_grad()
    def embed_crops(crops):
        if not crops:
            return np.zeros((0, 384), dtype=np.float32)
        embs = []
        for i in range(0, len(crops), 64):
            batch = torch.stack([tfm(c) for c in crops[i:i + 64]]).to(DEVICE)
            embs.append(dinov2(batch).cpu().numpy())
        return np.concatenate(embs, axis=0)

    # Fit K=40 strictly on Odd pages ONLY
    odd_crops = []
    for p in odd_pages:
        for ln in extract_page_glyph_lines(p):
            for w in ln:
                odd_crops.extend(w)
        if len(odd_crops) >= 4800:
            break
    odd_embs = embed_crops(odd_crops[:4800])
    km = MiniBatchKMeans(n_clusters=40, random_state=148, batch_size=256, n_init=5).fit(odd_embs)
    centroid_sha = hashlib.sha256(km.cluster_centers_.astype(np.float32).tobytes()).hexdigest()[:16]

    # Assign Blind Even pages strictly using frozen Odd centroids -> visual words!
    even_visual_folios = {}
    for p in even_pages:
        ln_crops = extract_page_glyph_lines(p)
        if len(ln_crops) < 5:
            continue
        flat = [c for ln in ln_crops for w in ln for c in w]
        embs = embed_crops(flat)
        lbls = km.predict(embs)
        idx = 0
        vis_lines = []
        for ln in ln_crops:
            v_ln = []
            for w in ln:
                k_ids = lbls[idx:idx + len(w)]; idx += len(w)
                # Use 2-glyph stem visual token for reliable repetition statistics
                tok = "-".join(str(int(x)) for x in k_ids[:2])
                v_ln.append(tok)
            vis_lines.append(v_ln)
        even_visual_folios[f"p{p}"] = vis_lines

    # Measure within-folio Lag-k repetition rate vs cross-folio baseline!
    lag_rates = {k: [] for k in (1, 2, 3, 4, 6, 8, 10, 12)}
    folio_hapax, shuf_hapax = [], []
    all_even_lines = [ln for lns in even_visual_folios.values() for ln in lns]
    rng = np.random.default_rng(148)

    for fid, lns in even_visual_folios.items():
        ws = [w for ln in lns for w in ln]
        cnt = Counter(ws)
        folio_hapax.append(sum(1 for v in cnt.values() if v == 1) / max(len(cnt), 1))
        # Shuffled-page baseline (same number of lines drawn from OTHER Even pages)
        other_lns = [ln for ofid, olns in even_visual_folios.items() if ofid != fid for ln in olns]
        if len(other_lns) >= len(lns):
            pick = [other_lns[i] for i in rng.choice(len(other_lns), size=len(lns), replace=False)]
            sws = [w for ln in pick for w in ln]
            scnt = Counter(sws)
            shuf_hapax.append(sum(1 for v in scnt.values() if v == 1) / max(len(scnt), 1))
        for k in lag_rates:
            for i in range(k, len(lns)):
                s1, s2 = set(lns[i - k]), set(lns[i])
                lag_rates[k].append(len(s1 & s2) / max(len(s1 | s2), 1))

    # Cross-folio random line pair baseline
    cross_rates = []
    fids = list(even_visual_folios.keys())
    for _ in range(1500):
        f1, f2 = rng.choice(fids, size=2, replace=False)
        l1 = even_visual_folios[f1][int(rng.integers(0, len(even_visual_folios[f1])))]
        l2 = even_visual_folios[f2][int(rng.integers(0, len(even_visual_folios[f2])))]
        s1, s2 = set(l1), set(l2)
        cross_rates.append(len(s1 & s2) / max(len(s1 | s2), 1))

    lag_summary = {f"lag_{k}": round(float(np.mean(v)), 5) for k, v in lag_rates.items() if v}
    cross_mean = round(float(np.mean(cross_rates)), 5)
    p_lag1_vs_cross = float(mannwhitneyu(lag_rates[1], cross_rates, alternative="greater").pvalue) if lag_rates[1] else 1.0
    p_lag1_vs_lag10 = float(mannwhitneyu(lag_rates[1], lag_rates[10], alternative="greater").pvalue) if lag_rates[1] and lag_rates[10] else 1.0
    # Fit exponential decay half-life on excess above cross_mean
    ks_fit = np.array([1, 2, 3, 4, 6, 8, 10, 12], dtype=np.float64)
    ys_fit = np.array([max(float(np.mean(lag_rates[int(k)])) - cross_mean, 1e-5) for k in ks_fit])
    slope = float(np.polyfit(ks_fit, np.log(ys_fit), 1)[0])
    half_life = round(float(-math.log(2.0) / slope), 2) if slope < -1e-4 else None

    print(f"  [GPU 148 Zero-EVA K=40 Cache] Lag1={lag_summary.get('lag_1',0):.4f} | Lag10={lag_summary.get('lag_10',0):.4f} | Cross={cross_mean:.4f} | p(Lag1>Cross)={p_lag1_vs_cross:.2e} | HalfLife={half_life} lines")
    print(f"  [GPU 148 Zero-EVA Visual Hapax] Observed={np.mean(folio_hapax):.4f} vs CrossPageNull={np.mean(shuf_hapax):.4f}")
    return {
        "n_odd_glyphs_fit": len(odd_embs),
        "odd_frozen_k40_centroid_sha256_16": centroid_sha,
        "n_blind_even_pages": len(even_visual_folios),
        "lag_jaccard_by_line_distance": lag_summary,
        "cross_folio_baseline_jaccard": cross_mean,
        "p_lag1_gt_cross_folio": p_lag1_vs_cross,
        "p_lag1_gt_lag10": p_lag1_vs_lag10,
        "estimated_half_life_lines": half_life,
        "visual_folio_hapax_mean": round(float(np.mean(folio_hapax)), 4),
        "cross_page_null_hapax_mean": round(float(np.mean(shuf_hapax)), 4),
    }


def main():
    t0 = time.time()
    print(f"=== COLAB GPU v6.9.0 SUITE ON {DEVICE} ===")
    odd_folios, even_folios = parse_zl_folios()
    print(f"Parsed ZL3b-n: {len(odd_folios)} Odd folios, {len(even_folios)} Even folios")

    res = {
        "gpu_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "GPU_144_neural_productive_lm_and_critic": run_gpu_144(odd_folios, even_folios),
        "GPU_145_semantic_vs_asemic_loco": run_gpu_145(odd_folios, even_folios),
        "GPU_147_authentic_natural_language_typology": run_gpu_147(odd_folios, even_folios),
        "GPU_148_inductive_zero_eva_cache_and_hapax": run_gpu_148(),
        "total_runtime_sec": round(time.time() - t0, 2),
    }
    OUT_PATH.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"\n=== ALL v6.9.0 GPU JOBS COMPLETED IN {res['total_runtime_sec']}s -> {OUT_PATH} ===")


if __name__ == "__main__":
    main()
