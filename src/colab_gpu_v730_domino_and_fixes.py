#!/usr/bin/env python3
"""
Colab GPU v7.3.0 Suite:
  1. Recompute Exp161A Formal Grammar SSM_BarRatio with fixed random-pair denominator
     `len(lsets[a] | lsets[b])` across MS 408, Real Nottingham ABC, Real SMILES, and Macer Latin.
  2. Exp164 — Direct Top-20 Word-Boundary Domino Mismatch Pair Extraction `(prev_last_char, next_first_char)`
     under pure unbiased `T = 1.00, lambda = 0.00` sampling, comparing:
       - 4-Layer Transformer (300 steps, Exp161B baseline)
       - 4-Layer Transformer (1,200 steps, 4x training budget)
       - 6-Layer Transformer (1,200 steps, deeper capacity + 4x training budget)
     Resolves whether the `T = 1.00` domino residual (`KL = 0.1604b`, CNN `AUROC = 0.974`)
     is caused by 300-step under-training or specific cross-word boundary constraints.
"""
import hashlib
import json
import lzma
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
TEST_Q = {"B", "D", "F", "H", "J", "L", "N", "P", "R", "S", "T"}


def fetch_url(url, timeout=30):
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read().decode("utf-8", errors="ignore")


def load_zl():
    p = Path("ZL3b-n.txt")
    if not p.exists():
        raw = fetch_url("https://raw.githubusercontent.com/isaoooo/voynich-cryptanalysis-and-structure/main/data/ZL3b-n.txt")
        p.write_text(raw, encoding="utf-8")
    raw_txt = p.read_text(encoding="utf-8")
    folios, fmeta = defaultdict(list), {}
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
        is_p0 = ("P0" in loc)
        body = re.sub(r"<[^>]+>", "", body)
        body = re.sub(r"\{[^}]*\}", "", body)
        body = body.replace(",", ".").replace("-", ".").replace("=", ".")
        ws = [re.sub(r"[^a-z]", "", w) for w in body.split(".")]
        ws = [w for w in ws if w]
        if len(ws) >= 2:
            folios[fid].append((is_p0, ws))
    return folios, fmeta


def load_real_abc():
    raw_abc = fetch_url("https://raw.githubusercontent.com/jukedeck/nottingham-dataset/master/ABC_cleaned/jigs.abc", timeout=25)
    abc_lns = [
        " ".join(t.strip() for t in ln.replace("|", " ").split() if t.strip())
        for ln in raw_abc.splitlines()
        if ln.strip() and not re.match(r"^[A-Za-z]:", ln.strip()) and not ln.strip().startswith("%")
    ]
    return "\n".join(ln for ln in abc_lns if len(ln.split()) >= 3)[:50000]


def load_real_smiles():
    csv_sm = fetch_url("https://raw.githubusercontent.com/deepchem/deepchem/master/datasets/delaney-processed.csv", timeout=25)
    sm_toks = []
    for row in csv_sm.splitlines()[1:]:
        sm = row.split(",")[-1].strip().strip('"')
        parts = [p for p in re.split(r"[\(\)\.=]", sm) if p]
        if len(parts) >= 2:
            sm_toks.extend(parts)
    return "\n".join(" ".join(sm_toks[i:i + 8]) for i in range(0, len(sm_toks) - 8, 8))[:50000]


def load_macer_latin():
    med = json.loads(fetch_url("https://raw.githubusercontent.com/isaoooo/voynich-cryptanalysis-and-structure/main/data/corpora_compact/medieval_herbal_and_recipe_latin.json"))["corpora"]
    return "\n".join(" ".join(str(w).lower() for w in ln) for ln in med["Macer_Floridus_DeViribusHerbarum_11c"]["authentic_hexameter_lines"])[:50000]


def compute_formal_grammar_fixed(txt):
    lines = [ln.split() for ln in txt.splitlines() if len(ln.split()) >= 4][:600]
    rng = np.random.default_rng(161)

    def _lag_mi(lns, lag):
        pairs = [(ln[j][:2], ln[j + lag][-2:]) for ln in lns for j in range(len(ln) - lag) if len(ln[j]) >= 2 and len(ln[j + lag]) >= 2]
        if len(pairs) < 80:
            return 0.0
        cx, cy, cxy = Counter(), Counter(), Counter()
        for a, b in pairs:
            cx[a] += 1; cy[b] += 1; cxy[(a, b)] += 1
        n = len(pairs)
        return sum((v / n) * math.log2((v / n) / ((cx[a] / n) * (cy[b] / n) + 1e-12) + 1e-12) for (a, b), v in cxy.items())

    shuf_lns = [list(rng.permutation(ln)) for ln in lines]
    nest_excess = {}
    for lag in (2, 3, 4):
        obs = _lag_mi(lines, lag)
        nul = _lag_mi(shuf_lns, lag)
        nest_excess[f"lag_{lag}_excess_mi"] = round(obs - nul, 4)

    lsets = [set(ln) for ln in lines[:300]]
    def _mean_j(d):
        vs = [len(lsets[i] & lsets[i + d]) / max(len(lsets[i] | lsets[i + d]), 1) for i in range(len(lsets) - d)]
        return float(np.mean(vs)) if vs else 0.0
    j_lags = {d: _mean_j(d) for d in (1, 2, 3, 4, 6, 8)}
    # FIXED denominator: len(lsets[a] | lsets[b]) for each sampled pair (a, b)
    rand_pairs = [(int(rng.integers(0, len(lsets))), int(rng.integers(0, len(lsets)))) for _ in range(400)]
    rand_j = float(np.mean([len(lsets[a] & lsets[b]) / max(len(lsets[a] | lsets[b]), 1) for a, b in rand_pairs]))
    bar_peak = max(j_lags[2], j_lags[4], j_lags[8])
    ssm_ratio = round(bar_peak / max(rand_j, 1e-5), 3)

    raw_b = txt[:25000].encode("utf-8")
    lz_bpc = round(8.0 * len(lzma.compress(raw_b)) / max(len(raw_b), 1), 4)
    t3 = set(txt[:25000][i:i + 3] for i in range(len(txt[:25000]) - 3))
    u1 = max(len(set(txt[:25000])), 1)
    state_density = round(len(t3) / (u1 ** 3), 5)

    return {
        "nesting_open_close_excess_mi": nest_excess,
        "mean_nesting_excess_mi_d2_4": round(float(np.mean(list(nest_excess.values()))), 4),
        "ssm_bar_periodicity_ratio": ssm_ratio,
        "ssm_rand_baseline_jaccard": round(rand_j, 5),
        "ssm_lag1_jaccard": round(j_lags[1], 4),
        "ssm_lag4_jaccard": round(j_lags[4], 4),
        "lzma_bpc": lz_bpc,
        "char3gram_state_density": state_density,
    }


class CausalCharLM(nn.Module):
    def __init__(self, vocab, d=192, nlayer=4, nhead=6, seq_len=160):
        super().__init__()
        self.seq_len = seq_len
        self.tok = nn.Embedding(vocab, d)
        self.pos = nn.Embedding(seq_len, d)
        enc = nn.TransformerEncoderLayer(d, nhead, d * 4, dropout=0.1, batch_first=True, norm_first=True)
        self.tr = nn.TransformerEncoder(enc, nlayer)
        self.ln = nn.LayerNorm(d)
        self.head = nn.Linear(d, vocab)

    def forward(self, x):
        B, T = x.shape
        pos = torch.arange(T, device=x.device).unsqueeze(0)
        h = self.tok(x) + self.pos(pos)
        mask = torch.triu(torch.ones(T, T, device=x.device, dtype=torch.bool), diagonal=1)
        h = self.ln(self.tr(h, mask=mask))
        return self.head(h)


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
    L = 80
    X = np.zeros((len(X_raw), L), dtype=np.int64)
    for i, s in enumerate(X_raw):
        for j, ch in enumerate(s[:L]):
            X[i, j] = c2i.get(ch, 0)
    rng = np.random.default_rng(164)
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
        for _ in range(18):
            perm = torch.randperm(len(tr), device=DEVICE)
            for b in range(0, len(tr), 64):
                bi = perm[b:b + 64]
                loss = F.binary_cross_entropy_with_logits(cnn(Xt[bi]), yt[bi])
                opt.zero_grad(); loss.backward(); opt.step()
        cnn.eval()
        with torch.no_grad():
            preds[va] = torch.sigmoid(cnn(torch.tensor(X[va], device=DEVICE))).cpu().numpy()
    pos = preds[y == 1]; neg = preds[y == 0]
    auroc = float(np.mean((pos[:, None] > neg[None, :]) + 0.5 * (pos[:, None] == neg[None, :])))
    return round(auroc, 4)


def domino_kl_and_top20(real_lns, syn_lns):
    def _pairs(lns):
        c = Counter()
        for ln in lns:
            ws = [w for w in ln.split() if re.fullmatch(r"[a-z]+", w)]
            for a, b in zip(ws, ws[1:]):
                c[(a[-1], b[0])] += 1
        return c

    cr = _pairs(real_lns)
    cs = _pairs(syn_lns)
    keys = sorted(set(cr) | set(cs))
    nr = sum(cr.values()) + len(keys)
    ns = sum(cs.values()) + len(keys)
    contribs = []
    kl = 0.0
    for k in keys:
        pr = (cr[k] + 1.0) / nr
        ps = (cs[k] + 1.0) / ns
        c_kl = pr * math.log2(pr / ps)
        kl += c_kl
        contribs.append({
            "pair": f"{k[0]}->{k[1]}",
            "prev_last": k[0],
            "next_first": k[1],
            "real_count": int(cr[k]),
            "syn_count": int(cs[k]),
            "real_prob_pct": round(100.0 * pr, 3),
            "syn_prob_pct": round(100.0 * ps, 3),
            "ratio_real_over_syn": round(pr / ps, 3),
            "kl_contrib_bits": round(c_kl, 5),
            "abs_prob_diff_pct": round(100.0 * abs(pr - ps), 3),
        })
    top20_by_kl = sorted(contribs, key=lambda d: abs(d["kl_contrib_bits"]), reverse=True)[:20]
    top10_under = sorted([d for d in contribs if d["real_prob_pct"] > d["syn_prob_pct"]], key=lambda d: d["kl_contrib_bits"], reverse=True)[:10]
    top10_over = sorted([d for d in contribs if d["syn_prob_pct"] > d["real_prob_pct"]], key=lambda d: d["kl_contrib_bits"])[:10]
    return round(kl, 4), top20_by_kl, top10_under, top10_over


def run_exp164_domino_audit(folios, fmeta):
    tr_lines, va_lines = [], []
    for fid, lns in folios.items():
        d = fmeta[fid]["L"]
        q = fmeta[fid]["Q"]
        for is_p0, ws in lns:
            s = f"<{d}{'0' if is_p0 else '1'}> " + " ".join(ws)
            if q in TRAIN_Q:
                tr_lines.append(s)
            elif q in TEST_Q:
                va_lines.append(s)
    tr_txt = "\n".join(tr_lines)
    va_txt = "\n".join(va_lines)
    chars = sorted(set(tr_txt + va_txt))
    c2i = {c: i for i, c in enumerate(chars)}
    i2c = {i: c for c, i in c2i.items()}
    tr_ids = torch.tensor([c2i[c] for c in tr_txt], dtype=torch.long)
    va_ids = torch.tensor([c2i[c] for c in va_txt], dtype=torch.long)

    real_even_plain = [" ".join(ws) for fid, lns in folios.items() if fmeta[fid]["Q"] in TEST_Q for _, ws in lns][:600]
    prompts = [f"<{fmeta[fid]['L']}{'0' if is_p0 else '1'}> " for fid, lns in folios.items() if fmeta[fid]["Q"] in TEST_Q for is_p0, _ in lns][:600]

    configs = [
        ("L4_300steps_T1.00", 4, 300),
        ("L4_1200steps_T1.00", 4, 1200),
        ("L6_1200steps_T1.00", 6, 1200),
    ]
    results = {}
    seq_len = 160
    for name, nlayer, steps in configs:
        t0 = time.time()
        torch.manual_seed(164)
        model = CausalCharLM(len(chars), d=192, nlayer=nlayer, nhead=6, seq_len=seq_len).to(DEVICE)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
        model.train()
        for step in range(steps):
            ix = torch.randint(0, len(tr_ids) - seq_len - 1, (32,))
            xb = torch.stack([tr_ids[i:i + seq_len] for i in ix]).to(DEVICE)
            yb = torch.stack([tr_ids[i + 1:i + seq_len + 1] for i in ix]).to(DEVICE)
            loss = F.cross_entropy(model(xb).reshape(-1, len(chars)), yb.reshape(-1))
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step()

        # Held-out BPC on Even Quires
        model.eval()
        val_losses = []
        with torch.no_grad():
            for st in range(0, min(len(va_ids) - seq_len - 1, 16000), seq_len):
                xb = va_ids[st:st + seq_len].unsqueeze(0).to(DEVICE)
                yb = va_ids[st + 1:st + seq_len + 1].unsqueeze(0).to(DEVICE)
                val_losses.append(F.cross_entropy(model(xb).reshape(-1, len(chars)), yb.reshape(-1)).item())
        val_bpc = round(float(np.mean(val_losses)) / math.log(2), 4)

        # Pure unbiased T = 1.00, lambda = 0.00 sampling (600 lines)
        syn_plain = []
        nl_id = c2i["\n"]
        with torch.no_grad():
            for b in range(0, len(prompts), 60):
                batch_p = prompts[b:b + 60]
                ctx = torch.tensor([[c2i[c] for c in p] for p in batch_p], dtype=torch.long, device=DEVICE)
                done = [False] * len(batch_p)
                for _ in range(72):
                    logits = model(ctx[:, -seq_len:])[:, -1, :]
                    probs = F.softmax(logits, dim=-1)
                    nxt = torch.multinomial(probs, 1)
                    ctx = torch.cat([ctx, nxt], dim=1)
                    for j in range(len(batch_p)):
                        if nxt[j, 0].item() == nl_id:
                            done[j] = True
                    if all(done):
                        break
                for j in range(len(batch_p)):
                    s = "".join(i2c[int(t)] for t in ctx[j].tolist())
                    body = s[len(batch_p[j]):].split("\n")[0].strip()
                    syn_plain.append(body)

        auroc = eval_cnn_5fold(real_even_plain, syn_plain, c2i)
        kl, top20, top10_under, top10_over = domino_kl_and_top20(real_even_plain, syn_plain)
        results[name] = {
            "n_layers": nlayer,
            "train_steps": steps,
            "val_even_bpc": val_bpc,
            "cnn_5fold_auroc": auroc,
            "cross_word_domino_kl_bits": kl,
            "top20_domino_mismatch_pairs": top20,
            "top10_underproduced_by_lm": top10_under,
            "top10_overproduced_by_lm": top10_over,
            "elapsed_sec": round(time.time() - t0, 1),
        }
        print(f"  {name}: BPC={val_bpc:.4f}, CNN_AUROC={auroc:.4f}, Domino_KL={kl:.4f}b ({results[name]['elapsed_sec']}s)")
    return results


def main():
    t0 = time.time()
    print(f"Running v7.3.0 Colab GPU Suite on {DEVICE}...")
    folios, fmeta = load_zl()

    print("\n[1] Recomputing Exp161A Formal Grammar with FIXED rand_j denominator...")
    ms_txt = "\n".join(" ".join(ws) for fid, lns in folios.items() for _, ws in lns)
    abc_txt = load_real_abc()
    smi_txt = load_real_smiles()
    mac_txt = load_macer_latin()
    exp161a_fixed = {
        "MS408_Voynich": compute_formal_grammar_fixed(ms_txt),
        "Real_Nottingham_ABC_Music": compute_formal_grammar_fixed(abc_txt),
        "Real_SMILES_Chemical_Notation": compute_formal_grammar_fixed(smi_txt),
        "Macer_Latin_Inflected_Real": compute_formal_grammar_fixed(mac_txt),
    }
    for k, v in exp161a_fixed.items():
        print(f"  {k}: SSM_BarRatio={v['ssm_bar_periodicity_ratio']}x (rand_j={v['ssm_rand_baseline_jaccard']}), NestMI={v['mean_nesting_excess_mi_d2_4']}b")

    print("\n[2] Running Exp164 Top-20 Domino Mismatch Pairs & 300->1200 Step Scaling...")
    exp164 = run_exp164_domino_audit(folios, fmeta)

    out = {
        "gpu_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "elapsed_sec": round(time.time() - t0, 1),
        "exp161A_formal_grammar_fixed_rand_j": exp161a_fixed,
        "exp164_domino_pairs_and_scaling": exp164,
    }
    out_p = Path("/content/ms408_colab_gpu_v730_domino_and_fixes.json") if Path("/content").exists() else Path("ms408_colab_gpu_v730_domino_and_fixes.json")
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nDONE in {out['elapsed_sec']}s -> {out_p}")


if __name__ == "__main__":
    main()
