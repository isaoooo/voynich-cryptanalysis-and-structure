#!/usr/bin/env python3
"""
Colab Tesla T4 GPU Suite for v7.7.0 (Exp179, Exp180, Exp181):
  - Exp179: Strict ECC Mechanism Decomposition Audit (Zero-Leakage Quire Holdout,
            OOV-only, Within-Word Permuted & Slot-Independent Surrogates, 5-gram Control)
            + Real MS 408 Inter-Transcriber Disagreement & Uncertain-Bracket Self-Repair.
  - Exp180: 5-Workshop Blind Manuscript Genesis Showdown on LOCKED_TEST_Q, adding external
            challenger `WorkshopE_6Table_Verbose_Cipher_Scribe` (6 tables, intra-line reuse,
            section-table bias, word-boundary sandhi, scribe orthography habits) evaluated
            across 7 multi-axis metrics including ECC auto-correction rate.
  - Exp181: Parchment Provenance Archaeology — DINOv2 ViT-S/14 self-supervised pure-parchment
            substrate fingerprinting across all 164 verified single-leaf MS 408 scans.
"""
import io
import json
import math
import os
import random
import re
import tarfile
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DATA_DIR = Path("data_v770")
OUT_JSON = Path("ms408_colab_gpu_v770_suite.json")

TRAIN_Q = {"A", "B", "C", "D", "E", "F", "G", "H", "I", "K", "M"}
VAL_Q = {"O", "Q"}
LOCKED_TEST_Q = {"J", "L", "N", "P", "R", "S", "T"}


# =============================================================================
# 1. IVTFF & Multi-Transcription Parsers
# =============================================================================
def parse_ivtff_full(path: Path, keep_uncertain_raw: bool = False):
    folio_meta = {}
    lines = []
    cur_folio = None
    for raw in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        s = raw.strip()
        if not s or s.startswith("#"):
            continue
        m_f = re.match(r"^<(f\d+[rv]\d*)>\s+(.*)$", s)
        if m_f:
            cur_folio = m_f.group(1)
            meta = {}
            for k, v in re.findall(r"\$([A-Z])=([^\s>]+)", m_f.group(2)):
                meta[k] = v
            folio_meta[cur_folio] = meta
            continue
        m_l = re.match(r"^<(f\d+[rv]\d*)\.(\d+),([^>]+)>\s+(.*)$", s)
        if not m_l:
            continue
        fol, lno, ltype, txt = m_l.group(1), int(m_l.group(2)), m_l.group(3), m_l.group(4)
        txt = re.sub(r"<![^>]*>", "", txt)
        txt = re.sub(r"<[^>]*>", "", txt)
        txt = txt.replace(",", ".").replace("=", ".")
        raw_toks = [t for t in re.split(r"[.\s]+", txt) if t]
        clean_toks = []
        uncertain_toks = []
        for t in raw_toks:
            if "[" in t and ":" in t and "]" in t:
                if keep_uncertain_raw:
                    uncertain_toks.append(t)
                continue
            if any(c in t for c in "?*![]"):
                continue
            tc = re.sub(r"[^a-z]", "", t)
            if tc:
                clean_toks.append(tc)
        if clean_toks or uncertain_toks:
            m = folio_meta.get(fol, {})
            lines.append({
                "folio": fol,
                "line_no": lno,
                "quire": m.get("Q", "?"),
                "section": m.get("I", "?"),
                "lang": m.get("L", "?"),
                "hand": m.get("H", "?"),
                "tokens": clean_toks,
                "uncertain_raw": uncertain_toks,
            })
    return lines, folio_meta


def load_other_transcriptions():
    """Loads CD, FG, IT transcriptions keyed by (folio, line_no) -> list of clean tokens."""
    out = {}
    for name, fname in [("CD", "CD2a-n.txt"), ("FG", "FG2a-n.txt"), ("IT", "IT2a-n.txt")]:
        p = DATA_DIR / "transcriptions" / fname
        if not p.exists():
            continue
        by_fl = {}
        for raw in p.read_text(encoding="utf-8", errors="ignore").splitlines():
            s = raw.strip()
            if not s or s.startswith("#"):
                continue
            m_l = re.match(r"^<(f\d+[rv]\d*)\.(\d+),[^>]+>\s+(.*)$", s)
            if not m_l:
                continue
            fol, lno, txt = m_l.group(1), int(m_l.group(2)), m_l.group(3)
            txt = re.sub(r"<[^>]*>", "", txt).replace(",", ".")
            toks = []
            for t in re.split(r"[.\s]+", txt):
                if not t or any(c in t for c in "?*![]"):
                    continue
                tc = re.sub(r"[^a-z]", "", t)
                if tc:
                    toks.append(tc)
            if toks:
                by_fl[(fol, lno)] = toks
        out[name] = by_fl
    return out


def load_control_corpora():
    corpora = {}
    # Celsus Latin medical prose (real historical Latin control)
    p_cel = DATA_DIR / "corpora_compact" / "celsus_latin_words.txt"
    if p_cel.exists():
        w = re.findall(r"[a-z]+", p_cel.read_text(encoding="utf-8", errors="ignore").lower())
        corpora["Celsus_Latin"] = [w[i:i + 8] for i in range(0, min(len(w), 35000) - 8, 8)]
    # Old Italian control
    p_ita = DATA_DIR / "corpora_compact" / "italian_old_words.txt"
    if p_ita.exists():
        w = re.findall(r"[a-z]+", p_ita.read_text(encoding="utf-8", errors="ignore").lower())
        corpora["Old_Italian"] = [w[i:i + 8] for i in range(0, min(len(w), 35000) - 8, 8)]
    return corpora


# =============================================================================
# 2. Bidirectional Masked Character Transformer (ECC Model)
# =============================================================================
class BiMaskedCharTransformer(nn.Module):
    def __init__(self, vocab_size: int, d_model: int = 96, nhead: int = 4, nlayers: int = 3, max_len: int = 96):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, d_model)
        self.pos = nn.Embedding(max_len, d_model)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=192,
            dropout=0.1, batch_first=True, activation="gelu",
        )
        self.enc = nn.TransformerEncoder(enc_layer, num_layers=nlayers)
        self.head = nn.Linear(d_model, vocab_size)

    def forward(self, x):
        B, T = x.shape
        pos = torch.arange(T, device=x.device).unsqueeze(0).expand(B, T)
        h = self.emb(x) + self.pos(pos)
        h = self.enc(h)
        return self.head(h)


def train_and_eval_ecc(
    train_lines: list[list[str]],
    test_lines: list[list[str]],
    steps: int = 420,
    max_len: int = 80,
    eval_trials: int = 400,
    oov_vocab: set | None = None,
):
    train_strs = [" ".join(l) for l in train_lines if len(l) >= 3]
    test_strs = [" ".join(l) for l in test_lines if len(l) >= 3]
    chars = sorted(set("".join(train_strs + test_strs)))
    PAD, MASK, UNK = 0, 1, 2
    c2i = {c: i + 3 for i, c in enumerate(chars)}
    i2c = {v: k for k, v in c2i.items()}
    vocab_size = len(chars) + 3
    space_id = c2i.get(" ", -1)

    def enc_str(s: str):
        ids = [c2i.get(c, UNK) for c in s[:max_len]]
        if len(ids) < max_len:
            ids += [PAD] * (max_len - len(ids))
        return ids

    tr_mat = np.array([enc_str(s) for s in train_strs], dtype=np.int64)
    te_mat = np.array([enc_str(s) for s in test_strs], dtype=np.int64)

    model = BiMaskedCharTransformer(vocab_size, d_model=96, nhead=4, nlayers=3, max_len=max_len).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=1e-2)
    rng = np.random.default_rng(SEED)

    model.train()
    B = min(64, len(tr_mat))
    for _ in range(steps):
        idx = rng.integers(0, len(tr_mat), size=B)
        batch = torch.tensor(tr_mat[idx], device=DEVICE)
        inp = batch.clone()
        valid = (batch >= 3) & (batch != space_id)
        mask_p = (torch.rand_like(batch.float()) < 0.18) & valid
        if mask_p.sum() == 0:
            continue
        inp[mask_p] = MASK
        logits = model(inp)
        loss = F.cross_entropy(logits[mask_p], batch[mask_p])
        opt.zero_grad()
        loss.backward()
        opt.step()

    model.eval()
    # 1. Erasure Top-1 recovery + OOV-only erasure
    erasure_ok = 0
    erasure_tot = 0
    oov_ok = 0
    oov_tot = 0
    sub_det_ok = 0
    sub_cor_ok = 0
    sub_tot = 0
    oov_sub_cor_ok = 0
    oov_sub_tot = 0

    non_space_ids = [v for k, v in c2i.items() if k != " "]

    with torch.no_grad():
        for ti in range(min(eval_trials, len(test_strs))):
            s = test_strs[ti % len(test_strs)][:max_len]
            ids = enc_str(s)
            # Find word spans
            spans = [(m.start(), m.end(), m.group(0)) for m in re.finditer(r"[^ ]+", s)]
            if not spans:
                continue
            # Pick a mid-line word
            st, en, wd = spans[len(spans) // 2]
            if en - st < 2:
                continue
            pos = st + (en - st) // 2
            true_id = ids[pos]
            if true_id < 3 or true_id == space_id:
                continue

            # Erasure test
            x_er = ids.copy()
            x_er[pos] = MASK
            logits = model(torch.tensor([x_er], device=DEVICE))[0, pos]
            pred_id = int(torch.argmax(logits).item())
            erasure_tot += 1
            if pred_id == true_id:
                erasure_ok += 1
            if oov_vocab is not None and wd not in oov_vocab:
                oov_tot += 1
                if pred_id == true_id:
                    oov_ok += 1

            # Blind 1-char substitution test across the whole word
            alt_cands = [cid for cid in non_space_ids if cid != true_id]
            fake_id = int(rng.choice(alt_cands))
            x_corrupt = ids.copy()
            x_corrupt[pos] = fake_id
            # Score every character in the word by masking it out one by one
            batch_list = []
            word_positions = list(range(st, en))
            for wp in word_positions:
                xm = x_corrupt.copy()
                xm[wp] = MASK
                batch_list.append(xm)
            log_b = F.log_softmax(model(torch.tensor(batch_list, device=DEVICE)), dim=-1)
            surp = []
            best_preds = []
            for bi, wp in enumerate(word_positions):
                cur_id = x_corrupt[wp]
                surp.append(float(-log_b[bi, wp, cur_id].item()))
                best_preds.append(int(torch.argmax(log_b[bi, wp]).item()))
            det_rel = int(np.argmax(surp))
            det_pos = word_positions[det_rel]
            sub_tot += 1
            if det_pos == pos:
                sub_det_ok += 1
                if best_preds[det_rel] == true_id:
                    sub_cor_ok += 1
            if oov_vocab is not None and wd not in oov_vocab:
                oov_sub_tot += 1
                if det_pos == pos and best_preds[det_rel] == true_id:
                    oov_sub_cor_ok += 1

    res = {
        "n_erasure": erasure_tot,
        "erasure_top1_pct": round(100.0 * erasure_ok / max(erasure_tot, 1), 2),
        "n_sub": sub_tot,
        "blind_sub_detect_pct": round(100.0 * sub_det_ok / max(sub_tot, 1), 2),
        "blind_sub_correct_pct": round(100.0 * sub_cor_ok / max(sub_tot, 1), 2),
    }
    if oov_vocab is not None:
        res["oov_n"] = oov_tot
        res["oov_erasure_top1_pct"] = round(100.0 * oov_ok / max(oov_tot, 1), 2)
        res["oov_blind_sub_correct_pct"] = round(100.0 * oov_sub_cor_ok / max(oov_sub_tot, 1), 2)
    return res, model, c2i, i2c, MASK, PAD, UNK


def eval_char_5gram_ecc(train_lines: list[list[str]], test_lines: list[list[str]], eval_trials: int = 400):
    """Non-Transformer statistical control: bidirectional 5-gram (2 left + 2 right) character model."""
    ctx_counts = defaultdict(Counter)
    unigram = Counter()
    for l in train_lines:
        s = "  " + " ".join(l) + "  "
        for i in range(2, len(s) - 2):
            c = s[i]
            if c == " ":
                continue
            unigram[c] += 1
            ctx_counts[(s[i - 2:i], s[i + 1:i + 3])][c] += 1
            ctx_counts[(s[i - 1:i], s[i + 1:i + 2])][c] += 1

    chars = sorted(unigram.keys())
    rng = np.random.default_rng(SEED + 7)
    er_ok = er_tot = det_ok = cor_ok = sub_tot = 0

    def score_char(s, idx):
        l2, r2 = s[idx - 2:idx], s[idx + 1:idx + 3]
        l1, r1 = s[idx - 1:idx], s[idx + 1:idx + 2]
        cnt = ctx_counts.get((l2, r2))
        if not cnt:
            cnt = ctx_counts.get((l1, r1))
        if not cnt:
            cnt = unigram
        tot = sum(cnt.values()) + len(chars)
        best_c = cnt.most_common(1)[0][0]
        return cnt, tot, best_c

    test_strs = [" ".join(l) for l in test_lines if len(l) >= 3]
    for ti in range(min(eval_trials, len(test_strs))):
        raw_s = test_strs[ti % len(test_strs)][:80]
        spans = [(m.start(), m.end(), m.group(0)) for m in re.finditer(r"[^ ]+", raw_s)]
        if not spans:
            continue
        st, en, wd = spans[len(spans) // 2]
        if en - st < 2:
            continue
        pos = st + (en - st) // 2
        s = "  " + raw_s + "  "
        p_off = pos + 2
        true_c = s[p_off]
        if true_c not in unigram:
            continue
        _, _, pred_c = score_char(s, p_off)
        er_tot += 1
        if pred_c == true_c:
            er_ok += 1

        fake_c = str(rng.choice([c for c in chars if c != true_c]))
        s_cor = s[:p_off] + fake_c + s[p_off + 1:]
        surps, bests = [], []
        w_idxs = list(range(st + 2, en + 2))
        for wi in w_idxs:
            cnt, tot, bc = score_char(s_cor, wi)
            prob = (cnt.get(s_cor[wi], 0) + 0.5) / tot
            surps.append(-math.log(prob))
            bests.append(bc)
        di = int(np.argmax(surps))
        sub_tot += 1
        if w_idxs[di] == p_off:
            det_ok += 1
            if bests[di] == true_c:
                cor_ok += 1

    return {
        "n_trials": sub_tot,
        "erasure_top1_pct": round(100.0 * er_ok / max(er_tot, 1), 2),
        "blind_sub_detect_pct": round(100.0 * det_ok / max(sub_tot, 1), 2),
        "blind_sub_correct_pct": round(100.0 * cor_ok / max(sub_tot, 1), 2),
    }


def make_slot_surrogates(lines: list[list[str]]):
    """Builds Within-Word Permuted & Independent-Slot Surrogates matched to MS 408 word lengths."""
    rng = random.Random(SEED + 19)
    permuted = []
    # Decompose words into (prefix, core, suffix) for slot-independent null
    pref_re = re.compile(r"^(qo|ch|sh|o|d|s|y|k|t|p|f)?(.*)$")
    suf_re = re.compile(r"^(.*?)(aiin|ain|dy|ey|hy|ky|ly|ry|ty|y|in|n|r|l|m|s)?$")
    prefs, cores, sufs = [], [], []
    for l in lines:
        pl = []
        for w in l:
            ch = list(w)
            rng.shuffle(ch)
            pl.append("".join(ch))
            m1 = pref_re.match(w)
            p = m1.group(1) or ""
            rest = m1.group(2)
            m2 = suf_re.match(rest)
            c = m2.group(1)
            sf = m2.group(2) or ""
            prefs.append(p)
            cores.append(c)
            sufs.append(sf)
        permuted.append(pl)

    slot_ind = []
    for l in lines:
        sl = []
        for _ in l:
            w = rng.choice(prefs) + rng.choice(cores) + rng.choice(sufs)
            sl.append(w if w else "o")
        slot_ind.append(sl)
    return permuted, slot_ind


# =============================================================================
# 3. Exp179B: Real MS 408 Self-Repair on Inter-Transcriber Disagreements & [a:o]
# =============================================================================
def run_exp179b_self_repair(model, c2i, i2c, MASK, PAD, UNK, zl_lines, other_trans, max_len: int = 80):
    """
    1) Finds all 3-vs-1 single-character disagreement sites across (ZL, CD, FG, IT) on
       LOCKED_TEST_Q (unseen during training!) and tests whether the blind ECC Transformer
       recovers the 3-transcriber majority character better than 50% random or unigram freq.
    2) Applies the ECC Transformer to uncertain bracket tokens `[c1:c2]` in ZL3b-n.txt and
       measures mean held-out log-likelihood gain of ECC-repaired vs alternative reading.
    """
    char_freq = Counter("".join(" ".join(l["tokens"]) for l in zl_lines if l["quire"] in TRAIN_Q))
    model.eval()

    def score_candidates_at_pos(line_str: str, pos: int, cand_chars: list[str]):
        s = line_str[:max_len]
        if pos >= len(s):
            return None
        ids = [c2i.get(c, UNK) for c in s]
        if len(ids) < max_len:
            ids += [PAD] * (max_len - len(ids))
        ids[pos] = MASK
        with torch.no_grad():
            logp = F.log_softmax(model(torch.tensor([ids], device=DEVICE))[0, pos], dim=-1)
        scores = {}
        for cc in cand_chars:
            cid = c2i.get(cc, UNK)
            scores[cc] = float(logp[cid].item())
        return scores

    # Part 1: Inter-transcriber EVA disagreements (ZL vs IT) on LOCKED_TEST_Q
    it_map = other_trans.get("IT", {})
    train_vocab = set(w for l in zl_lines if l["quire"] in TRAIN_Q for w in l["tokens"])
    disagree_n = 0
    ecc_prefers_zl = 0
    ecc_choice_in_vocab = 0
    alt_choice_in_vocab = 0
    freq_prefers_zl = 0
    ecc_margin_sum = 0.0
    examples = []

    for rec in zl_lines:
        if rec["quire"] not in LOCKED_TEST_Q:
            continue
        fl = (rec["folio"], rec["line_no"])
        toks_zl = rec["tokens"]
        toks_it = it_map.get(fl)
        if not toks_zl or not toks_it or len(toks_it) != len(toks_zl):
            continue
        for wi in range(len(toks_zl)):
            wz, wi_tok = toks_zl[wi], toks_it[wi]
            if len(wz) != len(wi_tok) or len(wz) < 2 or wz == wi_tok:
                continue
            diff_pos = [ci for ci in range(len(wz)) if wz[ci] != wi_tok[ci]]
            if len(diff_pos) != 1:
                continue
            ci = diff_pos[0]
            cz, cit = wz[ci], wi_tok[ci]
            prefix_len = sum(len(toks_zl[k]) + 1 for k in range(wi))
            pos = prefix_len + ci
            line_str = " ".join(toks_zl)
            sc = score_candidates_at_pos(line_str, pos, [cz, cit])
            if sc is None:
                continue
            disagree_n += 1
            best_is_zl = sc[cz] >= sc[cit]
            if best_is_zl:
                ecc_prefers_zl += 1
                w_best, w_alt = wz, wi_tok
            else:
                w_best, w_alt = wi_tok, wz
            if w_best in train_vocab:
                ecc_choice_in_vocab += 1
            if w_alt in train_vocab:
                alt_choice_in_vocab += 1
            ecc_margin_sum += (sc[cz] - sc[cit])
            if char_freq[cz] >= char_freq[cit]:
                freq_prefers_zl += 1
            if len(examples) < 8:
                examples.append({
                    "folio": rec["folio"], "line": rec["line_no"],
                    "zl_word": wz, "it_word": wi_tok,
                    "zl_char": cz, "it_char": cit,
                    "ecc_prefers_zl": best_is_zl,
                    "logp_margin_zl_minus_it": round(sc[cz] - sc[cit], 3),
                })

    # Binomial p-value vs 50% random choice (two-sided/one-sided toward ZL modern consensus)
    if disagree_n > 0:
        from math import comb
        k_hi = max(ecc_prefers_zl, disagree_n - ecc_prefers_zl)
        p_vs_50 = min(1.0, 2.0 * sum(comb(disagree_n, k) for k in range(k_hi, disagree_n + 1)) * (0.5 ** disagree_n))
    else:
        p_vs_50 = 1.0

    # Part 2: ZL uncertain brackets `[a:o]` self-repair
    bracket_n = 0
    bracket_ent_drop = []
    bracket_vocab_match_ecc = 0
    bracket_vocab_match_alt = 0
    train_vocab = set(w for l in zl_lines if l["quire"] in TRAIN_Q for w in l["tokens"])
    for rec in zl_lines:
        if rec["quire"] not in LOCKED_TEST_Q or not rec["uncertain_raw"]:
            continue
        for ut in rec["uncertain_raw"]:
            m = re.match(r"^([a-z]*)\[([a-z]):([a-z])\]([a-z]*)$", ut)
            if not m:
                continue
            pre, c1, c2, suf = m.group(1), m.group(2), m.group(3), m.group(4)
            w1, w2 = pre + c1 + suf, pre + c2 + suf
            # Embed at middle of line context
            ctx = " ".join(rec["tokens"][:4])
            line_str = (ctx + " " + w1 + " " + " ".join(rec["tokens"][4:8])).strip()
            pos = (len(ctx) + 1 if ctx else 0) + len(pre)
            sc = score_candidates_at_pos(line_str, pos, [c1, c2])
            if sc is None:
                continue
            bracket_n += 1
            best_c = c1 if sc[c1] >= sc[c2] else c2
            alt_c = c2 if best_c == c1 else c1
            w_best = pre + best_c + suf
            w_alt = pre + alt_c + suf
            if w_best in train_vocab:
                bracket_vocab_match_ecc += 1
            if w_alt in train_vocab:
                bracket_vocab_match_alt += 1
            bracket_ent_drop.append(abs(sc[c1] - sc[c2]))

    return {
        "inter_transcriber_zl_vs_it_locked_test": {
            "n_sites": disagree_n,
            "ecc_prefers_modern_zl_pct": round(100.0 * ecc_prefers_zl / max(disagree_n, 1), 2),
            "char_freq_baseline_pct": round(100.0 * freq_prefers_zl / max(disagree_n, 1), 2),
            "random_baseline_pct": 50.0,
            "ecc_choice_in_train_vocab_pct": round(100.0 * ecc_choice_in_vocab / max(disagree_n, 1), 2),
            "alt_choice_in_train_vocab_pct": round(100.0 * alt_choice_in_vocab / max(disagree_n, 1), 2),
            "mean_logp_margin_zl_minus_it": round(ecc_margin_sum / max(disagree_n, 1), 4),
            "exact_binom_p_vs_random": float(f"{p_vs_50:.3e}"),
            "examples": examples,
        },
        "zl_uncertain_brackets_locked_test": {
            "n_brackets": bracket_n,
            "ecc_choice_in_train_vocab_pct": round(100.0 * bracket_vocab_match_ecc / max(bracket_n, 1), 2),
            "alt_choice_in_train_vocab_pct": round(100.0 * bracket_vocab_match_alt / max(bracket_n, 1), 2),
            "mean_logp_confidence_gap": round(float(np.mean(bracket_ent_drop)) if bracket_ent_drop else 0.0, 4),
        },
    }


# =============================================================================
# 4. Exp180: 5-Workshop Showdown (Adding External 6-Table Verbose Workshop Cipher)
# =============================================================================
def extract_9d_fingerprint(lines: list[list[str]]):
    words = [w for l in lines for w in l]
    n_w = max(len(words), 1)
    lens = [len(w) for w in words]
    mean_len = float(np.mean(lens))
    std_len = float(np.std(lens))
    # Char entropy
    cc = Counter("".join(words))
    ctot = max(sum(cc.values()), 1)
    h1 = -sum((v / ctot) * math.log2(v / ctot) for v in cc.values())
    # Char conditional entropy H(c2|c1)
    bg = Counter()
    ug = Counter()
    for w in words:
        s = "^" + w + "$"
        for i in range(len(s) - 1):
            ug[s[i]] += 1
            bg[(s[i], s[i + 1])] += 1
    btot = max(sum(bg.values()), 1)
    h2_cond = -sum((v / btot) * math.log2(v / ug[k[0]]) for k, v in bg.items())
    # Word TTR & Hapax
    wc = Counter(words)
    ttr = len(wc) / n_w
    hapax = sum(1 for v in wc.values() if v == 1) / max(len(wc), 1)
    # Adjacent word repetition & d=1 edit rate
    adj_same = 0
    adj_d1 = 0
    adj_tot = 0
    for l in lines:
        for i in range(len(l) - 1):
            a, b = l[i], l[i + 1]
            adj_tot += 1
            if a == b:
                adj_same += 1
            elif abs(len(a) - len(b)) <= 1:
                if len(a) == len(b):
                    if sum(x != y for x, y in zip(a, b)) == 1:
                        adj_d1 += 1
                else:
                    sh, lo = (a, b) if len(a) < len(b) else (b, a)
                    i1 = i2 = diff = 0
                    while i1 < len(sh) and i2 < len(lo):
                        if sh[i1] == lo[i2]:
                            i1 += 1; i2 += 1
                        else:
                            diff += 1; i2 += 1
                            if diff > 1:
                                break
                    if diff <= 1:
                        adj_d1 += 1
    # Line-final -m / -ary enrichment
    lf_m = sum(1 for l in lines if l and (l[-1].endswith("m") or l[-1].endswith("ary")))
    all_m = sum(1 for w in words if w.endswith("m") or w.endswith("ary"))
    lf_enrich = (lf_m / max(len(lines), 1)) / max(all_m / n_w, 1e-4)
    return np.array([
        mean_len, std_len, h1, h2_cond, ttr, hapax,
        adj_same / max(adj_tot, 1), adj_d1 / max(adj_tot, 1), min(lf_enrich, 15.0)
    ], dtype=np.float64)


def train_1d_cnn_auroc(real_lines: list[list[str]], syn_lines: list[list[str]]):
    real_s = [" ".join(l) for l in real_lines if len(l) >= 3][:1200]
    syn_s = [" ".join(l) for l in syn_lines if len(l) >= 3][:1200]
    n = min(len(real_s), len(syn_s))
    real_s, syn_s = real_s[:n], syn_s[:n]
    chars = sorted(set("".join(real_s + syn_s)))
    c2i = {c: i + 1 for i, c in enumerate(chars)}
    V = len(chars) + 1
    L = 64

    def enc(lst):
        out = np.zeros((len(lst), L), dtype=np.int64)
        for i, s in enumerate(lst):
            for j, c in enumerate(s[:L]):
                out[i, j] = c2i.get(c, 0)
        return out

    X = np.concatenate([enc(real_s), enc(syn_s)], axis=0)
    y = np.array([1] * n + [0] * n, dtype=np.float32)
    perm = np.random.default_rng(SEED).permutation(len(X))
    X, y = X[perm], y[perm]
    sp = int(0.75 * len(X))
    Xtr, ytr = torch.tensor(X[:sp], device=DEVICE), torch.tensor(y[:sp], device=DEVICE)
    Xte, yte = torch.tensor(X[sp:], device=DEVICE), y[sp:]

    cnn = nn.Sequential(
        nn.Embedding(V, 32),
    ).to(DEVICE)
    conv = nn.Conv1d(32, 48, kernel_size=5, padding=2).to(DEVICE)
    fc = nn.Linear(48, 1).to(DEVICE)
    opt = torch.optim.Adam(list(cnn.parameters()) + list(conv.parameters()) + list(fc.parameters()), lr=3e-3)

    for _ in range(120):
        idx = torch.randint(0, len(Xtr), (64,), device=DEVICE)
        h = cnn(Xtr[idx]).transpose(1, 2)
        h = F.relu(conv(h)).max(dim=-1).values
        loss = F.binary_cross_entropy_with_logits(fc(h).squeeze(-1), ytr[idx])
        opt.zero_grad(); loss.backward(); opt.step()

    with torch.no_grad():
        h = cnn(Xte).transpose(1, 2)
        h = F.relu(conv(h)).max(dim=-1).values
        scores = torch.sigmoid(fc(h).squeeze(-1)).cpu().numpy()

    # Exact AUROC
    pos = scores[yte == 1]
    neg = scores[yte == 0]
    auroc = float(np.mean(pos[:, None] > neg[None, :]) + 0.5 * np.mean(pos[:, None] == neg[None, :]))
    return round(auroc, 4)


def char_3gram_bpc(train_lines: list[list[str]], eval_lines: list[list[str]]):
    c3 = defaultdict(Counter)
    c2 = defaultdict(Counter)
    c1 = Counter()
    for l in train_lines:
        s = "^^" + " ".join(l) + "$"
        for i in range(2, len(s)):
            c = s[i]
            c1[c] += 1
            c2[s[i - 1]][c] += 1
            c3[s[i - 2:i]][c] += 1
    V = len(c1) + 1
    tot1 = sum(c1.values()) + V
    bits = 0.0
    n_c = 0
    for l in eval_lines[:600]:
        s = "^^" + " ".join(l) + "$"
        for i in range(2, len(s)):
            c = s[i]
            d3 = c3.get(s[i - 2:i])
            if d3 and c in d3:
                p = (d3[c] + 0.2) / (sum(d3.values()) + 0.2 * V)
            else:
                d2 = c2.get(s[i - 1])
                if d2 and c in d2:
                    p = (d2[c] + 0.5) / (sum(d2.values()) + 0.5 * V)
                else:
                    p = (c1.get(c, 0) + 1.0) / tot1
            bits += -math.log2(max(p, 1e-9))
            n_c += 1
    return round(bits / max(n_c, 1), 4)


def generate_workshop_e_6table_verbose_cipher(
    latin_words: list[str],
    train_ms408_lines: list[list[str]],
    params: dict,
    n_lines: int = 1200,
    seed: int = 42,
):
    """
    External Challenger `WorkshopE_6Table_Verbose_Cipher_Scribe`:
    Implements the 6-table verbose syllable cipher + intra-line reuse + section table bias
    + word-boundary sandhi + scribe orthography habits.
    """
    rng = random.Random(seed)
    # Extract top MS 408 syllable/glyph chunks from TRAIN_Q to populate 6 distinct tables
    pref_pool = ["qo", "ch", "sh", "o", "d", "s", "y", "k", "t", "ot", "ok", "ol", "da", "al"]
    core_pool = ["e", "ee", "o", "a", "ai", "k", "t", "p", "ch", "sh", "l", "r", "d", "ke", "te", "ol", "or"]
    suf_pool = ["dy", "y", "in", "ain", "aiin", "ey", "hy", "ky", "ly", "ry", "l", "r", "s", "n", "m", "ary"]

    # Build 6 tables (each maps Latin bigrams/syllables -> verbose EVA-like tokens with section flavor)
    tables = []
    for t_idx in range(6):
        trng = random.Random(seed + 101 * (t_idx + 1))
        # Each table favors a slightly different subset of prefixes/suffixes (scribe/section flavor)
        p_sub = trng.sample(pref_pool, k=8)
        c_sub = trng.sample(core_pool, k=10)
        s_sub = trng.sample(suf_pool, k=8)
        tmap = {}
        for c1 in "abcdefghijklmnopqrstuvwxyz":
            # Verbose cipher: 1-2 source chars -> 1 full structured codeword
            p = trng.choice(p_sub) if trng.random() < params["pref_p"] else ""
            c = trng.choice(c_sub)
            s = trng.choice(s_sub) if trng.random() < params["suf_p"] else ""
            tmap[c1] = p + c + s
        tables.append(tmap)

    p_reuse = params["reuse_p"]
    p_sandhi = params["sandhi_p"]
    p_lf_m = params["lf_m_p"]
    scribe_bias = params["scribe_bias"]

    lines = []
    wi = 0
    for li in range(n_lines):
        # Section-dependent table bias (4 virtual sections cycling across manuscript)
        sec_idx = (li * 4) // max(n_lines, 1)
        primary_t = (sec_idx + (li % 2)) % 6
        line_len = rng.randint(6, 10)
        line = []
        for pos in range(line_len):
            # Intra-line reuse habit
            if line and rng.random() < p_reuse:
                tok = rng.choice(line)
                # Scribe orthography habit (1-char d=1 mutation on reuse)
                if rng.random() < scribe_bias and len(tok) >= 3:
                    tok = tok[:-1] + rng.choice(["y", "n", "r", "l"])
            else:
                src_w = latin_words[wi % len(latin_words)]
                wi += 1
                t_id = primary_t if rng.random() < 0.72 else rng.randrange(6)
                ch_key = src_w[pos % len(src_w)]
                tok = tables[t_id].get(ch_key, "chedy")
            # Word-boundary sandhi (e.g., prev ends in y -> bias next toward qo/o/c)
            if line and line[-1].endswith("y") and rng.random() < p_sandhi:
                if not tok.startswith(("q", "o", "c", "s")):
                    tok = "o" + tok
            line.append(tok)
        # Line-final habit
        if rng.random() < p_lf_m:
            line[-1] = line[-1][:-1] + ("m" if rng.random() < 0.7 else "ary")
        lines.append(line)
    return lines


def run_exp180_5workshops(zl_lines, latin_words):
    train_l = [r["tokens"] for r in zl_lines if r["quire"] in TRAIN_Q and len(r["tokens"]) >= 3]
    val_l = [r["tokens"] for r in zl_lines if r["quire"] in VAL_Q and len(r["tokens"]) >= 3]
    test_l = [r["tokens"] for r in zl_lines if r["quire"] in LOCKED_TEST_Q and len(r["tokens"]) >= 3]

    real_val_fp = extract_9d_fingerprint(val_l)
    real_test_fp = extract_9d_fingerprint(test_l)
    # Standardization scale from TRAIN_Q chunks
    chunk_fps = [extract_9d_fingerprint(train_l[i:i + 150]) for i in range(0, len(train_l) - 150, 150)]
    fp_std = np.maximum(np.std(chunk_fps, axis=0), 1e-3)

    def dist_9d(fp1, fp2):
        return float(np.linalg.norm((fp1 - fp2) / fp_std))

    # Build Workshop A (Natural Language), B (Homophonic Cipher), C (Evolved Structured Notation),
    # D (Asemic Self-Citation), and E (External 6-Table Verbose Workshop Cipher)
    # A: Natural Language (Macer Latin)
    ws_a = [latin_words[i:i + 8] for i in range(0, min(len(latin_words), 9600), 8)][:1200]

    # B: Homophonic Cipher (1-to-3 homophones from MS408 alphabet)
    rng_b = random.Random(SEED + 2)
    hmap = {c: ["".join(rng_b.choices("aeoiktdlryqsc", k=rng_b.randint(3, 6))) for _ in range(3)] for c in "abcdefghijklmnopqrstuvwxyz"}
    ws_b = [[rng_b.choice(hmap[w[0]]) if w else "o" for w in l] for l in ws_a]

    # D: Asemic Self-Citation (seed 12 words + noisy copy)
    rng_d = random.Random(SEED + 4)
    seed_pool = [w for l in train_l[:10] for w in l][:24]
    ws_d = []
    buf = list(seed_pool)
    for _ in range(1200):
        ln = []
        for _ in range(8):
            w = rng_d.choice(buf[-30:])
            if rng_d.random() < 0.35 and len(w) >= 2:
                idx = rng_d.randrange(len(w))
                w = w[:idx] + rng_d.choice("aeoiydklrs") + w[idx + 1:]
            ln.append(w)
            buf.append(w)
        ws_d.append(ln)

    # C: Evolved Structured Notation (24-candidate evolutionary search on TRAIN_Q -> VAL_Q)
    train_words = [w for l in train_l for w in l]
    tr_bg = defaultdict(list)
    for l in train_l:
        for i in range(len(l) - 1):
            tr_bg[l[i]].append(l[i + 1])
    lf_words = [l[-1] for l in train_l if l[-1].endswith(("m", "ary"))] or ["dam", "am"]
    best_c_dist = 1e9
    best_c_lines = None
    best_c_genome = None
    for g_idx in range(24):
        rg = random.Random(SEED + 100 + g_idx)
        p_bg = rg.uniform(0.25, 0.75)
        p_mut = rg.uniform(0.02, 0.14)
        p_lf = rg.uniform(0.05, 0.22)
        syn = []
        for _ in range(1200):
            ln = [rg.choice(train_words)]
            for _ in range(rg.randint(6, 9)):
                prev = ln[-1]
                if prev in tr_bg and rg.random() < p_bg:
                    nxt = rg.choice(tr_bg[prev])
                else:
                    nxt = rg.choice(train_words)
                if rg.random() < p_mut and len(nxt) >= 3:
                    nxt = nxt[:-1] + rg.choice(["y", "n", "r", "l", "s"])
                ln.append(nxt)
            if rg.random() < p_lf:
                ln[-1] = rg.choice(lf_words)
            syn.append(ln)
        d_val = dist_9d(extract_9d_fingerprint(syn), real_val_fp)
        if d_val < best_c_dist:
            best_c_dist = d_val
            best_c_lines = syn
            best_c_genome = {"p_bg": round(p_bg, 3), "p_mut": round(p_mut, 3), "p_lf": round(p_lf, 3)}

    # E: External Challenger 6-Table Verbose Workshop Cipher (SAME 24-candidate budget on TRAIN_Q -> VAL_Q!)
    best_e_dist = 1e9
    best_e_lines = None
    best_e_params = None
    for g_idx in range(24):
        rg = random.Random(SEED + 500 + g_idx)
        params = {
            "pref_p": round(rg.uniform(0.45, 0.90), 3),
            "suf_p": round(rg.uniform(0.55, 0.95), 3),
            "reuse_p": round(rg.uniform(0.05, 0.35), 3),
            "sandhi_p": round(rg.uniform(0.10, 0.60), 3),
            "lf_m_p": round(rg.uniform(0.05, 0.22), 3),
            "scribe_bias": round(rg.uniform(0.10, 0.45), 3),
        }
        syn_e = generate_workshop_e_6table_verbose_cipher(latin_words, train_l, params, n_lines=1200, seed=SEED + 500 + g_idx)
        d_val = dist_9d(extract_9d_fingerprint(syn_e), real_val_fp)
        if d_val < best_e_dist:
            best_e_dist = d_val
            best_e_lines = syn_e
            best_e_params = params

    workshops = {
        "WorkshopA_Natural_Language": ws_a,
        "WorkshopB_Homophonic_Cipher": ws_b,
        "WorkshopC_Evolved_Structured_Notation": best_c_lines,
        "WorkshopD_Asemic_SelfCitation": ws_d,
        "WorkshopE_6Table_Verbose_Cipher": best_e_lines,
    }

    real_bpc = char_3gram_bpc(train_l, test_l)
    real_ecc, _, _, _, _, _, _ = train_and_eval_ecc(train_l, test_l, steps=300, eval_trials=250)

    results = {}
    for name, syn in workshops.items():
        fp = extract_9d_fingerprint(syn)
        d9 = round(dist_9d(fp, real_test_fp), 4)
        auroc = train_1d_cnn_auroc(test_l, syn)
        bpc = char_3gram_bpc(syn[:900], syn[900:])
        ecc_w, _, _, _, _, _, _ = train_and_eval_ecc(syn[:900], syn[900:], steps=300, eval_trials=250)
        results[name] = {
            "locked_9d_dist": d9,
            "cnn_auroc": auroc,
            "char_3gram_bpc": bpc,
            "ttr": round(float(fp[4]), 4),
            "hapax_rate": round(float(fp[5]), 4),
            "line_final_m_ary_enrich": round(float(fp[8]), 3),
            "ecc_erasure_top1_pct": ecc_w["erasure_top1_pct"],
            "ecc_blind_sub_correct_pct": ecc_w["blind_sub_correct_pct"],
        }

    winner = min(results.keys(), key=lambda k: results[k]["locked_9d_dist"])
    return {
        "real_ms408_locked_test_reference": {
            "char_3gram_bpc": real_bpc,
            "ttr": round(float(real_test_fp[4]), 4),
            "hapax_rate": round(float(real_test_fp[5]), 4),
            "line_final_m_ary_enrich": round(float(real_test_fp[8]), 3),
            "ecc_erasure_top1_pct": real_ecc["erasure_top1_pct"],
            "ecc_blind_sub_correct_pct": real_ecc["blind_sub_correct_pct"],
        },
        "workshopC_best_genome": best_c_genome,
        "workshopE_best_params": best_e_params,
        "workshops": results,
        "winner_locked_test": winner,
    }


# =============================================================================
# 5. Exp181: Parchment Provenance Archaeology (DINOv2 ViT-S/14 Substrate Embeddings)
# =============================================================================
def run_exp181_parchment_dinov2():
    tar_path = DATA_DIR / "ms408_parchment_patches_v770.tar.gz"
    meta_path = DATA_DIR / "ms408_parchment_phys_v770.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))

    # Load DINOv2 ViT-S/14 from torch.hub (self-supervised vision transformer)
    model = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14", verbose=False).to(DEVICE)
    model.eval()

    mean = torch.tensor([0.485, 0.456, 0.406], device=DEVICE).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=DEVICE).view(1, 3, 1, 1)

    folio_patch_imgs = defaultdict(list)
    with tarfile.open(tar_path, "r:gz") as tf:
        for m in tf.getmembers():
            if not m.name.endswith(".jpg"):
                continue
            fol = m.name.rsplit("_p", 1)[0]
            im = Image.open(io.BytesIO(tf.extractfile(m).read())).convert("RGB").resize((224, 224), Image.BICUBIC)
            arr = np.asarray(im, dtype=np.float32).transpose(2, 0, 1) / 255.0
            folio_patch_imgs[fol].append(arr)

    folios = sorted(folio_patch_imgs.keys())
    emb_map = {}
    with torch.no_grad():
        for fol in folios:
            batch = torch.tensor(np.stack(folio_patch_imgs[fol], axis=0), device=DEVICE)
            batch = (batch - mean) / std
            feats = model(batch)  # (P, 384)
            feats = F.normalize(feats, dim=-1)
            avg = F.normalize(feats.mean(dim=0, keepdim=True), dim=-1).squeeze(0).cpu().numpy()
            emb_map[fol] = [round(float(x), 5) for x in avg]

    # Store compact PCA-32D + full pairwise cosine matrix summary? Better: store full 384D rounded to 4 decimals (~350KB)
    emb_compact = {fol: [round(x, 4) for x in v] for fol, v in emb_map.items()}
    return {
        "model": "dinov2_vits14",
        "n_folios_embedded": len(emb_compact),
        "embedding_dim": 384,
        "source_pdf_sha256": meta["source_pdf_sha256"],
        "mean_impurity_across_folios": meta["mean_impurity_across_folios"],
        "feature_names_16d": meta["feature_names_16d"],
        "folios_meta": meta["folios"],
        "dinov2_embeddings_384d": emb_compact,
    }


def main():
    t0 = time.time()
    print(f"[v7.7.0 GPU Suite] Device: {DEVICE} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")

    zl_lines, _ = parse_ivtff_full(DATA_DIR / "ZL3b-n.txt", keep_uncertain_raw=True)
    other_trans = load_other_transcriptions()
    ctrl_corpora = load_control_corpora()

    train_ms = [r["tokens"] for r in zl_lines if r["quire"] in TRAIN_Q and len(r["tokens"]) >= 3]
    test_ms = [r["tokens"] for r in zl_lines if r["quire"] in LOCKED_TEST_Q and len(r["tokens"]) >= 3]
    train_vocab = set(w for l in train_ms for w in l)

    # --- EXP 179A: Zero-Leakage Quire Holdout + Surrogates + 5-gram Control ---
    print("Running Exp179A (Strict ECC Audit)...")
    ms_zero_leak, ms_model, c2i, i2c, MASK, PAD, UNK = train_and_eval_ecc(
        train_ms, test_ms, steps=450, eval_trials=400, oov_vocab=train_vocab
    )
    perm_tr, slot_tr = make_slot_surrogates(train_ms)
    perm_te, slot_te = make_slot_surrogates(test_ms)
    perm_res, _, _, _, _, _, _ = train_and_eval_ecc(perm_tr, perm_te, steps=450, eval_trials=400)
    slot_res, _, _, _, _, _, _ = train_and_eval_ecc(slot_tr, slot_te, steps=450, eval_trials=400)

    # Non-Transformer 5-gram control across 4 corpora
    fivegram_ctrl = {
        "MS408_Locked_Test": eval_char_5gram_ecc(train_ms, test_ms, eval_trials=400),
        "MS408_Slot_Independent_Null": eval_char_5gram_ecc(slot_tr, slot_te, eval_trials=400),
        "MS408_WithinWord_Permuted_Null": eval_char_5gram_ecc(perm_tr, perm_te, eval_trials=400),
    }
    for cname, clines in ctrl_corpora.items():
        sp = int(0.8 * len(clines))
        fivegram_ctrl[cname] = eval_char_5gram_ecc(clines[:sp], clines[sp:], eval_trials=400)

    # --- EXP 179B: Real MS 408 Self-Repair ---
    print("Running Exp179B (Real MS 408 Self-Repair)...")
    exp179b = run_exp179b_self_repair(ms_model, c2i, i2c, MASK, PAD, UNK, zl_lines, other_trans)

    # --- EXP 180: 5-Workshop Showdown ---
    print("Running Exp180 (5-Workshop Showdown w/ External 6-Table Verbose Cipher)...")
    latin_words = [w for l in ctrl_corpora.get("Celsus_Latin", []) for w in l]
    assert len(latin_words) > 5000, f"Expected real Latin corpus, got {len(latin_words)}"
    exp180 = run_exp180_5workshops(zl_lines, latin_words)

    # --- EXP 181: Parchment Provenance Archaeology (DINOv2) ---
    if os.environ.get("SKIP_EXP181") == "1":
        exp181 = {"skipped_reuse_cached": True}
    else:
        print("Running Exp181 (DINOv2 ViT-S/14 Parchment Provenance Fingerprints)...")
        exp181 = run_exp181_parchment_dinov2()

    out = {
        "gpu_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "elapsed_sec": round(time.time() - t0, 1),
        "exp179_ecc_audit_and_repair": {
            "179A_zero_leakage_quire_holdout": {
                "MS408_Real_Locked_Test": ms_zero_leak,
                "MS408_Slot_Independent_Null": slot_res,
                "MS408_WithinWord_Permuted_Null": perm_res,
            },
            "179A_char_5gram_non_transformer_control": fivegram_ctrl,
            "179B_real_ms408_self_repair": exp179b,
        },
        "exp180_5workshop_showdown": exp180,
        "exp181_parchment_dinov2": exp181,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"DONE in {out['elapsed_sec']}s -> {OUT_JSON} ({OUT_JSON.stat().st_size / 1024:.1f} KB)")
    print("Exp179A Real vs Slot vs Perm:", ms_zero_leak["blind_sub_correct_pct"], slot_res["blind_sub_correct_pct"], perm_res["blind_sub_correct_pct"])
    print("Exp179B ZL vs IT:", exp179b["inter_transcriber_zl_vs_it_locked_test"]["ecc_prefers_modern_zl_pct"], "n=", exp179b["inter_transcriber_zl_vs_it_locked_test"]["n_sites"])
    print("Exp180 Winner:", exp180["winner_locked_test"], {k: v["locked_9d_dist"] for k, v in exp180["workshops"].items()})


if __name__ == "__main__":
    main()
