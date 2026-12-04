#!/usr/bin/env python3
"""
Exp457: Does the Left-Margin w0 Prefix Predict the Interior Content (w1..wLast) of the Line?
Row-Header / Field-Tag Test Across Herbal-A (S1), Balneo (S2), and Q20 Recipes (S3)!

Tests strictly WITHIN-FOLIO (shuffling w0 labels within each folio 1000x while keeping
w1..wLast intact, completely eliminating folio/topic/scribe confounds):
  1. Immediate-neighbor coupling: I(w0_prefix ; w1_prefix) in bits.
  2. Rest-of-line (w2..wLast, skipping w1 domino!) coupling:
     - Mutual information I(w0_prefix ; w2..wLast suffix distribution)
     - Mutual information I(w0_prefix ; w2..wLast prefix distribution)
     - Line length difference (mean words per line by w0_prefix)
  3. Blind Odd->Even Prediction: Can a Naive-Bayes model trained ONLY on w2..wLast
     (excluding w0 AND w1 to avoid any local domino bleed!) on Odd folios predict
     the hidden left-margin w0 prefix above chance on Blind Even folios?
"""
import json
import math
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp300_300exp_milestone_5slot_code_decoder_and_structural_translation import _extract_5slots

OUT_JSON = ROOT / "results" / "exp457_left_margin_w0_prefix_to_line_interior_content_coupling.json"
CORE5 = ["P:qo", "P:o", "P:ch", "P:sh", "P:d"]
CORE5_SET = set(CORE5)


def _fnum(f: str) -> int:
    return int("".join(ch for ch in f if ch.isdigit()) or "0")


def _mi_bits(pairs: list[tuple[str, str]]) -> float:
    n = len(pairs)
    if n == 0:
        return 0.0
    cx = Counter(x for x, _ in pairs)
    cy = Counter(y for _, y in pairs)
    cxy = Counter(pairs)
    mi = 0.0
    for (x, y), c in cxy.items():
        p_xy = c / n
        mi += p_xy * math.log2(p_xy / ((cx[x] / n) * (cy[y] / n)))
    return float(mi)


def _eval_section(folio_rows: dict[str, list[dict]], seed: int) -> dict:
    # Keep only rows with w0_p in CORE5 and len(words) >= 4
    f_clean = {}
    for f, rows in sorted(folio_rows.items()):
        r2 = [r for r in rows if r["w0_p"] in CORE5_SET and len(r["rest_p"]) >= 2]
        if len(r2) >= 3:
            f_clean[f] = r2

    def _compute_stats(f_dict):
        p_w1 = []
        p_rest_p = []
        p_rest_s = []
        lens_by_p = defaultdict(list)
        for rows in f_dict.values():
            for r in rows:
                w0p = r["w0_p"]
                p_w1.append((w0p, r["w1_p"]))
                for rp in r["rest_p"]:
                    p_rest_p.append((w0p, rp))
                for rs in r["rest_s"]:
                    p_rest_s.append((w0p, rs))
                lens_by_p[w0p].append(r["n_words"])
        # F-like variance of mean line length across w0_p
        all_lens = [x for v in lens_by_p.values() for x in v]
        gm = float(np.mean(all_lens))
        ss_between = sum(len(v) * (float(np.mean(v)) - gm) ** 2 for v in lens_by_p.values())
        return (
            _mi_bits(p_w1),
            _mi_bits(p_rest_p),
            _mi_bits(p_rest_s),
            float(ss_between),
            {k: round(float(np.mean(v)), 2) for k, v in sorted(lens_by_p.items())},
        )

    obs_w1, obs_rp, obs_rs, obs_len_ss, obs_lens = _compute_stats(f_clean)

    # 1000x within-folio permutation of w0_p
    rng = random.Random(seed)
    n_w1, n_rp, n_rs, n_ss = [], [], [], []
    for _ in range(1000):
        f_sh = {}
        for f, rows in f_clean.items():
            w0s = [r["w0_p"] for r in rows]
            rng.shuffle(w0s)
            f_sh[f] = [
                {"w0_p": w0s[i], "w1_p": rows[i]["w1_p"], "rest_p": rows[i]["rest_p"], "rest_s": rows[i]["rest_s"], "n_words": rows[i]["n_words"]}
                for i in range(len(rows))
            ]
        mw1, mrp, mrs, mss, _ = _compute_stats(f_sh)
        n_w1.append(mw1)
        n_rp.append(mrp)
        n_rs.append(mrs)
        n_ss.append(mss)

    def _pack(obs_v, null_arr):
        arr = np.array(null_arr)
        nm = float(np.mean(arr))
        p_gt = (1 + sum(x >= obs_v - 1e-12 for x in arr)) / 1001.0
        return {
            "obs": round(obs_v, 5),
            "within_folio_null": round(nm, 5),
            "excess": round(obs_v - nm, 5),
            "perm_p_gt": round(float(p_gt), 4),
        }

    # Blind Odd -> Even Naive Bayes predicting w0_p from w2..wLast (prefix + suffix tokens, ZERO w0/w1)
    odd_rows = [r for f, rows in f_clean.items() if _fnum(f) % 2 == 1 for r in rows]
    even_rows = [r for f, rows in f_clean.items() if _fnum(f) % 2 == 0 for r in rows]

    cls_cnt = Counter(r["w0_p"] for r in odd_rows)
    feat_cnt = defaultdict(Counter)
    vocab = set()
    for r in odd_rows:
        c = r["w0_p"]
        for tok in r["rest_p"] + r["rest_s"]:
            feat_cnt[c][tok] += 1
            vocab.add(tok)
    V = max(len(vocab), 1)
    tot_odd = max(len(odd_rows), 1)
    cls_tot_tok = {c: sum(feat_cnt[c].values()) for c in CORE5}

    # Majority baseline on Even
    maj_cls = cls_cnt.most_common(1)[0][0] if cls_cnt else CORE5[0]
    maj_acc = sum(1 for r in even_rows if r["w0_p"] == maj_cls) / max(len(even_rows), 1)

    nb_hits = 0
    nb_logp_gain = 0.0
    for r in even_rows:
        scores = {}
        for c in CORE5:
            lp = math.log((cls_cnt[c] + 1.0) / (tot_odd + len(CORE5)))
            denom = cls_tot_tok[c] + V
            for tok in r["rest_p"] + r["rest_s"]:
                lp += math.log((feat_cnt[c][tok] + 1.0) / denom)
            scores[c] = lp
        pred = max(scores, key=scores.get)
        if pred == r["w0_p"]:
            nb_hits += 1
        # log-likelihood gain vs unigram prior
        m_lp = max(scores.values())
        lse = m_lp + math.log(sum(math.exp(v - m_lp) for v in scores.values()))
        p_nb = math.exp(scores[r["w0_p"]] - lse)
        p_prior = (cls_cnt[r["w0_p"]] + 1.0) / (tot_odd + len(CORE5))
        nb_logp_gain += math.log2(max(p_nb, 1e-12) / max(p_prior, 1e-12))

    nb_acc = nb_hits / max(len(even_rows), 1)

    return {
        "n_folios": len(f_clean),
        "n_lines": sum(len(v) for v in f_clean.values()),
        "MI_w0_to_w1_prefix_bits": _pack(obs_w1, n_w1),
        "MI_w0_to_w2plus_prefix_bits": _pack(obs_rp, n_rp),
        "MI_w0_to_w2plus_suffix_bits": _pack(obs_rs, n_rs),
        "line_length_by_w0_prefix": {
            "means": obs_lens,
            "ss_between_test": _pack(obs_len_ss, n_ss),
        },
        "blind_even_w2plus_to_w0_prediction": {
            "n_even_lines": len(even_rows),
            "nb_acc_pct": round(nb_acc * 100.0, 2),
            "majority_acc_pct": round(maj_acc * 100.0, 2),
            "mean_log2_gain_bits_per_line": round(nb_logp_gain / max(len(even_rows), 1), 4),
        },
    }


def run_exp457() -> dict:
    sub_map = json.loads((ROOT / "results/exp245_root_internal_allomorph_homophone_discovery.json").read_text(encoding="utf-8"))["discovered_odd_skeleton_sub_map"]
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    sec_rows = {
        "Herbal_A_S1": defaultdict(list),
        "Balneo_S2": defaultdict(list),
        "Q20_Recipes_S3": defaultdict(list),
    }

    for ln in lines_obj:
        fn = _fnum(ln.folio)
        lt = str(ln.locus_type or "")
        ws = [t.word for t in ln.tokens]
        if "P" not in lt or len(ws) < 4 or ln.is_para_start_line:
            continue
        sec = None
        if ln.section == "H" and str(ln.language) == "A" and str(ln.hand) == "1":
            sec = "Herbal_A_S1"
        elif 75 <= fn <= 84 and str(ln.hand) == "2":
            sec = "Balneo_S2"
        elif 103 <= fn <= 116 and str(ln.hand) == "3":
            sec = "Q20_Recipes_S3"
        if not sec:
            continue

        s0 = _extract_5slots(ws[0], sub_map)
        s1 = _extract_5slots(ws[1], sub_map)
        rest_p = [_extract_5slots(w, sub_map)[0] for w in ws[2:]]
        rest_s = [_extract_5slots(w, sub_map)[4] for w in ws[2:]]
        sec_rows[sec][ln.folio].append({
            "w0_p": s0[0],
            "w1_p": s1[0],
            "rest_p": rest_p,
            "rest_s": rest_s,
            "n_words": len(ws),
        })

    result = {
        "experiment": "Exp457",
        "Herbal_A_S1": _eval_section(sec_rows["Herbal_A_S1"], seed=4571),
        "Balneo_S2": _eval_section(sec_rows["Balneo_S2"], seed=4572),
        "Q20_Recipes_S3": _eval_section(sec_rows["Q20_Recipes_S3"], seed=4573),
    }
    OUT_JSON.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Exp457 (Left-Margin w0 Prefix -> Line Interior w2..wLast Coupling) saved to {OUT_JSON}")
    for sec in ("Herbal_A_S1", "Balneo_S2", "Q20_Recipes_S3"):
        d = result[sec]
        print(f"  {sec} (n={d['n_lines']} lines):")
        print(f"    w0->w1_pref MI:    excess={d['MI_w0_to_w1_prefix_bits']['excess']:+.5f}b (p={d['MI_w0_to_w1_prefix_bits']['perm_p_gt']:.4f})")
        print(f"    w0->w2+ pref MI:   excess={d['MI_w0_to_w2plus_prefix_bits']['excess']:+.5f}b (p={d['MI_w0_to_w2plus_prefix_bits']['perm_p_gt']:.4f})")
        print(f"    w0->w2+ suff MI:   excess={d['MI_w0_to_w2plus_suffix_bits']['excess']:+.5f}b (p={d['MI_w0_to_w2plus_suffix_bits']['perm_p_gt']:.4f})")
        print(f"    LineLen SS_betw:   p={d['line_length_by_w0_prefix']['ss_between_test']['perm_p_gt']:.4f} | means={d['line_length_by_w0_prefix']['means']}")
        nb = d["blind_even_w2plus_to_w0_prediction"]
        print(f"    Blind Even w2+->w0: NB={nb['nb_acc_pct']}% vs Maj={nb['majority_acc_pct']}% (gain={nb['mean_log2_gain_bits_per_line']:+.4f} b/line)")
    return result


if __name__ == "__main__":
    run_exp457()
