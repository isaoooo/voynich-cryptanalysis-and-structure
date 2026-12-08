#!/usr/bin/env python3
"""
Exp1085 (Layer-4 Direct Showdown — Stars Q20 "1-Paragraph = 1-Recipe" Re-Mention, Frequency-Matched
Non-Hapax Baseline, and Pure-Interior 1st-Half [Ingredients] vs 2nd-Half [Dosage/Usage] Shift vs Real Recipes):
Directly tests whether Stars Q20's 285 paragraphs behave like authentic 1-paragraph recipes against
real historical recipe collections (Shanghan Lun, Celsus Book VI, Apicius De Re Coquinaria) at BOTH
Raw Surface Word AND No-a/e Consonant Skeleton levels:
  Part A (Frequency-Matched & Non-Hapax Controlled Re-Mention & Cross-Paragraph Sharing):
    Evaluates P0 (raw & gallows-stripped) and First-Half Top-3 TF-IDF 2nd-half re-mention and
    cross-paragraph sharing against BOTH (1) unmatched random body words AND (2) strictly
    corpus-frequency-matched non-hapax (freq >= 2) random body words.
  Part B (Pure-Interior 1st-Half vs 2nd-Half Asymmetric Lexical & Affix Shift):
    Excludes P0 / Line-1 AND final line (or first/last 15% tokens) to eliminate boundary artifacts,
    then measures 5-fold CV AUROC and 1,000x within-paragraph half-swap permutation JSD z-score
    between pure-interior 1st halves and 2nd halves.
Graceful fallback if local_data/corpora_full/ is absent.
Zero historical plaintext words are claimed.
"""
import json
import re
import sys
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.spatial.distance import jensenshannon
from scipy.stats import fisher_exact

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from ivtff_parser import parse_ivtff
from exp826_constructive_simulation_v5_hybrid_llullian_computus_volvelle import extract_volvelle_108
from exp844_18x72x18_ring_cardinality_vs_15c_vademecum_inventories import strip_with_rings


def eval_recipe_collection(paragraphs: list[dict], top_stop: set[str], rng: np.random.Generator) -> dict:
    """
    Each paragraph dict has:
      - 'p0': str (first word)
      - 'tokens': list[str] (all tokens)
      - 'interior': list[str] (pure interior tokens excluding Line-1/P0 & final line)
    Computes:
      Part A: 2nd-half re-mention & cross-paragraph sharing with BOTH raw random AND
              exact log-frequency-matched non-hapax (freq >= 2) baseline.
      Part B: Pure-interior 1st-half vs 2nd-half shift (5-fold CV centroid AUROC & 1,000x swap JSD z).
    """
    all_toks = [t for p in paragraphs for t in p["tokens"]]
    corp_freq = Counter(all_toks)
    doc_freq = Counter()
    for p in paragraphs:
        for t in set(p["tokens"]):
            doc_freq[t] += 1
    n_docs = len(paragraphs)

    # Build global frequency-binned pool of non-hapax 1st-half body tokens for exact frequency matching
    # Bin key = int(round(np.log2(freq)))
    def fbin(f: int) -> int:
        return int(round(np.log2(max(f, 1))))

    bin_pool = defaultdict(list)  # bin -> list of (doc_idx, tok, in_h2_bool, df_gt1_bool)
    p_meta = []
    for di, p in enumerate(paragraphs):
        toks = p["tokens"]
        if len(toks) < 12:
            continue
        mid = len(toks) // 2
        h1, h2_set = toks[:mid], set(toks[mid:])
        h1_ns = [t for t in h1 if t not in top_stop]
        if len(h1_ns) < 4:
            continue
        for t in h1_ns:
            f = corp_freq[t]
            if f >= 2:
                bin_pool[fbin(f)].append((t in h2_set, doc_freq[t] >= 2))
        # Top-3 TF-IDF among non-stop 1st-half tokens (both all AND non-hapax)
        tf = Counter(h1_ns)
        scored_all = sorted(tf.keys(), key=lambda t: -(tf[t] * np.log((n_docs + 1.0) / (doc_freq[t] + 1.0))))
        scored_nh = [t for t in scored_all if corp_freq[t] >= 2]
        p_meta.append((di, p["p0"], h1_ns, h2_set, scored_all[:3], scored_nh[:3]))

    # Collect Part A metrics
    cats = ["p0_all", "p0_nonhapax", "top3_all", "top3_nonhapax", "rand_unmatched"]
    re_cnt = {c: [0, 0] for c in cats}
    sh_cnt = {c: [0, 0] for c in cats}
    # Frequency-matched baselines specifically for p0_nonhapax and top3_nonhapax
    fm_re = {"p0_nonhapax": [0, 0], "top3_nonhapax": [0, 0]}
    fm_sh = {"p0_nonhapax": [0, 0], "top3_nonhapax": [0, 0]}

    def sample_freq_matched(f_val: int) -> tuple[bool, bool]:
        b = fbin(f_val)
        for delta in (0, 1, -1, 2, -2):
            pool = bin_pool.get(b + delta)
            if pool:
                return pool[int(rng.integers(len(pool)))]
        return (False, False)

    for di, p0, h1_ns, h2_set, t3_all, t3_nh in p_meta:
        # P0 all
        if p0:
            re_cnt["p0_all"][1] += 1; re_cnt["p0_all"][0] += int(p0 in h2_set)
            sh_cnt["p0_all"][1] += 1; sh_cnt["p0_all"][0] += int(doc_freq[p0] >= 2)
            if corp_freq[p0] >= 2:
                re_cnt["p0_nonhapax"][1] += 1; re_cnt["p0_nonhapax"][0] += int(p0 in h2_set)
                sh_cnt["p0_nonhapax"][1] += 1; sh_cnt["p0_nonhapax"][0] += int(doc_freq[p0] >= 2)
                # 5 frequency-matched draws per candidate for low variance
                for _ in range(5):
                    m_re, m_sh = sample_freq_matched(corp_freq[p0])
                    fm_re["p0_nonhapax"][1] += 1; fm_re["p0_nonhapax"][0] += int(m_re)
                    fm_sh["p0_nonhapax"][1] += 1; fm_sh["p0_nonhapax"][0] += int(m_sh)
        for t in t3_all:
            re_cnt["top3_all"][1] += 1; re_cnt["top3_all"][0] += int(t in h2_set)
            sh_cnt["top3_all"][1] += 1; sh_cnt["top3_all"][0] += int(doc_freq[t] >= 2)
        for t in t3_nh:
            re_cnt["top3_nonhapax"][1] += 1; re_cnt["top3_nonhapax"][0] += int(t in h2_set)
            sh_cnt["top3_nonhapax"][1] += 1; sh_cnt["top3_nonhapax"][0] += int(doc_freq[t] >= 2)
            for _ in range(5):
                m_re, m_sh = sample_freq_matched(corp_freq[t])
                fm_re["top3_nonhapax"][1] += 1; fm_re["top3_nonhapax"][0] += int(m_re)
                fm_sh["top3_nonhapax"][1] += 1; fm_sh["top3_nonhapax"][0] += int(m_sh)
        r_idx = rng.choice(len(h1_ns), size=min(3, len(h1_ns)), replace=False)
        for idx in r_idx:
            t = h1_ns[idx]
            re_cnt["rand_unmatched"][1] += 1; re_cnt["rand_unmatched"][0] += int(t in h2_set)
            sh_cnt["rand_unmatched"][1] += 1; sh_cnt["rand_unmatched"][0] += int(doc_freq[t] >= 2)

    def summarize_pair(h, n, bh, bn):
        r1 = h / max(n, 1); r2 = bh / max(bn, 1)
        _, p_gt = fisher_exact([[h, n - h], [bh, bn - bh]], alternative="greater") if (n > 0 and bn > 0) else (1.0, 1.0)
        _, p_2s = fisher_exact([[h, n - h], [bh, bn - bh]], alternative="two-sided") if (n > 0 and bn > 0) else (1.0, 1.0)
        return {
            "hits": h, "total": n, "rate_pct": round(100.0 * r1, 2),
            "base_rate_pct": round(100.0 * r2, 2),
            "ratio_vs_base": round(r1 / max(r2, 1e-9), 3),
            "p_gt": float(f"{p_gt:.4e}"), "p_2sided": float(f"{p_2s:.4e}"),
        }

    ru_h, ru_n = re_cnt["rand_unmatched"]
    part_a = {
        "n_evaluated_paras": len(p_meta),
        "p0_all_vs_rand": summarize_pair(*re_cnt["p0_all"], ru_h, ru_n),
        "p0_nonhapax_vs_freq_matched": summarize_pair(*re_cnt["p0_nonhapax"], *fm_re["p0_nonhapax"]),
        "top3_all_vs_rand": summarize_pair(*re_cnt["top3_all"], ru_h, ru_n),
        "top3_nonhapax_vs_freq_matched": summarize_pair(*re_cnt["top3_nonhapax"], *fm_re["top3_nonhapax"]),
        "cross_para_share_p0_nonhapax_vs_fm": summarize_pair(*sh_cnt["p0_nonhapax"], *fm_sh["p0_nonhapax"]),
        "cross_para_share_top3_nonhapax_vs_fm": summarize_pair(*sh_cnt["top3_nonhapax"], *fm_sh["top3_nonhapax"]),
    }

    # Part B: Pure-interior 1st-half vs 2nd-half shift (5-fold CV AUROC & 1,000x half-swap JSD z)
    int_pairs = []
    for p in paragraphs:
        itoks = p["interior"]
        if len(itoks) >= 10:
            m = len(itoks) // 2
            int_pairs.append((itoks[:m], itoks[m:]))
    vocab100 = [t for t, _ in Counter(t for a, b in int_pairs for t in a + b).most_common(100)]
    v_idx = {t: i for i, t in enumerate(vocab100)}
    V = len(vocab100)

    def to_vec(ts):
        v = np.zeros(V, dtype=float)
        for t in ts:
            if t in v_idx:
                v[v_idx[t]] += 1.0
        s = v.sum()
        return v / s if s > 0 else v

    H1 = np.array([to_vec(a) for a, _ in int_pairs])
    H2 = np.array([to_vec(b) for _, b in int_pairs])
    n_int = len(int_pairs)

    # Observed JSD between aggregate 1st-half and 2nd-half distributions
    p1 = H1.sum(axis=0) + 1e-6; p1 /= p1.sum()
    p2 = H2.sum(axis=0) + 1e-6; p2 /= p2.sum()
    obs_jsd = float(jensenshannon(p1, p2) ** 2)  # squared JSD in [0, ln2]

    # 1,000x within-paragraph random half-swap null
    null_jsds = []
    n_swap = 1000
    for _ in range(n_swap):
        flips = rng.random(n_int) < 0.5
        s1 = H1[~flips].sum(axis=0) + H2[flips].sum(axis=0) + 1e-6
        s2 = H2[~flips].sum(axis=0) + H1[flips].sum(axis=0) + 1e-6
        s1 /= s1.sum(); s2 /= s2.sum()
        null_jsds.append(float(jensenshannon(s1, s2) ** 2))
    null_arr = np.array(null_jsds)
    jsd_z = float((obs_jsd - null_arr.mean()) / (null_arr.std() + 1e-12))
    jsd_p = float((np.sum(null_arr >= obs_jsd - 1e-15) + 1) / (n_swap + 1))

    # 5-fold CV paired 1st-vs-2nd-half accuracy (does (h2 - h1) . w_train > 0 on held-out paragraphs?)
    perm_idx = rng.permutation(n_int)
    folds = np.array_split(perm_idx, 5)
    correct_pair = 0
    total_pair = 0
    for fi in range(5):
        test_i = folds[fi]
        train_i = np.concatenate([folds[j] for j in range(5) if j != fi])
        diff_tr = H2[train_i] - H1[train_i]
        w = diff_tr.mean(axis=0) / (diff_tr.std(axis=0) + 0.05)
        scores_te = (H2[test_i] - H1[test_i]) @ w
        correct_pair += int(np.sum(scores_te > 0))
        total_pair += len(test_i)
    cv_pair_acc = correct_pair / max(total_pair, 1)

    part_b = {
        "n_interior_paras": n_int,
        "obs_jsd_bits": round(obs_jsd / np.log(2), 5),
        "null_jsd_bits": round(float(null_arr.mean()) / np.log(2), 5),
        "jsd_ratio": round(obs_jsd / max(float(null_arr.mean()), 1e-12), 2),
        "jsd_swap_z": round(jsd_z, 2),
        "jsd_swap_p": float(f"{jsd_p:.4e}"),
        "cv5_paired_1st_vs_2nd_acc": round(cv_pair_acc, 4),
    }
    return {"part_a_remention_and_sharing": part_a, "part_b_pure_interior_1st_vs_2nd_shift": part_b}


def run_exp1085() -> dict:
    print("=== Exp1085 (Layer-4 Showdown): Stars Q20 1-Para=1-Recipe vs Real Recipes (Freq-Matched & Interior 1st->2nd Shift) ===")
    lines, _, fmeta = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))
    all_p_ws = [t.word for r in lines if r.locus_class == "P" for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
    r1_set, _, r3_set, _ = extract_volvelle_108(all_p_ws, 18, 72, 18)
    r1_s = sorted([p for p in r1_set if p], key=len, reverse=True)
    r3_s = sorted([s for s in r3_set if s], key=len, reverse=True)

    def peel_no_ae(w: str) -> str:
        _, st, _ = strip_with_rings(w, r1_s, r3_s)
        sk = re.sub(r"[ae]", "", st if st else w)
        return sk if sk else "<V>"

    def strip_gal(w: str) -> str:
        return w[1:] if len(w) >= 3 and w[0] in ("p", "f", "t", "k") else w

    # Group Q20 paragraphs preserving line boundaries so we exclude Line-1 AND Final-Line strictly
    q20_para_lines = []
    cur_lines, cur_f = [], None
    for r in lines:
        if r.locus_class != "P" or not (r.section == "S" and r.quire == "T"):
            continue
        ws = [t.word for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
        if not ws:
            continue
        if r.is_para_start_line or r.folio != cur_f:
            if cur_lines:
                q20_para_lines.append(cur_lines)
            cur_lines = [ws]
            cur_f = r.folio
        else:
            cur_lines.append(ws)
    if cur_lines:
        q20_para_lines.append(cur_lines)

    rng = np.random.default_rng(1085)
    results = {}

    for name, xform, gal_strip in [
        ("MS408_StarsQ20_RawWord", lambda w: w, False),
        ("MS408_StarsQ20_GalStripP0", lambda w: w, True),
        ("MS408_StarsQ20_NoAE_Skeleton", peel_no_ae, False),
    ]:
        top_stop = {t for t, _ in Counter(xform(w) for w in all_p_ws).most_common(20)} | {"<V>"}
        paras = []
        for l_list in q20_para_lines:
            flat = [xform(w) for ln in l_list for w in ln]
            p0 = xform(strip_gal(l_list[0][0]) if gal_strip else l_list[0][0])
            # Pure interior: exclude Line-1 AND Final-Line if >= 3 lines, else middle 70%
            if len(l_list) >= 3:
                inter = [xform(w) for ln in l_list[1:-1] for w in ln]
            else:
                k = max(1, int(0.15 * len(flat)))
                inter = flat[k:-k] if len(flat) > 2 * k else []
            paras.append({"p0": p0, "tokens": flat, "interior": inter})
        res = eval_recipe_collection(paras, top_stop, rng)
        results[name] = res
        pa, pb = res["part_a_remention_and_sharing"], res["part_b_pure_interior_1st_vs_2nd_shift"]
        print(
            f"  [{name:30s} n={pa['n_evaluated_paras']:3d}] P0_NH={pa['p0_nonhapax_vs_freq_matched']['rate_pct']:.1f}% vs FM {pa['p0_nonhapax_vs_freq_matched']['base_rate_pct']:.1f}% ({pa['p0_nonhapax_vs_freq_matched']['ratio_vs_base']:.2f}x) | "
            f"Top3_NH={pa['top3_nonhapax_vs_freq_matched']['rate_pct']:.1f}% vs FM {pa['top3_nonhapax_vs_freq_matched']['base_rate_pct']:.1f}% ({pa['top3_nonhapax_vs_freq_matched']['ratio_vs_base']:.2f}x, p={pa['top3_nonhapax_vs_freq_matched']['p_gt']:.2e}) | "
            f"1st->2nd JSD z={pb['jsd_swap_z']:+.2f} (p={pb['jsd_swap_p']:.4f}) CV5={pb['cv5_paired_1st_vs_2nd_acc']*100:.1f}%"
        )

    # Real recipe controls: Apicius (in data/), Celsus Book VI (local_data/), Shanghan Lun (local_data/)
    ap_path = ROOT / "data/corpora_compact/medieval_herbal_and_recipe_latin.json"
    if ap_path.exists():
        mj = json.loads(ap_path.read_text(encoding="utf-8"))
        # Extract Apicius recipes
        ap_texts = []
        for k, v in mj.items():
            if "apicius" in k.lower():
                if isinstance(v, str):
                    ap_texts = [seg.strip() for seg in re.split(r"\n\s*\n|\.\s+(?=[A-Z])", v) if len(seg.split()) >= 14]
                elif isinstance(v, list):
                    ap_texts = [str(x) for x in v if len(str(x).split()) >= 14]
        if ap_texts:
            ap_paras = []
            all_ap = []
            for t in ap_texts:
                ws = re.findall(r"[a-z]+", t.lower())
                if len(ws) >= 14:
                    all_ap.extend(ws)
                    k = max(2, int(0.15 * len(ws)))
                    ap_paras.append({"p0": ws[0], "tokens": ws, "interior": ws[k:-k]})
            stop_ap = {w for w, _ in Counter(all_ap).most_common(30)}
            res = eval_recipe_collection(ap_paras, stop_ap, rng)
            results["Real_Apicius_Recipes"] = res
            pa, pb = res["part_a_remention_and_sharing"], res["part_b_pure_interior_1st_vs_2nd_shift"]
            print(
                f"  [{'Real_Apicius_Recipes':30s} n={pa['n_evaluated_paras']:3d}] P0_NH={pa['p0_nonhapax_vs_freq_matched']['rate_pct']:.1f}% vs FM {pa['p0_nonhapax_vs_freq_matched']['base_rate_pct']:.1f}% ({pa['p0_nonhapax_vs_freq_matched']['ratio_vs_base']:.2f}x) | "
                f"Top3_NH={pa['top3_nonhapax_vs_freq_matched']['rate_pct']:.1f}% vs FM {pa['top3_nonhapax_vs_freq_matched']['base_rate_pct']:.1f}% ({pa['top3_nonhapax_vs_freq_matched']['ratio_vs_base']:.2f}x) | "
                f"1st->2nd JSD z={pb['jsd_swap_z']:+.2f} (p={pb['jsd_swap_p']:.4f}) CV5={pb['cv5_paired_1st_vs_2nd_acc']*100:.1f}%"
            )

    corp_dir = ROOT / "local_data/corpora_full"
    if (corp_dir / "celsus_lat6.xml").exists():
        tree = ET.parse(corp_dir / "celsus_lat6.xml")
        c6_paras, all_c6 = [], []
        for elem in tree.getroot().iter():
            if elem.tag.endswith("div") and elem.attrib.get("subtype") in ("chapter", "section"):
                ws = re.findall(r"[a-z]+", " ".join(elem.itertext()).lower())
                if len(ws) >= 24:
                    all_c6.extend(ws)
                    k = max(3, int(0.15 * len(ws)))
                    c6_paras.append({"p0": ws[0], "tokens": ws, "interior": ws[k:-k]})
        stop_c6 = {w for w, _ in Counter(all_c6).most_common(35)}
        res = eval_recipe_collection(c6_paras, stop_c6, rng)
        results["Real_Celsus_BookVI_Remedies"] = res
        pa, pb = res["part_a_remention_and_sharing"], res["part_b_pure_interior_1st_vs_2nd_shift"]
        print(
            f"  [{'Real_Celsus_BookVI_Remedies':30s} n={pa['n_evaluated_paras']:3d}] P0_NH={pa['p0_nonhapax_vs_freq_matched']['rate_pct']:.1f}% vs FM {pa['p0_nonhapax_vs_freq_matched']['base_rate_pct']:.1f}% ({pa['p0_nonhapax_vs_freq_matched']['ratio_vs_base']:.2f}x) | "
            f"Top3_NH={pa['top3_nonhapax_vs_freq_matched']['rate_pct']:.1f}% vs FM {pa['top3_nonhapax_vs_freq_matched']['base_rate_pct']:.1f}% ({pa['top3_nonhapax_vs_freq_matched']['ratio_vs_base']:.2f}x) | "
            f"1st->2nd JSD z={pb['jsd_swap_z']:+.2f} (p={pb['jsd_swap_p']:.4f}) CV5={pb['cv5_paired_1st_vs_2nd_acc']*100:.1f}%"
        )

    if (corp_dir / "shanghan_lun.txt").exists():
        sh_raw = (corp_dir / "shanghan_lun.txt").read_text(encoding="utf-8", errors="ignore")
        # Split into individual formula blocks (each formula has ingredients + boiling/dosage instructions)
        sh_blocks = [b.strip() for b in re.split(r"\n\s*\n|(?=\n[^\n]{2,8}方[：:\n])", sh_raw) if len(re.sub(r"[^\u4e00-\u9fff]", "", b)) >= 36]
        sh_paras, all_sh = [], []
        for blk in sh_blocks:
            ch = re.sub(r"[^\u4e00-\u9fff]", "", blk)
            if len(ch) < 36 or len(ch) > 400:
                continue
            bg = [ch[i:i + 2] for i in range(len(ch) - 1)]
            all_sh.extend(bg)
            k = max(3, int(0.15 * len(bg)))
            sh_paras.append({"p0": bg[0], "tokens": bg, "interior": bg[k:-k]})
        stop_sh = {w for w, _ in Counter(all_sh).most_common(30)}
        res = eval_recipe_collection(sh_paras, stop_sh, rng)
        results["Real_ShanghanLun_Formulas"] = res
        pa, pb = res["part_a_remention_and_sharing"], res["part_b_pure_interior_1st_vs_2nd_shift"]
        print(
            f"  [{'Real_ShanghanLun_Formulas':30s} n={pa['n_evaluated_paras']:3d}] P0_NH={pa['p0_nonhapax_vs_freq_matched']['rate_pct']:.1f}% vs FM {pa['p0_nonhapax_vs_freq_matched']['base_rate_pct']:.1f}% ({pa['p0_nonhapax_vs_freq_matched']['ratio_vs_base']:.2f}x) | "
            f"Top3_NH={pa['top3_nonhapax_vs_freq_matched']['rate_pct']:.1f}% vs FM {pa['top3_nonhapax_vs_freq_matched']['base_rate_pct']:.1f}% ({pa['top3_nonhapax_vs_freq_matched']['ratio_vs_base']:.2f}x) | "
            f"1st->2nd JSD z={pb['jsd_swap_z']:+.2f} (p={pb['jsd_swap_p']:.4f}) CV5={pb['cv5_paired_1st_vs_2nd_acc']*100:.1f}%"
        )

    out = {
        "experiment": "Exp1085",
        "title": "Stars Q20 1-Paragraph=1-Recipe Audit: Frequency-Matched Non-Hapax Re-Mention & Pure-Interior 1st->2nd Half Shift vs Real Recipes",
        "results": results,
    }
    out_path = ROOT / "results/exp1085_stars_q20_recipe_paragraph_remention_and_first_vs_second_half_shift_vs_real_recipes.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved -> {out_path}")
    return out


if __name__ == "__main__":
    run_exp1085()
