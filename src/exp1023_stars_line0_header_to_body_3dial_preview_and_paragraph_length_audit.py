#!/usr/bin/env python3
"""
Exp1023 (Layer-4 Pivot — 3-Dial Line-0 Header-to-Body Preview & Paragraph-Length Audit):
Which of the 3 Independent Dials (Left-18 Prefix, Center-6 Stem Class, Right-18 Suffix) Does
Stars Line-0 Header Preview Into Its Own Body (Controlling 100% for Folio)?

Research Question:
  In Stars (292 paragraphs), Line 0 is a structurally distinct header line (enriched 3.25x in
  C3 pch/p/pc). When we compare each paragraph's Line-0 3-dial vector against its OWN body
  (Line 1+) vs SAME-FOLIO peer paragraphs' bodies (strictly eliminating all folio/bifolium
  mode confounds via paired Wilcoxon signed-rank test):
    1. Does Line 0 preview Left-18 Prefix? Center-6 Stem Class? Right-18 Suffix?
    2. Does paragraph length (n_lines) or presence of a C3 header (pch/p/pc) systematically shift
       the body's Left-18, Center-6, or Right-18 dial settings?
  Zero historical plaintext words are claimed.
"""
import json
import math
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import mannwhitneyu, spearmanr, wilcoxon

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from ivtff_parser import parse_ivtff
from exp826_constructive_simulation_v5_hybrid_llullian_computus_volvelle import extract_volvelle_108
from exp844_18x72x18_ring_cardinality_vs_15c_vademecum_inventories import strip_with_rings


def cos_sim(u: np.ndarray, v: np.ndarray) -> float:
    nu, nv = float(np.linalg.norm(u)), float(np.linalg.norm(v))
    if nu < 1e-12 or nv < 1e-12:
        return 0.0
    return float(np.dot(u, v) / (nu * nv))


def run_exp1023() -> dict:
    print("=== Exp1023 (Layer-4 Pivot): Stars Line-0 -> Own-Body 3-Dial Preview & Para-Length Audit ===")
    r1007 = json.loads((ROOT / "results/exp1007_top50_core_and_affix_distributional_paradigm_substitution_classes.json").read_text(encoding="utf-8"))
    stem_to_cls = {m: c["class_id"] for c in r1007["stem_paradigm_classes"] for m in c["members"]}
    cls_list = ["C1", "C2", "C3", "C4", "C5", "C6"]

    lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))
    all_p_ws = [t.word for r in lines if r.locus_class == "P" for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
    r1_set, _, r3_set, _ = extract_volvelle_108(all_p_ws, 18, 72, 18)
    r1_s = sorted([p for p in r1_set if p], key=len, reverse=True)
    r3_s = sorted([s for s in r3_set if s], key=len, reverse=True)
    pref_list = sorted(list(r1_set), key=lambda x: (x == "", x))
    suf_list = sorted(list(r3_set), key=lambda x: (x == "", x))
    p_idx = {p: i for i, p in enumerate(pref_list)}
    c_idx = {c: i for i, c in enumerate(cls_list)}
    s_idx = {s: i for i, s in enumerate(suf_list)}

    paras = []
    cur = None
    for r in lines:
        if r.locus_class != "P" or r.section != "S":
            continue
        ws = [t.word for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
        if not ws:
            continue
        if r.is_para_start_line or cur is None or cur["folio"] != r.folio:
            if cur is not None:
                paras.append(cur)
            cur = {"folio": r.folio, "l0": [], "body": [], "n_lines": 0}
        cur["n_lines"] += 1
        target = cur["l0"] if len(cur["l0"]) == 0 else cur["body"]
        for w in ws:
            p, rem, s = strip_with_rings(w, r1_s, r3_s)
            st = rem if rem else w
            target.append((p if p in p_idx else "", stem_to_cls.get(st, "RARE"), s if s in s_idx else ""))
    if cur is not None:
        paras.append(cur)

    # Keep paragraphs with >= 4 Line-0 tokens and >= 8 Body tokens
    valid = [pr for pr in paras if len(pr["l0"]) >= 4 and len(pr["body"]) >= 8]

    def vecs(toks):
        vp, vc, vs = np.zeros(18), np.zeros(6), np.zeros(18)
        n = max(1, len(toks))
        for p, c, s in toks:
            vp[p_idx[p]] += 1.0 / n
            if c in c_idx:
                vc[c_idx[c]] += 1.0 / n
            vs[s_idx[s]] += 1.0 / n
        return vp, vc, vs

    for pr in valid:
        pr["l0_v"] = vecs(pr["l0"])
        pr["bd_v"] = vecs(pr["body"])
        pr["has_c3"] = any(c == "C3" for _, c, _ in pr["l0"])

    by_fol = defaultdict(list)
    for i, pr in enumerate(valid):
        by_fol[pr["folio"]].append(i)

    dial_names = ["Left_Prefix_18", "Center_Class_6", "Right_Suffix_18"]
    preview_res = {}
    for di, dname in enumerate(dial_names):
        own_sims, peer_sims = [], []
        for fol, idxs in by_fol.items():
            if len(idxs) < 2:
                continue
            for i in idxs:
                u = valid[i]["l0_v"][di]
                own = cos_sim(u, valid[i]["bd_v"][di])
                peers = [cos_sim(u, valid[j]["bd_v"][di]) for j in idxs if j != i]
                own_sims.append(own)
                peer_sims.append(float(np.mean(peers)))
        diffs = np.array(own_sims) - np.array(peer_sims)
        stat, pv = wilcoxon(diffs, alternative="greater")
        preview_res[dname] = {
            "n_paras": len(diffs),
            "own_body_cos": round(float(np.mean(own_sims)), 4),
            "same_folio_peer_cos": round(float(np.mean(peer_sims)), 4),
            "excess_cos": round(float(np.mean(diffs)), 4),
            "pct_positive": round(100.0 * float(np.mean(diffs > 0)), 1),
            "wilcoxon_p": float(f"{pv:.3e}"),
        }

    # Test paragraph length (n_lines) & C3-header presence vs key body dial coordinates (within-folio demeaned!)
    c4_idx, c5_idx = c_idx["C4"], c_idx["C5"]
    qo_idx = p_idx.get("qo", 0)
    edy_idx = s_idx.get("edy", 0)

    n_lines_arr = np.array([pr["n_lines"] for pr in valid], dtype=float)
    body_c4_ratio = np.array([pr["bd_v"][1][c4_idx] / max(pr["bd_v"][1][c4_idx] + pr["bd_v"][1][c5_idx], 1e-6) for pr in valid])
    body_qo = np.array([pr["bd_v"][0][qo_idx] for pr in valid])
    body_edy = np.array([pr["bd_v"][2][edy_idx] for pr in valid])

    # Demean within folio
    def dm(arr):
        out_a = arr.copy()
        for idxs in by_fol.values():
            if len(idxs) >= 2:
                out_a[idxs] -= arr[idxs].mean()
        return out_a

    r_len_qo, p_len_qo = spearmanr(dm(n_lines_arr), dm(body_qo))
    r_len_c4, p_len_c4 = spearmanr(dm(n_lines_arr), dm(body_c4_ratio))
    r_len_edy, p_len_edy = spearmanr(dm(n_lines_arr), dm(body_edy))

    # C3 header presence vs body dials (within-folio demeaned)
    has_c3_mask = np.array([pr["has_c3"] for pr in valid])
    _, p_c3_qo = mannwhitneyu(dm(body_qo)[has_c3_mask], dm(body_qo)[~has_c3_mask])
    _, p_c3_c4 = mannwhitneyu(dm(body_c4_ratio)[has_c3_mask], dm(body_c4_ratio)[~has_c3_mask])
    _, p_c3_edy = mannwhitneyu(dm(body_edy)[has_c3_mask], dm(body_edy)[~has_c3_mask])

    print(f"  Stars Line-0 -> Own-Body 3-Dial Preview (Same-Folio Controlled, N={preview_res['Left_Prefix_18']['n_paras']}):")
    for dn, d in preview_res.items():
        print(f"    {dn:16s}: Own={d['own_body_cos']:.4f} vs Peer={d['same_folio_peer_cos']:.4f} | Exc={d['excess_cos']:+.4f} ({d['pct_positive']:.1f}% pos) | p={d['wilcoxon_p']:.2e}")
    print(f"  Within-Folio Para-Length vs Body Dials: qo r={r_len_qo:+.3f} (p={p_len_qo:.2e}) | C4/(C4+C5) r={r_len_c4:+.3f} (p={p_len_c4:.2e}) | -edy r={r_len_edy:+.3f} (p={p_len_edy:.2e})")
    print(f"  Line-0 C3 Header Presence ({int(has_c3_mask.sum())}/{len(valid)}) vs Body Dials: qo p={p_c3_qo:.3f} | C4 p={p_c3_c4:.3f} | -edy p={p_c3_edy:.3f}")

    out = {
        "experiment": "Exp1023_Stars_Line0_Header_to_Body_3Dial_Preview_and_Paragraph_Length_Audit",
        "line0_to_body_3dial_preview": preview_res,
        "within_folio_para_length_vs_body": {
            "left_qo_r": round(float(r_len_qo), 4), "left_qo_p": float(f"{p_len_qo:.3e}"),
            "center_c4_r": round(float(r_len_c4), 4), "center_c4_p": float(f"{p_len_c4:.3e}"),
            "right_edy_r": round(float(r_len_edy), 4), "right_edy_p": float(f"{p_len_edy:.3e}"),
        },
        "c3_header_presence_vs_body_p": {
            "n_with_c3": int(has_c3_mask.sum()),
            "n_total": len(valid),
            "left_qo_p": round(float(p_c3_qo), 4),
            "center_c4_p": round(float(p_c3_c4), 4),
            "right_edy_p": round(float(p_c3_edy), 4),
        },
        "plaintext_words_claimed": 0,
    }
    out_path = ROOT / "results/exp1023_stars_line0_header_to_body_3dial_preview_and_paragraph_length_audit.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Wrote {out_path}")
    return out


if __name__ == "__main__":
    run_exp1023()
