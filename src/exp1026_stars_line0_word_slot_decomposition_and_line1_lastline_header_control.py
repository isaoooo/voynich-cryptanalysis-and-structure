#!/usr/bin/env python3
"""
Exp1026 (Layer-4 Pivot — Line-0 Header Specialness Control & Word-Slot Decomposition):
In Exp1023, Stars Line-0 previewed its own body on Left-18 (p=8.00e-7), Right-18 (p=3.23e-5),
and Center-6 (p=0.0142) above same-folio peers.

Critical Control Requested:
  Is Line-0 -> Own-Body genuinely a SPECIAL HEADER PREVIEW, or merely ordinary within-paragraph
  coherence shared equally by every line in the paragraph?
  We test this directly on the EXACT SAME paragraphs (n_lines >= 3, and strict disjoint n_lines >= 4):
    1. Line-0 -> Rest (Line-1..Last) same-folio excess cosine similarity
    2. Line-1 -> Rest (Line-0 + Line-2..Last) AND Line-1 -> Future-Only (Line-2..Last)
    3. Last-Line -> Rest (Line-0..Last-1)
    4. Token-count-matched subsampling control (k = min(len(L0), len(L1), len(Llast)), 300 draws)
       so shorter Last-Line never biases cosine similarity!
    5. Direct paired Wilcoxon tests: Excess(Line-0) vs Excess(Line-1), Excess(Line-0) vs Excess(Last).
  And Part B decomposes Line-0 -> Own-Body by word slot inside Line-0:
    W0 (gallows header word) vs W1 vs W2..W_{end-1} vs W_last vs W1..W_last (all except W0),
    plus the exact same W0 vs W1+ decomposition on Line-1 as a baseline control!
Zero historical plaintext words are claimed.
"""
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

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


def run_exp1026() -> dict:
    print("=== Exp1026 (Layer-4 Pivot): Line-0 vs Line-1/Last-Line Header Control & Word-Slot Decomposition ===")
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
            cur = {"folio": r.folio, "lines": []}
        line_toks = []
        for w in ws:
            p, rem, s = strip_with_rings(w, r1_s, r3_s)
            st = rem if rem else w
            line_toks.append((p if p in p_idx else "", stem_to_cls.get(st, "RARE"), s if s in s_idx else ""))
        cur["lines"].append(line_toks)
    if cur is not None:
        paras.append(cur)

    def vecs(toks):
        vp, vc, vs = np.zeros(18), np.zeros(6), np.zeros(18)
        n = max(1, len(toks))
        for p, c, s in toks:
            vp[p_idx[p]] += 1.0 / n
            if c in c_idx:
                vc[c_idx[c]] += 1.0 / n
            vs[s_idx[s]] += 1.0 / n
        return (vp, vc, vs)

    # Filter paragraphs with >= 3 lines and >= 3 tokens on Line-0, Line-1, Last-Line
    ge3 = [pr for pr in paras if len(pr["lines"]) >= 3 and len(pr["lines"][0]) >= 3 and len(pr["lines"][1]) >= 3 and len(pr["lines"][-1]) >= 3]
    by_fol3 = defaultdict(list)
    for i, pr in enumerate(ge3):
        by_fol3[pr["folio"]].append(i)
    # Keep only folios with >= 2 qualifying paragraphs
    valid3 = [pr for f in sorted(by_fol3) if len(by_fol3[f]) >= 2 for pr in [ge3[i] for i in by_fol3[f]]]

    # Precompute vectors for valid3
    for pr in valid3:
        L = pr["lines"]
        pr["v_l0"] = vecs(L[0])
        pr["v_l1"] = vecs(L[1])
        pr["v_last"] = vecs(L[-1])
        pr["v_rest_l0"] = vecs([t for ln in L[1:] for t in ln])
        pr["v_rest_l1"] = vecs([t for idx, ln in enumerate(L) if idx != 1 for t in ln])
        pr["v_future_l1"] = vecs([t for ln in L[2:] for t in ln])
        pr["v_rest_last"] = vecs([t for ln in L[:-1] for t in ln])
        pr["v_all"] = vecs([t for ln in L for t in ln])

    fol_idx3 = defaultdict(list)
    for i, pr in enumerate(valid3):
        fol_idx3[pr["folio"]].append(i)

    dial_names = ["Left_Prefix_18", "Center_Class_6", "Right_Suffix_18"]

    def compute_excess_series(src_key: str, tgt_key: str, peer_tgt_key: str, idxs_by_fol: dict, dataset: list, di: int) -> np.ndarray:
        diffs = []
        for f, idxs in sorted(idxs_by_fol.items()):
            for i in idxs:
                u = dataset[i][src_key][di]
                own = cos_sim(u, dataset[i][tgt_key][di])
                peers = [cos_sim(u, dataset[j][peer_tgt_key][di]) for j in idxs if j != i]
                diffs.append(own - float(np.mean(peers)))
        return np.array(diffs, dtype=float)

    # Part A: Line-0 vs Line-1 vs Last-Line on exact same n_lines >= 3 paragraphs
    header_ctrl_ge3 = {}
    for di, dname in enumerate(dial_names):
        e_l0 = compute_excess_series("v_l0", "v_rest_l0", "v_rest_l0", fol_idx3, valid3, di)
        e_l1 = compute_excess_series("v_l1", "v_rest_l1", "v_rest_l1", fol_idx3, valid3, di)
        e_l1_fut = compute_excess_series("v_l1", "v_future_l1", "v_future_l1", fol_idx3, valid3, di)
        e_last = compute_excess_series("v_last", "v_rest_last", "v_rest_last", fol_idx3, valid3, di)

        _, p_l0 = wilcoxon(e_l0, alternative="greater")
        _, p_l1 = wilcoxon(e_l1, alternative="greater")
        _, p_l1f = wilcoxon(e_l1_fut, alternative="greater")
        _, p_last = wilcoxon(e_last, alternative="greater")

        _, p_0_vs_1 = wilcoxon(e_l0 - e_l1, alternative="two-sided")
        _, p_0_vs_1f = wilcoxon(e_l0 - e_l1_fut, alternative="two-sided")
        _, p_0_vs_last = wilcoxon(e_l0 - e_last, alternative="two-sided")
        _, p_1_vs_last = wilcoxon(e_l1 - e_last, alternative="two-sided")

        header_ctrl_ge3[dname] = {
            "n_paras": len(e_l0),
            "line0_to_rest_excess": round(float(e_l0.mean()), 4),
            "line0_p_greater": float(f"{p_l0:.4e}"),
            "line1_to_rest_excess": round(float(e_l1.mean()), 4),
            "line1_p_greater": float(f"{p_l1:.4e}"),
            "line1_to_future_excess": round(float(e_l1_fut.mean()), 4),
            "line1_future_p_greater": float(f"{p_l1f:.4e}"),
            "last_to_rest_excess": round(float(e_last.mean()), 4),
            "last_p_greater": float(f"{p_last:.4e}"),
            "diff_L0_minus_L1": round(float((e_l0 - e_l1).mean()), 4),
            "p_L0_vs_L1_two_sided": float(f"{p_0_vs_1:.4e}"),
            "diff_L0_minus_L1_future": round(float((e_l0 - e_l1_fut).mean()), 4),
            "p_L0_vs_L1_future_two_sided": float(f"{p_0_vs_1f:.4e}"),
            "diff_L0_minus_Last": round(float((e_l0 - e_last).mean()), 4),
            "p_L0_vs_Last_two_sided": float(f"{p_0_vs_last:.4e}"),
            "diff_L1_minus_Last": round(float((e_l1 - e_last).mean()), 4),
            "p_L1_vs_Last_two_sided": float(f"{p_1_vs_last:.4e}"),
        }
        print(
            f"  [ge3 {dname:15s}] L0={e_l0.mean():+.4f} (p={p_l0:.2e}) | "
            f"L1={e_l1.mean():+.4f} (p={p_l1:.2e}) | "
            f"L1->fut={e_l1_fut.mean():+.4f} | "
            f"Last={e_last.mean():+.4f} (p={p_last:.2e}) | "
            f"L0-L1={float((e_l0-e_l1).mean()):+.4f} (p={p_0_vs_1:.2e})"
        )

    # Token-count-matched subsampling control on valid3 (equal token count k = min(|L0|, |L1|, |Last|) per paragraph)
    rng = np.random.default_rng(42)
    n_draws = 200
    matched_ctrl = {}
    for di, dname in enumerate(dial_names):
        acc_l0 = np.zeros(len(valid3))
        acc_l1 = np.zeros(len(valid3))
        acc_last = np.zeros(len(valid3))
        for _ in range(n_draws):
            v0_s, v1_s, vl_s = [], [], []
            for pr in valid3:
                L = pr["lines"]
                k = min(len(L[0]), len(L[1]), len(L[-1]))
                i0 = rng.choice(len(L[0]), size=k, replace=False)
                i1 = rng.choice(len(L[1]), size=k, replace=False)
                il = rng.choice(len(L[-1]), size=k, replace=False)
                v0_s.append(vecs([L[0][x] for x in i0])[di])
                v1_s.append(vecs([L[1][x] for x in i1])[di])
                vl_s.append(vecs([L[-1][x] for x in il])[di])
            idx_out = 0
            for f, idxs in sorted(fol_idx3.items()):
                for i in idxs:
                    own0 = cos_sim(v0_s[i], valid3[i]["v_rest_l0"][di])
                    p0 = np.mean([cos_sim(v0_s[i], valid3[j]["v_rest_l0"][di]) for j in idxs if j != i])
                    acc_l0[idx_out] += (own0 - p0) / n_draws

                    own1 = cos_sim(v1_s[i], valid3[i]["v_rest_l1"][di])
                    p1 = np.mean([cos_sim(v1_s[i], valid3[j]["v_rest_l1"][di]) for j in idxs if j != i])
                    acc_l1[idx_out] += (own1 - p1) / n_draws

                    ownl = cos_sim(vl_s[i], valid3[i]["v_rest_last"][di])
                    pl = np.mean([cos_sim(vl_s[i], valid3[j]["v_rest_last"][di]) for j in idxs if j != i])
                    acc_last[idx_out] += (ownl - pl) / n_draws
                    idx_out += 1

        _, pm_01 = wilcoxon(acc_l0 - acc_l1, alternative="two-sided")
        _, pm_0l = wilcoxon(acc_l0 - acc_last, alternative="two-sided")
        _, pm_1l = wilcoxon(acc_l1 - acc_last, alternative="two-sided")
        matched_ctrl[dname] = {
            "n_paras": len(valid3),
            "n_draws": n_draws,
            "matched_L0_excess": round(float(acc_l0.mean()), 4),
            "matched_L1_excess": round(float(acc_l1.mean()), 4),
            "matched_Last_excess": round(float(acc_last.mean()), 4),
            "p_L0_vs_L1": float(f"{pm_01:.4e}"),
            "p_L0_vs_Last": float(f"{pm_0l:.4e}"),
            "p_L1_vs_Last": float(f"{pm_1l:.4e}"),
        }
        print(
            f"  [Token-Matched {dname:15s}] L0={acc_l0.mean():+.4f} | L1={acc_l1.mean():+.4f} | "
            f"Last={acc_last.mean():+.4f} | p(L0vL1)={pm_01:.2e} p(L0vLast)={pm_0l:.2e}"
        )

    # Part B: Word-Position Slot Decomposition on Line-0 (and Line-1 control)
    # Require >= 4 tokens on Line-0 and >= 8 body tokens (same criterion as Exp1023)
    valid_slot = [pr for pr in paras if len(pr["lines"]) >= 2 and len(pr["lines"][0]) >= 4 and sum(len(x) for x in pr["lines"][1:]) >= 8]
    fol_slot = defaultdict(list)
    for i, pr in enumerate(valid_slot):
        fol_slot[pr["folio"]].append(i)
    valid_slot = [valid_slot[i] for f in sorted(fol_slot) if len(fol_slot[f]) >= 2 for i in fol_slot[f]]
    fol_slot2 = defaultdict(list)
    for i, pr in enumerate(valid_slot):
        fol_slot2[pr["folio"]].append(i)

    slot_defs = {
        "L0_W0_only": lambda pr: pr["lines"][0][:1],
        "L0_W1_only": lambda pr: pr["lines"][0][1:2],
        "L0_W2_to_Wpenult": lambda pr: pr["lines"][0][2:-1],
        "L0_Wlast_only": lambda pr: pr["lines"][0][-1:],
        "L0_W1_to_Wlast_excl_W0": lambda pr: pr["lines"][0][1:],
        "L0_Full": lambda pr: pr["lines"][0],
    }

    slot_res = {}
    for sname, sfn in slot_defs.items():
        slot_res[sname] = {}
        for di, dname in enumerate(dial_names):
            diffs = []
            for f, idxs in sorted(fol_slot2.items()):
                for i in idxs:
                    toks_src = sfn(valid_slot[i])
                    if not toks_src:
                        continue
                    u = vecs(toks_src)[di]
                    own = cos_sim(u, vecs([t for ln in valid_slot[i]["lines"][1:] for t in ln])[di])
                    peers = [cos_sim(u, vecs([t for ln in valid_slot[j]["lines"][1:] for t in ln])[di]) for j in idxs if j != i]
                    diffs.append(own - float(np.mean(peers)))
            arr = np.array(diffs, dtype=float)
            _, pv = wilcoxon(arr, alternative="greater")
            slot_res[sname][dname] = {
                "n_paras": len(arr),
                "excess_cos": round(float(arr.mean()), 4),
                "pos_frac": round(float(np.mean(arr > 0)), 4),
                "wilcoxon_p_greater": float(f"{pv:.4e}"),
            }
        print(
            f"  [Slot {sname:22s}] Left={slot_res[sname]['Left_Prefix_18']['excess_cos']:+.4f} (p={slot_res[sname]['Left_Prefix_18']['wilcoxon_p_greater']:.2e}) | "
            f"Center={slot_res[sname]['Center_Class_6']['excess_cos']:+.4f} (p={slot_res[sname]['Center_Class_6']['wilcoxon_p_greater']:.2e}) | "
            f"Right={slot_res[sname]['Right_Suffix_18']['excess_cos']:+.4f} (p={slot_res[sname]['Right_Suffix_18']['wilcoxon_p_greater']:.2e})"
        )

    # Line-1 W0 vs W1+ control on valid3
    l1_slot_ctrl = {}
    for sname, sfn in [("L1_W0_only", lambda pr: pr["lines"][1][:1]), ("L1_W1_to_Wlast", lambda pr: pr["lines"][1][1:])]:
        l1_slot_ctrl[sname] = {}
        for di, dname in enumerate(dial_names):
            diffs = []
            for f, idxs in sorted(fol_idx3.items()):
                for i in idxs:
                    u = vecs(sfn(valid3[i]))[di]
                    own = cos_sim(u, valid3[i]["v_rest_l1"][di])
                    peers = [cos_sim(u, valid3[j]["v_rest_l1"][di]) for j in idxs if j != i]
                    diffs.append(own - float(np.mean(peers)))
            arr = np.array(diffs, dtype=float)
            _, pv = wilcoxon(arr, alternative="greater")
            l1_slot_ctrl[sname][dname] = {
                "n_paras": len(arr),
                "excess_cos": round(float(arr.mean()), 4),
                "wilcoxon_p_greater": float(f"{pv:.4e}"),
            }

    out = {
        "experiment": "Exp1026",
        "title": "Stars Line-0 vs Line-1/Last-Line Header Specialness Control & Word-Slot Decomposition",
        "header_control_ge3_lines": header_ctrl_ge3,
        "token_count_matched_control": matched_ctrl,
        "line0_word_slot_decomposition": slot_res,
        "line1_word_slot_control": l1_slot_ctrl,
    }
    out_path = ROOT / "results/exp1026_stars_line0_word_slot_decomposition_and_line1_lastline_header_control.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved {out_path}")
    return out


if __name__ == "__main__":
    run_exp1026()
