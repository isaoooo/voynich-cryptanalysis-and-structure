#!/usr/bin/env python3
"""
Exp675 (堅実2・W3/W4): Lexical Anatomy of `f86v6`'s 5.22x `Line-0 p/f` Header Outlier (24/36 Tokens)
====================================================================================================
Exp673 proved that even compared strictly against 99 length-matched long paragraphs (>=9 lines),
`f86v6`'s `Line-0 p/f` rate (66.7%, 24/36) is a 5.22x outlier (p=2.43e-6; vs Long H_B 39.4%,
OR=3.07, p=0.0135).

Here we dissect those exact 24 `Line-0 p/f` words on `f86v6`:
  1. Vocabulary Overlap & Hapax Rate: How many of `f86v6`'s 24 `Line-0 p/f` words appear on `Line 0`
     of other folios (`H_B`, `S`, `B`, `H_A`, `Q14_other`), in `Body` prose, or are unique hapax?
     Compared against matched `Line-0 p/f` words from `Q14_HB`, `H_B`, and `S`!
  2. `p`-vs-`f` Split & Word-Position Profile Across `Line 0` (`W_0` vs `W_1..4` vs `W_5..end`):
     Normal MS 408 paragraphs concentrate `p/f` heavily at `W_0` (`Exp540`). Does `f86v6` maintain
     extreme `p/f` density all the way across `W_1..end` of `Line 0`?
  3. Within-`f86v6` Body Control: Does `f86v6`'s BODY (`Lines 1..end`) have normal `p/f` rate
     (proving the 5.22x surge is strictly confined to `Line 0`)?
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

from scipy.stats import fisher_exact

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff


def has_pf(w: str) -> bool:
    return ("p" in w) or ("f" in w)


def run_exp675() -> dict:
    print("=" * 72)
    print("EXP 675: LEXICAL ANATOMY OF f86v6'S 5.22x LINE-0 p/f HEADER OUTLIER")
    print("=" * 72)

    lines, _, fmeta = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    # Build reference Line-0 and Body vocabularies EXCLUDING f86v6
    other_l0_by_sec = defaultdict(Counter)
    other_body_all = Counter()
    other_l0_all = Counter()

    f86_l0_lines = []
    f86_body_ws = []
    ctrl_l0_lines = defaultdict(list)

    for ln in lines:
        if ln.locus_class != "P" or not ln.tokens:
            continue
        fol = ln.folio
        fm = fmeta.get(fol, {})
        sec = fm.get("I", "")
        dial = fm.get("L", "")
        sec_key = f"H_{dial}" if (sec == "H" and dial in ("A", "B")) else sec
        ws = [t.word for t in ln.tokens]

        if fol == "f86v6":
            if ln.is_para_start_line:
                f86_l0_lines.append(ws)
            else:
                f86_body_ws.extend(ws)
            continue

        if ln.is_para_start_line:
            for w in ws:
                other_l0_all[w] += 1
                other_l0_by_sec[sec_key][w] += 1
            if sec_key in ("H_B", "S", "B"):
                ctrl_l0_lines[sec_key].append(ws)
            if fol in ("f85r1", "f86v3", "f86v5"):
                ctrl_l0_lines["Q14_HB"].append(ws)
        else:
            for w in ws:
                other_body_all[w] += 1

    # 1. Dissect f86v6 Line-0 vs Body p/f
    f86_l0_ws = [w for ws in f86_l0_lines for w in ws]
    f86_l0_pf = [w for w in f86_l0_ws if has_pf(w)]
    f86_body_pf = [w for w in f86_body_ws if has_pf(w)]

    or_l0_vs_body, p_l0_vs_body = fisher_exact([
        [len(f86_l0_pf), len(f86_l0_ws) - len(f86_l0_pf)],
        [len(f86_body_pf), len(f86_body_ws) - len(f86_body_pf)],
    ])
    print(f"  [1] f86v6 Line-0 vs Own Body:")
    print(f"      Line-0 p/f : {len(f86_l0_pf)}/{len(f86_l0_ws)} ({100*len(f86_l0_pf)/len(f86_l0_ws):.2f}%)")
    print(f"      Body   p/f : {len(f86_body_pf)}/{len(f86_body_ws)} ({100*len(f86_body_pf)/len(f86_body_ws):.2f}%) | OR={or_l0_vs_body:.2f}, p={p_l0_vs_body:.3e}")

    # 2. Vocabulary Overlap & Hapax Status of f86v6's 24 Line-0 p/f words
    in_other_l0 = sum(1 for w in f86_l0_pf if w in other_l0_all)
    in_other_body = sum(1 for w in f86_l0_pf if w in other_body_all)
    in_either = sum(1 for w in f86_l0_pf if (w in other_l0_all or w in other_body_all))
    hapax_cnt = len(f86_l0_pf) - in_either
    p_cnt = sum(1 for w in f86_l0_pf if "p" in w)
    f_cnt = sum(1 for w in f86_l0_pf if "f" in w)

    # Compare against control Line-0 p/f words in H_B and S (leave-one-word-out approximation using other_l0_all)
    ctrl_hapax = {}
    for cname in ("H_B", "S", "Q14_HB"):
        c_pf = [w for ws in ctrl_l0_lines[cname] for w in ws if has_pf(w)]
        # Count how many appear >=2 times in MS408 overall (i.e. not hapax)
        c_att = sum(1 for w in c_pf if (other_l0_all[w] + other_body_all[w]) >= 2)
        c_p = sum(1 for w in c_pf if "p" in w)
        c_f = sum(1 for w in c_pf if "f" in w)
        ctrl_hapax[cname] = {
            "n_pf": len(c_pf),
            "attested_elsewhere_pct": round(100.0 * c_att / max(1, len(c_pf)), 2),
            "hapax_pct": round(100.0 * (len(c_pf) - c_att) / max(1, len(c_pf)), 2),
            "p_share_pct": round(100.0 * c_p / max(1, c_p + c_f), 2),
        }

    or_hap_hb, p_hap_hb = fisher_exact([
        [hapax_cnt, in_either],
        [int(round(ctrl_hapax["H_B"]["n_pf"] * ctrl_hapax["H_B"]["hapax_pct"] / 100.0)),
         int(round(ctrl_hapax["H_B"]["n_pf"] * ctrl_hapax["H_B"]["attested_elsewhere_pct"] / 100.0))],
    ])

    print(f"\n  [2] Vocabulary & Hapax Audit of f86v6's {len(f86_l0_pf)} Line-0 p/f Words:")
    print(f"      Attested in Other Line-0 : {in_other_l0}/{len(f86_l0_pf)} ({100*in_other_l0/len(f86_l0_pf):.1f}%)")
    print(f"      Attested in Other Body   : {in_other_body}/{len(f86_l0_pf)} ({100*in_other_body/len(f86_l0_pf):.1f}%)")
    print(f"      Attested Anywhere Else   : {in_either}/{len(f86_l0_pf)} ({100*in_either/len(f86_l0_pf):.1f}%) | Unique Hapax: {hapax_cnt}/{len(f86_l0_pf)} ({100*hapax_cnt/len(f86_l0_pf):.1f}%)")
    print(f"      vs H_B Line-0 p/f Hapax ({ctrl_hapax['H_B']['hapax_pct']:.1f}%): OR={or_hap_hb:.3f}, p={p_hap_hb:.3e}")
    print(f"      p-vs-f split on f86v6    : p={p_cnt} ({100*p_cnt/max(1,p_cnt+f_cnt):.1f}%) vs f={f_cnt} ({100*f_cnt/max(1,p_cnt+f_cnt):.1f}%) | H_B p={ctrl_hapax['H_B']['p_share_pct']:.1f}% | S p={ctrl_hapax['S']['p_share_pct']:.1f}%")
    print(f"      f86v6 Line-0 p/f words   : {', '.join(f86_l0_pf[:12])} ...")

    # 3. Position Profile Across Line 0 (`W_0` vs `W_1..4` vs `W_5..end`)
    def pos_profile(l0_list: list[list[str]]) -> dict:
        bins = {"W0": [0, 0], "W1_4": [0, 0], "W5_end": [0, 0], "W1_end": [0, 0]}
        for ws in l0_list:
            for j, w in enumerate(ws):
                hit = int(has_pf(w))
                if j == 0:
                    bins["W0"][0] += hit; bins["W0"][1] += 1
                else:
                    bins["W1_end"][0] += hit; bins["W1_end"][1] += 1
                    bk = "W1_4" if j <= 4 else "W5_end"
                    bins[bk][0] += hit; bins[bk][1] += 1
        return {k: {"hits": v[0], "n": v[1], "pct": round(100.0 * v[0] / max(1, v[1]), 2)} for k, v in bins.items()}

    pos_86 = pos_profile(f86_l0_lines)
    pos_hb = pos_profile(ctrl_l0_lines["H_B"])
    pos_s = pos_profile(ctrl_l0_lines["S"])
    or_w1e_hb, p_w1e_hb = fisher_exact([
        [pos_86["W1_end"]["hits"], pos_86["W1_end"]["n"] - pos_86["W1_end"]["hits"]],
        [pos_hb["W1_end"]["hits"], pos_hb["W1_end"]["n"] - pos_hb["W1_end"]["hits"]],
    ])
    or_w1e_s, p_w1e_s = fisher_exact([
        [pos_86["W1_end"]["hits"], pos_86["W1_end"]["n"] - pos_86["W1_end"]["hits"]],
        [pos_s["W1_end"]["hits"], pos_s["W1_end"]["n"] - pos_s["W1_end"]["hits"]],
    ])
    print(f"\n  [3] Position Profile Across Line 0 (W_0 vs W_1..4 vs W_5..end):")
    print(f"      f86v6 : W0={pos_86['W0']['pct']:5.1f}% | W1..4={pos_86['W1_4']['pct']:5.1f}% | W5+={pos_86['W5_end']['pct']:5.1f}% | W1..end={pos_86['W1_end']['pct']:5.1f}%")
    print(f"      H_B   : W0={pos_hb['W0']['pct']:5.1f}% | W1..4={pos_hb['W1_4']['pct']:5.1f}% | W5+={pos_hb['W5_end']['pct']:5.1f}% | W1..end={pos_hb['W1_end']['pct']:5.1f}% (f86v6 OR={or_w1e_hb:.2f}, p={p_w1e_hb:.2e})")
    print(f"      S     : W0={pos_s['W0']['pct']:5.1f}% | W1..4={pos_s['W1_4']['pct']:5.1f}% | W5+={pos_s['W5_end']['pct']:5.1f}% | W1..end={pos_s['W1_end']['pct']:5.1f}% (f86v6 OR={or_w1e_s:.2f}, p={p_w1e_s:.2e})")

    out = {
        "experiment": "Exp675: Lexical & Positional Anatomy of f86v6's 5.22x Line-0 p/f Header Outlier",
        "f86v6_l0_vs_body": {
            "l0_pf": len(f86_l0_pf), "l0_tot": len(f86_l0_ws), "l0_pf_pct": round(100.0 * len(f86_l0_pf) / len(f86_l0_ws), 2),
            "body_pf": len(f86_body_pf), "body_tot": len(f86_body_ws), "body_pf_pct": round(100.0 * len(f86_body_pf) / len(f86_body_ws), 2),
            "or": round(float(or_l0_vs_body), 2), "p": float(f"{p_l0_vs_body:.4g}"),
        },
        "vocabulary_audit": {
            "n_pf": len(f86_l0_pf),
            "in_other_l0_pct": round(100.0 * in_other_l0 / len(f86_l0_pf), 2),
            "in_other_body_pct": round(100.0 * in_other_body / len(f86_l0_pf), 2),
            "attested_anywhere_pct": round(100.0 * in_either / len(f86_l0_pf), 2),
            "hapax_pct": round(100.0 * hapax_cnt / len(f86_l0_pf), 2),
            "p_share_pct": round(100.0 * p_cnt / max(1, p_cnt + f_cnt), 2),
            "vs_hb_hapax_or": round(float(or_hap_hb), 3), "vs_hb_hapax_p": float(f"{p_hap_hb:.4g}"),
            "controls": ctrl_hapax,
            "words": f86_l0_pf,
        },
        "line0_position_profile": {
            "f86v6": pos_86, "H_B": pos_hb, "S": pos_s,
            "f86v6_vs_HB_W1end": {"or": round(float(or_w1e_hb), 3), "p": float(f"{p_w1e_hb:.4g}")},
            "f86v6_vs_S_W1end": {"or": round(float(or_w1e_s), 3), "p": float(f"{p_w1e_s:.4g}")},
        },
        "historical_plaintext_words_claimed": 0,
    }
    out_path = ROOT / "results/exp675_f86v6_line0_pf_header_lexical_and_positional_anatomy.json"
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved -> {out_path.relative_to(ROOT)}")
    return out


if __name__ == "__main__":
    run_exp675()
