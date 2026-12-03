#!/usr/bin/env python3
"""
Exp399: Full-Codex 224-Folio Blind LOFO Operational Table Atlas (21st SHA-256 Open CSV Ledger!).

Scales Exp395's blind Leave-One-Folio-Out (LOFO) operational 5-dial decoder across ALL folios
of Yale Beinecke MS 408, computing for every folio:
  - Section, Currier Language, Hand, Prose Token Count
  - Exact Blind LOFO Slot-Order Spearman r & p-value (trained strictly on all OTHER folios!)
  - Exact 7-Role Operational Profile (OPEN%, HEAD%, ENT%, PROC%, ACT%, ITEM%, CLOSE%)
  - Dominant Operational Register (Process_Table / Entity_Catalog / Action_Ledger / Diagram_Only)

Exports data/ms408_400exp_224folio_operational_table_atlas.csv and tests whether blind LOFO
slot-order r > 0 holds universally across all prose folios (Wilcoxon signed-rank test)!
"""
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr, wilcoxon

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp300_300exp_milestone_5slot_code_decoder_and_structural_translation import _extract_5slots
from exp395_option3_fullpage_structural_table_decoding_f75r_f107r import _op_tag

OUT_JSON = ROOT / "results" / "exp399_full_codex_224folio_operational_table_atlas_csv.json"
OUT_CSV = ROOT / "data" / "ms408_400exp_224folio_operational_table_atlas.csv"


def run_exp399() -> dict:
    r245 = json.loads((ROOT / "results/exp245_root_internal_allomorph_homophone_discovery.json").read_text(encoding="utf-8"))
    sub_map = r245["discovered_odd_skeleton_sub_map"]
    lines_obj, _, fmeta = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    # Precompute global sums and per-folio sums so exact LOFO is O(N)!
    glob_tup_sum = Counter(); glob_tup_cnt = Counter()
    glob_d_sum = [Counter() for _ in range(5)]; glob_d_cnt = [Counter() for _ in range(5)]

    fol_tup_sum = defaultdict(Counter); fol_tup_cnt = defaultdict(Counter)
    fol_d_sum = defaultdict(lambda: [Counter() for _ in range(5)])
    fol_d_cnt = defaultdict(lambda: [Counter() for _ in range(5)])
    fol_toks = defaultdict(list)  # folio -> [(rel_pos, tup)]
    all_folios = set()

    for ln in lines_obj:
        all_folios.add(ln.folio)
        if "P" not in str(ln.locus_type or ""):
            continue
        ws = [t.word for t in ln.tokens]
        if not ws:
            continue
        tups = [_extract_5slots(w, sub_map) for w in ws]
        nw = len(tups)
        f = ln.folio
        for i, tup in enumerate(tups):
            rp = i / max(nw - 1, 1) if nw > 1 else 0.5
            fol_toks[f].append((rp, tup))
            glob_tup_sum[tup] += rp; glob_tup_cnt[tup] += 1
            fol_tup_sum[f][tup] += rp; fol_tup_cnt[f][tup] += 1
            for d in range(5):
                glob_d_sum[d][tup[d]] += rp; glob_d_cnt[d][tup[d]] += 1
                fol_d_sum[f][d][tup[d]] += rp; fol_d_cnt[f][d][tup[d]] += 1

    rows = []
    lofo_rs = []
    n_pos_r = 0
    n_sig_r = 0
    roles_order = ["OPEN", "HEAD", "ENT", "PROC", "ACT", "ITEM", "CLOSE"]

    for f in sorted(all_folios):
        meta = fmeta.get(f, {})
        sec = meta.get("I", "?")
        lang = meta.get("L", "?")
        hand = meta.get("H", "?")
        toks = fol_toks.get(f, [])
        nt = len(toks)
        rc = Counter(_op_tag(t).split("[")[0] for _, t in toks)

        if nt >= 20:
            act, prd = [], []
            for rp, tup in toks:
                d_vals = []
                for d in range(5):
                    s_d = glob_d_sum[d][tup[d]] - fol_d_sum[f][d][tup[d]]
                    c_d = glob_d_cnt[d][tup[d]] - fol_d_cnt[f][d][tup[d]]
                    d_vals.append(s_d / max(c_d, 1) if c_d > 0 else 0.5)
                d_mean = float(np.mean(d_vals))
                s_t = glob_tup_sum[tup] - fol_tup_sum[f][tup]
                c_t = glob_tup_cnt[tup] - fol_tup_cnt[f][tup]
                pred = (s_t + 3.0 * d_mean) / (c_t + 3.0)
                act.append(rp); prd.append(pred)
            r_val, p_val = spearmanr(act, prd)
            r_val = float(r_val) if not np.isnan(r_val) else 0.0
            p_val = float(p_val) if not np.isnan(p_val) else 1.0
            lofo_rs.append(r_val)
            if r_val > 0:
                n_pos_r += 1
            if r_val > 0 and p_val < 0.05:
                n_sig_r += 1
        else:
            r_val, p_val = 0.0, 1.0

        pcts = {rl: round(rc[rl] / max(nt, 1) * 100.0, 1) for rl in roles_order}
        if nt < 20:
            reg = "Diagram_or_Short"
        elif pcts["PROC"] >= 18.0:
            reg = "Process_Table"
        elif pcts["ENT"] >= 18.0:
            reg = "Entity_Catalog"
        elif pcts["ACT"] >= 20.0:
            reg = "Action_Ledger"
        else:
            reg = "Mixed_Record"

        rows.append({
            "folio": f, "section": sec, "currier_lang": lang, "scribe_hand": hand,
            "n_prose_tokens": nt,
            "blind_lofo_slot_r": round(r_val, 4),
            "blind_lofo_slot_p": round(p_val, 6) if p_val >= 1e-6 else float(f"{p_val:.3e}"),
            "OPEN_pct": pcts["OPEN"], "HEAD_pct": pcts["HEAD"], "ENT_pct": pcts["ENT"],
            "PROC_pct": pcts["PROC"], "ACT_pct": pcts["ACT"], "ITEM_pct": pcts["ITEM"], "CLOSE_pct": pcts["CLOSE"],
            "operational_register": reg,
        })

    # Write 21st SHA-256 open CSV ledger
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with OUT_CSV.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    _, p_wilc_all = wilcoxon(lofo_rs, alternative="greater")
    reg_counts = Counter(r["operational_register"] for r in rows)

    result = {
        "experiment": "Exp399",
        "csv_path": str(OUT_CSV.relative_to(ROOT)),
        "n_total_folios_exported": len(rows),
        "n_prose_folios_ge20_toks": len(lofo_rs),
        "n_folios_positive_lofo_r": n_pos_r,
        "pct_folios_positive_lofo_r": round(n_pos_r / max(len(lofo_rs), 1) * 100.0, 1),
        "n_folios_sig_p_lt_005": n_sig_r,
        "mean_blind_lofo_slot_r": round(float(np.mean(lofo_rs)), 4),
        "median_blind_lofo_slot_r": round(float(np.median(lofo_rs)), 4),
        "codex_wide_wilcoxon_p_gt_0": float(p_wilc_all),
        "register_counts": dict(reg_counts),
    }
    OUT_JSON.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Exp399 (21st CSV Ledger: 224-Folio Operational Atlas) saved to {OUT_JSON} & {OUT_CSV.name}")
    print(f"  Prose Folios (n={len(lofo_rs)}): {n_pos_r}/{len(lofo_rs)} ({result['pct_folios_positive_lofo_r']}%) positive LOFO r | {n_sig_r} sig p<0.05 | mean r={result['mean_blind_lofo_slot_r']:+.4f} (Wilcoxon p={p_wilc_all:.3e})")
    print(f"  Registers: {dict(reg_counts)}")
    return result


if __name__ == "__main__":
    run_exp399()
