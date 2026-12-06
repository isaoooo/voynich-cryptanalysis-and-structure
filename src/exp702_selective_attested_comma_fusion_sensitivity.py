#!/usr/bin/env python3
"""
Exp702 (Solid 2): Selective Attested-Only Comma Fusion Sensitivity Audit
========================================================================
Exp699 showed that 100% forced fusion of all 2,127 narrow `,` gaps in ZL3b-n recovers real
attested words in 39.73% (ZL `.`) / 51.86% (IT2a-n) of cases, while the remaining ~48% create
new unattested compounds (increasing V from 6,372 -> 7,191).

This experiment compares 4 clean segmentation regimes side-by-side:
  1. Raw_NoFusion           (keep all `,` as spaces)
  2. Selective_ZL_Attested  (fuse `,` ONLY if w1+w2 already exists in clear `.` ZL3b-n)
  3. Selective_IT2a_Attested (fuse `,` ONLY if w1+w2 exists in independent IT2a-n)
  4. Full_100pct_Fusion     (fuse ALL `,`)

Measuring: N tokens, V types, Hapax%, adj_len_r (raw & excess z), Seam excess z, and 5-Section LOFO.
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp695_comma_fusion_and_it2a_adj_len_r_survival_test import eval_lines_stream, parse_zl_with_seps
from exp699_comma_fused_currier_ab_and_section_vocabulary_audit import cosine_counters, map_section


def selective_fuse(toks: list[str], seps: list[str], allow_vocab: set[str] | None, fuse_all: bool = False) -> tuple[list[str], int]:
    out = [toks[0]]
    n_fused = 0
    for j, sep in enumerate(seps):
        nxt = toks[j + 1]
        if sep == ",":
            cand = out[-1] + nxt
            if fuse_all or (allow_vocab is not None and cand in allow_vocab):
                out[-1] = cand
                n_fused += 1
            else:
                out.append(nxt)
        else:
            out.append(nxt)
    return out, n_fused


def run_exp702() -> dict:
    print("=== Exp702: Selective Attested-Only Comma Fusion Sensitivity Audit ===")
    meta_lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))
    fol_sec = {r.folio: map_section(r.section, r.language) for r in meta_lines if r.locus_class == "P"}

    it_lines, _, _ = parse_ivtff(str(ROOT / "data/transcriptions/IT2a-n.txt"))
    it_vocab = {t.word for r in it_lines if r.locus_class == "P" for t in r.tokens}

    zl_raw = parse_zl_with_seps(ROOT / "data/ZL3b-n.txt")
    clear_zl_vocab = set()
    for _, toks, seps in zl_raw:
        for idx, w in enumerate(toks):
            lc = idx > 0 and seps[idx - 1] == ","
            rc = idx < len(seps) and seps[idx] == ","
            if not lc and not rc:
                clear_zl_vocab.add(w)

    regimes = [
        ("Raw_NoFusion", None, False),
        ("Selective_ZL_Attested", clear_zl_vocab, False),
        ("Selective_IT2a_Attested", it_vocab, False),
        ("Full_100pct_Fusion", None, True),
    ]

    results = {}
    secs5 = ["Herbal_A", "Herbal_B", "Balneo", "Pharma", "Stars"]
    for idx, (rname, avoc, fall) in enumerate(regimes):
        lines_ws = []
        by_fol = defaultdict(Counter)
        by_sec = defaultdict(Counter)
        tot_fused = 0
        for fol, toks, seps in zl_raw:
            ws, nf = selective_fuse(toks, seps, avoc, fuse_all=fall)
            tot_fused += nf
            if len(ws) >= 3:
                lines_ws.append(ws)
                by_fol[fol].update(ws)
                by_sec[fol_sec.get(fol, "Other")].update(ws)

        all_c = Counter(w for ln in lines_ws for w in ln)
        v_typ = len(all_c)
        hap_pct = 100.0 * sum(1 for c in all_c.values() if c == 1) / v_typ

        # 5-Section LOFO
        valid_fols = [f for f, c in by_fol.items() if fol_sec.get(f) in secs5 and sum(c.values()) >= 20]
        corr = 0
        for f in valid_fols:
            ts = fol_sec[f]
            best_s, best_sim = None, -1.0
            for s in secs5:
                cent = Counter(by_sec[s])
                if s == ts:
                    for w, v in by_fol[f].items():
                        cent[w] -= v
                        if cent[w] <= 0:
                            del cent[w]
                sim = cosine_counters(by_fol[f], cent)
                if sim > best_sim:
                    best_sim, best_s = sim, s
            if best_s == ts:
                corr += 1
        lofo_acc = round(100.0 * corr / len(valid_fols), 2)

        st = eval_lines_stream(rname, lines_ws, eval_seam=True, n_shuf=80, seed=7020 + idx)
        results[rname] = {
            "n_commas_fused": tot_fused,
            "n_tokens": sum(all_c.values()),
            "vocab_V": v_typ,
            "hapax_pct": round(hap_pct, 2),
            "five_section_lofo_pct": lofo_acc,
            "lag1_obs_r": st["lag1_obs_r"],
            "lag1_excess_r": st["lag1_excess_r"],
            "lag1_z": st["lag1_perm_z"],
            "seam_excess_r": st["seam_excess_r"],
            "seam_z": st["seam_perm_z"],
        }
        print(
            f"  {rname:24s}: fused={tot_fused:4d} V={v_typ:4d} hap={hap_pct:5.2f}% "
            f"L1_z={st['lag1_perm_z']:+6.2f} Sm_z={st['seam_perm_z']:+6.2f} 5Sec={lofo_acc:.2f}%"
        )

    out = {
        "experiment": "Exp702_Selective_Attested_Comma_Fusion_Sensitivity",
        "regimes": results,
        "summary": {
            "raw_vocab_V": results["Raw_NoFusion"]["vocab_V"],
            "sel_zl_vocab_V": results["Selective_ZL_Attested"]["vocab_V"],
            "sel_it2a_vocab_V": results["Selective_IT2a_Attested"]["vocab_V"],
            "full_vocab_V": results["Full_100pct_Fusion"]["vocab_V"],
            "sel_it2a_lag1_z": results["Selective_IT2a_Attested"]["lag1_z"],
            "sel_it2a_seam_z": results["Selective_IT2a_Attested"]["seam_z"],
            "sel_it2a_hapax_pct": results["Selective_IT2a_Attested"]["hapax_pct"],
            "sel_it2a_5sec_lofo_pct": results["Selective_IT2a_Attested"]["five_section_lofo_pct"],
        },
        "historical_plaintext_words_claimed": 0,
    }

    out_path = ROOT / "results/exp702_selective_attested_comma_fusion_sensitivity.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


if __name__ == "__main__":
    run_exp702()
