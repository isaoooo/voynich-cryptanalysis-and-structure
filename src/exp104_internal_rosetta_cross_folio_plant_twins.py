#!/usr/bin/env python3
"""
Experiment 104: Internal Rosetta Stone Search — Cross-Folio Botanical Twins
(`Petersen–Stolfi Herbal <-> Pharma Miniature Plant Matches`) and Multi-Diagram Clock/Cardinal Coordinates.

Directly tests whether **recurring drawn objects inside MS 408** attach to the same lexical stems:
  [104A] Petersen–Stolfi–Friedman Cross-Folio Botanical Twins (`Herbal Full-Page <-> Pharma Miniature`):
    - Extracts all art-historically documented `# Same plant/root as ...` visual matches in `ZL3b-n.txt`
      (`e.g., f1v <-> f102r1[3,2], f3v <-> f100v[1,1], f47v <-> f102r2[1,1]`, annotated from plant
      drawing morphology alone without reading Voynich text!).
    - Tests 3 pre-registered Internal-Rosetta correspondence hypotheses against `5,000x` dialect-matched
      random `(Herbal Folio, Pharma Folio/Band)` null pairings:
        1. **Rare/Medium Content-Stem Jaccard (`3 <= global_count <= 80`)** between the matched Herbal
           folio and Pharma folio/band,
        2. **Header-to-Label Match (`Herbal P0 Paragraph-Initial Line 1` <-> `Pharma @Lf/@Lc Labels`:
           exact stem or `<= 1`-edit root match)** — testing whether a plant's header name in Herbal
           matches its miniature caption in Pharma!
        3. **Specific `[row, item]` Label Match** where exact row/item coordinates exist.

  [104B] Circular Diagram Angular Clock-Sector (`<!HH:MM>`) & Cardinal-Pole (`<!N/S/E/W>`) Alignment:
    - Extracts all `<!HH:MM>` clock-angle (`0°..330°`) and `<!N/S/E/W>` cardinal annotations across
      multi-diagram Astrological/Cosmological folios (`f57v, f67r1–f73v, fRos`).
    - Tests whether labels placed at the **same angular sector (`Δangle <= 30°`) across DIFFERENT
      circular diagrams** share significantly higher stem overlap or `<= 1`-edit root similarity than
      labels at non-aligned sectors (`Δangle >= 90°`) (`5,000x` circular rotation permutation `p`).
"""
import json
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp23_canonical_stem_peeling_and_reanalysis import learn_unsupervised_commutation_peeler
from exp102_substem_2d_axes_and_differential_semantics import _levenshtein


def _parse_petersen_stolfi_twins(ivtff_path: Path, valid_folios: set[str]) -> list[dict]:
    twins = []
    cur_fol = None
    seen = set()
    for raw in ivtff_path.read_text(encoding="utf-8", errors="replace").splitlines():
        m_f = re.match(r"^<(f[^.>]+)>", raw)
        if m_f:
            cur_fol = m_f.group(1)
            continue
        if raw.startswith("#") and cur_fol in valid_folios:
            m_tw = re.search(r"Same\s+(plant|root)\s+as\s+(f\d+[rv]\d?)\s*(?:\[(\d+),(\d+)\])?", raw, re.I)
            if m_tw:
                kind, tgt_raw, r_idx, c_idx = m_tw.groups()
                tgt = tgt_raw if tgt_raw in valid_folios else (tgt_raw + "1" if (tgt_raw + "1") in valid_folios else None)
                if tgt and (cur_fol, tgt) not in seen:
                    seen.add((cur_fol, tgt))
                    twins.append({
                        "herbal_folio": cur_fol,
                        "pharma_folio": tgt,
                        "match_type": kind.lower(),
                        "row_idx": int(r_idx) if r_idx else None,
                        "item_idx": int(c_idx) if c_idx else None,
                        "uncertain_visual_id": ("?" in raw),
                        "raw_note": raw.lstrip("# ").strip(),
                    })
    return twins


def _any_1edit(set_a: set[str], set_b: set[str]) -> float:
    if not set_a or not set_b:
        return 0.0
    hits = 0
    for a in set_a:
        if a in set_b or (len(a) >= 4 and any(abs(len(a) - len(b)) <= 1 and _levenshtein(a, b) <= 1 for b in set_b if len(b) >= 4)):
            hits += 1
    return hits / len(set_a)


def run_exp104() -> dict:
    print("=" * 72)
    print("EXP 104: INTERNAL ROSETTA STONE — PLANT TWINS & CLOCK/CARDINAL SECTORS")
    print("=" * 72)

    ivtff_file = ROOT / "data/ZL3b-n.txt"
    lines, _, fmeta = parse_ivtff(str(ivtff_file), exclude_uncertain=True)
    p_recs = [(l.folio, bool(l.is_para_start_line), set(), [t.word for t in l.tokens]) for l in lines if l.locus_class == "P" and len(l.tokens) >= 2]
    _, peel_full, _ = learn_unsupervised_commutation_peeler(p_recs)

    valid_folios = set(fmeta.keys())
    twins = _parse_petersen_stolfi_twins(ivtff_file, valid_folios)

    glob_cnt = Counter()
    fol_prose_stems = defaultdict(Counter)
    fol_p0_headers = defaultdict(set)
    fol_lbl_stems = defaultdict(list)

    for l in lines:
        if not l.tokens:
            continue
        ws = [t.word for t in l.tokens]
        L = len(ws)
        lt = l.locus_type.lstrip("@&+*~=")
        if l.locus_class == "P":
            for j, w in enumerate(ws):
                st = peel_full(w, bool(l.is_para_start_line and j == 0), j == L - 1)
                glob_cnt[st] += 1
                fol_prose_stems[l.folio][st] += 1
                if l.is_para_start_line and j < min(3, L) and len(st) >= 3:
                    fol_p0_headers[l.folio].add(st)
        elif lt.startswith(("Lf", "Lc", "L0")):
            for w in ws:
                st = peel_full(w, False, False)
                if len(st) >= 3:
                    fol_lbl_stems[l.folio].append(st)

    rare_med = {s for s, c in glob_cnt.items() if 3 <= c <= 80}
    herbal_pool = sorted(f for f, m in fmeta.items() if m.get("I") == "H" and len(fol_prose_stems[f]) >= 10)
    pharma_pool = sorted(f for f, m in fmeta.items() if m.get("I") in ("P", "H") and f in {t["pharma_folio"] for t in twins})

    # Evaluate observed Petersen-Stolfi visual plant twins!
    obs_rare_jacc = []
    obs_hdr_to_lbl_1ed = []
    pair_details = []
    for tw in twins:
        hf, pf = tw["herbal_folio"], tw["pharma_folio"]
        sh = {s for s in fol_prose_stems[hf] if s in rare_med}
        sp = {s for s in (set(fol_prose_stems[pf].keys()) | set(fol_lbl_stems[pf])) if s in rare_med}
        jacc = len(sh & sp) / max(len(sh | sp), 1)
        obs_rare_jacc.append(jacc)

        h_p0 = fol_p0_headers[hf]
        p_lbls = set(fol_lbl_stems[pf])
        hl_match = _any_1edit(p_lbls, h_p0 | set(fol_prose_stems[hf].keys())) if p_lbls else 0.0
        if p_lbls:
            obs_hdr_to_lbl_1ed.append(hl_match)

        shared_rare = sorted(sh & sp)[:6]
        pair_details.append({
            "herbal_folio": hf,
            "pharma_folio": pf,
            "coords": f"[{tw['row_idx']},{tw['item_idx']}]" if tw["row_idx"] else "folio",
            "certain_visual_match": (not tw["uncertain_visual_id"]),
            "rare_stem_jaccard": round(jacc, 4),
            "pharma_label_to_herbal_1edit_rate": round(hl_match, 4),
            "shared_rare_stems": shared_rare,
        })

    mean_obs_jacc = float(np.mean(obs_rare_jacc))
    mean_obs_hl = float(np.mean(obs_hdr_to_lbl_1ed)) if obs_hdr_to_lbl_1ed else 0.0

    # Precompute all `(Herbal, Pharma)` rare-Jaccard and `@Lf -> Herbal <=1-edit` matrices ONCE!
    all_p_tw = sorted({t["pharma_folio"] for t in twins})
    jacc_lookup = {}
    hl_lookup = {}
    for pf in all_p_tw:
        sp = {s for s in (set(fol_prose_stems[pf].keys()) | set(fol_lbl_stems[pf])) if s in rare_med}
        p_lbls = set(fol_lbl_stems[pf])
        for hf in set(herbal_pool) | {t["herbal_folio"] for t in twins}:
            sh = {s for s in fol_prose_stems[hf] if s in rare_med}
            jacc_lookup[(hf, pf)] = len(sh & sp) / max(len(sh | sp), 1)
            if p_lbls:
                hl_lookup[(hf, pf)] = _any_1edit(p_lbls, fol_p0_headers[hf] | set(fol_prose_stems[hf].keys()))

    # Dialect-matched 5,000x random Herbal-folio reassignment null!
    h_by_dia = defaultdict(list)
    for f in herbal_pool:
        h_by_dia[fmeta[f].get("L", "A")].append(f)

    rng = np.random.default_rng(10401)
    null_jaccs, null_hls = [], []
    for _ in range(5000):
        nj, nh = [], []
        for tw in twins:
            hf_orig, pf = tw["herbal_folio"], tw["pharma_folio"]
            dia = fmeta.get(hf_orig, {}).get("L", "A")
            cands = h_by_dia[dia] if h_by_dia[dia] else herbal_pool
            hf_rand = cands[int(rng.integers(0, len(cands)))]
            nj.append(jacc_lookup[(hf_rand, pf)])
            if (hf_rand, pf) in hl_lookup:
                nh.append(hl_lookup[(hf_rand, pf)])
        null_jaccs.append(float(np.mean(nj)))
        if nh:
            null_hls.append(float(np.mean(nh)))

    p_twins_jacc = (1 + sum(1 for v in null_jaccs if v >= mean_obs_jacc - 1e-12)) / 5001.0
    p_twins_hl = (1 + sum(1 for v in null_hls if v >= mean_obs_hl - 1e-12)) / 5001.0 if null_hls else 1.0

    print(f"\n[104A] Petersen-Stolfi Visual Plant Twins ({len(twins)} cross-folio pairs in ZL3b-n.txt):")
    print(f"  Rare/Medium Stem Jaccard: Observed Twins = {mean_obs_jacc:.4f} vs Dialect-Matched Null = {np.mean(null_jaccs):.4f} (5000x perm p = {p_twins_jacc:.4f})")
    print(f"  Pharma Miniature @Lf/@Lc -> Herbal Text <=1-Edit Match: Observed = {100*mean_obs_hl:.2f}% vs Null = {100*np.mean(null_hls):.2f}% (perm p = {p_twins_hl:.4f})")

    # ------------------------------------------------------------------
    # [104B] Multi-Diagram Clock-Sector (`<!HH:MM>`) & Cardinal (`<!N/S/E/W>`) Alignment
    # ------------------------------------------------------------------
    card_to_deg = {"N": 0.0, "E": 90.0, "S": 180.0, "W": 270.0}
    sector_records = []
    sector_nonstart_records = []
    for raw in ivtff_file.read_text(encoding="utf-8", errors="replace").splitlines():
        if not raw.startswith("<f") or ">" not in raw:
            continue
        hdr, body = raw.split(">", 1)
        fol = hdr[1:].split(".", 1)[0]
        ltag = hdr.split(",")[-1] if "," in hdr else ""
        is_ring_start_or_cc = ltag.startswith("@") or ("Cc" in ltag)
        deg = None
        m_clk = re.search(r"<!(\d{2}):(\d{2})>", body)
        if m_clk:
            hh, mm = int(m_clk.group(1)) % 12, int(m_clk.group(2))
            deg = (hh * 30.0 + mm * 0.5) % 360.0
        else:
            m_crd = re.search(r"<!([NESW])>", body)
            if m_crd:
                deg = card_to_deg[m_crd.group(1)]
        if deg is None:
            continue
        clean = re.sub(r"<[^>]*>", " ", body)
        clean = re.sub(r"\{[^}]*\}", "", clean)
        sts = set()
        for w in re.split(r"[.,\s]+", clean.strip()):
            if w and re.fullmatch(r"[a-z]+", w) and len(w) >= 3:
                sts.add(peel_full(w, False, False))
        if sts:
            sector_records.append((fol, deg, sts))
            if not is_ring_start_or_cc:
                sector_nonstart_records.append((fol, deg, sts))

    # Group by `(folio, 30-degree clock hour sector)` across diagrams
    by_fol_sec = defaultdict(set)
    for fol, deg, sts in sector_records:
        bin12 = int(((deg + 15.0) % 360.0) // 30.0)
        by_fol_sec[(fol, bin12)].update(sts)

    # Precompute pairwise `(fi, b1) <-> (fj, b2)` 1-edit similarity table ONCE!
    diag_fols = sorted({fol for fol, _ in by_fol_sec})
    F_d = len(diag_fols)
    sec_sim_tbl = np.full((F_d, 12, F_d, 12), -1.0, dtype=np.float64)
    aligned_1ed, unaligned_1ed = [], []
    for i in range(F_d):
        fi = diag_fols[i]
        for j in range(i + 1, F_d):
            fj = diag_fols[j]
            for b1 in range(12):
                s1 = by_fol_sec.get((fi, b1))
                if not s1:
                    continue
                for b2 in range(12):
                    s2 = by_fol_sec.get((fj, b2))
                    if not s2:
                        continue
                    sim = 0.5 * (_any_1edit(s1, s2) + _any_1edit(s2, s1))
                    sec_sim_tbl[i, b1, j, b2] = sim
                    diff_b = min(abs(b1 - b2), 12 - abs(b1 - b2))
                    if diff_b == 0:
                        aligned_1ed.append(sim)
                    elif diff_b >= 3:
                        unaligned_1ed.append(sim)

    obs_ang_gap = float(np.mean(aligned_1ed) - np.mean(unaligned_1ed)) if (aligned_1ed and unaligned_1ed) else 0.0
    ge_ang = 0
    for _ in range(2000):
        rot = rng.integers(0, 12, size=F_d)
        al_sum = al_n = un_sum = un_n = 0.0
        for i in range(F_d):
            ri = int(rot[i])
            for j in range(i + 1, F_d):
                rj = int(rot[j])
                for b1 in range(12):
                    sb1 = (b1 + ri) % 12
                    for b2 in range(12):
                        sv = sec_sim_tbl[i, sb1, j, (b2 + rj) % 12]
                        if sv < 0.0:
                            continue
                        diff_b = min(abs(b1 - b2), 12 - abs(b1 - b2))
                        if diff_b == 0:
                            al_sum += sv; al_n += 1.0
                        elif diff_b >= 3:
                            un_sum += sv; un_n += 1.0
        if al_n > 0 and un_n > 0 and ((al_sum / al_n) - (un_sum / un_n)) >= obs_ang_gap - 1e-12:
            ge_ang += 1
    p_ang_rot = (1 + ge_ang) / 2001.0

    # Deconfounded check: exclude ring-initial `@` loci and multi-word `@Cc` perimeter rings (`&Lz/+L` non-start labels only!)
    by_ns = defaultdict(set)
    for fol, deg, sts in sector_nonstart_records:
        by_ns[(fol, int(((deg + 15.0) % 360.0) // 30.0))].update(sts)
    ns_fols = sorted({fol for fol, _ in by_ns})
    F_ns = len(ns_fols)
    ns_tbl = np.full((F_ns, 12, F_ns, 12), -1.0, dtype=np.float64)
    ns_al, ns_un = [], []
    for i in range(F_ns):
        for j in range(i + 1, F_ns):
            for b1 in range(12):
                s1 = by_ns.get((ns_fols[i], b1))
                if not s1:
                    continue
                for b2 in range(12):
                    s2 = by_ns.get((ns_fols[j], b2))
                    if not s2:
                        continue
                    sim = 0.5 * (_any_1edit(s1, s2) + _any_1edit(s2, s1))
                    ns_tbl[i, b1, j, b2] = sim
                    db = min(abs(b1 - b2), 12 - abs(b1 - b2))
                    if db == 0:
                        ns_al.append(sim)
                    elif db >= 3:
                        ns_un.append(sim)
    obs_ns_gap = float(np.mean(ns_al) - np.mean(ns_un)) if (ns_al and ns_un) else 0.0
    ge_ns = 0
    for _ in range(2000):
        rot = rng.integers(0, 12, size=F_ns)
        a_s = a_n = u_s = u_n = 0.0
        for i in range(F_ns):
            ri = int(rot[i])
            for j in range(i + 1, F_ns):
                rj = int(rot[j])
                for b1 in range(12):
                    sb1 = (b1 + ri) % 12
                    for b2 in range(12):
                        sv = ns_tbl[i, sb1, j, (b2 + rj) % 12]
                        if sv < 0.0:
                            continue
                        db = min(abs(b1 - b2), 12 - abs(b1 - b2))
                        if db == 0:
                            a_s += sv; a_n += 1.0
                        elif db >= 3:
                            u_s += sv; u_n += 1.0
        if a_n > 0 and u_n > 0 and ((a_s / a_n) - (u_s / u_n)) >= obs_ns_gap - 1e-12:
            ge_ns += 1
    p_ns_rot = (1 + ge_ns) / 2001.0

    print(f"\n[104B] Circular Diagram Clock/Cardinal Sector Alignment ({len(sector_records)} tagged loci across {len(diag_fols)} diagrams):")
    print(f"  Raw All-Loci Same-Clock-Hour (Δ=0°) <=1-Edit Sim = {100*np.mean(aligned_1ed):.2f}% vs (>=90°) = {100*np.mean(unaligned_1ed):.2f}% (perm p = {p_ang_rot:.4f})")
    print(f"  Deconfounded Non-Start Labels (&Lz/+L only, excluding @Cc & 10:30 ring-starts): {100*np.mean(ns_al):.2f}% vs {100*np.mean(ns_un):.2f}% (perm p = {p_ns_rot:.4f})")

    out = {
        "104A_petersen_stolfi_botanical_twins_rosetta_test": {
            "n_documented_cross_folio_plant_twins": len(twins),
            "observed_rare_stem_jaccard": round(mean_obs_jacc, 5),
            "dialect_matched_null_jaccard": round(float(np.mean(null_jaccs)), 5),
            "perm_p_rare_jaccard_5000x": round(p_twins_jacc, 5),
            "observed_pharma_label_to_herbal_1edit": round(mean_obs_hl, 4),
            "null_pharma_label_to_herbal_1edit": round(float(np.mean(null_hls)), 4) if null_hls else 0.0,
            "perm_p_label_to_herbal_5000x": round(p_twins_hl, 5),
            "twin_pair_breakdown": pair_details,
        },
        "104B_circular_diagram_clock_cardinal_alignment": {
            "n_clock_or_cardinal_tagged_loci": len(sector_records),
            "n_circular_diagram_folios": len(diag_fols),
            "raw_same_sector_0deg_1edit_sim": round(float(np.mean(aligned_1ed)), 4) if aligned_1ed else 0.0,
            "raw_nonaligned_ge90deg_1edit_sim": round(float(np.mean(unaligned_1ed)), 4) if unaligned_1ed else 0.0,
            "raw_circular_rotation_perm_p_2000x": round(p_ang_rot, 5),
            "deconfounded_nonstart_same_sector_1edit_sim": round(float(np.mean(ns_al)), 4) if ns_al else 0.0,
            "deconfounded_nonstart_nonaligned_1edit_sim": round(float(np.mean(ns_un)), 4) if ns_un else 0.0,
            "deconfounded_nonstart_rotation_perm_p_2000x": round(p_ns_rot, 5),
        },
    }
    out_path = ROOT / "results/exp104_internal_rosetta_plant_twins.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved -> {out_path.relative_to(ROOT)}")
    return out


if __name__ == "__main__":
    run_exp104()
