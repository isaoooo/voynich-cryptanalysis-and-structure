#!/usr/bin/env python3
"""
Experiment 103: Local Diagram-to-Text Spatial & Topological Isomorphism
(`Pharma` Horizontal Container/Root Bands, `Rosettes` 9-Disc Planar Graph, and `Balneo` Nymph Coupling).

Moves beyond whole-page `DINOv2` pixels to test **local spatial proximity & discrete diagram topology**:
  [103A] Pharmaceutical Multi-Band Intra-Page Label-to-Prose Coupling & Count Topology (`f88r–f102v`):
    - Segments all `$I=P` Pharmaceutical folios into ordered horizontal composite bands:
      `Band k = [Container @Lc + Miniature Plant-Part Labels @Lf] -> [Immediately Subjoined @P Paragraph]`.
    - **Intra-Page Spatial Specificity (`ZERO page, scribe, or dialect confound!`)**: on pages containing
      `>= 2` labeled bands, tests whether `Band k`'s `@Lc/@Lf` diagram labels share higher stem overlap
      and `<= 1`-edit root match with their **immediately subjoined `@P` paragraph (`Δband == 0`)** than
      with **other `@P` paragraphs on the EXACT SAME PAGE (`Δband >= 1`)** (`5,000x` within-page perm `p`).
    - **Diagram-Count Topology**: tests Spearman correlation across bands between the number of `@Lc/@Lf`
      labels in `Band k` and the subjoined `@P` paragraph's token count, line count, and sub-clauses.

  [103B] Rosettes (`fRos`) `3 x 3` Planar `9`-Disc Graph & Balneological (`Quire 13`) Nymph Labels:
    - Maps `<fRos>` `<!circle:locus>` labels onto the exact `3 x 3` planar grid of the `9` Rosette discs
      (`1..9`, Manhattan topological distance `d_G in {1, 2, 3, 4}`), testing via a `5,000x` Mantel node
      permutation whether physically adjacent discs share elevated stem / morphological similarity.
    - Tests on `Quire 13` (`Scribe 2`, `Currier B` Balneological folios `f75r–f84v`) whether `@Ln` nymph
      labels couple preferentially to the **same page's `@Pb/@P0` bath prose** vs. other `Scribe 2`
      `Quire 13` bath pages (`eliminating hand and section confounds`).
"""
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp23_canonical_stem_peeling_and_reanalysis import learn_unsupervised_commutation_peeler
from exp102_substem_2d_axes_and_differential_semantics import _levenshtein


def _min_edit_match_rate(lbl_stems: list[str], prose_stems: set[str], max_dist: int = 1) -> float:
    if not lbl_stems or not prose_stems:
        return 0.0
    hits = 0
    for ls in lbl_stems:
        if ls in prose_stems:
            hits += 1
        elif max_dist >= 1 and len(ls) >= 4 and any(abs(len(ls) - len(ps)) <= 1 and _levenshtein(ls, ps) <= 1 for ps in prose_stems if len(ps) >= 4):
            hits += 1
    return hits / len(lbl_stems)


def run_exp103() -> dict:
    print("=" * 72)
    print("EXP 103: LOCAL DIAGRAM-TEXT BAND COUPLING & GRAPH TOPOLOGY")
    print("=" * 72)

    lines, _, fmeta = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
    p_recs = [(l.folio, bool(l.is_para_start_line), set(), [t.word for t in l.tokens]) for l in lines if l.locus_class == "P" and len(l.tokens) >= 2]
    _, peel_full, _ = learn_unsupervised_commutation_peeler(p_recs)

    glob_p_cnt = Counter()
    for l in lines:
        if l.locus_class == "P":
            ws = [t.word for t in l.tokens]
            L = len(ws)
            for j, w in enumerate(ws):
                glob_p_cnt[peel_full(w, bool(l.is_para_start_line and j == 0), j == L - 1)] += 1

    # ------------------------------------------------------------------
    # [103A] Pharmaceutical Multi-Band Intra-Page Spatial Specificity & Count Topology
    # ------------------------------------------------------------------
    pharma_by_fol = defaultdict(list)
    for l in lines:
        if fmeta.get(l.folio, {}).get("I") == "P" and l.tokens:
            pharma_by_fol[l.folio].append(l)

    all_bands = []
    bands_by_fol = defaultdict(list)
    for fol in sorted(pharma_by_fol):
        cur_lbls = []
        cur_p_lines = []
        in_prose = False
        for l in pharma_by_fol[fol]:
            lt = l.locus_type.lstrip("@&+*~=")
            is_lbl = lt.startswith(("Lf", "Lc", "L0"))
            is_pr = l.locus_class == "P"
            if is_lbl:
                if in_prose and cur_lbls and cur_p_lines:
                    b = {"folio": fol, "lbl_lines": cur_lbls, "prose_lines": cur_p_lines}
                    all_bands.append(b)
                    bands_by_fol[fol].append(b)
                    cur_lbls, cur_p_lines = [], []
                in_prose = False
                cur_lbls.append(l)
            elif is_pr:
                if l.is_para_start_line and in_prose and cur_lbls and cur_p_lines:
                    # Multiple paragraphs under one label row: attach to first subjoined paragraph or keep together
                    pass
                in_prose = True
                cur_p_lines.append(l)
        if cur_lbls and cur_p_lines:
            b = {"folio": fol, "lbl_lines": cur_lbls, "prose_lines": cur_p_lines}
            all_bands.append(b)
            bands_by_fol[fol].append(b)

    # Extract stems per band (`filtering ultra-ubiquitous top-10 function words so matches reflect content/roots`)
    top10_stop = {s for s, _ in sorted(glob_p_cnt.items(), key=lambda kv: (-kv[1], kv[0]))[:10]}
    for b in all_bands:
        lsts = []
        n_lc = n_lf = 0
        for l in b["lbl_lines"]:
            lt = l.locus_type.lstrip("@&+*~=")
            if lt.startswith("Lc"):
                n_lc += 1
            else:
                n_lf += 1
            ws = [t.word for t in l.tokens]
            for j, w in enumerate(ws):
                st = peel_full(w, False, False)
                if len(st) >= 3 and st not in top10_stop:
                    lsts.append(st)
        psts = set()
        n_ptoks = 0
        n_resets = 0
        for l in b["prose_lines"]:
            ws = [t.word for t in l.tokens]
            L = len(ws)
            n_ptoks += L
            n_resets += 1  # base clause per line + internal resets approximated via terminal-coda interior words
            for j, w in enumerate(ws):
                st = peel_full(w, bool(l.is_para_start_line and j == 0), j == L - 1)
                if len(st) >= 3 and st not in top10_stop:
                    psts.add(st)
                if 0 < j < L - 1 and (w.endswith(("y", "m", "am", "dy")) and ws[j + 1][:2] in ("qo", "sh", "ch", "ok", "ot")):
                    n_resets += 0.5
        b["lbl_stems"] = lsts
        b["prose_stem_set"] = psts
        b["n_labels"] = len(b["lbl_lines"])
        b["n_lc_containers"] = n_lc
        b["n_lf_plantparts"] = n_lf
        b["n_prose_lines"] = len(b["prose_lines"])
        b["n_prose_tokens"] = n_ptoks
        b["est_subclauses"] = n_resets

    # Intra-page same-band vs cross-band test on multi-band pages (`precompute per-folio B x B matrix!`)
    multiband_fols = [f for f, bs in bands_by_fol.items() if len(bs) >= 2]
    same_band_exact, diff_band_exact = [], []
    same_band_1ed, diff_band_1ed = [], []
    fol_ed_mats = {}
    fol_valid_rows = {}
    for f in multiband_fols:
        bs = bands_by_fol[f]
        B = len(bs)
        em = np.zeros((B, B), dtype=np.float64)
        vrows = []
        for i in range(B):
            if not bs[i]["lbl_stems"]:
                continue
            vrows.append(i)
            for j in range(B):
                ex_r = _min_edit_match_rate(bs[i]["lbl_stems"], bs[j]["prose_stem_set"], max_dist=0)
                ed_r = _min_edit_match_rate(bs[i]["lbl_stems"], bs[j]["prose_stem_set"], max_dist=1)
                em[i, j] = ed_r
                if i == j:
                    same_band_exact.append(ex_r)
                    same_band_1ed.append(ed_r)
                else:
                    diff_band_exact.append(ex_r)
                    diff_band_1ed.append(ed_r)
        fol_ed_mats[f] = em
        fol_valid_rows[f] = vrows

    obs_gap_1ed = float(np.mean(same_band_1ed) - np.mean(diff_band_1ed)) if (same_band_1ed and diff_band_1ed) else 0.0
    rng = np.random.default_rng(10301)
    ge_b = 0
    for _ in range(5000):
        sb, db = [], []
        for f in multiband_fols:
            em = fol_ed_mats[f]
            B = em.shape[0]
            perm_j = rng.permutation(B)
            for i in fol_valid_rows[f]:
                for j in range(B):
                    val = float(em[i, perm_j[j]])
                    if i == j:
                        sb.append(val)
                    else:
                        db.append(val)
        if sb and db and (float(np.mean(sb) - np.mean(db)) >= obs_gap_1ed - 1e-12):
            ge_b += 1
    p_band_perm = (1 + ge_b) / 5001.0

    # Quantitative count isomorphism across all Pharma bands
    n_lbl_vec = np.array([b["n_labels"] for b in all_bands], dtype=np.float64)
    n_tok_vec = np.array([b["n_prose_tokens"] for b in all_bands], dtype=np.float64)
    n_sub_vec = np.array([b["est_subclauses"] for b in all_bands], dtype=np.float64)
    r_cnt_tok, p_cnt_tok = spearmanr(n_lbl_vec, n_tok_vec)
    r_cnt_sub, p_cnt_sub = spearmanr(n_lbl_vec, n_sub_vec)

    print(f"\n[103A] Pharma Local Horizontal Bands ({len(all_bands)} bands across {len(bands_by_fol)} folios; {len(multiband_fols)} multi-band folios):")
    print(f"  Intra-Page Same-Band vs Other-Band Exact Stem Match: {100*np.mean(same_band_exact):.2f}% vs {100*np.mean(diff_band_exact):.2f}%")
    print(f"  Intra-Page Same-Band vs Other-Band <=1-Edit Root Match: {100*np.mean(same_band_1ed):.2f}% vs {100*np.mean(diff_band_1ed):.2f}% (within-page perm p = {p_band_perm:.4f})")
    print(f"  Diagram Label Count <-> Subjoined @P Tokens r = {r_cnt_tok:+.4f} (p = {p_cnt_tok:.4f}) | <-> Sub-Clauses r = {r_cnt_sub:+.4f} (p = {p_cnt_sub:.4f})")

    # ------------------------------------------------------------------
    # [103B] Rosettes (`fRos`) 9-Disc Planar Grid Topology & Quire-13 Balneological Nymph Coupling
    # ------------------------------------------------------------------
    # Parse `<fRos>` lines with `<!circle:locus>` tags directly from ZL3b-n.txt
    disc_stems = defaultdict(Counter)
    for raw in (ROOT / "data/ZL3b-n.txt").read_text(encoding="utf-8", errors="replace").splitlines():
        if not raw.startswith("<fRos."):
            continue
        body = raw.split(">", 1)[1]
        m_c = re.search(r"<!([1-9]):[0-9]+>", body)
        if not m_c:
            continue
        c_id = int(m_c.group(1))
        clean = re.sub(r"<[^>]*>", " ", body)
        clean = re.sub(r"\{[^}]*\}", "", clean)
        for w in re.split(r"[.,\s]+", clean.strip()):
            if w and re.fullmatch(r"[a-z]+", w) and len(w) >= 2:
                st = peel_full(w, False, False)
                disc_stems[c_id][st] += 1

    active_discs = sorted(c for c in range(1, 10) if sum(disc_stems[c].values()) >= 3)
    # 3x3 coordinates from Zandbergen header: cols=(0: 1,2,3), (1: 4,5,6), (2: 7,8,9)
    coords = {c: ((c - 1) % 3, (c - 1) // 3) for c in active_discs}
    ros_vocab = sorted({s for c in active_discs for s in disc_stems[c]})
    rv_i = {s: i for i, s in enumerate(ros_vocab)}
    D_mat = np.zeros((len(active_discs), len(ros_vocab)), dtype=np.float64)
    for idx_c, c in enumerate(active_discs):
        for s, cnt in disc_stems[c].items():
            D_mat[idx_c, rv_i[s]] = float(cnt)
        nrm = float(np.linalg.norm(D_mat[idx_c]))
        if nrm > 0:
            D_mat[idx_c] /= nrm

    n_ad = len(active_discs)
    ros_sim_mat = np.zeros((n_ad, n_ad), dtype=np.float64)
    prox_vec, sim_vec = [], []
    for i in range(n_ad):
        for j in range(i + 1, n_ad):
            ci, cj = active_discs[i], active_discs[j]
            d_manh = abs(coords[ci][0] - coords[cj][0]) + abs(coords[ci][1] - coords[cj][1])
            prox_vec.append(-float(d_manh))
            st_i = list(disc_stems[ci].keys())
            st_j = set(disc_stems[cj].keys())
            ed_sim = 0.5 * (_min_edit_match_rate(st_i, st_j, 1) + _min_edit_match_rate(list(st_j), set(st_i), 1))
            sv = 0.5 * float(np.dot(D_mat[i], D_mat[j])) + 0.5 * ed_sim
            ros_sim_mat[i, j] = ros_sim_mat[j, i] = sv
            sim_vec.append(sv)

    r_mantel_ros = float(spearmanr(prox_vec, sim_vec)[0]) if len(prox_vec) >= 3 else 0.0
    ge_ros = 0
    for _ in range(5000):
        perm = rng.permutation(n_ad)
        psim = [float(ros_sim_mat[perm[i], perm[j]]) for i in range(n_ad) for j in range(i + 1, n_ad)]
        if float(spearmanr(prox_vec, psim)[0]) >= r_mantel_ros - 1e-12:
            ge_ros += 1
    p_mantel_ros = (1 + ge_ros) / 5001.0

    # Balneological Quire 13 (`Scribe 2, Currier B`): `@Ln` nymph labels vs same-page `@Pb/@P0` bath prose
    bal_ln = defaultdict(list)
    bal_pr = defaultdict(set)
    for l in lines:
        m = fmeta.get(l.folio, {})
        if m.get("I") != "B" or not l.tokens:
            continue
        lt = l.locus_type.lstrip("@&+*~=")
        ws = [t.word for t in l.tokens]
        L = len(ws)
        if lt.startswith("Ln"):
            for w in ws:
                st = peel_full(w, False, False)
                if len(st) >= 3 and st not in top10_stop:
                    bal_ln[l.folio].append(st)
        elif l.locus_class == "P":
            for j, w in enumerate(ws):
                st = peel_full(w, bool(l.is_para_start_line and j == 0), j == L - 1)
                if len(st) >= 3 and st not in top10_stop:
                    bal_pr[l.folio].add(st)

    bal_fols = sorted(f for f in bal_ln if bal_ln[f] and bal_pr[f])
    all_bpr = sorted(bal_pr)
    bpr_idx = {f: idx for idx, f in enumerate(all_bpr)}
    bal_mat = np.zeros((len(bal_fols), len(all_bpr)), dtype=np.float64)
    bal_same_1ed, bal_other_1ed = [], []
    for i1, f1 in enumerate(bal_fols):
        for i2, f2 in enumerate(all_bpr):
            val = _min_edit_match_rate(bal_ln[f1], bal_pr[f2], max_dist=1)
            bal_mat[i1, i2] = val
            if f1 == f2:
                bal_same_1ed.append(val)
            else:
                bal_other_1ed.append(val)
    obs_bal_diff = float(np.mean(bal_same_1ed) - np.mean(bal_other_1ed)) if bal_same_1ed else 0.0
    self_cols = [bpr_idx[f1] for f1 in bal_fols]
    ge_bal = 0
    for _ in range(5000):
        perm = rng.permutation(len(all_bpr))
        s_v, o_v = [], []
        for i1 in range(len(bal_fols)):
            sc = self_cols[i1]
            for i2 in range(len(all_bpr)):
                val = float(bal_mat[i1, perm[i2]])
                if i2 == sc:
                    s_v.append(val)
                else:
                    o_v.append(val)
        if float(np.mean(s_v) - np.mean(o_v)) >= obs_bal_diff - 1e-12:
            ge_bal += 1
    p_bal_perm = (1 + ge_bal) / 5001.0

    print(f"\n[103B] Rosettes 9-Disc Topology ({len(active_discs)} discs) & Balneological Quire-13 Nymph Labels ({len(bal_fols)} folios):")
    print(f"  Rosettes 3x3 Grid Proximity <-> Stem/Morphology Mantel r = {r_mantel_ros:+.4f} (5000x perm p = {p_mantel_ros:.4f})")
    print(f"  Balneo @Ln Nymph <-> Same-Page Bath Prose <=1-Edit Match: {100*np.mean(bal_same_1ed):.2f}% vs Other Quire-13 Pages {100*np.mean(bal_other_1ed):.2f}% (perm p = {p_bal_perm:.4f})")

    out = {
        "103A_pharma_local_horizontal_band_correspondence": {
            "n_pharma_folios": len(bands_by_fol),
            "n_total_bands": len(all_bands),
            "n_multiband_folios": len(multiband_fols),
            "intrapage_same_band_exact_match": round(float(np.mean(same_band_exact)), 4) if same_band_exact else 0.0,
            "intrapage_other_band_exact_match": round(float(np.mean(diff_band_exact)), 4) if diff_band_exact else 0.0,
            "intrapage_same_band_1edit_match": round(float(np.mean(same_band_1ed)), 4) if same_band_1ed else 0.0,
            "intrapage_other_band_1edit_match": round(float(np.mean(diff_band_1ed)), 4) if diff_band_1ed else 0.0,
            "intrapage_band_specificity_perm_p": round(p_band_perm, 5),
            "label_count_to_prose_tokens_r": round(float(r_cnt_tok), 4),
            "label_count_to_prose_tokens_p": float(p_cnt_tok),
            "label_count_to_subclauses_r": round(float(r_cnt_sub), 4),
            "label_count_to_subclauses_p": float(p_cnt_sub),
        },
        "103B_rosettes_9disc_and_balneo_topology": {
            "n_active_rosette_discs": len(active_discs),
            "rosette_3x3_mantel_spearman_r": round(r_mantel_ros, 4),
            "rosette_mantel_perm_p_5000x": round(p_mantel_ros, 5),
            "n_balneo_nymph_labeled_folios": len(bal_fols),
            "balneo_same_page_1edit_match": round(float(np.mean(bal_same_1ed)), 4) if bal_same_1ed else 0.0,
            "balneo_other_quire13_page_1edit_match": round(float(np.mean(bal_other_1ed)), 4) if bal_other_1ed else 0.0,
            "balneo_same_page_perm_p_5000x": round(p_bal_perm, 5),
        },
    }
    out_path = ROOT / "results/exp103_local_diagram_topology.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved -> {out_path.relative_to(ROOT)}")
    return out


if __name__ == "__main__":
    run_exp103()
