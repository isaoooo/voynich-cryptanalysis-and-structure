#!/usr/bin/env python3
"""
Experiment 102: Confound-Controlled 2D Orthogonal Sub-Stem Decomposition
(`[Axis 1: Grammatical Slot] ⊥ [Axis 2: Thematic Domain]`), Intra-Stem Positional Localization,
and `569`-Stem Differential Meaning Network (`Odd -> Blind Even` Replication).

Tackles two central structural-semantic questions:
  [102A] Orthogonal Sub-Stem Coordinate System (`w_slot ⊥ w_domain`) & Intra-Stem Localization:
    - Building on `Exp94B`, strictly controls **both continuous line position AND Currier A/B dialect**
      by residualizing thematic section affinity (`Herbal H` vs. non-Herbal `Pharma/Balneo/Recipes`)
      on `(rel_pos, is_Currier_A)` strictly on Odd Quires!
    - Learns `w_slot` (predicting continuous grammatical line position) and `w_dom_orth` (projected
      onto the orthogonal complement `w_slot · w_dom_orth == 0.0` in standardized feature space!),
      evaluating **zero-shot on Held-Out Even-Quire `OOV` stems** (`never seen in Odd Quires`).
    - Partitions sub-stem spelling features into **Onset (`initial 1–2 chars`)**, **Medial Core**,
      and **Coda (`terminal 1–2 chars`)** to test whether grammatical slot vs. thematic domain are
      spatially segregated inside Voynich stems (`[Root/Domain Onset+Core] + [Slot/Case Coda]`).

  [102B] Differential Stem-Pair Meaning & Relation Taxonomy (`161,596` Pairs over `569` Stems):
    - Measures 6 differential coordinates for every stem pair `(A, B)`:
        1. `ctx_cos` (bilateral neighbor substitutability),
        2. `slot_sim` (`1 - |pos_A - pos_B|`),
        3. `edit_sim` (`1 - edit_dist / max_len`),
        4. `sec_jsd` (thematic section divergence),
        5. `dialect_gap` (`|CurrierA%_A - CurrierA%_B|`),
        6. `nest_asym` (context support inclusion of rarer stem inside broader hypernym/operator).
    - Partitions high-context-similarity stem pairs into four functional relation classes (`Intra-Scribe
      Allographs`, `Cross-Dialect Cognates`, `Same-Slot Contrastive Co-Hyponyms`, and `Nested
      Hypernym/Hyponym Pairs`) and validates **Odd -> Blind Even relational persistence**.
"""
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp23_canonical_stem_peeling_and_reanalysis import learn_unsupervised_commutation_peeler
from exp73_zeroshot_oov_morphology_slot_prediction import _featurize_spelling


def _levenshtein(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    dp = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        prev = dp[0]
        dp[0] = i
        for j, cb in enumerate(b, 1):
            cur = dp[j]
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + (0 if ca == cb else 1))
            prev = cur
    return dp[-1]


def _jsd_bits(p: np.ndarray, q: np.ndarray) -> float:
    p = np.maximum(p, 1e-12); p /= p.sum()
    q = np.maximum(q, 1e-12); q /= q.sum()
    m = 0.5 * (p + q)
    return float(0.5 * (np.sum(p * np.log2(p / m)) + np.sum(q * np.log2(q / m))))


def _feature_zone(feat: str) -> str:
    """Classifies `_featurize_spelling` feature tags into Onset, Core, or Coda."""
    if feat.startswith(("PRE1:", "PRE2:", "PRE3:", "INIT_GAL:")):
        return "ONSET"
    if feat.startswith(("SUF1:", "SUF2:", "SUF3:", "END_M:", "END_Y:", "END_RLN:")):
        return "CODA"
    return "CORE"


def run_exp102() -> dict:
    print("=" * 72)
    print("EXP 102: 2D ORTHOGONAL SUB-STEM AXES & 569-STEM DIFFERENTIAL SEMANTICS")
    print("=" * 72)

    lines, _, fmeta = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
    all_q = sorted({m.get("Q", "?") for m in fmeta.values() if m.get("Q", "?") != "?"})
    odd_q = {q for i, q in enumerate(all_q) if i % 2 == 0}
    even_q = {q for i, q in enumerate(all_q) if i % 2 == 1}

    p_lines = [l for l in lines if l.locus_class == "P" and len(l.tokens) >= 3]
    p_recs = [(l.folio, bool(l.is_para_start_line), set(), [t.word for t in l.tokens]) for l in p_lines]
    _, peel_full, _ = learn_unsupervised_commutation_peeler(p_recs)

    # ------------------------------------------------------------------
    # [102A] 2D Orthogonal Sub-Stem Decomposition (`Grammar ⊥ Dialect-Controlled Domain`)
    # ------------------------------------------------------------------
    odd_pos, even_pos = defaultdict(list), defaultdict(list)
    odd_sec, even_sec = defaultdict(Counter), defaultdict(Counter)
    odd_dia, even_dia = defaultdict(Counter), defaultdict(Counter)

    for l in p_lines:
        m = fmeta.get(l.folio, {})
        q, sec, dia = m.get("Q", "?"), m.get("I", "?"), m.get("L", "?")
        if sec not in ("H", "P", "B", "S", "C", "Z") or dia not in ("A", "B"):
            continue
        ws = [t.word for t in l.tokens]
        L = len(ws)
        for j, w in enumerate(ws):
            st = peel_full(w, bool(l.is_para_start_line and j == 0), j == L - 1)
            rp = j / (L - 1)
            if q in odd_q:
                odd_pos[st].append(rp)
                odd_sec[st][sec] += 1
                odd_dia[st][dia] += 1
            elif q in even_q:
                even_pos[st].append(rp)
                even_sec[st][sec] += 1
                even_dia[st][dia] += 1

    tr_st = sorted([s for s, ps in odd_pos.items() if len(ps) >= 4])
    oov_st = sorted([s for s, ps in even_pos.items() if len(ps) >= 3 and s not in odd_pos])

    fc = Counter(f for s in tr_st for f in _featurize_spelling(s))
    vf = sorted([f for f, c in fc.items() if c >= 4])
    fi = {f: i for i, f in enumerate(vf)}
    D = len(vf)

    X_tr = np.zeros((len(tr_st), D), dtype=np.float64)
    for i, s in enumerate(tr_st):
        for f in _featurize_spelling(s):
            if f in fi:
                X_tr[i, fi[f]] = 1.0
    X_te = np.zeros((len(oov_st), D), dtype=np.float64)
    for i, s in enumerate(oov_st):
        for f in _featurize_spelling(s):
            if f in fi:
                X_te[i, fi[f]] = 1.0

    mu = X_tr.mean(axis=0, keepdims=True)
    sd = np.maximum(X_tr.std(axis=0, keepdims=True), 1e-8)
    Z_tr = (X_tr - mu) / sd
    Z_te = (X_te - mu) / sd

    y_slot_tr = np.array([float(np.mean(odd_pos[s])) for s in tr_st], dtype=np.float64)
    y_slot_te = np.array([float(np.mean(even_pos[s])) for s in oov_st], dtype=np.float64)

    # Thematic Domain target: Procedural/Recipe-Balneo (`B+S+P`) minus Botanical-Astro (`H+Z+C`),
    # residualized on BOTH continuous `slot_pos` AND `Currier_A_share` (`strictly on Odd Quires!`)
    def _proc_share(sec_c: Counter) -> float:
        tot = max(sum(sec_c.values()), 1)
        return (sec_c["B"] + sec_c["S"] + sec_c["P"]) / tot

    raw_dom_tr = np.array([_proc_share(odd_sec[s]) for s in tr_st], dtype=np.float64)
    raw_dom_te = np.array([_proc_share(even_sec[s]) for s in oov_st], dtype=np.float64)
    dia_a_tr = np.array([odd_dia[s]["A"] / max(sum(odd_dia[s].values()), 1) for s in tr_st], dtype=np.float64)
    dia_a_te = np.array([even_dia[s]["A"] / max(sum(even_dia[s].values()), 1) for s in oov_st], dtype=np.float64)

    C_tr = np.column_stack([np.ones(len(tr_st)), y_slot_tr, dia_a_tr])
    C_te = np.column_stack([np.ones(len(oov_st)), y_slot_te, dia_a_te])
    beta_conf, _, _, _ = np.linalg.lstsq(C_tr, raw_dom_tr, rcond=None)
    y_dom_tr = raw_dom_tr - C_tr @ beta_conf
    y_dom_te = raw_dom_te - C_te @ beta_conf

    # Axis 1: Grammatical Slot vector `w_slot`
    w_slot = np.linalg.solve(Z_tr.T @ Z_tr + 15.0 * np.eye(D), Z_tr.T @ (y_slot_tr - y_slot_tr.mean()))
    # Axis 2: Domain vector projected onto EXACT orthogonal complement of `w_slot` (`w_slot · w_dom_orth == 0`)!
    w_dom_raw = np.linalg.solve(Z_tr.T @ Z_tr + 20.0 * np.eye(D), Z_tr.T @ y_dom_tr)
    u_slot = w_slot / max(float(np.linalg.norm(w_slot)), 1e-12)
    w_dom_orth = w_dom_raw - float(np.dot(w_dom_raw, u_slot)) * u_slot
    cos_axes = float(np.dot(w_slot, w_dom_orth) / max(np.linalg.norm(w_slot) * np.linalg.norm(w_dom_orth), 1e-12))

    p_slot_oov = Z_te @ w_slot
    p_dom_oov = Z_te @ w_dom_orth
    r_ax1_slot, p_ax1_slot = spearmanr(p_slot_oov, y_slot_te)
    r_ax2_dom, _ = spearmanr(p_dom_oov, y_dom_te)
    r_cross_slot_dom, _ = spearmanr(p_slot_oov, y_dom_te)

    rng = np.random.default_rng(10201)
    ge_dom = sum(1 for _ in range(5000) if float(spearmanr(p_dom_oov, rng.permutation(y_dom_te))[0]) >= float(r_ax2_dom) - 1e-12)
    p_ax2_perm = (1 + ge_dom) / 5001.0

    # Intra-stem positional localization (`ONSET` vs `CORE` vs `CODA` weight-energy shares)
    zones = [_feature_zone(f) for f in vf]
    zone_shares = {}
    tot_e1 = max(float(np.sum(w_slot ** 2)), 1e-12)
    tot_e2 = max(float(np.sum(w_dom_orth ** 2)), 1e-12)
    for zn in ("ONSET", "CORE", "CODA"):
        idx_z = [i for i, z in enumerate(zones) if z == zn]
        e1 = 100.0 * float(np.sum(w_slot[idx_z] ** 2)) / tot_e1
        e2 = 100.0 * float(np.sum(w_dom_orth[idx_z] ** 2)) / tot_e2
        zone_shares[zn] = {
            "n_features": len(idx_z),
            "axis1_slot_energy_pct": round(e1, 2),
            "axis2_domain_energy_pct": round(e2, 2),
            "coda_vs_core_tilt": round(e1 - e2, 2),
        }

    top_slot_feats = [vf[i] for i in np.argsort(-np.abs(w_slot))[:6]]
    top_dom_feats = [vf[i] for i in np.argsort(-np.abs(w_dom_orth))[:6]]

    print(f"\n[102A] 2D Orthogonal Sub-Stem Axes on {len(oov_st)} Zero-Shot Even-Quire OOV Stems (w_slot · w_dom = {cos_axes:.2e}):")
    print(f"  Axis 1 (Grammar Slot) -> OOV Slot Pos r = {r_ax1_slot:+.4f} (p = {p_ax1_slot:.3e} | cross-leak to Domain r = {r_cross_slot_dom:+.4f})")
    print(f"  Axis 2 (Domain ⊥ Grammar, Pos+Dialect Residualized) -> OOV Domain r = {r_ax2_dom:+.4f} (5000x perm p = {p_ax2_perm:.4f})")
    print(f"  Intra-Stem Weight Energy Localization (Grammar vs Domain): {zone_shares}")

    # ------------------------------------------------------------------
    # [102B] 569-Stem Differential Meaning & Relation Taxonomy (`Odd -> Even` Replication)
    # ------------------------------------------------------------------
    lex_rows = list(csv.DictReader((ROOT / "data/ms408_stem_role_lexicon.csv").open(encoding="utf-8")))
    lex_stems = [r["stem"] for r in lex_rows]
    V = len(lex_stems)
    s2i = {s: i for i, s in enumerate(lex_stems)}

    def _build_ctx_and_stats(line_subset: list) -> tuple[np.ndarray, np.ndarray, list[set]]:
        cnt = np.zeros(V, dtype=np.float64)
        pos_sum = np.zeros(V, dtype=np.float64)
        top40_c = Counter()
        peeled = []
        for l in line_subset:
            ws = [t.word for t in l.tokens]
            L = len(ws)
            sts = [peel_full(w, bool(l.is_para_start_line and j == 0), j == L - 1) for j, w in enumerate(ws)]
            peeled.append(sts)
            for j, st in enumerate(sts):
                top40_c[st] += 1
                if st in s2i:
                    idx = s2i[st]
                    cnt[idx] += 1.0
                    pos_sum[idx] += j / (L - 1)
        top40 = [s for s, _ in sorted(top40_c.items(), key=lambda kv: (-kv[1], kv[0]))[:40]]
        t40_i = {s: i for i, s in enumerate(top40)}
        ctx = np.ones((V, 80), dtype=np.float64) * 0.02
        nbr_sets = [set() for _ in range(V)]
        for sts in peeled:
            L = len(sts)
            for j, st in enumerate(sts):
                if st not in s2i:
                    continue
                si = s2i[st]
                if j > 0 and sts[j - 1] in t40_i:
                    ctx[si, t40_i[sts[j - 1]]] += 1.0
                    nbr_sets[si].add(f"L:{sts[j - 1]}")
                if j < L - 1 and sts[j + 1] in t40_i:
                    ctx[si, 40 + t40_i[sts[j + 1]]] += 1.0
                    nbr_sets[si].add(f"R:{sts[j + 1]}")
        ctx_u = ctx / np.maximum(np.linalg.norm(ctx, axis=1, keepdims=True), 1e-12)
        mpos = np.where(cnt > 0, pos_sum / np.maximum(cnt, 1.0), 0.5)
        return ctx_u, mpos, nbr_sets

    ctx_full, mpos_full, nbr_full = _build_ctx_and_stats(p_lines)
    ctx_odd, _, _ = _build_ctx_and_stats([l for l in p_lines if fmeta.get(l.folio, {}).get("Q") in odd_q])
    ctx_even, _, _ = _build_ctx_and_stats([l for l in p_lines if fmeta.get(l.folio, {}).get("Q") in even_q])

    sec_vecs = np.ones((V, 6), dtype=np.float64) * 0.05
    sec_map = {"H": 0, "Z": 1, "B": 2, "P": 3, "C": 4, "S": 5}
    for l in p_lines:
        sc = fmeta.get(l.folio, {}).get("I", "?")
        if sc not in sec_map:
            continue
        ws = [t.word for t in l.tokens]
        L = len(ws)
        for j, w in enumerate(ws):
            st = peel_full(w, bool(l.is_para_start_line and j == 0), j == L - 1)
            if st in s2i:
                sec_vecs[s2i[st], sec_map[sc]] += 1.0

    counts_full = np.array([float(r["total_p_count"]) for r in lex_rows], dtype=np.float64)
    currier_a = np.array([float(r["currier_a_pct"]) / 100.0 for r in lex_rows], dtype=np.float64)

    # Classify high-substitutability pairs among stems with count >= 20 (`robust context profiles`)
    active_idx = [i for i in range(V) if counts_full[i] >= 20]
    rel_classes = defaultdict(list)
    odd_pair_cos, even_pair_cos = [], []

    for ii in range(len(active_idx)):
        a = active_idx[ii]
        for jj in range(ii + 1, len(active_idx)):
            b = active_idx[jj]
            odd_pair_cos.append(float(np.dot(ctx_odd[a], ctx_odd[b])))
            even_pair_cos.append(float(np.dot(ctx_even[a], ctx_even[b])))

            ccos = float(np.dot(ctx_full[a], ctx_full[b]))
            if ccos < 0.72:
                continue
            sa, sb = lex_stems[a], lex_stems[b]
            slot_sim = 1.0 - abs(float(mpos_full[a] - mpos_full[b]))
            ed_sim = 1.0 - _levenshtein(sa, sb) / max(len(sa), len(sb), 1)
            s_jsd = _jsd_bits(sec_vecs[a], sec_vecs[b])
            d_gap = abs(float(currier_a[a] - currier_a[b]))

            hi, lo = (a, b) if counts_full[a] >= counts_full[b] else (b, a)
            inc = len(nbr_full[lo] & nbr_full[hi]) / max(len(nbr_full[lo]), 1)

            rec = {
                "stem_a": sa,
                "stem_b": sb,
                "ctx_cos": round(ccos, 4),
                "slot_sim": round(slot_sim, 4),
                "edit_sim": round(ed_sim, 4),
                "sec_jsd_bits": round(s_jsd, 4),
                "dialect_gap": round(d_gap, 4),
            }
            if ed_sim >= 0.65 and slot_sim >= 0.95 and s_jsd <= 0.14 and d_gap <= 0.25:
                rel_classes["Class1_IntraDialect_Allographs"].append(rec)
            elif d_gap >= 0.55 and slot_sim >= 0.93:
                rel_classes["Class2_CrossDialect_Cognates"].append(rec)
            elif ed_sim < 0.60 and slot_sim >= 0.95 and s_jsd >= 0.28:
                rel_classes["Class3_SameSlot_Contrastive_CoHyponyms"].append(rec)
            elif counts_full[hi] >= 4.0 * counts_full[lo] and inc >= 0.75 and slot_sim >= 0.93:
                rec["hypernym"] = lex_stems[hi]
                rec["hyponym"] = lex_stems[lo]
                rec["context_inclusion_rate"] = round(inc, 4)
                rel_classes["Class4_Nested_Hypernym_Hyponym"].append(rec)

    r_rel_persist, p_rel_persist = spearmanr(odd_pair_cos, even_pair_cos)

    for k in rel_classes:
        rel_classes[k].sort(key=lambda d: -d["ctx_cos"])

    print(f"\n[102B] 569-Stem Differential Meaning Taxonomy (Active count>=20 pairs={len(odd_pair_cos)} | Odd->Even ctx r={r_rel_persist:+.4f}, p={p_rel_persist:.3e}):")
    for k in sorted(rel_classes):
        ex = rel_classes[k][0] if rel_classes[k] else {}
        print(f"  {k:42s}: {len(rel_classes[k]):4d} pairs | Top: {ex.get('stem_a','?')}<->{ex.get('stem_b','?')} (cos={ex.get('ctx_cos',0):.3f})")

    out = {
        "102A_orthogonal_2d_substem_decomposition": {
            "n_odd_train_stems": len(tr_st),
            "n_even_blind_oov_stems": len(oov_st),
            "orthogonality_dot_cosine": round(cos_axes, 12),
            "axis1_slot_oov_spearman_r": round(float(r_ax1_slot), 4),
            "axis1_slot_oov_p": float(p_ax1_slot),
            "axis1_to_domain_crossleak_r": round(float(r_cross_slot_dom), 4),
            "axis2_domain_pos_dialect_controlled_oov_r": round(float(r_ax2_dom), 4),
            "axis2_domain_perm_p_5000x": round(p_ax2_perm, 5),
            "intrastem_zone_energy_localization": zone_shares,
            "top6_axis1_slot_features": top_slot_feats,
            "top6_axis2_domain_features": top_dom_feats,
        },
        "102B_differential_569stem_meaning_taxonomy": {
            "n_evaluated_stem_pairs": len(odd_pair_cos),
            "odd_to_even_context_similarity_r": round(float(r_rel_persist), 4),
            "odd_to_even_context_similarity_p": float(p_rel_persist),
            "relation_class_counts": {k: len(v) for k, v in rel_classes.items()},
            "top_exemplars_by_class": {k: v[:8] for k, v in rel_classes.items()},
        },
    }
    out_path = ROOT / "results/exp102_substem_2d_axes_and_differential_semantics.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved -> {out_path.relative_to(ROOT)}")
    return out


if __name__ == "__main__":
    run_exp102()
