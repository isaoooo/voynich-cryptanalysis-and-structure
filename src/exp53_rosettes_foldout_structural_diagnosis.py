#!/usr/bin/env python3
"""
Experiment 53: Pinpoint Structural & Lexical Bridge Diagnosis of the 9-Circle Rosettes
Foldout (`Quire N`: `<fRos>` Map Face [Scribe 4] + `f85r1–f86v6` Prose Panels [Scribe 2]).

Investigates MS 408's most famous codicological enigma (`Quire N`, Reviewer AI2 Idea #4):
  - Note that `<fRos>` (the 9-rosette map face itself, `160` loci, `$H=4`) has a non-numeric
    IVTFF folio tag and was untouched in standard `<f\\d+[rv]>` prose scans (`exp1`–`exp52`)!
  - Here we parse **all 7 pages/panels of Quire N** (`fRos` + `f85r1, f85r2, f86v3, f86v4,
    f86v5, f86v6`) and test:
      53A. **Blind Workshop Protocol Conformance**:
           1. Out-of-quire blind 5-slot root-class prediction (`trained strictly on non-Quire-N
              prose -> tested blindly on Quire-N @P prose`)!
           2. Within-line `Ending -> Onset` Domino MI vs. Mid-Paragraph Line-Wrap Reset on
              Quire-N `@P` prose AND on `<fRos>` multi-word ring/map streams (`@C/@R/@P/@M`)!
           3. Physical narrow `,` seam fusion rate on Quire N (`exp44` check).
      53B. **Peeled-Stem Vorlage Bridge Affinity (`<fRos>` Map Face & `Quire-N` Prose vs.
           All 6 Codex Sections)**:
           Computes medium/rare peeled-stem (`2 <= F <= 60`) Jaccard & TF-IDF cosine affinity
           between `<fRos>` (`Scribe 4`) / `Quire-N Prose` (`Scribe 2`) and MS 408's six major
           sections (`Astro_Cosmo_Z_C`, `Balneo_B`, `Pharma_P`, `Recipes_S`, `Herbal_B`,
           `Herbal_A`), testing via `2,000x` folio-assignment permutations which section's
           lexicon bridges directly into the Rosettes map!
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
from exp3_domino_reduplication_and_strokes import word_ending_class, word_onset_class
from exp6_transition_matrix_memory_and_dialects import mi_from_2d_counts
from exp23_canonical_stem_peeling_and_reanalysis import learn_unsupervised_commutation_peeler
from exp35_root_classes_syntax_and_directional_arrow import split_roots_and_cluster_paradigms


def parse_all_folios_including_fros(path: Path):
    hdr_re = re.compile(r"^<([a-zA-Z0-9]+)>\s*<!([^>]+)>")
    var_re = re.compile(r"\$([A-Z])=([A-Za-z0-9?]+)")
    line_re = re.compile(r"^<([a-zA-Z0-9]+)\.([^,>]+),([^>]+)>\s*(.*)$")

    fmeta = {}
    loci = []
    for raw in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if not raw or raw.startswith("#"):
            continue
        mh = hdr_re.match(raw)
        if mh:
            fol, mbody = mh.groups()
            fmeta[fol] = {k: v for k, v in var_re.findall(mbody)}
            continue
        ml = line_re.match(raw)
        if not ml:
            continue
        fol, lid, ltag, body = ml.groups()
        core = re.sub(r"^[@+*=~&]+", "", ltag)
        ltype = core[0] if core else "?"
        is_pstart = ltag.startswith("@") or ltag.startswith("*") or ("<%>" in body)
        is_pend = ltag.startswith("=") or ("<$>" in body)

        s = re.sub(r"<!.*?>", "", body)
        s = re.sub(r"<[^>]*>", ".", s)
        s = re.sub(r"@\d+;", "?", s)
        s = re.sub(r"\[([^\]]+)\]", lambda x: x.group(1).split(":")[0], s)
        s = s.replace("{", "").replace("}", "").replace("'", "")
        s = re.sub(r"\s+", ".", s.strip(". ,"))
        parts = re.split(r"([.,]+)", s)
        toks, seps = [], []
        for idx in range(0, len(parts), 2):
            w = re.sub(r"[^a-zA-Z?]", "", parts[idx]).lower()
            if not w:
                continue
            if idx > 0 and toks:
                delim = "," if ("," in parts[idx - 1] and "." not in parts[idx - 1]) else "."
                seps.append(delim)
            toks.append(w)
        clean_ws = [w for w in toks if "?" not in w]
        if clean_ws:
            loci.append({
                "folio": fol,
                "line_id": lid,
                "ltype": ltype,
                "is_pstart": is_pstart,
                "is_pend": is_pend,
                "raw_toks": toks,
                "raw_seps": seps,
                "words": clean_ws,
            })
    return loci, fmeta


def _pair_domino_mi(pairs: list[tuple[str, str]], n_perm: int = 1000, seed: int = 53) -> dict:
    rng = np.random.default_rng(seed)
    if len(pairs) < 15:
        return {"n_pairs": len(pairs), "excess_mi_bits": 0.0, "perm_p": 1.0}
    es = [word_ending_class(u) for u, _ in pairs]
    os_ = [word_onset_class(v) for _, v in pairs]
    e_set = sorted(set(es))
    o_set = sorted(set(os_))
    e2i = {c: i for i, c in enumerate(e_set)}
    o2i = {c: i for i, c in enumerate(o_set)}
    Ke, Ko = len(e_set), len(o_set)
    ea = np.array([e2i[c] for c in es], dtype=np.int32)
    oa = np.array([o2i[c] for c in os_], dtype=np.int32)
    obs = mi_from_2d_counts(np.bincount(ea * Ko + oa, minlength=Ke * Ko).reshape(Ke, Ko))
    null = np.empty(n_perm, dtype=np.float64)
    op = oa.copy()
    for r in range(n_perm):
        rng.shuffle(op)
        null[r] = mi_from_2d_counts(np.bincount(ea * Ko + op, minlength=Ke * Ko).reshape(Ke, Ko))
    ex = obs - float(null.mean())
    p = float((1 + int(np.sum(null >= obs - 1e-12))) / (n_perm + 1))
    return {"n_pairs": len(pairs), "excess_mi_bits": round(ex, 5), "perm_p": round(p, 5)}


def run_exp53():
    print("\n=== EXP 53: ROSETTES 9-CIRCLE FOLDOUT (QUIRE N: <fRos> + f85r1..f86v6) STRUCTURAL DIAGNOSIS ===")
    loci, fmeta = parse_all_folios_including_fros(ROOT / "data/ZL3b-n.txt")

    quire_n_fols = sorted({fol for fol, m in fmeta.items() if m.get("Q") == "N"})
    qn_prose = [d for d in loci if d["folio"] in quire_n_fols and d["ltype"] == "P" and len(d["words"]) >= 2]
    fros_all = [d for d in loci if d["folio"] == "fRos"]
    fros_multi = [d for d in fros_all if len(d["words"]) >= 2]
    non_qn_prose = [d for d in loci if d["folio"] not in quire_n_fols and d["ltype"] == "P" and len(d["words"]) >= 2]

    # ---------- 53A.1: Blind Out-of-Quire 5-Slot Template Prediction on Quire-N Prose ----------
    tr_lns = [(d["folio"], d["words"]) for d in non_qn_prose]
    word_to_rs, root_to_cls, _ = split_roots_and_cluster_paradigms(tr_lns, k_classes=5, seed=530)

    # Suffix-to-class fallback for unseen Quire-N roots (`exp42` protocol)
    suf_cls_cnt = defaultdict(lambda: np.full(5, 0.2, dtype=np.float64))
    for w, (rt, sf) in word_to_rs.items():
        if rt in root_to_cls and sf:
            suf_cls_cnt[sf][root_to_cls[rt]] += 1.0

    def assign_cls_blind(w: str) -> int:
        for k in (3, 2, 1):
            if len(w) >= k + 2 and w[:-k] in root_to_cls:
                return root_to_cls[w[:-k]]
        if w in root_to_cls:
            return root_to_cls[w]
        for k in (3, 2):
            if len(w) >= k + 2 and w[-k:] in suf_cls_cnt:
                return int(np.argmax(suf_cls_cnt[w[-k:]]))
        return -1

    M_tr = np.full((5, 5), 0.5, dtype=np.float64)
    for _, ws in tr_lns:
        if len(ws) >= 5:
            L = len(ws)
            for j, w in enumerate(ws):
                c = assign_cls_blind(w)
                if c >= 0:
                    M_tr[min(int(5 * j / L), 4), c] += 1.0

    M_qn = np.full((5, 5), 0.5, dtype=np.float64)
    P_slot_tr = M_tr / M_tr.sum(axis=1, keepdims=True)
    P_marg_tr = M_tr.sum(axis=0) / M_tr.sum()
    ll_gain = 0.0
    n_scored = 0
    for d in qn_prose:
        ws = d["words"]
        if len(ws) >= 5:
            L = len(ws)
            for j, w in enumerate(ws):
                c = assign_cls_blind(w)
                if c >= 0:
                    s = min(int(5 * j / L), 4)
                    M_qn[s, c] += 1.0
                    ll_gain += math.log2(P_slot_tr[s, c] / P_marg_tr[c])
                    n_scored += 1

    def enrich(M: np.ndarray) -> np.ndarray:
        rp = M / M.sum(axis=1, keepdims=True)
        cp = M.sum(axis=0, keepdims=True) / M.sum()
        return np.log2(rp / np.maximum(cp, 1e-9))

    qn_template_r = float(np.corrcoef(enrich(M_tr).ravel(), enrich(M_qn).ravel())[0, 1])
    qn_oos_gain = ll_gain / max(n_scored, 1)

    # ---------- 53A.2: Domino MI & Line-Wrap Reset on Quire-N Prose + `<fRos>` Map Streams ----------
    qn_in_pairs = [(d["words"][j], d["words"][j + 1]) for d in qn_prose for j in range(len(d["words"]) - 1)]
    qn_wr_pairs = [
        (qn_prose[i]["words"][-1], qn_prose[i + 1]["words"][0])
        for i in range(len(qn_prose) - 1)
        if qn_prose[i]["folio"] == qn_prose[i + 1]["folio"] and not qn_prose[i]["is_pend"] and not qn_prose[i + 1]["is_pstart"]
    ]
    fros_in_pairs = [(d["words"][j], d["words"][j + 1]) for d in fros_multi for j in range(len(d["words"]) - 1)]

    dom_qn_in = _pair_domino_mi(qn_in_pairs, seed=531)
    dom_qn_wr = _pair_domino_mi(qn_wr_pairs, seed=532)
    dom_fros = _pair_domino_mi(fros_in_pairs, seed=533)

    # ---------- 53A.3: Narrow `,` Space Fusion Check on Quire N ----------
    clear_ge2 = Counter()
    for d in loci:
        rt, rs = d["raw_toks"], d["raw_seps"]
        L = len(rt)
        for i, w in enumerate(rt):
            if "?" not in w and (i == 0 or rs[i - 1] == ".") and (i == L - 1 or (i < len(rs) and rs[i] == ".")):
                clear_ge2[w] += 1
    att_set = {w for w, c in clear_ge2.items() if c >= 2}
    qn_commas = []
    for d in loci:
        if d["folio"] in quire_n_fols:
            rt, rs = d["raw_toks"], d["raw_seps"]
            for j, sp in enumerate(rs):
                if sp == "," and "?" not in rt[j] and "?" not in rt[j + 1]:
                    qn_commas.append((rt[j], rt[j + 1]))
    qn_comma_fuse_pct = 100.0 * sum((u + v) in att_set for u, v in qn_commas) / max(len(qn_commas), 1)

    # ---------- 53B: Peeled-Stem Lexical Bridge Affinity (`<fRos>` & `Quire-N` vs. 6 Sections) ----------
    peel_in = [(d["folio"], d["is_pstart"], set(), d["words"]) for d in loci if len(d["words"]) >= 1]
    _, peel_fn, _ = learn_unsupervised_commutation_peeler(peel_in)

    fol_stems = defaultdict(list)
    global_stem_cnt = Counter()
    for d in loci:
        ws = d["words"]
        L = len(ws)
        for j, w in enumerate(ws):
            st = peel_fn(w, d["is_pstart"] and j == 0, j == L - 1)
            fol_stems[d["folio"]].append(st)
            global_stem_cnt[st] += 1

    # Medium/rare peeled stems (`2 <= global_freq <= 60`) capture specific section Vorlage bridges!
    med_stems = {st for st, c in global_stem_cnt.items() if 2 <= c <= 60 and len(st) >= 3}

    def sec_bucket(fol: str) -> str | None:
        if fol in quire_n_fols:
            return None
        m = fmeta.get(fol, {})
        sec_i, lg = m.get("I", "?"), m.get("L", "?")
        if sec_i in ("A", "C", "Z"):
            return "Astro_Cosmo_Z_C"
        if sec_i == "B":
            return "Balneo_B"
        if sec_i == "P":
            return "Pharma_P"
        if sec_i == "S":
            return "Recipes_S"
        if sec_i == "H" and lg == "B":
            return "Herbal_B"
        if sec_i == "H" and lg == "A":
            return "Herbal_A"
        return None

    sec_names = ["Astro_Cosmo_Z_C", "Balneo_B", "Recipes_S", "Pharma_P", "Herbal_B", "Herbal_A"]
    fol_to_sec = {fol: sec_bucket(fol) for fol in fol_stems if sec_bucket(fol) is not None}

    fros_med = {st for st in fol_stems["fRos"] if st in med_stems}
    qn_prose_med = {st for fol in quire_n_fols if fol != "fRos" for st in fol_stems[fol] if st in med_stems}

    def bridge_profile(target_set: set[str], seed: int = 535) -> dict:
        rng = np.random.default_rng(seed)
        sec_jacc = {}
        for sn in sec_names:
            s_pool = {st for fl, sb in fol_to_sec.items() if sb == sn for st in fol_stems[fl] if st in med_stems}
            jacc = 100.0 * len(target_set & s_pool) / max(len(target_set | s_pool), 1)
            sec_jacc[sn] = round(jacc, 3)

        best_sec = max(sec_jacc, key=lambda k: sec_jacc[k])
        second_sec = sorted(sec_jacc, key=lambda k: -sec_jacc[k])[1]
        obs_gap = sec_jacc[best_sec] - float(np.mean([v for k, v in sec_jacc.items() if k != best_sec]))

        # 1,500x folio-label permutation test for top section bridge specificity
        f_keys = list(fol_to_sec.keys())
        f_vals = [fol_to_sec[k] for k in f_keys]
        null_gaps = np.empty(1500, dtype=np.float64)
        for r in range(1500):
            pv = list(rng.permutation(f_vals))
            pmap = dict(zip(f_keys, pv))
            s_top = {st for fl, sb in pmap.items() if sb == best_sec for st in fol_stems[fl] if st in med_stems}
            j_top = 100.0 * len(target_set & s_top) / max(len(target_set | s_top), 1)
            others = []
            for sn in sec_names:
                if sn != best_sec:
                    so = {st for fl, sb in pmap.items() if sb == sn for st in fol_stems[fl] if st in med_stems}
                    others.append(100.0 * len(target_set & so) / max(len(target_set | so), 1))
            null_gaps[r] = j_top - float(np.mean(others))
        p_top = float((1 + int(np.sum(null_gaps >= obs_gap - 1e-12))) / 1501.0)
        return {
            "n_unique_medium_rare_peeled_stems": len(target_set),
            "jaccard_pct_by_section": sec_jacc,
            "closest_vorlage_section": best_sec,
            "runner_up_section": second_sec,
            "perm_p_top_bridge": round(p_top, 5),
        }

    br_fros = bridge_profile(fros_med, seed=536)
    br_qn_p = bridge_profile(qn_prose_med, seed=537)

    print(
        f"  [53A] Quire-N Rosettes Foldout Protocol Conformance (Folios={quire_n_fols}):\n"
        f"        Quire-N @P Prose (H=2, n_tok={n_scored}): Blind 5-Slot Template r = +{qn_template_r:.3f} (OOS Gain = {qn_oos_gain:+.4f} b/tok)\n"
        f"        Quire-N @P Domino MI = +{dom_qn_in['excess_mi_bits']:.4f}b (p={dom_qn_in['perm_p']:.4f}) vs Line-Wrap = {dom_qn_wr['excess_mi_bits']:+.4f}b (p={dom_qn_wr['perm_p']:.3f})\n"
        f"        <fRos> 9-Rosette Map Face (H=4, {len(fros_all)} clean loci, {sum(len(d['words']) for d in fros_all)} toks): Ring/Caption Domino MI = +{dom_fros['excess_mi_bits']:.4f}b (p={dom_fros['perm_p']:.4f})\n"
        f"        Quire-N Narrow ',' Seam Fusion to >=2x Clear Words: {qn_comma_fuse_pct:.1f}% (n={len(qn_commas)} commas)\n"
        f"  [53B] Rare/Medium Peeled-Stem Section Bridges:\n"
        f"        <fRos> Map Face (H=4) -> Top={br_fros['closest_vorlage_section']} (p={br_fros['perm_p_top_bridge']:.4f}): {br_fros['jaccard_pct_by_section']}\n"
        f"        Quire-N Prose   (H=2) -> Top={br_qn_p['closest_vorlage_section']} (p={br_qn_p['perm_p_top_bridge']:.4f}): {br_qn_p['jaccard_pct_by_section']}"
    )

    out = {
        "53A_quire_n_and_fros_protocol_conformance": {
            "quire_n_folios": quire_n_fols,
            "fRos_map_face_loci_count": len(fros_all),
            "fRos_map_face_token_count": sum(len(d["words"]) for d in fros_all),
            "quire_n_prose_blind_5slot_template_r": round(qn_template_r, 4),
            "quire_n_prose_oos_slot_ll_gain_bits": round(qn_oos_gain, 5),
            "quire_n_prose_within_line_domino": dom_qn_in,
            "quire_n_prose_line_wrap_domino_reset": dom_qn_wr,
            "fRos_map_streams_within_locus_domino": dom_fros,
            "quire_n_narrow_comma_count": len(qn_commas),
            "quire_n_narrow_comma_fuses_ge2_pct": round(qn_comma_fuse_pct, 2),
        },
        "53B_rosettes_cross_section_lexical_bridges": {
            "fRos_9circle_map_face_H4": br_fros,
            "QuireN_surrounding_prose_panels_H2": br_qn_p,
        },
    }
    (ROOT / "results/exp53_rosettes_foldout_diagnosis.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


if __name__ == "__main__":
    run_exp53()
