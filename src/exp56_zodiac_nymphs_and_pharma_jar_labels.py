#!/usr/bin/env python3
"""
Experiment 56: Complete Non-Prose `@L` Diagram-Label Anatomy — Zodiac `294` Nymphs (`@Lz`),
Pharmaceutical Containers/Jars (`@Lc`) vs. Plant Parts (`@Lf`), Balneological Nymphs (`@Ln`) &
Astronomical Stars (`@Ls`) (`AI1` Proposal #3 & `AI2` Proposal #4).

Dissects all `1,028` IVTFF `@L*` label loci across MS 408 (`data/ZL3b-n.txt`):
  56A. **Zodiac `294` Clean Nymph/Star Labels (`@Lz` across `10` Medallions `f70v1..f73v`)**:
       - Tests **clockwise sequential coupling** between adjacent nymph labels (`L_i -> L_{i+1}`
         around the same Zodiac ring): does separated label naming exhibit `Ending -> Onset`
         domino coupling (`like continuous @R/@C ring text`) OR **`d <= 1` 1-edit / shared-stem
         priming** (`1,500x` within-medallion label-order permutations)?
       - Tests **within-sign vs. cross-month peeled-stem recurrence** (`1,500x` sign-label
         permutations) and exact label uniqueness (`hapax` % vs. length-matched `@P` prose).

  56B. **Pharmaceutical Apothecary Containers/Jars (`@Lc`, `n = 36` clean tokens) vs. Botanical
       Roots/Leaves (`@Lf`, `n = 189` clean tokens) on Currier-A Pharmaceutical Folios (`f88r..f102v2`)**:
       - Tests systematic morphological divergence between **Container/Jar labels (`@Lc`)** and
         **Plant-Part labels (`@Lf`)** inside Section `$I=P`: word length (`Mann-Whitney`),
         initial `o-/d-/y-` prefix distribution, liquid/nasal `-r/-l/-ar/-or/-al/-ol` vs. `-y/-dy`
         endings (`Fisher exact`), and peeled-stem match rate against `@P` recipe prose.
       - Maps `@P`-prose stem overlap across all 5 specialized `@L` classes (`@Lc`, `@Lf`, `@Lz`,
         `@Ln`, `@Ls`).
"""
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import fisher_exact, mannwhitneyu

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from exp3_domino_reduplication_and_strokes import word_ending_class, word_onset_class
from exp6_transition_matrix_memory_and_dialects import mi_from_2d_counts
from exp23_canonical_stem_peeling_and_reanalysis import (
    extract_ms408_lines_with_gaps,
    learn_unsupervised_commutation_peeler,
)


def is_levenshtein_1(u: str, v: str) -> bool:
    lu, lv = len(u), len(v)
    if abs(lu - lv) > 1 or u == v:
        return False
    if lu == lv:
        return sum(a != b for a, b in zip(u, v)) == 1
    s, l_ = (u, v) if lu < lv else (v, u)
    i = j = diff = 0
    while i < len(s) and j < len(l_):
        if s[i] == l_[j]:
            i += 1
            j += 1
        else:
            diff += 1
            if diff > 1:
                return False
            j += 1
    return True


def parse_all_label_loci(zl_path: Path):
    hdr_re = re.compile(r"^<([a-zA-Z0-9]+)>\s*<!([^>]+)>")
    var_re = re.compile(r"\$([A-Z])=([A-Za-z0-9?]+)")
    line_re = re.compile(r"^<([a-zA-Z0-9]+)\.([^,>]+),([^>]+)>\s*(.*)$")

    fmeta = {}
    labels = []
    prose_by_sec = defaultdict(list)
    for raw in zl_path.read_text(encoding="utf-8", errors="replace").splitlines():
        if not raw or raw.startswith("#"):
            continue
        mh = hdr_re.match(raw)
        if mh:
            fol, mb = mh.groups()
            fmeta[fol] = {k: v for k, v in var_re.findall(mb)}
            continue
        ml = line_re.match(raw)
        if not ml:
            continue
        fol, lid, ltag, body = ml.groups()
        core = re.sub(r"^[@+*=~&]+", "", ltag)
        s = re.sub(r"<!.*?>", "", body)
        s = re.sub(r"<[^>]*>", ".", s)
        s = re.sub(r"@\d+;", "?", s)
        s = re.sub(r"\[([^\]]+)\]", lambda x: x.group(1).split(":")[0], s)
        s = s.replace("{", "").replace("}", "").replace("'", "")
        ws = [re.sub(r"[^a-zA-Z?]", "", t).lower() for t in re.split(r"[.,\s]+", s.strip(". ,")) if t]
        ws = [w for w in ws if w and "?" not in w]
        if not ws:
            continue
        sec = fmeta.get(fol, {}).get("I", "?")
        if core.startswith("P"):
            prose_by_sec[sec].extend(ws)
        elif core.startswith("L"):
            labels.append({
                "folio": fol,
                "line_id": lid,
                "subtag": core[:2] if len(core) >= 2 else "L0",
                "section": sec,
                "lang": fmeta.get(fol, {}).get("L", "?"),
                "scribe": fmeta.get(fol, {}).get("H", "?"),
                "words": ws,
                "head_word": ws[0],
            })
    return labels, prose_by_sec, fmeta


def run_exp56():
    print("\n=== EXP 56: COMPLETE @L DIAGRAM-LABEL ANATOMY (ZODIAC 299 NYMPHS & PHARMA JARS VS PLANTS) ===")
    labels, prose_by_sec, _ = parse_all_label_loci(ROOT / "data/ZL3b-n.txt")
    ms_lns = [(fol, isp, pg, ws) for fol, isp, _, pg, ws in extract_ms408_lines_with_gaps()]
    _, peel_fn, _ = learn_unsupervised_commutation_peeler(ms_lns)

    rng = np.random.default_rng(5601)

    # ---------- 56A: Zodiac `@Lz` (`299` Nymph/Star Labels across `f70v1..f73v`) ----------
    lz_items = [d for d in labels if d["subtag"] == "Lz"]
    lz_by_fol = defaultdict(list)
    for d in lz_items:
        lz_by_fol[d["folio"]].append(d["head_word"])

    # 1. Clockwise sequential neighbor test within each Zodiac medallion (`L_k -> L_{k+1}`)
    adj_pairs = []
    for fol, ws in lz_by_fol.items():
        for i in range(len(ws) - 1):
            adj_pairs.append((ws[i], ws[i + 1]))

    # Domino MI across clockwise adjacent nymph labels
    es = [word_ending_class(u) for u, _ in adj_pairs]
    os_ = [word_onset_class(v) for _, v in adj_pairs]
    e_u, o_u = sorted(set(es)), sorted(set(os_))
    ea = np.array([e_u.index(c) for c in es], dtype=np.int32)
    oa = np.array([o_u.index(c) for c in os_], dtype=np.int32)
    Ke, Ko = len(e_u), len(o_u)
    obs_dom = mi_from_2d_counts(np.bincount(ea * Ko + oa, minlength=Ke * Ko).reshape(Ke, Ko))
    null_dom = np.empty(1500, dtype=np.float64)
    op = oa.copy()
    for r in range(1500):
        rng.shuffle(op)
        null_dom[r] = mi_from_2d_counts(np.bincount(ea * Ko + op, minlength=Ke * Ko).reshape(Ke, Ko))
    dom_ex = obs_dom - float(null_dom.mean())
    dom_p = float((1 + int(np.sum(null_dom >= obs_dom - 1e-12))) / 1501.0)

    # Clockwise adjacent `d <= 1` OR 4-char stem priming (`1,500x` within-medallion permutations!)
    def seq_d1_hits(fol_map: dict[str, list[str]]) -> tuple[int, int]:
        d1_h = st_h = 0
        for ws in fol_map.values():
            for i in range(len(ws) - 1):
                u, v = ws[i], ws[i + 1]
                if u == v or is_levenshtein_1(u, v):
                    d1_h += 1
                if len(u) >= 4 and len(v) >= 4 and u[:4] == v[:4]:
                    st_h += 1
        return d1_h, st_h

    obs_d1, obs_st4 = seq_d1_hits(lz_by_fol)
    null_d1 = np.empty(1500, dtype=np.float64)
    null_st4 = np.empty(1500, dtype=np.float64)
    for r in range(1500):
        pmap = {fol: [ws[i] for i in rng.permutation(len(ws))] for fol, ws in lz_by_fol.items()}
        h1, h4 = seq_d1_hits(pmap)
        null_d1[r] = h1
        null_st4[r] = h4
    z_d1 = float((obs_d1 - null_d1.mean()) / (null_d1.std() + 1e-9))
    p_d1 = float((1 + int(np.sum(null_d1 >= obs_d1 - 1e-12))) / 1501.0)
    z_st4 = float((obs_st4 - null_st4.mean()) / (null_st4.std() + 1e-9))
    p_st4 = float((1 + int(np.sum(null_st4 >= obs_st4 - 1e-12))) / 1501.0)

    # 2. Within-medallion vs. Cross-month peeled-stem recurrence + Hapax uniqueness
    lz_words_all = [d["head_word"] for d in lz_items]
    lz_stems_all = [peel_fn(w, False, False) for w in lz_words_all]
    lz_fols_all = [d["folio"] for d in lz_items]
    lz_hapax_pct = 100.0 * sum(c == 1 for c in Counter(lz_words_all).values()) / max(len(lz_words_all), 1)

    # Matched-length `@P` sample (`N = len(lz_words_all)`) hapax baseline
    all_p_words = [w for ws in prose_by_sec.values() for w in ws]
    p_hapax_samples = []
    for s_off in range(0, min(len(all_p_words) - len(lz_words_all), 6000), 300):
        chunk = all_p_words[s_off:s_off + len(lz_words_all)]
        p_hapax_samples.append(100.0 * sum(c == 1 for c in Counter(chunk).values()) / len(chunk))

    def within_sign_stem_match_rate(st_vec: list[str], fl_vec: list[str]) -> float:
        same_m = same_n = diff_m = diff_n = 0
        N = len(st_vec)
        for i in range(N):
            for j in range(i + 1, N):
                eq = int(st_vec[i] == st_vec[j])
                if fl_vec[i] == fl_vec[j]:
                    same_m += eq
                    same_n += 1
                else:
                    diff_m += eq
                    diff_n += 1
        return 100.0 * (same_m / max(same_n, 1) - diff_m / max(diff_n, 1))

    obs_sign_gap = within_sign_stem_match_rate(lz_stems_all, lz_fols_all)
    null_gaps = np.empty(1500, dtype=np.float64)
    for r in range(1500):
        pf = [lz_fols_all[i] for i in rng.permutation(len(lz_fols_all))]
        null_gaps[r] = within_sign_stem_match_rate(lz_stems_all, pf)
    p_sign_loc = float((1 + int(np.sum(null_gaps >= obs_sign_gap - 1e-12))) / 1501.0)

    # ---------- 56B: Pharmaceutical `@Lc` (Containers/Jars) vs. `@Lf` (Roots/Leaves) ----------
    lc_ws = [d["head_word"] for d in labels if d["subtag"] == "Lc" and d["section"] == "P"]
    lf_ws = [d["head_word"] for d in labels if d["subtag"] == "Lf" and d["section"] == "P"]

    lc_lens = np.array([len(w) for w in lc_ws], dtype=np.float64)
    lf_lens = np.array([len(w) for w in lf_ws], dtype=np.float64)
    _, p_len_mw = mannwhitneyu(lc_lens, lf_lens, alternative="two-sided")

    # Terminal `-r/-l` (`ar, or, al, ol` liquid endings) vs `-y/-n` across Jars vs Plants
    lc_rl = sum(w.endswith(("r", "l")) for w in lc_ws)
    lf_rl = sum(w.endswith(("r", "l")) for w in lf_ws)
    _, p_rl_fish = fisher_exact([[lc_rl, len(lc_ws) - lc_rl], [lf_rl, len(lf_ws) - lf_rl]])

    # Initial `o-` prefix (`oky, otar, okal...`) across Jars vs Plants
    lc_o = sum(w.startswith("o") for w in lc_ws)
    lf_o = sum(w.startswith("o") for w in lf_ws)
    _, p_o_fish = fisher_exact([[lc_o, len(lc_ws) - lc_o], [lf_o, len(lf_ws) - lf_o]])

    # Peeled-stem attestation in `@P` body prose across all 5 specialized `@L` classes
    p_peeled_set = {peel_fn(w, False, False) for w in all_p_words}
    class_profiles = {}
    for stag in ("Lz", "Lf", "Lc", "Ls", "Ln"):
        sub_ws = [d["head_word"] for d in labels if d["subtag"] == stag]
        if not sub_ws:
            continue
        sub_st = [peel_fn(w, False, False) for w in sub_ws]
        class_profiles[stag] = {
            "n_labels": len(sub_ws),
            "mean_len_chars": round(float(np.mean([len(w) for w in sub_ws])), 3),
            "starts_o_pct": round(100.0 * sum(w.startswith("o") for w in sub_ws) / len(sub_ws), 2),
            "ends_r_or_l_pct": round(100.0 * sum(w.endswith(("r", "l")) for w in sub_ws) / len(sub_ws), 2),
            "ends_y_pct": round(100.0 * sum(w.endswith("y") for w in sub_ws) / len(sub_ws), 2),
            "peeled_stem_in_prose_pct": round(100.0 * sum(st in p_peeled_set for st in sub_st) / len(sub_st), 2),
        }

    print(
        f"  [56A] Zodiac @Lz Nymph/Star Labels (n={len(lz_words_all)} across {len(lz_by_fol)} medallions):\n"
        f"        Clockwise Adj Domino MI = {dom_ex:+.4f}b (p={dom_p:.4f}) | Adj d<=1 Hits = {obs_d1} vs {null_d1.mean():.1f} (z={z_d1:+.2f}, p={p_d1:.4f}) | 4-Char Stem z={z_st4:+.2f} (p={p_st4:.4f})\n"
        f"        Label Hapax Uniqueness = {lz_hapax_pct:.1f}% (vs Matched-{len(lz_words_all)}w @P Prose {np.mean(p_hapax_samples):.1f}%) | Within-Sign Stem Gap = {obs_sign_gap:+.2f}% (p={p_sign_loc:.4f})\n"
        f"  [56B] Pharma @Lc Containers/Jars (n={len(lc_ws)}) vs @Lf Plant Parts (n={len(lf_ws)}):\n"
        f"        Mean Length: @Lc Jars = {lc_lens.mean():.2f}c vs @Lf Plants = {lf_lens.mean():.2f}c (Mann-Whitney p={p_len_mw:.4e})\n"
        f"        Ends -r/-l : @Lc Jars = {100*lc_rl/len(lc_ws):.1f}% vs @Lf Plants = {100*lf_rl/len(lf_ws):.1f}% (Fisher p={p_rl_fish:.4e})\n"
        f"        Peeled-Stem Attestation in @P Prose: " + ", ".join(f"{k}={v['peeled_stem_in_prose_pct']:.1f}%" for k, v in class_profiles.items())
    )

    out = {
        "56A_zodiac_nymph_labels_anatomy": {
            "n_zodiac_lz_labels": len(lz_words_all),
            "n_medallions": len(lz_by_fol),
            "n_clockwise_adjacent_pairs": len(adj_pairs),
            "clockwise_domino_excess_mi_bits": round(dom_ex, 5),
            "clockwise_domino_perm_p": round(dom_p, 5),
            "clockwise_d1_variant_hits": int(obs_d1),
            "clockwise_d1_null_mean": round(float(null_d1.mean()), 2),
            "clockwise_d1_z": round(z_d1, 2),
            "clockwise_d1_perm_p": round(p_d1, 5),
            "clockwise_stem4_z": round(z_st4, 2),
            "clockwise_stem4_perm_p": round(p_st4, 5),
            "zodiac_label_hapax_pct": round(lz_hapax_pct, 2),
            "matched_length_prose_hapax_pct": round(float(np.mean(p_hapax_samples)), 2),
            "within_sign_minus_cross_sign_stem_match_pct": round(obs_sign_gap, 3),
            "within_sign_stem_localization_perm_p": round(p_sign_loc, 5),
        },
        "56B_pharma_jar_vs_plant_and_label_classes": {
            "pharma_lc_jars_vs_lf_plants": {
                "n_lc_jar_labels": len(lc_ws),
                "n_lf_plant_labels": len(lf_ws),
                "lc_mean_len_chars": round(float(lc_lens.mean()), 3),
                "lf_mean_len_chars": round(float(lf_lens.mean()), 3),
                "mannwhitney_p_word_len": float(p_len_mw),
                "lc_ends_r_or_l_pct": round(100.0 * lc_rl / len(lc_ws), 2),
                "lf_ends_r_or_l_pct": round(100.0 * lf_rl / len(lf_ws), 2),
                "fisher_p_ends_r_or_l": float(p_rl_fish),
                "lc_starts_o_pct": round(100.0 * lc_o / len(lc_ws), 2),
                "lf_starts_o_pct": round(100.0 * lf_o / len(lf_ws), 2),
                "fisher_p_starts_o": float(p_o_fish),
            },
            "five_specialized_label_class_profiles": class_profiles,
        },
    }
    (ROOT / "results/exp56_zodiac_nymphs_and_jar_labels.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


if __name__ == "__main__":
    run_exp56()
