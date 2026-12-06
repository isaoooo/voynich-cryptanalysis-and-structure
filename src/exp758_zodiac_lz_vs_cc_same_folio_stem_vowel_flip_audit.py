#!/usr/bin/env python3
"""
Exp758 (Solid 1): Zodiac @Lz vs Same-Folio @Cc Vowel-Neutral Base Overlap &
Within-Base V:a <-> V:e Seasonal Vowel Flip Audit
===========================================================================
Exp755/757 showed that Zodiac @Lz V:a tracks 0-param Solar Declination
(r=+0.837, p=0.0007, 12/12 jackknife, partial r|linear=+0.650 p=0.022),
whereas same-page Hand-4 @Cc circular rings are NULL (r=+0.246, p=0.442).

To avoid any vowel leakage into the stem, we strip the V:a/V:e ending
itself (aiin/ain/al/ar vs eedy/edy/eey/ey/ee + optional final y/s/d/m)
to extract the strictly vowel-neutral pre-vowel base (e.g., otar/otey -> ot,
okaiin/okedy -> ok, char/chey -> ch). We then test:
  (A) Whether @Lz's Solar Declination wave holds inside bases SHARED with @Cc
      vs @Lz-exclusive bases.
  (B) Whether the EXACT SAME vowel-neutral base flips V:a <-> V:e between
      High-Declination (Apr-Jul) vs Low-Declination (Oct-Jan) months in @Lz,
      and between @Lz vs @Cc on the exact same pages.
Zero historical plaintext words are claimed.
"""
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import fisher_exact, spearmanr, wilcoxon

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff

_RE_VA = re.compile(r"(aiin|ain|al|ar)[ysdgm]?$")
_RE_VE = re.compile(r"(eedy|edy|eey|ey|ee)[ysdgm]?$")


def va_ve_base_and_tag(w: str) -> tuple[str, str]:
    """Return (vowel_neutral_base, 'A'|'E'|'N') with zero V:a/V:e leakage into base."""
    has_a = ("al" in w or "ar" in w or "aiin" in w or "ain" in w)
    has_e = ("ey" in w or "edy" in w or "ee" in w)
    if has_a and not has_e:
        m = _RE_VA.search(w)
        base = w[: m.start()] if m else re.sub(r"(aiin|ain|al|ar).*", "", w)
        return (base if base else "_BARE_"), "A"
    if has_e and not has_a:
        m = _RE_VE.search(w)
        base = w[: m.start()] if m else re.sub(r"(eedy|edy|eey|ey|ee).*", "", w)
        return (base if base else "_BARE_"), "E"
    return w, "N"


def va_pct(tags: list[str]) -> float:
    na = sum(1 for t in tags if t == "A")
    ne = sum(1 for t in tags if t == "E")
    return 100.0 * na / max(na + ne, 1)


def run_exp758() -> dict:
    print("=== Exp758 (Solid 1): Zodiac @Lz vs @Cc Vowel-Neutral Base Overlap & V:a/V:e Flip ===")
    lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))

    zod_info = [
        ("f70v2", "Pisces", 0),
        ("f70v1", "Aries", 1),
        ("f71r", "Taurus", 2),
        ("f71v", "Gemini", 3),
        ("f72r1", "Cancer", 4),
        ("f72r2", "Leo", 5),
        ("f72r3", "Virgo", 6),
        ("f72v3", "Libra", 7),
        ("f72v2", "Scorpio", 8),
        ("f72v1", "Sagittarius", 9),
        ("f73r", "Capricorn", 10),
        ("f73v", "Aquarius", 11),
    ]
    fol_to_decl = {}
    for fol, _, idx in zod_info:
        ecl = ((idx - 1) % 12) * 30.0 + 15.0
        fol_to_decl[fol] = float(23.44 * np.sin(np.deg2rad(ecl)))

    lz_fol_ae = defaultdict(list)  # list of (base, tag)
    cc_fol_ae = defaultdict(list)
    for r in lines:
        if r.folio not in fol_to_decl:
            continue
        if r.locus_type.endswith("Lz"):
            for t in r.tokens:
                b, tg = va_ve_base_and_tag(t.word)
                if tg in ("A", "E"):
                    lz_fol_ae[r.folio].append((b, tg))
        elif r.locus_type.endswith("Cc"):
            for t in r.tokens:
                b, tg = va_ve_base_and_tag(t.word)
                if tg in ("A", "E"):
                    cc_fol_ae[r.folio].append((b, tg))

    all_lz_bases = Counter(b for fol in fol_to_decl for b, _ in lz_fol_ae[fol])
    all_cc_bases = Counter(b for fol in fol_to_decl for b, _ in cc_fol_ae[fol])
    shared_bases = set(all_lz_bases.keys()) & set(all_cc_bases.keys())

    lz_ae_tot = sum(all_lz_bases.values())
    lz_ae_shared = sum(c for b, c in all_lz_bases.items() if b in shared_bases)
    same_fol_shared = sum(
        1
        for fol in fol_to_decl
        for b, _ in lz_fol_ae[fol]
        if b in {cb for cb, _ in cc_fol_ae[fol]}
    )

    # Decompose @Lz Solar Declination signal into Shared_With_Cc vs Lz_Exclusive bases
    decl_arr, va_sh_arr, va_ex_arr = [], [], []
    for fol, _, _ in zod_info:
        decl_arr.append(fol_to_decl[fol])
        sh_t = [tg for b, tg in lz_fol_ae[fol] if b in shared_bases]
        ex_t = [tg for b, tg in lz_fol_ae[fol] if b not in shared_bases]
        va_sh_arr.append(va_pct(sh_t) if sh_t else np.nan)
        va_ex_arr.append(va_pct(ex_t) if ex_t else np.nan)

    decl_arr = np.array(decl_arr)
    va_sh_arr = np.array(va_sh_arr)
    va_ex_arr = np.array(va_ex_arr)
    m_sh = ~np.isnan(va_sh_arr)
    m_ex = ~np.isnan(va_ex_arr)
    r_sh, p_sh = spearmanr(va_sh_arr[m_sh], decl_arr[m_sh])
    r_ex, p_ex = spearmanr(va_ex_arr[m_ex], decl_arr[m_ex])

    # Within-base seasonal flip in @Lz: High Decl (decl > 0) vs Low Decl (decl < 0)
    b_hi = defaultdict(lambda: [0, 0])
    b_lo = defaultdict(lambda: [0, 0])
    for fol, _, _ in zod_info:
        bucket = b_hi if fol_to_decl[fol] > 0 else b_lo
        for b, tg in lz_fol_ae[fol]:
            bucket[b][0 if tg == "A" else 1] += 1

    paired_bases = sorted(set(b_hi.keys()) & set(b_lo.keys()))
    diffs_season = []
    hi_a_tot = hi_e_tot = lo_a_tot = lo_e_tot = 0
    base_examples = []
    for b in paired_bases:
        ha, he = b_hi[b]
        la, le = b_lo[b]
        hi_a_tot += ha
        hi_e_tot += he
        lo_a_tot += la
        lo_e_tot += le
        v_hi = 100.0 * ha / (ha + he)
        v_lo = 100.0 * la / (la + le)
        diffs_season.append(v_hi - v_lo)
        base_examples.append({
            "base": b, "hi_a": ha, "hi_e": he, "hi_va_pct": round(v_hi, 1),
            "lo_a": la, "lo_e": le, "lo_va_pct": round(v_lo, 1),
            "diff_pp": round(v_hi - v_lo, 1),
        })

    nz_diffs = [d for d in diffs_season if abs(d) > 1e-9]
    w_p_season = float(wilcoxon(nz_diffs, alternative="greater").pvalue) if len(nz_diffs) >= 5 else 1.0
    or_season, p_fisher_season = fisher_exact([[hi_a_tot, hi_e_tot], [lo_a_tot, lo_e_tot]], alternative="greater")

    # Within-base @Lz vs @Cc comparison split by High vs Low Declination
    cc_hi = defaultdict(lambda: [0, 0])
    cc_lo = defaultdict(lambda: [0, 0])
    for fol, _, _ in zod_info:
        bucket = cc_hi if fol_to_decl[fol] > 0 else cc_lo
        for b, tg in cc_fol_ae[fol]:
            bucket[b][0 if tg == "A" else 1] += 1

    lz_cc_hi_diffs, lz_cc_lo_diffs = [], []
    hi_lz_a = hi_lz_e = hi_cc_a = hi_cc_e = 0
    lo_lz_a = lo_lz_e = lo_cc_a = lo_cc_e = 0
    for b in shared_bases:
        if sum(b_hi[b]) > 0 and sum(cc_hi[b]) > 0:
            lz_cc_hi_diffs.append(100.0 * b_hi[b][0] / sum(b_hi[b]) - 100.0 * cc_hi[b][0] / sum(cc_hi[b]))
            hi_lz_a += b_hi[b][0]; hi_lz_e += b_hi[b][1]
            hi_cc_a += cc_hi[b][0]; hi_cc_e += cc_hi[b][1]
        if sum(b_lo[b]) > 0 and sum(cc_lo[b]) > 0:
            lz_cc_lo_diffs.append(100.0 * b_lo[b][0] / sum(b_lo[b]) - 100.0 * cc_lo[b][0] / sum(cc_lo[b]))
            lo_lz_a += b_lo[b][0]; lo_lz_e += b_lo[b][1]
            lo_cc_a += cc_lo[b][0]; lo_cc_e += cc_lo[b][1]

    nz_hi = [d for d in lz_cc_hi_diffs if abs(d) > 1e-9]
    nz_lo = [d for d in lz_cc_lo_diffs if abs(d) > 1e-9]
    p_lz_cc_hi = float(wilcoxon(nz_hi).pvalue) if len(nz_hi) >= 5 else 1.0
    p_lz_cc_lo = float(wilcoxon(nz_lo).pvalue) if len(nz_lo) >= 5 else 1.0
    or_hi_lz_cc, p_f_hi_lz_cc = fisher_exact([[hi_lz_a, hi_lz_e], [hi_cc_a, hi_cc_e]])
    or_lo_lz_cc, p_f_lo_lz_cc = fisher_exact([[lo_lz_a, lo_lz_e], [lo_cc_a, lo_cc_e]])

    print(f"  Vowel-Neutral Base Overlap (@Lz in @Cc): {len(shared_bases)}/{len(all_lz_bases)} bases ({100*lz_ae_shared/max(lz_ae_tot,1):.1f}% of @Lz A/E tokens) | Same-folio: {100*same_fol_shared/max(lz_ae_tot,1):.1f}%")
    print(f"  @Lz Shared_With_Cc vs Solar Decl: r={r_sh:+.4f} (p={p_sh:.4f}, n_months={int(m_sh.sum())})")
    print(f"  @Lz Lz_Exclusive   vs Solar Decl: r={r_ex:+.4f} (p={p_ex:.4f}, n_months={int(m_ex.sum())})")
    print(f"  Within-Base Seasonal Flip (@Lz Hi vs Lo, n={len(paired_bases)} bases): mean diff={np.mean(diffs_season):+.1f}pp, pos={sum(1 for d in diffs_season if d>0)}/{len(nz_diffs)} nz, Wilcoxon p={w_p_season:.4f} | Pooled OR={or_season:.2f} (p={p_fisher_season:.2e})")
    print(f"  Within-Base @Lz vs @Cc: High-Decl mean={np.mean(lz_cc_hi_diffs):+.1f}pp (Wilc p={p_lz_cc_hi:.4f}, Pooled OR={or_hi_lz_cc:.2f} p={p_f_hi_lz_cc:.2e}) | Low-Decl mean={np.mean(lz_cc_lo_diffs):+.1f}pp (Wilc p={p_lz_cc_lo:.4f}, Pooled OR={or_lo_lz_cc:.2f} p={p_f_lo_lz_cc:.2e})")

    res = {
        "experiment": "Exp758_Zodiac_Lz_vs_Cc_SameFolio_Stem_Vowel_Flip_Audit",
        "base_overlap": {
            "lz_unique_bases": len(all_lz_bases),
            "cc_unique_bases": len(all_cc_bases),
            "shared_bases_global": len(shared_bases),
            "lz_ae_tokens_total": lz_ae_tot,
            "lz_ae_in_cc_global_pct": round(100.0 * lz_ae_shared / max(lz_ae_tot, 1), 2),
            "lz_ae_in_same_folio_cc_pct": round(100.0 * same_fol_shared / max(lz_ae_tot, 1), 2),
        },
        "solar_decl_decomposition": {
            "shared_with_cc": {"r": round(float(r_sh), 4), "p": float(p_sh), "n_months": int(m_sh.sum())},
            "lz_exclusive": {"r": round(float(r_ex), 4), "p": float(p_ex), "n_months": int(m_ex.sum())},
        },
        "within_base_seasonal_flip": {
            "n_paired_bases": len(paired_bases),
            "n_nonzero_bases": len(nz_diffs),
            "n_positive_hi_gt_lo": sum(1 for d in diffs_season if d > 0),
            "mean_diff_pp": round(float(np.mean(diffs_season)), 2) if diffs_season else 0.0,
            "wilcoxon_p": w_p_season,
            "pooled_hi_va_pct": round(100.0 * hi_a_tot / max(hi_a_tot + hi_e_tot, 1), 2),
            "pooled_lo_va_pct": round(100.0 * lo_a_tot / max(lo_a_tot + lo_e_tot, 1), 2),
            "pooled_or": round(float(or_season), 3),
            "pooled_fisher_p": float(p_fisher_season),
            "top_flipping_bases": sorted(base_examples, key=lambda x: -(x["hi_a"] + x["hi_e"] + x["lo_a"] + x["lo_e"]))[:15],
        },
        "within_base_lz_vs_cc": {
            "high_decl_n_bases": len(lz_cc_hi_diffs),
            "high_decl_mean_diff_pp": round(float(np.mean(lz_cc_hi_diffs)), 2) if lz_cc_hi_diffs else 0.0,
            "high_decl_wilcoxon_p": p_lz_cc_hi,
            "high_decl_pooled_or": round(float(or_hi_lz_cc), 3),
            "high_decl_fisher_p": float(p_f_hi_lz_cc),
            "low_decl_n_bases": len(lz_cc_lo_diffs),
            "low_decl_mean_diff_pp": round(float(np.mean(lz_cc_lo_diffs)), 2) if lz_cc_lo_diffs else 0.0,
            "low_decl_wilcoxon_p": p_lz_cc_lo,
            "low_decl_pooled_or": round(float(or_lo_lz_cc), 3),
            "low_decl_fisher_p": float(p_f_lo_lz_cc),
        },
        "summary": {
            "shared_decl_r": round(float(r_sh), 4),
            "shared_decl_p": float(p_sh),
            "excl_decl_r": round(float(r_ex), 4),
            "excl_decl_p": float(p_ex),
            "within_base_season_diff_pp": round(float(np.mean(diffs_season)), 2) if diffs_season else 0.0,
            "within_base_season_wilcoxon_p": w_p_season,
            "within_base_season_or": round(float(or_season), 3),
            "within_base_season_fisher_p": float(p_fisher_season),
        },
    }
    out = ROOT / "results/exp758_zodiac_lz_vs_cc_same_folio_stem_vowel_flip_audit.json"
    out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Saved -> {out.relative_to(ROOT)}")
    return res


if __name__ == "__main__":
    run_exp758()
