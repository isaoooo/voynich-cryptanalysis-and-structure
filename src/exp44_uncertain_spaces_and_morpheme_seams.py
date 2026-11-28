#!/usr/bin/env python3
"""
Experiment 44: Physical Parchment Space-Uncertainty (`,`) & Morpheme-Seam Hesitation Anatomy.

Exploits a physical paleographic annotation in Zandbergen-Landini (`ZL3b-n.txt`) that was
completely untouched in `exp1`–`exp43` (where `.` and `,` were treated identically as word breaks):
  - In IVTFF 2.0, **`.`** marks a **certain, clear inter-word space**, whereas **`,`** marks an
    **uncertain / narrow intra-line gap** where the scribe lifted or hesitated slightly with the
    quill without leaving a full word space!

Tests three physical production hypotheses across all `@P` prose lines in `ZL3b-n.txt`:
  44A. **Morpheme-Seam Concentration Test**:
       For every adjacent substring pair `(u, v)` separated by a narrow gap `u,v` vs. a clear
       space `u.v`:
         1. Does fusing `u + v` (`uv`) match an **independently attested clear-spaced single
            word (`freq >= 5` in strictly `.`-delimited tokens)** at a massively higher rate for
            narrow gaps `u,v` than clear spaces `u.v` (controlling for combined length `|u|+|v|`)?
         2. Is the left fragment `u` before `,` specifically enriched for **`exp23`'s detachable
            prefixes / short proclitics (`qo, ch, sh, da, ok, ot, ol, or, d, s, o, y`)**?
  44B. **Horizontal Line-Zone Profile of Narrow Gaps (`,`)**:
       Does `,` density vary systematically across the 3 horizontal line zones (`Early / Mid / Late`)?
  44C. **Davis Five-Scribe (`S1–S5`) Narrow-Gap Profile**:
       Compares narrow-gap `,` frequency and prefix-seam fusion rates across all five hands.
"""
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import chi2_contingency, fisher_exact

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff


def parse_raw_separators_zl(path: Path):
    """
    Extracts `(folio, is_para_start, tokens_list, seps_list)` from `@P` prose lines in `ZL3b-n.txt`,
    where `seps_list[j]` in `{'.', ','}` is the physical separator between `tokens_list[j]` and
    `tokens_list[j+1]`.
    """
    _, _, fmeta = parse_ivtff(str(path), exclude_uncertain=True)
    line_re = re.compile(r"^<(f\d+[rv]\d?)\.([^,>]+),([^>]+)>\s*(.*)$")
    records = []

    for raw in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if not raw or raw.startswith("#"):
            continue
        m = line_re.match(raw)
        if not m:
            continue
        fol, _, ltag, body = m.groups()
        core = re.sub(r"^[@+*=~&]+", "", ltag)
        if not core.startswith("P"):
            continue
        is_pstart = ltag.startswith("@") or ltag.startswith("*") or ("<%>" in body)
        s = re.sub(r"<!.*?>", "", body)
        s = re.sub(r"<[^>]*>", ".", s)  # Illustration gaps `<->` are clear breaks
        s = re.sub(r"@\d+;", "?", s)
        s = re.sub(r"\[([^\]]+)\]", lambda x: x.group(1).split(":")[0], s)
        s = s.replace("{", "").replace("}", "").replace("'", "")
        s = re.sub(r"\s+", ".", s.strip(". ,"))

        # Split while keeping `.` and `,` delimiters!
        parts = re.split(r"([.,]+)", s)
        toks = []
        seps = []
        for idx in range(0, len(parts), 2):
            w = re.sub(r"[^a-zA-Z?]", "", parts[idx]).lower()
            if not w:
                continue
            if idx > 0 and toks:
                delim = "," if ("," in parts[idx - 1] and "." not in parts[idx - 1]) else "."
                seps.append(delim)
            toks.append(w)
        # Filter uncertain `?` pairs cleanly at pair extraction time
        if len(toks) >= 2 and len(seps) == len(toks) - 1:
            records.append((fol, is_pstart, toks, seps))
    return records, fmeta


def run_exp44():
    print("\n=== EXP 44: PHYSICAL NARROW/UNCERTAIN SPACES (',') & MORPHEME-SEAM ANATOMY ===")
    records, fmeta = parse_raw_separators_zl(ROOT / "data/ZL3b-n.txt")

    # Build vocabulary of strictly clear-spaced tokens (bounded on BOTH sides by `.` or line edge!)
    clear_words = Counter()
    for _, _, toks, seps in records:
        L = len(toks)
        for i, w in enumerate(toks):
            if "?" in w:
                continue
            left_ok = (i == 0) or (seps[i - 1] == ".")
            right_ok = (i == L - 1) or (seps[i] == ".")
            if left_ok and right_ok:
                clear_words[w] += 1

    attested_clear_ge2 = {w for w, c in clear_words.items() if c >= 2}
    attested_clear_ge5 = {w for w, c in clear_words.items() if c >= 5}
    known_proclitics = {"qo", "ch", "sh", "da", "ok", "ot", "ol", "or", "ar", "al", "yk", "yt", "d", "s", "o", "y", "l", "r"}

    comma_pairs = []
    dot_pairs = []
    zone_counts = {z: [0, 0] for z in ("Early_Col1", "Mid_Col2", "Late_Col3")}  # [comma, dot]
    scribe_counts = {h: [0, 0, 0] for h in ("1", "2", "3", "4", "5")}  # [comma, dot, comma_fuses_ge5]

    for fol, _, toks, seps in records:
        L = len(toks)
        h = fmeta.get(fol, {}).get("H", "?")
        for j, sep in enumerate(seps):
            u, v = toks[j], toks[j + 1]
            if "?" in u or "?" in v:
                continue
            zname = "Early_Col1" if j < (L - 1) / 3.0 else ("Mid_Col2" if j < 2.0 * (L - 1) / 3.0 else "Late_Col3")
            if sep == ",":
                comma_pairs.append((fol, u, v))
                zone_counts[zname][0] += 1
                if h in scribe_counts:
                    scribe_counts[h][0] += 1
                    if (u + v) in attested_clear_ge5:
                        scribe_counts[h][2] += 1
            else:
                dot_pairs.append((fol, u, v))
                zone_counts[zname][1] += 1
                if h in scribe_counts:
                    scribe_counts[h][1] += 1

    # 44A: Morpheme-Seam Fusion & Proclitic Enrichment (both overall AND length-matched `|u|+|v| <= 7`!)
    c_fuse2 = sum((u + v) in attested_clear_ge2 for _, u, v in comma_pairs)
    d_fuse2 = sum((u + v) in attested_clear_ge2 for _, u, v in dot_pairs)
    c_fuse5 = sum((u + v) in attested_clear_ge5 for _, u, v in comma_pairs)
    d_fuse5 = sum((u + v) in attested_clear_ge5 for _, u, v in dot_pairs)
    _, p_fuse5 = fisher_exact([[c_fuse5, len(comma_pairs) - c_fuse5], [d_fuse5, len(dot_pairs) - d_fuse5]])

    # Exact combined-length-matched control (`5 <= len(u)+len(v) <= 7`, typical Voynich word length!)
    c_short = [(u, v) for _, u, v in comma_pairs if 5 <= len(u) + len(v) <= 7]
    d_short = [(u, v) for _, u, v in dot_pairs if 5 <= len(u) + len(v) <= 7]
    cs_f5 = sum((u + v) in attested_clear_ge5 for u, v in c_short)
    ds_f5 = sum((u + v) in attested_clear_ge5 for u, v in d_short)
    _, p_short_f5 = fisher_exact([[cs_f5, len(c_short) - cs_f5], [ds_f5, len(d_short) - ds_f5]])

    c_proc = sum(u in known_proclitics for _, u, _ in comma_pairs)
    d_proc = sum(u in known_proclitics for _, u, _ in dot_pairs)
    _, p_proc = fisher_exact([[c_proc, len(comma_pairs) - c_proc], [d_proc, len(dot_pairs) - d_proc]])

    # Top recurring `u,v -> uv` physical morpheme-seam examples
    seam_counter = Counter((u, v) for _, u, v in comma_pairs if (u + v) in attested_clear_ge5)
    top_seams = [
        {
            "narrow_gap_pair": f"{u},{v}",
            "fused_word": u + v,
            "narrow_gap_count": int(cnt),
            "clear_fused_word_freq": int(clear_words[u + v]),
        }
        for (u, v), cnt in seam_counter.most_common(12)
    ]

    # 44B: Horizontal 3-Column Zone Profile
    z_mat = [zone_counts[z] for z in ("Early_Col1", "Mid_Col2", "Late_Col3")]
    chi2_z, p_zone, _, _ = chi2_contingency(z_mat)

    # 44C: Scribe Profile
    s_mat = [[scribe_counts[h][0], scribe_counts[h][1]] for h in ("1", "2", "3", "4", "5")]
    chi2_s, p_scribe, _, _ = chi2_contingency(s_mat)

    seam_preview = [f"{d['narrow_gap_pair']}->{d['fused_word']}({d['narrow_gap_count']}x)" for d in top_seams[:6]]
    print(
        f"  [44A] Narrow ',' Gaps (n={len(comma_pairs)}) vs Clear '.' Spaces (n={len(dot_pairs)}):\n"
        f"        Fuses into Attested >=5x Clear Word: ',' = {100*c_fuse5/len(comma_pairs):.2f}% vs '.' = {100*d_fuse5/len(dot_pairs):.2f}% (Fisher p={p_fuse5:.4e})\n"
        f"        Length-Matched (5<=|uv|<=7) Fusion : ',' = {100*cs_f5/len(c_short):.2f}% vs '.' = {100*ds_f5/len(d_short):.2f}% (Fisher p={p_short_f5:.4e})\n"
        f"        Left Piece is Proclitic/Prefix     : ',' = {100*c_proc/len(comma_pairs):.2f}% vs '.' = {100*d_proc/len(dot_pairs):.2f}% (Fisher p={p_proc:.4e})\n"
        f"        Top Physical Seams: {seam_preview}"
    )
    print(
        f"  [44B/C] 3-Column Zone ',' Share: {[round(100*zone_counts[z][0]/sum(zone_counts[z]),2) for z in ('Early_Col1','Mid_Col2','Late_Col3')]}% (p={p_zone:.4e}) | "
        f"Scribe ',' Share S1..S5: {[round(100*scribe_counts[h][0]/max(sum(scribe_counts[h][:2]),1),2) for h in ('1','2','3','4','5')]}% (p={p_scribe:.4e})"
    )

    out = {
        "44A_morpheme_seam_fusion_test": {
            "n_narrow_comma_gaps": len(comma_pairs),
            "n_clear_dot_spaces": len(dot_pairs),
            "comma_fuses_to_clear_ge2_pct": round(100.0 * c_fuse2 / max(len(comma_pairs), 1), 2),
            "dot_fuses_to_clear_ge2_pct": round(100.0 * d_fuse2 / max(len(dot_pairs), 1), 2),
            "comma_fuses_to_clear_ge5_pct": round(100.0 * c_fuse5 / max(len(comma_pairs), 1), 2),
            "dot_fuses_to_clear_ge5_pct": round(100.0 * d_fuse5 / max(len(dot_pairs), 1), 2),
            "fisher_p_fuses_ge5": float(p_fuse5),
            "length_matched_5_to_7_chars": {
                "n_comma": len(c_short),
                "n_dot": len(d_short),
                "comma_fuses_ge5_pct": round(100.0 * cs_f5 / max(len(c_short), 1), 2),
                "dot_fuses_ge5_pct": round(100.0 * ds_f5 / max(len(d_short), 1), 2),
                "fisher_p": float(p_short_f5),
            },
            "left_proclitic_enrichment": {
                "comma_left_proclitic_pct": round(100.0 * c_proc / max(len(comma_pairs), 1), 2),
                "dot_left_proclitic_pct": round(100.0 * d_proc / max(len(dot_pairs), 1), 2),
                "fisher_p": float(p_proc),
            },
            "top12_physical_morpheme_seams": top_seams,
        },
        "44B_three_column_horizontal_zone_profile": {
            z: {
                "n_comma": zone_counts[z][0],
                "n_dot": zone_counts[z][1],
                "comma_pct": round(100.0 * zone_counts[z][0] / max(sum(zone_counts[z]), 1), 3),
            }
            for z in ("Early_Col1", "Mid_Col2", "Late_Col3")
        } | {"chi2": round(float(chi2_z), 2), "chi2_p": float(p_zone)},
        "44C_five_scribe_narrow_gap_profile": {
            f"Scribe_{h}": {
                "n_comma": scribe_counts[h][0],
                "n_dot": scribe_counts[h][1],
                "comma_pct": round(100.0 * scribe_counts[h][0] / max(sum(scribe_counts[h][:2]), 1), 2),
                "pct_comma_fusing_to_ge5": round(100.0 * scribe_counts[h][2] / max(scribe_counts[h][0], 1), 2),
            }
            for h in ("1", "2", "3", "4", "5")
        } | {"chi2": round(float(chi2_s), 2), "chi2_p": float(p_scribe)},
    }
    (ROOT / "results/exp44_narrow_spaces_and_seams.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


if __name__ == "__main__":
    run_exp44()
