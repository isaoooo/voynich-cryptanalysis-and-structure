#!/usr/bin/env python3
"""
Exp938 ([Hole L4-1 / L4-2]): Non-Destructive Minimum-2-Char Stripping Test —
Rechecking Bimodal Compression, Zipf Slope & Top-50 Word-Order Antisymmetry
============================================================================
Exp937 revealed that 18x18 ring stripping reduced 59.0% of prose tokens down
to 14 single-character pivot cores (`qokeedy->e`, `daiin->i`, `chedy->d`).

Critical methodological safeguard:
  Strip ONLY verified 7 onset buffers (s/d/y/t/p/r/l, attested >=5) +
  canonical inflectional suffixes (-edy, -ey, -dy, -aiin, -ain, -in, -iin,
  -ol, -al, -or, -ar, -am, -y, -m) while STRICTLY NEVER stripping below 2
  characters (`len(rem) >= 2`).
  Compare MS408_NonDestruct_Min2 directly against Stem-Stripped Celsus Latin
  (matched N=34,826) on:
    1. V, Top-50%, Zipf alpha, Entropy H, Hapax%
    2. Top-50 bigram antisymmetry (excess_pp & z)
    3. Stars cross-paragraph rare cohesion (Drop Top-50, perm_p).

Zero historical plaintext words are claimed.
"""
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp844_18x72x18_ring_cardinality_vs_15c_vademecum_inventories import (
    load_latin_benchmark,
)
from exp921_stripped_bare_core_ms408_vs_stripped_latin_zipf_and_topic_structure import (
    cross_para_cohesion,
    lexicon_stats,
    strip_latin_stem,
)
from exp931_top50_carrier_core_directed_transition_grammar_and_asymmetry import (
    bigram_antisymmetry,
)

MIN_SUFS = sorted(
    ["aiin", "edy", "iin", "ain", "ey", "dy", "in", "ol", "al", "or", "ar", "am", "y", "m"],
    key=len,
    reverse=True,
)


def run_exp938() -> dict:
    print("=== Exp938 ([Hole L4-1/L4-2]): Non-Destructive Min-2-Char Stripping Recheck vs Latin ===")
    lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))

    raw_lines = []
    stars_paras = defaultdict(list)
    cur_fol = None
    cur_p = []
    for r in lines:
        if r.locus_class != "P" or not r.tokens:
            if cur_p and cur_fol:
                stars_paras[cur_fol].append(cur_p)
                cur_p = []
            continue
        ws = [t.word for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
        if not ws:
            continue
        raw_lines.append(ws)
        if r.section == "S":
            if r.folio != cur_fol or r.is_para_start_line:
                if cur_p and cur_fol:
                    stars_paras[cur_fol].append(cur_p)
                cur_p = list(ws)
                cur_fol = r.folio
            else:
                cur_p.extend(ws)
        else:
            if cur_p and cur_fol:
                stars_paras[cur_fol].append(cur_p)
                cur_p = []
                cur_fol = None
    if cur_p and cur_fol:
        stars_paras[cur_fol].append(cur_p)

    all_ws = [w for ws in raw_lines for w in ws]
    cnt_raw = Counter(all_ws)
    att5 = {w for w, c in cnt_raw.items() if c >= 5 and len(w) >= 2}

    def strip_nondestruct(w: str) -> str:
        rem = w
        # 1. Strip verified 7 onset buffers if attested remainder len >= 2
        for p in ("s", "d", "y", "t", "p", "r", "l"):
            if rem.startswith(p) and len(rem) - 1 >= 2 and rem[1:] in att5:
                rem = rem[1:]
                break
        # 2. Strip canonical inflectional suffix ONLY if remainder len >= 2
        for s in MIN_SUFS:
            if rem.endswith(s) and len(rem) - len(s) >= 2:
                rem = rem[: -len(s)]
                break
        return rem

    nd_lines = [[strip_nondestruct(w) for w in ws] for ws in raw_lines]
    nd_ws = [w for ws in nd_lines for w in ws]

    _, lat_ws = load_latin_benchmark(max_tokens=len(all_ws))
    lat_ws = lat_ws[: len(all_ws)]
    lat_stems = [strip_latin_stem(w) for w in lat_ws]
    lat_lines = [lat_stems[i : i + 9] for i in range(0, len(lat_stems), 9)]

    lx_raw = lexicon_stats(all_ws)
    lx_nd = lexicon_stats(nd_ws)
    lx_lat = lexicon_stats(lat_stems)

    top50_nd = {s for s, _ in Counter(nd_ws).most_common(50)}
    top50_lat = {s for s, _ in Counter(lat_stems).most_common(50)}
    asym_nd = bigram_antisymmetry(nd_lines, top50_nd, min_pair=5, n_shuf=50, seed=938)
    asym_lat = bigram_antisymmetry(lat_lines, top50_lat, min_pair=5, n_shuf=50, seed=939)

    stars_nd = {f: [[strip_nondestruct(w) for w in p] for p in ps] for f, ps in stars_paras.items()}
    coh_nd = cross_para_cohesion(stars_nd, drop_top=50, n_perm=300, seed=938)

    print(
        f"  [MS408_Raw           ] V={lx_raw['vocab_V']:5d} | Top50={lx_raw['top50_cov_pct']:5.2f}% | "
        f"alpha={lx_raw['zipf_alpha']:.3f} | H={lx_raw['entropy_bits']:.3f}b | Hapax={lx_raw['hapax_share_pct']:.1f}%"
    )
    print(
        f"  [MS408_NonDest_Min2  ] V={lx_nd['vocab_V']:5d} | Top50={lx_nd['top50_cov_pct']:5.2f}% | "
        f"alpha={lx_nd['zipf_alpha']:.3f} | H={lx_nd['entropy_bits']:.3f}b | Hapax={lx_nd['hapax_share_pct']:.1f}%"
    )
    print(
        f"  [Latin_Stem_Stripped ] V={lx_lat['vocab_V']:5d} | Top50={lx_lat['top50_cov_pct']:5.2f}% | "
        f"alpha={lx_lat['zipf_alpha']:.3f} | H={lx_lat['entropy_bits']:.3f}b | Hapax={lx_lat['hapax_share_pct']:.1f}%"
    )
    print(
        f"  Top-50 Antisymmetry: MS408_NonDest_Min2={asym_nd['obs_antisym_pct']:.2f}% (excess={asym_nd['excess_pp']:+.2f}pp, z={asym_nd['z']:+.1f}) "
        f"vs Latin_Stem={asym_lat['obs_antisym_pct']:.2f}% (excess={asym_lat['excess_pp']:+.2f}pp, z={asym_lat['z']:+.1f})"
    )
    print(
        f"  Stars Drop-50 Cohesion (NonDest_Min2): ratio={coh_nd['ratio']:.3f}x (perm p={coh_nd['perm_p']:.4f})"
    )

    out = {
        "experiment": "Exp938_NonDestructive_Min2Glyph_Strip_Zipf_and_WordOrder",
        "lexicon": {
            "MS408_Raw": lx_raw,
            "MS408_NonDestruct_Min2": lx_nd,
            "Latin_Stem_Stripped": lx_lat,
        },
        "top50_antisymmetry": {
            "MS408_NonDestruct_Min2": asym_nd,
            "Latin_Stem_Stripped": asym_lat,
        },
        "stars_drop50_cohesion_nondestruct": coh_nd,
        "historical_plaintext_words_claimed": 0,
    }
    out_p = ROOT / "results/exp938_nondestructive_min2glyph_strip_zipf_and_word_order_recheck.json"
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved: {out_p}")
    return out


if __name__ == "__main__":
    run_exp938()
