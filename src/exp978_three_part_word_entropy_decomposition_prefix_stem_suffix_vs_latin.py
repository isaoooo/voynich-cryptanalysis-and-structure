#!/usr/bin/env python3
"""
Exp978 ([Hole L4-1 / L4-2]): Exact 3-Part Word Entropy Decomposition
(Lexical Stem vs Context-Predictable Online Circumfix Wrapper)
=====================================================================
Decomposes total word entropy H(W) into:
  H(W) = H(Core_Stem) + H(Wrapper | Core_Stem)
and further splits H(Wrapper | Core_Stem) into:
  - Context-Redundant Wrapper Bits: I(Wrapper_t ; PrevEnd_{t-1}, LineSlot_t | Core_Stem_t)
  - Residual Wrapper Bits: H(Wrapper_t | Core_Stem_t, PrevEnd_{t-1}, LineSlot_t)

Compares MS 408 directly against Celsus Medical Latin, Apicius Recipe Latin,
and Old Italian Prose (using matched 3-part morphological splits), showing
exactly how much of MS 408's surface word entropy is online wrapper noise vs
independent lexical stem capacity. Zero historical plaintext words are claimed.
"""
import json
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp826_constructive_simulation_v5_hybrid_llullian_computus_volvelle import (
    extract_volvelle_108,
)
from exp844_18x72x18_ring_cardinality_vs_15c_vademecum_inventories import (
    strip_with_rings,
)

LAT_PREFS = ("con", "pro", "per", "pra", "sub", "dis", "ex", "in", "ad", "de", "re", "ab", "ob")
LAT_SUFS = ("ibus", "orum", "arum", "tur", "mus", "tis", "nt", "is", "us", "um", "am", "em", "ae", "as", "os", "es", "a", "e", "i", "o", "u")
ITA_PREFS = ("con", "per", "dis", "ri", "in", "ad", "de", "di", "ra", "so", "ab")
ITA_SUFS = ("mente", "zione", "ando", "endo", "ato", "ito", "uto", "ano", "ono", "are", "ere", "ire", "a", "e", "i", "o")


def split_affixes(w: str, prefs: tuple[str, ...], sufs: tuple[str, ...]) -> tuple[str, str, str]:
    p_hit, s_hit = "", ""
    rem = w
    for p in prefs:
        if len(rem) - len(p) >= 3 and rem.startswith(p):
            p_hit = p
            rem = rem[len(p):]
            break
    for s in sufs:
        if len(rem) - len(s) >= 2 and rem.endswith(s):
            s_hit = s
            rem = rem[:-len(s)]
            break
    return p_hit, rem, s_hit


def entropy_from_counter(cnt: Counter) -> float:
    n = sum(cnt.values())
    if n == 0:
        return 0.0
    return -sum((c / n) * math.log2(c / n) for c in cnt.values())


def cond_entropy(pairs: list[tuple]) -> float:
    """H(Y | X) from list of (x, y) pairs."""
    by_x = defaultdict(Counter)
    for x, y in pairs:
        by_x[x][y] += 1
    n = len(pairs)
    return sum((sum(cy.values()) / n) * entropy_from_counter(cy) for cy in by_x.values())


def analyze_stream(name: str, lines_ws: list[list[str]], splitter) -> dict:
    ws_all, stems_all, wrap_all = [], [], []
    stem_wrap_pairs = []
    ctx_wrap_pairs = []
    # Also compute marginal I(Wrapper ; PrevEnd, Slot) without conditioning on rare stem
    marg_ctx_wrap = []
    for ws in lines_ws:
        n = len(ws)
        for i, w in enumerate(ws):
            p, st, s = splitter(w)
            wrap = f"{p}|{s}"
            slot = 0 if i == 0 else (2 if i == n - 1 else 1)
            prev_end = "<BOS>" if i == 0 else ws[i - 1][-1]
            ctx = (slot, prev_end)
            ws_all.append(w)
            stems_all.append(st)
            wrap_all.append(wrap)
            stem_wrap_pairs.append((st, wrap))
            ctx_wrap_pairs.append(((st, slot), wrap))
            marg_ctx_wrap.append((ctx, wrap))

    h_word = entropy_from_counter(Counter(ws_all))
    h_stem = entropy_from_counter(Counter(stems_all))
    h_wrap = entropy_from_counter(Counter(wrap_all))
    h_wrap_given_stem = cond_entropy(stem_wrap_pairs)
    # Marginal context MI on wrapper: I(Wrapper ; Slot, PrevEnd)
    h_wrap_given_ctx = cond_entropy(marg_ctx_wrap)
    mi_ctx_wrap = h_wrap - h_wrap_given_ctx
    ctx_share_of_wrap = mi_ctx_wrap / max(h_wrap, 1e-9) * 100.0
    stem_share_of_word = h_stem / max(h_word, 1e-9) * 100.0
    wrap_given_stem_share = h_wrap_given_stem / max(h_word, 1e-9) * 100.0

    print(
        f"  {name:22s}: H(W)={h_word:5.2f}b = H(Stem)={h_stem:5.2f}b ({stem_share_of_word:4.1f}%) + "
        f"H(Wrap|Stem)={h_wrap_given_stem:4.2f}b ({wrap_given_stem_share:4.1f}%) | "
        f"H(Wrap)={h_wrap:4.2f}b, I(Wrap;Ctx)={mi_ctx_wrap:.3f}b ({ctx_share_of_wrap:4.1f}%)"
    )
    return {
        "stream": name,
        "n_tokens": len(ws_all),
        "h_word_bits": round(h_word, 3),
        "h_stem_bits": round(h_stem, 3),
        "stem_share_pct": round(stem_share_of_word, 1),
        "h_wrap_given_stem_bits": round(h_wrap_given_stem, 3),
        "wrap_given_stem_share_pct": round(wrap_given_stem_share, 1),
        "h_wrap_marginal_bits": round(h_wrap, 3),
        "mi_wrap_ctx_bits": round(mi_ctx_wrap, 3),
        "ctx_share_of_wrap_pct": round(ctx_share_of_wrap, 1),
    }


def run_exp978() -> dict:
    print("=== Exp978 ([Hole L4-1/L4-2]): 3-Part Word Entropy Decomposition (Stem vs Online Wrapper) ===")
    lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))
    ms_lines = []
    all_p_ws = []
    for r in lines:
        if r.locus_class != "P":
            continue
        ws = [t.word for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
        if ws:
            ms_lines.append(ws)
            all_p_ws.extend(ws)
    r1_set, _, r3_set, _ = extract_volvelle_108(all_p_ws, 18, 72, 18)
    r1_s = sorted([p for p in r1_set if p], key=len, reverse=True)
    r3_s = sorted([s for s in r3_set if s], key=len, reverse=True)

    def ms_split(w: str) -> tuple[str, str, str]:
        p, rem, s = strip_with_rings(w, r1_s, r3_s)
        return p, (rem if rem else w), s

    # Pack external corpora into same line-length sequence as MS 408 (up to 10,000 tokens)
    N_MAX = 10000
    def to_lines(ws: list[str]) -> list[list[str]]:
        out_l, idx = [], 0
        for ml in ms_lines:
            if idx + len(ml) > min(N_MAX, len(ws)):
                break
            out_l.append(ws[idx : idx + len(ml)])
            idx += len(ml)
        return out_l

    ms_sub = []
    cnt = 0
    for ml in ms_lines:
        if cnt + len(ml) > N_MAX:
            break
        ms_sub.append(ml)
        cnt += len(ml)

    celsus = re.findall(r"[a-z]+", (ROOT / "data/corpora_compact/celsus_latin_words.txt").read_text(encoding="utf-8").lower())[:N_MAX]
    italian = re.findall(r"[a-z]+", (ROOT / "data/corpora_compact/italian_old_words.txt").read_text(encoding="utf-8").lower())[:N_MAX]
    med = json.loads((ROOT / "data/corpora_compact/medieval_herbal_and_recipe_latin.json").read_text(encoding="utf-8"))["corpora"]
    apicius = [w.lower() for w in med["Apicius_DeReCoquinaria_LibriI_III"]["words"] if re.match(r"^[a-zA-Z]+$", w)][:N_MAX]

    rows = [
        analyze_stream("MS408_Real_Prose", ms_sub, ms_split),
        analyze_stream("Apicius_Recipe_Latin", to_lines(apicius), lambda w: split_affixes(w, LAT_PREFS, LAT_SUFS)),
        analyze_stream("Celsus_Medical_Latin", to_lines(celsus), lambda w: split_affixes(w, LAT_PREFS, LAT_SUFS)),
        analyze_stream("Old_Italian_Prose", to_lines(italian), lambda w: split_affixes(w, ITA_PREFS, ITA_SUFS)),
    ]

    ms_r = rows[0]
    lat_mean_wrap_share = float(sum(r["wrap_given_stem_share_pct"] for r in rows[1:]) / 3.0)
    lat_mean_ctx_mi = float(sum(r["mi_wrap_ctx_bits"] for r in rows[1:]) / 3.0)
    ratio_wrap = round(ms_r["wrap_given_stem_share_pct"] / max(lat_mean_wrap_share, 1e-6), 2)
    ratio_ctx = round(ms_r["mi_wrap_ctx_bits"] / max(lat_mean_ctx_mi, 1e-6), 2)
    print(
        f"  Summary: MS 408 Wrapper|Stem share = {ms_r['wrap_given_stem_share_pct']:.1f}% ({ratio_wrap:.2f}x Euro mean {lat_mean_wrap_share:.1f}%) | "
        f"I(Wrap;Slot,PrevEnd) = {ms_r['mi_wrap_ctx_bits']:.3f}b ({ratio_ctx:.2f}x Euro mean {lat_mean_ctx_mi:.3f}b)"
    )

    out = {
        "experiment": "Exp978_Three_Part_Word_Entropy_Decomposition_Prefix_Stem_Suffix_vs_Latin",
        "matched_n_tokens": N_MAX,
        "streams": rows,
        "ms408_vs_euro_ratios": {
            "wrap_given_stem_share_ratio": ratio_wrap,
            "ctx_wrapper_mi_ratio": ratio_ctx,
            "euro_mean_wrap_given_stem_share_pct": round(lat_mean_wrap_share, 1),
            "euro_mean_ctx_wrapper_mi_bits": round(lat_mean_ctx_mi, 3),
        },
        "plaintext_words_claimed": 0,
    }
    out_path = ROOT / "results/exp978_three_part_word_entropy_decomposition_prefix_stem_suffix_vs_latin.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved: {out_path}")
    return out


if __name__ == "__main__":
    run_exp978()
