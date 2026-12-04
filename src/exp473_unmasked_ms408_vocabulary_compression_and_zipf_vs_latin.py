#!/usr/bin/env python3
"""
Exp473: Margin-Unmasked MS 408 — How Much Do Hapax Rate, Vocabulary Size, Zipf Slope,
and Heaps Exponent Shift Once We Strip ONLY the Proven Margin Masks (P0 p/f, w0 rot-prefix,
wLast -m/-g) vs. Full Dual-Peeling, Compared to Authentic Latin & Old Italian?

Compares matched-length streams (N = 20,000 tokens each):
  1. MS408_Raw (original ZL3b-n prose tokens)
  2. MS408_Margin_Unmasked (stripping ONLY P0 p/f gallows, w0 rotating prefix, wLast -m/-g)
  3. MS408_Full_Dual_Peeled (stripping rotating prefixes + closing suffixes on all words)
  4. Authentic_Latin_Celsus (matched N = 20,000)
  5. Authentic_Old_Italian (matched N = 20,000)
"""
import json
import math
import re
import sys
from collections import Counter
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff

OUT_JSON = ROOT / "results" / "exp473_unmasked_ms408_vocabulary_compression_and_zipf_vs_latin.json"
ROT_PREFS = ("qo", "ch", "sh", "o", "d")
CLOSE_SUFS = ("aiin", "edy", "ain", "iin", "ey", "dy", "ol", "or", "al", "ar", "in", "am", "om", "ym", "m", "g", "y", "r", "l", "n", "s")


def _dual_peel(w: str) -> str:
    s = w
    for p in ROT_PREFS:
        if s.startswith(p) and len(s) > len(p) + 2:
            s = s[len(p):]
            break
    for sf in CLOSE_SUFS:
        if s.endswith(sf) and len(s) > len(sf) + 1:
            s = s[:-len(sf)]
            break
    return s


def _lexical_stats(tokens: list[str]) -> dict:
    n = len(tokens)
    cnt = Counter(tokens)
    V = len(cnt)
    hap_types = sum(1 for c in cnt.values() if c == 1)

    # Zipf slope on log(freq) vs log(rank) for ranks 10..min(500, V)
    freqs = [c for _, c in cnt.most_common(min(500, V))]
    r_lo = 10
    r_hi = len(freqs)
    if r_hi > r_lo + 5:
        xs = np.log(np.arange(r_lo, r_hi + 1, dtype=float))
        ys = np.log(np.array(freqs[r_lo - 1:r_hi], dtype=float))
        zipf_alpha = float(-np.polyfit(xs, ys, 1)[0])
    else:
        zipf_alpha = 0.0

    # Heaps exponent beta: V(t) ~ t^beta at 20 checkpoints
    ckpts = np.linspace(max(200, n // 20), n, 20, dtype=int)
    seen = set()
    vs = []
    cur = 0
    for cp in ckpts:
        while cur < cp:
            seen.add(tokens[cur])
            cur += 1
        vs.append(len(seen))
    heaps_beta = float(np.polyfit(np.log(ckpts.astype(float)), np.log(np.array(vs, dtype=float)), 1)[0])

    return {
        "n_tokens": n,
        "vocab_V": V,
        "ttr": round(V / max(n, 1), 4),
        "hapax_pct_of_tokens": round(100.0 * hap_types / max(n, 1), 2),
        "hapax_pct_of_types": round(100.0 * hap_types / max(V, 1), 2),
        "zipf_alpha_r10_500": round(zipf_alpha, 4),
        "heaps_beta": round(heaps_beta, 4),
    }


def run_exp473() -> dict:
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    raw_toks = []
    margin_unmasked_toks = []
    dual_peeled_toks = []

    for ln in lines_obj:
        lt = str(ln.locus_type or "")
        ws = [t.word for t in ln.tokens]
        if "P" not in lt or len(ws) < 3:
            continue
        for idx, w in enumerate(ws):
            raw_toks.append(w)
            # Margin-unmasked: strip ONLY proven margin masks
            u = w
            if idx == 0:
                if ln.is_para_start_line and len(u) >= 4 and u[0] in ("p", "f"):
                    u = u[1:]
                else:
                    for p in ROT_PREFS:
                        if u.startswith(p) and len(u) > len(p) + 2:
                            u = u[len(p):]
                            break
            elif idx == len(ws) - 1:
                if len(u) >= 3 and u[-1] in ("m", "g"):
                    u = u[:-1]
            margin_unmasked_toks.append(u)
            dual_peeled_toks.append(_dual_peel(w))

    N = min(20000, len(raw_toks))
    celsus_w = [w.lower() for w in re.findall(r"[A-Za-z]{2,}", (ROOT / "data/corpora_compact/celsus_latin_words.txt").read_text(encoding="utf-8", errors="ignore"))][:N]
    ital_w = [w.lower() for w in re.findall(r"[A-Za-z]{2,}", (ROOT / "data/corpora_compact/italian_old_words.txt").read_text(encoding="utf-8", errors="ignore"))][:N]

    streams = {
        "MS408_Raw": _lexical_stats(raw_toks[:N]),
        "MS408_Margin_Unmasked": _lexical_stats(margin_unmasked_toks[:N]),
        "MS408_Full_Dual_Peeled": _lexical_stats(dual_peeled_toks[:N]),
        "Authentic_Latin_Celsus": _lexical_stats(celsus_w),
        "Authentic_Old_Italian": _lexical_stats(ital_w),
    }

    # Compression gains
    v_raw = streams["MS408_Raw"]["vocab_V"]
    v_mar = streams["MS408_Margin_Unmasked"]["vocab_V"]
    v_dp = streams["MS408_Full_Dual_Peeled"]["vocab_V"]

    result = {
        "experiment": "Exp473",
        "matched_N_tokens": N,
        "streams": streams,
        "compression_summary": {
            "margin_unmasked_vocab_reduction_pct": round(100.0 * (v_raw - v_mar) / v_raw, 2),
            "dual_peeled_vocab_reduction_pct": round(100.0 * (v_raw - v_dp) / v_raw, 2),
            "margin_unmasked_hapax_token_drop_pp": round(streams["MS408_Raw"]["hapax_pct_of_tokens"] - streams["MS408_Margin_Unmasked"]["hapax_pct_of_tokens"], 2),
            "dual_peeled_hapax_token_drop_pp": round(streams["MS408_Raw"]["hapax_pct_of_tokens"] - streams["MS408_Full_Dual_Peeled"]["hapax_pct_of_tokens"], 2),
        },
    }
    OUT_JSON.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Exp473 (Margin-Unmasked MS 408 Vocab & Zipf vs Latin/Italian, N={N}) saved to {OUT_JSON}")
    for name, d in streams.items():
        print(f"  {name:24s}: V={d['vocab_V']:5d} | TTR={d['ttr']:.4f} | HapTok={d['hapax_pct_of_tokens']:5.2f}% | Zipf={d['zipf_alpha_r10_500']:.3f} | Heaps={d['heaps_beta']:.3f}")
    return result


if __name__ == "__main__":
    run_exp473()
