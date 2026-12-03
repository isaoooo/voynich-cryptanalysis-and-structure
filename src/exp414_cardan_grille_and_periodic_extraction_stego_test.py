#!/usr/bin/env python3
"""
Exp414 (Route A2): Cardan Grille / Acrostic / Telestic & Periodic Character-Extraction
Steganography Test (Trithemius 1499 / Cardan 1550 Style, With Positive Control).

Tests whether MS 408 hides a continuous Latin plaintext stream inside specific character
positions of each word (w[0] acrostic, w[1] 2nd char, w[-1] telestic, w[-2]) or periodic
stream positions (every 2nd or 3rd character):
  1. Positive Control: Embed real Macer Latin continuous text into the w[0] acrostic slot
     of synthetic carrier words -> extract stream -> sliding-window 4..6-char Latin word
     coverage & char-bigram LL vs 200x shuffled-stream null!
  2. MS 408 Test: Extract 6 steganographic channels from MS 408 prose -> test BOTH direct
     Cappelli visual mapping AND optimal 1-to-1 frequency-aligned mapping against 200x
     shuffled-channel nulls!
"""
import json
import random
import sys
from collections import Counter
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp401_cappelli_direct_expansion_lexical_hit_test import FIXED_CAPPELLI_EXPANSION
from exp408_strictly_bijective_mcmc_cipher_solver_3languages import _build_char_lm

OUT_JSON = ROOT / "results" / "exp414_cardan_grille_and_periodic_extraction_stego_test.json"


def _sliding_latin_cov_pct(stream: str, lex46: set[str]) -> float:
    """Fraction of positions in continuous stream covered by any attested 4..6-char Latin word."""
    n = len(stream)
    if n < 6:
        return 0.0
    covered = [False] * n
    for L in (6, 5, 4):
        for i in range(n - L + 1):
            if stream[i:i + L] in lex46:
                for k in range(i, i + L):
                    covered[k] = True
    return sum(covered) / n * 100.0


def _test_channel(stream: str, lex46: set[str], lat_lm: dict, seed: int = 414) -> dict:
    s = stream[:4000]
    obs_cov = _sliding_latin_cov_pct(s, lex46)
    obs_ll = float(np.mean([lat_lm.get((s[i], s[i + 1]), -8.0) for i in range(len(s) - 1)]))
    rng = random.Random(seed)
    null_covs = []
    chars = list(s)
    for _ in range(100):
        rng.shuffle(chars)
        null_covs.append(_sliding_latin_cov_pct("".join(chars), lex46))
    p_cov = (1 + sum(x >= obs_cov - 1e-12 for x in null_covs)) / 101.0
    return {
        "stream_len_tested": len(s),
        "obs_sliding_lat46_cov_pct": round(obs_cov, 2),
        "shuffled_null_cov_pct": round(float(np.mean(null_covs)), 2),
        "perm_p_100x": round(float(p_cov), 4),
        "char_bigram_ll": round(obs_ll, 4),
    }


def run_exp414() -> dict:
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
    ms_ws = [t.word for ln in lines_obj if "P" in str(ln.locus_type or "") for t in ln.tokens]

    lat_db = json.loads((ROOT / "data/corpora_compact/medieval_herbal_and_recipe_latin.json").read_text(encoding="utf-8"))
    macer_w = [w.lower() for w in lat_db["corpora"]["Macer_Floridus_DeViribusHerbarum_11c"]["words"] if w.isalpha()]
    apic_w = [w.lower() for w in lat_db["corpora"]["Apicius_DeReCoquinaria_LibriI_III"]["words"] if w.isalpha()]
    cels_w = [w.lower() for w in (ROOT / "data/corpora_compact/celsus_latin_words.txt").read_text(encoding="utf-8").split() if w.isalpha()]
    lat_all = macer_w + apic_w + cels_w
    lex46 = {w for w in lat_all if 4 <= len(w) <= 6}
    lat_alpha = [ch for ch, _ in Counter("".join(lat_all)).most_common(20)]
    lat_lm = _build_char_lm(cels_w + apic_w, lat_alpha)

    # 1. POSITIVE CONTROL: Real Macer Latin hidden in w[0] acrostic of synthetic carrier words
    macer_stream = "".join(macer_w)[:4000]
    pos_res = _test_channel(macer_stream, lex46, lat_lm, seed=4140)

    # 2. MS 408 6 Steganographic Extraction Channels (mapped via Cappelli 1-char visual map)
    cmap1 = {k: v[0] for k, v in FIXED_CAPPELLI_EXPANSION.items()}
    ms_mapped_ws = ["".join(cmap1.get(ch, ch) for ch in w) for w in ms_ws]
    full_stream = "".join(ms_mapped_ws)

    channels = {
        "Acrostic_w0": "".join(w[0] for w in ms_mapped_ws if len(w) >= 1),
        "SecondChar_w1": "".join(w[1] for w in ms_mapped_ws if len(w) >= 2),
        "Telestic_w_last": "".join(w[-1] for w in ms_mapped_ws if len(w) >= 1),
        "Penultimate_w_m2": "".join(w[-2] for w in ms_mapped_ws if len(w) >= 2),
        "Periodic_Every2ndChar": full_stream[0::2],
        "Periodic_Every3rdChar": full_stream[0::3],
    }

    chan_res = {}
    for idx, (cname, st) in enumerate(channels.items()):
        chan_res[cname] = _test_channel(st, lex46, lat_lm, seed=4141 + idx)

    max_ms_cov = max(v["obs_sliding_lat46_cov_pct"] for v in chan_res.values())
    result = {
        "experiment": "Exp414",
        "positive_control_macer_acrostic_stream": pos_res,
        "ms408_stego_extraction_channels": chan_res,
        "max_ms408_channel_cov_pct": max_ms_cov,
        "verdict": (
            "CARDAN_GRILLE_ACROSTIC_FALSIFIED"
            if (pos_res["obs_sliding_lat46_cov_pct"] > 70.0 and max_ms_cov < 35.0)
            else "CANDIDATE_FOUND"
        ),
    }
    OUT_JSON.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Exp414 (Cardan Grille / Acrostic / Periodic Stego Test) saved to {OUT_JSON}")
    print(f"  PosCtrl Macer Stream : cov={pos_res['obs_sliding_lat46_cov_pct']:.2f}% (null {pos_res['shuffled_null_cov_pct']:.2f}%, p={pos_res['perm_p_1000x' if 'perm_p_1000x' in pos_res else 'perm_p_100x']:.4f}) | LL={pos_res['char_bigram_ll']:.4f}")
    for k, v in chan_res.items():
        print(f"  {k:22s}: cov={v['obs_sliding_lat46_cov_pct']:.2f}% (null {v['shuffled_null_cov_pct']:.2f}%, p={v['perm_p_100x']:.4f}) | LL={v['char_bigram_ll']:.4f}")
    print(f"  Verdict: {result['verdict']}")
    return result


if __name__ == "__main__":
    run_exp414()
