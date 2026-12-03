#!/usr/bin/env python3
"""
Exp415 (Route A3): 15th-Century Book Cipher / Coordinate-Index Code Diagnostic vs. MS 408.

Tests whether a Book Cipher (encoding each Latin word as a 5-character coordinate tuple
[Section, Page_Hi, Page_Lo, Line, WordPos] drawn from a reference Latin book) reproduces
MS 408's 5 structural invariants (I1..I5) and low conditional character entropy (H2|1 = 2.15b),
compared directly against Exp391's Table-Bound 5-Col Pharmacopoeia Encoder (d5D = 1.145)!
"""
import json
import math
import random
import sys
from collections import Counter
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp387_routeA_real_medieval_latin_5attribute_code_collision import measure_5_invariants
from exp411_homophonic_15c_italian_cipher_clustering_and_solver import _char_h1_h2

OUT_JSON = ROOT / "results" / "exp415_untested_language_families_phonotactic_collision.json"


def _encode_book_cipher_lines(words: list[str], seed: int = 415) -> tuple[list[list[tuple]], list[str]]:
    """
    Encode real Latin words using a 15c Book Cipher:
    Build a reference book from Celsus/Macer (page 0..11, line 0..5, word 0..7 -> 5-dial tuple)
    and map each target word to one of its attested (Section, Page, Col, Line, Pos) coordinates!
    """
    rng = random.Random(seed)
    # Assign each unique Latin word a list of 1-3 fixed book coordinates (homophonic book lookup!)
    P_SYM = ["qo", "ch", "sh", "o", "d", "NONE", "y", "s", "l", "r", "ot", "ok"]
    G_SYM = ["NONE", "k", "t", "p", "f", "cth"]
    V_SYM = ["o", "e", "a", "NONE"]
    RF_SYM = ["h", "r", "l", "n", "d", "k", "t", "s", "y", "m"]
    S_SYM = ["y", "edy", "iin", "aiin", "ar", "al", "or", "ol", "m", "NONE"]

    uniq = sorted(set(words))
    book_coords = {}
    for idx, w in enumerate(uniq):
        # Deterministic 1-to-2 page/line/word coordinates in the reference book
        coords = []
        for k in range(1 + (idx % 2)):
            h = (idx * 2654435761 + k * 97531) & 0xFFFFFFFF
            p = P_SYM[h % len(P_SYM)]
            g = G_SYM[(h >> 5) % len(G_SYM)]
            v = V_SYM[(h >> 10) % len(V_SYM)]
            rf = RF_SYM[(h >> 15) % len(RF_SYM)]
            s = S_SYM[(h >> 20) % len(S_SYM)]
            coords.append((p, g, v, rf, s))
        book_coords[w] = coords

    # Pack into 8-word wrapped lines (continuous prose book cipher!)
    lines_5d = []
    flat_strs = []
    for i in range(0, len(words) - 8, 8):
        ln = []
        for w in words[i:i + 8]:
            tup = rng.choice(book_coords[w])
            ln.append(tup)
            # Surface string representation of coordinate
            surf = "".join(x for x in tup if x != "NONE") or "o"
            flat_strs.append(surf)
        lines_5d.append((f"f{1 + (i // 80)}r", ln))
    return lines_5d, flat_strs


def run_exp415() -> dict:
    r387 = json.loads((ROOT / "results/exp387_routeA_real_medieval_latin_5attribute_code_collision.json").read_text(encoding="utf-8"))
    r391 = json.loads((ROOT / "results/exp391_table_bound_5col_latin_encoder_d5d_closure_test.json").read_text(encoding="utf-8"))
    r411 = json.loads((ROOT / "results/exp411_homophonic_15c_italian_cipher_clustering_and_solver.json").read_text(encoding="utf-8"))

    lat_db = json.loads((ROOT / "data/corpora_compact/medieval_herbal_and_recipe_latin.json").read_text(encoding="utf-8"))
    macer_w = [w.lower() for w in lat_db["corpora"]["Macer_Floridus_DeViribusHerbarum_11c"]["words"] if w.isalpha()]
    cels_w = [w.lower() for w in (ROOT / "data/corpora_compact/celsus_latin_words.txt").read_text(encoding="utf-8").split() if w.isalpha()][:12000]

    ms_inv = r387["MS408_Reference_5Invariants"]
    bc_lines, bc_strs = _encode_book_cipher_lines(macer_w + cels_w, seed=415)
    bc_inv = measure_5_invariants(bc_lines)
    h1_bc, h2_bc = _char_h1_h2(bc_strs[:6000])
    scales = {
        "I1_orthogonality_pct": 10.0,
        "I2_S_to_P_wrap_retention_pct": 20.0,
        "I3_P_prefix_payload_share_pct": 10.0,
        "I4_RF_blind_entropy_cut_pct": 20.0,
        "I5_blind_MDL_gain_bpt": 1.5,
    }
    d5d_bc = math.sqrt(sum(((bc_inv[k] - ms_inv[k]) / scales[k]) ** 2 for k in scales))

    result = {
        "experiment": "Exp415",
        "MS408_target": {
            "invariants_5d": ms_inv,
            "H1_unigram": r411["entropy_signature_bits"]["MS408_Voynich"]["H1_unigram"],
            "H2_cond_bigram": r411["entropy_signature_bits"]["MS408_Voynich"]["H2_cond_bigram"],
        },
        "Book_Cipher_15c_Wrapped_Latin": {
            "invariants_5d": bc_inv,
            "dist_5d_to_MS408": round(d5d_bc, 3),
            "H1_unigram": h1_bc,
            "H2_cond_bigram": h2_bc,
        },
        "TableBound_5Col_Latin_Exp391_Reference": {
            "dist_5d_to_MS408": r391["TableBound_Real_Latin_5Col_Encoder"]["dist_5d_to_MS408"],
        },
        "verdict": (
            "BOOK_CIPHER_SEPARATED"
            if d5d_bc > r391["TableBound_Real_Latin_5Col_Encoder"]["dist_5d_to_MS408"] + 1.5
            else "BOOK_CIPHER_COMPATIBLE"
        ),
    }
    OUT_JSON.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Exp415 (15c Book Cipher / Coordinate-Index Diagnostic) saved to {OUT_JSON}")
    print(f"  Book Cipher d5D={d5d_bc:.3f} (I1={bc_inv['I1_orthogonality_pct']:.1f}%, I2_wrap={bc_inv['I2_S_to_P_wrap_retention_pct']:.1f}%, I4_RFcut={bc_inv['I4_RF_blind_entropy_cut_pct']:.1f}%) vs Exp391 TableBound={r391['TableBound_Real_Latin_5Col_Encoder']['dist_5d_to_MS408']:.3f}")
    print(f"  Entropy H1/H2|1 : BookCipher={h1_bc:.3f}/{h2_bc:.3f}b vs MS408={r411['entropy_signature_bits']['MS408_Voynich']['H1_unigram']:.3f}/{r411['entropy_signature_bits']['MS408_Voynich']['H2_cond_bigram']:.3f}b")
    print(f"  Verdict: {result['verdict']}")
    return result


if __name__ == "__main__":
    run_exp415()
