#!/usr/bin/env python3
"""
Exp203: Make-or-Break Deep Audit of Exp201's Zodiac Latin-Month Exploratory Signal (p = 0.024).

In Exp201, MS 408's 12 Zodiac folios (f70v2..f73v) tested null against 15c Occitan marginal
months (p=0.507) and Latin zodiac signs (p=0.903), but showed a borderline exploratory signal
against Latin month names `martius..december` (z=+2.273, p=0.0240).

Exp203 performs 5 decisive tests (5,000x permutation + Positive Control):
  1. High-power 5,000x permutation on Full Latin Months (`martius..december`)
  2. Consonant-only Latin Abjad (`mrts, prls, ms, ns, ls, gsts, sptmbr, ctbr, nvmbr, dcmbr`)
  3. Medieval Abbreviated Latin Months (`mart, apr, mai, iun, iul, aug, sept, oct, nov, dec`)
  4. Ring/Locus-Initial Tokens Only (`pos == 0` on `@Lz/@La/@R/@C`)
  5. Leave-One-Folio-Out (LOFO) Character-Key Generalization Test:
     Learn the EVA->Latin character mapping on 11 Zodiac folios and test whether it predicts
     the held-out 12th folio's Latin month name better than random month assignment!
     A genuine phonetic cipher MUST pass LOFO; a coincidental pattern match will collapse.
"""
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp201_zodiac_month_crib_phonetic_attack import _word_pattern, _crib_match_score, ZODIAC_FOLIOS

OUT_JSON = ROOT / "results" / "exp203_zodiac_latin_month_deep_audit.json"

LATIN_VARIANTS = {
    "Full_Latin_Months": [
        ("f70v2", "martius"), ("f70v1", "aprilis"), ("f71r", "aprilis"), ("f71v", "maius"),
        ("f72r1", "maius"), ("f72r2", "iunius"), ("f72r3", "iulius"), ("f72v3", "augustus"),
        ("f72v2", "september"), ("f72v1", "october"), ("f73r", "november"), ("f73v", "december"),
    ],
    "Latin_Abjad_NoVowels": [
        ("f70v2", "mrts"), ("f70v1", "prls"), ("f71r", "prls"), ("f71v", "ms"),
        ("f72r1", "ms"), ("f72r2", "ns"), ("f72r3", "ls"), ("f72v3", "gsts"),
        ("f72v2", "sptmbr"), ("f72v1", "ctbr"), ("f73r", "nvmbr"), ("f73v", "dcmbr"),
    ],
    "Medieval_Abbrev_Latin": [
        ("f70v2", "mart"), ("f70v1", "apr"), ("f71r", "apr"), ("f71v", "mai"),
        ("f72r1", "mai"), ("f72r2", "iun"), ("f72r3", "iul"), ("f72v3", "aug"),
        ("f72v2", "sept"), ("f72v1", "oct"), ("f73r", "nov"), ("f73v", "dec"),
    ],
}


def _perm_test(folio_words: dict[str, list[str]], targets: list[tuple[str, str]], n_perm: int = 5000, seed: int = 42) -> dict:
    obs = _crib_match_score(folio_words, targets)
    rng = random.Random(seed)
    fids = [f for f, _ in targets]
    words = [w for _, w in targets]
    nulls = []
    for _ in range(n_perm):
        shuf = list(words)
        rng.shuffle(shuf)
        nulls.append(_crib_match_score(folio_words, list(zip(fids, shuf))))
    na = np.array(nulls)
    z = float((obs - na.mean()) / (na.std() + 1e-12))
    p = float((int(np.sum(na >= obs)) + 1) / (n_perm + 1))
    return {
        "observed_score": obs,
        "null_mean": round(float(na.mean()), 4),
        "z_score": round(z, 3),
        "perm_p_5000x": round(p, 5),
    }


def _lofo_key_generalization(folio_words: dict[str, list[str]], targets: list[tuple[str, str]], n_perm: int = 1000, seed: int = 42) -> dict:
    """
    Strictly Leave-One-Folio-Out (LOFO) phonetic key test:
    For each held-out folio k, learn the modal EVA->Latin char mapping from the best pattern-
    matched pairs on the OTHER 11 folios, then decode every label on held-out folio k and
    compute max normalized char-overlap with the true held-out Latin month name.
    Compare mean LOFO accuracy against 1,000 shuffled month assignments!
    """
    def _score_lofo(t_list: list[tuple[str, str]]) -> float:
        # Pre-select best candidate word per folio
        chosen = {}
        for fid, tgt in t_list:
            ws = folio_words.get(fid, [])
            if not ws:
                continue
            tp = _word_pattern(tgt)
            best_w = max(
                ws,
                key=lambda w: (1.0 if (len(w) == len(tgt) and _word_pattern(w) == tp) else (0.4 if len(w) == len(tgt) else max(0.0, 0.5 - 0.12 * abs(len(w) - len(tgt)))))
            )
            chosen[fid] = (best_w, tgt)

        accs = []
        for fid_out, tgt_out in t_list:
            ws_out = folio_words.get(fid_out, [])
            if not ws_out:
                continue
            # Learn key strictly from OTHER folios (different month name too, avoiding April/May duplicates!)
            cmap: dict[str, Counter] = defaultdict(Counter)
            for fid_in, (vw, tw) in chosen.items():
                if fid_in == fid_out or tw == tgt_out:
                    continue
                for a, b in zip(vw, tw):
                    cmap[a][b] += 1
            key = {a: cnt.most_common(1)[0][0] for a, cnt in cmap.items()}
            # Decode all words on held-out folio and find max positional match with tgt_out
            best_acc = 0.0
            for w in ws_out:
                if abs(len(w) - len(tgt_out)) > 2:
                    continue
                dec = "".join(key.get(ch, "?") for ch in w)
                L = max(len(dec), len(tgt_out))
                hits = sum(1 for a, b in zip(dec, tgt_out) if a == b)
                best_acc = max(best_acc, hits / L)
            accs.append(best_acc)
        return float(np.mean(accs)) if accs else 0.0

    obs = _score_lofo(targets)
    rng = random.Random(seed)
    fids = [f for f, _ in targets]
    words = [w for _, w in targets]
    nulls = []
    for _ in range(n_perm):
        shuf = list(words)
        rng.shuffle(shuf)
        nulls.append(_score_lofo(list(zip(fids, shuf))))
    na = np.array(nulls)
    z = float((obs - na.mean()) / (na.std() + 1e-12))
    p = float((int(np.sum(na >= obs)) + 1) / (n_perm + 1))
    return {
        "lofo_decoded_char_acc": round(obs, 4),
        "null_mean": round(float(na.mean()), 4),
        "lofo_z": round(z, 3),
        "lofo_perm_p_1000x": round(p, 5),
    }


def run_exp203() -> dict:
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
    zod_set = {f for f, _, _, _ in ZODIAC_FOLIOS}
    zod_labels: dict[str, list[str]] = defaultdict(list)
    zod_starts: dict[str, list[str]] = defaultdict(list)

    for ln in lines_obj:
        if ln.folio not in zod_set:
            continue
        toks = [t.word for t in ln.tokens if t.word.isalpha() and len(t.word) >= 2]
        if not toks:
            continue
        if ln.locus_class in ("L", "R", "C"):
            zod_labels[ln.folio].extend(toks)
            zod_starts[ln.folio].append(toks[0])

    zod_labels = {k: sorted(set(v)) for k, v in zod_labels.items()}
    zod_starts = {k: sorted(set(v)) for k, v in zod_starts.items()}

    # Positive Control: Monoalphabetic-encrypted Full Latin Months inside 20 decoys/folio
    rng = random.Random(42)
    alpha = list("abcdefghijklmnopqrstuvwxyz")
    shuf_a = list(alpha)
    rng.shuffle(shuf_a)
    cipher = dict(zip(alpha, shuf_a))
    pos_labels = {}
    for fid, lat in LATIN_VARIANTS["Full_Latin_Months"]:
        enc = "".join(cipher[c] for c in lat)
        decoys = ["".join(rng.choices(alpha, k=rng.randint(3, 9))) for _ in range(20)]
        pos_labels[fid] = decoys + [enc]

    pos_perm = _perm_test(pos_labels, LATIN_VARIANTS["Full_Latin_Months"], n_perm=1000, seed=42)
    pos_lofo = _lofo_key_generalization(pos_labels, LATIN_VARIANTS["Full_Latin_Months"], n_perm=500, seed=42)

    ms_full_5k = _perm_test(zod_labels, LATIN_VARIANTS["Full_Latin_Months"], n_perm=5000, seed=43)
    ms_abjad_5k = _perm_test(zod_labels, LATIN_VARIANTS["Latin_Abjad_NoVowels"], n_perm=5000, seed=44)
    ms_abbrev_5k = _perm_test(zod_labels, LATIN_VARIANTS["Medieval_Abbrev_Latin"], n_perm=5000, seed=45)
    ms_starts_5k = _perm_test(zod_starts, LATIN_VARIANTS["Full_Latin_Months"], n_perm=5000, seed=46)
    ms_lofo = _lofo_key_generalization(zod_labels, LATIN_VARIANTS["Full_Latin_Months"], n_perm=1000, seed=47)

    verdict = "CONFIRMED_KEY" if (ms_lofo["lofo_perm_p_1000x"] < 0.01 and ms_full_5k["perm_p_5000x"] < 0.01) else "FALSIFIED_COINCIDENCE"

    res = {
        "experiment": "Exp203_Zodiac_Latin_Month_Signal_MakeOrBreak_Audit",
        "positive_control_encrypted_latin_months": {
            "perm_1000x": pos_perm,
            "lofo_key_generalization": pos_lofo,
        },
        "ms408_tests": {
            "Full_Latin_Months_5000x": ms_full_5k,
            "Latin_Abjad_NoVowels_5000x": ms_abjad_5k,
            "Medieval_Abbrev_Latin_5000x": ms_abbrev_5k,
            "Ring_Start_Tokens_Only_5000x": ms_starts_5k,
            "Strict_LOFO_Key_Generalization": ms_lofo,
        },
        "verdict": verdict,
        "headline_metrics": {
            "posctrl_lofo_acc": pos_lofo["lofo_decoded_char_acc"],
            "posctrl_lofo_p": pos_lofo["lofo_perm_p_1000x"],
            "ms408_full_latin_5k_z": ms_full_5k["z_score"],
            "ms408_full_latin_5k_p": ms_full_5k["perm_p_5000x"],
            "ms408_lofo_acc": ms_lofo["lofo_decoded_char_acc"],
            "ms408_lofo_z": ms_lofo["lofo_z"],
            "ms408_lofo_p": ms_lofo["lofo_perm_p_1000x"],
            "verdict": verdict,
        },
    }
    OUT_JSON.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Exp203 saved -> {OUT_JSON.name}")
    print(json.dumps(res["headline_metrics"], indent=2))
    return res


if __name__ == "__main__":
    run_exp203()
