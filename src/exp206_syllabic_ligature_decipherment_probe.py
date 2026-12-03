#!/usr/bin/env python3
"""
Exp206: Syllabic / Ligature Block (Multi-Glyph Chunk -> Latin CV-Syllable) Decipherment Probe.

Exp203 ruled out 1-to-1 single-letter monoalphabetic substitution on MS 408's Zodiac labels
(PosCtrl LOFO 94.5% vs. MS 408 Abjad p=0.918, Ring-Start p=0.960). Exp206 tests the next
major historical hypothesis: that Voynich multi-glyph blocks (`ch, sh, qo, ok, ot, aiin,
edy, ol, ar, cth, ckh, ...`) encode SYLLABLES or TIRONIAN LIGATURES rather than single letters.

Evaluates:
  1. Mean blocks-per-word & block conditional entropy H2 vs. syllable-tokenized Medieval Latin
     (Macer Floridus) and Old Italian.
  2. Syllabic Zodiac Month-Name LOFO Attack: tokenizes MS 408 Zodiac labels into EVA blocks
     and tests LOFO block->syllable key generalization against syllabified Latin months
     (`mar-ti-us`, `a-pri-lis`, ..., `de-cem-ber`), calibrated on a Syllable-Encrypted Latin
     Month Positive Control!
"""
import json
import math
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp201_zodiac_month_crib_phonetic_attack import ZODIAC_FOLIOS

OUT_JSON = ROOT / "results" / "exp206_syllabic_ligature_decipherment_probe.json"

# Canonical multi-glyph Voynich ligature/block inventory (longest-match greedy tokenization)
EVA_BLOCKS = [
    "qok", "qot", "cth", "ckh", "cph", "cfh", "aiin", "eedy", "edy", "ody", "ain", "iin",
    "ch", "sh", "qo", "ok", "ot", "ol", "or", "al", "ar", "dy", "ey", "hy", "ky", "ty", "ee", "in", "am", "ym",
]

LATIN_MONTH_SYLLABLES = [
    ("f70v2", ["mar", "ti", "us"]),
    ("f70v1", ["a", "pri", "lis"]),
    ("f71r", ["a", "pri", "lis"]),
    ("f71v", ["ma", "ius"]),
    ("f72r1", ["ma", "ius"]),
    ("f72r2", ["iu", "ni", "us"]),
    ("f72r3", ["iu", "li", "us"]),
    ("f72v3", ["au", "gus", "tus"]),
    ("f72v2", ["sep", "tem", "ber"]),
    ("f72v1", ["oc", "to", "ber"]),
    ("f73r", ["no", "vem", "ber"]),
    ("f73v", ["de", "cem", "ber"]),
]


def _tokenize_eva_blocks(w: str) -> list[str]:
    out = []
    i = 0
    n = len(w)
    while i < n:
        matched = False
        for b in EVA_BLOCKS:
            if w.startswith(b, i):
                out.append(b)
                i += len(b)
                matched = True
                break
        if not matched:
            out.append(w[i])
            i += 1
    return out


def _syllabify_latin(w: str) -> list[str]:
    """Simple vowel-nucleus syllabifier for Latin/Italian words."""
    vowels = set("aeiouy")
    syls = []
    cur = ""
    has_v = False
    for ch in w:
        if ch in vowels:
            if has_v and cur and cur[-1] not in vowels:
                # split before last consonant if possible
                syls.append(cur[:-1])
                cur = cur[-1] + ch
            else:
                cur += ch
            has_v = True
        else:
            cur += ch
    if cur:
        if not has_v and syls:
            syls[-1] += cur
        else:
            syls.append(cur)
    return syls if syls else [w]


def _seq_stats(word_seqs: list[list[str]]) -> dict:
    lens = [len(s) for s in word_seqs if s]
    uni = Counter(u for s in word_seqs for u in s)
    bi = Counter()
    for s in word_seqs:
        for a, b in zip(s, s[1:]):
            bi[(a, b)] += 1
    tot_bi = sum(bi.values()) + 1e-12
    h2 = 0.0
    for (a, b), c in bi.items():
        p_ab = c / tot_bi
        p_b_given_a = c / max(uni[a], 1)
        h2 -= p_ab * math.log2(max(p_b_given_a, 1e-12))
    return {
        "n_words": len(lens),
        "n_unique_units": len(uni),
        "mean_units_per_word": round(float(np.mean(lens)), 3),
        "within_word_H2_bits": round(h2, 3),
    }


def _seq_pattern(seq: list[str]) -> tuple[int, ...]:
    seen = {}
    out = []
    for u in seq:
        if u not in seen:
            seen[u] = len(seen)
        out.append(seen[u])
    return tuple(out)


def _lofo_syllabic_test(folio_seqs: dict[str, list[list[str]]], targets: list[tuple[str, list[str]]], n_perm: int = 1000, seed: int = 42) -> dict:
    def _eval(t_list):
        chosen = {}
        for fid, tgt in t_list:
            seqs = folio_seqs.get(fid, [])
            if not seqs:
                continue
            tp = _seq_pattern(tgt)
            best_s = max(
                seqs,
                key=lambda s: (1.0 if (len(s) == len(tgt) and _seq_pattern(s) == tp) else (0.5 if len(s) == len(tgt) else max(0.0, 0.4 - 0.15 * abs(len(s) - len(tgt)))))
            )
            chosen[fid] = (best_s, tgt)

        accs = []
        for fid_out, tgt_out in t_list:
            seqs_out = folio_seqs.get(fid_out, [])
            if not seqs_out:
                continue
            umap: dict[str, Counter] = defaultdict(Counter)
            for fid_in, (bs, ts) in chosen.items():
                if fid_in == fid_out or ts == tgt_out:
                    continue
                for a, b in zip(bs, ts):
                    umap[a][b] += 1
            key = {a: cnt.most_common(1)[0][0] for a, cnt in umap.items()}
            best_acc = 0.0
            for s in seqs_out:
                if abs(len(s) - len(tgt_out)) > 1:
                    continue
                dec = [key.get(u, "?") for u in s]
                L = max(len(dec), len(tgt_out))
                hits = sum(1 for a, b in zip(dec, tgt_out) if a == b)
                best_acc = max(best_acc, hits / L)
            accs.append(best_acc)
        return float(np.mean(accs)) if accs else 0.0

    obs = _eval(targets)
    rng = random.Random(seed)
    fids = [f for f, _ in targets]
    ts = [t for _, t in targets]
    nulls = []
    for _ in range(n_perm):
        shuf = list(ts)
        rng.shuffle(shuf)
        nulls.append(_eval(list(zip(fids, shuf))))
    na = np.array(nulls)
    z = float((obs - na.mean()) / (na.std() + 1e-12))
    p = float((int(np.sum(na >= obs)) + 1) / (n_perm + 1))
    return {
        "lofo_syllable_acc": round(obs, 4),
        "null_mean": round(float(na.mean()), 4),
        "lofo_z": round(z, 3),
        "lofo_perm_p": round(p, 5),
    }


def run_exp206() -> dict:
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
    ms_words = [t.word for ln in lines_obj if ln.locus_class == "P" for t in ln.tokens if t.word.isalpha() and len(t.word) >= 2]
    ms_block_seqs = [_tokenize_eva_blocks(w) for w in ms_words[:10000]]

    med_lat = json.loads((ROOT / "data/corpora_compact/medieval_herbal_and_recipe_latin.json").read_text(encoding="utf-8"))["corpora"]
    macer_txt = med_lat["Macer_Floridus_DeViribusHerbarum_11c"]
    if isinstance(macer_txt, list):
        macer_txt = " ".join(str(x) for x in macer_txt)
    macer_w = re.findall(r"[a-z]+", str(macer_txt).lower())[:10000]
    macer_syl_seqs = [_syllabify_latin(w) for w in macer_w]

    ital_w = re.findall(r"[a-z]+", (ROOT / "data/corpora_compact/italian_old_words.txt").read_text(encoding="utf-8", errors="ignore").lower())[:10000]
    ital_syl_seqs = [_syllabify_latin(w) for w in ital_w]

    # Zodiac block sequences
    zod_set = {f for f, _, _, _ in ZODIAC_FOLIOS}
    zod_block_seqs: dict[str, list[list[str]]] = defaultdict(list)
    for ln in lines_obj:
        if ln.folio not in zod_set or ln.locus_class not in ("L", "R", "C"):
            continue
        for t in ln.tokens:
            if t.word.isalpha() and len(t.word) >= 2:
                zod_block_seqs[ln.folio].append(_tokenize_eva_blocks(t.word))
    # Deduplicate
    zod_block_seqs = {k: [list(x) for x in sorted(set(tuple(s) for s in v))] for k, v in zod_block_seqs.items()}

    # Positive Control: Syllable-encrypted Latin months (shared syllables like 'us', 'ber', 'iu' carry key across folios!)
    rng = random.Random(42)
    all_syls = sorted({u for _, ts in LATIN_MONTH_SYLLABLES for u in ts})
    code_blocks = [f"B{i:02d}" for i in range(len(all_syls))]
    rng.shuffle(code_blocks)
    syl_cipher = dict(zip(all_syls, code_blocks))
    pos_zod_seqs = {}
    for fid, ts in LATIN_MONTH_SYLLABLES:
        enc = [syl_cipher[u] for u in ts]
        decoys = [[rng.choice(code_blocks) for _ in range(rng.randint(2, 4))] for _ in range(15)]
        pos_zod_seqs[fid] = decoys + [enc]

    pos_lofo = _lofo_syllabic_test(pos_zod_seqs, LATIN_MONTH_SYLLABLES, n_perm=500, seed=42)
    ms_lofo = _lofo_syllabic_test(zod_block_seqs, LATIN_MONTH_SYLLABLES, n_perm=1000, seed=43)

    ms_stats = _seq_stats(ms_block_seqs)
    mac_stats = _seq_stats(macer_syl_seqs)
    ita_stats = _seq_stats(ital_syl_seqs)

    res = {
        "experiment": "Exp206_Syllabic_Ligature_Block_Decipherment_Probe",
        "unit_granularity_comparison": {
            "MS408_EVA_Ligature_Blocks": ms_stats,
            "Macer_Latin_Syllables": mac_stats,
            "Old_Italian_Syllables": ita_stats,
        },
        "zodiac_syllabic_lofo_attack": {
            "Positive_Control_Syllable_Encrypted_Latin": pos_lofo,
            "MS408_Zodiac_EVA_Blocks_vs_Latin_Months": ms_lofo,
        },
        "headline_metrics": {
            "ms408_blocks_per_word": ms_stats["mean_units_per_word"],
            "macer_syllables_per_word": mac_stats["mean_units_per_word"],
            "ms408_block_H2_bits": ms_stats["within_word_H2_bits"],
            "macer_syllable_H2_bits": mac_stats["within_word_H2_bits"],
            "posctrl_syllabic_lofo_acc": pos_lofo["lofo_syllable_acc"],
            "posctrl_syllabic_lofo_p": pos_lofo["lofo_perm_p"],
            "ms408_syllabic_lofo_acc": ms_lofo["lofo_syllable_acc"],
            "ms408_syllabic_lofo_p": ms_lofo["lofo_perm_p"],
        },
    }
    OUT_JSON.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Exp206 saved -> {OUT_JSON.name}")
    print(json.dumps(res["headline_metrics"], indent=2))
    return res


if __name__ == "__main__":
    run_exp206()
