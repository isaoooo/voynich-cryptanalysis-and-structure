#!/usr/bin/env python3
"""
Exp449: Vertical Adjacent-Line Opening-Character / Prefix Anti-Repetition —
MS 408 Herbal-A vs. 5 Authentic Historical Languages (Latin Celsus, Apicius, Macer Verse,
Old Italian, Classical Chinese Bencao).

Exp448 discovered that Herbal-A body lines anti-repeat their opening prefix 3.93x (3.23% vs
12.71% null, p=0.0010; P:ch = 0.00%). Could wrapped natural-language prose or verse EVER
produce vertical adjacent-line opening anti-repetition?
Tests EVERY corpus under identical 10-line folio geometry (excluding line 0 of each folio)
with 1,000x within-folio line-order shuffles on BOTH:
  1. Exact first-character vertical self-repeat rate (w0[0] on line i == w0[0] on line i+1)
  2. Top-5 most frequent opening-character vertical self-repeat rate!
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

OUT_JSON = ROOT / "results" / "exp449_vertical_line_start_antirepeat_vs_5real_languages.json"


def _eval_vertical_char_antirepeat(folio_w0_chars: list[list[str]], seed: int) -> dict:
    # Filter folios with >= 3 lines
    grps = [g for g in folio_w0_chars if len(g) >= 3]
    all_ch = [c for g in grps for c in g]
    top5 = [c for c, _ in Counter(all_ch).most_common(5)]

    def _rates(gs: list[list[str]]) -> tuple[float, float]:
        tot = hit = 0
        t5_tot = t5_hit = 0
        for g in gs:
            for i in range(len(g) - 1):
                tot += 1
                if g[i] == g[i + 1]:
                    hit += 1
                if g[i] in top5:
                    t5_tot += 1
                    if g[i] == g[i + 1]:
                        t5_hit += 1
        return hit / max(tot, 1), t5_hit / max(t5_tot, 1)

    obs_all, obs_t5 = _rates(grps)
    rng = random.Random(seed)
    null_all, null_t5 = [], []
    for _ in range(1000):
        g_sh = []
        for g in grps:
            g2 = list(g)
            rng.shuffle(g2)
            g_sh.append(g2)
        na, nt = _rates(g_sh)
        null_all.append(na)
        null_t5.append(nt)

    p_all_lt = (1 + sum(x <= obs_all + 1e-12 for x in null_all)) / 1001.0
    p_t5_lt = (1 + sum(x <= obs_t5 + 1e-12 for x in null_t5)) / 1001.0
    return {
        "n_folios": len(grps),
        "n_adj_pairs": sum(len(g) - 1 for g in grps),
        "all_char_obs_pct": round(obs_all * 100.0, 2),
        "all_char_null_pct": round(float(np.mean(null_all)) * 100.0, 2),
        "all_char_ratio": round(obs_all / max(float(np.mean(null_all)), 1e-9), 3),
        "all_char_perm_p_lt": round(float(p_all_lt), 4),
        "top5_obs_pct": round(obs_t5 * 100.0, 2),
        "top5_null_pct": round(float(np.mean(null_t5)) * 100.0, 2),
        "top5_ratio": round(obs_t5 / max(float(np.mean(null_t5)), 1e-9), 3),
        "top5_perm_p_lt": round(float(p_t5_lt), 4),
    }


def _wrap_to_folio_w0_chars(words: list[str], wpl: int = 8, lpf: int = 10, max_folios: int = 90) -> list[list[str]]:
    ws = [w.lower() for w in words if w.isalpha()]
    lines = [ws[i:i + wpl] for i in range(0, min(len(ws) - wpl, max_folios * lpf * wpl), wpl)]
    folios = []
    for i in range(0, len(lines) - lpf + 1, lpf):
        # Skip first line of each folio to match Herbal-A body lines
        folios.append([ln[0][0] for ln in lines[i + 1:i + lpf]])
    return folios


def run_exp449() -> dict:
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
    ha_f = defaultdict(list)
    for ln in lines_obj:
        lt = str(ln.locus_type or "")
        ws = [t.word for t in ln.tokens]
        if ln.section == "H" and "P" in lt and str(ln.language) == "A" and len(ws) >= 4 and not ln.is_para_start_line:
            ha_f[ln.folio].append(ws[0][0])

    lat_db = json.loads((ROOT / "data/corpora_compact/medieval_herbal_and_recipe_latin.json").read_text(encoding="utf-8"))
    celsus_w = (ROOT / "data/corpora_compact/celsus_latin_words.txt").read_text(encoding="utf-8", errors="ignore").split()
    ital_w = (ROOT / "data/corpora_compact/italian_old_words.txt").read_text(encoding="utf-8", errors="ignore").split()
    bencao_txt = (ROOT / "data/corpora_compact/bencao_train.txt").read_text(encoding="utf-8", errors="ignore")
    bencao_chars = [ch for ch in bencao_txt if "\u4e00" <= ch <= "\u9fff"]
    bencao_folios = []
    for i in range(0, min(len(bencao_chars) - 80, 90 * 80), 80):
        bencao_folios.append([bencao_chars[i + k * 8] for k in range(1, 10)])

    streams = [
        ("MS408_Herbal_A_Body", [v for _, v in sorted(ha_f.items())]),
        ("Latin_Celsus_Prose", _wrap_to_folio_w0_chars(celsus_w)),
        ("Latin_Apicius_Recipes", _wrap_to_folio_w0_chars(lat_db["corpora"]["Apicius_DeReCoquinaria_LibriI_III"]["words"])),
        ("Latin_Macer_Hexameter", _wrap_to_folio_w0_chars(lat_db["corpora"]["Macer_Floridus_DeViribusHerbarum_11c"]["words"])),
        ("Old_Italian_Prose", _wrap_to_folio_w0_chars(ital_w)),
        ("Chinese_Bencao", bencao_folios),
    ]

    out_streams = {}
    for idx, (name, grps) in enumerate(streams):
        out_streams[name] = _eval_vertical_char_antirepeat(grps, seed=4490 + idx)

    result = {"experiment": "Exp449", "streams": out_streams}
    OUT_JSON.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Exp449 (Vertical Line-Start Anti-Repetition: MS408 Herbal-A vs 5 Real Languages) saved to {OUT_JSON}")
    for name, d in out_streams.items():
        print(f"  {name:24s}: all-char={d['all_char_obs_pct']:5.2f}% vs {d['all_char_null_pct']:5.2f}% ({d['all_char_ratio']:.2f}x, p_lt={d['all_char_perm_p_lt']:.4f}) | top5={d['top5_obs_pct']:5.2f}% vs {d['top5_null_pct']:5.2f}% ({d['top5_ratio']:.2f}x, p_lt={d['top5_perm_p_lt']:.4f})")
    return result


if __name__ == "__main__":
    run_exp449()
