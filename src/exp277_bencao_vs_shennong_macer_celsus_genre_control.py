#!/usr/bin/env python3
"""
Exp277: Why Did Classical Chinese Bencao Crush Latin 2.5x (z = +10.10 vs. +3.98) on
Order-Free Folio-Graph QAP? 2x2 Controlled Showdown: Herbal Genre vs. Uninflected Root-Peeling!

Exp273 revealed an unexpected #1 winner on 50x50 order-free document-graph QAP:
Classical Chinese Bencao Herbal (z = +10.10, cos = 0.717) vs. Medieval Latin Celsus (+3.98).
Exp277 tests the two competing causal explanations directly in a controlled 2x2 design:
  - H1 (Herbal Compendium Genre): Single-herb entry books (Bencao, Shennong, Macer) naturally
    match MS 408's folio structure better than continuous medical prose (Celsus).
  - H2 (Uninflected Root-Peeling): Chinese characters are uninflected single roots (matching
    MS 408's peeled Stage-2 roots), whereas raw Latin splits each lemma across 5–10 inflected
    case endings. If H2 is true, stemming Latin (4-char prefix stem) should jump Latin's z!

Compares 6 controlled corpora under identical 50x50 Odd->Blind-Even QAP against MS 408 Stage-2:
  1. Classical Chinese Bencao (Herbal, Uninflected)
  2. Classical Chinese Shennong Bencaojing (Herbal, Uninflected)
  3. Macer Floridus Latin — Raw Inflected (Herbal)
  4. Macer Floridus Latin — 4-Char Stemmed (Herbal, Stem-Peeled!)
  5. Celsus Latin — Raw Inflected (Medical Prose)
  6. Celsus Latin — 4-Char Stemmed (Medical Prose, Stem-Peeled!)
"""
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp199_decipherment_paradigm_and_scribe_invariance import _peel_voynich_core
from exp245_root_internal_allomorph_homophone_discovery import _skeletonize_core
from exp266_folio_topic_graph_qap_vs_macer import _doc_corr_and_freq, _qap_align_doc_graph, _blind_doc_eval

OUT_JSON = ROOT / "results" / "exp277_bencao_vs_shennong_macer_celsus_genre_control.json"


def _fnum(folio: str) -> int:
    m = re.search(r"(\d+)", folio)
    return int(m.group(1)) if m else 0


def _stage2_root(tok: str, sub_map: dict[str, str]) -> str:
    core = _peel_voynich_core(tok)
    if not core:
        core = tok
    return _skeletonize_core(core, sub_map)


def _chunk_docs(words: list[str], doc_lens: list[int]) -> list[list[str]]:
    out, i, n = [], 0, len(words)
    for L in doc_lens:
        if i + L > n:
            i = 0
        out.append(words[i:i + L])
        i += L
    return out


def _stem4(w: str) -> str:
    return w[:4] if len(w) > 4 else w


def run_exp277() -> dict:
    N = 50
    r245 = json.loads((ROOT / "results/exp245_root_internal_allomorph_homophone_discovery.json").read_text(encoding="utf-8"))
    sub_map = r245["discovered_odd_skeleton_sub_map"]
    lines_obj, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    folio_docs = defaultdict(list)
    for ln in lines_obj:
        for t in ln.tokens:
            folio_docs[ln.folio].append(_stage2_root(t.word, sub_map))
    folios_sorted = sorted(folio_docs.keys(), key=lambda f: (_fnum(f), f))
    ms_all = [folio_docs[f] for f in folios_sorted if len(folio_docs[f]) >= 15]
    ms_odd = [d for i, d in enumerate(ms_all) if i % 2 == 1]
    ms_even = [d for i, d in enumerate(ms_all) if i % 2 == 0]
    doc_lens = [len(d) for d in ms_all]

    ms_vocab = [w for w, _ in Counter(w for d in ms_all for w in d).most_common(N)]
    ms_of, ms_oC = _doc_corr_and_freq(ms_odd, ms_vocab)
    ms_ef, ms_eC = _doc_corr_and_freq(ms_even, ms_vocab)

    bencao = [ch for ch in (ROOT / "data/corpora_compact/bencao_train.txt").read_text(encoding="utf-8") if "\u4e00" <= ch <= "\u9fff"]
    shennong = [ch for ch in (ROOT / "data/corpora_compact/shennong_test.txt").read_text(encoding="utf-8") if "\u4e00" <= ch <= "\u9fff"]
    celsus = [w.lower() for w in (ROOT / "data/corpora_compact/celsus_latin_words.txt").read_text(encoding="utf-8").split() if w.isalpha() and len(w) >= 2]
    med = json.loads((ROOT / "data/corpora_compact/medieval_herbal_and_recipe_latin.json").read_text(encoding="utf-8"))["corpora"]
    macer = [w.lower() for w in med["Macer_Floridus_DeViribusHerbarum_11c"]["words"] if w.isalpha() and len(w) >= 2]

    corpora = [
        ("Chinese_Bencao_Herbal", bencao),
        ("Chinese_Shennong_Herbal", shennong),
        ("Latin_Macer_Herbal_Raw", macer),
        ("Latin_Macer_Herbal_Stem4", [_stem4(w) for w in macer]),
        ("Latin_Celsus_Prose_Raw", celsus),
        ("Latin_Celsus_Prose_Stem4", [_stem4(w) for w in celsus]),
    ]

    rows = []
    for idx, (name, words) in enumerate(corpora):
        # Match document count (~224 or as many as corpus supports cleanly without wrapping)
        if len(words) < sum(doc_lens) // 2:
            # Use proportional non-overlapping chunks so we never duplicate docs!
            n_ch = min(len(doc_lens), max(40, len(words) // 120))
            step = max(20, len(words) // n_ch)
            docs = [words[j:j + step] for j in range(0, len(words) - step + 1, step)][:n_ch]
        else:
            docs = _chunk_docs(words, doc_lens)
        t_odd = [d for i, d in enumerate(docs) if i % 2 == 1]
        t_even = [d for i, d in enumerate(docs) if i % 2 == 0]
        tvoc = [w for w, _ in Counter(w for d in docs for w in d).most_common(N)]
        tof, toC = _doc_corr_and_freq(t_odd, tvoc)
        tef, teC = _doc_corr_and_freq(t_even, tvoc)
        perm = _qap_align_doc_graph(ms_of, ms_oC, tof, toC, n_restarts=6, seed=70 + idx)
        ev = _blind_doc_eval(perm, ms_eC, teC, n_perm=300, seed=170 + idx)
        ev["corpus"] = name
        ev["n_docs"] = len(docs)
        rows.append(ev)

    rows.sort(key=lambda x: -x["blind_even_z"])
    rmap = {r["corpus"]: r for r in rows}
    macer_stem_gain = round(rmap["Latin_Macer_Herbal_Stem4"]["blind_even_z"] - rmap["Latin_Macer_Herbal_Raw"]["blind_even_z"], 2)
    cels_stem_gain = round(rmap["Latin_Celsus_Prose_Stem4"]["blind_even_z"] - rmap["Latin_Celsus_Prose_Raw"]["blind_even_z"], 2)

    out = {
        "experiment": "Exp277",
        "title": "2x2 Controlled Showdown: Herbal Genre vs. Uninflected Root-Peeling (Bencao/Shennong vs. Macer/Celsus Raw & Stem4)",
        "verdict": (
            "UNINFLECTED_ROOT_ARCHITECTURE_DRIVES_HIGH_FOLIO_QAP_TRANSFER"
            if (rmap["Chinese_Bencao_Herbal"]["blind_even_z"] > rmap["Latin_Macer_Herbal_Stem4"]["blind_even_z"] + 2.0)
            else "STEMMED_LATIN_CLOSES_GAP_WITH_CHINESE_HERBALS"
        ),
        "headline_metrics": {
            "rank1_corpus": rows[0]["corpus"],
            "rank1_z": rows[0]["blind_even_z"],
            "bencao_z": rmap["Chinese_Bencao_Herbal"]["blind_even_z"],
            "shennong_z": rmap["Chinese_Shennong_Herbal"]["blind_even_z"],
            "macer_raw_z": rmap["Latin_Macer_Herbal_Raw"]["blind_even_z"],
            "macer_stem4_z": rmap["Latin_Macer_Herbal_Stem4"]["blind_even_z"],
            "celsus_raw_z": rmap["Latin_Celsus_Prose_Raw"]["blind_even_z"],
            "celsus_stem4_z": rmap["Latin_Celsus_Prose_Stem4"]["blind_even_z"],
            "macer_stemming_z_delta": macer_stem_gain,
            "celsus_stemming_z_delta": cels_stem_gain,
        },
        "ranked_2x2_showdown": rows,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(out["headline_metrics"], indent=2))
    for r in rows:
        print(f"  {r['corpus']} (n_docs={r['n_docs']}): z={r['blind_even_z']:+.2f}, cos={r['blind_even_doc_graph_cos']}, p={r['blind_even_p']}")
    return out


if __name__ == "__main__":
    run_exp277()
