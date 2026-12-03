#!/usr/bin/env python3
"""
Exp273: Multilingual 50x50 Order-Free Folio-Graph QAP Showdown —
Is Exp266's z = +8.11 Transfer Specific to Medieval Latin, or Universal Across All Languages?

Exp266 found that MS 408's order-free 50x50 folio co-occurrence graph transfers blindly to
Celsus Latin (z = +8.11, p = 0.0033) and Macer Latin (z = +3.14, p = 0.0033).
Exp273 runs an honest, apples-to-apples 6-way showdown under identical 224-document chunking:
  1. Medieval Latin (Celsus)
  2. Abjad Consonantal Latin (vowel-stripped Celsus)
  3. Old Italian (italian_old_words.txt)
  4. Classical Chinese Herbal (Bencao — isolating East Asian language!)
  5. Pinyin Mandarin (pinyin_mandarin.tsv)
  6. Document-Shuffled Null (destroying topicality in Celsus)

If ALL natural languages score z ~ +5 to +9, then folio-graph QAP reflects UNIVERSAL
Zipfian document-topic structure (not Latin-specificity); if Latin/Abjad uniquely leads,
that narrows the source language!
"""
import json
import random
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

OUT_JSON = ROOT / "results" / "exp273_multilingual_folio_graph_qap_showdown.json"


def _fnum(folio: str) -> int:
    m = re.search(r"(\d+)", folio)
    return int(m.group(1)) if m else 0


def _stage2_root(tok: str, sub_map: dict[str, str]) -> str:
    core = _peel_voynich_core(tok)
    if not core:
        core = tok
    return _skeletonize_core(core, sub_map)


def _abjad(w: str) -> str:
    s = re.sub(r"[aeiouy]", "", w.lower())
    return s if s else w.lower()


def _chunk_docs(words: list[str], doc_lens: list[int]) -> list[list[str]]:
    out = []
    i = 0
    n = len(words)
    for L in doc_lens:
        if i + L > n:
            i = 0
        out.append(words[i:i + L])
        i += L
    return out


def run_exp273() -> dict:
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

    # Load 5 natural language corpora + 1 shuffled-document null
    celsus = [w.lower() for w in (ROOT / "data/corpora_compact/celsus_latin_words.txt").read_text(encoding="utf-8").split() if w.isalpha() and len(w) >= 2]
    abjad_lat = [_abjad(w) for w in celsus]
    italian = [w.lower() for w in (ROOT / "data/corpora_compact/italian_old_words.txt").read_text(encoding="utf-8").split() if w.isalpha() and len(w) >= 2]
    bencao = [ch for ch in (ROOT / "data/corpora_compact/bencao_train.txt").read_text(encoding="utf-8") if "\u4e00" <= ch <= "\u9fff"]
    pinyin_raw = (ROOT / "data/corpora_compact/pinyin_mandarin.tsv").read_text(encoding="utf-8").split()
    pinyin = [w.lower() for w in pinyin_raw if w.isalpha() and len(w) >= 2]

    rng = random.Random(42)
    celsus_shuf = celsus[:sum(doc_lens)]
    rng.shuffle(celsus_shuf)

    candidates = [
        ("Medieval_Latin_Celsus", celsus),
        ("Abjad_Consonantal_Latin", abjad_lat),
        ("Old_Italian", italian),
        ("Classical_Chinese_Bencao", bencao),
        ("Pinyin_Mandarin", pinyin),
        ("Celsus_DocShuffled_Null", celsus_shuf),
    ]

    results = []
    for idx, (name, words) in enumerate(candidates):
        docs = _chunk_docs(words, doc_lens)
        t_odd = [d for i, d in enumerate(docs) if i % 2 == 1]
        t_even = [d for i, d in enumerate(docs) if i % 2 == 0]
        tvoc = [w for w, _ in Counter(w for d in docs for w in d).most_common(N)]
        tof, toC = _doc_corr_and_freq(t_odd, tvoc)
        tef, teC = _doc_corr_and_freq(t_even, tvoc)
        perm = _qap_align_doc_graph(ms_of, ms_oC, tof, toC, n_restarts=6, seed=50 + idx)
        ev = _blind_doc_eval(perm, ms_eC, teC, n_perm=300, seed=150 + idx)
        ev["corpus"] = name
        results.append(ev)

    results.sort(key=lambda x: -x["blind_even_z"])
    nat_zs = [r["blind_even_z"] for r in results if "Null" not in r["corpus"]]
    null_z = [r["blind_even_z"] for r in results if "Null" in r["corpus"]][0]
    spread = max(nat_zs) - min(nat_zs)

    if min(nat_zs) >= 3.0 and (results[0]["blind_even_z"] - results[1]["blind_even_z"]) < 2.5:
        verdict = "UNIVERSAL_DOCUMENT_TOPIC_STRUCTURE_NOT_LANGUAGE_SPECIFIC"
    else:
        verdict = f"TOP_LANGUAGE_SPECIFIC_LEAD_{results[0]['corpus'].upper()}"

    out = {
        "experiment": "Exp273",
        "title": "Multilingual 50x50 Order-Free Folio-Graph QAP Showdown (5 Languages vs. Shuffled-Doc Null)",
        "verdict": verdict,
        "headline_metrics": {
            "rank1_corpus": results[0]["corpus"],
            "rank1_blind_even_z": results[0]["blind_even_z"],
            "rank2_corpus": results[1]["corpus"],
            "rank2_blind_even_z": results[1]["blind_even_z"],
            "min_natural_lang_z": min(nat_zs),
            "shuffled_doc_null_z": null_z,
            "all_natural_lang_z_spread": round(spread, 2),
        },
        "ranked_showdown": results,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(out["headline_metrics"], indent=2))
    for r in results:
        print(f"  {r['corpus']}: z={r['blind_even_z']:+.2f}, cos={r['blind_even_doc_graph_cos']}, p={r['blind_even_p']}")
    return out


if __name__ == "__main__":
    run_exp273()
