#!/usr/bin/env python3
"""
Exp1146 (v15.248.0): MS 408 Irreducible Stems vs Real 15th-Century Medical Lexica
(Alphita Medical Glossary & CREMMA-Medieval-LAT Alto-XML Folios) — Content-Word
Network, Burstiness & Orthographic Levenshtein Neighborhood Audit.

Directly compares MS 408's Exp1145 irreducible stems (Herbal A, Stars Q20, Balneo Q13)
against real open-class 15th-century Latin medical/manuscript nouns extracted from:
  - local_data/external_15c/alphita_glossary.txt (real Medieval Latin medical glossary,
    segmented into folio-matched entry blocks)
  - local_data/external_15c/cremma_medieval_lat/ (real 15th-century Medieval Latin
    diplomatic Alto-XML folios, segmented by actual manuscript folio)

All external noun pools are strictly frequency-band matched (same N_types and closest
log-frequency distribution) and unit-length matched to MS 408 sections, then compared on:
  1. Per-unit new-noun introduction rate, single-unit max share & Gini
  2. Within-unit repeat burstiness (repeat rate & burst ratio over unit-shuffle null)
  3. Co-occurrence network clustering coefficient & transitivity (observed vs shuffle null)
  4. Levenshtein edit-distance neighborhood density (Lev=1 & Lev<=2 neighbor rate, mean
     degree, and Lev=1 giant component share) — testing whether MS 408 irreducible stems
     behave like independent lexical roots or tightly clustered orthographic slot-variants.
"""

from __future__ import annotations

import json
import math
import random
import re
import sys
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from exp1124_cremma_medieval_latin_diplomatic_vs_ms408_dfa_and_fp8 import (
    CREMMA_DIR,
    _strip_punct,
    encode_clusters_as_single_chars,
)
from exp1125_alphita_glossary_and_nottingham_abc_raw_dfa_and_fp8 import (
    ALPHITA_PATH,
    EN_EDITORIAL_RE,
)
from exp1145_irreducible_stem_catalog_and_folio_specificity import gini_coeff

EXP1145_JSON = ROOT / "results/exp1145_irreducible_stem_catalog.json"
OUT_JSON = ROOT / "results/exp1146_irreducible_stems_vs_alphita_cremma_network.json"

# Standard Medieval Latin closed-class function words / abbreviations to exclude when isolating open-class nouns
LATIN_FUNCTION_WORDS = {
    "et", "in", "est", "de", "ad", "non", "ut", "cum", "per", "vel", "velut", "aut", "sed",
    "set", "si", "ex", "ab", "pro", "quod", "qui", "que", "quae", "quam", "quia", "quidem",
    "hoc", "hec", "haec", "hic", "hinc", "item", "idem", "eius", "ejus", "sunt", "esse",
    "vel", "seu", "sive", "nec", "neque", "nam", "enim", "autem", "vero", "etiam", "tamen",
    "inter", "super", "sub", "sine", "ante", "post", "contra", "circa", "secundum", "propter",
    "ubi", "unde", "quando", "dum", "donec", "nisi", "quasi", "sicut", "sic", "ita", "tunc",
    "nunc", "iam", "jam", "ibi", "inde", "ipsa", "ipse", "ipsum", "illa", "ille", "illud",
    "ista", "iste", "istud", "sua", "suo", "suum", "suis", "eum", "eam", "eos", "eas", "eis",
    "cui", "cuius", "quo", "qua", "quibus", "quorum", "quarum", "quos", "quas", "quid", "quis",
    "vel", "dicitur", "vocatur", "idem", "est", "id", "vel", "habens", "habet", "habent",
    "facit", "fiat", "fit", "potest", "debet", "vel", "alia", "aliud", "alii", "alio", "aliis",
    "omnis", "omne", "omnia", "omnibus", "multum", "magis", "minus", "plus", "valde", "bene",
    "male", "vel", "similiter", "scilicet", "videlicet", "idest", "etc", "uel", "uocatur",
}


def lev_dist(a: str, b: str) -> int:
    if a == b:
        return 0
    la, lb = len(a), len(b)
    if abs(la - lb) > 2:
        return abs(la - lb)
    if la < lb:
        a, b = b, a
        la, lb = lb, la
    prev = list(range(lb + 1))
    for i, ca in enumerate(a, 1):
        curr = [i] + [0] * lb
        for j, cb in enumerate(b, 1):
            cost = 0 if ca == cb else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev = curr
    return prev[lb]


def lev_neighborhood_stats(words: list[str]) -> dict:
    n = len(words)
    if n <= 1:
        return {"n_types": n, "lev1_has_nb_pct": 0.0, "lev1_mean_deg": 0.0, "lev2_has_nb_pct": 0.0, "lev2_mean_deg": 0.0, "lev1_giant_comp_pct": 0.0}
    adj1 = [set() for _ in range(n)]
    deg2 = [0] * n
    for i in range(n):
        wi = words[i]
        for j in range(i + 1, n):
            d = lev_dist(wi, words[j])
            if d <= 2:
                deg2[i] += 1
                deg2[j] += 1
                if d == 1:
                    adj1[i].add(j)
                    adj1[j].add(i)
    deg1 = [len(s) for s in adj1]
    # Giant component at Lev=1
    vis = [False] * n
    max_comp = 0
    for i in range(n):
        if vis[i]:
            continue
        stack = [i]
        vis[i] = True
        sz = 0
        while stack:
            u = stack.pop()
            sz += 1
            for v in adj1[u]:
                if not vis[v]:
                    vis[v] = True
                    stack.append(v)
        if sz > max_comp:
            max_comp = sz
    return {
        "n_types": n,
        "mean_word_len": round(float(np.mean([len(w) for w in words])), 3),
        "lev1_has_nb_pct": round(100.0 * sum(1 for d in deg1 if d >= 1) / n, 2),
        "lev1_mean_deg": round(float(np.mean(deg1)), 3),
        "lev2_has_nb_pct": round(100.0 * sum(1 for d in deg2 if d >= 1) / n, 2),
        "lev2_mean_deg": round(float(np.mean(deg2)), 3),
        "lev1_giant_comp_pct": round(100.0 * max_comp / n, 2),
    }


def graph_clustering_stats(unit_word_sets: list[set[str]], vocab: list[str], min_coocc: int = 2) -> dict:
    """Compute mean local clustering coefficient, transitivity, and density of co-occurrence graph."""
    idx_map = {w: i for i, w in enumerate(vocab)}
    n = len(vocab)
    if n < 3:
        return {"nodes": n, "edges": 0, "density": 0.0, "mean_clustering": 0.0, "transitivity": 0.0}
    coocc = Counter()
    for wset in unit_word_sets:
        present = sorted(idx_map[w] for w in wset if w in idx_map)
        L = len(present)
        for a in range(L):
            ua = present[a]
            for b in range(a + 1, L):
                coocc[(ua, present[b])] += 1
    adj = [set() for _ in range(n)]
    n_edges = 0
    for (u, v), c in coocc.items():
        if c >= min_coocc:
            adj[u].add(v)
            adj[v].add(u)
            n_edges += 1
    # Local clustering & transitivity
    local_cc = []
    tri_3x = 0
    triples = 0
    for u in range(n):
        nbs = list(adj[u])
        k = len(nbs)
        if k < 2:
            local_cc.append(0.0)
            continue
        triples += k * (k - 1) // 2
        links = 0
        for i in range(k):
            ui = nbs[i]
            for j in range(i + 1, k):
                if nbs[j] in adj[ui]:
                    links += 1
        tri_3x += links
        local_cc.append(2.0 * links / (k * (k - 1)))
    density = 2.0 * n_edges / (n * (n - 1))
    trans = (tri_3x / triples) if triples > 0 else 0.0
    return {
        "nodes": n,
        "edges": n_edges,
        "density": round(density, 4),
        "mean_clustering": round(float(np.mean(local_cc)), 4),
        "transitivity": round(trans, 4),
    }


def evaluate_unit_lexicon(
    units: list[list[str]],
    vocab: list[str],
    n_shuf: int = 100,
    seed: int = 114601,
) -> dict:
    """
    Evaluate new-noun introduction rate, folio/unit specificity, repeat burstiness,
    and co-occurrence graph clustering (vs unit-shuffle null preserving exact unit lengths
    and exact global word frequencies).
    """
    vset = set(vocab)
    n_units = len(units)
    # Per-unit new-noun introduction rate
    seen = set()
    new_rates = []
    unit_sets = []
    fc_map: dict[str, Counter] = defaultdict(Counter)
    for uid, toks in enumerate(units):
        present = set()
        for w in toks:
            if w in vset:
                present.add(w)
                fc_map[w][uid] += 1
        unit_sets.append(present)
        if present:
            new_cnt = sum(1 for w in present if w not in seen)
            new_rates.append(new_cnt / len(present))
            seen.update(present)

    max_shares, ginis, reps = [], [], []
    for w in vocab:
        fc = fc_map[w]
        tot = sum(fc.values())
        if tot <= 0:
            continue
        vals = list(fc.values())
        max_shares.append(max(vals) / tot)
        ginis.append(gini_coeff(vals, n_units))
        reps.append(sum(c - 1 for c in vals) / tot)

    g_obs = graph_clustering_stats(unit_sets, vocab, min_coocc=2)

    # Shuffle null (permute tokens across exact unit lengths)
    rng = random.Random(seed)
    flat = [w for u in units for w in u]
    u_lens = [len(u) for u in units]
    shuf_reps, shuf_ms, shuf_cc = [], [], []
    for _ in range(n_shuf):
        rng.shuffle(flat)
        pos = 0
        s_sets = []
        s_fc: dict[str, Counter] = defaultdict(Counter)
        for uid, L in enumerate(u_lens):
            seg = flat[pos : pos + L]
            pos += L
            pset = set()
            for w in seg:
                if w in vset:
                    pset.add(w)
                    s_fc[w][uid] += 1
            s_sets.append(pset)
        s_r, s_m = [], []
        for w in vocab:
            vals = list(s_fc[w].values())
            tot = sum(vals)
            if tot > 0:
                s_r.append(sum(c - 1 for c in vals) / tot)
                s_m.append(max(vals) / tot)
        shuf_reps.append(float(np.mean(s_r)))
        shuf_ms.append(float(np.mean(s_m)))
        shuf_cc.append(graph_clustering_stats(s_sets, vocab, min_coocc=2)["mean_clustering"])

    obs_rep = float(np.mean(reps))
    obs_ms = float(np.mean(max_shares))
    null_rep = float(np.mean(shuf_reps))
    null_ms = float(np.mean(shuf_ms))
    null_cc = float(np.mean(shuf_cc))

    return {
        "n_units": n_units,
        "mean_unit_tokens": round(float(np.mean(u_lens)), 1),
        "n_vocab_types": len(vocab),
        "mean_vocab_freq": round(float(np.mean([sum(fc_map[w].values()) for w in vocab])), 2),
        "per_unit_new_noun_intro_rate": round(float(np.mean(new_rates)) if new_rates else 0.0, 4),
        "single_unit_max_share": round(obs_ms, 4),
        "single_unit_max_share_null": round(null_ms, 4),
        "single_unit_max_share_excess": round(obs_ms - null_ms, 4),
        "unit_gini": round(float(np.mean(ginis)), 4),
        "within_unit_repeat_rate": round(obs_rep, 4),
        "within_unit_repeat_null": round(null_rep, 4),
        "burst_ratio_obs_over_null": round(obs_rep / max(1e-6, null_rep), 3),
        "coocc_graph": g_obs,
        "coocc_clustering_null": round(null_cc, 4),
        "coocc_clustering_excess": round(g_obs["mean_clustering"] - null_cc, 4),
        "lev_neighborhood": lev_neighborhood_stats(vocab),
    }


def load_alphita_units(target_unit_lengths: list[int]) -> tuple[list[list[str]], Counter]:
    """Load cleaned Alphita Medieval Latin medical glossary and partition into folio-matched units."""
    raw_txt = ALPHITA_PATH.read_text(encoding="utf-8", errors="replace")
    m_pre = re.search(r"<pre[^>]*>(.*?)</pre>", raw_txt, flags=re.S | re.I)
    pre_txt = m_pre.group(1) if m_pre else raw_txt
    pre_lines = pre_txt.splitlines()
    body_lines = pre_lines[320:17118] if len(pre_lines) > 17118 else pre_lines

    clean_tokens = []
    for l in body_lines:
        s = l.strip()
        if not s or re.match(r"^[\d\*\[\(§\^]", s) or EN_EDITORIAL_RE.search(s):
            continue
        if s.isupper() and len(s) < 30:
            continue
        for w in re.findall(r"[A-Za-z]+", s):
            wl = w.lower()
            if len(wl) >= 2:
                clean_tokens.append(wl)

    units = []
    pos = 0
    for L in target_unit_lengths:
        if pos + L > len(clean_tokens):
            break
        units.append(clean_tokens[pos : pos + L])
        pos += L
    cnt = Counter(w for u in units for w in u)
    return units, cnt


def load_cremma_folio_units(max_folios: int | None = None) -> tuple[list[list[str]], list[list[str]], Counter, Counter]:
    """Load real 15th-century CREMMA-Medieval-LAT folios (*.chocomufin.xml) preserving folio boundaries."""
    choco_xml = sorted(CREMMA_DIR.rglob("*.chocomufin.xml"))
    folio_raw_lists = []
    for xf in choco_xml:
        root = ET.parse(xf).getroot()
        ftoks = []
        for el in root.iter():
            if el.tag.split("}")[-1] == "String":
                content = el.attrib.get("CONTENT", "").strip()
                if not content:
                    continue
                for w in re.split(r"\s+", content):
                    w = _strip_punct(w).lower()
                    if len(w) >= 2 and any(ch.isalpha() or ord(ch) > 127 for ch in w):
                        ftoks.append(w)
        if len(ftoks) >= 30:
            folio_raw_lists.append(ftoks)
    if max_folios is not None:
        folio_raw_lists = folio_raw_lists[:max_folios]

    # Encode atomic 1-glyph clusters across all kept folios
    flat_raw = [w for f in folio_raw_lists for w in f]
    flat_atomic, _ = encode_clusters_as_single_chars(flat_raw)
    folio_atomic_lists = []
    pos = 0
    for f in folio_raw_lists:
        folio_atomic_lists.append(flat_atomic[pos : pos + len(f)])
        pos += len(f)

    cnt_raw = Counter(flat_raw)
    cnt_at = Counter(flat_atomic)
    return folio_raw_lists, folio_atomic_lists, cnt_raw, cnt_at


def match_open_class_by_freq(
    target_freqs: list[int],
    pool_cnt: Counter,
    exclude_fn_words: bool = True,
) -> list[str]:
    """Select exact len(target_freqs) open-class words from pool_cnt matching target_freqs as closely as possible."""
    cands = [
        (w, c)
        for w, c in pool_cnt.items()
        if c >= 3 and len(w) >= 3 and (not exclude_fn_words or w not in LATIN_FUNCTION_WORDS)
    ]
    used = set()
    chosen = []
    for tf in sorted(target_freqs, reverse=True):
        best_w = None
        best_d = 1e9
        for w, c in cands:
            if w in used:
                continue
            d = abs(math.log(c + 0.5) - math.log(tf + 0.5))
            if d < best_d:
                best_d = d
                best_w = w
        if best_w is not None:
            used.add(best_w)
            chosen.append(best_w)
    return chosen


def run_exp1146() -> dict:
    if not ALPHITA_PATH.exists() or not CREMMA_DIR.exists():
        if OUT_JSON.exists():
            return json.loads(OUT_JSON.read_text(encoding="utf-8"))
        raise FileNotFoundError("Missing local_data/external_15c Alphita or CREMMA")

    exp1145 = json.loads(EXP1145_JSON.read_text(encoding="utf-8"))

    # Reconstruct exact folio token streams for HerbalA, Q20, BalneoQ13 (Stage-1 paleo)
    from ivtff_parser import parse_ivtff
    from exp935_paleographic_1glyph_collapse_of_623_atomic_lev1_giant_web import to_paleo_1glyph
    from exp1141_currier_ab_minimal_10edge_rewiring_transducer_audit import (
        CURA_TO_CURB_RULES,
        CURB_TO_CURA_RULES,
        apply_rules,
    )
    from exp1145_irreducible_stem_catalog_and_folio_specificity import ZL_PATH, get_section_tag

    lines, _, meta = parse_ivtff(str(ZL_PATH), exclude_uncertain=True)
    sec_folio_toks: dict[str, dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))
    rules_map = {
        "HerbalA": CURA_TO_CURB_RULES[:3],
        "Q20": CURB_TO_CURA_RULES[:3],
        "BalneoQ13": CURB_TO_CURA_RULES[:3],
    }
    for ln in lines:
        if ln.locus_class != "P":
            continue
        stag = get_section_tag(ln.folio, meta.get(ln.folio, {}))
        if stag not in rules_map:
            continue
        rls = rules_map[stag]
        for t in ln.tokens:
            if t.word and t.word.isalpha():
                wp = to_paleo_1glyph(t.word)
                if wp:
                    sec_folio_toks[stag][ln.folio].append(apply_rules(wp, rls))

    # Evaluate MS 408 HerbalA, Q20, BalneoQ13 irreducible stems
    ms408_results = {}
    for stag, seed in [("HerbalA", 114601), ("Q20", 114602), ("BalneoQ13", 114603)]:
        units = [toks for _, toks in sorted(sec_folio_toks[stag].items())]
        cat_rows = exp1145["full_irreducible_stem_catalog"][stag]
        vocab = [r["stem_s1"] for r in cat_rows]
        ms408_results[stag] = evaluate_unit_lexicon(units, vocab, n_shuf=100, seed=seed)

    # Benchmark 1: Alphita matched to HerbalA (same folio-length schedule & exact N_types/freq distribution)
    ha_units = [toks for _, toks in sorted(sec_folio_toks["HerbalA"].items())]
    ha_lens = [len(u) for u in ha_units]
    ha_freqs = [r["freq_p"] for r in exp1145["full_irreducible_stem_catalog"]["HerbalA"]]
    alph_units, alph_cnt = load_alphita_units(ha_lens)
    alph_vocab = match_open_class_by_freq(ha_freqs, alph_cnt, exclude_fn_words=True)
    alph_eval_ha = evaluate_unit_lexicon(alph_units, alph_vocab, n_shuf=100, seed=114611)

    # Benchmark 2: Alphita matched to Q20 (same folio-length schedule & exact N_types/freq distribution)
    q20_units = [toks for _, toks in sorted(sec_folio_toks["Q20"].items())]
    q20_lens = [len(u) for u in q20_units]
    q20_freqs = [r["freq_p"] for r in exp1145["full_irreducible_stem_catalog"]["Q20"]]
    alph_units_q20, alph_cnt_q20 = load_alphita_units(q20_lens)
    alph_vocab_q20 = match_open_class_by_freq(q20_freqs, alph_cnt_q20, exclude_fn_words=True)
    alph_eval_q20 = evaluate_unit_lexicon(alph_units_q20, alph_vocab_q20, n_shuf=100, seed=114612)

    # Benchmark 3: CREMMA-Medieval-LAT real manuscript folios (HerbalA-matched folio count & freq band, Raw & Atomic 1G)
    cremma_raw_units, cremma_at_units, cremma_raw_cnt, cremma_at_cnt = load_cremma_folio_units(max_folios=len(ha_units))
    cremma_raw_vocab = match_open_class_by_freq(ha_freqs, cremma_raw_cnt, exclude_fn_words=True)
    cremma_at_vocab = match_open_class_by_freq(ha_freqs, cremma_at_cnt, exclude_fn_words=True)
    cremma_eval_raw = evaluate_unit_lexicon(cremma_raw_units, cremma_raw_vocab, n_shuf=100, seed=114613)
    cremma_eval_at = evaluate_unit_lexicon(cremma_at_units, cremma_at_vocab, n_shuf=100, seed=114614)

    # Also evaluate MS 408 HerbalA EVA-surface forms (for Lev comparison fairness alongside paleo 1G)
    ha_eva_top = sorted(set(r["top_eva_forms"][0] for r in exp1145["full_irreducible_stem_catalog"]["HerbalA"] if r["top_eva_forms"]))
    ha_eva_lev = lev_neighborhood_stats(ha_eva_top)
    q20_eva_top = sorted(set(r["top_eva_forms"][0] for r in exp1145["full_irreducible_stem_catalog"]["Q20"] if r["top_eva_forms"]))
    q20_eva_lev = lev_neighborhood_stats(q20_eva_top)

    ha_ms = ms408_results["HerbalA"]
    q20_ms = ms408_results["Q20"]

    summary = {
        "HerbalA_MS408_vs_Alphita_vs_CREMMA_newNounRate": [
            ha_ms["per_unit_new_noun_intro_rate"],
            alph_eval_ha["per_unit_new_noun_intro_rate"],
            cremma_eval_raw["per_unit_new_noun_intro_rate"],
        ],
        "HerbalA_MS408_vs_Alphita_vs_CREMMA_burstRatio": [
            ha_ms["burst_ratio_obs_over_null"],
            alph_eval_ha["burst_ratio_obs_over_null"],
            cremma_eval_raw["burst_ratio_obs_over_null"],
        ],
        "HerbalA_MS408_vs_Alphita_vs_CREMMA_maxShare": [
            ha_ms["single_unit_max_share"],
            alph_eval_ha["single_unit_max_share"],
            cremma_eval_raw["single_unit_max_share"],
        ],
        "HerbalA_MS408_vs_Alphita_vs_CREMMA_cooccClustering": [
            ha_ms["coocc_graph"]["mean_clustering"],
            alph_eval_ha["coocc_graph"]["mean_clustering"],
            cremma_eval_raw["coocc_graph"]["mean_clustering"],
        ],
        "HerbalA_MS408_Paleo_vs_EVA_vs_Alphita_vs_CREMMA_Lev1_hasNb_pct": [
            ha_ms["lev_neighborhood"]["lev1_has_nb_pct"],
            ha_eva_lev["lev1_has_nb_pct"],
            alph_eval_ha["lev_neighborhood"]["lev1_has_nb_pct"],
            cremma_eval_raw["lev_neighborhood"]["lev1_has_nb_pct"],
            cremma_eval_at["lev_neighborhood"]["lev1_has_nb_pct"],
        ],
        "HerbalA_MS408_Paleo_vs_Alphita_vs_CREMMA_Lev2_hasNb_pct": [
            ha_ms["lev_neighborhood"]["lev2_has_nb_pct"],
            alph_eval_ha["lev_neighborhood"]["lev2_has_nb_pct"],
            cremma_eval_raw["lev_neighborhood"]["lev2_has_nb_pct"],
        ],
        "Q20_MS408_vs_Alphita_burstRatio": [
            q20_ms["burst_ratio_obs_over_null"],
            alph_eval_q20["burst_ratio_obs_over_null"],
        ],
        "Q20_MS408_Paleo_vs_Alphita_Lev1_hasNb_pct": [
            q20_ms["lev_neighborhood"]["lev1_has_nb_pct"],
            alph_eval_q20["lev_neighborhood"]["lev1_has_nb_pct"],
        ],
        "verdict": (
            "CONTENT_LIKE_BURSTINESS_WITH_HIGH_ORTHOGRAPHIC_CLUSTERING"
            if (ha_ms["burst_ratio_obs_over_null"] >= 1.5 and ha_ms["lev_neighborhood"]["lev1_has_nb_pct"] > alph_eval_ha["lev_neighborhood"]["lev1_has_nb_pct"] + 15.0)
            else "DIRECT_15C_LEXICON_BENCHMARK_COMPLETED"
        ),
    }

    out = {
        "experiment": "Exp1146",
        "title": "MS 408 Irreducible Stems vs Real 15th-Century Medical Lexica (Alphita & CREMMA-Medieval-LAT): Burstiness, Co-Occurrence Network & Levenshtein Density",
        "data_provenance": {
            "ms408_irreducible": "REAL_HISTORICAL_MANUSCRIPT (ZL3b-n.txt, Exp1145 catalog)",
            "alphita_glossary": "REAL_15C_MEDICAL_GLOSSARY (local_data/external_15c/alphita_glossary.txt)",
            "cremma_medieval_lat": "REAL_15C_DIPLOMATIC_MANUSCRIPTS (local_data/external_15c/cremma_medieval_lat/*.chocomufin.xml)",
        },
        "ms408_sections": ms408_results,
        "ms408_eva_surface_lev_controls": {"HerbalA_EVA": ha_eva_lev, "Q20_EVA": q20_eva_lev},
        "external_15c_benchmarks": {
            "Alphita_Matched_to_HerbalA": alph_eval_ha,
            "Alphita_Matched_to_Q20": alph_eval_q20,
            "CREMMA_Raw_Matched_to_HerbalA": cremma_eval_raw,
            "CREMMA_Atomic1G_Matched_to_HerbalA": cremma_eval_at,
        },
        "summary": summary,
        "historical_plaintext_words_claimed": 0,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return out


if __name__ == "__main__":
    run_exp1146()
