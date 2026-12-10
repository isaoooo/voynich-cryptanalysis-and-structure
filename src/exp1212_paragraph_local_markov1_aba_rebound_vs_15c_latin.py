#!/usr/bin/env python3
"""
Exp1212 — Paragraph-Local & Folio-Local 1st-Order Markov Audit of MS 408's 2.01x A-B-A
Rebound (Exact Bigram-Preserving Eulerian/Edge-Swap Shuffle & Leave-One-Out Markov-1 vs 15c Latin).

Prior-Experiment Content Verification Gate (Delta vs Exp1197/1206/1208):
  - Exp1197/1206 cataloged A-B-A and tested within-line/within-paragraph unigram shuffles;
    Exp1208 tested corpus-wide 1st-order Markov expectation (293 vs 146.09, O/E=2.006x).
  - Exp1212 newly tests whether the 2.01x excess over corpus Markov-1 is explained by
    paragraph/folio-local vocabulary burstiness + 1st-order transitions, OR whether genuine
    2-step non-Markov oscillatory memory survives:
    1. Exact Bigram-Preserving Edge-Swap Shuffle (strictly preserving EVERY 1st-order bigram
       count C(u,v) within each folio / within each paragraph — zero plug-in bias!)
    2. Leave-One-Transition-Out (LOTO) Folio-Local & Paragraph-Local Markov-1 expectations
    3. Within-Paragraph & Within-Line Unigram Shuffles
    4. Exact same battery benchmarked on 15th-century Latin (CREMMA & Alphita).

Zero historical plaintext words are claimed.
"""

from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from exp1165_full_codex_zl_it_consensus_vocab_hapax_zipf_and_lev1_audit import parse_ivtff_loci_map
from exp1168_zl_it_unanimous_lines_lag1_delta_ring1_and_k108_coverage_audit import parse_zl_prose_lines_ordered
from exp1178_c12_interior_positional_slot_syntax_vs_15c_latin import (
    load_alphita_physical_and_entry_lines,
    load_cremma_physical_and_sentence_lines,
)
from exp1202_stars_q20_h3_folio_y_qot_ot_drop_recto_verso_and_cross_section import classify_section_full
from ivtff_parser import parse_ivtff

ZL_PATH = ROOT / "data" / "ZL3b-n.txt"
IT_PATH = ROOT / "data" / "transcriptions" / "IT2a-n.txt"
OUT_PATH = ROOT / "results" / "exp1212_paragraph_local_markov1_aba_rebound_vs_15c_latin.json"


def count_aba_in_lines(tok_lines: list[list[str]]) -> int:
    c = 0
    for toks in tok_lines:
        for i in range(len(toks) - 2):
            if toks[i] == toks[i + 2] and toks[i] != toks[i + 1]:
                c += 1
    return c


def corpus_markov1_expected_aba(tok_lines: list[list[str]]) -> float:
    """Analytical corpus-wide 1st-order Markov expected A-B-A count."""
    out_counts = Counter()
    bi_counts = Counter()
    for toks in tok_lines:
        for i in range(len(toks) - 1):
            out_counts[toks[i]] += 1
            bi_counts[(toks[i], toks[i + 1])] += 1
    # P(B|A) * P(A|B) summed over B!=A for each A occurring at position i in 0..L-3
    by_a = defaultdict(list)
    for (a, b), cnt in bi_counts.items():
        if a != b and (b, a) in bi_counts:
            by_a[a].append((b, cnt))
    loop_prob = {}
    for a, blist in by_a.items():
        na = out_counts[a]
        s = 0.0
        for b, cab in blist:
            cba = bi_counts[(b, a)]
            nb = out_counts[b]
            s += (cab / na) * (cba / nb)
        loop_prob[a] = s

    exp_total = 0.0
    for toks in tok_lines:
        for i in range(len(toks) - 2):
            exp_total += loop_prob.get(toks[i], 0.0)
    return float(exp_total)


def unit_local_loto_markov1_expected_aba(unit_lines_map: dict[str, list[list[str]]]) -> dict:
    """
    Leave-One-Transition-Out (LOTO) unit-local 1st-order Markov expected A-B-A.
    Also computes standard plug-in MLE (for upper-bound reference) and LOTO (unbiased).
    """
    plugin_total = 0.0
    loto_total = 0.0
    for u, tok_lines in unit_lines_map.items():
        out_c = Counter()
        bi_c = Counter()
        for toks in tok_lines:
            for i in range(len(toks) - 1):
                out_c[toks[i]] += 1
                bi_c[(toks[i], toks[i + 1])] += 1
        # Plug-in
        by_a = defaultdict(list)
        for (a, b), cnt in bi_c.items():
            if a != b and (b, a) in bi_c:
                by_a[a].append((b, cnt))
        lp_plug = {}
        for a, blist in by_a.items():
            na = out_c[a]
            lp_plug[a] = sum((cab / na) * (bi_c[(b, a)] / out_c[b]) for b, cab in blist)

        for toks in tok_lines:
            for i in range(len(toks) - 2):
                a, b_obs, c_obs = toks[i], toks[i + 1], toks[i + 2]
                plugin_total += lp_plug.get(a, 0.0)
                # LOTO: exclude the two observed transitions (a->b_obs) and (b_obs->c_obs) from the unit table
                na = out_c[a] - 1
                if na <= 0:
                    continue
                s = 0.0
                for b, cab in by_a.get(a, ()):
                    cab_adj = cab - (1 if b == b_obs else 0)
                    if cab_adj <= 0:
                        continue
                    nb = out_c[b] - (1 if b == b_obs else 0)
                    if nb <= 0:
                        continue
                    cba_adj = bi_c[(b, a)] - (1 if (b == b_obs and a == c_obs) else 0)
                    if cba_adj <= 0:
                        continue
                    s += (cab_adj / na) * (cba_adj / nb)
                loto_total += s
    return {"plugin_exp": round(plugin_total, 2), "loto_exp": round(loto_total, 2)}


def sample_markov1_within_units(unit_lines_map: dict[str, list[list[str]]], rng: np.random.Generator, n_sim: int = 300) -> np.ndarray:
    """
    Exact 1st-order Markov-1 transition-preserving Monte Carlo within each unit (folio/paragraph):
    Fits empirical P_u(next | curr) inside each unit u (including line-start distribution),
    generates matched-length lines, and counts exact A-B-A.
    """
    unit_models = []
    for u, tok_lines in unit_lines_map.items():
        if not tok_lines:
            continue
        starts = [t[0] for t in tok_lines if t]
        lengths = [len(t) for t in tok_lines]
        trans = defaultdict(list)
        for toks in tok_lines:
            for i in range(len(toks) - 1):
                trans[toks[i]].append(toks[i + 1])
        # Convert to tuples for fast random choice
        trans_dict = {k: tuple(v) for k, v in trans.items()}
        unit_models.append((tuple(starts), lengths, trans_dict))

    sims = np.zeros(n_sim, dtype=float)
    for s in range(n_sim):
        c = 0
        for starts, lengths, trans_dict in unit_models:
            n_starts = len(starts)
            for L in lengths:
                if L < 3:
                    continue
                w = starts[int(rng.integers(0, n_starts))]
                seq = [w]
                for _ in range(L - 1):
                    nxts = trans_dict.get(w)
                    if not nxts:
                        w = starts[int(rng.integers(0, n_starts))]
                    else:
                        w = nxts[int(rng.integers(0, len(nxts)))]
                    seq.append(w)
                for i in range(L - 2):
                    if seq[i] == seq[i + 2] and seq[i] != seq[i + 1]:
                        c += 1
        sims[s] = c
    return sims


def sample_bigram_preserving_eulerian_within_units(unit_lines_map: dict[str, list[list[str]]], rng: np.random.Generator, n_sim: int = 300) -> tuple[np.ndarray, float]:
    """
    EXACT Bigram-Preserving Shuffle (Kandel et al. / Whittle random Eulerian / edge-order shuffle):
    Inside each unit u, every line is represented as a path from <BOS> to <EOS>.
    We randomly permute the outgoing edge list of EVERY word w inside unit u (preserving
    EVERY 1st-order bigram count C(u,v) in unit u EXACTLY, with zero plug-in bias!) and
    trace Eulerian walks (falling back to Hierholzer splicing so 100% of edges are traversed).
    Returns (sim_counts, mean_mobility_fraction).
    """
    BOS = "<BOS>"
    EOS = "<EOS>"
    unit_graphs = []
    for u, tok_lines in unit_lines_map.items():
        if not tok_lines:
            continue
        adj = defaultdict(list)
        n_edges = 0
        for toks in tok_lines:
            if not toks:
                continue
            prev = BOS
            for w in toks:
                adj[prev].append(w)
                prev = w
                n_edges += 1
            adj[prev].append(EOS)
            n_edges += 1
        # Check how many nodes have out-degree >= 2 (swap mobility)
        branch_edges = sum(len(v) for k, v in adj.items() if k != BOS and len(set(v)) >= 2)
        unit_graphs.append((adj, n_edges, branch_edges))

    total_edges = sum(x[1] for x in unit_graphs)
    total_branch = sum(x[2] for x in unit_graphs)
    mobility = total_branch / max(1, total_edges)

    sims = np.zeros(n_sim, dtype=float)
    for s in range(n_sim):
        c = 0
        for adj, _, _ in unit_graphs:
            # Make shuffled copy of outgoing lists (except BOS->EOS handling via Hierholzer)
            local_adj = {}
            for k, v in adj.items():
                arr = list(v)
                if len(arr) > 1:
                    rng.shuffle(arr)
                local_adj[k] = arr
            # Hierholzer from BOS to consume all edges; EOS loops back to BOS
            n_lines = len(local_adj[BOS])
            local_adj[EOS] = [BOS] * n_lines
            stack = [BOS]
            circuit = []
            while stack:
                v = stack[-1]
                nxt_list = local_adj.get(v)
                if nxt_list:
                    stack.append(nxt_list.pop())
                else:
                    circuit.append(stack.pop())
            circuit.reverse()
            # Split circuit by BOS/EOS into lines and count A-B-A
            cur = []
            for tok in circuit:
                if tok == BOS or tok == EOS:
                    if len(cur) >= 3:
                        for i in range(len(cur) - 2):
                            if cur[i] == cur[i + 2] and cur[i] != cur[i + 1]:
                                c += 1
                    cur = []
                else:
                    cur.append(tok)
            if len(cur) >= 3:
                for i in range(len(cur) - 2):
                    if cur[i] == cur[i + 2] and cur[i] != cur[i + 1]:
                        c += 1
        sims[s] = c
    return sims, float(mobility)


def sample_unigram_within_units(unit_lines_map: dict[str, list[list[str]]], rng: np.random.Generator, n_sim: int = 300) -> np.ndarray:
    """Within-unit (paragraph or folio) unigram shuffle preserving exact line lengths."""
    units = []
    for u, tok_lines in unit_lines_map.items():
        pool = [w for t in tok_lines for w in t]
        lens = [len(t) for t in tok_lines]
        if pool:
            units.append((pool, lens))
    sims = np.zeros(n_sim, dtype=float)
    for s in range(n_sim):
        c = 0
        for pool, lens in units:
            arr = list(pool)
            rng.shuffle(arr)
            idx = 0
            for L in lens:
                if L >= 3:
                    for i in range(idx, idx + L - 2):
                        if arr[i] == arr[i + 2] and arr[i] != arr[i + 1]:
                            c += 1
                idx += L
        sims[s] = c
    return sims


def summarize_sim(obs: int, sims: np.ndarray, extra: dict | None = None) -> dict:
    m = float(np.mean(sims))
    sd = float(np.std(sims, ddof=1)) if np.std(sims) > 0 else 1e-9
    z = (obs - m) / sd
    p_emp = float((np.sum(sims >= obs) + 1) / (len(sims) + 1))
    oe = obs / m if m > 0 else 0.0
    out = {
        "obs": int(obs),
        "null_mean": round(m, 2),
        "null_sd": round(sd, 2),
        "oe": round(oe, 4),
        "z": round(float(z), 3),
        "p_emp_ge": round(p_emp, 5),
    }
    if extra:
        out.update(extra)
    return out


def eval_corpus_battery(
    tok_lines: list[list[str]],
    folio_map: dict[str, list[list[str]]],
    para_map: dict[str, list[list[str]]],
    rng: np.random.Generator,
    n_sim: int = 300,
) -> dict:
    obs = count_aba_in_lines(tok_lines)
    corp_m1 = corpus_markov1_expected_aba(tok_lines)
    folio_loto = unit_local_loto_markov1_expected_aba(folio_map)
    para_loto = unit_local_loto_markov1_expected_aba(para_map)

    para_uni = sample_unigram_within_units(para_map, rng, n_sim=n_sim)
    folio_mc = sample_markov1_within_units(folio_map, rng, n_sim=n_sim)
    para_mc = sample_markov1_within_units(para_map, rng, n_sim=n_sim)
    corp_eul, corp_mob = sample_bigram_preserving_eulerian_within_units({"ALL": tok_lines}, rng, n_sim=n_sim)
    folio_eul, folio_mob = sample_bigram_preserving_eulerian_within_units(folio_map, rng, n_sim=n_sim)
    para_eul, para_mob = sample_bigram_preserving_eulerian_within_units(para_map, rng, n_sim=n_sim)

    return {
        "n_lines": len(tok_lines),
        "n_folios": len(folio_map),
        "n_paras": len(para_map),
        "obs_aba": int(obs),
        "corpus_markov1_analytical": {
            "exp": round(corp_m1, 2),
            "oe": round(obs / corp_m1, 4) if corp_m1 > 0 else 0.0,
        },
        "folio_markov1_analytical": {
            "plugin_exp": folio_loto["plugin_exp"],
            "loto_exp": folio_loto["loto_exp"],
            "loto_oe": round(obs / folio_loto["loto_exp"], 4) if folio_loto["loto_exp"] > 0 else 0.0,
        },
        "para_markov1_analytical": {
            "plugin_exp": para_loto["plugin_exp"],
            "loto_exp": para_loto["loto_exp"],
            "loto_oe": round(obs / para_loto["loto_exp"], 4) if para_loto["loto_exp"] > 0 else 0.0,
        },
        "para_unigram_shuffle": summarize_sim(obs, para_uni),
        "folio_markov1_mc": summarize_sim(obs, folio_mc),
        "para_markov1_mc": summarize_sim(obs, para_mc),
        "corpus_exact_bigram_eulerian": summarize_sim(obs, corp_eul, {"branch_mobility": round(corp_mob, 4)}),
        "folio_exact_bigram_eulerian": summarize_sim(obs, folio_eul, {"branch_mobility": round(folio_mob, 4)}),
        "para_exact_bigram_eulerian": summarize_sim(obs, para_eul, {"branch_mobility": round(para_mob, 4)}),
    }


def make_unit_maps(lines: list[dict]):
    tok_lines = [ln["tokens"] for ln in lines]
    fmap = defaultdict(list)
    pmap = defaultdict(list)
    for ln in lines:
        fmap[ln["folio"]].append(ln["tokens"])
        pmap[f"{ln['folio']}_P{ln['para_id']}"].append(ln["tokens"])
    return tok_lines, dict(fmap), dict(pmap)


def make_latin_unit_maps(tok_lines: list[list[str]], para_size: int = 12, folio_size: int = 35):
    fmap = defaultdict(list)
    pmap = defaultdict(list)
    for idx, t in enumerate(tok_lines):
        fmap[f"F{idx // folio_size}"].append(t)
        pmap[f"P{idx // para_size}"].append(t)
    return tok_lines, dict(fmap), dict(pmap)


def run_exp1212() -> dict:
    _, _, zl_meta = parse_ivtff(str(ZL_PATH), exclude_uncertain=True)
    lines = parse_zl_prose_lines_ordered(ZL_PATH)
    it_map = parse_ivtff_loci_map(IT_PATH)

    unanimous = [ln for ln in lines if (ln["folio"], ln["lid"]) in it_map and it_map[(ln["folio"], ln["lid"])]["tokens"] == ln["tokens"]]

    cremma_phys, _ = load_cremma_physical_and_sentence_lines()
    alphita_phys, _ = load_alphita_physical_and_entry_lines()

    rng = np.random.default_rng(1212)
    results = {}

    ms_groups = {
        "MS408_Full_Prose": lines,
        "ZL_IT_Unanimous": unanimous,
        "Currier_A": [ln for ln in lines if zl_meta.get(ln["folio"], {}).get("L") == "A"],
        "Currier_B": [ln for ln in lines if zl_meta.get(ln["folio"], {}).get("L") == "B"],
        "Balneo_Q13": [ln for ln in lines if classify_section_full(zl_meta.get(ln["folio"], {}).get("L", "?"), zl_meta.get(ln["folio"], {}).get("I", "?")) == "Balneo_Q13"],
        "Stars_Q20": [ln for ln in lines if classify_section_full(zl_meta.get(ln["folio"], {}).get("L", "?"), zl_meta.get(ln["folio"], {}).get("I", "?")) == "Stars_Q20"],
        "Herbal_A": [ln for ln in lines if classify_section_full(zl_meta.get(ln["folio"], {}).get("L", "?"), zl_meta.get(ln["folio"], {}).get("I", "?")) == "Herbal_A"],
    }

    for gname, glines in ms_groups.items():
        tl, fm, pm = make_unit_maps(glines)
        results[gname] = eval_corpus_battery(tl, fm, pm, rng, n_sim=200)

    for lname, ltoks in [("CREMMA_15c_Physical", cremma_phys), ("Alphita_15c_Physical", alphita_phys)]:
        tl, fm, pm = make_latin_unit_maps(ltoks)
        results[lname] = eval_corpus_battery(tl, fm, pm, rng, n_sim=200)

    m_full = results["MS408_Full_Prose"]
    res = {
        "experiment": "Exp1212",
        "title": "Paragraph-Local & Folio-Local 1st-Order Markov Audit of MS 408's 2.01x A-B-A Rebound (Exact Bigram-Preserving Eulerian Shuffle & LOTO Markov-1 vs 15c Latin)",
        "delta_vs_prior_exp1197_1206_1208": (
            "Exp1208 tested only corpus-wide 1st-order Markov (293 vs 146.09, 2.006x); "
            "Exp1212 newly applies exact bigram-preserving Eulerian shuffles, LOTO folio/paragraph "
            "Markov-1, and matched-unit 15c Latin controls to separate local vocabulary burstiness "
            "from genuine 2-step non-Markov oscillatory memory."
        ),
        "corpora": results,
        "summary": {
            "ms408_obs_aba": m_full["obs_aba"],
            "ms408_corpus_markov1_exp_oe": [m_full["corpus_markov1_analytical"]["exp"], m_full["corpus_markov1_analytical"]["oe"]],
            "ms408_corpus_exact_bigram_eulerian_mean_oe_z": [
                m_full["corpus_exact_bigram_eulerian"]["null_mean"],
                m_full["corpus_exact_bigram_eulerian"]["oe"],
                m_full["corpus_exact_bigram_eulerian"]["z"],
            ],
            "ms408_folio_exact_bigram_eulerian_mean_oe_z": [
                m_full["folio_exact_bigram_eulerian"]["null_mean"],
                m_full["folio_exact_bigram_eulerian"]["oe"],
                m_full["folio_exact_bigram_eulerian"]["z"],
            ],
            "ms408_para_exact_bigram_eulerian_mean_oe_z": [
                m_full["para_exact_bigram_eulerian"]["null_mean"],
                m_full["para_exact_bigram_eulerian"]["oe"],
                m_full["para_exact_bigram_eulerian"]["z"],
            ],
            "ms408_para_unigram_oe_z": [
                m_full["para_unigram_shuffle"]["oe"],
                m_full["para_unigram_shuffle"]["z"],
            ],
            "cremma_corpus_and_folio_eulerian_oe_z": [
                results["CREMMA_15c_Physical"]["corpus_exact_bigram_eulerian"]["oe"],
                results["CREMMA_15c_Physical"]["corpus_exact_bigram_eulerian"]["z"],
                results["CREMMA_15c_Physical"]["folio_exact_bigram_eulerian"]["oe"],
                results["CREMMA_15c_Physical"]["folio_exact_bigram_eulerian"]["z"],
            ],
            "alphita_corpus_and_folio_eulerian_oe_z": [
                results["Alphita_15c_Physical"]["corpus_exact_bigram_eulerian"]["oe"],
                results["Alphita_15c_Physical"]["corpus_exact_bigram_eulerian"]["z"],
                results["Alphita_15c_Physical"]["folio_exact_bigram_eulerian"]["oe"],
                results["Alphita_15c_Physical"]["folio_exact_bigram_eulerian"]["z"],
            ],
        },
        "historical_plaintext_words_claimed": 0,
    }
    OUT_PATH.write_text(json.dumps(res, indent=2, ensure_ascii=False) + "\n")
    return res


if __name__ == "__main__":
    out = run_exp1212()
    print(json.dumps(out["summary"], indent=2, ensure_ascii=False))
