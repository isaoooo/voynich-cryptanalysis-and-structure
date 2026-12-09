#!/usr/bin/env python3
"""
Exp1121: Paleographic 1-Glyph Collapse & Independent Non-EVA Transcriptions (FG, CD)
Minimal DFA (DAWG) Confound Audit + Minimal DFA Lattice Topology Anatomy
====================================================================================
Tests the critical paleographic confound raised against Exp1119's Minimal DFA
compression (MS 408 Q20 Core |Q|=119 vs 11 real natural languages 309-403):
  In Exp935, collapsing EVA multi-character ligatures (`cth/ckh/cph/cfh/ch/sh/ii/ee`)
  into single paleographic glyphs erased the apparent 1.98x Lev=1 density excess
  over Latin (collapsing it to 1.00x). Does Exp1119's Minimal DFA compression also
  collapse under Paleographic 1-glyph encoding or independent non-EVA alphabets
  (Friedman Study Group FG2a-n and Prescott Currier CD2a-n)?

Part 1 — Strict Confound Elimination (Exact Type-Count & Exact Length-Histogram Match):
  1A. MS 408 Q20 Core (f>=5) under Raw EVA vs Exp935 Paleographic 1-Glyph Collapse
      vs exact post-collapse length-histogram-matched 5 real languages
      (UD_Latin_Medieval, UD_Old_Italian, UD_German, UD_Finnish, ZH_Bencao_Pinyin_1to2Char)
      + Char-Shuffled & Core3Gram WFSA controls.
  1B. Independent Non-EVA FG2a-n (Q20 Core f>=5) vs exact FG-length-matched 5 natural languages.
  1C. Independent Non-EVA CD2a-n (CD-covered folios Core f>=5, matched folio-for-folio
      against ZL Paleo 1-Glyph on the exact same CD folios) vs exact
      CD-length-matched 5 natural languages.

Part 2 — Minimal DFA Lattice Topology Anatomy:
  Compares Raw EVA (|Q|=119) & Paleo 1-Glyph MS 408 Q20 Core against Latin, Old Italian,
  German, Finnish, Pinyin, and Core3Gram WFSA on:
    - Depth-wise state width profile (peak width, peak depth, width@d=0..max)
    - Bottleneck / articulation state concentration (states carrying >=10% of paths, top-3 path shares)
    - Forward-Trie vs Reversed-Trie confluence asymmetry (prefix vs suffix sharing)
    - In-degree / out-degree branching geometry.

Zero historical plaintext words are claimed.
"""
from __future__ import annotations

import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from ivtff_parser import parse_ivtff
from exp935_paleographic_1glyph_collapse_of_623_atomic_lev1_giant_web import to_paleo_1glyph
from exp1112_corpora_full_inventory_and_multilingual_fp8_map import parse_conllu
from exp1119_ms408_core_minimal_dfa_dawg_mdl_vs_natural_languages import (
    compute_minimal_dfa_mdl,
    match_length_histogram,
    load_pinyin_map,
)

CORP_DIR = ROOT / "local_data" / "corpora_full"
COMPLETE_11_Q20 = {"f103", "f104", "f105", "f106", "f107", "f108", "f111", "f112", "f113", "f114", "f115"}


def _build_trie_node_count(words: list[str]) -> int:
    root: dict[str, dict] = {}
    n_nodes = 1
    for w in words:
        cur = root
        for ch in w:
            if ch not in cur:
                cur[ch] = {}
                n_nodes += 1
            cur = cur[ch]
    return n_nodes


def analyze_minimal_dfa_topology(words: list[str]) -> dict:
    """
    Build exact Myhill-Nerode Minimal DFA (DAWG) for a finite language and
    extract full lattice topology:
      - |Q|, |E|, |Sigma|, Trie_fwd, Trie_rev, prefix/suffix compression ratios
      - Depth-wise state width (BFS shortest-path depth from start)
      - Path-throughflow bottleneck states (fraction of accepted words passing through each state)
      - In-degree & out-degree distributions
    """
    words_uniq = sorted(set(words))
    # 1. Build trie
    children: list[dict[str, int]] = [{}]
    is_acc: list[bool] = [False]
    for w in words_uniq:
        u = 0
        for ch in w:
            if ch not in children[u]:
                children[u][ch] = len(children)
                children.append({})
                is_acc.append(False)
            u = children[u][ch]
        is_acc[u] = True

    # 2. Iterative post-order bottom-up Myhill-Nerode right-language minimization
    order = []
    stack = [(0, False)]
    while stack:
        u, visited = stack.pop()
        if visited:
            order.append(u)
        else:
            stack.append((u, True))
            for v in children[u].values():
                stack.append((v, False))

    sig_to_id: dict[tuple, int] = {}
    node_to_min: list[int] = [-1] * len(children)
    dfa_edges: dict[int, dict[str, int]] = {}
    dfa_acc: dict[int, bool] = {}

    for u in order:
        trans = tuple(sorted((ch, node_to_min[v]) for ch, v in children[u].items()))
        sig = (is_acc[u], trans)
        sid = sig_to_id.get(sig)
        if sid is None:
            sid = len(sig_to_id)
            sig_to_id[sig] = sid
            dfa_edges[sid] = dict(trans)
            dfa_acc[sid] = is_acc[u]
        node_to_min[u] = sid

    start_id = node_to_min[0]
    n_states = len(sig_to_id)

    # 3. Shortest depth from start via BFS
    depth: dict[int, int] = {start_id: 0}
    queue = [start_id]
    while queue:
        u = queue.pop(0)
        for v in dfa_edges[u].values():
            if v not in depth:
                depth[v] = depth[u] + 1
                queue.append(v)

    width_by_depth_c = Counter(depth.values())
    max_d = max(width_by_depth_c.keys()) if width_by_depth_c else 0
    width_profile = [int(width_by_depth_c.get(d, 0)) for d in range(max_d + 1)]
    peak_width = max(width_profile) if width_profile else 0
    peak_depth = width_profile.index(peak_width) if width_profile else 0

    # 4. Path-throughflow per state (trace all accepted words through Minimal DFA)
    state_visits = Counter()
    for w in words_uniq:
        u = start_id
        state_visits[u] += 1
        for ch in w:
            u = dfa_edges[u][ch]
            state_visits[u] += 1

    n_w = max(len(words_uniq), 1)
    interior_shares = []
    for sid, cnt in state_visits.items():
        if sid == start_id:
            continue
        if len(dfa_edges[sid]) == 0:
            continue
        interior_shares.append((sid, cnt / n_w, depth.get(sid, -1)))
    interior_shares.sort(key=lambda x: x[1], reverse=True)
    n_ge_10pct = sum(1 for _, sh, _ in interior_shares if sh >= 0.10)
    n_ge_20pct = sum(1 for _, sh, _ in interior_shares if sh >= 0.20)
    top5_bottlenecks = [
        {"state_id": sid, "path_share": round(sh, 4), "depth": dp}
        for sid, sh, dp in interior_shares[:5]
    ]
    top3_sum = sum(sh for _, sh, _ in interior_shares[:3])

    # 5. In-degree & out-degree stats
    in_deg = Counter()
    out_deg = Counter()
    for u, ed in dfa_edges.items():
        out_deg[u] = len(ed)
        for v in ed.values():
            in_deg[v] += 1
    in_vals = [in_deg[s] for s in range(n_states) if s != start_id]
    out_vals = [out_deg[s] for s in range(n_states) if out_deg[s] > 0]

    # 6. Prefix-sharing (Forward Trie) vs Suffix-sharing (Reversed Trie)
    trie_fwd = len(children)
    trie_rev = _build_trie_node_count([w[::-1] for w in words_uniq])
    total_chars = sum(len(w) for w in words_uniq)
    pref_saved = (total_chars + 1 - trie_fwd) / max(total_chars, 1)
    suf_saved = (total_chars + 1 - trie_rev) / max(total_chars, 1)
    suf_over_pref = suf_saved / max(pref_saved, 1e-9)

    base = compute_minimal_dfa_mdl(words_uniq)
    return {
        **base,
        "trie_fwd_nodes": trie_fwd,
        "trie_rev_nodes": trie_rev,
        "prefix_merge_savings": round(pref_saved, 4),
        "suffix_merge_savings": round(suf_saved, 4),
        "suffix_to_prefix_merge_ratio": round(suf_over_pref, 4),
        "width_by_depth": width_profile,
        "peak_width": peak_width,
        "peak_depth": peak_depth,
        "mean_in_deg_nonstart": round(float(np.mean(in_vals)) if in_vals else 0.0, 3),
        "max_in_deg": int(max(in_vals)) if in_vals else 0,
        "mean_out_deg_nonterminal": round(float(np.mean(out_vals)) if out_vals else 0.0, 3),
        "max_out_deg": int(max(out_vals)) if out_vals else 0,
        "n_interior_bottleneck_ge10pct": n_ge_10pct,
        "n_interior_bottleneck_ge20pct": n_ge_20pct,
        "top3_interior_path_share_sum": round(top3_sum, 4),
        "top5_interior_bottlenecks": top5_bottlenecks,
    }


def gen_core3gram_wfsa_core(tokens_for_core: list[str], ref_hist: Counter, rng: np.random.Generator) -> list[str]:
    cnt = Counter(tokens_for_core)
    core_next = defaultdict(Counter)
    for w in tokens_for_core:
        if cnt[w] >= 5:
            s = f"^^{w}$"
            for i in range(2, len(s)):
                core_next[s[i - 2:i]][s[i]] += 1
    wfsa_tbl = {
        c2: (list(ctr.keys()), np.array(list(ctr.values()), dtype=float) / sum(ctr.values()))
        for c2, ctr in core_next.items()
    }
    wfsa_cands = Counter()
    max_len = max(ref_hist.keys()) if ref_hist else 10
    for _ in range(30000):
        s = "^^"
        while len(s) - 2 < max_len + 1:
            c2 = s[-2:]
            if c2 not in wfsa_tbl:
                break
            chs, ps = wfsa_tbl[c2]
            ch = chs[int(rng.choice(len(chs), p=ps))]
            if ch == "$":
                w = s[2:]
                if 1 <= len(w) <= max_len:
                    wfsa_cands[w] += 1
                break
            s += ch
    sel, _ = match_length_histogram(wfsa_cands, ref_hist)
    return sel


def parse_tokens_clean(path: Path, folio_filter=None, allow_digits: bool = False) -> tuple[list[str], set[str]]:
    lines, _, _ = parse_ivtff(str(path), exclude_uncertain=True)
    pat = re.compile(r"^[A-Za-z0-9]+$") if allow_digits else re.compile(r"^[a-z]+$")
    toks = []
    folios = set()
    for ln in lines:
        if ln.locus_class != "P":
            continue
        if folio_filter is not None and not folio_filter(ln):
            continue
        folios.add(ln.folio)
        for t in ln.tokens:
            w = t.word.strip()
            if w and pat.match(w):
                toks.append(w)
    return toks, folios


def load_natlang_counters() -> dict[str, Counter]:
    counters: dict[str, Counter] = {}
    for lname, fname in [
        ("UD_Latin_Medieval", "latin_medieval.conllu"),
        ("UD_Old_Italian", "italian_old.conllu"),
        ("UD_German", "german.conllu"),
        ("UD_Finnish", "finnish.conllu"),
    ]:
        fpath = CORP_DIR / fname
        p = parse_conllu(fpath, max_keep=80000)
        counters[lname] = Counter(w for w in p["forms"] if w.isalpha())

    pmap = load_pinyin_map()
    raw_bc = (CORP_DIR / "bencao_gangmu.txt").read_text(encoding="utf-8", errors="ignore")[:250000]
    zh_seqs = re.findall(r"[\u4e00-\u9fff]+", raw_bc)
    py_cnt = Counter()
    for seq in zh_seqs:
        for i in range(len(seq)):
            p1 = pmap.get(seq[i])
            if p1:
                py_cnt[p1] += 1
            if i + 1 < len(seq):
                p2 = pmap.get(seq[i + 1])
                if p1 and p2:
                    py_cnt[p1 + p2] += 1
    counters["ZH_Bencao_Pinyin_1to2Char"] = py_cnt
    return counters


def eval_regime_vs_natlangs(
    regime_name: str,
    target_core: list[str],
    natlang_counters: dict[str, Counter],
    rng: np.random.Generator,
    wfsa_source_tokens: list[str] | None = None,
) -> dict:
    hist = Counter(len(w) for w in target_core)
    target_res = analyze_minimal_dfa_topology(target_core)

    # Within-word char-shuffled control preserving exact length histogram
    shuf_core = []
    seen_shuf = set()
    for w in target_core:
        chs = list(w)
        for _ in range(40):
            rng.shuffle(chs)
            nw = "".join(chs)
            if nw not in seen_shuf:
                seen_shuf.add(nw)
                shuf_core.append(nw)
                break
        else:
            shuf_core.append(w)
    shuf_res = analyze_minimal_dfa_topology(shuf_core)

    results = {
        regime_name: target_res,
        "Ctrl_CharShuffled": shuf_res,
    }
    if wfsa_source_tokens is not None:
        wfsa_core = gen_core3gram_wfsa_core(wfsa_source_tokens, hist, rng)
        results["Synth_Core3Gram_WFSA"] = analyze_minimal_dfa_topology(wfsa_core)

    nat_states = []
    nat_mdls = []
    for lname, fc in natlang_counters.items():
        matched, ex_ok = match_length_histogram(fc, hist)
        res = analyze_minimal_dfa_topology(matched)
        res["exact_hist_match"] = ex_ok
        results[lname] = res
        nat_states.append(res["min_dfa_states"])
        nat_mdls.append(res["mdl_bits_per_type"])

    alphabetic_states = [results[k]["min_dfa_states"] for k in natlang_counters if not k.startswith("ZH_")]
    return {
        "n_target_types": len(target_core),
        "total_chars": sum(len(w) for w in target_core),
        "mean_word_len": round(sum(len(w) for w in target_core) / max(len(target_core), 1), 3),
        "length_histogram": {str(k): int(v) for k, v in sorted(hist.items())},
        "target_dfa_states": target_res["min_dfa_states"],
        "natlang_5_mean_states": round(float(np.mean(nat_states)), 2),
        "alphabetic_4_mean_states": round(float(np.mean(alphabetic_states)), 2),
        "ratio_alphabetic4_over_target": round(float(np.mean(alphabetic_states)) / max(target_res["min_dfa_states"], 1), 3),
        "ratio_pinyin_over_target": round(results["ZH_Bencao_Pinyin_1to2Char"]["min_dfa_states"] / max(target_res["min_dfa_states"], 1), 3),
        "target_mdl_b_per_type": target_res["mdl_bits_per_type"],
        "natlang_5_mean_mdl": round(float(np.mean(nat_mdls)), 2),
        "systems": results,
    }


def run_exp1121() -> dict:
    print("=== Exp1121: Paleographic 1-Glyph & Non-EVA (FG/CD) Minimal DFA Confound Audit + Topology ===")
    rng = np.random.default_rng(1121)
    natlang_counters = load_natlang_counters()

    # 1A: ZL Q20 Core (Raw EVA vs Exp935 Paleographic 1-Glyph)
    zl_q20_toks, _ = parse_tokens_clean(
        ROOT / "data/ZL3b-n.txt",
        lambda ln: ln.section == "S" and ln.quire == "T" and ln.folio[:-1] in COMPLETE_11_Q20,
        allow_digits=False,
    )
    zl_q20_core = [w for w, f in Counter(zl_q20_toks).most_common() if f >= 5]
    zl_q20_paleo_toks = [to_paleo_1glyph(w) for w in zl_q20_toks]
    zl_q20_paleo_core = [w for w, f in Counter(zl_q20_paleo_toks).most_common() if f >= 5]
    # Also exact 332-type direct 1-glyph collapse
    zl_q20_paleo_332 = sorted(set(to_paleo_1glyph(w) for w in zl_q20_core))

    reg_eva = eval_regime_vs_natlangs("MS408_Q20_RawEVA", zl_q20_core, natlang_counters, rng, wfsa_source_tokens=zl_q20_toks)
    reg_paleo = eval_regime_vs_natlangs("MS408_Q20_Paleo1Glyph", zl_q20_paleo_332, natlang_counters, rng, wfsa_source_tokens=zl_q20_paleo_toks)

    # 1B: FG2a-n (Friedman Study Group Non-EVA) on Q20 (same complete 11 folios)
    fg_q20_toks, _ = parse_tokens_clean(
        ROOT / "data/transcriptions/FG2a-n.txt",
        lambda ln: ln.folio[:-1] in COMPLETE_11_Q20,
        allow_digits=True,
    )
    fg_q20_core = [w for w, f in Counter(fg_q20_toks).most_common() if f >= 5]
    reg_fg = eval_regime_vs_natlangs("MS408_Q20_FG_NonEVA", fg_q20_core, natlang_counters, rng)

    # 1C: CD2a-n (Currier Non-EVA) on CD-covered folios (folio-matched ZL Paleo control)
    cd_toks, cd_folios = parse_tokens_clean(ROOT / "data/transcriptions/CD2a-n.txt", allow_digits=True)
    cd_core = [w for w, f in Counter(cd_toks).most_common() if f >= 5]
    zl_cd_toks, _ = parse_tokens_clean(ROOT / "data/ZL3b-n.txt", lambda ln: ln.folio in cd_folios, allow_digits=False)
    zl_cd_paleo_core = [w for w, f in Counter(to_paleo_1glyph(w) for w in zl_cd_toks).most_common() if f >= 5]
    reg_cd = eval_regime_vs_natlangs("MS408_CDFolios_CurrierCD", cd_core, natlang_counters, rng)
    reg_zl_cd_paleo = eval_regime_vs_natlangs("MS408_CDFolios_ZLPaleo", zl_cd_paleo_core, natlang_counters, rng)

    for label, reg in [
        ("1A-RawEVA (Q20)", reg_eva),
        ("1A-Paleo1Glyph (Q20, exact 332 mapped)", reg_paleo),
        ("1B-FG_NonEVA (Q20)", reg_fg),
        ("1C-Currier_CD (CD-folios)", reg_cd),
        ("1C-ZL_Paleo (CD-folios)", reg_zl_cd_paleo),
    ]:
        print(
            f"\n[{label}] n={reg['n_target_types']} ch={reg['total_chars']} meanLen={reg['mean_word_len']} "
            f"| Alpha4/MS408={reg['ratio_alphabetic4_over_target']:.2f}x | Pinyin/MS408={reg['ratio_pinyin_over_target']:.2f}x"
        )
        for sname, s in reg["systems"].items():
            print(
                f"  {sname:28s}: |Sig|={s['alphabet_size']:2d} |Q|={s['min_dfa_states']:3d} |E|={s['min_dfa_edges']:3d} "
                f"Comp={s['trie_to_dfa_compression']:4.2f}x MDL={s['mdl_bits_per_type']:4.1f}b/t | "
                f"PeakW={s['peak_width']:3d}@d{s['peak_depth']} Top3Bot={s['top3_interior_path_share_sum']:.2f} "
                f"Suf/Pref={s['suffix_to_prefix_merge_ratio']:.2f} InDeg={s['mean_in_deg_nonstart']:.2f}(max{s['max_in_deg']})"
            )

    paleo_survives = (
        reg_paleo["target_dfa_states"] < reg_paleo["systems"]["ZH_Bencao_Pinyin_1to2Char"]["min_dfa_states"]
        and reg_paleo["ratio_alphabetic4_over_target"] >= 1.8
    )
    fg_survives = reg_fg["ratio_alphabetic4_over_target"] >= 1.8
    cd_survives = reg_cd["ratio_alphabetic4_over_target"] >= 1.8

    summary = {
        "eva_q20_states": reg_eva["target_dfa_states"],
        "eva_q20_alphabetic4_ratio": reg_eva["ratio_alphabetic4_over_target"],
        "paleo_1glyph_q20_n_types": reg_paleo["n_target_types"],
        "paleo_1glyph_q20_fge5_n_types": len(zl_q20_paleo_core),
        "paleo_1glyph_q20_states": reg_paleo["target_dfa_states"],
        "paleo_1glyph_q20_mean_len": reg_paleo["mean_word_len"],
        "paleo_1glyph_alphabetic4_ratio": reg_paleo["ratio_alphabetic4_over_target"],
        "paleo_1glyph_pinyin_ratio": reg_paleo["ratio_pinyin_over_target"],
        "paleo_1glyph_survives_confound": paleo_survives,
        "fg_q20_n_types": reg_fg["n_target_types"],
        "fg_q20_states": reg_fg["target_dfa_states"],
        "fg_q20_alphabetic4_ratio": reg_fg["ratio_alphabetic4_over_target"],
        "fg_survives_confound": fg_survives,
        "cd_n_types": reg_cd["n_target_types"],
        "cd_states": reg_cd["target_dfa_states"],
        "cd_alphabetic4_ratio": reg_cd["ratio_alphabetic4_over_target"],
        "cd_survives_confound": cd_survives,
        "verdict": (
            "CONFOUND_REFUTED_COMPRESSION_IS_PALEOGRAPHIC_AND_TRANSCRIPTION_INVARIANT"
            if (paleo_survives and fg_survives and cd_survives)
            else "PARTIAL_OR_CONFOUNDED"
        ),
    }
    print(f"\n[Exp1121 Verdict] {summary['verdict']}")
    print(
        f"  RawEVA Q20: |Q|={summary['eva_q20_states']} (Alpha4={summary['eva_q20_alphabetic4_ratio']:.2f}x) | "
        f"Paleo1Glyph Q20: |Q|={summary['paleo_1glyph_q20_states']} (Alpha4={summary['paleo_1glyph_alphabetic4_ratio']:.2f}x, Pinyin={summary['paleo_1glyph_pinyin_ratio']:.2f}x) | "
        f"FG Q20: |Q|={summary['fg_q20_states']} ({summary['fg_q20_alphabetic4_ratio']:.2f}x) | "
        f"CD: |Q|={summary['cd_states']} ({summary['cd_alphabetic4_ratio']:.2f}x)"
    )

    out = {
        "experiment": "Exp1121",
        "title": "Paleographic 1-Glyph Collapse & Non-EVA (FG, CD) Minimal DFA Confound Audit + Lattice Topology",
        "part1_and_part2_regimes": {
            "1A_Q20_RawEVA": reg_eva,
            "1A_Q20_Paleo1Glyph": reg_paleo,
            "1B_Q20_FG_NonEVA": reg_fg,
            "1C_CDFolios_CurrierCD": reg_cd,
            "1C_CDFolios_ZLPaleo": reg_zl_cd_paleo,
        },
        "summary": summary,
        "historical_plaintext_words_claimed": 0,
    }
    out_path = ROOT / "results/exp1121_paleo_1glyph_and_non_eva_minimal_dfa_topology_audit.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved -> {out_path.relative_to(ROOT)}")
    return out


if __name__ == "__main__":
    run_exp1121()
