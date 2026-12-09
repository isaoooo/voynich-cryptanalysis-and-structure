#!/usr/bin/env python3
"""
Exp1119: Minimal Deterministic Finite Automaton (Minimal DFA / DAWG) Lattice & MDL Description
Length of MS 408 Core (f>=5, n=332 types) vs Strict Type-Count & Word-Length-Histogram-Matched
Natural-Language Cores and Synthetic Slot/WFSA Cores.

Protocol:
  - Extracts MS 408 Stars Q20 Core (f>=5) vocabulary (exact n=332 types) and its exact word-length
    histogram H_ref.
  - Computes the exact Myhill-Nerode Minimal DFA (DAWG) via bottom-up canonical signature
    minimization on the Trie:
      * Trie states, Minimal DFA states |Q|, Minimal DFA edges |E|,
      * Avg branching factor |E|/|Q_non_sink|, Compression ratio Trie/|Q|, Chars per state,
      * Exact 2-part Graph MDL description length:
          MDL_bits = |Q|*(1 + log2(|Sigma|+1)) + |E|*(log2(|Sigma|) + log2(|Q|))
        reported as MDL bits/type, MDL bits/char, and MDL compression ratio vs log2(|Sigma|).
  - Strict Length-Histogram Control:
      * Every natural-language corpus in local_data/corpora_full/ (Medieval Latin, Celsus Latin,
        Old Italian, German, Finnish, Turkish, Ancient Greek, Old Slavonic, Gothic, Hebrew,
        Persian, and Romanized Chinese Bencao Pinyin) is matched to the EXACT same type count
        (n=332) AND EXACT same word-length histogram H_ref by selecting the highest-frequency
        words of each length L from the full corpus!
      * Also tests MS 408 Herbal-A Core (f>=5) and Balneo Q13 Core (f>=5) against length-matched
        Medieval Latin & Old Italian cores, PLUS 3 synthetic length-matched controls:
        (1) 3-Slot Volvelle Table Core, (2) Core-3-gram WFSA Core, (3) Within-Word Char-Shuffled Q20 Core.

Zero historical plaintext words are claimed.
"""
import json
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from ivtff_parser import parse_ivtff
from exp826_constructive_simulation_v5_hybrid_llullian_computus_volvelle import extract_volvelle_108
from exp1112_corpora_full_inventory_and_multilingual_fp8_map import parse_conllu, parse_xml_latin, parse_zh_text

CORP_DIR = ROOT / "local_data" / "corpora_full"
OUT_JSON = ROOT / "results" / "exp1119_ms408_core_minimal_dfa_dawg_mdl_vs_natural_languages.json"


def compute_minimal_dfa_mdl(words: list[str]) -> dict:
    """
    Build exact Trie and Myhill-Nerode Minimal DFA (DAWG) for a finite set of words.
    Returns exact state/edge counts, branching, compression, and MDL description length.
    """
    uniq = sorted(set(words))
    n_types = len(uniq)
    if n_types == 0:
        return {}

    alphabet = sorted(set("".join(uniq)))
    sigma = max(len(alphabet), 2)
    total_chars = sum(len(w) for w in uniq)
    avg_len = total_chars / n_types

    # 1. Build Trie
    children: list[dict[str, int]] = [{}]
    is_term: list[bool] = [False]
    for w in uniq:
        u = 0
        for ch in w:
            nxt = children[u].get(ch)
            if nxt is None:
                nxt = len(children)
                children[u][ch] = nxt
                children.append({})
                is_term.append(False)
            u = nxt
        is_term[u] = True

    trie_states = len(children)
    trie_edges = trie_states - 1

    # 2. Post-order bottom-up Myhill-Nerode minimization (exact DAWG for acyclic Trie)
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
    node_to_min: list[int] = [-1] * trie_states
    min_edges_map: dict[int, dict[str, int]] = {}
    min_term_map: dict[int, bool] = {}

    for u in order:
        trans_sig = tuple(sorted((ch, node_to_min[v]) for ch, v in children[u].items()))
        sig = (is_term[u], trans_sig)
        mid = sig_to_id.get(sig)
        if mid is None:
            mid = len(sig_to_id)
            sig_to_id[sig] = mid
            min_edges_map[mid] = dict(trans_sig)
            min_term_map[mid] = is_term[u]
        node_to_min[u] = mid

    q_states = len(sig_to_id)
    e_edges = sum(len(d) for d in min_edges_map.values())
    non_sink = sum(1 for d in min_edges_map.values() if len(d) > 0)
    avg_branch = e_edges / max(non_sink, 1)

    # Exact 2-part Graph MDL in bits:
    # Each state: 1 bit (terminal flag) + log2(sigma+1) bits (out-degree)
    # Each edge: log2(sigma) bits (label) + log2(q_states) bits (target state)
    mdl_bits = q_states * (1.0 + math.log2(sigma + 1)) + e_edges * (math.log2(sigma) + math.log2(max(q_states, 2)))
    # Also compute prefix-free uniform-index MDL (comparing raw string encoding vs DFA encoding)
    raw_bits = total_chars * math.log2(sigma)
    mdl_bits_per_type = mdl_bits / n_types
    mdl_bits_per_char = mdl_bits / max(total_chars, 1)
    mdl_ratio_vs_raw = mdl_bits / max(raw_bits, 1e-9)

    return {
        "n_types": n_types,
        "total_chars": total_chars,
        "avg_len": round(avg_len, 3),
        "alphabet_size": sigma,
        "trie_states": trie_states,
        "trie_edges": trie_edges,
        "min_dfa_states": q_states,
        "min_dfa_edges": e_edges,
        "avg_branching": round(avg_branch, 3),
        "trie_to_dfa_compression": round(trie_states / max(q_states, 1), 3),
        "chars_per_dfa_state": round(total_chars / max(q_states, 1), 3),
        "mdl_total_bits": round(mdl_bits, 1),
        "mdl_bits_per_type": round(mdl_bits_per_type, 2),
        "mdl_bits_per_char": round(mdl_bits_per_char, 3),
        "raw_bits_per_char": round(math.log2(sigma), 3),
        "mdl_ratio_vs_raw": round(mdl_ratio_vs_raw, 3),
    }


def match_length_histogram(freq_counter: Counter, ref_hist: Counter) -> tuple[list[str], bool]:
    """
    Select highest-frequency word types matching the exact target length histogram ref_hist.
    Returns (selected_words, exact_match_bool).
    """
    by_len = defaultdict(list)
    for w, c in freq_counter.most_common():
        by_len[len(w)].append(w)

    selected = []
    exact = True
    for L, need in sorted(ref_hist.items()):
        avail = by_len.get(L, [])
        if len(avail) >= need:
            selected.extend(avail[:need])
        else:
            selected.extend(avail)
            exact = False
    return selected, exact


def load_pinyin_map() -> dict[str, str]:
    """Load Hanzi -> ASCII pinyin (tone-stripped) from local_data/corpora_full/pinyin_data.txt or Unihan_Readings.txt."""
    pmap = {}
    p_file = CORP_DIR / "pinyin_data.txt"
    if p_file.exists():
        for line in p_file.read_text(encoding="utf-8", errors="ignore").splitlines():
            m = re.match(r"U\+([0-9A-F]+):\s*([a-zA-Z\u00c0-\u024f]+)", line)
            if m:
                ch = chr(int(m.group(1), 16))
                py = re.sub(r"[^a-z]", "", m.group(2).lower())
                if py:
                    pmap[ch] = py
    if len(pmap) < 3000 and (CORP_DIR / "Unihan_Readings.txt").exists():
        for line in (CORP_DIR / "Unihan_Readings.txt").read_text(encoding="utf-8", errors="ignore").splitlines():
            if "\tkMandarin\t" in line:
                parts = line.split("\t")
                if len(parts) >= 3 and parts[0].startswith("U+"):
                    ch = chr(int(parts[0][2:], 16))
                    # strip diacritics roughly via ascii fallback
                    raw_py = parts[2].split()[0].lower()
                    # simple tone vowel map
                    trans = str.maketrans("āáǎàēéěèīíǐìōóǒòūúǔùǖǘǚǜü", "aaaaeeeeiiiioooouuuuvvvvv")
                    py = re.sub(r"[^a-z]", "", raw_py.translate(trans))
                    if py and ch not in pmap:
                        pmap[ch] = py
    return pmap


def run_exp1119() -> dict:
    print("=== Exp1119: Minimal DFA (DAWG) Lattice & MDL of MS 408 Core (f>=5) vs Length-Matched Natural Languages ===")
    lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)

    complete_11 = {"f103", "f104", "f105", "f106", "f107", "f108", "f111", "f112", "f113", "f114", "f115"}
    q20_ws, herbal_a_ws, balneo_ws, all_p_ws = [], [], [], []
    for r in lines:
        if r.locus_class != "P":
            continue
        ws = [t.word for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
        if not ws:
            continue
        all_p_ws.extend(ws)
        if r.section == "S" and r.quire == "T" and r.folio[:-1] in complete_11:
            q20_ws.extend(ws)
        elif r.section == "H" and r.language == "A":
            herbal_a_ws.extend(ws)
        elif r.section == "B":
            balneo_ws.extend(ws)

    q20_cnt = Counter(q20_ws)
    q20_core = [w for w, c in q20_cnt.most_common() if c >= 5]  # 332 types!
    ref_hist = Counter(len(w) for w in q20_core)
    ha_core = [w for w, c in Counter(herbal_a_ws).most_common() if c >= 5]
    ba_core = [w for w, c in Counter(balneo_ws).most_common() if c >= 5]

    print(f"  MS408 Q20 Core (f>=5): n={len(q20_core)} types | len_hist={dict(sorted(ref_hist.items()))}")
    print(f"  MS408 Herbal-A Core (f>=5): n={len(ha_core)} types | Balneo Q13 Core (f>=5): n={len(ba_core)} types")

    part1_matched = {}

    def eval_entry(name: str, source_class: str, wlist: list[str], exact_match: bool = True) -> dict:
        m = compute_minimal_dfa_mdl(wlist)
        m["source_class"] = source_class
        m["exact_hist_match"] = exact_match
        part1_matched[name] = m
        print(
            f"  {name:32s} | n={m['n_types']:3d} ch={m['total_chars']:4d} |Sig|={m['alphabet_size']:2d} | "
            f"Trie={m['trie_states']:4d} -> DFA |Q|={m['min_dfa_states']:3d} |E|={m['min_dfa_edges']:3d} "
            f"(Comp={m['trie_to_dfa_compression']:4.2f}x, Br={m['avg_branching']:.2f}, ch/Q={m['chars_per_dfa_state']:4.2f}) | "
            f"MDL={m['mdl_bits_per_type']:5.1f} b/type ({m['mdl_bits_per_char']:.2f} b/ch, ratio={m['mdl_ratio_vs_raw']:.3f})"
        )
        return m

    print("\n--- PART 1: EXACT TYPE-COUNT (n=332) & WORD-LENGTH-HISTOGRAM MATCHED COMPARISON ---")
    ms_q20_m = eval_entry("MS408_StarsQ20_Core_fge5", "MS408_GroundTruth", q20_core, True)

    # Synthetic length-matched controls (n=332, exact ref_hist)
    rng = np.random.default_rng(11190)

    # 1. Char-Shuffled Q20 Core (destroys phonotactics, preserves n, length hist, char freqs)
    shuf_core = []
    seen_shuf = set()
    for w in q20_core:
        chs = list(w)
        for _ in range(30):
            rng.shuffle(chs)
            nw = "".join(chs)
            if nw not in seen_shuf:
                seen_shuf.add(nw)
                shuf_core.append(nw)
                break
        else:
            shuf_core.append(w)
    eval_entry("Ctrl_CharShuffled_Q20_Core", "Synthetic_Negative_Control", shuf_core, True)

    # 2. 3-Slot Volvelle Table Core (generated from 18x72x18 rings, matched to ref_hist)
    r1_set, r2_set, r3_set, _ = extract_volvelle_108(all_p_ws, 18, 72, 18)
    r1_l = [""] + sorted([p for p in r1_set if p])
    r2_l = sorted([s for s in r2_set if s])
    r3_l = [""] + sorted([s for s in r3_set if s])
    slot_cands = Counter()
    for p in r1_l[:10]:
        for s in r2_l[:25]:
            for u in r3_l[:10]:
                w = p + s + u
                if 1 <= len(w) <= 10:
                    slot_cands[w] += 1
    slot_matched, slot_ok = match_length_histogram(slot_cands, ref_hist)
    eval_entry("Synth_3Slot_Volvelle_Core", "Synthetic_Slot_Table", slot_matched, slot_ok)

    # 3. Core Char-3-gram WFSA sampled Core (n=332, exact ref_hist)
    core_next = defaultdict(Counter)
    for w in q20_ws:
        if q20_cnt[w] >= 5:
            s = f"^^{w}$"
            for i in range(2, len(s)):
                core_next[s[i - 2:i]][s[i]] += 1
    wfsa_tbl = {c2: (list(ctr.keys()), np.array(list(ctr.values()), dtype=float) / sum(ctr.values())) for c2, ctr in core_next.items()}
    wfsa_cands = Counter()
    for _ in range(25000):
        s = "^^"
        while len(s) - 2 < 10:
            c2 = s[-2:]
            if c2 not in wfsa_tbl:
                break
            chs, ps = wfsa_tbl[c2]
            ch = chs[int(rng.choice(len(chs), p=ps))]
            if ch == "$":
                w = s[2:]
                if 1 <= len(w) <= 10:
                    wfsa_cands[w] += 1
                break
            s += ch
    wfsa_matched, wfsa_ok = match_length_histogram(wfsa_cands, ref_hist)
    eval_entry("Synth_Core3Gram_WFSA_Core", "Synthetic_WFSA_Core", wfsa_matched, wfsa_ok)

    # Natural-language length-matched cores from local_data/corpora_full/
    nat_dfa_states = []
    nat_mdl_bpt = []
    lang_counters = {}
    if CORP_DIR.exists():
        conllu_specs = [
            ("UD_Latin_Medieval", "latin_medieval.conllu"),
            ("UD_Old_Italian", "italian_old.conllu"),
            ("UD_German", "german.conllu"),
            ("UD_Finnish", "finnish.conllu"),
            ("UD_Turkish", "turkish.conllu"),
            ("UD_Ancient_Greek", "greek_ancient.conllu"),
            ("UD_Old_Slavonic", "slavonic_old.conllu"),
            ("UD_Gothic", "gothic.conllu"),
            ("UD_Hebrew", "hebrew.conllu"),
            ("UD_Persian", "persian.conllu"),
        ]
        for lname, fname in conllu_specs:
            fpath = CORP_DIR / fname
            if not fpath.exists() or fpath.stat().st_size < 1000:
                continue
            p = parse_conllu(fpath, max_keep=80000)
            # Filter purely alphabetic tokens for clean character DFA comparison
            fc = Counter(w for w in p["forms"] if w.isalpha())
            lang_counters[lname] = fc
            sel, ex_ok = match_length_histogram(fc, ref_hist)
            m = eval_entry(lname, "Real_Corpus_MatchedCore", sel, ex_ok)
            if ex_ok:
                nat_dfa_states.append((lname, m["min_dfa_states"]))
                nat_mdl_bpt.append((lname, m["mdl_bits_per_type"]))

        # Celsus Latin XML (books 4-6 combined)
        celsus_ws = []
        for xf in ("celsus_lat4.xml", "celsus_lat5.xml", "celsus_lat6.xml"):
            xp = CORP_DIR / xf
            if xp.exists() and xp.stat().st_size > 1000:
                celsus_ws.extend(parse_xml_latin(xp, max_keep=40000)["forms"])
        if celsus_ws:
            fc_c = Counter(celsus_ws)
            lang_counters["XML_Celsus_Latin"] = fc_c
            sel, ex_ok = match_length_histogram(fc_c, ref_hist)
            m = eval_entry("XML_Celsus_Latin", "Real_Corpus_MatchedCore", sel, ex_ok)
            if ex_ok:
                nat_dfa_states.append(("XML_Celsus_Latin", m["min_dfa_states"]))
                nat_mdl_bpt.append(("XML_Celsus_Latin", m["mdl_bits_per_type"]))

        # Bencao Gangmu Romanized Pinyin (2-char bigrams / words -> pinyin strings to match L=1..9!)
        pmap = load_pinyin_map()
        bc_path = CORP_DIR / "bencao_gangmu.txt"
        if bc_path.exists() and len(pmap) > 2000:
            raw_bc = bc_path.read_text(encoding="utf-8", errors="ignore")[:250000]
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
            sel, ex_ok = match_length_histogram(py_cnt, ref_hist)
            m = eval_entry("ZH_Bencao_Pinyin_1to2Char", "Real_Corpus_MatchedCore", sel, ex_ok)
            if ex_ok:
                nat_dfa_states.append(("ZH_Bencao_Pinyin_1to2Char", m["min_dfa_states"]))
                nat_mdl_bpt.append(("ZH_Bencao_Pinyin_1to2Char", m["mdl_bits_per_type"]))

    # --- PART 2: Cross-Section MS 408 Cores (Herbal-A & Balneo Q13) vs Exact Length-Matched Latin & Old Italian ---
    print("\n--- PART 2: CROSS-SECTION MS 408 CORES (HERBAL-A & BALNEO Q13) VS EXACT LENGTH-MATCHED LATIN/ITALIAN ---")
    part2_sections = {}
    for sec_name, sec_core in [("MS408_HerbalA_Core_fge5", ha_core), ("MS408_BalneoQ13_Core_fge5", ba_core)]:
        shist = Counter(len(w) for w in sec_core)
        ms_m = compute_minimal_dfa_mdl(sec_core)
        sec_res = {"ms408": ms_m, "matched_controls": {}}
        print(
            f"  {sec_name:28s} | n={ms_m['n_types']:3d} ch={ms_m['total_chars']:4d} | "
            f"DFA |Q|={ms_m['min_dfa_states']:3d} |E|={ms_m['min_dfa_edges']:3d} "
            f"Comp={ms_m['trie_to_dfa_compression']:.2f}x MDL={ms_m['mdl_bits_per_type']:.1f} b/type"
        )
        for cname in ("UD_Latin_Medieval", "UD_Old_Italian", "UD_German"):
            if cname in lang_counters:
                sel, ex_ok = match_length_histogram(lang_counters[cname], shist)
                cm = compute_minimal_dfa_mdl(sel)
                cm["exact_hist_match"] = ex_ok
                cm["dfa_state_ratio_vs_ms408"] = round(cm["min_dfa_states"] / max(ms_m["min_dfa_states"], 1), 3)
                sec_res["matched_controls"][cname] = cm
                print(
                    f"    vs {cname:24s} | n={cm['n_types']:3d} DFA |Q|={cm['min_dfa_states']:3d} "
                    f"({cm['dfa_state_ratio_vs_ms408']:.2f}x MS408) MDL={cm['mdl_bits_per_type']:.1f} b/type"
                )
        part2_sections[sec_name] = sec_res

    min_nat_q = min(nat_dfa_states, key=lambda x: x[1]) if nat_dfa_states else ("N/A", 0)
    mean_nat_q = float(np.mean([x[1] for x in nat_dfa_states])) if nat_dfa_states else 0.0
    mean_nat_mdl = float(np.mean([x[1] for x in nat_mdl_bpt])) if nat_mdl_bpt else 0.0

    summary = {
        "ms408_q20_dfa_states": ms_q20_m["min_dfa_states"],
        "ms408_q20_mdl_bits_per_type": ms_q20_m["mdl_bits_per_type"],
        "natural_languages_exact_matched_count": len(nat_dfa_states),
        "natural_languages_min_dfa_states": {"language": min_nat_q[0], "states": min_nat_q[1]},
        "natural_languages_mean_dfa_states": round(mean_nat_q, 1),
        "fold_smaller_vs_nat_mean": round(mean_nat_q / max(ms_q20_m["min_dfa_states"], 1), 3),
        "fold_smaller_vs_nat_min": round(min_nat_q[1] / max(ms_q20_m["min_dfa_states"], 1), 3) if min_nat_q[1] else 0.0,
        "natural_languages_mean_mdl_bits_per_type": round(mean_nat_mdl, 2),
        "mdl_ratio_ms408_vs_nat_mean": round(ms_q20_m["mdl_bits_per_type"] / max(mean_nat_mdl, 1e-9), 3),
    }
    print(
        f"\n  [VERDICT] MS408 Q20 Core DFA |Q|={ms_q20_m['min_dfa_states']} vs NatLangs mean={mean_nat_q:.1f} "
        f"({summary['fold_smaller_vs_nat_mean']:.2f}x smaller), min={min_nat_q[1]} ({min_nat_q[0]}, {summary['fold_smaller_vs_nat_min']:.2f}x smaller) | "
        f"MDL={ms_q20_m['mdl_bits_per_type']:.1f} vs NatLangs mean={mean_nat_mdl:.1f} b/type"
    )

    out = {
        "experiment": "Exp1119",
        "title": "Minimal DFA (DAWG) Lattice & MDL Description Length of MS 408 Core (f>=5, n=332) vs Exact Length-Histogram-Matched Natural-Language & Synthetic Cores",
        "q20_core_length_histogram": {str(k): v for k, v in sorted(ref_hist.items())},
        "part1_q20_length_matched_n332": part1_matched,
        "part2_cross_section_cores": part2_sections,
        "summary": summary,
        "historical_plaintext_words_claimed": 0,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved -> {OUT_JSON.relative_to(ROOT)}")
    return out


if __name__ == "__main__":
    run_exp1119()
