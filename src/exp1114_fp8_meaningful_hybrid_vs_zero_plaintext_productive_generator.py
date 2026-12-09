#!/usr/bin/env python3
"""
Exp1114: Final Showdown — Does FP8 Force Meaningful Open-Class Vocabulary?
Real-Corpus Meaningful Hybrid (Exp1113) vs Strongest Zero-Plaintext Productive 5-Dial +
2-Stem Compound + d=1 Scribal-Variant Generator vs MS 408 Stars Q20 on Unified FP8+
Hapax Anatomy Scorecard.

Protocol on Exact Stars Q20 11-Leaf / 277-Paragraph / 10,291-Token Template:
  Contenders:
    1. MS408_StarsQ20_Real (source_class="MS408_GroundTruth")
    2. Real-Corpus Meaningful Hybrids (source_class="Real_Corpus_Hybrid_Encoded"):
         - Hybrid_OldItalian_Det (Exp1113 best 7FP=6/7 deterministic UD POS hybrid)
         - Hybrid_German_ScribalD1 (Exp1113 highest Hapax=61.2% UD POS hybrid)
         - Hybrid_Bencao_ScribalD1 (Exp1113 highest Heaps=0.786 ZH medical hybrid)
         - Hybrid_OldItalian_LowH2_Opt (optimized low-h2 open-noun encoder using strictly
           low-h2 productive MS 408 phonotactic 2-stem/5-dial forms for OPEN NOUN+PROPN)
    3. Zero-Plaintext Productive Non-Linguistic Generators (source_class="NonLing_ZeroPlaintext_Productive"):
         - NonLing_Attested_Volvelle (Exp1111 attested-word baseline + leaf cache)
         - NonLing_Prod5Dial_Only (productive MS 408 5-dial recombination, no compound/d1/cache)
         - NonLing_Prod5Dial_Comp_d1_NoCache (productive 5-dial + 2-stem compound + d=1 variant, NO leaf cache)
         - NonLing_Prod5Dial_Comp_d1_LeafCache (FULL strongest zero-plaintext generator: productive
           5-dial + 2-stem compound + d=1 scribal variant + leaf-local rare-stem cache + bifolium AR(1)
           + seam reset + normal-line Wlast -m)
  Unified FP8+ Hapax Anatomy Scorecard:
    (A) 7 Hard Fingerprints (FP1–FP7) + FP8 core 3 (h2 <= 1.85, Heaps beta >= 0.75, Hapax >= 60.0%)
    (B) Hapax Internal Anatomy:
          1. hapax_d1_to_core_pct: % of hapax words (count==1) within Lev d<=1 of a freq>=5 core word
          2. hapax_2stem_compound_pct: % of hapax stems decomposable into 2 Top-100 stems
          3. exp1110_multicell_rare_lev3_ratio: exact Exp1110 multi-word 5-dial cell (cell_size>=2)
             Rare_Lev3+ within-leaf cross-paragraph sharing ratio (+ Pure_Atomic_Rare ratio)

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
from exp300_300exp_milestone_5slot_code_decoder_and_structural_translation import _extract_5slots
from exp826_constructive_simulation_v5_hybrid_llullian_computus_volvelle import extract_volvelle_108
from exp844_18x72x18_ring_cardinality_vs_15c_vademecum_inventories import strip_with_rings
from exp924_bimodal_core_top50_carrier_vs_rare_tail_slot_and_morphology_anatomy import min_lev_to_set
from exp926_rare_lev2plus_compound_decomposition_and_stars_cohesion_survival import is_2part_compound
from exp1095_seven_fingerprint_hard_scorecard_and_15c_human_encoders import (
    calc_h2,
    evaluate_7_fingerprints,
)
from exp1112_corpora_full_inventory_and_multilingual_fp8_map import (
    _atomic_rare_leaf_ratio,
    _basic_fp8_metrics,
    parse_conllu,
    parse_zh_text,
)
from exp1113_real_corpus_closed_frame_open_noun_hybrid_fp8 import (
    _lev1_or_0,
    _mutual_info_survival,
    apply_scribal_d1_variant,
)

CORP_DIR = ROOT / "local_data" / "corpora_full"
OUT_JSON = ROOT / "results" / "exp1114_fp8_meaningful_hybrid_vs_zero_plaintext_productive_generator.json"


def _compute_hapax_anatomy(
    leaf_paras: list[list[list[str]]],
    strip_fn,
    top50: list[str],
    top50_set: set[str],
    top100_ge2: set[str],
    sub_map: dict,
) -> dict:
    flat = [w for lp in leaf_paras for p in lp for w in p]
    cnt = Counter(flat)
    hapax_words = [w for w, c in cnt.items() if c == 1]
    core_ge5 = [w for w, c in cnt.items() if c >= 5]
    core_by_len = defaultdict(list)
    for w in core_ge5:
        core_by_len[len(w)].append(w)

    # 1. Hapax d<=1 neighbor rate to freq>=5 core words
    n_d1 = 0
    for hw in hapax_words:
        lh = len(hw)
        found = False
        for dl in (-1, 0, 1):
            for cw in core_by_len.get(lh + dl, ()):
                if _lev1_or_0(hw, cw):
                    found = True
                    break
            if found:
                break
        if found:
            n_d1 += 1
    d1_pct = 100.0 * n_d1 / max(len(hapax_words), 1)

    # 2. Hapax 2-stem compound rate (Top-100 stems, allow_bridge1=True)
    n_comp = 0
    for hw in hapax_words:
        st = strip_fn(hw)
        if is_2part_compound(st, top100_ge2, allow_bridge1=True):
            n_comp += 1
    comp_pct = 100.0 * n_comp / max(len(hapax_words), 1)

    # 3. Exp1110-compliant multi-word 5-dial cell (cell_size>=2) Rare_Lev3+ leaf-sharing ratio
    dial_cache = {}
    def get_5d(w: str):
        if w not in dial_cache:
            dial_cache[w] = _extract_5slots(w, sub_map)
        return dial_cache[w]

    cell_types = defaultdict(set)
    for w in cnt:
        cell_types[get_5d(w)].add(w)
    multi_cells = {c for c, ws in cell_types.items() if len(ws) >= 2}

    lev_cache = {}
    def is_rare_lev3(st: str) -> bool:
        if st not in lev_cache:
            if st in top50_set:
                lev_cache[st] = False
            else:
                lev_cache[st] = (min_lev_to_set(st, top50) >= 3)
        return lev_cache[st]

    f_paras = defaultdict(list)
    for li, lp in enumerate(leaf_paras):
        for p in lp:
            sset = {
                strip_fn(w) for w in p
                if (get_5d(w) in multi_cells) and is_rare_lev3(strip_fn(w))
            }
            if sset:
                f_paras[li].append(sset)

    f_sets = {li: ps for li, ps in f_paras.items() if len(ps) >= 2}
    fols = sorted(f_sets.keys())
    if len(fols) >= 2:
        same_v = []
        for f in fols:
            ps = f_sets[f]
            for i in range(len(ps)):
                for j in range(i + 1, len(ps)):
                    u = len(ps[i] | ps[j])
                    same_v.append(len(ps[i] & ps[j]) / u if u else 0.0)
        csum, cn = 0.0, 0
        for i in range(len(fols)):
            for j in range(i + 1, len(fols)):
                for a in f_sets[fols[i]]:
                    for b in f_sets[fols[j]]:
                        u = len(a | b)
                        csum += (len(a & b) / u) if u else 0.0
                        cn += 1
        sm = float(np.mean(same_v)) if same_v else 0.0
        cm = float(csum / max(cn, 1))
        lev3_ratio = round(sm / max(cm, 1e-9), 3)
    else:
        sm, cm, lev3_ratio = 0.0, 0.0, 1.0

    atomic = _atomic_rare_leaf_ratio(leaf_paras, strip_fn, top50, top50_set, top100_ge2)
    return {
        "n_hapax_types": len(hapax_words),
        "n_core_ge5_types": len(core_ge5),
        "hapax_d1_to_core_pct": round(d1_pct, 2),
        "hapax_2stem_compound_pct": round(comp_pct, 2),
        "exp1110_multicell_rare_lev3_ratio": lev3_ratio,
        "exp1110_multicell_rare_lev3_same": round(sm, 5),
        "exp1110_multicell_rare_lev3_cross": round(cm, 5),
        "exp1110_pure_atomic_ratio": atomic["ratio"],
    }


def run_exp1114() -> dict:
    print("=== Exp1114: Final Showdown — Real-Corpus Meaningful Hybrid vs Zero-Plaintext Productive Generator vs MS 408 ===")
    lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
    r245 = json.loads((ROOT / "results/exp245_root_internal_allomorph_homophone_discovery.json").read_text(encoding="utf-8"))
    sub_map = r245["discovered_odd_skeleton_sub_map"]

    all_p_ws = [t.word for r in lines if r.locus_class == "P" for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
    r1_set, _, r3_set, _ = extract_volvelle_108(all_p_ws, 18, 72, 18)
    r1_s = sorted([p for p in r1_set if p], key=len, reverse=True)
    r3_s = sorted([s for s in r3_set if s], key=len, reverse=True)
    left18_v = ["<NULL>"] + sorted([p for p in r1_set if p])
    right18_v = ["<NULL>"] + sorted([s for s in r3_set if s])

    def v_decomp(w: str):
        pr, st, su = strip_with_rings(w, r1_s, r3_s)
        return (pr or "<NULL>"), (st if st else w), (su or "<NULL>")

    def strip_core(w: str) -> str:
        return v_decomp(w)[1]

    cnt_all = Counter(strip_core(w) for w in all_p_ws)
    v_stem50 = [s for s, _ in cnt_all.most_common(50)]
    top50_set = set(v_stem50)
    top100_ge2 = {s for s, _ in cnt_all.most_common(100) if len(s) >= 2}

    complete_11 = ["f103", "f104", "f105", "f106", "f107", "f108", "f111", "f112", "f113", "f114", "f115"]
    bifolium_pairs = [(1, 10), (2, 9), (3, 8), (4, 7), (5, 6)]
    leaf_to_bif = {0: 0, 1: 1, 10: 1, 2: 2, 9: 2, 3: 3, 8: 3, 4: 4, 7: 4, 5: 5, 6: 5}
    leaf_map = {f: i for i, f in enumerate(complete_11)}
    n_leaves = len(complete_11)

    q20_ll = [[] for _ in complete_11]
    q20_sd = [[] for _ in complete_11]
    cur_l, cur_f, cur_li, cur_s = [], None, None, None
    for r in lines:
        if r.locus_class != "P":
            continue
        ws = [t.word for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
        if not ws or not (r.section == "S" and r.quire == "T" and r.folio[:-1] in leaf_map):
            continue
        bf = r.folio[:-1]
        if r.is_para_start_line or r.folio != cur_f:
            if cur_l:
                q20_ll[cur_li].append(cur_l); q20_sd[cur_li].append(cur_s)
            cur_l = [ws]; cur_f = r.folio; cur_li = leaf_map[bf]; cur_s = r.folio[-1]
        else:
            cur_l.append(ws)
    if cur_l:
        q20_ll[cur_li].append(cur_l); q20_sd[cur_li].append(cur_s)

    q20_lp = [[[w for ln in p for w in ln] for p in lp] for lp in q20_ll]
    template_shapes = [[[len(ln) for ln in p] for p in lp] for lp in q20_ll]
    q20_flat = [w for lp in q20_lp for p in lp for w in p]
    q20_n = len(q20_flat)

    # Empirical coupling tables + legal character-trigram phonotactics from Q20
    q20_set_counts = Counter(q20_flat)
    all_set_counts = Counter(all_p_ws)
    frame_to_words = defaultdict(Counter)
    stem_to_words = defaultdict(Counter)
    prefix_to_stems = defaultdict(Counter)
    stem_to_suffixes = defaultdict(Counter)
    q20_char_trigrams = set()
    for w in q20_flat:
        s = f"^^{w}$"
        for i in range(2, len(s)):
            q20_char_trigrams.add(s[i - 2:i + 1])

    for w, cnt in all_set_counts.items():
        wt = cnt + 5 * q20_set_counts.get(w, 0)
        l18, st, r18 = v_decomp(w)
        frame_to_words[(l18, r18)][w] += wt
        stem_to_words[st][(l18, r18, w)] += wt
        prefix_to_stems[l18][st] += wt
        stem_to_suffixes[st][r18] += wt

    attested_stems_ranked = [st for st, _ in sorted(stem_to_words.items(), key=lambda kv: -sum(kv[1].values()))]
    m_words_ranked = [w for w, _ in Counter(w for w in q20_flat if w.endswith("m")).most_common(80)]
    frame_items = {fr: (list(c.keys()), np.array(list(c.values()), dtype=float) / sum(c.values())) for fr, c in frame_to_words.items()}

    # Build strictly phonotactic (100% legal Q20 char-trigram!) productive word & compound pools
    def is_q20_phonotactic(w: str) -> bool:
        if not (3 <= len(w) <= 10):
            return False
        s = f"^^{w}$"
        return all(s[i - 2:i + 1] in q20_char_trigrams for i in range(2, len(s)))

    # 1) Productive 5-dial recombined words (legal L18 + stem + R18 obeying Q20 char-trigrams!)
    prod_by_frame = defaultdict(list)
    top200_stems = attested_stems_ranked[:200]
    for l18 in left18_v:
        lp_str = "" if l18 == "<NULL>" else l18
        for r18 in right18_v:
            if r18.endswith("m"):
                continue
            rp_str = "" if r18 == "<NULL>" else r18
            for st in top200_stems:
                cand = lp_str + st + rp_str
                if is_q20_phonotactic(cand):
                    prod_by_frame[(l18, r18)].append(cand)

    # 2) Strictly Q20-phonotactic 2-stem compound words (drawn from Top-80 stems)
    top80_stems = [s for s in attested_stems_ranked[:80] if 2 <= len(s) <= 4]
    phonotactic_compounds = []
    seen_comp = set()
    for a in top80_stems[:45]:
        for b in top80_stems[:45]:
            st2 = a + b
            if 4 <= len(st2) <= 7 and st2 not in seen_comp:
                seen_comp.add(st2)
                for l18 in ("<NULL>", "qo", "ch", "sh", "o", "ok", "ot", "d"):
                    lp_s = "" if l18 == "<NULL>" else l18
                    for r18 in ("<NULL>", "y", "dy", "ey", "in", "ain", "ar", "al", "ol", "or"):
                        rp_s = "" if r18 == "<NULL>" else r18
                        w_c = lp_s + st2 + rp_s
                        if is_q20_phonotactic(w_c):
                            phonotactic_compounds.append((st2, w_c))
                            break
                    if len(phonotactic_compounds) >= 2400:
                        break
            if len(phonotactic_compounds) >= 2400:
                break
        if len(phonotactic_compounds) >= 2400:
            break

    # 3) Strictly Q20-phonotactic d=1 scribal variant helper
    def apply_phonotactic_d1(w: str, rng_l: np.random.Generator) -> str:
        for _ in range(5):
            nw = apply_scribal_d1_variant(w, rng_l)
            if nw != w and is_q20_phonotactic(nw):
                return nw
        return w

    # Bifolium AR(1) & seam tables
    l18_p = np.array([sum(1 for w in q20_flat if v_decomp(w)[0] == x) for x in left18_v], dtype=float)
    l18_p = (l18_p + 1) / (l18_p.sum() + len(left18_v))
    r18_p = np.array([sum(1 for w in q20_flat if v_decomp(w)[2] == x) for x in right18_v], dtype=float)
    r18_p = (r18_p + 1) / (r18_p.sum() + len(right18_v))
    seam_pref_counts = defaultdict(Counter)
    for lp_l in q20_ll:
        for l_list in lp_l:
            for ln in l_list:
                for k in range(1, len(ln)):
                    if ln[k - 1]:
                        seam_pref_counts[ln[k - 1][-1]][v_decomp(ln[k])[0]] += 1

    bif_mode = {b: (1.0 if b % 2 == 0 else -1.0) for b in range(6)}
    r_pol = np.array([1.0 if ("a" in s or "i" in s or s in ("r", "ol", "or")) else -1.0 for s in right18_v])
    l_pol = np.array([1.0 if s in ("qok", "qo", "ot", "che") else -0.5 for s in left18_v])
    r_non_m_mask = np.array([0.0 if s.endswith("m") else 1.0 for s in right18_v])
    l18_idx = {x: i for i, x in enumerate(left18_v)}
    r18_idx = {x: i for i, x in enumerate(right18_v)}

    # Leaf-local rare-stem cache built from phonotactic compounds + rare attested Q20 Lev3+ stems
    rare_lev3_q20_words = [
        w for w, c in q20_set_counts.items()
        if 2 <= c <= 5 and min_lev_to_set(strip_core(w), v_stem50) >= 3
    ]
    comp_words_only = [w for _, w in phonotactic_compounds]
    leaf_rare_cache = [[] for _ in range(n_leaves)]
    for i, w in enumerate(rare_lev3_q20_words):
        leaf_rare_cache[i % n_leaves].append(w)
    # Also assign 18 unique phonotactic compound words per leaf to simulate leaf-local rare-stem cache
    for i, w in enumerate(comp_words_only[: n_leaves * 18]):
        leaf_rare_cache[i % n_leaves].append(w)

    def eval_contender(name: str, source_class: str, lp_out, ll_out, extra: dict, seed: int) -> dict:
        sc = evaluate_7_fingerprints(lp_out, ll_out, q20_sd, bifolium_pairs, v_decomp, left18_v, right18_v, v_stem50, np.random.default_rng(seed))
        flat = [w for lp in lp_out for p in lp for w in p]
        fp8 = _basic_fp8_metrics(flat)
        anat = _compute_hapax_anatomy(lp_out, strip_core, v_stem50, top50_set, top100_ge2, sub_map)
        out = {
            "source_class": source_class,
            "score_out_of_7": sc["score_out_of_7"],
            "flags": sc["flags"],
            "fp8": fp8,
            "all_8_fp_pass": bool(sc["score_out_of_7"] == 7 and fp8["passes_fp8_double_paradox"]),
            "hapax_anatomy": anat,
            "metrics_7fp": sc["metrics"],
        }
        out.update(extra)
        print(
            f"  {name:35s} [{source_class[:14]:14s}] | 7FP={out['score_out_of_7']}/7 [{out['flags']}] | "
            f"h2={fp8['h2_char_bits']:.2f} B={fp8['heaps_beta']:.3f} Hpx={fp8['hapax_type_pct']:.1f}% (8FP={out['all_8_fp_pass']}) | "
            f"d1={anat['hapax_d1_to_core_pct']:5.1f}% Cmp={anat['hapax_2stem_compound_pct']:4.1f}% "
            f"Lev3_MC={anat['exp1110_multicell_rare_lev3_ratio']:.2f}x At={anat['exp1110_pure_atomic_ratio']:.2f}x"
        )
        return out

    showdown = {}

    # 1. MS 408 Ground Truth
    showdown["MS408_StarsQ20_Real"] = eval_contender("MS408_StarsQ20_Real", "MS408_GroundTruth", q20_lp, q20_ll, {}, seed=11140)

    # 2. Real-Corpus Meaningful Hybrids (if local_data/corpora_full is present)
    def run_meaningful_hybrid(
        tagged_stream: list[tuple[str, bool]],
        low_h2_phonotactic_open: bool,
        scribal_d1_rate: float,
        seed: int,
    ):
        rng_l = np.random.default_rng(seed)
        closed_cnt = Counter(t for t, is_o in tagged_stream if not is_o)
        open_cnt = Counter(t for t, is_o in tagged_stream if is_o)
        core_closed = attested_stems_ranked[:50]
        closed_map = {t: core_closed[i % len(core_closed)] for i, (t, _) in enumerate(closed_cnt.most_common())}

        if low_h2_phonotactic_open:
            # Map OPEN nouns strictly to 100%-Q20-phonotactic rare/compound words (minimum possible h2!)
            low_h2_open_pool = list(dict.fromkeys(
                [w for w, _ in q20_set_counts.most_common()[80:]] + comp_words_only
            ))
            open_word_map = {t: low_h2_open_pool[i % len(low_h2_open_pool)] for i, (t, _) in enumerate(open_cnt.most_common())}
            open_stem_map = None
        else:
            open_word_map = None
            open_pool = attested_stems_ranked[60:] + [st for st, _ in phonotactic_compounds]
            open_stem_map = {t: open_pool[i % len(open_pool)] for i, (t, _) in enumerate(open_cnt.most_common())}

        idx = 0
        lp_out, ll_out = [], []
        open_plain, open_cipher = [], []
        open_cw_to_pt = defaultdict(Counter)
        for li, leaf_sh in enumerate(template_shapes):
            b_sign = bif_mode[leaf_to_bif[li]]
            z_l = b_sign * 0.45 * l_pol + rng_l.normal(0, 0.35, size=len(left18_v))
            z_r = b_sign * 0.55 * r_pol + rng_l.normal(0, 0.35, size=len(right18_v))
            l_p, l_l = [], []
            for p_sh in leaf_sh:
                z_l = 0.72 * z_l + (1 - 0.72) * (b_sign * 0.45 * l_pol) + np.sqrt(1 - 0.72 ** 2) * rng_l.normal(0, 0.65, size=len(left18_v))
                z_r = 0.72 * z_r + (1 - 0.72) * (b_sign * 0.55 * r_pol) + np.sqrt(1 - 0.72 ** 2) * rng_l.normal(0, 0.65, size=len(right18_v))
                pl_base = l18_p * np.exp(np.clip(z_l, -2.2, 2.2)); pl_base /= pl_base.sum()
                pr_base = r18_p * np.exp(np.clip(z_r, -2.2, 2.2)) * r_non_m_mask; pr_base /= pr_base.sum()
                p_lines, p_flat = [], []
                for li_idx, ln_len in enumerate(p_sh):
                    seg = []
                    is_norm = (li_idx < len(p_sh) - 1)
                    for wi in range(ln_len):
                        pw, is_o = tagged_stream[idx]; idx += 1
                        pl_cur = pl_base.copy()
                        if wi > 0 and seg[-1]:
                            sc = seam_pref_counts.get(seg[-1][-1])
                            if sc:
                                tot_sc = sum(sc.values()) + 1.0
                                boost = np.array([(sc.get(p, 0) + 0.15) / tot_sc for p in left18_v])
                                pl_cur = pl_cur * (boost ** 2.6)
                                pl_cur /= pl_cur.sum()
                        m_flag = (is_norm and wi == ln_len - 1 and rng_l.random() < 0.25)

                        if is_o and low_h2_phonotactic_open:
                            w_out = open_word_map[pw]
                            if scribal_d1_rate > 0 and rng_l.random() < scribal_d1_rate:
                                w_out = apply_phonotactic_d1(w_out, rng_l)
                        else:
                            st = open_stem_map[pw] if is_o else closed_map[pw]
                            if st in stem_to_words:
                                items = list(stem_to_words[st].items())
                                if m_flag:
                                    m_items = [it for it in items if it[0][2].endswith("m")]
                                    if m_items:
                                        items = m_items
                                wts = np.array([
                                    pl_cur[l18_idx[l]] * (pr_base[r18_idx[r]] + 0.01) * (cnt ** 0.35)
                                    for (l, r, _), cnt in items
                                ], dtype=float)
                                wts = wts / wts.sum() if wts.sum() > 0 else np.ones(len(items)) / len(items)
                                w_out = items[int(rng_l.choice(len(items), p=wts))][0][2]
                            else:
                                p_tok = left18_v[int(rng_l.choice(len(left18_v), p=pl_cur))]
                                s_tok = "am" if m_flag else right18_v[int(rng_l.choice(len(right18_v), p=pr_base))]
                                w_out = ("" if p_tok == "<NULL>" else p_tok) + st + ("" if s_tok == "<NULL>" else s_tok)
                            if m_flag and not w_out.endswith("m") and (not is_o):
                                w_out = m_words_ranked[int(rng_l.integers(len(m_words_ranked)))]
                            if is_o and scribal_d1_rate > 0 and rng_l.random() < scribal_d1_rate:
                                w_out = apply_scribal_d1_variant(w_out, rng_l)

                        seg.append(w_out); p_flat.append(w_out)
                        if is_o:
                            open_plain.append(pw); open_cipher.append(w_out)
                            open_cw_to_pt[w_out][pw] += 1
                    p_lines.append(seg)
                l_l.append(p_lines); l_p.append(p_flat)
            ll_out.append(l_l); lp_out.append(l_p)

        open_rec = 100.0 * sum(c.most_common(1)[0][1] for c in open_cw_to_pt.values()) / max(len(open_plain), 1)
        mi_info = _mutual_info_survival(open_plain, open_cipher)
        return lp_out, ll_out, {"open_exact_recall_pct": round(open_rec, 2), "open_mi_survival_pct": mi_info["mi_survival_pct"]}

    if CORP_DIR.exists():
        # Load Old Italian, German, Bencao
        p_it = parse_conllu(CORP_DIR / "italian_old.conllu", max_keep=q20_n + 200)
        it_stream = [(lem, up in ("NOUN", "PROPN")) for lem, up in zip(p_it["lemmas"][:q20_n], p_it["upos"][:q20_n])]
        p_de = parse_conllu(CORP_DIR / "german.conllu", max_keep=q20_n + 200)
        de_stream = [(lem, up in ("NOUN", "PROPN")) for lem, up in zip(p_de["lemmas"][:q20_n], p_de["upos"][:q20_n])]
        p_bc = parse_zh_text(CORP_DIR / "bencao_gangmu.txt", max_keep=q20_n + 200)
        bc_top80 = {c for c, _ in Counter(p_bc["forms"][:q20_n]).most_common(80)}
        bc_stream = [(c, c not in bc_top80) for c in p_bc["forms"][:q20_n]]

        for hname, strm, low_h2, d1_r, sd in [
            ("Hybrid_OldItalian_Det", it_stream, False, 0.0, 11141),
            ("Hybrid_German_ScribalD1", de_stream, False, 0.25, 11142),
            ("Hybrid_Bencao_ScribalD1", bc_stream, False, 0.25, 11143),
            ("Hybrid_OldItalian_LowH2_Opt", it_stream, True, 0.30, 11144),
        ]:
            lp_h, ll_h, ex_h = run_meaningful_hybrid(strm, low_h2, d1_r, sd)
            showdown[hname] = eval_contender(hname, "Real_Corpus_Hybrid_Encoded", lp_h, ll_h, ex_h, seed=sd + 100)

    # 3. Zero-Plaintext Productive Non-Linguistic Generators
    def run_nonling_productive(
        p_prod5dial: float,
        p_compound: float,
        p_d1_variant: float,
        p_leaf_cache: float,
        seed: int,
    ):
        rng_l = np.random.default_rng(seed)
        lp_out, ll_out = [], []
        for li, leaf_sh in enumerate(template_shapes):
            b_sign = bif_mode[leaf_to_bif[li]]
            z_l = b_sign * 0.45 * l_pol + rng_l.normal(0, 0.35, size=len(left18_v))
            z_r = b_sign * 0.55 * r_pol + rng_l.normal(0, 0.35, size=len(right18_v))
            rcache = leaf_rare_cache[li]
            l_p, l_l = [], []
            for p_sh in leaf_sh:
                z_l = 0.72 * z_l + (1 - 0.72) * (b_sign * 0.45 * l_pol) + np.sqrt(1 - 0.72 ** 2) * rng_l.normal(0, 0.65, size=len(left18_v))
                z_r = 0.72 * z_r + (1 - 0.72) * (b_sign * 0.55 * r_pol) + np.sqrt(1 - 0.72 ** 2) * rng_l.normal(0, 0.65, size=len(right18_v))
                pl_base = l18_p * np.exp(np.clip(z_l, -2.2, 2.2)); pl_base /= pl_base.sum()
                pr_base = r18_p * np.exp(np.clip(z_r, -2.2, 2.2)) * r_non_m_mask; pr_base /= pr_base.sum()
                p_lines, p_flat = [], []
                for li_idx, ln_len in enumerate(p_sh):
                    seg = []
                    is_norm = (li_idx < len(p_sh) - 1)
                    for wi in range(ln_len):
                        pl_cur = pl_base.copy()
                        if wi > 0 and seg[-1]:
                            sc = seam_pref_counts.get(seg[-1][-1])
                            if sc:
                                tot_sc = sum(sc.values()) + 1.0
                                boost = np.array([(sc.get(p, 0) + 0.15) / tot_sc for p in left18_v])
                                pl_cur = pl_cur * (boost ** 2.6)
                                pl_cur /= pl_cur.sum()
                        m_flag = (is_norm and wi == ln_len - 1 and rng_l.random() < 0.25)
                        u = rng_l.random()
                        if m_flag and m_words_ranked:
                            w_out = m_words_ranked[int(rng_l.integers(len(m_words_ranked)))]
                        elif p_leaf_cache > 0 and rcache and u < p_leaf_cache:
                            w_out = rcache[int(rng_l.integers(len(rcache)))]
                        elif p_compound > 0 and comp_words_only and u < (p_leaf_cache + p_compound):
                            w_out = comp_words_only[int(rng_l.integers(len(comp_words_only)))]
                        else:
                            p_tok = left18_v[int(rng_l.choice(len(left18_v), p=pl_cur))]
                            s_tok = right18_v[int(rng_l.choice(len(right18_v), p=pr_base))]
                            if p_prod5dial > 0 and rng_l.random() < p_prod5dial and prod_by_frame.get((p_tok, s_tok)):
                                pool = prod_by_frame[(p_tok, s_tok)]
                                w_out = pool[int(rng_l.integers(len(pool)))]
                            elif (p_tok, s_tok) in frame_items:
                                ws_c, ps_c = frame_items[(p_tok, s_tok)]
                                w_out = str(rng_l.choice(ws_c, p=ps_c))
                            else:
                                w_out = q20_flat[int(rng_l.integers(q20_n))]

                        if p_d1_variant > 0 and (not m_flag) and rng_l.random() < p_d1_variant:
                            w_out = apply_phonotactic_d1(w_out, rng_l)

                        seg.append(w_out); p_flat.append(w_out)
                    p_lines.append(seg)
                l_l.append(p_lines); l_p.append(p_flat)
            ll_out.append(l_l); lp_out.append(l_p)
        return lp_out, ll_out

    for nname, params, sd in [
        ("NonLing_Attested_Volvelle", (0.00, 0.00, 0.00, 0.14), 11145),
        ("NonLing_Prod5Dial_Only", (0.35, 0.00, 0.00, 0.00), 11146),
        ("NonLing_Prod5Dial_Comp_d1_NoCache", (0.28, 0.10, 0.18, 0.00), 11147),
        ("NonLing_Prod5Dial_Comp_d1_LeafCache", (0.28, 0.10, 0.18, 0.14), 11148),
    ]:
        lp_n, ll_n = run_nonling_productive(*params, seed=sd)
        showdown[nname] = eval_contender(
            nname, "NonLing_ZeroPlaintext_Productive", lp_n, ll_n,
            {"open_exact_recall_pct": None, "open_mi_survival_pct": None}, seed=sd + 100
        )

    passers_8fp = [k for k, v in showdown.items() if k != "MS408_StarsQ20_Real" and v["all_8_fp_pass"]]
    passers_fp8_only = [k for k, v in showdown.items() if k != "MS408_StarsQ20_Real" and v["fp8"]["passes_fp8_double_paradox"]]

    res = {
        "experiment": "Exp1114",
        "title": "Final Showdown: Real-Corpus Meaningful Hybrid vs Zero-Plaintext Productive 5-Dial + 2-Stem Compound + d=1 Variant Generator vs MS 408 on Unified FP8+ Hapax Anatomy Scorecard",
        "showdown_scorecard": showdown,
        "summary": {
            "non_ms408_all_8_fp_passers": passers_8fp,
            "non_ms408_fp8_double_paradox_passers": passers_fp8_only,
        },
        "historical_plaintext_words_claimed": 0,
    }
    OUT_JSON.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n  Non-MS408 All-8-FP Passers: {passers_8fp} | Non-MS408 FP8-Paradox Passers: {passers_fp8_only}")
    print(f"Saved -> {OUT_JSON.relative_to(ROOT)}")
    return res


if __name__ == "__main__":
    run_exp1114()
