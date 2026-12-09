#!/usr/bin/env python3
"""
Exp1115: Direct 3-Factor Anatomy of MS 408 Q20's h2=1.76 Pinning Mechanism
Under a 68.6% Hapax Tail — MS 408 vs Exp1114 Hybrids (4) & Zero-Plaintext Generators (4).

Decomposes WHY MS 408 (Stars Q20, N=10,291) pins h2=1.76 bits despite 68.6% hapax types
(2,042 hapax types / 2,975 total types), whereas every real-corpus hybrid (h2=1.88-2.14)
and every zero-plaintext productive generator (h2=1.96-2.11) jumps above h2=1.85:

  Factor 1 — Frequency-Band h2 & Length-Controlled h2:
    Core (f>=5) vs Mid (f=2..4) vs Hapax (f=1):
      - Raw band h2, mean word length, and exact length-matched h2 (shared lengths L=4..8,
        weighted by MS 408 Hapax length distribution, plus L=5 & L=6 individually)
      - Cross-entropy H(P_hapax || Q_core) of Hapax under the Core (f>=5) char-3-gram model

  Factor 2 — Character 2-gram & 3-gram Core Closure Rate:
    - % of Hapax character 2-grams / 3-grams already attested in Core (f>=5)
    - % of Hapax word types with ZERO novel character 3-grams outside Core (f>=5)
    - Core vs Total vs Novel-Hapax character 3-gram inventory sizes

  Factor 3 — Within-Word Character Position Slot Conditional Entropy:
    - Decomposes H(c_i | c_{i-2}, c_{i-1}) into:
        Start (pos 0..1), Medial (pos 2..L-2), End (pos L-1 & end-boundary $)
      separately for All tokens, Core (f>=5), and Hapax (f=1).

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
from exp844_18x72x18_ring_cardinality_vs_15c_vademecum_inventories import strip_with_rings
from exp924_bimodal_core_top50_carrier_vs_rare_tail_slot_and_morphology_anatomy import min_lev_to_set
from exp1095_seven_fingerprint_hard_scorecard_and_15c_human_encoders import calc_h2
from exp1112_corpora_full_inventory_and_multilingual_fp8_map import (
    _basic_fp8_metrics,
    parse_conllu,
    parse_zh_text,
)
from exp1113_real_corpus_closed_frame_open_noun_hybrid_fp8 import apply_scribal_d1_variant

CORP_DIR = ROOT / "local_data" / "corpora_full"
OUT_JSON = ROOT / "results" / "exp1115_ms408_hapax_h2_pinning_3factor_anatomy.json"


def _calc_h2_words(words: list[str]) -> float:
    """Exact conditional char trigram entropy H(c_i | c_{i-2}, c_{i-1}) on ^^w$ padded words."""
    if not words:
        return 0.0
    ctx = Counter()
    tri = Counter()
    total = 0
    for w in words:
        s = f"^^{w}$"
        for i in range(2, len(s)):
            c2 = s[i - 2:i]
            ctx[c2] += 1
            tri[(c2, s[i])] += 1
            total += 1
    if total == 0:
        return 0.0
    h = 0.0
    for (c2, ch), cnt in tri.items():
        h -= (cnt / total) * math.log2(cnt / ctx[c2])
    return h


def _calc_position_slot_h2(words: list[str]) -> dict:
    """
    Decompose H(c_i | c_{i-2}, c_{i-1}) by word-internal character position:
      - Start: i=2 (c0 given ^^) and i=3 (c1 given ^c0)
      - Medial: 4 <= i <= len(w) (internal chars c2..c_{L-2})
      - End: i=len(w)+1 (final char c_{L-1}) and i=len(w)+2 (end boundary $)
    Computes both global-context conditional entropy (using the full corpus's P(c|c2))
    AND slot-local conditional entropy.
    """
    if not words:
        return {"start_h2": 0.0, "medial_h2": 0.0, "end_h2": 0.0, "total_h2": 0.0}
    ctx_all = Counter()
    tri_all = Counter()
    slot_events = {"start": [], "medial": [], "end": []}
    for w in words:
        L = len(w)
        s = f"^^{w}$"
        for i in range(2, len(s)):
            c2 = s[i - 2:i]
            ch = s[i]
            ctx_all[c2] += 1
            tri_all[(c2, ch)] += 1
            pos = i - 2  # 0..L (where L is '$')
            if pos <= 1:
                slot = "start"
            elif pos >= L - 1:  # final char (L-1) or '$' (L)
                slot = "end"
            else:
                slot = "medial"
            slot_events[slot].append((c2, ch))

    out = {}
    tot_n = sum(len(v) for v in slot_events.values())
    tot_h = 0.0
    for sl in ("start", "medial", "end"):
        evs = slot_events[sl]
        if not evs:
            out[f"{sl}_h2"] = 0.0
            out[f"{sl}_share_pct"] = 0.0
            continue
        # Contribution to global h2 using global P(ch | c2)
        h_val = sum(-math.log2(tri_all[(c2, ch)] / ctx_all[c2]) for c2, ch in evs) / len(evs)
        out[f"{sl}_h2"] = round(h_val, 3)
        out[f"{sl}_share_pct"] = round(100.0 * len(evs) / max(tot_n, 1), 1)
        tot_h += h_val * len(evs)
    out["total_h2"] = round(tot_h / max(tot_n, 1), 3)
    return out


def analyze_3factor_h2_anatomy(words: list[str], ref_len_weights: dict[int, float] | None = None) -> dict:
    """Run complete 3-factor h2 pinning anatomy on any token stream."""
    cnt = Counter(words)
    core_toks = [w for w in words if cnt[w] >= 5]
    mid_toks = [w for w in words if 2 <= cnt[w] <= 4]
    hapax_toks = [w for w in words if cnt[w] == 1]

    core_types = [w for w, c in cnt.items() if c >= 5]
    hapax_types = [w for w, c in cnt.items() if c == 1]

    h2_all = _calc_h2_words(words)
    h2_core = _calc_h2_words(core_toks)
    h2_mid = _calc_h2_words(mid_toks)
    h2_hapax = _calc_h2_words(hapax_toks)

    # Global P(ch | c2) evaluated per band (exact additive decomposition of h2_all!)
    ctx_g = Counter()
    tri_g = Counter()
    for w in words:
        s = f"^^{w}$"
        for i in range(2, len(s)):
            c2 = s[i - 2:i]
            ctx_g[c2] += 1
            tri_g[(c2, s[i])] += 1

    def band_global_surprisal(wlist: list[str]) -> float:
        tot_bits, n_ev = 0.0, 0
        for w in wlist:
            s = f"^^{w}$"
            for i in range(2, len(s)):
                c2 = s[i - 2:i]
                tot_bits += -math.log2(tri_g[(c2, s[i])] / ctx_g[c2])
                n_ev += 1
        return tot_bits / max(n_ev, 1)

    surp_core = band_global_surprisal(core_toks)
    surp_mid = band_global_surprisal(mid_toks)
    surp_hapax = band_global_surprisal(hapax_toks)

    # Length-matched h2 (Factor 1)
    by_len_core = defaultdict(list)
    for w in core_toks:
        by_len_core[len(w)].append(w)
    by_len_hapax = defaultdict(list)
    for w in hapax_toks:
        by_len_hapax[len(w)].append(w)

    if ref_len_weights is None:
        # Use this stream's hapax length weights over L=4..8
        l_cnt = {L: len(by_len_hapax[L]) for L in range(4, 9)}
        tot_l = max(sum(l_cnt.values()), 1)
        ref_len_weights = {L: l_cnt[L] / tot_l for L in range(4, 9)}

    # Weighted average of length-specific h2 (both self-band and global-surprisal)
    lm_core_h2, lm_hapax_h2, w_sum = 0.0, 0.0, 0.0
    lm_core_surp, lm_hapax_surp = 0.0, 0.0
    per_len = {}
    for L in range(4, 9):
        cw = by_len_core[L]
        hw = by_len_hapax[L]
        c_h = _calc_h2_words(cw) if len(cw) >= 15 else None
        h_h = _calc_h2_words(hw) if len(hw) >= 15 else None
        c_s = band_global_surprisal(cw) if len(cw) >= 15 else None
        h_s = band_global_surprisal(hw) if len(hw) >= 15 else None
        per_len[f"L{L}"] = {
            "core_n": len(cw),
            "hapax_n": len(hw),
            "core_h2": round(c_h, 3) if c_h is not None else None,
            "hapax_h2": round(h_h, 3) if h_h is not None else None,
            "core_global_surp": round(c_s, 3) if c_s is not None else None,
            "hapax_global_surp": round(h_s, 3) if h_s is not None else None,
        }
        if c_h is not None and h_h is not None:
            wt = ref_len_weights.get(L, 0.0)
            lm_core_h2 += wt * c_h
            lm_hapax_h2 += wt * h_h
            lm_core_surp += wt * c_s
            lm_hapax_surp += wt * h_s
            w_sum += wt

    if w_sum > 0:
        lm_core_h2 /= w_sum
        lm_hapax_h2 /= w_sum
        lm_core_surp /= w_sum
        lm_hapax_surp /= w_sum

    # Factor 2: Character 2-gram & 3-gram Core Closure + Cross-Entropy H(P_hapax || Q_core)
    core_c2 = set()
    core_c3 = set()
    core_ctx = Counter()
    core_tri = Counter()
    core_alphabet = set()
    for w in core_toks:
        s = f"^^{w}$"
        for ch in w + "$":
            core_alphabet.add(ch)
        for i in range(1, len(s)):
            core_c2.add(s[i - 1:i + 1])
        for i in range(2, len(s)):
            c3 = s[i - 2:i + 1]
            core_c3.add(c3)
            core_ctx[s[i - 2:i]] += 1
            core_tri[(s[i - 2:i], s[i])] += 1

    all_c3 = set(core_c3)
    for w in words:
        s = f"^^{w}$"
        for i in range(2, len(s)):
            all_c3.add(s[i - 2:i + 1])

    V_alpha = max(len(core_alphabet), 1)
    n_h_c2_tot, n_h_c2_in = 0, 0
    n_h_c3_tot, n_h_c3_in = 0, 0
    n_h_words_100pct_c3 = 0
    hapax_novel_c3 = set()
    ce_bits, ce_n = 0.0, 0
    alpha_smooth = 0.05  # tiny Lidstone smoothing for cross-entropy
    for w in hapax_types:
        s = f"^^{w}$"
        for i in range(1, len(s)):
            n_h_c2_tot += 1
            if s[i - 1:i + 1] in core_c2:
                n_h_c2_in += 1
        all_in = True
        for i in range(2, len(s)):
            c2 = s[i - 2:i]
            ch = s[i]
            c3 = s[i - 2:i + 1]
            n_h_c3_tot += 1
            if c3 in core_c3:
                n_h_c3_in += 1
            else:
                all_in = False
                hapax_novel_c3.add(c3)
            p_core = (core_tri.get((c2, ch), 0) + alpha_smooth) / (core_ctx.get(c2, 0) + alpha_smooth * V_alpha)
            ce_bits += -math.log2(p_core)
            ce_n += 1
        if all_in:
            n_h_words_100pct_c3 += 1

    # Factor 3: Within-word position slot h2 (All, Core, Hapax)
    pos_all = _calc_position_slot_h2(words)
    pos_core = _calc_position_slot_h2(core_toks)
    pos_hapax = _calc_position_slot_h2(hapax_toks)

    fp8 = _basic_fp8_metrics(words)
    return {
        "fp8": fp8,
        "factor1_band_and_length": {
            "n_tokens": len(words),
            "n_core_tokens": len(core_toks),
            "n_mid_tokens": len(mid_toks),
            "n_hapax_tokens": len(hapax_toks),
            "n_core_types": len(core_types),
            "n_hapax_types": len(hapax_types),
            "h2_all": round(h2_all, 3),
            "h2_core_self": round(h2_core, 3),
            "h2_mid_self": round(h2_mid, 3),
            "h2_hapax_self": round(h2_hapax, 3),
            "global_surp_core": round(surp_core, 3),
            "global_surp_mid": round(surp_mid, 3),
            "global_surp_hapax": round(surp_hapax, 3),
            "avg_len_all": round(float(np.mean([len(w) for w in words])), 2),
            "avg_len_core": round(float(np.mean([len(w) for w in core_toks])) if core_toks else 0.0, 2),
            "avg_len_mid": round(float(np.mean([len(w) for w in mid_toks])) if mid_toks else 0.0, 2),
            "avg_len_hapax": round(float(np.mean([len(w) for w in hapax_toks])) if hapax_toks else 0.0, 2),
            "len_matched_core_h2": round(lm_core_h2, 3),
            "len_matched_hapax_h2": round(lm_hapax_h2, 3),
            "len_matched_core_global_surp": round(lm_core_surp, 3),
            "len_matched_hapax_global_surp": round(lm_hapax_surp, 3),
            "hapax_cross_entropy_under_core_bits": round(ce_bits / max(ce_n, 1), 3),
            "per_length": per_len,
        },
        "factor2_core_ngram_closure": {
            "core_char2_inventory": len(core_c2),
            "core_char3_inventory": len(core_c3),
            "total_char3_inventory": len(all_c3),
            "novel_hapax_char3_count": len(hapax_novel_c3),
            "char2_core_closure_pct": round(100.0 * n_h_c2_in / max(n_h_c2_tot, 1), 2),
            "char3_core_closure_pct": round(100.0 * n_h_c3_in / max(n_h_c3_tot, 1), 2),
            "hapax_words_100pct_core_char3_pct": round(100.0 * n_h_words_100pct_c3 / max(len(hapax_types), 1), 2),
        },
        "factor3_word_position_h2": {
            "all_tokens": pos_all,
            "core_tokens": pos_core,
            "hapax_tokens": pos_hapax,
        },
    }


def _reconstruct_exp1114_streams():
    """Reconstruct exact Exp1114 token streams (MS408 + 4 Hybrids + 4 Zero-Plaintext) with identical seeds."""
    lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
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

    complete_11 = ["f103", "f104", "f105", "f106", "f107", "f108", "f111", "f112", "f113", "f114", "f115"]
    leaf_to_bif = {0: 0, 1: 1, 10: 1, 2: 2, 9: 2, 3: 3, 8: 3, 4: 4, 7: 4, 5: 5, 6: 5}
    leaf_map = {f: i for i, f in enumerate(complete_11)}
    n_leaves = len(complete_11)

    q20_ll = [[] for _ in complete_11]
    cur_l, cur_f, cur_li = [], None, None
    for r in lines:
        if r.locus_class != "P":
            continue
        ws = [t.word for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
        if not ws or not (r.section == "S" and r.quire == "T" and r.folio[:-1] in leaf_map):
            continue
        bf = r.folio[:-1]
        if r.is_para_start_line or r.folio != cur_f:
            if cur_l:
                q20_ll[cur_li].append(cur_l)
            cur_l = [ws]; cur_f = r.folio; cur_li = leaf_map[bf]
        else:
            cur_l.append(ws)
    if cur_l:
        q20_ll[cur_li].append(cur_l)

    template_shapes = [[[len(ln) for ln in p] for p in lp] for lp in q20_ll]
    q20_flat = [w for lp in q20_ll for p in lp for ln in p for w in ln]
    q20_n = len(q20_flat)

    q20_set_counts = Counter(q20_flat)
    all_set_counts = Counter(all_p_ws)
    frame_to_words = defaultdict(Counter)
    stem_to_words = defaultdict(Counter)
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

    attested_stems_ranked = [st for st, _ in sorted(stem_to_words.items(), key=lambda kv: -sum(kv[1].values()))]
    m_words_ranked = [w for w, _ in Counter(w for w in q20_flat if w.endswith("m")).most_common(80)]
    frame_items = {fr: (list(c.keys()), np.array(list(c.values()), dtype=float) / sum(c.values())) for fr, c in frame_to_words.items()}

    def is_q20_phonotactic(w: str) -> bool:
        if not (3 <= len(w) <= 10):
            return False
        s = f"^^{w}$"
        return all(s[i - 2:i + 1] in q20_char_trigrams for i in range(2, len(s)))

    prod_by_frame = defaultdict(list)
    for l18 in left18_v:
        lp_str = "" if l18 == "<NULL>" else l18
        for r18 in right18_v:
            if r18.endswith("m"):
                continue
            rp_str = "" if r18 == "<NULL>" else r18
            for st in attested_stems_ranked[:200]:
                cand = lp_str + st + rp_str
                if is_q20_phonotactic(cand):
                    prod_by_frame[(l18, r18)].append(cand)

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

    def apply_phonotactic_d1(w: str, rng_l: np.random.Generator) -> str:
        for _ in range(5):
            nw = apply_scribal_d1_variant(w, rng_l)
            if nw != w and is_q20_phonotactic(nw):
                return nw
        return w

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

    rare_lev3_q20_words = [
        w for w, c in q20_set_counts.items()
        if 2 <= c <= 5 and min_lev_to_set(strip_core(w), v_stem50) >= 3
    ]
    comp_words_only = [w for _, w in phonotactic_compounds]
    leaf_rare_cache = [[] for _ in range(n_leaves)]
    for i, w in enumerate(rare_lev3_q20_words):
        leaf_rare_cache[i % n_leaves].append(w)
    for i, w in enumerate(comp_words_only[: n_leaves * 18]):
        leaf_rare_cache[i % n_leaves].append(w)

    streams = {"MS408_StarsQ20_Real": ("MS408_GroundTruth", q20_flat)}

    def run_hybrid(tagged_stream, low_h2_open, d1_rate, seed):
        rng_l = np.random.default_rng(seed)
        closed_cnt = Counter(t for t, is_o in tagged_stream if not is_o)
        open_cnt = Counter(t for t, is_o in tagged_stream if is_o)
        core_closed = attested_stems_ranked[:50]
        closed_map = {t: core_closed[i % len(core_closed)] for i, (t, _) in enumerate(closed_cnt.most_common())}
        if low_h2_open:
            low_h2_pool = list(dict.fromkeys([w for w, _ in q20_set_counts.most_common()[80:]] + comp_words_only))
            open_word_map = {t: low_h2_pool[i % len(low_h2_pool)] for i, (t, _) in enumerate(open_cnt.most_common())}
            open_stem_map = None
        else:
            open_word_map = None
            open_pool = attested_stems_ranked[60:] + [st for st, _ in phonotactic_compounds]
            open_stem_map = {t: open_pool[i % len(open_pool)] for i, (t, _) in enumerate(open_cnt.most_common())}

        idx = 0
        out = []
        for li, leaf_sh in enumerate(template_shapes):
            b_sign = bif_mode[leaf_to_bif[li]]
            z_l = b_sign * 0.45 * l_pol + rng_l.normal(0, 0.35, size=len(left18_v))
            z_r = b_sign * 0.55 * r_pol + rng_l.normal(0, 0.35, size=len(right18_v))
            for p_sh in leaf_sh:
                z_l = 0.72 * z_l + (1 - 0.72) * (b_sign * 0.45 * l_pol) + np.sqrt(1 - 0.72 ** 2) * rng_l.normal(0, 0.65, size=len(left18_v))
                z_r = 0.72 * z_r + (1 - 0.72) * (b_sign * 0.55 * r_pol) + np.sqrt(1 - 0.72 ** 2) * rng_l.normal(0, 0.65, size=len(right18_v))
                pl_base = l18_p * np.exp(np.clip(z_l, -2.2, 2.2)); pl_base /= pl_base.sum()
                pr_base = r18_p * np.exp(np.clip(z_r, -2.2, 2.2)) * r_non_m_mask; pr_base /= pr_base.sum()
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
                                pl_cur = pl_cur * (boost ** 2.6); pl_cur /= pl_cur.sum()
                        m_flag = (is_norm and wi == ln_len - 1 and rng_l.random() < 0.25)
                        if is_o and low_h2_open:
                            w_out = open_word_map[pw]
                            if d1_rate > 0 and rng_l.random() < d1_rate:
                                w_out = apply_phonotactic_d1(w_out, rng_l)
                        else:
                            st = open_stem_map[pw] if is_o else closed_map[pw]
                            if st in stem_to_words:
                                items = list(stem_to_words[st].items())
                                if m_flag:
                                    m_items = [it for it in items if it[0][2].endswith("m")]
                                    if m_items:
                                        items = m_items
                                wts = np.array([pl_cur[l18_idx[l]] * (pr_base[r18_idx[r]] + 0.01) * (cnt ** 0.35) for (l, r, _), cnt in items], dtype=float)
                                wts = wts / wts.sum() if wts.sum() > 0 else np.ones(len(items)) / len(items)
                                w_out = items[int(rng_l.choice(len(items), p=wts))][0][2]
                            else:
                                p_tok = left18_v[int(rng_l.choice(len(left18_v), p=pl_cur))]
                                s_tok = "am" if m_flag else right18_v[int(rng_l.choice(len(right18_v), p=pr_base))]
                                w_out = ("" if p_tok == "<NULL>" else p_tok) + st + ("" if s_tok == "<NULL>" else s_tok)
                            if m_flag and not w_out.endswith("m") and (not is_o):
                                w_out = m_words_ranked[int(rng_l.integers(len(m_words_ranked)))]
                            if is_o and d1_rate > 0 and rng_l.random() < d1_rate:
                                w_out = apply_scribal_d1_variant(w_out, rng_l)
                        seg.append(w_out); out.append(w_out)
        return out

    if CORP_DIR.exists():
        p_it = parse_conllu(CORP_DIR / "italian_old.conllu", max_keep=q20_n + 200)
        it_stream = [(lem, up in ("NOUN", "PROPN")) for lem, up in zip(p_it["lemmas"][:q20_n], p_it["upos"][:q20_n])]
        p_de = parse_conllu(CORP_DIR / "german.conllu", max_keep=q20_n + 200)
        de_stream = [(lem, up in ("NOUN", "PROPN")) for lem, up in zip(p_de["lemmas"][:q20_n], p_de["upos"][:q20_n])]
        p_bc = parse_zh_text(CORP_DIR / "bencao_gangmu.txt", max_keep=q20_n + 200)
        bc_top80 = {c for c, _ in Counter(p_bc["forms"][:q20_n]).most_common(80)}
        bc_stream = [(c, c not in bc_top80) for c in p_bc["forms"][:q20_n]]
        for hname, strm, lh2, d1r, sd in [
            ("Hybrid_OldItalian_Det", it_stream, False, 0.0, 11141),
            ("Hybrid_German_ScribalD1", de_stream, False, 0.25, 11142),
            ("Hybrid_Bencao_ScribalD1", bc_stream, False, 0.25, 11143),
            ("Hybrid_OldItalian_LowH2_Opt", it_stream, True, 0.30, 11144),
        ]:
            streams[hname] = ("Real_Corpus_Hybrid_Encoded", run_hybrid(strm, lh2, d1r, sd))

    def run_nonling(p_prod5dial, p_compound, p_d1_variant, p_leaf_cache, seed):
        rng_l = np.random.default_rng(seed)
        out = []
        for li, leaf_sh in enumerate(template_shapes):
            b_sign = bif_mode[leaf_to_bif[li]]
            z_l = b_sign * 0.45 * l_pol + rng_l.normal(0, 0.35, size=len(left18_v))
            z_r = b_sign * 0.55 * r_pol + rng_l.normal(0, 0.35, size=len(right18_v))
            rcache = leaf_rare_cache[li]
            for p_sh in leaf_sh:
                z_l = 0.72 * z_l + (1 - 0.72) * (b_sign * 0.45 * l_pol) + np.sqrt(1 - 0.72 ** 2) * rng_l.normal(0, 0.65, size=len(left18_v))
                z_r = 0.72 * z_r + (1 - 0.72) * (b_sign * 0.55 * r_pol) + np.sqrt(1 - 0.72 ** 2) * rng_l.normal(0, 0.65, size=len(right18_v))
                pl_base = l18_p * np.exp(np.clip(z_l, -2.2, 2.2)); pl_base /= pl_base.sum()
                pr_base = r18_p * np.exp(np.clip(z_r, -2.2, 2.2)) * r_non_m_mask; pr_base /= pr_base.sum()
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
                                pl_cur = pl_cur * (boost ** 2.6); pl_cur /= pl_cur.sum()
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
                        seg.append(w_out); out.append(w_out)
        return out

    for nname, params, sd in [
        ("NonLing_Attested_Volvelle", (0.00, 0.00, 0.00, 0.14), 11145),
        ("NonLing_Prod5Dial_Only", (0.35, 0.00, 0.00, 0.00), 11146),
        ("NonLing_Prod5Dial_Comp_d1_NoCache", (0.28, 0.10, 0.18, 0.00), 11147),
        ("NonLing_Prod5Dial_Comp_d1_LeafCache", (0.28, 0.10, 0.18, 0.14), 11148),
    ]:
        streams[nname] = ("NonLing_ZeroPlaintext_Productive", run_nonling(*params, seed=sd))

    return streams


def run_exp1115() -> dict:
    print("=== Exp1115: MS 408 Q20 Hapax Tail h2=1.76 Pinning 3-Factor Anatomy ===")
    streams = _reconstruct_exp1114_streams()

    # Reference length weights from MS 408 Hapax (L=4..8)
    ms_ws = streams["MS408_StarsQ20_Real"][1]
    ms_cnt = Counter(ms_ws)
    ms_h_lens = Counter(len(w) for w, c in ms_cnt.items() if c == 1 and 4 <= len(w) <= 8)
    tot_hl = max(sum(ms_h_lens.values()), 1)
    ref_lw = {L: ms_h_lens[L] / tot_hl for L in range(4, 9)}

    results = {}
    for name, (src_cls, ws) in streams.items():
        an = analyze_3factor_h2_anatomy(ws, ref_len_weights=ref_lw)
        an["source_class"] = src_cls
        results[name] = an
        f1 = an["factor1_band_and_length"]
        f2 = an["factor2_core_ngram_closure"]
        f3a = an["factor3_word_position_h2"]["all_tokens"]
        f3h = an["factor3_word_position_h2"]["hapax_tokens"]
        print(
            f"  {name:35s} | h2={f1['h2_all']:.2f} (Core={f1['h2_core_self']:.2f},Hpx={f1['h2_hapax_self']:.2f} | "
            f"LM Core={f1['len_matched_core_h2']:.2f},Hpx={f1['len_matched_hapax_h2']:.2f} | "
            f"CE={f1['hapax_cross_entropy_under_core_bits']:.2f}b) | "
            f"Len(C/H)={f1['avg_len_core']:.2f}/{f1['avg_len_hapax']:.2f} | "
            f"C2={f2['char2_core_closure_pct']:5.1f}% C3={f2['char3_core_closure_pct']:5.1f}% "
            f"100%C3={f2['hapax_words_100pct_core_char3_pct']:5.1f}% (NovC3={f2['novel_hapax_char3_count']:3d}) | "
            f"PosAll(S/M/E)={f3a['start_h2']:.2f}/{f3a['medial_h2']:.2f}/{f3a['end_h2']:.2f} "
            f"PosHpx={f3h['start_h2']:.2f}/{f3h['medial_h2']:.2f}/{f3h['end_h2']:.2f}"
        )

    out = {
        "experiment": "Exp1115",
        "title": "Direct 3-Factor Anatomy of MS 408 Q20's h2=1.76 Pinning Mechanism Under a 68.6% Hapax Tail (Band & Length-Matched h2, Core 2/3-Gram Closure, Word-Position Slot h2)",
        "ref_hapax_length_weights_L4_to_L8": {str(k): round(v, 4) for k, v in ref_lw.items()},
        "contender_anatomy": results,
        "historical_plaintext_words_claimed": 0,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved -> {OUT_JSON.relative_to(ROOT)}")
    return out


if __name__ == "__main__":
    run_exp1115()
