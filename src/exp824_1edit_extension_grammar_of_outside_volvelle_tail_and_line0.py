#!/usr/bin/env python3
"""
Exp824 (Solid 1 — Track A): Dissecting the 1-Edit (Lev==1) Extension Grammar
of the Outside-108-Entry-Volvelle Tail & Line-0 Header Double Dissociation
=============================================================================
Exp821 showed that 75.0% of blind Even outside-volvelle prose tokens sit
within Lev == 1 (a single character edit) of the 1-sheet 108-entry volvelle's
output, lifting total <=Lev1 coverage to 95.42% (with 9x p/f gallows
enrichment in the outside tail).

Here we dissect the exact 1-edit transformation from nearest 108-entry
volvelle word -> observed outside word across blind Even prose:
  1. Edit operation type (INS vs SUB vs DEL) and edit position (START vs MID vs END)
  2. Exact character alphabet of 1-char INS/SUB edits vs Exp776's +e/+o/+l/+d
     mutation alphabet & f57v Ring 4 (Spearman r, p)
  3. Line-0 vs Body double dissociation: are p/f edits concentrated on Line-0
     headers (Fisher OR, p), while Body 1-edit extensions are dominated by
     +e/+o/+l/+d/k/t?
  4. Cross-scribe consistency: do Hand 1, Hand 2, and Hand 3 share the exact
     same 1-edit extension alphabet (Spearman r, p)?
Zero historical plaintext words are claimed.
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

from scipy.stats import fisher_exact, spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff


def find_best_lev1_edit(w: str, vocab: set, freq_map: dict, alphabet: str):
    """Find the highest-frequency Lev==1 neighbor v in vocab of observed word w.
    Returns (op_from_v_to_w, char_added_or_sub, pos_bucket) or None.
    """
    best = None  # (freq, op, ch, pos_bucket)
    n = len(w)

    def pos_bucket(idx: int, length: int) -> str:
        if idx == 0:
            return "START"
        if idx >= length - 1:
            return "END"
        return "MID"

    # Case 1: w has 1 extra char vs v -> INS(ch) from v to w
    for i in range(n):
        v = w[:i] + w[i + 1:]
        if v in vocab:
            sc = freq_map.get(v, 0)
            cand = (sc, "INS", w[i], pos_bucket(i, n))
            if best is None or cand[0] > best[0]:
                best = cand

    # Case 2: w has 1 substituted char vs v -> SUB(w[i]) from v to w
    for i in range(n):
        pre, post = w[:i], w[i + 1:]
        for c in alphabet:
            if c != w[i]:
                v = pre + c + post
                if v in vocab:
                    sc = freq_map.get(v, 0)
                    cand = (sc, "SUB", w[i], pos_bucket(i, n))
                    if best is None or cand[0] > best[0]:
                        best = cand

    # Case 3: w is missing 1 char vs v -> DEL(c) from v to w
    for i in range(n + 1):
        pre, post = w[:i], w[i:]
        for c in alphabet:
            v = pre + c + post
            if v in vocab:
                sc = freq_map.get(v, 0)
                cand = (sc, "DEL", c, pos_bucket(min(i, max(n - 1, 0)), max(n, 1)))
                if best is None or cand[0] > best[0]:
                    best = cand

    return best


def run_exp824() -> dict:
    print("=== Exp824 (Solid 1 — Track A): 1-Edit Extension Grammar of Outside-108-Volvelle Tail ===")
    r817 = json.loads((ROOT / "results/exp817_815exp_milestone_all_lengths_l3_to_l8_108entry_volvelle_blueprint.json").read_text(encoding="utf-8"))
    r776 = json.loads((ROOT / "results/exp776_s2_mutation_character_alphabet_hand1_vs_hand3.json").read_text(encoding="utf-8"))
    bp = r817["concrete_108entry_blueprint"]
    gen_vocab = {p + st + s for p in bp["ring1_18_prefixes"] for st in bp["ring2_72_stems"] for s in bp["ring3_18_suffixes"]}
    alpha_str = "".join(sorted({c for w in gen_vocab for c in w}))

    lines, _, meta = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))
    folios_sorted = sorted({r.folio for r in lines if r.tokens})
    odd_folios = {f for i, f in enumerate(folios_sorted) if i % 2 == 0}
    even_folios = {f for i, f in enumerate(folios_sorted) if i % 2 == 1}

    # Odd-folio frequency tie-breaker (zero leakage from Even!)
    odd_freq = Counter()
    for r in lines:
        if r.locus_class == "P" and r.folio in odd_folios:
            for t in r.tokens:
                odd_freq[t.word] += 1

    # Collect blind Even outside-volvelle tokens
    even_out = []  # (word, is_l0, hand)
    for r in lines:
        if r.locus_class == "P" and r.folio in even_folios and r.tokens:
            is_l0 = r.locus_type.startswith("@P0") or str(r.line_id) == "1"
            h = meta.get(r.folio, {}).get("H", "?")
            for t in r.tokens:
                if t.word not in gen_vocab:
                    even_out.append((t.word, is_l0, h))

    # Cache edits by unique word type
    uniq_out = sorted({w for w, _, _ in even_out})
    edit_cache = {w: find_best_lev1_edit(w, gen_vocab, odd_freq, alpha_str) for w in uniq_out}

    op_counts = Counter()
    pos_counts = Counter()
    ins_chars = Counter()
    sub_chars = Counter()
    all_chars = Counter()
    by_hand = defaultdict(Counter)

    l0_pf = l0_nonpf = body_pf = body_nonpf = 0
    l0_ed_n = body_ed_n = 0

    for w, is_l0, h in even_out:
        ed = edit_cache[w]
        if ed is None:
            continue
        _, op, ch, pb = ed
        op_counts[op] += 1
        pos_counts[pb] += 1
        all_chars[ch] += 1
        if op == "INS":
            ins_chars[ch] += 1
        elif op == "SUB":
            sub_chars[ch] += 1
        if h in ("1", "2", "3"):
            by_hand[h][ch] += 1
        is_pf = ch in ("p", "f")
        if is_l0:
            l0_ed_n += 1
            if is_pf:
                l0_pf += 1
            else:
                l0_nonpf += 1
        else:
            body_ed_n += 1
            if is_pf:
                body_pf += 1
            else:
                body_nonpf += 1

    n_lev1 = sum(op_counts.values())
    edge_pct = 100.0 * (pos_counts["START"] + pos_counts["END"]) / max(n_lev1, 1)
    or_l0_pf, p_l0_pf = fisher_exact([[l0_pf, l0_nonpf], [body_pf, body_nonpf]])

    print(f"  Blind Even Lev==1 Outside Tokens: {n_lev1}/{len(even_out)} ({100*n_lev1/len(even_out):.1f}%)")
    print(f"  Ops: INS={op_counts['INS']} ({100*op_counts['INS']/n_lev1:.1f}%) | SUB={op_counts['SUB']} ({100*op_counts['SUB']/n_lev1:.1f}%) | DEL={op_counts['DEL']} ({100*op_counts['DEL']/n_lev1:.1f}%)")
    print(f"  Pos: START={100*pos_counts['START']/n_lev1:.1f}% | MID={100*pos_counts['MID']/n_lev1:.1f}% | END={100*pos_counts['END']/n_lev1:.1f}% | Edge(S+E)={edge_pct:.1f}%")
    print(f"  Top-8 INS chars: {ins_chars.most_common(8)}")
    print(f"  Top-8 ALL chars: {all_chars.most_common(8)}")
    print(f"  Line-0 vs Body p/f 1-Edit: Line-0 {100*l0_pf/max(l0_ed_n,1):.1f}% ({l0_pf}/{l0_ed_n}) vs Body {100*body_pf/max(body_ed_n,1):.1f}% ({body_pf}/{body_ed_n}) | OR={or_l0_pf:.2f}, p={p_l0_pf:.2e}")

    # Compare 1-edit INS alphabet vs Exp776's +e/+o/+l/+d insertion alphabet
    exp776_ins = {row["char"]: row["count"] for row in r776.get("top_insertions", [])}
    shared_alpha = sorted(set(alpha_str))
    v_824 = [ins_chars.get(c, 0) for c in shared_alpha]
    v_776 = [exp776_ins.get(c, 0) for c in shared_alpha]
    r_776, p_776 = spearmanr(v_824, v_776)

    # Cross-scribe correlation (H1 vs H2, H1 vs H3, H2 vs H3)
    h_corrs = {}
    for a, b in (("1", "2"), ("1", "3"), ("2", "3")):
        va = [by_hand[a].get(c, 0) for c in shared_alpha]
        vb = [by_hand[b].get(c, 0) for c in shared_alpha]
        rh, ph = spearmanr(va, vb)
        h_corrs[f"H{a}_vs_H{b}"] = {"r": round(float(rh), 4), "p": float(ph)}
        print(f"  Cross-Scribe 1-Edit Alphabet H{a} vs H{b}: Spearman r={rh:+.4f} (p={ph:.2e})")
    print(f"  INS Alphabet vs Exp776 Top-12 INS: Spearman r={r_776:+.4f} (p={p_776:.2e})")

    res = {
        "experiment": "Exp824_1Edit_Extension_Grammar_of_Outside_Volvelle_Tail_and_Line0",
        "n_even_out": len(even_out),
        "n_lev1": n_lev1,
        "lev1_of_out_pct": round(100.0 * n_lev1 / max(len(even_out), 1), 2),
        "op_counts": dict(op_counts),
        "op_pcts": {k: round(100.0 * v / max(n_lev1, 1), 1) for k, v in op_counts.items()},
        "pos_pcts": {k: round(100.0 * pos_counts[k] / max(n_lev1, 1), 1) for k in ("START", "MID", "END")},
        "edge_start_plus_end_pct": round(edge_pct, 1),
        "top8_ins_chars": ins_chars.most_common(8),
        "top8_all_chars": all_chars.most_common(8),
        "line0_vs_body_pf_edit": {
            "line0_pf_pct": round(100.0 * l0_pf / max(l0_ed_n, 1), 2),
            "body_pf_pct": round(100.0 * body_pf / max(body_ed_n, 1), 2),
            "or": round(float(or_l0_pf), 3),
            "p": float(p_l0_pf),
        },
        "vs_exp776_ins_alphabet": {"r": round(float(r_776), 4), "p": float(p_776)},
        "cross_scribe_alphabet_corrs": h_corrs,
    }
    out_p = ROOT / "results/exp824_1edit_extension_grammar_of_outside_volvelle_tail_and_line0.json"
    out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Saved: {out_p}")
    return res


if __name__ == "__main__":
    run_exp824()
