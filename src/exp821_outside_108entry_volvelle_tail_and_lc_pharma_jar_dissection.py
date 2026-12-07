#!/usr/bin/env python3
"""
Exp821 (Solid 1 — Track A): Dissecting the 18.97% Outside-108-Entry-Volvelle
Residual Tail & the 91.7% Outside @Lc Pharma Jar Labels
=============================================================================
Exp817 & Exp819 showed that a single Odd-prose-trained 108-entry 3-ring
morpheme volvelle (18Pre x 72Stem x 18Suf) covers 81.03% of blind Even prose
and 67.6% of f57v Ring 1, yet drops sharply to 8.3% (3/36) on @Lc Pharma Jars.

Here we dissect the exact anatomy of outside-volvelle words across:
  1. Blind Even Prose (outside 18.97% vs inside 81.03%)
  2. Physical Diagram Labels (@Lc Pharma Jars vs @Lf Pharma Plants vs @Lz/@Ls/@Lt/@Ln)
Measuring:
  - Word length distribution & exact-length-matched control (@Lc vs Even Prose & @Lf)
  - Gallows character enrichment (p/f/k/t, especially bench-gallows p/f & c-gallows)
  - Line-0 / paragraph-initial enrichment (OR, Fisher p)
  - Edit distance (Lev == 1 and Lev <= 2) to the 108-entry volvelle's 21,754-word output
  - Single-ring rescue test: how much of the tail is rescued by adding just p/f prefixes?
Zero historical plaintext words are claimed.
"""
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import fisher_exact, mannwhitneyu

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff


def has_lev1_in_set(w: str, vocab: set, alphabet: str) -> bool:
    """Exact O(|w| * |alphabet|) check for whether any Lev==1 neighbor is in vocab."""
    n = len(w)
    # Deletions
    for i in range(n):
        if w[:i] + w[i + 1:] in vocab:
            return True
    # Substitutions
    for i in range(n):
        pre, post = w[:i], w[i + 1:]
        for c in alphabet:
            if c != w[i] and (pre + c + post) in vocab:
                return True
    # Insertions
    for i in range(n + 1):
        pre, post = w[:i], w[i:]
        for c in alphabet:
            if (pre + c + post) in vocab:
                return True
    return False


def run_exp821() -> dict:
    print("=== Exp821 (Solid 1 — Track A): Outside-108-Volvelle Tail & @Lc Pharma Jar Dissection ===")
    r817 = json.loads((ROOT / "results/exp817_815exp_milestone_all_lengths_l3_to_l8_108entry_volvelle_blueprint.json").read_text(encoding="utf-8"))
    bp = r817["concrete_108entry_blueprint"]
    r1 = bp["ring1_18_prefixes"]
    r2 = bp["ring2_72_stems"]
    r3 = bp["ring3_18_suffixes"]
    gen_vocab = {p + st + s for p in r1 for st in r2 for s in r3}

    # Extended volvelle with just 4 gallows prefixes added (p, f, cp, cf -> K=112)
    r1_pf = list(r1) + ["p", "f", "po", "fo", "cp", "cf", "pch", "fch"]
    gen_vocab_pf = {p + st + s for p in r1_pf for st in r2 for s in r3}

    alphabet = sorted({c for w in gen_vocab for c in w})
    alpha_str = "".join(alphabet)

    lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))
    folios_sorted = sorted({r.folio for r in lines if r.tokens})
    even_folios = {f for i, f in enumerate(folios_sorted) if i % 2 == 1}

    even_prose = []  # (word, is_line0)
    labels = defaultdict(list)
    for r in lines:
        if not r.tokens:
            continue
        lc = re.sub(r'^[@+*=~&]+', '', r.locus_type)
        if r.locus_class == "P" and r.folio in even_folios:
            is_l0 = r.locus_type.startswith("@P0") or r.locus_type.startswith("+P0") or str(r.line_id) == "1"
            for t in r.tokens:
                even_prose.append((t.word, is_l0))
        elif r.locus_class == "L" and lc in ("Lc", "Lf", "Lz", "Ls", "Lt", "Ln"):
            for t in r.tokens:
                labels[lc].append(t.word)

    def summarize_group(words: list[str], label_name: str, check_l0=None) -> dict:
        in_w = [w for w in words if w in gen_vocab]
        out_w = [w for w in words if w not in gen_vocab]
        n = len(words)
        n_in, n_out = len(in_w), len(out_w)
        out_pct = 100.0 * n_out / max(n, 1)

        def feat(ws):
            if not ws:
                return {"mean_len": 0.0, "ge7_pct": 0.0, "pf_pct": 0.0, "kt_pct": 0.0, "cgallow_pct": 0.0}
            return {
                "mean_len": round(float(np.mean([len(w) for w in ws])), 2),
                "ge7_pct": round(100.0 * sum(1 for w in ws if len(w) >= 7) / len(ws), 1),
                "pf_pct": round(100.0 * sum(1 for w in ws if ("p" in w or "f" in w)) / len(ws), 1),
                "kt_pct": round(100.0 * sum(1 for w in ws if ("k" in w or "t" in w)) / len(ws), 1),
                "cgallow_pct": round(100.0 * sum(1 for w in ws if any(g in w for g in ("ckh", "cth", "cph", "cfh"))) / len(ws), 1),
            }

        f_in = feat(in_w)
        f_out = feat(out_w)
        # Lev==1 neighbor to 108-entry volvelle
        out_types = set(out_w)
        lev1_cache = {w: has_lev1_in_set(w, gen_vocab, alpha_str) for w in out_types}
        out_lev1_tok = sum(1 for w in out_w if lev1_cache[w])
        out_lev1_pct = round(100.0 * out_lev1_tok / max(n_out, 1), 1)
        rescued_pf_tok = sum(1 for w in out_w if w in gen_vocab_pf)
        rescued_pf_pct = round(100.0 * rescued_pf_tok / max(n_out, 1), 1)

        out = {
            "n_tok": n,
            "n_in": n_in,
            "n_out": n_out,
            "out_pct": round(out_pct, 2),
            "in_features": f_in,
            "out_features": f_out,
            "out_lev1_to_volvelle_pct": out_lev1_pct,
            "total_cov_within_lev1_pct": round(100.0 * (n_in + out_lev1_tok) / max(n, 1), 2),
            "out_rescued_by_pf_prefixes_pct": rescued_pf_pct,
        }
        if check_l0 is not None:
            l0_out = sum(1 for w, l0 in check_l0 if (w not in gen_vocab and l0))
            l0_in = sum(1 for w, l0 in check_l0 if (w in gen_vocab and l0))
            body_out = n_out - l0_out
            body_in = n_in - l0_in
            or_l0, p_l0 = fisher_exact([[l0_out, body_out], [l0_in, body_in]])
            out["line0_out_pct"] = round(100.0 * l0_out / max(n_out, 1), 1)
            out["line0_in_pct"] = round(100.0 * l0_in / max(n_in, 1), 1)
            out["line0_or"] = round(float(or_l0), 3)
            out["line0_p"] = float(p_l0)

            pf_out_n = sum(1 for w in out_w if ("p" in w or "f" in w))
            pf_in_n = sum(1 for w in in_w if ("p" in w or "f" in w))
            or_pf, p_pf = fisher_exact([[pf_out_n, n_out - pf_out_n], [pf_in_n, n_in - pf_in_n]])
            out["pf_or"] = round(float(or_pf), 3)
            out["pf_p"] = float(p_pf)

            _, p_len = mannwhitneyu([len(w) for w in out_w], [len(w) for w in in_w], alternative="greater")
            out["len_mw_p"] = float(p_len)

        print(
            f"  [{label_name:12s}] n={n:5d} | Out={out_pct:5.2f}% | "
            f"Len(Out/In)={f_out['mean_len']:.2f}/{f_in['mean_len']:.2f} | "
            f"p/f(Out/In)={f_out['pf_pct']:4.1f}%/{f_in['pf_pct']:4.1f}% | "
            f"Out Lev1={out_lev1_pct:4.1f}% (Total<=L1={out['total_cov_within_lev1_pct']:5.2f}%) | "
            f"p/f-Rescue={rescued_pf_pct:4.1f}%"
        )
        return out

    even_words = [w for w, _ in even_prose]
    res_even = summarize_group(even_words, "Even_Prose", check_l0=even_prose)
    res_labels = {}
    for lc in ("Lc", "Lf", "Lz", "Ls", "Lt", "Ln"):
        res_labels[lc] = summarize_group(labels[lc], f"Label_{lc}")

    # Exact-length-matched control: compare @Lc vs Even_Prose and vs @Lf at identical word-length distribution
    lc_words = labels["Lc"]
    lc_lens = Counter(len(w) for w in lc_words)
    lc_out_n = sum(1 for w in lc_words if w not in gen_vocab)

    def len_matched_out_rate(pool: list[str], n_draws: int = 2000) -> dict:
        by_len = defaultdict(list)
        for w in pool:
            by_len[len(w)].append(0 if w in gen_vocab else 1)
        rng = np.random.default_rng(821)
        rates = []
        for _ in range(n_draws):
            outs = 0
            tot = 0
            for L, cnt in lc_lens.items():
                arr = by_len.get(L)
                if not arr:
                    continue
                idx = rng.integers(0, len(arr), size=cnt)
                outs += sum(arr[i] for i in idx)
                tot += cnt
            rates.append(100.0 * outs / max(tot, 1))
        obs = 100.0 * lc_out_n / len(lc_words)
        mean_ctrl = float(np.mean(rates))
        p_val = float((sum(1 for r in rates if r >= obs) + 1) / (n_draws + 1))
        return {"lc_obs_out_pct": round(obs, 2), "len_matched_ctrl_out_pct": round(mean_ctrl, 2), "delta_pp": round(obs - mean_ctrl, 2), "perm_p": p_val}

    lm_even = len_matched_out_rate(even_words)
    lm_lf = len_matched_out_rate(labels["Lf"])
    print(f"  Length-Matched @Lc Control vs Even Prose: @Lc {lm_even['lc_obs_out_pct']}% vs {lm_even['len_matched_ctrl_out_pct']}% (delta=+{lm_even['delta_pp']}pp, perm p={lm_even['perm_p']:.4f})")
    print(f"  Length-Matched @Lc Control vs @Lf Plants: @Lc {lm_lf['lc_obs_out_pct']}% vs {lm_lf['len_matched_ctrl_out_pct']}% (delta=+{lm_lf['delta_pp']}pp, perm p={lm_lf['perm_p']:.4f})")

    # Print sample @Lc outside words
    lc_out_list = [w for w in lc_words if w not in gen_vocab]
    print(f"  @Lc Outside Sample ({len(lc_out_list)}/36): {lc_out_list[:15]}")

    res = {
        "experiment": "Exp821_Outside_108Entry_Volvelle_Tail_and_Lc_Pharma_Jar_Dissection",
        "even_prose": res_even,
        "diagram_labels": res_labels,
        "lc_exact_length_matched_controls": {
            "vs_even_prose": lm_even,
            "vs_lf_plants": lm_lf,
        },
        "lc_outside_examples": lc_out_list[:20],
    }
    out_p = ROOT / "results/exp821_outside_108entry_volvelle_tail_and_lc_pharma_jar_dissection.json"
    out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Saved: {out_p}")
    return res


if __name__ == "__main__":
    run_exp821()
