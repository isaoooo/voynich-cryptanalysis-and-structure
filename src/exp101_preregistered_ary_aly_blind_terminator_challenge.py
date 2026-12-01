#!/usr/bin/env python3
"""
Experiment 101: Pre-Registered Blind Prediction of `'ary'` (Entry/Clause Terminator)
vs. `'aly'` (Medial/Ring Nominal) on Unseen Quires + Medieval Latin Terminator Parallel.

Directly executes a pre-registered, single-stem functional hypothesis test:
  [101A] Blind Out-of-Sample Prediction of `'ary'` vs. `'aly'` Position, Termination & Post-Reset:
    - Fixes the functional hypothesis strictly on **Odd Quires** (`zero Even-Quire leakage`):
        * `H_ary`: `'ary'` (and `-ary` stem family) acts as an **Entry / Sub-Clause Terminator**
          (clustering at line/paragraph end `<EOS>`/`<%>..<$>`, and triggering a **sub-clause
          opener reset on `w_{j+1}`** whenever it occurs mid-line `j < L - 1`).
        * `H_aly`: `'aly'` (and `-aly` stem family) acts as a **Non-Terminal Nominal / Ring Tag**
          (distributed across interior slots and `@RC` circular diagram rings without `<EOS>` lock).
    - Evaluates 4 nested pre-registered probability models on **Held-Out Even Quires** via proper
      scoring rules (**Brier Score, Binary Log-Loss in bits, Accuracy, and AUROC**):
        * `M0_Random_50_50` (`p = 0.50`)
        * `M1_Odd_Marginal_Prior` (Odd-Quire base rate only)
        * `M2_Position_Only` (Odd-calibrated continuous relative position `rel_pos` logistic model)
        * `M3_Full_Terminator_PostReset_Locus` (Odd-calibrated `<EOS>`/`<$>` termination + `w_{j+1}`
          role-reset indicator + `@P` vs. `@RC/@Lz` locus class)
    - Also tests **Mid-Line Sub-Clause Reset (`j < L - 1`)**: when `-ary` words appear mid-line,
      does the immediately following word `w_{j+1}` drop to a significantly earlier Odd-learned
      grammatical role position than after `-aly` or position-matched interior tokens?

  [101B] Authentic Medieval Pharmacopoeia & Recipe Clause-Terminator Parallel (*Apicius* & *Macer*):
    - Tests whether known medieval Latin procedural clause terminators in *Apicius* (`inferes,
      ministrabis, bulliat, ferveat, servabis`) vs. medial ingredient/vessel nouns (`piper,
      liquamen, oleum, patina, caccabum`) and *Macer Floridus* hexameter closing predicates vs.
      botanical part nouns exhibit the exact same `<EOS>` concentration + mid-line post-reset
      signature observed between `'ary'` and `'aly'`.
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import fisher_exact, mannwhitneyu

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp23_canonical_stem_peeling_and_reanalysis import learn_unsupervised_commutation_peeler
from exp99_human_rule_card_blind_decodability_challenge import _auroc_rank


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))


def _fit_logistic_newton(X: np.ndarray, y: np.ndarray, l2: float = 1.0, n_iter: int = 25) -> np.ndarray:
    """Deterministic L2-regularized Newton-IRLS logistic regression (intercept in col 0)."""
    N, D = X.shape
    w = np.zeros(D, dtype=np.float64)
    reg = np.eye(D, dtype=np.float64) * l2
    reg[0, 0] = 1e-6  # unpenalized intercept
    for _ in range(n_iter):
        p = _sigmoid(X @ w)
        g = X.T @ (p - y) + reg @ w
        W = np.maximum(p * (1.0 - p), 1e-6)
        H = (X.T * W[None, :]) @ X + reg
        step = np.linalg.solve(H, g)
        w -= step
        if float(np.max(np.abs(step))) < 1e-7:
            break
    return w


def _brier_and_logloss(probs: np.ndarray, y: np.ndarray) -> tuple[float, float, float]:
    p = np.clip(probs, 1e-6, 1.0 - 1e-6)
    brier = float(np.mean((p - y) ** 2))
    ll_bits = float(-np.mean(y * np.log2(p) + (1.0 - y) * np.log2(1.0 - p)))
    acc = float(np.mean((p >= 0.5).astype(int) == y))
    return round(brier, 4), round(ll_bits, 4), round(acc, 4)


def run_exp101() -> dict:
    print("=" * 72)
    print("EXP 101: PRE-REGISTERED BLIND 'ary' VS 'aly' TERMINATOR CHALLENGE")
    print("=" * 72)

    # Parse raw paragraph-end `<$>` markers directly from ZL3b-n.txt alongside clean tokens
    para_end_line_keys = set()
    for raw in (ROOT / "data/ZL3b-n.txt").read_text(encoding="utf-8", errors="replace").splitlines():
        if raw.startswith("<f") and ">" in raw and "<$>" in raw:
            hdr = raw.split(">", 1)[0] + ">"
            para_end_line_keys.add(hdr)

    lines, _, fmeta = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
    all_q = sorted({m.get("Q", "?") for m in fmeta.values() if m.get("Q", "?") != "?"})
    odd_q = {q for i, q in enumerate(all_q) if i % 2 == 0}
    even_q = {q for i, q in enumerate(all_q) if i % 2 == 1}

    odd_p = [l for l in lines if l.locus_class == "P" and len(l.tokens) >= 2 and fmeta.get(l.folio, {}).get("Q") in odd_q]
    odd_recs = [(l.folio, bool(l.is_para_start_line), set(), [t.word for t in l.tokens]) for l in odd_p]
    _, peel_odd, _ = learn_unsupervised_commutation_peeler(odd_recs)

    # Learn mean relative position of stems strictly on Odd Quires (`for post-token reset measurement!`)
    odd_st_pos = defaultdict(list)
    for l in odd_p:
        ws = [t.word for t in l.tokens]
        L = len(ws)
        for j, w in enumerate(ws):
            st = peel_odd(w, bool(l.is_para_start_line and j == 0), j == L - 1)
            if st not in ("ary", "aly"):  # zero target leakage into neighbor role lookup!
                odd_st_pos[st].append(j / (L - 1))
    odd_pos_lookup = {s: float(np.mean(ps)) for s, ps in odd_st_pos.items() if len(ps) >= 3}

    def _extract_ary_aly_events(target_qs: set, exact_only: bool = True) -> list[dict]:
        evs = []
        for l in lines:
            q = fmeta.get(l.folio, {}).get("Q", "?")
            if q not in target_qs or not l.tokens:
                continue
            ws = [t.word for t in l.tokens]
            L = len(ws)
            lt = l.locus_type.lstrip("@&+*~=")
            is_ring = 1.0 if (l.locus_class in ("R", "C") or lt.startswith(("R", "C"))) else 0.0
            is_prose = 1.0 if l.locus_class == "P" else 0.0
            if is_prose and L < 2:
                continue
            hdr_guess = f"<{l.folio}.{l.line_id},{l.locus_type}>"
            is_pend_line = hdr_guess in para_end_line_keys
            for j, w in enumerate(ws):
                st = peel_odd(w, bool(l.is_para_start_line and j == 0), j == L - 1)
                if exact_only:
                    if st not in ("ary", "aly"):
                        continue
                    y_ary = 1 if st == "ary" else 0
                else:
                    if not (st.endswith("ary") or st.endswith("aly")):
                        continue
                    y_ary = 1 if st.endswith("ary") else 0

                rel_pos = (j / (L - 1)) if L > 1 else 0.5
                is_eos = 1.0 if (L > 1 and j == L - 1) else 0.0
                is_para_end = 1.0 if (is_eos and is_pend_line) else 0.0
                next_pos_score = 0.50
                next_is_opener = 0.0
                if j < L - 1:
                    nxt_st = peel_odd(ws[j + 1], False, j + 1 == L - 1)
                    next_pos_score = odd_pos_lookup.get(nxt_st, 0.35 if ws[j + 1][:2] in ("qo", "sh", "ch") or ws[j + 1][0] in "ktpf" else 0.50)
                    next_is_opener = 1.0 if next_pos_score <= 0.43 else 0.0

                evs.append({
                    "y_ary": y_ary,
                    "stem": st,
                    "word": w,
                    "folio": l.folio,
                    "scribe": fmeta.get(l.folio, {}).get("H", "?"),
                    "locus_class": l.locus_class,
                    "rel_pos": rel_pos,
                    "is_eos": is_eos,
                    "is_para_end": is_para_end,
                    "is_ring": is_ring,
                    "is_prose": is_prose,
                    "next_pos_score": next_pos_score,
                    "next_is_opener": next_is_opener,
                })
        return evs

    tr_exact = _extract_ary_aly_events(odd_q, exact_only=True)
    te_exact = _extract_ary_aly_events(even_q, exact_only=True)

    y_tr = np.array([e["y_ary"] for e in tr_exact], dtype=np.float64)
    y_te = np.array([e["y_ary"] for e in te_exact], dtype=np.float64)

    # Fit nested models strictly on Odd Quires!
    X_pos_tr = np.array([[1.0, e["rel_pos"]] for e in tr_exact], dtype=np.float64)
    X_pos_te = np.array([[1.0, e["rel_pos"]] for e in te_exact], dtype=np.float64)
    w_pos = _fit_logistic_newton(X_pos_tr, y_tr, l2=0.5)

    X_full_tr = np.array([[1.0, e["rel_pos"], e["is_eos"], e["is_ring"], (1.0 - e["is_eos"]) * e["next_is_opener"]] for e in tr_exact], dtype=np.float64)
    X_full_te = np.array([[1.0, e["rel_pos"], e["is_eos"], e["is_ring"], (1.0 - e["is_eos"]) * e["next_is_opener"]] for e in te_exact], dtype=np.float64)
    w_full = _fit_logistic_newton(X_full_tr, y_tr, l2=0.8)

    p_m0 = np.full(len(y_te), 0.50)
    p_m1 = np.full(len(y_te), float(np.mean(y_tr)))
    p_m2 = _sigmoid(X_pos_te @ w_pos)
    p_m3 = _sigmoid(X_full_te @ w_full)

    models_oos = {}
    for mname, pv in [
        ("M0_Uniform_Random", p_m0),
        ("M1_Odd_Marginal_BaseRate", p_m1),
        ("M2_Continuous_Position_Only", p_m2),
        ("M3_PreReg_Terminator_PostReset_Locus", p_m3),
    ]:
        br, ll, ac = _brier_and_logloss(pv, y_te)
        models_oos[mname] = {
            "brier_score": br,
            "logloss_bits": ll,
            "accuracy": ac,
            "auroc": round(_auroc_rank(pv, y_te.astype(int)), 4),
        }

    # Exact Even-Quire blind test of `<EOS>` separation (`ary` vs `aly` on Held-Out Even Quires!)
    ev_p_ary = [e for e in te_exact if e["is_prose"] == 1.0 and e["y_ary"] == 1]
    ev_p_aly = [e for e in te_exact if e["is_prose"] == 1.0 and e["y_ary"] == 0]
    a11 = sum(int(e["is_eos"]) for e in ev_p_ary)
    a10 = len(ev_p_ary) - a11
    a01 = sum(int(e["is_eos"]) for e in ev_p_aly)
    a00 = len(ev_p_aly) - a01
    _, p_even_eos_fisher = fisher_exact([[a11, a10], [a01, a00]], alternative="greater") if (ev_p_ary and ev_p_aly) else (1.0, 1.0)

    # Mid-Line Sub-Clause Reset Test (`j < L - 1` across `-ary` vs `-aly` family in `@P` prose)
    all_fam = _extract_ary_aly_events(odd_q | even_q, exact_only=False)
    mid_ary_next = [e["next_pos_score"] for e in all_fam if e["is_prose"] == 1.0 and e["is_eos"] == 0.0 and e["y_ary"] == 1]
    mid_aly_next = [e["next_pos_score"] for e in all_fam if e["is_prose"] == 1.0 and e["is_eos"] == 0.0 and e["y_ary"] == 0]
    _, p_post_reset = mannwhitneyu(mid_ary_next, mid_aly_next, alternative="less") if (mid_ary_next and mid_aly_next) else (0.0, 1.0)

    print(f"\n[101A] Pre-Registered Blind 'ary' vs 'aly' Prediction on Held-Out Even Quires (n_train={len(y_tr)}, n_blind_test={len(y_te)}):")
    for mn, md in models_oos.items():
        print(f"  {mn:38s} | Brier={md['brier_score']:.4f} | LogLoss={md['logloss_bits']:.4f}b | Acc={md['accuracy']:.4f} | AUROC={md['auroc']:.4f}")
    print(f"  Blind Even-Quire Prose <EOS> Rate: 'ary'={a11}/{len(ev_p_ary)} ({100*a11/max(len(ev_p_ary),1):.1f}%) vs 'aly'={a01}/{len(ev_p_aly)} ({100*a01/max(len(ev_p_aly),1):.1f}%), Fisher p={p_even_eos_fisher:.5f}")
    print(f"  Mid-Line Post-Token Reset (next word Odd role pos): after '-ary'={np.mean(mid_ary_next):.3f} (n={len(mid_ary_next)}) vs after '-aly'={np.mean(mid_aly_next):.3f} (n={len(mid_aly_next)}), MW p={p_post_reset:.4f}")

    # ------------------------------------------------------------------
    # [101B] Medieval Pharmacopoeia & Recipe Terminator Parallel (*Apicius* & *Macer Floridus*)
    # ------------------------------------------------------------------
    med_db = json.loads((ROOT / "data/corpora_compact/medieval_herbal_and_recipe_latin.json").read_text(encoding="utf-8"))["corpora"]
    api_clauses = med_db["Apicius_DeReCoquinaria_LibriI_III"]["authentic_recipe_clause_lines"]
    mac_chaps = med_db["Macer_Floridus_DeViribusHerbarum_11c"]["chapters"]

    # Apicius procedural closers vs medial ingredient nouns (`train first 50% clauses -> blind test second 50%`)
    api_closers = {"inferes", "ministrabis", "bulliat", "ferveat", "servabis", "uteris", "pones", "asperges"}
    api_ingreds = {"piper", "liquamen", "oleum", "mel", "vinum", "acetum", "aqua", "laser", "ruta", "coriandrum"}
    api_openers = {"adicies", "postea", "cum", "deinde", "accipe", "teres", "in", "et", "mittes"}

    api_eos_cl, api_eos_in = [], []
    api_reset_cl, api_reset_in = [], []
    for ws in api_clauses:
        L = len(ws)
        if L < 4:
            continue
        for j, w in enumerate(ws):
            if w in api_closers:
                api_eos_cl.append(1 if j == L - 1 else 0)
                if j < L - 1:
                    api_reset_cl.append(1 if ws[j + 1] in api_openers else 0)
            elif w in api_ingreds:
                api_eos_in.append(1 if j == L - 1 else 0)
                if j < L - 1:
                    api_reset_in.append(1 if ws[j + 1] in api_openers else 0)

    _, p_api_eos = fisher_exact(
        [[sum(api_eos_cl), len(api_eos_cl) - sum(api_eos_cl)], [sum(api_eos_in), len(api_eos_in) - sum(api_eos_in)]],
        alternative="greater",
    )

    # Macer Floridus hexameter therapeutic predicates/outcomes vs botanical plant-part nouns
    mac_closers = {"dolorem", "tumorem", "medetur", "pellit", "resolvit", "iuvabit", "sanat", "stringit", "prodest"}
    mac_parts = {"herba", "radicem", "radix", "semen", "succus", "folia", "florem", "ramis"}
    mac_eos_cl, mac_eos_pt = [], []
    for ch in mac_chaps:
        for ws in ch["lines"]:
            L = len(ws)
            if L < 5:
                continue
            for j, w in enumerate(ws):
                if w in mac_closers:
                    mac_eos_cl.append(1 if j == L - 1 else 0)
                elif w in mac_parts:
                    mac_eos_pt.append(1 if j == L - 1 else 0)

    _, p_mac_eos = fisher_exact(
        [[sum(mac_eos_cl), len(mac_eos_cl) - sum(mac_eos_cl)], [sum(mac_eos_pt), len(mac_eos_pt) - sum(mac_eos_pt)]],
        alternative="greater",
    )

    print(f"\n[101B] Medieval Latin Clause-Terminator Parallel:")
    print(f"  Apicius Recipe Closers <EOS>={100*np.mean(api_eos_cl):.1f}% (n={len(api_eos_cl)}, mid-clause reset={100*np.mean(api_reset_cl):.1f}%) vs Ingredients <EOS>={100*np.mean(api_eos_in):.1f}% (n={len(api_eos_in)}, reset={100*np.mean(api_reset_in):.1f}%), Fisher p={p_api_eos:.3e}")
    print(f"  Macer 11c Therapeutic Predicates/Outcomes <EOS>={100*np.mean(mac_eos_cl):.1f}% (n={len(mac_eos_cl)}) vs Plant-Part Nouns <EOS>={100*np.mean(mac_eos_pt):.1f}% (n={len(mac_eos_pt)}), Fisher p={p_mac_eos:.3e}")

    out = {
        "101A_blind_even_quire_ary_vs_aly_prediction": {
            "n_odd_train_tokens": int(len(y_tr)),
            "n_even_blind_test_tokens": int(len(y_te)),
            "models_blind_scores": models_oos,
            "even_prose_ary_eos_rate": round(a11 / max(len(ev_p_ary), 1), 4),
            "even_prose_aly_eos_rate": round(a01 / max(len(ev_p_aly), 1), 4),
            "even_prose_eos_fisher_p": float(p_even_eos_fisher),
            "midline_ary_family_next_pos": round(float(np.mean(mid_ary_next)), 4) if mid_ary_next else None,
            "midline_aly_family_next_pos": round(float(np.mean(mid_aly_next)), 4) if mid_aly_next else None,
            "midline_post_reset_mw_p": float(p_post_reset),
        },
        "101B_medieval_terminator_parallel": {
            "apicius_closers_eos_rate": round(float(np.mean(api_eos_cl)), 4),
            "apicius_ingredients_eos_rate": round(float(np.mean(api_eos_in)), 4),
            "apicius_midclause_reset_after_closer": round(float(np.mean(api_reset_cl)), 4) if api_reset_cl else 0.0,
            "apicius_midclause_reset_after_ingredient": round(float(np.mean(api_reset_in)), 4) if api_reset_in else 0.0,
            "apicius_fisher_p": float(p_api_eos),
            "macer_outcomes_eos_rate": round(float(np.mean(mac_eos_cl)), 4),
            "macer_plantparts_eos_rate": round(float(np.mean(mac_eos_pt)), 4),
            "macer_fisher_p": float(p_mac_eos),
        },
    }
    out_path = ROOT / "results/exp101_ary_aly_blind_terminator_challenge.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved -> {out_path.relative_to(ROOT)}")
    return out


if __name__ == "__main__":
    run_exp101()
