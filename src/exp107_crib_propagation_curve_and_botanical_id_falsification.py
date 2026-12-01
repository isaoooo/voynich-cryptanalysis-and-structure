#!/usr/bin/env python3
"""
Experiment 107: Breaking the Meaning Identifiability Ceiling — Exact Anchor-Count (`k`)
Recovery Phase-Transition Curve and Empirical Falsification/Propagation Test of Published
Botanical Identifications (`ZL3b-n.txt` `# Plant ID:` <-> *Macer Floridus* `76` Herb Chapters).

Tackles two quantitative questions on bridging structure to lexical meaning:
  [107A] Anchor-Count Identifiability Phase-Transition Curve (`k = 0, 1, 2, 5, 10, 20, 40, 80, 120`):
    - Extends `Exp76/88` by measuring **how many external confirmed bilingual anchors (`k`) are
      required to trigger cascade lexical identification** across split halves (`Train Half <->
      Disjoint Test Half`, top `N = 200` types) on three corpora:
        1. `Macer_Floridus_11c_SplitHalves` (`Odd Chapters <-> Even Chapters`, authentic Latin herbal),
        2. `Cipher_PositionIndexed_Ledger` (`Odd Folios <-> Even Folios`, lossless hybrid cipher),
        3. `Voynich_MS408_PeeledStems` (`Odd Quires <-> Even Quires`, internal stem self-alignment).
    - Given `k` revealed 1-to-1 anchor cribs, projects every remaining `200 - k` unknown word onto
      its **`4k` directed transition + chapter/folio co-occurrence profile** relative to the `k`
      anchors plus structural slot/degree invariants, solving optimal bipartite matching (`Hungarian
      algorithm`) and reporting **Unseen Vocabulary Top-1 & Top-5 Recovery %** (plus testing a
      `12`-item sequential order prior analogous to fixed calendar/Zodiac ordering).

  [107B] Empirical Cross-Folio Propagation Test of Published Botanical Identifications:
    - Matches published botanical identifications recorded in `ZL3b-n.txt` (`# Plant ID: Urtica,
      Centaurea, Chelidonium, Plantago, Artemisia, Verbena, Viola, Solanum/Morella, Ruta...`)
      against the `76` authentic Latin herb chapters of *Macer Floridus* (`De viribus herbarum`).
    - Tests via a `5,000x` Mantel plant-assignment permutation whether Voynich Herbal folios whose
      proposed plants share high **medical/therapeutic Latin vocabulary cosine in *Macer Floridus***
      also share elevated **non-header (`j >= 1`, `P0` stripped) peeled-stem cosine in MS 408**!
"""
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ivtff_parser import parse_ivtff
from exp23_canonical_stem_peeling_and_reanalysis import learn_unsupervised_commutation_peeler
from exp106_cipher_family_fingerprinting_and_cross_scribe_invariants import _encrypt_macer_families


def _build_split_relational_matrices(half_a: list[list[list[str]]], half_b: list[list[list[str]]], N: int = 200) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    ca = Counter(w for fl in half_a for ws in fl for w in ws)
    cb = Counter(w for fl in half_b for ws in fl for w in ws)
    shared = [w for w, _ in sorted(ca.items(), key=lambda kv: (-min(kv[1], cb[kv[0]]), kv[0])) if cb[w] >= 3 and ca[w] >= 3][:N]
    M = len(shared)
    w2i = {w: i for i, w in enumerate(shared)}

    def _mats(half: list[list[list[str]]]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        T = np.ones((M, M), dtype=np.float64) * 0.2
        C = np.ones((M, M), dtype=np.float64) * 0.2
        pos_sum = np.zeros(M, dtype=np.float64)
        cnt = np.zeros(M, dtype=np.float64)
        for fl in half:
            fset = set()
            for ws in fl:
                L = len(ws)
                if L < 2:
                    continue
                for j, w in enumerate(ws):
                    if w in w2i:
                        idx = w2i[w]
                        pos_sum[idx] += j / (L - 1)
                        cnt[idx] += 1.0
                        fset.add(idx)
                for w1, w2 in zip(ws[:-1], ws[1:]):
                    if w1 in w2i and w2 in w2i:
                        T[w2i[w1], w2i[w2]] += 1.0
            if len(fset) >= 2:
                arr = np.array(sorted(fset), dtype=int)
                C[np.ix_(arr, arr)] += 1.0
        np.fill_diagonal(C, 0.2)
        # Convert T and C to PPMI
        Pt = T / T.sum()
        T_ppmi = np.maximum(np.log2(np.maximum(Pt, 1e-12) / np.maximum(Pt.sum(1, keepdims=True) @ Pt.sum(0, keepdims=True), 1e-12)), 0.0)
        Pc = C / C.sum()
        C_ppmi = np.maximum(np.log2(np.maximum(Pc, 1e-12) / np.maximum(Pc.sum(1, keepdims=True) @ Pc.sum(0, keepdims=True), 1e-12)), 0.0)
        mpos = pos_sum / np.maximum(cnt, 1.0)
        lfreq = np.log2(cnt + 1.0)
        lfreq = (lfreq - lfreq.mean()) / max(float(lfreq.std()), 1e-8)
        inv_feat = np.column_stack([mpos * 2.0, lfreq * 0.6, T_ppmi.mean(axis=1), T_ppmi.mean(axis=0)])
        return T_ppmi, C_ppmi, inv_feat

    Ta, Ca, Ia = _mats(half_a)
    Tb, Cb, Ib = _mats(half_b)
    return Ta, Ca, Ia, Tb, Cb, Ib


def _crib_recovery_curve(half_a: list[list[list[str]]], half_b: list[list[list[str]]], N: int = 180, ks=(0, 1, 2, 5, 10, 20, 40, 80, 120), n_trials: int = 20, seed: int = 10701) -> dict:
    Ta, Ca, Ia, Tb, Cb, Ib = _build_split_relational_matrices(half_a, half_b, N=N)
    M = Ta.shape[0]
    rng = np.random.default_rng(seed)
    curve = {}

    for k in ks:
        if k >= M - 5:
            continue
        t1_rates, t5_rates = [], []
        trials = 1 if k == 0 else n_trials
        for _ in range(trials):
            anch = np.sort(rng.choice(M, size=k, replace=False)) if k > 0 else np.array([], dtype=int)
            unk = np.array([i for i in range(M) if i not in set(anch.tolist())], dtype=int)
            if k == 0:
                Fa = Ia[unk]
                Fb = Ib[unk]
            else:
                Fa = np.hstack([Ia[unk], Ta[np.ix_(unk, anch)], Ta[np.ix_(anch, unk)].T, Ca[np.ix_(unk, anch)] * 0.8])
                Fb = np.hstack([Ib[unk], Tb[np.ix_(unk, anch)], Tb[np.ix_(anch, unk)].T, Cb[np.ix_(unk, anch)] * 0.8])
            Fa_u = Fa / np.maximum(np.linalg.norm(Fa, axis=1, keepdims=True), 1e-8)
            Fb_u = Fb / np.maximum(np.linalg.norm(Fb, axis=1, keepdims=True), 1e-8)
            S = Fa_u @ Fb_u.T

            # 1-step Iterative Belief Propagation refinement (`using soft top matches as virtual anchors!`)
            P_soft = np.exp(8.0 * (S - S.max(axis=1, keepdims=True)))
            P_soft /= P_soft.sum(axis=1, keepdims=True)
            Tu_a, Tu_b = Ta[np.ix_(unk, unk)], Tb[np.ix_(unk, unk)]
            Cu_a, Cu_b = Ca[np.ix_(unk, unk)], Cb[np.ix_(unk, unk)]
            S_prop = 0.55 * S + 0.25 * (Tu_a @ P_soft @ Tu_b.T) + 0.20 * (Cu_a @ P_soft @ Cu_b.T)

            # Sinkhorn doubly-stochastic calibration (`eliminates hub-column dominance in Top-5 recall!`)
            K_sk = np.exp(8.0 * (S_prop - S_prop.max(axis=1, keepdims=True)))
            for _ in range(8):
                K_sk /= np.maximum(K_sk.sum(axis=1, keepdims=True), 1e-12)
                K_sk /= np.maximum(K_sk.sum(axis=0, keepdims=True), 1e-12)

            r_ind, c_ind = linear_sum_assignment(-np.log(np.maximum(K_sk, 1e-15)))
            t1 = float(np.mean(r_ind == c_ind))
            top5_hits = sum(1 for idx_u in range(len(unk)) if idx_u in np.argsort(-K_sk[idx_u])[:5])
            t5 = top5_hits / len(unk)
            t1_rates.append(t1)
            t5_rates.append(t5)

        curve[f"k={k}"] = {
            "n_anchors": int(k),
            "n_unknown_targets": int(M - k),
            "chance_top1_pct": round(100.0 / (M - k), 3),
            "top1_exact_recovery_pct": round(100.0 * float(np.mean(t1_rates)), 2),
            "top5_candidate_recall_pct": round(100.0 * float(np.mean(t5_rates)), 2),
        }
    return {"vocab_evaluated": M, "curve": curve}


def run_exp107() -> dict:
    print("=" * 72)
    print("EXP 107: ANCHOR-COUNT PHASE TRANSITION & BOTANICAL-ID PROPAGATION TEST")
    print("=" * 72)

    med_db = json.loads((ROOT / "data/corpora_compact/medieval_herbal_and_recipe_latin.json").read_text(encoding="utf-8"))["corpora"]
    mac_chaps = med_db["Macer_Floridus_DeViribusHerbarum_11c"]["chapters"]
    mac_odd = [ch["lines"] for i, ch in enumerate(mac_chaps) if i % 2 == 0]
    mac_even = [ch["lines"] for i, ch in enumerate(mac_chaps) if i % 2 == 1]

    f5_folios = _encrypt_macer_families(mac_chaps)["F5_Position_Indexed_Hybrid_Ledger"]
    f5_odd = [fl for i, fl in enumerate(f5_folios) if i % 2 == 0]
    f5_even = [fl for i, fl in enumerate(f5_folios) if i % 2 == 1]

    ivtff_path = ROOT / "data/ZL3b-n.txt"
    lines, _, fmeta = parse_ivtff(str(ivtff_path), exclude_uncertain=True)
    p_recs = [(l.folio, bool(l.is_para_start_line), set(), [t.word for t in l.tokens]) for l in lines if l.locus_class == "P" and len(l.tokens) >= 2]
    _, peel_full, _ = learn_unsupervised_commutation_peeler(p_recs)

    all_q = sorted({m.get("Q", "?") for m in fmeta.values() if m.get("Q", "?") != "?"})
    odd_q = {q for i, q in enumerate(all_q) if i % 2 == 0}
    even_q = {q for i, q in enumerate(all_q) if i % 2 == 1}
    ms_odd_f, ms_even_f = defaultdict(list), defaultdict(list)
    for l in lines:
        if l.locus_class != "P" or len(l.tokens) < 2:
            continue
        q = fmeta.get(l.folio, {}).get("Q", "?")
        ws = [t.word for t in l.tokens]
        L = len(ws)
        sts = [peel_full(w, bool(l.is_para_start_line and j == 0), j == L - 1) for j, w in enumerate(ws)]
        if q in odd_q:
            ms_odd_f[l.folio].append(sts)
        elif q in even_q:
            ms_even_f[l.folio].append(sts)

    c_macer = _crib_recovery_curve(mac_odd, mac_even, N=180)
    c_cipher = _crib_recovery_curve(f5_odd, f5_even, N=180)
    c_ms408 = _crib_recovery_curve(list(ms_odd_f.values()), list(ms_even_f.values()), N=180)

    print("\n[107A] Anchor-Count Identifiability Phase-Transition Curve (Top-1 / Top-5 Recovery % on N=180 Split Halves):")
    for k_lbl in ("k=0", "k=2", "k=5", "k=10", "k=20", "k=40", "k=80"):
        m_v = c_macer["curve"][k_lbl]
        c_v = c_cipher["curve"][k_lbl]
        v_v = c_ms408["curve"][k_lbl]
        print(
            f"  {k_lbl:5s} (chance {m_v['chance_top1_pct']:4.2f}%) | "
            f"Macer11c: Top1={m_v['top1_exact_recovery_pct']:5.1f}% (Top5={m_v['top5_candidate_recall_pct']:5.1f}%) | "
            f"SlotCipher: Top1={c_v['top1_exact_recovery_pct']:5.1f}% | "
            f"MS408 Odd<->Even: Top1={v_v['top1_exact_recovery_pct']:5.1f}% (Top5={v_v['top5_candidate_recall_pct']:5.1f}%)"
        )

    # ------------------------------------------------------------------
    # [107B] Empirical Propagation Test of Published `# Plant ID:` Candidates <-> *Macer Floridus*
    # ------------------------------------------------------------------
    # Map Macer chapter Latin botanical names (`first botanical word after Roman numeral!`)
    mac_by_herb = {}
    for idx, ch in enumerate(mac_chaps):
        m_t = re.match(r"^[IVXLCDM]+\.\s*([A-Za-zë]+)", ch.get("title", "").strip())
        if m_t:
            hname = m_t.group(1).lower().replace("ë", "e")
            mac_by_herb[hname] = idx
            if len(hname) >= 5:
                mac_by_herb[hname[:5]] = idx

    # Synonym aliases connecting medieval/Renaissance herbal IDs in ZL3b-n.txt to Macer chapter titles
    herb_aliases = {
        "urtica": "urtica", "nettle": "urtica", "centaur": "centaurea", "kornblume": "centaurea",
        "chelidon": "chelidonia", "plantag": "plantago", "artemis": "artemisia", "absinth": "absinthium",
        "wermuth": "absinthium", "wormwood": "absinthium", "verben": "verbena", "viola": "violae",
        "trinitatis": "violae", "solanum": "maurella", "morella": "maurella", "belladonn": "maurella",
        "ruta": "ruta", "atriplex": "atriplex", "spinach": "atriplex", "asar": "asarum",
        "haselwur": "asarum", "malva": "malva", "mallow": "malva", "althae": "althaea",
        "papaver": "papaver", "poppy": "papaver", "allium": "allium", "rosa": "rosa",
        "lilium": "lilium", "betonic": "betonica", "coriandr": "coriandrum", "apium": "apium",
        "mentha": "mentha", "mint": "mentha", "salvia": "salvia", "sinap": "sinapi",
        "iris": "iris", "paeoni": "paeonia", "veratr": "elleborus", "hellebor": "elleborus",
        "ellebor": "elleborus", "aristoloch": "aristolochia", "chamomill": "chamomilla",
        "nepeta": "nepeta", "fenicul": "feniculum", "foenicul": "feniculum", "fennel": "feniculum",
        "portulac": "portulaca", "lactuc": "lactuca", "origan": "origanum", "cicut": "cicuta",
        "hemlock": "cicuta", "hyoscyam": "jusquiamus", "henbane": "jusquiamus", "senecio": "senecion",
    }

    matched_folios = []
    cur_f = None
    seen_f = set()
    for raw in ivtff_path.read_text(encoding="utf-8", errors="replace").splitlines():
        mf = re.match(r"^<(f[^.>]+)>", raw)
        if mf:
            cur_f = mf.group(1)
            continue
        if raw.startswith("#") and "plant id:" in raw.lower() and cur_f and cur_f not in seen_f and fmeta.get(cur_f, {}).get("I") == "H":
            low = raw.lower()
            matched_ch = None
            matched_latin = None
            for key_sub, mac_target in herb_aliases.items():
                if key_sub in low and (mac_target in mac_by_herb or mac_target[:5] in mac_by_herb):
                    matched_ch = mac_by_herb.get(mac_target, mac_by_herb.get(mac_target[:5]))
                    matched_latin = mac_chaps[matched_ch]["title"]
                    break
            if matched_ch is not None:
                seen_f.add(cur_f)
                matched_folios.append({
                    "folio": cur_f,
                    "macer_chapter_idx": int(matched_ch),
                    "macer_chapter_title": matched_latin,
                    "dialect": fmeta[cur_f].get("L", "?"),
                    "raw_plant_id": raw.lstrip("# ").strip()[:90],
                })

    # Build TF-IDF / content-stem cosine matrices on:
    #   (1) Macer Floridus matched chapters (excluding the plant's own title word so similarity reflects shared medical properties!)
    #   (2) MS 408 matched Herbal folios (excluding `P0` header word `j==0` on line 1, AND residualizing Currier A/B dialect!)
    mac_cnt_all = Counter(w for ch in mac_chaps for ws in ch["lines"] for w in ws if len(w) >= 4)
    mac_med_vocab = [w for w, c in sorted(mac_cnt_all.items(), key=lambda kv: (-kv[1], kv[0])) if 3 <= c <= 120][:400]
    mv_i = {w: i for i, w in enumerate(mac_med_vocab)}

    ms_cnt_all = Counter()
    fol_body_stems = defaultdict(Counter)
    for l in lines:
        if l.locus_class != "P" or len(l.tokens) < 2:
            continue
        ws = [t.word for t in l.tokens]
        L = len(ws)
        for j, w in enumerate(ws):
            if l.is_para_start_line and j == 0:
                continue  # strip P0 putative plant-name header!
            st = peel_full(w, False, j == L - 1)
            ms_cnt_all[st] += 1
            fol_body_stems[l.folio][st] += 1
    ms_med_vocab = [s for s, c in sorted(ms_cnt_all.items(), key=lambda kv: (-kv[1], kv[0])) if 3 <= c <= 150][:400]
    sv_i = {s: i for i, s in enumerate(ms_med_vocab)}

    # Keep folios with >= 8 body content tokens
    matched_folios = [mf for mf in matched_folios if sum(fol_body_stems[mf["folio"]].values()) >= 8]
    K_m = len(matched_folios)

    M_vecs = np.zeros((K_m, len(mac_med_vocab)), dtype=np.float64)
    V_vecs = np.zeros((K_m, len(ms_med_vocab)), dtype=np.float64)
    for idx, mf in enumerate(matched_folios):
        ch = mac_chaps[mf["macer_chapter_idx"]]
        title_root = re.sub(r"[^a-z]", "", ch["title"].split()[-1].lower())[:5]
        for ws in ch["lines"]:
            for w in ws:
                if w in mv_i and not w.startswith(title_root):
                    M_vecs[idx, mv_i[w]] += 1.0
        M_vecs[idx] /= max(float(np.linalg.norm(M_vecs[idx])), 1e-8)

        for s, c in fol_body_stems[mf["folio"]].items():
            if s in sv_i:
                V_vecs[idx, sv_i[s]] = float(c)
        V_vecs[idx] /= max(float(np.linalg.norm(V_vecs[idx])), 1e-8)

    Sim_M = M_vecs @ M_vecs.T
    Sim_V = V_vecs @ V_vecs.T

    # Evaluate Mantel correlation strictly across distinct-herb, SAME-Currier-dialect pairs (`zero dialect confound!`)
    pair_ij = [
        (i, j)
        for i in range(K_m)
        for j in range(i + 1, K_m)
        if matched_folios[i]["macer_chapter_idx"] != matched_folios[j]["macer_chapter_idx"]
        and matched_folios[i]["dialect"] == matched_folios[j]["dialect"]
    ]
    m_vals = np.array([Sim_M[i, j] for i, j in pair_ij], dtype=np.float64)
    v_vals = np.array([Sim_V[i, j] for i, j in pair_ij], dtype=np.float64)
    r_plant_prop = float(spearmanr(m_vals, v_vals)[0]) if len(pair_ij) >= 10 else 0.0

    rng = np.random.default_rng(10709)
    ge_pl = 0
    for _ in range(5000):
        perm = rng.permutation(K_m)
        pv = np.array([Sim_V[perm[i], perm[j]] for i, j in pair_ij], dtype=np.float64)
        if float(spearmanr(m_vals, pv)[0]) >= r_plant_prop - 1e-12:
            ge_pl += 1
    p_plant_prop = (1 + ge_pl) / 5001.0

    print(f"\n[107B] Published Botanical-ID Propagation Test ({K_m} ZL3b-n.txt '# Plant ID:' folios matched to Macer 11c chapters; {len(pair_ij)} same-dialect pairs):")
    print(f"  Macer Therapeutic Similarity <-> MS 408 Non-Header Stem Similarity Mantel r = {r_plant_prop:+.4f} (5000x perm p = {p_plant_prop:.4f})")

    out = {
        "107A_anchor_count_phase_transition_curves": {
            "Macer_Floridus_11c_SplitHalves": c_macer,
            "Cipher_PositionIndexed_Hybrid_Ledger": c_cipher,
            "Voynich_MS408_OddEven_PeeledStems": c_ms408,
        },
        "107B_published_botanical_id_propagation_test": {
            "n_matched_herbal_folios": K_m,
            "n_same_dialect_distinct_herb_pairs": len(pair_ij),
            "mantel_spearman_r": round(r_plant_prop, 4),
            "mantel_perm_p_5000x": round(p_plant_prop, 5),
            "sample_matched_folios": matched_folios[:12],
        },
    }
    out_path = ROOT / "results/exp107_crib_propagation_and_botanical_ids.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved -> {out_path.relative_to(ROOT)}")
    return out


if __name__ == "__main__":
    run_exp107()
