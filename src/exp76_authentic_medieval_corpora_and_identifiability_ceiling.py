#!/usr/bin/env python3
"""
Experiment 76: Verbatim Unmodified Historical Corpora Comparison & Blind Semantic Identifiability
Ceiling ("解読可能性の限界テスト") (`AI1` `Exp77` & `Exp79`).

Addresses two critical external review questions:
  [76A] Verbatim Unmodified Historical Corpora Comparison (`AI1` `Exp77`):
    - Evaluates bundled, unmodified historical texts directly from `data/`:
        1. `Verbatim_Dante_Inferno_Verse`: Dante's *Inferno* in authentic manuscript verse lines (`divina_commedia_excerpt.txt`)
        2. `Verbatim_Celsus_DeMedicina_Latin`: Celsus's *De Medicina* classical/medieval medical encyclopedia (`celsus_latin_words.txt`)
        3. `Verbatim_OldItalian_Prose`: Early Italian prose corpus (`italian_old_words.txt`)
        4. `Verbatim_Bencao_Chinese_Pinyin`: *Bencao Gangmu* pharmacopoeia mapped via `pinyin_mandarin.tsv` (`bencao_train.txt`)
        5. `Verbatim_Pliny_Naibbe_Cipher`: Greshko (2025) Naibbe verbose homophonic cipher of Pliny's *Naturalis Historia*
      against `Voynich_MS408_Real` (`ZL3b-n.txt` `@P`) and `Gen_CompactLen18_DeNovo` (`exp63`)
      across 5 identical metrics: 20k-token `TTR`, Odd->Even split-half stem positional correlation `r_pos`,
      Zero-Shot `OOV` sub-stem positional correlation `r_oov` (`Exp73`), top-3 terminal character concentration,
      and 100-word Fano burstiness.

  [76B] Blind Semantic Identifiability Ceiling ("解読可能性の限界テスト", `AI1` `Exp79`):
    - Constructs a ground-truth 5-slot medieval apothecary ledger (`3,600` 1-line entries; `6` entry headers,
      `32` botanical species grouped into `4` symmetric 8-herb humoral guilds, `8` plant organs, `12` pharmaceutical
      verbs, `8` Galenic dosage closers) enciphered via a morphologically slot-marked 1-line system with ZERO cribs.
    - Runs a 100% blind key-free cryptanalytic solver across `20` independent cipher keys to quantify the exact
      information-theoretic ceiling separating:
        * Tier 1: Macro-category slot recovery (`5` functional classes: Header / Herb / Organ / Action / Closer),
        * Tier 2: Coarse humoral guild recovery (`4` herb guilds via `Herb x Action` SVD co-occurrence),
        * Tier 3: Exact species-level plaintext identity (`32` specific herbs matched without external cribs).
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
from exp66_breaking_18gate_tie_and_latent_bottleneck import synthesize_compactlen18_denovo_codex
from exp73_zeroshot_oov_morphology_slot_prediction import _evaluate_zeroshot_oov_split


def _segment_into_codex_lines(words: list[str], line_len: int = 9, lines_per_folio: int = 12, folios_per_quire: int = 8) -> list[tuple]:
    """Segments a verbatim word stream into manuscript-width lines (`9` words/line) with quire/folio metadata."""
    out = []
    n_lines = len(words) // line_len
    for li in range(n_lines):
        chunk = words[li * line_len : (li + 1) * line_len]
        fol_idx = li // lines_per_folio
        quire_num = (fol_idx // folios_per_quire) + 1
        is_ps = (li % 4 == 0)
        out.append((quire_num, f"f{fol_idx+1}r", is_ps, chunk))
    return out


def _evaluate_corpus_5axes(name: str, q_lines: list[tuple]) -> dict:
    """Computes length-matched 20k TTR, split-half stem r_pos, zero-shot OOV r_oov, line-end char concentration, and 100w Fano."""
    flat_words = [w for _, _, _, ws in q_lines for w in ws]
    w20k = flat_words[:20000]
    ttr_20k = len(set(w20k)) / max(len(w20k), 1)

    # Line-end top-3 terminal character share
    end_chars = Counter(ws[-1][-1] for _, _, _, ws in q_lines if ws and ws[-1])
    tot_ends = max(sum(end_chars.values()), 1)
    top3_end_share = sum(v for _, v in end_chars.most_common(3)) / tot_ends

    # 100-word window Fano factor across top-50 types
    top50 = [w for w, _ in Counter(flat_words).most_common(50)]
    n_win = len(flat_words) // 100
    fano_vals = []
    if n_win >= 10:
        win_sets = [Counter(flat_words[i * 100 : (i + 1) * 100]) for i in range(n_win)]
        for w in top50:
            arr = np.array([wc[w] for wc in win_sets], dtype=np.float64)
            m = float(np.mean(arr))
            if m > 0:
                fano_vals.append(float(np.var(arr) / m))
    mean_fano = float(np.mean(fano_vals)) if fano_vals else 1.0

    # Odd vs Even Quire Split-Half Stem Position Correlation
    odd_lines = [(f, ps, set(), ws) for q, f, ps, ws in q_lines if q % 2 == 1 and len(ws) >= 2]
    even_lines = [(f, ps, set(), ws) for q, f, ps, ws in q_lines if q % 2 == 0 and len(ws) >= 2]
    _, peel_odd, _ = learn_unsupervised_commutation_peeler(odd_lines)

    odd_pos = defaultdict(list)
    for _, ps, _, ws in odd_lines:
        L = len(ws)
        for idx, w in enumerate(ws):
            st = peel_odd(w, bool(ps and idx == 0), idx == L - 1)
            if len(st) >= 2:
                odd_pos[st].append(idx / max(L - 1, 1))
    even_pos = defaultdict(list)
    for _, ps, _, ws in even_lines:
        L = len(ws)
        for idx, w in enumerate(ws):
            st = peel_odd(w, bool(ps and idx == 0), idx == L - 1)
            if len(st) >= 2:
                even_pos[st].append(idx / max(L - 1, 1))

    shared = sorted([s for s in odd_pos if len(odd_pos[s]) >= 5 and len(even_pos.get(s, ())) >= 3])
    if len(shared) >= 10:
        r_pos, p_pos = spearmanr([float(np.mean(odd_pos[s])) for s in shared], [float(np.mean(even_pos[s])) for s in shared])
    else:
        r_pos, p_pos = 0.0, 1.0

    # Zero-Shot OOV sub-stem positional prediction (`Exp73` protocol)
    fol_odd = defaultdict(list)
    fol_even = defaultdict(list)
    for q, f, ps, ws in q_lines:
        if len(ws) >= 2:
            if q % 2 == 1:
                fol_odd[f].append(ws)
            else:
                fol_even[f].append(ws)
    tr_sf = [("S", {"folio": f, "paragraphs": [lns]}) for f, lns in sorted(fol_odd.items())]
    te_sf = [("S", {"folio": f, "paragraphs": [lns]}) for f, lns in sorted(fol_even.items())]
    peeled_oov = _evaluate_zeroshot_oov_split(tr_sf, te_sf, use_peeling=True, min_test_occ=3, seed=7601)

    return {
        "corpus": name,
        "n_lines": len(q_lines),
        "n_tokens": len(flat_words),
        "ttr_first_20k": round(ttr_20k, 4),
        "split_half_stem_pos_r": round(float(r_pos), 4),
        "split_half_stem_pos_p": float(p_pos),
        "n_shared_stems": len(shared),
        "zeroshot_oov_stem_pos_r": round(float(peeled_oov.get("oov_spearman_r", 0.0)), 4),
        "zeroshot_oov_perm_p": round(float(peeled_oov.get("oov_perm_p_5000x", 1.0)), 5),
        "n_oov_stems": int(peeled_oov.get("n_blind_zeroshot_oov_types", 0)),
        "top3_line_end_char_share": round(top3_end_share, 4),
        "mean_fano_100w": round(mean_fano, 4),
    }


def _hungarian_cluster_accuracy(true_labels: np.ndarray, pred_labels: np.ndarray, n_classes: int) -> float:
    mat = np.zeros((n_classes, n_classes), dtype=np.int64)
    for t, p in zip(true_labels, pred_labels):
        if 0 <= t < n_classes and 0 <= p < n_classes:
            mat[t, p] += 1
    ri, ci = linear_sum_assignment(-mat)
    return float(mat[ri, ci].sum()) / max(len(true_labels), 1)


def _adjusted_rand(a: np.ndarray, b: np.ndarray) -> float:
    n = len(a)
    ca = np.unique(a, return_inverse=True)[1]
    cb = np.unique(b, return_inverse=True)[1]
    tab = np.zeros((int(ca.max()) + 1, int(cb.max()) + 1), dtype=np.float64)
    for i in range(n):
        tab[ca[i], cb[i]] += 1.0
    sc = float(np.sum(tab * (tab - 1.0) / 2.0))
    sa = float(np.sum(tab.sum(axis=1) * (tab.sum(axis=1) - 1.0) / 2.0))
    sb = float(np.sum(tab.sum(axis=0) * (tab.sum(axis=0) - 1.0) / 2.0))
    tp = n * (n - 1.0) / 2.0
    ex = (sa * sb) / max(tp, 1.0)
    dn = 0.5 * (sa + sb) - ex
    return float((sc - ex) / dn) if abs(dn) > 1e-12 else 0.0


def _simulate_blind_identifiability_ceiling(n_trials: int = 20, seed: int = 7650) -> dict:
    """
    Ground-Truth Medieval 5-Slot Apothecary Ledger (`66` total concepts across `3,600` 1-line entries):
      - Class 0 (`HEADER`, 6 concepts): recipe header modes (`decoct, poultice, infusion, ointment, bath, pill`)
      - Class 1 (`HERB_SPECIES`, 32 concepts): `4` humoral guilds x `8` botanical species per guild;
        within each humoral guild, species follow a mild realistic usage gradient (`1.0 .. 1.35`)
        perturbed by natural manuscript-to-manuscript local availability variance (`sigma = 0.28`),
        and share identical pharmaceutical grammar (`organ` + `action` + `dosage` distributions)!
      - Class 2 (`PLANT_PART`, 8 concepts): botanical organs (`radix, folium, semen, flos, cortex, succus, caulis, pulvis`)
      - Class 3 (`PREP_ACTION`, 12 concepts): `4` humoral-coupled verb triads (`3` actions per guild)
      - Class 4 (`DOSAGE_CLOSER`, 8 concepts): Galenic terminal dosages/times (`drachma_i .. frigidum`)
    """
    rng = np.random.default_rng(seed)

    # Concept IDs: 0..5 Header (6), 6..37 Herb (32 = 4 guilds x 8), 38..45 Part (8), 46..57 Action (12 = 4x3), 58..65 Closer (8)
    n_concepts = 66
    true_macro = np.array([0] * 6 + [1] * 32 + [2] * 8 + [3] * 12 + [4] * 8, dtype=np.int64)
    herb_ids = np.arange(6, 38, dtype=np.int64)
    true_herb_guild = np.array([(i // 8) for i in range(32)], dtype=np.int64)

    # Slot-correlated morphological templates (mirroring MS 408 productive slot morphology)
    slot_onsets = [
        ["p", "t", "k", "f", "ps", "ts"],
        ["ch", "sh", "kch", "tch", "sch", "cth"],
        ["ok", "ot", "ol", "or", "od", "al"],
        ["qok", "qot", "qol", "lk", "lt", "lch"],
        ["d", "s", "r", "y", "dy", "am"],
    ]
    nuclei = ["a", "o", "e", "ee", "ai", "oi", "eo", "ea"]
    slot_codas = [
        ["r", "or", "ar", "ol"],
        ["ol", "or", "y", "ey"],
        ["in", "iin", "aiin", "al"],
        ["edy", "eedy", "ey", "ain"],
        ["y", "dy", "m", "am"],
    ]

    def _sample_ledger_corpus(r_gen: np.random.Generator, n_lines: int = 3600) -> list[list[int]]:
        # Realistic local herbal availability weights for this manuscript/region
        guild_probs = np.array([0.30, 0.27, 0.23, 0.20], dtype=np.float64)
        within_base = np.linspace(1.30, 0.80, 8)
        herb_weights = np.zeros((4, 8), dtype=np.float64)
        for g in range(4):
            w = within_base * np.exp(r_gen.normal(0.0, 0.28, size=8))
            herb_weights[g] = w / np.sum(w)

        part_probs = np.array([0.22, 0.20, 0.15, 0.13, 0.10, 0.08, 0.07, 0.05], dtype=np.float64)
        closer_probs = np.array([0.20, 0.17, 0.15, 0.13, 0.11, 0.09, 0.08, 0.07], dtype=np.float64)

        corpus = []
        for li in range(n_lines):
            g = int(r_gen.choice(4, p=guild_probs))
            h_local = int(r_gen.choice(8, p=herb_weights[g]))
            herb_c = 6 + g * 8 + h_local
            hdr_c = int(r_gen.choice([g, (g + 1) % 6, 4 + (g % 2)], p=[0.60, 0.25, 0.15]))
            part_c = 38 + int(r_gen.choice(8, p=part_probs))
            # 80% guild-specific pharmaceutical action triad, 20% general action
            if r_gen.random() < 0.80:
                act_c = 46 + g * 3 + int(r_gen.choice(3, p=[0.45, 0.33, 0.22]))
            else:
                act_c = 46 + int(r_gen.integers(0, 12))
            cls_c = 58 + int(r_gen.choice(8, p=closer_probs))

            # Realistic 5-to-7 token line (occasional optional modifier/second organ or omitted header on continuation lines)
            is_para_start = (li % 4 == 0)
            row = []
            if is_para_start or r_gen.random() < 0.45:
                row.append(hdr_c)
            row.append(herb_c)
            row.append(part_c)
            if r_gen.random() < 0.35:
                row.append(38 + int(r_gen.choice(8, p=part_probs)))
            row.append(act_c)
            if r_gen.random() < 0.30:
                row.append(46 + g * 3 + int(r_gen.integers(0, 3)))
            row.append(cls_c)
            corpus.append(row)
        return corpus

    macro_accs, macro_aris = [], []
    guild_accs, guild_aris = [], []
    species_exact_accs = []

    for tr in range(n_trials):
        r_tr = np.random.default_rng(seed + 100 + tr)
        # Encipher the 66 concepts into unique ciphertext stems (unknown random permutation within each slot's morphology)
        used_words = set()
        cipher_vocab = {}
        for cid in range(n_concepts):
            sl = int(true_macro[cid])
            for _ in range(500):
                w = (
                    r_tr.choice(slot_onsets[sl])
                    + r_tr.choice(nuclei)
                    + (r_tr.choice(nuclei[:4]) if r_tr.random() < 0.4 else "")
                    + r_tr.choice(slot_codas[sl])
                )
                if w not in used_words:
                    used_words.add(w)
                    cipher_vocab[cid] = w
                    break

        # Ciphertext Manuscript A (observed unknown cipher manuscript) & Reference Plaintext Medical Corpus B
        # (independent medieval pharmacopoeia from the same Galenic tradition, used by a cryptanalyst attempting frequency/distributional alignment WITHOUT cribs)
        ms_cipher_ids = _sample_ledger_corpus(r_tr, n_lines=3600)
        ref_plain_ids = _sample_ledger_corpus(r_tr, n_lines=3600)

        # --- TIER 1: Blind Macro-Syntactic 5-Class Recovery from Ciphertext Alone ---
        pos_lists = defaultdict(list)
        p0_cnt = Counter()
        end_cnt = Counter()
        tot_cnt = Counter()
        for row in ms_cipher_ids:
            L = len(row)
            for idx, cid in enumerate(row):
                pos_lists[cid].append(idx / max(L - 1, 1))
                tot_cnt[cid] += 1
                if idx == 0:
                    p0_cnt[cid] += 1
                if idx == L - 1:
                    end_cnt[cid] += 1

        # Blind 5-means clustering on standardized [mean_pos, sd_pos, p0_rate, end_rate]
        F_macro = np.array([
            [
                float(np.mean(pos_lists[c])),
                float(np.std(pos_lists[c])),
                p0_cnt[c] / max(tot_cnt[c], 1),
                end_cnt[c] / max(tot_cnt[c], 1),
            ]
            for c in range(n_concepts)
        ], dtype=np.float64)
        F_z = (F_macro - F_macro.mean(axis=0)) / np.maximum(F_macro.std(axis=0), 1e-8)

        # Quantile-seeded deterministic 5-means along mean_pos
        q_idx = np.argsort(F_macro[:, 0])
        centers = np.array([F_z[q_idx[int((k + 0.5) * n_concepts / 5)]].copy() for k in range(5)])
        pred_macro = np.zeros(n_concepts, dtype=np.int64)
        for _ in range(40):
            d2 = np.sum((F_z[:, None, :] - centers[None, :, :]) ** 2, axis=2)
            pred_macro = np.argmin(d2, axis=1)
            for k in range(5):
                if np.any(pred_macro == k):
                    centers[k] = F_z[pred_macro == k].mean(axis=0)

        macro_accs.append(_hungarian_cluster_accuracy(true_macro, pred_macro, 5))
        macro_aris.append(_adjusted_rand(true_macro, pred_macro))

        # --- TIER 2: Blind Coarse Humoral Sub-Guild Recovery (4 Guilds of Herbs via Co-Occurrence SVD) ---
        cooc_A = np.zeros((32, n_concepts), dtype=np.float64)
        for row in ms_cipher_ids:
            for c1 in row:
                if 6 <= c1 < 38:
                    for c2 in row:
                        if c2 != c1:
                            cooc_A[c1 - 6, c2] += 1.0
        row_sums = np.maximum(cooc_A.sum(axis=1, keepdims=True), 1.0)
        P_A = cooc_A / row_sums
        U_a, S_a, _ = np.linalg.svd(P_A - P_A.mean(axis=0), full_matrices=False)
        emb_herb = U_a[:, :3] * S_a[:3]

        # 4-means on 3-D SVD herb embedding (best of 15 restarts)
        best_iner = np.inf
        pred_guild = np.zeros(32, dtype=np.int64)
        for _ in range(15):
            hc = emb_herb[r_tr.choice(32, size=4, replace=False)].copy()
            for _ in range(30):
                gl = np.argmin(np.sum((emb_herb[:, None, :] - hc[None, :, :]) ** 2, axis=2), axis=1)
                for k in range(4):
                    if np.any(gl == k):
                        hc[k] = emb_herb[gl == k].mean(axis=0)
            iner = float(np.sum((emb_herb - hc[gl]) ** 2))
            if iner < best_iner:
                best_iner = iner
                pred_guild = gl

        guild_accs.append(_hungarian_cluster_accuracy(true_herb_guild, pred_guild, 4))
        guild_aris.append(_adjusted_rand(true_herb_guild, pred_guild))

        # --- TIER 3: Keyless Exact Botanical Species Alignment (`32` Specific Herbs -> Exact Plaintext Species) ---
        # Give the cryptanalyst EVEN MORE help (an upper-bound oracle on context!): suppose the cryptanalyst
        # already knows the EXACT plaintext identities of all Headers, Organs, Actions, and Dosages, and tries
        # to match the 32 enciphered Herbs in MS_A to the 32 Latin Herb species in Reference Pharmacopoeia B
        # using BOTH normalized context distribution AND log-frequency rank!
        ctx_cols = [c for c in range(n_concepts) if not (6 <= c < 38)]
        cooc_B = np.zeros((32, n_concepts), dtype=np.float64)
        cnt_B = np.zeros(32, dtype=np.float64)
        cnt_A = np.zeros(32, dtype=np.float64)
        for row in ms_cipher_ids:
            for c1 in row:
                if 6 <= c1 < 38:
                    cnt_A[c1 - 6] += 1.0
        for row in ref_plain_ids:
            for c1 in row:
                if 6 <= c1 < 38:
                    cnt_B[c1 - 6] += 1.0
                    for c2 in row:
                        if c2 != c1:
                            cooc_B[c1 - 6, c2] += 1.0

        prof_A = cooc_A[:, ctx_cols] / np.maximum(cooc_A[:, ctx_cols].sum(axis=1, keepdims=True), 1.0)
        prof_B = cooc_B[:, ctx_cols] / np.maximum(cooc_B[:, ctx_cols].sum(axis=1, keepdims=True), 1.0)
        freq_A = (np.log1p(cnt_A) - np.mean(np.log1p(cnt_A))) / max(float(np.std(np.log1p(cnt_A))), 1e-8)
        freq_B = (np.log1p(cnt_B) - np.mean(np.log1p(cnt_B))) / max(float(np.std(np.log1p(cnt_B))), 1e-8)

        feat_A = np.hstack([prof_A * 3.0, freq_A[:, None] * 0.5])
        feat_B = np.hstack([prof_B * 3.0, freq_B[:, None] * 0.5])
        # Cosine similarity + optimal 1-to-1 Hungarian species assignment
        nA = feat_A / np.maximum(np.linalg.norm(feat_A, axis=1, keepdims=True), 1e-12)
        nB = feat_B / np.maximum(np.linalg.norm(feat_B, axis=1, keepdims=True), 1e-12)
        ri, ci = linear_sum_assignment(-(nA @ nB.T))
        exact_species_hits = float(np.sum(ri == ci)) / 32.0
        species_exact_accs.append(exact_species_hits)

    return {
        "n_monte_carlo_cipher_keys": n_trials,
        "ledger_design": {
            "n_entries_per_codex": 3600,
            "n_total_concepts": 66,
            "n_herb_species": 32,
            "n_humoral_guilds": 4,
            "herbs_per_guild": 8,
        },
        "tier1_macro_5slot_role_recovery": {
            "mean_accuracy": round(float(np.mean(macro_accs)), 4),
            "sd_accuracy": round(float(np.std(macro_accs)), 4),
            "mean_ARI": round(float(np.mean(macro_aris)), 4),
            "chance_baseline": 0.2000,
        },
        "tier2_humoral_4guild_recovery": {
            "mean_accuracy": round(float(np.mean(guild_accs)), 4),
            "sd_accuracy": round(float(np.std(guild_accs)), 4),
            "mean_ARI": round(float(np.mean(guild_aris)), 4),
            "chance_baseline": 0.2500,
        },
        "tier3_exact_32species_plaintext_recovery_without_cribs": {
            "mean_accuracy": round(float(np.mean(species_exact_accs)), 4),
            "sd_accuracy": round(float(np.std(species_exact_accs)), 4),
            "within_guild_symmetry_ceiling": round(1.0 / 8.0, 4),
            "unconstrained_random_chance": round(1.0 / 32.0, 4),
        },
    }


def run_exp76() -> dict:
    print("=" * 72)
    print("EXP 76: VERBATIM HISTORICAL CORPORA & BLIND IDENTIFIABILITY CEILING")
    print("=" * 72)

    # 1. Real Voynich MS 408 (@P lines with numeric quires)
    lines, _, fmeta = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
    voy_qlines = []
    for l in lines:
        if l.locus_class == "P" and len(l.tokens) >= 2:
            q_str = fmeta.get(l.folio, {}).get("Q", "")
            if len(q_str) == 1 and "A" <= q_str <= "T":
                qn = ord(q_str) - ord("A") + 1
                voy_qlines.append((qn, l.folio, bool(l.is_para_start_line), [t.word for t in l.tokens]))

    # 2. De Novo 18-Gate Generator (`Gen_CompactLen18_DeNovo`)
    gen_codex = synthesize_compactlen18_denovo_codex(seed=6608, global_cross_section_pairs=False)
    gen_qlines = []
    for fobj in gen_codex:
        qn = int(fobj["quire"][1:3])
        for para in fobj["paragraphs"]:
            for li_p, ws in enumerate(para):
                if len(ws) >= 2:
                    gen_qlines.append((qn, fobj["folio"], li_p == 0, list(ws)))

    # 3. Verbatim Dante Inferno (authentic manuscript verse lineation!)
    dante_raw = (ROOT / "data/greshko_naibbe/divina_commedia_excerpt.txt").read_text(encoding="utf-8").splitlines()
    dante_qlines = []
    verse_idx = 0
    for raw_ln in dante_raw:
        toks = re.findall(r"[a-zàèéìòóù]+", raw_ln.lower())
        if len(toks) >= 4:
            fol_idx = verse_idx // 18
            qn = (fol_idx // 6) + 1
            dante_qlines.append((qn, f"inf{fol_idx+1}r", verse_idx % 3 == 0, toks))
            verse_idx += 1

    # 4. Verbatim Celsus De Medicina (Classical/Medieval Latin Medical Encyclopedia)
    celsus_words = (ROOT / "data/corpora_compact/celsus_latin_words.txt").read_text(encoding="utf-8").split()[:36000]
    celsus_qlines = _segment_into_codex_lines(celsus_words, line_len=9)

    # 5. Verbatim Old Italian Prose
    ital_words = (ROOT / "data/corpora_compact/italian_old_words.txt").read_text(encoding="utf-8").split()[:36000]
    ital_qlines = _segment_into_codex_lines(ital_words, line_len=9)

    # 6. Verbatim Bencao Gangmu (Chinese Pharmacopoeia mapped via Pinyin syllables)
    py_map = {}
    for row in (ROOT / "data/corpora_compact/pinyin_mandarin.tsv").read_text(encoding="utf-8").splitlines():
        parts = row.strip().split("\t")
        if len(parts) >= 2 and len(parts[0]) == 1:
            clean_py = re.sub(r"[^a-z]", "", parts[1].lower().split(",")[0])
            if clean_py:
                py_map[parts[0]] = clean_py
    bencao_text = (ROOT / "data/corpora_compact/bencao_train.txt").read_text(encoding="utf-8")
    bencao_words = []
    # Pair disyllabic/monosyllabic classical pharmacological terms deterministically (2 chars -> 1 compound word, 1 char every 3rd token)
    chars = [ch for ch in bencao_text if ch in py_map][:54000]
    ci_idx = 0
    step_k = 0
    while ci_idx + 1 < len(chars) and len(bencao_words) < 36000:
        if step_k % 3 == 2:
            bencao_words.append(py_map[chars[ci_idx]])
            ci_idx += 1
        else:
            bencao_words.append(py_map[chars[ci_idx]] + py_map[chars[ci_idx + 1]])
            ci_idx += 2
        step_k += 1
    bencao_qlines = _segment_into_codex_lines(bencao_words, line_len=9)

    # 7. Verbatim Greshko (2025) Pliny Naturalis Historia Naibbe Ciphertext
    pliny_naibbe_words = (ROOT / "data/greshko_naibbe/nathist_output_ciphertext_respaced.txt").read_text(encoding="utf-8").split()[:36000]
    pliny_qlines = _segment_into_codex_lines(pliny_naibbe_words, line_len=9)

    corpora_suite = [
        ("Voynich_MS408_Real", voy_qlines),
        ("Gen_CompactLen18_DeNovo", gen_qlines),
        ("Verbatim_Dante_Inferno_Verse", dante_qlines),
        ("Verbatim_Celsus_DeMedicina_Latin", celsus_qlines),
        ("Verbatim_OldItalian_Prose", ital_qlines),
        ("Verbatim_Bencao_Pharmacopoeia", bencao_qlines),
        ("Verbatim_Pliny_Naibbe_Cipher", pliny_qlines),
    ]

    rows_76a = []
    print("\n[76A] Verbatim Unmodified Historical Corpora Comparison:")
    for cname, qls in corpora_suite:
        res_c = _evaluate_corpus_5axes(cname, qls)
        rows_76a.append(res_c)
        print(
            f"  {cname:33s} | TTR20k={res_c['ttr_first_20k']:.4f} | SplitPos r={res_c['split_half_stem_pos_r']:+.4f} "
            f"| OOV r={res_c['zeroshot_oov_stem_pos_r']:+.4f} | End3={res_c['top3_line_end_char_share']:.3f} | Fano={res_c['mean_fano_100w']:.2f}"
        )

    # [76B] Blind Semantic Identifiability Ceiling
    ceil_76b = _simulate_blind_identifiability_ceiling(n_trials=20, seed=7650)
    t1 = ceil_76b["tier1_macro_5slot_role_recovery"]
    t2 = ceil_76b["tier2_humoral_4guild_recovery"]
    t3 = ceil_76b["tier3_exact_32species_plaintext_recovery_without_cribs"]

    print("\n[76B] Blind Keyless Semantic Identifiability Ceiling (20 Cipher Keys x 3,600 Entries):")
    print(f"  Tier 1 Macro 5-Slot Role Recovery     : Acc={t1['mean_accuracy']:.4f} ± {t1['sd_accuracy']:.4f} (ARI={t1['mean_ARI']:.4f} vs Chance 0.2000)")
    print(f"  Tier 2 Humoral 4-Guild SVD Recovery   : Acc={t2['mean_accuracy']:.4f} ± {t2['sd_accuracy']:.4f} (ARI={t2['mean_ARI']:.4f} vs Chance 0.2500)")
    print(f"  Tier 3 Exact 32-Herb Species Identity : Acc={t3['mean_accuracy']:.4f} ± {t3['sd_accuracy']:.4f} (Within-Guild Ceiling 0.1250, Random 0.0312)")

    out = {
        "76A_verbatim_historical_corpora_comparison": rows_76a,
        "76B_blind_semantic_identifiability_ceiling": ceil_76b,
    }
    out_path = ROOT / "results/exp76_medieval_and_identifiability_ceiling.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved -> {out_path.relative_to(ROOT)}")
    return out


if __name__ == "__main__":
    run_exp76()
