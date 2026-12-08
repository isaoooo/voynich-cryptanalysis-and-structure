# Partial Keyless Recovery of the Naibbe Cipher and Within-Folio Structural Regularities in the Voynich Manuscript (MS 408)

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24582518.svg)](https://doi.org/10.5281/zenodo.24582518)
[![CI](https://github.com/isaoooo/voynich-cryptanalysis-and-structure/actions/workflows/ci.yml/badge.svg)](https://github.com/isaoooo/voynich-cryptanalysis-and-structure/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Reproducible](https://img.shields.io/badge/Reproducible-1069%20Experiments%20%2B%20342%20Figures-brightgreen.svg)](reproduce_all.py)

> **Scope & Navigation (`v15.222.0` — 1,069 Experiments / 342 Figures / 22 CSVs / 1,818 Primary Tests)**: *"Partial Keyless Recovery of the Naibbe Cipher"* refers strictly to `exp1`'s keyless recovery on **Greshko's (2025, *Cryptologia*) unmodified official Pliny/Dante Naibbe reference ciphertexts** (used as positive controls), **not** to decipherment of Yale Beinecke MS 408. **Zero historical plaintext words are claimed for MS 408.** See **[RESEARCH_STATE.md](RESEARCH_STATE.md)** for our zero-inflation standing ledger of open holes.
>
> - **[docs/index.html](docs/index.html)**, **[docs/experiment_lineage.html](docs/experiment_lineage.html)**, **[paper/main.tex](paper/main.tex)** & **[docs/PLAIN_GUIDE_JA.md](docs/PLAIN_GUIDE_JA.md)** — Interactive browser explorer, lineage DAG viewer, auto-synced LaTeX report (`paper/references.bib`) & plain-Japanese guide (Ch. 23–342)
> - **[SUMMARY.md](SUMMARY.md)** & **[EXTERNAL_ARENA.md](EXTERNAL_ARENA.md)** — Bilingual 5-minute executive roadmap (`v15.222.0`) & Standing External Research Arena (`7` models, `exp185`/`exp189B`)
> - **[docs/EXPERIMENTS.md](docs/EXPERIMENTS.md)** — Complete 339-section technical catalog (`exp1`–`exp1069`, `Fig. 1`–`Fig. 342`)
> - **[BENCHMARK.md](BENCHMARK.md)** — Primary Holdout `19`-Gate + `DOF` + Perplexity + `Mahalanobis-14D` (`voynich_bench.py`) & Automated Crib-Screening CLI (`voynich_crib_test.py`)
> - **[PRIOR_ART_AND_NOVELTY.md](PRIOR_ART_AND_NOVELTY.md)** — Explicit attribution table separating prior Voynich scholarship from original findings
> - **[data/ms408_stem_role_lexicon.csv](data/ms408_stem_role_lexicon.csv)** & **[data/ms408_stem_hypothesis_ledger.csv](data/ms408_stem_hypothesis_ledger.csv)** — Open `569`-stem role lexicon (`20` cols; `LOQO` out-of-sample coverage `80.0%`) & `6`-state falsifiable hypothesis ledger (`13` cols, hard cap `<= 85/100` absent cribs)

---

## Four Core Empirical Claims (Independently Verifiable in `< 3s`)

All four foundational regularities can be verified without importing any project parser or helper module via **[`src/verify_core_claims_cleanroom.py`](src/verify_core_claims_cleanroom.py)** (`~150` lines, Python stdlib + `numpy`):

1. **The Physical Line Is an Autonomous `L -> R` Syntactic Record (`exp13`, `exp48`, `exp65`, `exp71`, `exp79B`, `exp91B`, `exp97`, `exp108A`)**:
   - Within-line cross-word `Ending -> Onset` mutual information (`+0.1857` bits) **resets completely at mid-paragraph right-margin line wraps** (`-0.0001` bits, `-0.1%` retention, $p = 0.489$; clean-room raw `2.04%`), **and is reproduced directly from strictly binarized, height-normalized Yale Beinecke PDF ink pixels under 100% strictly inductive Odd-only frozen `DINOv2` centroids (`K = 25, 40, 60`: blind Even `InLine MI = +0.070..+0.175b, p = 0.0025` vs `Wrap null p = 0.25..0.60`; blind visual word slot `r = +0.066..+0.074, p = 0.0038..0.0096`, `exp129`, `exp135`, `exp139`)**! Single-model **RoPE inference-window scaling (`exp137`)** isolates **67% of predictive gain inside `W = 16 -> 64` (`1.948 -> 1.895 b/ch`)** and 33% in `W = 64 -> 512` (`1.869 b/ch`, matching `exp126`'s `13.2`-line half-life), while a **non-circular zero-Viterbi audit (`exp121B`)** falsifies interior post-`-m/-g` slot reset (`p = 0.957` null).
2. **Pure Slot-Free Topic Axes (A & B), Unified `128/240` Real Notation Map, Quire 20 MSA & Domino Scaling (`exp146`–`exp165`)**:
   - Strictly Odd-only, Gram-Schmidt slot-orthogonalized (`|slot_r| <= 0.048`) pure topic axes replicate blind in **both Currier B (`z = +37.44, 1:1 |r| = 0.704`; Axis 2 Herbal-B vs Recipes `p = 2.98e-4`, `exp146`) and Currier A (`z = +50.00, 1:1 |r| = 0.655`, `exp150B`)**. Under **100% unified training (`seq_len = 128, steps = 240`, `exp147`, `exp162`)**, 100% real non-linguistic corpora **`#1 Real_Nottingham_ABC_Music` (`2.299`)** and **`#2 Real_SMILES_Chemical` (`2.350`)**—plus synthetic **`Deterministic_Alfonsine_Style_Ephemeris_Probe` (`1.758, Fill = 0.281`)**—beat EVERY real natural language (`Esperanto 3.465`, `Macer 3.812`)!
   - **Drop-`e` 49-Stem Affix-Residual Collapse, Herbal-A Confound/Variance Audit & Herbal-B Hand-2 Quire Blocks (`exp1067`–`exp1069`, `Fig. 342`)**: **`Exp1067`** delivers an honest self-correction to `Exp1065`: `Drop_e_49` LOLO `PC1` correlates strongly within leaves with `R18_Mode` (`r = +0.497 p = 1.1e-18`), `R18_Zodiac` (`+0.376`), and `L18_AR1` (`-0.133`, `Joint R^2 = 27.4%`), and linearly residualizing `R18/L18` **collapses BOTH 1D LOLO (`exc = -0.045 z = -0.76 p = 0.781`) AND full 49D `Drop_e` AR(1) (`Lag1Cos exc = -0.0036 z = -0.23 p = 0.599`) to NULL** (transfer `0/4` NULL) — showing `Drop_e_49` AR(1) was a projection of affix dynamics, not a 3rd independent stem channel. **`Exp1068`** proves `Herbal-A`'s orthogonal `Right-18` axis has **zero within-folio AR(1) (`FolExc = -0.064 p = 0.728`)** and is **`47.4%` explained by 5 surface confounds** (`mean_word_len r = +0.393 p = 8.2e-5`, `folio_hapax -0.327`, `rare_stem -0.236`; `Ashman D: 1.43 -> 0.99`, post-confound `Bifolium-in-Quire = 20.3% p = 0.0365`). **`Exp1069`** proves `Hand 2` Herbal-B (`n = 20`) 1D bimodality is NS under `1,000x` Gaussian bootstrap (`boot p = 0.245/0.270`), while nested variance decomposition reveals **`Quire = 63.9%` vs `Bifolium-in-Quire = 2.4% (p = 0.272` NULL)** (`conjoint raw r = +0.855 -> q-dm -0.545`; `R/V r = +0.804 p = 5.1e-3`) — `Hand 2`'s Summer/Winter split is **Quire-block driven (`Quires E/G` Summer vs `D/F` Winter)** (`0` plaintext words claimed).
3. **Zero-Text `DINOv2` Ink Audits, Singulion Codicology & Hapax Graduation Re-Exam (`exp14`, `exp77`, `exp124`, `exp129B`, `exp143`–`exp145`)**:
   - Full-folio zero-text `DINOv2` ink patches (`exp124`) classify `5` scribes blind (`46.0%, p = 0.00033`), **whereas paint-free text-bands (`exp129B`) drop to `30.2%` (`p = 0.351` null)** — exposing layout confounds. Reproduces Layfield & Davis's (2026) exact **`50 / 52` single-scribe** and **`48 / 48` single-dialect** singulions (`LOBO mean r = +0.460`, $p = 0.00020$).
   - **Hapax Taxonomy & Graduation Re-Exam (`exp143`–`exp145`)**: `36.7%` of Blind Even folio hapax types are OOV morphological innovations (`section partial r = +0.225, p = 0.042` beyond length+dialect), yet inside-CV linear (`0.801`) and GPU 1D-CNN (`0.973–0.998`) critics still distinguish synthetic generators (`exp144`), and a **LOCO semantic-vs-meaningless benchmark (`AUROC = 0.464`, `exp145`)** proves surface distributional stats alone cannot establish semantic content.
4. **Diagram/Pigment Falsifications, *Macer* PMI & Held-Out Multi-Cipher EM Boundary (`exp58`–`exp69`, `exp82`–`exp142`)**:
   - Whole-page scans, blind organ counts (`0 / 240`, `exp111A`), **Scribe-1 Herbal pigment palettes (`0 / 50`, `min q = 0.651`, `exp138A`)**, Zodiac `~30`-day slots (`p = 0.255`, `exp112A`), Pharma/Rosettes/clock/Plant-ID audits (`exp103`, `exp104`, `exp107B`), and text-erased grayscale `DINOv2` twins (`p = 0.084`, `exp132`) all test null for species/color captioning.
   - Controlling out Latin noun-hub marginals, **11c *Macer Floridus*** aligns with Blind Even Quires under hard-frozen (`PMI r = +0.745, p = 0.0250`) and `LOCO` (`exp91A`). Finally, symmetric held-out **Hungarian-EM (`exp134A`: `53.3%` Top-1, `RelZ = +6.99 -> PASS` on encrypted *Macer* vs `RelZ = +0.56, p = 0.254` on MS 408)** and **strictly disjoint 3-way Soft Sinkhorn-EM (`exp142`: `61.3%` Bijective / `66.0%` Homophonic vs `42.0%` Random Null Top-3; `exp138B`: `40.0%` Top-1 / `56.7%` Top-3 vs MS 408 `4.13b` diffuse)** confirm lexical decipherment requires external bilingual cribs.

![Figure 1 — Mid-Paragraph Line-Break Reset](figures/fig1_exp13_line_break_reset.svg)

---

## Holdout `19`-Gate, Free-Parameter (`DOF`) & Blind Perplexity Summary (`exp79`, `exp90`, `exp98`, `exp106`)

Synthetic `"workshop"` and `"ledger"` generators are evaluated strictly as **century-agnostic formal sufficiency probes** (not historical identifications). Across `1,707` primary tests in `results/fdr_and_integrity_audit.json`, **`1,200 / 1,225` positive claims survive global BH-FDR < 0.05** (`1,207 / 1,225` survive hierarchical claim-family BH-FDR < 0.05, **`554 / 1,225` survive Holm–Bonferroni < 0.05**, **`20 / 20` survive both BH-FDR & Holm–Bonferroni < 0.05 in the Frozen 20-Claim Core Registry**, and `6 / 8` zero-pair-independence clustered claims survive `M = 1,000` adaptive-RDOF Bonferroni in `exp98A`).

| Stream / Constructive Probe | Holdout Gates (`/19`) | `Gate C19` (`OOV r`) | Continuous Rates (`DOF`) | Discrete Vocab / Rules | Blind Even-Quire Char LM (`LM2 vs LM0`) |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`Voynich_MS408_EvenQuires_BlindTest`** | **`19 / 19`** | **`+0.4953`** | `0` *(held-out)* | `0` *(held-out)* | **`+6,813.1`b raw / `+1,350.8`b MDL (`8/8` quires, `p = 0.00391`)** |
| **`Cipher_Gate19_Productive_Slot_Ledger`** | **`19 / 19`** | **`+0.3093`** | `9` | `640` stems (`100.0%` lossless) | Constructive sufficiency probe (`productive sub-stems`) |
| **`Gen_CompactLen18_DeNovo`** | `18 / 19` | `+0.4301` | `9` | `186` synthetic entries | Zero MS 408 words (`seed=6604` reaches `18/18` in `exp66A`) |
| **`Cipher_Gate18_Arbitrary_Ledger`** | `18 / 19` | `+0.0847` *(FAIL)* | `9` | `640` stems (`100.0%` lossless) | Fails `Gate C19` due to arbitrary root-to-concept spellings |
| **`Control_Medieval_1Line_Latin_Pharma`** | `11 / 19` | `+0.0000` *(FAIL)* | `0` | `3,111` Latin types | Wrapped Celsus Latin: `-4,972.6`b raw (`0/8` quires, `p = 1.0`) |
| **`Gen_LineReset_Domino_FST`** | `8 / 19` | `+0.0000` *(FAIL)* | `12` | `64` state rules | Memoryless line-resetting character/word FST |

![Figure 33 — Binarized Height-Normalized Zero-EVA Visual Grammar, Gromov-Wasserstein Graph Geometry, Single RoPE Window Scaling & Pigment/Soft-EM Audit](figures/fig33_exp135_138_binarized_zero_eva_gw_rope_window_and_pigment_em.svg)

![Figure 34 — Strictly Inductive Zero-EVA, 8-Typology Writing-System Map, Rank-Normalized GW, Held-Out Multi-Cipher Soft-EM & Final Graduation Critic](figures/fig34_exp139_143_inductive_zero_eva_typology_norm_gw_anchors_and_graduation.svg)
![Figure 35 — Hapax Graduation Re-Exam, LOCO Semantic Limit, Slot-Free Pure Topics, Authentic Real-World Typology & Zero-EVA Cache Ceiling](figures/fig35_exp144_148_hapax_reexam_loco_pure_topics_real_typology_and_pixel_cache.svg)
![Figure 36 — Logit kNN-LM Saliency, Shorthand/Notation Typology & Currier-A Pure Topics](figures/fig36_exp149_150_logit_knn_saliency_shorthand_notation_and_currier_a_topics.svg)
![Figure 37 — Phase 7 202-Model GPU Discovery Farm (Track A/B/C) & Agnostic Bayesian/MDL Tournament H1–H6](figures/fig37_exp151_155_phase7_202model_farm_and_bayesian_mdl_tournament.svg)
![Figure 38 — Phase 8: Padding-Free Causal HierVAE Fix, 100% Real Notation Corpora, @P0 Header Test & High-Power 5-Fold Quire-CV CLIP](figures/fig38_exp156_160_phase8_causal_vae_real_notation_p0_header_and_5fold_clip.svg)
![Figure 39 — Formal Grammar & T=1.00 Domino Audit + Unified 128/240 Real Notation Map](figures/fig39_exp161_162_formal_grammar_temp1_domino_and_unified_medieval_notation.svg)
![Figure 40 — Quire 20 MSA, T=1.00 Domino Scaling & Top-20 Pairs, Zodiac & 4-Transcriber Ensemble](figures/fig40_exp163_165_quire20_msa_domino_pairs_and_ensemble.svg)
![Figure 41 — 2D Torus Embedding, Persistent Homology TDA & Physical Ink vs. Lexical Seams](figures/fig41_exp166_168_torus_tda_and_physical_seams.svg)
![Figure 42 — Minimal Discrete PFST Discovery & Rosettes 9-Disc Topological Archaeology](figures/fig42_exp169_170_minimal_pfst_and_rosettes_topology.svg)
![Figure 43 — 2D Torus Grid, Non-Equilibrium Probability Current & Modulation Spectrum / Hurst](figures/fig43_exp171_173_torus_grid_noneq_current_and_modulation.svg)
![Figure 44 — Rosettes 6-Panel Fold-State Archaeology & Phylogenetic Splits Network Delta-Score](figures/fig44_exp174_175_fold_state_and_phylogenetic_splits.svg)
![Figure 101 — Zodiac 140-Root Audit, 330-Pair Herbal-A Visual Scan & Balneo Autonomous Folios](figures/fig101_exp345_347_zodiac_140roots_herbal330_and_balneo_autonomous.svg)

*(All 101 publication vector figures `Fig. 1`–`Fig. 101` and experiment-by-experiment derivations are documented in **[docs/EXPERIMENTS.md](docs/EXPERIMENTS.md)**.)*

---

## Quick Start & Automated Verification

Only Python 3.10+ with `numpy` and `scipy` is required (`8.1 MB` bundled in `data/`, `36` files SHA-256 verified via `data/SHA256SUMS.txt`, zero network calls):

```bash
pip install -r requirements.txt   # exact lockfile: pip install -r requirements-lock.txt

# 1. Zero-import clean-room verification of the 4 core claims (< 3s, zero imports from src/)
python3 src/verify_core_claims_cleanroom.py

# 2. Automated integrity, Markov calibration, manifest parity & SVG bounds unit tests (< 5s)
python3 -m unittest discover -s tests -v

# 3. Evaluate any candidate text/generator (19-Gate CLI) or proposed glossary CSV (Crib CLI)
python3 voynich_bench.py --demo
python3 voynich_crib_test.py --demo

# 4. Fast CI subset (~2–3 min: runs exp119–exp347 + cached core JSONs, FDR/SHA-256 audit, 101 SVGs & sync)
python3 reproduce_all.py --ci-fast

# 5. Full 347-experiment reproduction from scratch (recomputes all CPU experiments with no cached JSONs)
python3 reproduce_all.py
```

---

## Epistemic Status & Methodological Limitations

> [!IMPORTANT]
> - **Pre-peer-review archive & formal undecidability (`exp76B`, `exp134`, `exp142`–`exp145`, `exp151`–`exp347`)**: Zenodo DOI `10.5281/zenodo.24582518` archives deterministic code and data; it is not journal peer review, and **zero historical plaintext words are claimed**. Under unified `128/240` conditions, 100% real non-linguistic notation corpora (`Real ABC Music`, `Real SMILES`, plus synthetic `Alfonsine Probe`, `exp162`) beat all 9 natural languages, whereas blind Latin cipher search (`exp152`, `exp160`), Scribe-1 controlled CLIP (`exp159`), and LOCO semantic testing (`exp145`) confirm lexical decipherment remains **formally underdetermined without external bilingual cribs**.
> - **Century-agnostic gates, hierarchical FDR & Frozen Core (`exp91B`, `exp95B`, `exp98A`)**: Legacy identifier strings (`15c_Workshop`) refer only to MS 408's radiocarbon period (`1404–1438 CE`), not century-dating tests. Because `exp1`–`exp178` evolved sequentially, global BH-FDR (`166 / 172`) is supplemented by **hierarchical claim-family BH-FDR (`166 / 172`)**, a **Frozen 20-Claim Core Registry (`20 / 20` BH-FDR & Holm < 0.05)**, **strictly Odd->Even holdout MDL**, and **zero-pair-independence clustered tests penalizing `M = 1,000` RDOF (`6 / 8` surviving `< 5e-5`, `exp98A`)**.

---

## References & Attribution

1. **Greshko, M. A.** (2025). The Naibbe cipher: a substitution cipher that encrypts Latin and Italian as Voynich Manuscript-like ciphertext. *Cryptologia*. https://doi.org/10.1080/01611194.2025.2566408 (See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)).
2. **Zandbergen, R., & Landini, G.** (2025). Voynich MS IVTFF Transliteration Archive (`ZL3b-n.txt`, `IT2a-n.txt`, `FG2a-n.txt`, `CD2a-n.txt`). https://www.voynich.nu/transcr.html
3. **Davis, L. F.** (2020). How Many Glyphs and How Many Scribes? Digital Paleography and the Voynich Manuscript. *Manuscript Studies*, 5(1), 164–180.
4. **Layfield, C., & Davis, L. F.** (2026). Singulion Structure and the Voynich Manuscript. *Digital Medievalist*, 19.
5. **Currier, P.** (1976). New research on the Voynich manuscript: Proceedings of a seminar.
6. **Timm, T., & Schinner, A.** (2020). A possible generating algorithm of the Voynich manuscript. *Cryptologia*, 44(1), 1–19.
7. **Bowern, C., & Lindemann, L.** (2021). The Linguistics of the Voynich Manuscript. *Annual Review of Linguistics*, 7, 285–308.
8. **Yale University Beinecke Rare Book and Manuscript Library** (Public Domain Digital Facsimile). MS 408 (*The Voynich Manuscript*). https://collections.library.yale.edu/catalog/2002046

---

## Citation

```bibtex
@software{isaoooo_2026_24582518,
  author       = {isaoooo},
  title        = {{Partial Keyless Recovery of the Naibbe Cipher and Within-Folio Structural Regularities in the Voynich Manuscript (MS 408)}},
  year         = 2026,
  publisher    = {Zenodo},
  version      = {15.222.0},
  doi          = {10.5281/zenodo.24582518},
  url          = {https://doi.org/10.5281/zenodo.24582518}
}
```
