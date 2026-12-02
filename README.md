# Partial Keyless Recovery of the Naibbe Cipher and Within-Folio Structural Regularities in the Voynich Manuscript (MS 408)

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24582518.svg)](https://doi.org/10.5281/zenodo.24582518)
[![CI](https://github.com/isaoooo/voynich-cryptanalysis-and-structure/actions/workflows/ci.yml/badge.svg)](https://github.com/isaoooo/voynich-cryptanalysis-and-structure/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Reproducible](https://img.shields.io/badge/Reproducible-134%20Experiments%20%2B%2032%20Figures%20%2B%20Viewer%20%2B%20Paper-brightgreen.svg)](reproduce_all.py)

> **Scope & Navigation (`v6.6.0` — 134-Experiment Suite)**: *"Partial Keyless Recovery of the Naibbe Cipher"* refers strictly to `exp1`'s keyless recovery on **Greshko's (2025, *Cryptologia*) unmodified official Pliny/Dante Naibbe reference ciphertexts** (used as positive controls), **not** to decipherment of Yale Beinecke MS 408. **Zero historical plaintext words are claimed for MS 408.**
>
> - **[docs/index.html](docs/index.html)** & **[paper/main.tex](paper/main.tex)** — Interactive single-file browser explorer (569-stem ledger, live `Exp99` rule-card scorer, 3-folio reader) & auto-synced LaTeX manuscript (`src/sync_paper_numbers.py`)
> - **[SUMMARY.md](SUMMARY.md)** — Bilingual (English & Japanese) 5-minute executive roadmap (`v6.6.0`)
> - **[docs/EXPERIMENTS.md](docs/EXPERIMENTS.md)** — Complete 33-section technical catalog (`exp1`–`exp134`, `Fig. 1`–`Fig. 32`)
> - **[BENCHMARK.md](BENCHMARK.md)** — Primary Holdout `19`-Gate + `DOF` + Perplexity + `Mahalanobis-14D` (`voynich_bench.py`) & Automated Crib-Screening CLI (`voynich_crib_test.py`)
> - **[PRIOR_ART_AND_NOVELTY.md](PRIOR_ART_AND_NOVELTY.md)** — Explicit attribution table separating prior Voynich scholarship from original findings
> - **[data/ms408_stem_role_lexicon.csv](data/ms408_stem_role_lexicon.csv)** & **[data/ms408_stem_hypothesis_ledger.csv](data/ms408_stem_hypothesis_ledger.csv)** — Open `569`-stem role lexicon (`20` cols; `LOQO` out-of-sample coverage `80.0%`) & `6`-state falsifiable hypothesis ledger (`13` cols, hard cap `<= 85/100` absent cribs)

---

## Four Core Empirical Claims (Independently Verifiable in `< 3s`)

All four foundational regularities can be verified without importing any project parser or helper module via **[`src/verify_core_claims_cleanroom.py`](src/verify_core_claims_cleanroom.py)** (`~150` lines, Python stdlib + `numpy`):

1. **The Physical Line Is an Autonomous `L -> R` Syntactic Record (`exp13`, `exp48`, `exp65`, `exp71`, `exp79B`, `exp91B`, `exp97`, `exp108A`)**:
   - Within-line cross-word `Ending -> Onset` mutual information (`+0.1857` bits) **resets completely at mid-paragraph right-margin line wraps** (`-0.0001` bits, `-0.1%` retention, $p = 0.489$; clean-room raw `2.04%`), **and is reproduced directly from raw Yale Beinecke PDF ink pixels quantized by `DINOv2-ViT-S/14` with ZERO human EVA transcription (`2.4%–4.9%` wrap retention across `K = 25, 40, 60`, `exp129A`)**! Scaling a **6-layer `d = 256` Transformer from 1-line (`ctx = 64: 1.918 b/ch`) to full-page (`ctx = 1024: 2.191 b/ch`, `exp130`)** confirms `exp55`'s local horizon, while **within-subclause** transitions (`2,770` Viterbi clauses, `exp116`) show a strong directional arrow (`ΔH2 = +0.132b, z = +7.11`; folio-clustered Markov `p = 4.7e-6`, reversed-Viterbi control null `p = 0.914`), and a **non-circular zero-Viterbi audit (`exp121B`)** falsifies interior post-`-m/-g` slot reset (`p = 0.957` null).
2. **2D Sub-Stem Factorization, Causal GPU SAE Steering & Residual Semantics (`exp67`–`exp105`, `exp123`–`exp133`)**:
   - Known peeled stems predict continuous line positions blind from Odd to Even Quires (`Spearman r = +0.756`, $p = 3.6\times 10^{-43}$), across all **`5 / 5` Davis scribal hands (`LOSO mean r = +0.528`)**, and across `@Lf/@Lc/@Lz/@RC` diagram labels (`exp92A`). Even after stripping both slot (`|Δpos| <= 0.05`) and dialect (`Currier B`), **residual stem-pair co-occurrence persists blind (`r = +0.5735, p = 6.9e-100`, `exp133A`)**, while multi-corpus Transformer geometry places MS 408 in a low-rank manifold (`EffRank = 13.35` vs. *Macer* `24.84` / *Apicius* `30.98`, `exp133B`).
   - On **`100%` unseen Even-Quire `OOV` types**, sub-stem morphology generalizes to **strict global first-occurrence singletons (`2,694` peeled `r = +0.397` / `3,030` raw `r = +0.451`, folio-clustered 95% CI, `exp125`)** and `BPE-35` glyphs (`exp109`). **Colab GPU `128->512` SAE (`exp119`, `exp123`)** proves causal wiring (**`22.0x` random ablation loss on `rel_pos`; `+1.5*v_pos` causally lifts `P('m')` `1.37x` & `P('\n')` `1.62x`**), word-level Currier-B steering acts as a broad dialect register shift (`exp131`), counterfactual `OOV` mutation confirms `Coda > Core` on slot (`p = 3.8e-19`, `exp127`), and lexical caching decays with **`13.2`-line half-life (`r = -0.929`, `exp126`)**.
3. **Zero-Text `DINOv2` Ink Audits, Singulion Codicology & Local vs. Global Habit Drift (`exp14`, `exp77`, `exp81`, `exp85A`, `exp93A`, `exp124`, `exp129B`)**:
   - Full-folio zero-text `DINOv2` ink patches (`137` folios, `exp124`) classify `5` scribes blind (`LOQO 46.0%, p = 0.00033`; ink-to-EVA `Mantel r = +0.204, p = 0.00050`), **whereas strictly paint-free low-saturation text-bands (`136` folios, `exp129B`) drop to `30.2%` (`p = 0.351` null)** — honestly exposing page-layout/section confounds in whole-page visual scribe attribution!
   - Reproduces Layfield & Davis's (2026) exact **`50 / 52` (`96.15%`) single-scribe** and **`48 / 48` (`100%`) single-dialect** physical `($Q, $B)` singulions (`LOBO mean r = +0.460`, $p = 0.00020$), isolates topic-dominant drift in `Q20` (`r = +0.828`) and local 6-sheet habit drift in `Q13`/`Herbal-A` (`exp81`, `exp85A`), while falsifying global 1-D Scribe-1 chronological seriation (`r = -0.014, p = 0.947`, `exp93A`).
4. **Diagram/Rosetta Audits, Unsupervised `DINOv2` Twins, *Macer* PMI & Constrained EM Decipherment Boundary (`exp58`–`exp69`, `exp82`–`exp134`)**:
   - Whole-page scans, blind organ counts (`0 / 240`, `exp111A`), Zodiac `~30`-day slots (`p = 0.255`, `exp112A`), Pharma/Rosettes/clock/Plant-ID audits (`exp103`, `exp104`, `exp107B`) test null for species captioning; unsupervised `DINOv2` botanical twins (`exp132`) lift rare-stem overlap on RGB canopy (`1.49x, p = 0.0014`) but drop to null on **text-erased grayscale plant shape (`1.20x, p = 0.084`)**. Conversely, pre-registered blind forecasting confirms `'ary'` as a terminator (`p = 0.00872`, `exp101`) and beats `0.250` Brier across all 3 axes (`SHA-256` hashed `exp134B`; top-10 `Slot r = +0.697`, `exp128B`).
   - Controlling out Latin noun-hub marginals, **11c *Macer Floridus*** aligns with Blind Even Quires under hard-frozen (`PMI r = +0.745, p = 0.0250`) and `LOCO` (`exp91A`), while `M3` beats Word-Bigram LM across `8 / 8` Even Quires (`+2,386.3` bits, `exp90`). Finally, a **constrained structural-prior Hungarian-EM decipherment solver (`exp134A`)** cracks **encrypted *Macer* (`63.3%` Top-1, `RelZ = +13.46 -> PASS`)** yet yields **`RelZ = +0.56 (p = 0.254 -> BORDERLINE)`** on blind MS 408 — establishing alongside `voynich_crib_test.py` (`5/5` stress calibration, `exp128A`) that unanchored decipherment cannot cross the semantic barrier without external bilingual cribs.

![Figure 1 — Mid-Paragraph Line-Break Reset](figures/fig1_exp13_line_break_reset.svg)

---

## Holdout `19`-Gate, Free-Parameter (`DOF`) & Blind Perplexity Summary (`exp79`, `exp90`, `exp98`, `exp106`)

Synthetic `"workshop"` and `"ledger"` generators are evaluated strictly as **century-agnostic formal sufficiency probes** (not historical identifications). Across `233` primary tests in `results/fdr_and_integrity_audit.json`, **`148 / 153` positive claims survive global BH-FDR < 0.05** (`148 / 153` survive hierarchical claim-family BH-FDR < 0.05, **`20 / 20` survive both BH-FDR & Holm–Bonferroni < 0.05 in the Frozen 20-Claim Core Registry**, and `6 / 8` zero-pair-independence clustered claims survive `M = 1,000` adaptive-RDOF Bonferroni in `exp98A`).

| Stream / Constructive Probe | Holdout Gates (`/19`) | `Gate C19` (`OOV r`) | Continuous Rates (`DOF`) | Discrete Vocab / Rules | Blind Even-Quire Char LM (`LM2 vs LM0`) |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`Voynich_MS408_EvenQuires_BlindTest`** | **`19 / 19`** | **`+0.4953`** | `0` *(held-out)* | `0` *(held-out)* | **`+6,813.1`b raw / `+1,350.8`b MDL (`8/8` quires, `p = 0.00391`)** |
| **`Cipher_Gate19_Productive_Slot_Ledger`** | **`19 / 19`** | **`+0.3093`** | `9` | `640` stems (`100.0%` lossless) | Constructive sufficiency probe (`productive sub-stems`) |
| **`Gen_CompactLen18_DeNovo`** | `18 / 19` | `+0.4301` | `9` | `186` synthetic entries | Zero MS 408 words (`seed=6604` reaches `18/18` in `exp66A`) |
| **`Cipher_Gate18_Arbitrary_Ledger`** | `18 / 19` | `+0.0847` *(FAIL)* | `9` | `640` stems (`100.0%` lossless) | Fails `Gate C19` due to arbitrary root-to-concept spellings |
| **`Control_Medieval_1Line_Latin_Pharma`** | `11 / 19` | `+0.0000` *(FAIL)* | `0` | `3,111` Latin types | Wrapped Celsus Latin: `-4,972.6`b raw (`0/8` quires, `p = 1.0`) |
| **`Gen_LineReset_Domino_FST`** | `8 / 19` | `+0.0000` *(FAIL)* | `12` | `64` state rules | Memoryless line-resetting character/word FST |

![Figure 26 — Pre-Registered Blind 'ary' vs 'aly' Terminator Forecast, 2D Orthogonal Sub-Stem Axes, Local Diagram Topology & Internal Rosetta Audit](figures/fig26_exp101_104_ary_blind_2d_axes_topology_and_rosetta.svg)

![Figure 27 — Scribal Process Forensics, 5-Family Cipher Fingerprinting, Anchor Phase-Transition Curve & 4-Specialist Brier Tournament](figures/fig27_exp105_108_process_forensics_cipher_cribs_and_tournament.svg)

![Figure 28 — GPU Causal Transformer BPE MDL Audit, Quill Ink-Dip & Blind Organ Counts, Zodiac 30-Day Slots, Encrypted Macer Patients & Vorlage/Scribe Audits](figures/fig28_exp109_114_primitive_bpe_ink_dip_numbers_patients_and_vorlage.svg)

![Figure 29 — GPU Transformer Residual & Attention Anatomy, Within-Subclause Arrow of Time, Historical Record Formats & Crib-Screening CLI Calibration](figures/fig29_exp115_118_gpu_residual_subclause_arrow_formats_and_crib_cli.svg)

![Figure 30 — GPU Sparse Autoencoder & Cache Closure, Cache-Masked OOV Generalization, Non-Circular Interior -m/-g Audit & Published Glossary Screening](figures/fig30_exp119_122_sae_cache_mask_clause_archetypes_and_glossary_screen.svg)

![Figure 31 — GPU SAE Causal Activation Steering, Zero-Text DINOv2 Handwriting Manifold, Global 1st-Occurrence OOV, Cache Decay, Mutation/Masking & Crib Stress Calibration](figures/fig31_exp123_128_causal_steering_dinov2_hw_decay_mutation_and_stress.svg)

![Figure 32 — Zero-EVA Raw-Pixel DINOv2 Visual Glyphs, 6-Layer Full-Page Transformer Horizon, Currier A->B Twin Steering, Unsupervised DINOv2 Twins, Multi-Corpus Geometry & Constrained EM Boundary](figures/fig32_exp129_134_zero_eva_glyphs_fullpage_lm_twin_steer_cka_and_em.svg)

*(All 32 publication vector figures `Fig. 1`–`Fig. 32` and experiment-by-experiment derivations are documented in **[docs/EXPERIMENTS.md](docs/EXPERIMENTS.md)**.)*

---

## Quick Start & Automated Verification

Only Python 3.10+ with `numpy` and `scipy` is required (`7.5 MB` bundled in `data/`, `25` files SHA-256 verified via `data/SHA256SUMS.txt`, zero network calls):

```bash
pip install -r requirements.txt   # exact lockfile: pip install -r requirements-lock.txt

# 1. Zero-import clean-room verification of the 4 core claims (< 3s, zero imports from src/)
python3 src/verify_core_claims_cleanroom.py

# 2. Automated integrity, Markov calibration, manifest parity & SVG bounds unit tests (< 5s)
python3 -m unittest discover -s tests -v

# 3. Evaluate any candidate text/generator (19-Gate CLI) or proposed glossary CSV (Crib CLI)
python3 voynich_bench.py --demo
python3 voynich_crib_test.py --demo

# 4. Fast CI verification (~4–8 min: runs core + fast exp42–exp134, FDR/SHA-256 audit & 32 figures from scratch)
python3 reproduce_all.py --ci-fast

# 5. Full 134-experiment reproduction from scratch (no cached JSONs)
python3 reproduce_all.py
```

---

## Epistemic Status & Methodological Limitations

> [!IMPORTANT]
> - **Pre-peer-review archive & formal undecidability (`exp76B`, `exp88`, `exp98C`, `exp100`, `exp107`, `exp113`, `exp118`, `exp122`, `exp128`, `exp134`)**: Zenodo DOI `10.5281/zenodo.24582518` archives deterministic code and data; it is not journal peer review, and **zero historical plaintext words are claimed**. Zero-EVA visual glyphs (`exp129`), GPU SAE causal steering (`exp123`), global first-occurrence `OOV` (`exp125`), and full-page LM horizons (`exp130`) firmly establish autonomous line-level structure, whereas constrained Hungarian-EM decipherment (`exp134A`: `63.3%` Top-1 on encrypted *Macer* vs. `RelZ = +0.56, p = 0.254` on blind MS 408) confirms that lexical decipherment remains **formally underdetermined without external bilingual cribs**.
> - **Century-agnostic gates, hierarchical FDR & Frozen Core (`exp91B`, `exp95B`, `exp98A`)**: Legacy identifier strings (`15c_Workshop`) refer only to MS 408's radiocarbon period (`1404–1438 CE`), not century-dating tests. Because `exp1`–`exp134` evolved sequentially, global BH-FDR (`148 / 153`) is supplemented by **hierarchical claim-family BH-FDR (`148 / 153`)**, a **Frozen 20-Claim Core Registry (`20 / 20` BH-FDR & Holm < 0.05)**, **strictly Odd->Even holdout MDL**, and **zero-pair-independence clustered tests penalizing `M = 1,000` RDOF (`6 / 8` surviving `< 5e-5`, `exp98A`)**.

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
  version      = {6.6.0},
  doi          = {10.5281/zenodo.24582518},
  url          = {https://doi.org/10.5281/zenodo.24582518}
}
```
