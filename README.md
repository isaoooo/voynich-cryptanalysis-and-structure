# Partial Keyless Recovery of the Naibbe Cipher and Within-Folio Structural Regularities in the Voynich Manuscript (MS 408)

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24582518.svg)](https://doi.org/10.5281/zenodo.24582518)
[![CI](https://github.com/isaoooo/voynich-cryptanalysis-and-structure/actions/workflows/ci.yml/badge.svg)](https://github.com/isaoooo/voynich-cryptanalysis-and-structure/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Reproducible](https://img.shields.io/badge/Reproducible-90%20Experiments%20%2B%2023%20Figures%20%2B%20Cleanroom%20%2B%202%20Lexicon%20CSVs-brightgreen.svg)](reproduce_all.py)

> **Scope & Navigation (`v5.2.0`)**: *"Partial Keyless Recovery of the Naibbe Cipher"* refers strictly to `exp1`'s keyless recovery on **Greshko's (2025, *Cryptologia*) unmodified official Pliny/Dante Naibbe reference ciphertexts** (used as positive controls), **not** to decipherment of Yale Beinecke MS 408. **Zero historical plaintext words are claimed for MS 408.**
>
> - **[SUMMARY.md](SUMMARY.md)** — Bilingual (English & Japanese) 5-minute executive roadmap
> - **[docs/EXPERIMENTS.md](docs/EXPERIMENTS.md)** — Complete 24-section technical catalog (`exp1`–`exp90`, `Fig. 1`–`Fig. 23`)
> - **[BENCHMARK.md](BENCHMARK.md)** — Primary Holdout `19`-Gate + `DOF` + Character/Word Perplexity + `Mahalanobis-14D` leaderboard (`voynich_bench.py`)
> - **[PRIOR_ART_AND_NOVELTY.md](PRIOR_ART_AND_NOVELTY.md)** — Explicit attribution table separating prior Voynich scholarship from original findings
> - **[data/ms408_stem_role_lexicon.csv](data/ms408_stem_role_lexicon.csv)** & **[data/ms408_stem_hypothesis_ledger.csv](data/ms408_stem_hypothesis_ledger.csv)** — Open `569`-stem functional role lexicon (`20` cols) & falsifiable hypothesis scoring ledger (`12` cols, hard cap `<= 85/100` absent cribs)

---

## Four Core Empirical Claims (Independently Verifiable in `< 3s`)

All four foundational regularities can be verified without importing any project parser or helper module via **[`src/verify_core_claims_cleanroom.py`](src/verify_core_claims_cleanroom.py)** (`~150` lines, Python stdlib + `numpy`):

1. **The Physical Line Is an Autonomous Syntactic Record (`exp13`, `exp48`, `exp62B`, `exp65`, `exp71`, `exp79B`)**:
   - Within-line cross-word `Ending -> Onset` mutual information (`+0.1857` bits) **resets completely at mid-paragraph right-margin line wraps** (`-0.0001` bits, `-0.1%` retention, $p = 0.489$; clean-room raw `2.04%` retention), spans across `<->` botanical cutouts (`724` pairs, $p = 0.025$), is independent of physical right-margin slack (`exp65`, `exp71`: $p = 0.319..0.898$), and **saves `+6,813.1` raw bits (`+1,350.8` net MDL/BIC bits) on a normalized Character 4-gram LM across `8 / 8` unseen Even Quires (`Wilcoxon p = 0.00391`, `exp79B`)**, whereas wrapped `Celsus De Medicina` Latin loses `-4,972.6` bits (`0 / 8` quires).
2. **Productive Sub-Stem Slot Grammar Shared Across Scribes, Dialects, Genres & Bifolia (`exp67`, `exp70`, `exp73`, `exp74`, `exp80`, `exp86`, `exp88`, `exp89`)**:
   - Known peeled stems predict continuous line positions blind from Odd to Even Quires (`Spearman r = +0.756`, $p = 3.6\times 10^{-43}$), across all **`5 / 5` Davis scribal hands (`LOSO mean r = +0.528`, all perm $p \le 0.00067$)**, across all **`5` illustration genres (`LOSecO mean r = +0.585`, all perm $p = 0.00020$)**, and across **`45` zero-position `Lag-2` Currier `A ↔ B` bijective twins (`r = +0.784`, $p = 1.91\times 10^{-10}$)** (`~16%` intra-scribe context twins vs. `28.6%` pooled across 5 hands, `exp89C`).
   - On **`100%` unseen Even-Quire Out-of-Vocabulary (`OOV`) types**, Odd-Quire sub-stem morphology predicts blind line position at **`r = +0.495` peeled / `r = +0.604` raw (`perm p = 0.00020`, `exp73`)**: **a single `OMP` rule (`k = 1`) captures `89.5%` on MS 408 vs. `0.0%` on Dante's *Inferno* authentic verse (`exp86A`)**, **`8` integer rules capture `85.3%` (`exp80B`)**, and out-of-sample MI budgets confirm sub-stem spelling (`0.693`b) as MS 408's primary functional cue (`exp88`).
3. **Singulion Codicology (`Layfield & Davis 2026`), Segmentation Robustness & Cross-Scribe Habit Drift (`exp14`, `exp47`, `exp77`, `exp78`, `exp81`, `exp85A`)**:
   - Reproduces Layfield & Davis's (2026) exact **`50 / 52` (`96.15%`) single-scribe** and **`48 / 48` (`100%`) single-dialect** physical `($Q, $B)` singulions (`52`-bifolium `LOBO` role transfer `mean r = +0.460`, perm $p = 0.00020$), while `500x` Winner's-Curse controls show `+18%`–`+33%` exhaustive LSA reordering gains match randomized nulls (`p = 0.377..0.717`).
   - Zero-leakage Top/Bottom-Half folio splits isolate **topic-dominant drift in Scribe 3 `Quire 20` (`Topic r = +0.828` vs. `Habit r = +0.368`)** against **closed-class orthographic habit drift in Scribe 2 `Quire 13` (`Habit r = +0.770`, $p = 8.2\times 10^{-25}$) and Scribe 1 `Herbal-A` early quires (`Habit r = +0.697`, $p = 1.4\times 10^{-105}` vs. `Topic r = +0.319`, `exp85A`)**. All core invariants survive `0%`–`100%` `,` + `[x:y]` marginalization (`exp78`).
4. **Multimodal Scan Nulls, Herbal Transition PMI, `'ary'` Discrimination & Procedural Generative Compression (`exp58`–`exp69`, `exp76`, `exp82`–`exp90`)**:
   - Across `163` Yale Beinecke scans, grayscale/prose-erased `DINOv2` crops, blind `LOQO` folio content predictors (`exp87`: `5-Role Mix JSD -15.5%, p = 1.4e-5`, visual scan gain `p = 1.0`), and inverse visual archetypes (`exp85B`: **`0 / 110` Herbal stems surviving `BH-FDR < 0.05`**) show **no folio-specific botanical species captioning**; pre-registered `'ary'` & `'aly'` occur predominantly in **`@Lz/@La` Astro/Zodiac & `@RC` rings (`12x` & `29x` vs. `2x` `@Lf` plant labels, `@Lc = 0`, `exp84A`)**, falsifying plant-organ meanings and supporting cross-domain nominal/entry closers (`H4`).
   - Controlling out raw Latin noun-hub marginals (`Vitruvius Architecture` raw `r = +0.864 -> PMI r = -0.031, p = 0.567`), **Transition PMI (`exp83B`)** aligns blind Even Quires with **11th-century *Macer Floridus* (`De viribus herbarum`) at `PMI r = +0.733` (`p = 0.0333`; Latin pharma vs. non-recipe controls `MW p = 0.0286`)**, and an **exact-normalized Procedural 5-Role + Morphology + Domino generative model (`exp90`)** beats an unstructured Surface Word-Bigram LM across **`8 / 8` unseen Even Quires (`+2,386.3` raw bits, `BIC-MDL 12.43 vs. 16.90` b/tok, `11x` fewer parameters, `p = 0.0039`)**.

![Figure 1 — Mid-Paragraph Line-Break Reset](figures/fig1_exp13_line_break_reset.svg)

---

## Holdout `19`-Gate, Free-Parameter (`DOF`) & Blind Perplexity Summary (`exp79`, `exp90`)

Synthetic `"workshop"` and `"ledger"` generators are evaluated strictly as **constructive sufficiency probes** (not historical identifications). Across `170` primary tests in `results/fdr_and_integrity_audit.json`, **`115 / 115` positive claims survive Benjamini–Hochberg FDR < 0.05** (`62 / 115` survive Holm–Bonferroni < 0.05).

| Stream / Constructive Probe | Holdout Gates (`/19`) | `Gate C19` (`OOV r`) | Continuous Rates (`DOF`) | Discrete Vocab / Rules | Blind Even-Quire Char LM (`LM2 vs LM0`) |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`Voynich_MS408_EvenQuires_BlindTest`** | **`19 / 19`** | **`+0.4953`** | `0` *(held-out)* | `0` *(held-out)* | **`+6,813.1`b raw / `+1,350.8`b MDL (`8/8` quires, `p = 0.00391`)** |
| **`Cipher_Gate19_Productive_Slot_Ledger`** | **`19 / 19`** | **`+0.3093`** | `9` | `640` stems (`100.0%` lossless) | Constructive sufficiency probe (`productive sub-stems`) |
| **`Gen_CompactLen18_DeNovo`** | `18 / 19` | `+0.4301` | `9` | `186` synthetic entries | Zero MS 408 words (`seed=6604` reaches `18/18` in `exp66A`) |
| **`Cipher_Gate18_Arbitrary_Ledger`** | `18 / 19` | `+0.0847` *(FAIL)* | `9` | `640` stems (`100.0%` lossless) | Fails `Gate C19` due to arbitrary root-to-concept spellings |
| **`Control_Medieval_1Line_Latin_Pharma`** | `11 / 19` | `+0.0000` *(FAIL)* | `0` | `3,111` Latin types | Wrapped Celsus Latin: `-4,972.6`b raw (`0/8` quires, `p = 1.0`) |
| **`Gen_LineReset_Domino_FST`** | `8 / 19` | `+0.0000` *(FAIL)* | `12` | `64` state rules | Memoryless line-resetting character/word FST |

![Figure 22 — Herbal PMI Graphs, 'ary' 4-Way Discrimination & 569-Stem Ledger, Cross-Scribe Drift & Dante Verse OMP Sparsity](figures/fig22_exp83_86_pharma_pmi_ledger_scribe_drift_and_dante.svg)

![Figure 23 — Blind Folio LOQO Prediction, Multi-Cue Decipherability MI Budget, Intra-Scribe Multiplicity & Procedural Generative Showdown](figures/fig23_exp87_90_folio_loqo_mi_budget_strata_and_generative.svg)

*(All 23 publication vector figures `Fig. 1`–`Fig. 23` and experiment-by-experiment derivations are documented in **[docs/EXPERIMENTS.md](docs/EXPERIMENTS.md)**.)*

---

## Quick Start & Automated Verification

Only Python 3.10+ with `numpy` and `scipy` is required (`5.6 MB` bundled in `data/`, `18` files SHA-256 verified via `data/SHA256SUMS.txt`, zero network calls):

```bash
pip install -r requirements.txt   # exact lockfile: pip install -r requirements-lock.txt

# 1. Zero-import clean-room verification of the 4 core claims (< 3s, zero imports from src/)
python3 src/verify_core_claims_cleanroom.py

# 2. Automated integrity, Markov calibration, manifest parity & SVG bounds unit tests (< 2s)
python3 -m unittest discover -s tests -v

# 3. Evaluate any external candidate text/generator on the 19-Gate & Mahalanobis-14D CLI (~8s)
python3 voynich_bench.py --demo

# 4. Fast CI verification (~4–7 min: runs core + fast exp42–exp90, FDR/SHA-256 audit & 23 figures from scratch; reuses cached multi-codex sweeps)
python3 reproduce_all.py --ci-fast

# 5. Full 90-experiment reproduction from scratch (no cached JSONs; includes blind 1-stage/2-stage solvers & multi-codex sweeps)
python3 reproduce_all.py
```

---

## Epistemic Status & Methodological Limitations

> [!IMPORTANT]
> - **Pre-peer-review empirical archive**: Zenodo DOI `10.5281/zenodo.24582518` archives deterministic code and data; it is not journal peer review, and **neither plaintext decipherment nor proof for or against an underlying natural language is claimed**.
> - **Model-conditional bounds**: Negative solver results (`exp1`, `exp2`, `exp24`), constructive sufficiency probes (`exp43`–`exp79`), and the `12.5%` crib-free species exchangeability ceiling (`exp76B`) apply to the tested cipher/ledger families without external cribs rather than all conceivable historical encodings.
> - **Single-codex & paleographic scope**: Out-of-quire (`LOQO`), cross-scribe (`LOSO`), cross-section (`LOSecO`), and cross-bifolium (`LOBO`) splits mitigate overfitting within MS 408 but cannot substitute for a second manuscript; `$H` scribe labels follow scholarly paleographic attributions (Currier 1976; Davis 2020; Layfield & Davis 2026).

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
  version      = {5.2.0},
  doi          = {10.5281/zenodo.24582518},
  url          = {https://doi.org/10.5281/zenodo.24582518}
}
```
