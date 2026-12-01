# Partial Keyless Recovery of the Naibbe Cipher and Within-Folio Structural Regularities in the Voynich Manuscript (MS 408)

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24582518.svg)](https://doi.org/10.5281/zenodo.24582518)
[![CI](https://github.com/isaoooo/voynich-cryptanalysis-and-structure/actions/workflows/ci.yml/badge.svg)](https://github.com/isaoooo/voynich-cryptanalysis-and-structure/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Reproducible](https://img.shields.io/badge/Reproducible-100%20Experiments%20%2B%2025%20Figures%20%2B%20Cleanroom%20%2B%202%20Lexicon%20CSVs-brightgreen.svg)](reproduce_all.py)

> **Scope & Navigation (`v6.0.0` — 100-Experiment Milestone)**: *"Partial Keyless Recovery of the Naibbe Cipher"* refers strictly to `exp1`'s keyless recovery on **Greshko's (2025, *Cryptologia*) unmodified official Pliny/Dante Naibbe reference ciphertexts** (used as positive controls), **not** to decipherment of Yale Beinecke MS 408. **Zero historical plaintext words are claimed for MS 408.**
>
> - **[SUMMARY.md](SUMMARY.md)** — Bilingual (English & Japanese) 5-minute executive roadmap (`v6.0.0`)
> - **[docs/EXPERIMENTS.md](docs/EXPERIMENTS.md)** — Complete 26-section technical catalog (`exp1`–`exp100`, `Fig. 1`–`Fig. 25`)
> - **[BENCHMARK.md](BENCHMARK.md)** — Primary Holdout `19`-Gate + `DOF` + Character/Word Perplexity + `Mahalanobis-14D` leaderboard (`voynich_bench.py`)
> - **[PRIOR_ART_AND_NOVELTY.md](PRIOR_ART_AND_NOVELTY.md)** — Explicit attribution table separating prior Voynich scholarship from original findings
> - **[data/ms408_stem_role_lexicon.csv](data/ms408_stem_role_lexicon.csv)** & **[data/ms408_stem_hypothesis_ledger.csv](data/ms408_stem_hypothesis_ledger.csv)** — Open `569`-stem role lexicon (`20` cols; `LOQO` out-of-sample coverage `80.0%`) & `6`-state falsifiable hypothesis ledger (`13` cols, hard cap `<= 85/100` absent cribs)

---

## Four Core Empirical Claims (Independently Verifiable in `< 3s`)

All four foundational regularities can be verified without importing any project parser or helper module via **[`src/verify_core_claims_cleanroom.py`](src/verify_core_claims_cleanroom.py)** (`~150` lines, Python stdlib + `numpy`):

1. **The Physical Line Is an Autonomous Syntactic Record (`exp13`, `exp48`, `exp65`, `exp71`, `exp79B`, `exp91B`, `exp97`)**:
   - Within-line cross-word `Ending -> Onset` mutual information (`+0.1857` bits) **resets completely at mid-paragraph right-margin line wraps** (`-0.0001` bits, `-0.1%` retention, $p = 0.489$; clean-room raw `2.04%` retention), spans across `<->` botanical cutouts (`724` pairs, $p = 0.025$), is independent of physical right-margin slack (`exp65`, `exp71`: $p = 0.319..0.898$), and **saves `+6,813.1` raw bits (`+1,350.8` net MDL/BIC bits) on a normalized Character 4-gram LM across `8 / 8` unseen Even Quires (`Wilcoxon p = 0.00391`, `exp79B`)**. Authentic 11th-century *Macer Floridus* hexameter verse lines (`2,268` lines, zero artificial wrapping, `exp91B`) remain separated on `H2 = 3.31`b vs. `2.10`b and reduplication (`0.00%` vs. `0.94%`), while blind Viterbi parsing resolves `1.59` procedural sub-clauses per MS 408 line (`R1/R2` obligatory core, `exp97`).
2. **Productive Sub-Stem Slot Grammar Shared Across Scribes, Dialects, Diagram Labels & Line Interiors (`exp67`–`exp99`)**:
   - Known peeled stems predict continuous line positions blind from Odd to Even Quires (`Spearman r = +0.756`, $p = 3.6\times 10^{-43}$), across all **`5 / 5` Davis scribal hands (`LOSO mean r = +0.528`)**, across **`45` zero-position `Lag-2` Currier `A ↔ B` twins (`r = +0.784`)**, and across `@Lf/@Lc/@Lz/@RC` diagram labels (`@P`-unseen label stems score `+0.59..+0.62` on `@P`'s `8`-rule scale, $p \le 6.4\times 10^{-5}$, `exp92A`; Gaussian Continuum Gap `Tibshirani K* = 1` confirms a continuous graded slot manifold, `exp95B`).
   - On **`100%` unseen Even-Quire `OOV` types**, Odd-Quire sub-stem morphology predicts blind position at **`r = +0.495` peeled / `r = +0.604` raw (`perm p = 0.00020`, `exp73`)**: `OMP k = 1` captures `89.5%` on MS 408 vs. `0.0%` on Dante verse (`exp86A`), **survives `100%` boundary- & `-m/-g`-free line interiors (`r = +0.217, p = 0.0144`, `k = 1: +0.254`, plus position-controlled section affinity `r = +0.313, p = 0.0042`, `exp94`)**, and a `28`-item mental-arithmetic rule card retains `68.5%–97.7%` of full `368`-feature model signal (`exp99`).
3. **Singulion Codicology (`Layfield & Davis 2026`), Segmentation Robustness & Local vs. Global Habit Drift (`exp14`, `exp77`, `exp78`, `exp81`, `exp85A`, `exp93A`)**:
   - Reproduces Layfield & Davis's (2026) exact **`50 / 52` (`96.15%`) single-scribe** and **`48 / 48` (`100%`) single-dialect** physical `($Q, $B)` singulions (`52`-bifolium `LOBO` role transfer `mean r = +0.460`, perm $p = 0.00020$), while `500x` Winner's-Curse controls show `+18%`–`+33%` exhaustive LSA reordering gains match randomized nulls (`p = 0.377..0.717`).
   - Zero-leakage Top/Bottom-Half folio splits isolate **topic-dominant drift in Scribe 3 `Quire 20` (`Topic r = +0.828` vs. `Habit r = +0.368` under strict half-split punctuation; `exp81` whole-folio punct `+0.743/+0.639`)** and **local 6-sheet habit similarity in Scribe 2 `Quire 13` (`Habit r = +0.770`, $p = 8.2\times 10^{-25}$) and Scribe 1 `Herbal-A` early quires (`Habit r = +0.697`, $p = 1.4\times 10^{-105}$ vs. `Topic r = +0.319`, `exp85A`)**, while **falsifying global 1-D chronological seriation across all `21` Scribe-1 `Herbal-A` singulions (`Top<->Bottom Fiedler r = -0.014, p = 0.947`, `exp93A`)**.
4. **Multimodal Scan Nulls, Frozen/`LOCO` Herbal PMI, `'ary'`/`'aly'` Finality Split & Procedural MDL (`exp58`–`exp69`, `exp76`, `exp82`–`exp100`)**:
   - Across `163` Yale Beinecke scans, `DINOv2` crops, blind `LOQO` folio predictors (`exp87`: `5-Role JSD -15.5%, p = 1.4e-5`, visual scan gain `p = 1.0`), held-out visual twins (`exp93B: p = 0.411`), and inverse visual archetypes (`exp85B`: **`0 / 110` Herbal stems surviving `BH-FDR < 0.05`**) show **no folio-specific botanical species captioning**. Pre-registered `'ary'` & `'aly'` (`exp84`, `exp92B`, `exp96B`) falsify plant-organ (`H1`), container (`H3`), and Zodiac month-number (`H5`) hypotheses while splitting grammatically into **`'ary'` (`79.5%` strict `L-1` closer; `0.958` multi-token astro position)** vs. **`'aly'` (`30.6%` `L-1`, Fisher $p = 1.8\times 10^{-6}$; `15` `@RC` ring hits)**.
   - Controlling out raw Latin noun-hub marginals (`Vitruvius` raw `r = +0.864 -> PMI r = -0.022, p = 0.558`), **11th-century *Macer Floridus* (`De viribus herbarum`)** aligns with Blind Even Quires under **hard-frozen `Exp82` `[2,0,1,3,4]` (`PMI r = +0.745, p = 0.0250`)**, **`LOCO` zero-*Macer* calibration (`r = +0.595`, raw $p = 0.0417$, 184-test BH-FDR $q = 0.060$), and `76`-chapter bootstrap (`95% CI [+0.280, +0.713]`, `exp83`, `exp91A`)**, while an **exact-normalized Procedural 5-Role + Morphology + Domino model (`exp90`)** beats an unstructured Surface Word-Bigram LM across **`8 / 8` unseen Even Quires (`+2,386.3` raw bits, `BIC-MDL 12.43 vs. 16.90` b/tok, `p = 0.0039`)**.

![Figure 1 — Mid-Paragraph Line-Break Reset](figures/fig1_exp13_line_break_reset.svg)

---

## Holdout `19`-Gate, Free-Parameter (`DOF`) & Blind Perplexity Summary (`exp79`, `exp90`, `exp98`)

Synthetic `"workshop"` and `"ledger"` generators are evaluated strictly as **century-agnostic formal sufficiency probes** (not historical identifications). Across `184` primary tests in `results/fdr_and_integrity_audit.json`, **`123 / 124` positive claims survive Benjamini–Hochberg FDR < 0.05** (`exp91A` `LOCO` at raw $p = 0.0417, q = 0.0604$; `64 / 124` survive Holm–Bonferroni < 0.05, and `6 / 8` zero-pair-independence clustered claims survive `M = 1,000` adaptive-RDOF Bonferroni in `exp98A`).

| Stream / Constructive Probe | Holdout Gates (`/19`) | `Gate C19` (`OOV r`) | Continuous Rates (`DOF`) | Discrete Vocab / Rules | Blind Even-Quire Char LM (`LM2 vs LM0`) |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`Voynich_MS408_EvenQuires_BlindTest`** | **`19 / 19`** | **`+0.4953`** | `0` *(held-out)* | `0` *(held-out)* | **`+6,813.1`b raw / `+1,350.8`b MDL (`8/8` quires, `p = 0.00391`)** |
| **`Cipher_Gate19_Productive_Slot_Ledger`** | **`19 / 19`** | **`+0.3093`** | `9` | `640` stems (`100.0%` lossless) | Constructive sufficiency probe (`productive sub-stems`) |
| **`Gen_CompactLen18_DeNovo`** | `18 / 19` | `+0.4301` | `9` | `186` synthetic entries | Zero MS 408 words (`seed=6604` reaches `18/18` in `exp66A`) |
| **`Cipher_Gate18_Arbitrary_Ledger`** | `18 / 19` | `+0.0847` *(FAIL)* | `9` | `640` stems (`100.0%` lossless) | Fails `Gate C19` due to arbitrary root-to-concept spellings |
| **`Control_Medieval_1Line_Latin_Pharma`** | `11 / 19` | `+0.0000` *(FAIL)* | `0` | `3,111` Latin types | Wrapped Celsus Latin: `-4,972.6`b raw (`0/8` quires, `p = 1.0`) |
| **`Gen_LineReset_Domino_FST`** | `8 / 19` | `+0.0000` *(FAIL)* | `12` | `64` state rules | Memoryless line-resetting character/word FST |

![Figure 24 — Frozen/LOCO Macer & Authentic Verse, Shared @L/@P System & 'ary'/'aly' Split, Scribe-1 Seriation Null, Interior OMP & Continuum Audit](figures/fig24_exp91_95_macer_loco_ary_aly_seriation_interior_and_network.svg)

![Figure 25 — Zodiac 5-Hypothesis Audit, Viterbi Sub-Clauses, Clustered M=1000 RDOF, 28-Item Human Rule Card & 3-Folio Structural Reading](figures/fig25_exp96_100_zodiac_viterbi_rdof_rulecard_and_milestone.svg)

*(All 25 publication vector figures `Fig. 1`–`Fig. 25` and experiment-by-experiment derivations are documented in **[docs/EXPERIMENTS.md](docs/EXPERIMENTS.md)**.)*

---

## Quick Start & Automated Verification

Only Python 3.10+ with `numpy` and `scipy` is required (`5.8 MB` bundled in `data/`, `18` files SHA-256 verified via `data/SHA256SUMS.txt`, zero network calls):

```bash
pip install -r requirements.txt   # exact lockfile: pip install -r requirements-lock.txt

# 1. Zero-import clean-room verification of the 4 core claims (< 3s, zero imports from src/)
python3 src/verify_core_claims_cleanroom.py

# 2. Automated integrity, Markov calibration, manifest parity & SVG bounds unit tests (< 5s)
python3 -m unittest discover -s tests -v

# 3. Evaluate any external candidate text/generator on the 19-Gate & Mahalanobis-14D CLI (~8s)
python3 voynich_bench.py --demo

# 4. Fast CI verification (~4–7 min: runs core + fast exp42–exp100, FDR/SHA-256 audit & 25 figures from scratch; reuses cached multi-codex sweeps)
python3 reproduce_all.py --ci-fast

# 5. Full 100-experiment reproduction from scratch (no cached JSONs; includes blind 1-stage/2-stage solvers & multi-codex sweeps)
python3 reproduce_all.py
```

---

## Epistemic Status & Methodological Limitations

> [!IMPORTANT]
> - **Pre-peer-review archive & formal undecidability (`exp76B`, `exp88`, `exp98C`, `exp100`)**: Zenodo DOI `10.5281/zenodo.24582518` archives deterministic code and data; it is not journal peer review, and **zero historical plaintext words are claimed**. Out-of-sample MDL and sub-stem `OOV` rules separate procedural/productive-morphology models (`Model C` unencrypted procedural notation and `Model D` lossless slot-indexed cipher ledger) from surface Markov (`Model A`) and static templates (`Model B`), whereas adjudicating between `Model C` and `Model D`—or identifying botanical/astronomical proper names—is **formally underdetermined without external bilingual cribs**.
> - **Century-agnostic gates, adaptive sequential design & clustering (`exp91B`, `exp95B`, `exp98A`)**: Legacy identifier strings (`15c_Workshop`) refer only to MS 408's radiocarbon period (`1404–1438 CE`), not century-dating tests. Because `exp1`–`exp100` evolved sequentially, BH-FDR (`123 / 124`) is supplemented by **strictly Odd->Even holdout MDL** (`exp79B`, `exp90`) and **zero-pair-independence folio/bifolium/quire-clustered tests penalizing `M = 1,000` researcher degrees of freedom (`6 / 8` surviving `< 5e-5`, `exp98A`)**. Similarly, `K = 5` and `K = 9` represent convenient discretizations of a continuous slot-morphology manifold (`Tibshirani Continuum Gap K* = 1`, `exp95B`), and single-codex splits (`LOQO`, `LOSO`, `LOBO`) cannot substitute for a second manuscript.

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
  version      = {6.0.0},
  doi          = {10.5281/zenodo.24582518},
  url          = {https://doi.org/10.5281/zenodo.24582518}
}
```
