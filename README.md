# Partial Keyless Recovery of the Naibbe Cipher and Within-Folio Structural Regularities in the Voynich Manuscript (MS 408)

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24582518.svg)](https://doi.org/10.5281/zenodo.24582518)
[![CI](https://github.com/isaoooo/voynich-cryptanalysis-and-structure/actions/workflows/ci.yml/badge.svg)](https://github.com/isaoooo/voynich-cryptanalysis-and-structure/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Reproducible](https://img.shields.io/badge/Reproducible-122%20Experiments%20%2B%2030%20Figures%20%2B%20Cleanroom%20%2B%202%20CLIs-brightgreen.svg)](reproduce_all.py)

> **Scope & Navigation (`v6.4.0` — 122-Experiment Suite)**: *"Partial Keyless Recovery of the Naibbe Cipher"* refers strictly to `exp1`'s keyless recovery on **Greshko's (2025, *Cryptologia*) unmodified official Pliny/Dante Naibbe reference ciphertexts** (used as positive controls), **not** to decipherment of Yale Beinecke MS 408. **Zero historical plaintext words are claimed for MS 408.**
>
> - **[SUMMARY.md](SUMMARY.md)** — Bilingual (English & Japanese) 5-minute executive roadmap (`v6.4.0`)
> - **[docs/EXPERIMENTS.md](docs/EXPERIMENTS.md)** — Complete 31-section technical catalog (`exp1`–`exp122`, `Fig. 1`–`Fig. 30`)
> - **[BENCHMARK.md](BENCHMARK.md)** — Primary Holdout `19`-Gate + `DOF` + Perplexity + `Mahalanobis-14D` (`voynich_bench.py`) & Automated Crib-Screening CLI (`voynich_crib_test.py`)
> - **[PRIOR_ART_AND_NOVELTY.md](PRIOR_ART_AND_NOVELTY.md)** — Explicit attribution table separating prior Voynich scholarship from original findings
> - **[data/ms408_stem_role_lexicon.csv](data/ms408_stem_role_lexicon.csv)** & **[data/ms408_stem_hypothesis_ledger.csv](data/ms408_stem_hypothesis_ledger.csv)** — Open `569`-stem role lexicon (`20` cols; `LOQO` out-of-sample coverage `80.0%`) & `6`-state falsifiable hypothesis ledger (`13` cols, hard cap `<= 85/100` absent cribs)

---

## Four Core Empirical Claims (Independently Verifiable in `< 3s`)

All four foundational regularities can be verified without importing any project parser or helper module via **[`src/verify_core_claims_cleanroom.py`](src/verify_core_claims_cleanroom.py)** (`~150` lines, Python stdlib + `numpy`):

1. **The Physical Line Is an Autonomous `L -> R` Syntactic Record (`exp13`, `exp48`, `exp65`, `exp71`, `exp79B`, `exp91B`, `exp97`, `exp108A`)**:
   - Within-line cross-word `Ending -> Onset` mutual information (`+0.1857` bits) **resets completely at mid-paragraph right-margin line wraps** (`-0.0001` bits, `-0.1%` retention, $p = 0.489$; clean-room raw `2.04%` retention), spans across `<->` botanical cutouts (`724` pairs, $p = 0.025$), is independent of physical right-margin slack (`exp65`, `exp71`: $p = 0.319..0.898$), and **saves `+6,813.1` raw bits (`+1,350.8` net MDL/BIC bits) on a normalized Character 4-gram LM across `8 / 8` unseen Even Quires (`Wilcoxon p = 0.00391`, `exp79B`)**. Permutation-corrected Stem MI ranks Horizontal `L -> R` (`0.110`b) `2.8x` above Vertical Slot-Columns (`0.039`b) and `8.3x` above Line-Wrap (`0.013`b), while shuffling words within lines degrades cross-entropy **`165x` more than shuffling lines (`exp108A`)**. Isolating strictly **within-subclause** transitions (`2,770` Viterbi clauses, `exp97`, `exp116`) uncovers a **strong directional arrow (`ΔH2 = +0.132b, z = +7.11`; folio-clustered Markov `Δ = +0.333b, p = 4.7e-6`, matching 11c *Macer* `+0.326b`, whereas the same Viterbi on time-reversed Even lines is null: `ΔH2 = +0.002b, p = 0.914`)**, and strictly **line-interior clause-final tokens enrich `-m/-g` by `3.94x` (`2.84%` vs `0.72%`, $p = 5.1\times 10^{-8}$, `exp121B`)**.
2. **2D Sub-Stem Factorization (`[Domain Core] + [Grammar Coda]`) & Process Forensics Across All 5 Hands (`exp67`–`exp105`, `exp108B`)**:
   - Known peeled stems predict continuous line positions blind from Odd to Even Quires (`Spearman r = +0.756`, $p = 3.6\times 10^{-43}$), across all **`5 / 5` Davis scribal hands (`LOSO mean r = +0.528`)**, across **`45` zero-position `Lag-2` Currier `A ↔ B` twins (`r = +0.784`)**, and across `@Lf/@Lc/@Lz/@RC` diagram labels (`@P`-unseen label stems score `+0.59..+0.62` on `@P`'s `8`-rule scale, $p \le 6.4\times 10^{-5}$, `exp92A`; Gaussian Continuum Gap `Tibshirani K* = 1` confirms a continuous graded slot manifold, `exp95B`).
   - On **`100%` unseen Even-Quire `OOV` types**, Odd-Quire sub-stem morphology predicts blind position (`r = +0.495` peeled / `r = +0.604` raw, $p = 0.00020$, `exp73`), **survives `100%` boundary- & `-m/-g`-free interiors (`r = +0.217, p = 0.0144`, `exp94A`)**, **`100%` cache-masked first-occurrence-only tokens (`OOV r = +0.550, p = 0.00033`, `exp120`)**, and **H2-matched `BPE-35` primitive glyphs (`OOV r = +0.504`; GPU Transformer `1.944`–`1.834 b/ch` + `128->512` GPU SAE `R^2 = 0.9985` self-organizing around `rel_pos`, `-y/-dy/-n/-m` codas & `Currier B`, `exp109`, `exp119`)**, factorizes orthogonally into **`CORE` Domain (`58.3%`)** vs. **`CODA` Grammar (`39.0%`, `exp102A`)**, and retains `68.5%–97.7%` accuracy on a **`31`-item rule card (`exp99`)**. Process forensics (`exp105`, `exp110`, `exp114`) confirm pre-alteration load (`p = 0.0085`), `5 / 5`-scribe `d = 1` slot inflection (`56.7%, p = 1.9\times 10^{-29}`), and page-clustered quill ink-dip surprisal (`p = 0.0100`, while resets test null `p = 0.889`), whereas length-matched `,` `4–5c` `b/ch` (`p = 0.238`), fixed *Vorlage* periodicity (`p = 0.092..0.815`), and cross-scribe 1-char key swaps (`0.0%–2.5%`) test null.
3. **Singulion Codicology (`Layfield & Davis 2026`), Segmentation Robustness & Local vs. Global Habit Drift (`exp14`, `exp77`, `exp78`, `exp81`, `exp85A`, `exp93A`)**:
   - Reproduces Layfield & Davis's (2026) exact **`50 / 52` (`96.15%`) single-scribe** and **`48 / 48` (`100%`) single-dialect** physical `($Q, $B)` singulions (`52`-bifolium `LOBO` role transfer `mean r = +0.460`, perm $p = 0.00020$), while `500x` Winner's-Curse controls show `+18%`–`+33%` exhaustive LSA reordering gains match randomized nulls (`p = 0.377..0.717`).
   - Zero-leakage Top/Bottom-Half folio splits isolate **topic-dominant drift in Scribe 3 `Quire 20` (`Topic r = +0.828` vs. `Habit r = +0.368`)** and **local 6-sheet habit similarity in Scribe 2 `Quire 13` (`Habit r = +0.770`, $p = 8.2\times 10^{-25}$) and Scribe 1 `Herbal-A` early quires (`Habit r = +0.697`, $p = 1.4\times 10^{-105}$ vs. `Topic r = +0.319`, `exp85A`)**, while **falsifying global 1-D chronological seriation across all `21` Scribe-1 `Herbal-A` singulions (`Top<->Bottom Fiedler r = -0.014, p = 0.947`, `exp93A`)**.
4. **Diagram/Rosetta Falsifications, Blind `'ary'`/`'aly'` Terminator Forecast, *Macer* PMI & Crib Phase Transition (`exp58`–`exp69`, `exp82`–`exp108`)**:
   - Whole-page scans, `DINOv2` crops (`0 / 110` Herbal stems surviving `BH-FDR < 0.05`, `exp85B`), **blind botanical organ counts (`0 / 240` stems, `min q = 0.601`, `exp111A`), Zodiac `~30`-day nymph slot numerals (`p = 0.255`, `exp112A`), intra-page Pharma bands (`p = 0.332`), Rosettes `9`-disc topology (`p = 0.503`, `exp103`), Petersen–Stolfi's `14` visual plant twins (`p = 0.239`), deconfounded clock spokes (`p = 0.281`, `exp104`), and `17` `# Plant ID:` assignments (`p = 0.873`, `exp107B`)** all test null for direct visual/species/day-numeral cross-indexing (while close-wrap drawing layout shortens lines `r = -0.256, p = 0.0179`, `exp111B`). Conversely, pre-registered blind forecasting (`exp101`) confirms **`'ary'` as a line/entry terminator (`69.6%` `<EOS>` vs. `'aly'` `34.3%`, $p = 0.00872$, paralleling *Apicius* `81.8%` vs. `15.2%`)**.
   - Controlling out Latin noun-hub marginals (`Vitruvius PMI r = -0.022`), **11th-century *Macer Floridus*** aligns with Blind Even Quires under **hard-frozen `[2,0,1,3,4]` (`PMI r = +0.745, p = 0.0250`)** and **`LOCO` (`r = +0.595`, `exp91A`)**, while Procedural `M3` beats Surface Word-Bigram LM across **`8 / 8` Even Quires (`+2,386.3` raw bits, `exp90`)**, correlates with the **Colab GPU Transformer (`1.834 b/ch`, `r = +0.790`; neural advantage driven by page-level lexical caching `p = 1.7e-14` & `2–4w` local attention, separating MS 408 cleanly from Asemic books `2.730 b/ch`, `exp115`, `exp117`)**, and wins a 4-specialist tournament (`Brier = 0.7233`, `exp108B`). Strict **3-party zero-leakage blind calibration on 5 encrypted *Macer* patients (`exp113`)** (`T1 = 88%–91%` on `P1–P4`; `P2` Odd-only `OOV r = +0.582 ≈ MS408`; `k=0 -> 40` Top-1 `15–26% -> 37–38%` bijective vs `0.7% -> 4.9%` Alberti) and **`voynich_crib_test.py` (`AUROC = 1.000` at `k >= 20`, `exp118`)** establish objective crib verification.

![Figure 1 — Mid-Paragraph Line-Break Reset](figures/fig1_exp13_line_break_reset.svg)

---

## Holdout `19`-Gate, Free-Parameter (`DOF`) & Blind Perplexity Summary (`exp79`, `exp90`, `exp98`, `exp106`)

Synthetic `"workshop"` and `"ledger"` generators are evaluated strictly as **century-agnostic formal sufficiency probes** (not historical identifications). Across `219` primary tests in `results/fdr_and_integrity_audit.json`, **`141 / 145` positive claims survive global BH-FDR < 0.05** (`139 / 145` survive hierarchical claim-family BH-FDR < 0.05, **`20 / 20` survive both BH-FDR & Holm–Bonferroni < 0.05 in the Frozen 20-Claim Core Registry**, and `6 / 8` zero-pair-independence clustered claims survive `M = 1,000` adaptive-RDOF Bonferroni in `exp98A`).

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

![Figure 30 — GPU Sparse Autoencoder & Cache Closure, Cache-Masked OOV Generalization, Line-Interior Clause-Final -m/-g & Published Glossary Screening](figures/fig30_exp119_122_sae_cache_mask_clause_archetypes_and_glossary_screen.svg)

*(All 30 publication vector figures `Fig. 1`–`Fig. 30` and experiment-by-experiment derivations are documented in **[docs/EXPERIMENTS.md](docs/EXPERIMENTS.md)**.)*

---

## Quick Start & Automated Verification

Only Python 3.10+ with `numpy` and `scipy` is required (`7.2 MB` bundled in `data/`, `22` files SHA-256 verified via `data/SHA256SUMS.txt`, zero network calls):

```bash
pip install -r requirements.txt   # exact lockfile: pip install -r requirements-lock.txt

# 1. Zero-import clean-room verification of the 4 core claims (< 3s, zero imports from src/)
python3 src/verify_core_claims_cleanroom.py

# 2. Automated integrity, Markov calibration, manifest parity & SVG bounds unit tests (< 5s)
python3 -m unittest discover -s tests -v

# 3. Evaluate any candidate text/generator (19-Gate CLI) or proposed glossary CSV (Crib CLI)
python3 voynich_bench.py --demo
python3 voynich_crib_test.py --demo

# 4. Fast CI verification (~4–8 min: runs core + fast exp42–exp122, FDR/SHA-256 audit & 30 figures from scratch)
python3 reproduce_all.py --ci-fast

# 5. Full 122-experiment reproduction from scratch (no cached JSONs)
python3 reproduce_all.py
```

---

## Epistemic Status & Methodological Limitations

> [!IMPORTANT]
> - **Pre-peer-review archive & formal undecidability (`exp76B`, `exp88`, `exp98C`, `exp100`, `exp107`, `exp113`, `exp118`, `exp122`)**: Zenodo DOI `10.5281/zenodo.24582518` archives deterministic code and data; it is not journal peer review, and **zero historical plaintext words are claimed**. Out-of-sample MDL, GPU Transformer BPE/residual/SAE sweeps (`exp109`, `exp115`, `exp117`, `exp119`), cache-masked `OOV` (`exp120`), within-subclause directional arrows (`exp116`, `exp121`), and process forensics separate procedural/productive-morphology models (`Model C` and `Model D`) from surface Markov (`Model A`), static templates (`Model B`), asemic books (`exp117`), and unindexed ciphers (`exp106`), whereas adjudicating between `Model C` and `Model D`—or identifying botanical/astronomical proper names—is **formally underdetermined without external bilingual cribs** (tested glossaries in `exp122` score `CompZ < 0` vs. true *Macer* cribs `+15.60`).
> - **Century-agnostic gates, hierarchical FDR & Frozen Core (`exp91B`, `exp95B`, `exp98A`)**: Legacy identifier strings (`15c_Workshop`) refer only to MS 408's radiocarbon period (`1404–1438 CE`), not century-dating tests. Because `exp1`–`exp122` evolved sequentially, global BH-FDR (`141 / 145`) is supplemented by **hierarchical claim-family BH-FDR (`139 / 145`)**, a **Frozen 20-Claim Core Registry (`20 / 20` BH-FDR & Holm < 0.05)**, **strictly Odd->Even holdout MDL**, **proper Brier/Log-Loss scoring (`ECE = 0.0289`, `exp108B`)**, and **zero-pair-independence clustered tests penalizing `M = 1,000` RDOF (`6 / 8` surviving `< 5e-5`, `exp98A`)**.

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
  version      = {6.4.0},
  doi          = {10.5281/zenodo.24582518},
  url          = {https://doi.org/10.5281/zenodo.24582518}
}
```
