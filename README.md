# Partial Keyless Recovery of the Naibbe Cipher and Within-Folio Structural Regularities in the Voynich Manuscript (MS 408)

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24582518.svg)](https://doi.org/10.5281/zenodo.24582518)
[![CI](https://github.com/isaoooo/voynich-cryptanalysis-and-structure/actions/workflows/ci.yml/badge.svg)](https://github.com/isaoooo/voynich-cryptanalysis-and-structure/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Reproducible](https://img.shields.io/badge/Reproducible-128%20Experiments%20%2B%2031%20Figures%20%2B%20Cleanroom%20%2B%202%20CLIs-brightgreen.svg)](reproduce_all.py)

> **Scope & Navigation (`v6.5.0` — 128-Experiment Suite)**: *"Partial Keyless Recovery of the Naibbe Cipher"* refers strictly to `exp1`'s keyless recovery on **Greshko's (2025, *Cryptologia*) unmodified official Pliny/Dante Naibbe reference ciphertexts** (used as positive controls), **not** to decipherment of Yale Beinecke MS 408. **Zero historical plaintext words are claimed for MS 408.**
>
> - **[SUMMARY.md](SUMMARY.md)** — Bilingual (English & Japanese) 5-minute executive roadmap (`v6.5.0`)
> - **[docs/EXPERIMENTS.md](docs/EXPERIMENTS.md)** — Complete 32-section technical catalog (`exp1`–`exp128`, `Fig. 1`–`Fig. 31`)
> - **[BENCHMARK.md](BENCHMARK.md)** — Primary Holdout `19`-Gate + `DOF` + Perplexity + `Mahalanobis-14D` (`voynich_bench.py`) & Automated Crib-Screening CLI (`voynich_crib_test.py`)
> - **[PRIOR_ART_AND_NOVELTY.md](PRIOR_ART_AND_NOVELTY.md)** — Explicit attribution table separating prior Voynich scholarship from original findings
> - **[data/ms408_stem_role_lexicon.csv](data/ms408_stem_role_lexicon.csv)** & **[data/ms408_stem_hypothesis_ledger.csv](data/ms408_stem_hypothesis_ledger.csv)** — Open `569`-stem role lexicon (`20` cols; `LOQO` out-of-sample coverage `80.0%`) & `6`-state falsifiable hypothesis ledger (`13` cols, hard cap `<= 85/100` absent cribs)

---

## Four Core Empirical Claims (Independently Verifiable in `< 3s`)

All four foundational regularities can be verified without importing any project parser or helper module via **[`src/verify_core_claims_cleanroom.py`](src/verify_core_claims_cleanroom.py)** (`~150` lines, Python stdlib + `numpy`):

1. **The Physical Line Is an Autonomous `L -> R` Syntactic Record (`exp13`, `exp48`, `exp65`, `exp71`, `exp79B`, `exp91B`, `exp97`, `exp108A`)**:
   - Within-line cross-word `Ending -> Onset` mutual information (`+0.1857` bits) **resets completely at mid-paragraph right-margin line wraps** (`-0.0001` bits, `-0.1%` retention, $p = 0.489$; clean-room raw `2.04%` retention), spans across `<->` botanical cutouts (`724` pairs, $p = 0.025$), is independent of physical right-margin slack (`exp65`, `exp71`: $p = 0.319..0.898$), and **saves `+6,813.1` raw bits (`+1,350.8` net MDL/BIC bits) on a normalized Character 4-gram LM across `8 / 8` unseen Even Quires (`Wilcoxon p = 0.00391`, `exp79B`)**. Permutation-corrected Stem MI ranks Horizontal `L -> R` (`0.110`b) `2.8x` above Vertical Slot-Columns (`0.039`b) and `8.3x` above Line-Wrap (`0.013`b), while shuffling words within lines degrades cross-entropy **`165x` more than shuffling lines (`exp108A`)**. Isolating strictly **within-subclause** transitions (`2,770` Viterbi clauses, `exp97`, `exp116`) uncovers a **strong directional arrow (`ΔH2 = +0.132b, z = +7.11`; folio-clustered Markov `Δ = +0.333b, p = 4.7e-6`, matching 11c *Macer* `+0.326b`, whereas the same Viterbi on time-reversed Even lines is null: `ΔH2 = +0.002b, p = 0.914`)**, while a **non-circular (zero-Viterbi) check (`exp121B`)** falsifies interior post-`-m/-g` slot reset (`pos-matched Δ = +0.044, p = 0.957` null — showing the raw `3.94x` interior spike was Viterbi emission circularity and confirming `-m/-g` is primarily line-final).
2. **2D Sub-Stem Factorization, Causal GPU SAE Steering & Process Forensics Across All 5 Hands (`exp67`–`exp105`, `exp123`–`exp127`)**:
   - Known peeled stems predict continuous line positions blind from Odd to Even Quires (`Spearman r = +0.756`, $p = 3.6\times 10^{-43}$), across all **`5 / 5` Davis scribal hands (`LOSO mean r = +0.528`)**, across **`45` zero-position `Lag-2` Currier `A ↔ B` twins (`r = +0.784`)**, and across `@Lf/@Lc/@Lz/@RC` diagram labels (`@P`-unseen label stems score `+0.59..+0.62` on `@P`'s `8`-rule scale, $p \le 6.4\times 10^{-5}$, `exp92A`; Continuum Gap `K* = 1`, `exp95B`).
   - On **`100%` unseen Even-Quire `OOV` types**, Odd-Quire sub-stem morphology predicts blind position (`r = +0.495` peeled / `r = +0.604` raw, `exp73`), **survives boundary- & `-m/-g`-free interiors (`r = +0.217`, `exp94A`)**, **cache-masked (`r = +0.550`, `exp120`) and strict global first-occurrence singletons (`2,694` peeled `r = +0.397` / `3,030` raw `r = +0.451`, folio-clustered 95% CI `[0.352, 0.439]`, `exp125`)**, and **H2-matched `BPE-35` primitive glyphs (`OOV r = +0.504`, `exp109`)**. Mechanistically, **Colab Tesla T4 GPU `128->512` SAE (`R^2 = 0.9985`, `exp119`, `exp123`)** proves causal wiring: **zero-ablating `12` `rel_pos` features hurts loss `22.0x` more than random (`+0.0638` vs `+0.0029 b/ch`), and steering `+1.5 * v_pos` causally lifts `P('m')` `1.37x` (`0.0059 -> 0.0080`) and `P('\n')` `1.62x` (`0.0299 -> 0.0484`, `2.80x` vs `-1.5`)**! Counterfactual `OOV` mutation (`exp127`) confirms `Coda > Core` on slot (`p = 3.8e-19`) while masking `Prefix+Core` drops 5-role accuracy `-16.5 pp`, and within-folio lexical caching decays monotonically with **`13.2`-line half-life (`r = -0.929, p = 0.0025`, `exp126`)**.
3. **Zero-Text `DINOv2` Handwriting Manifold, Singulion Codicology & Local vs. Global Habit Drift (`exp14`, `exp77`, `exp81`, `exp85A`, `exp93A`, `exp124`)**:
   - **Zero-text `DINOv2-ViT-S/14` on `1,639` raw ink patches across `137` Yale Beinecke folios (`exp124`, Colab Tesla T4 GPU)** classifies Davis's `5` scribes blind under strict `LOQO` (**`46.0%`, `3,000x` quire-perm $p = 0.00033$**) and aligns raw ink-pixel distance with EVA lexical distance across all `136` prose folios (**`Mantel r = +0.2044, p = 0.00050`**; null within Scribe-1 Herbal `r = +0.038, p = 0.075`, proving cross-scribe paleography <-> dialect alignment).
   - Reproduces Layfield & Davis's (2026) exact **`50 / 52` (`96.15%`) single-scribe** and **`48 / 48` (`100%`) single-dialect** physical `($Q, $B)` singulions (`LOBO mean r = +0.460`, $p = 0.00020$), isolates topic-dominant drift in `Q20` (`r = +0.828`) and local 6-sheet habit drift in `Q13`/`Herbal-A` (`exp81`, `exp85A`), while falsifying global 1-D Scribe-1 chronological seriation (`r = -0.014, p = 0.947`, `exp93A`).
4. **Diagram/Rosetta Falsifications, Blind `'ary'`/`'aly'` Terminator Forecast, *Macer* PMI & Crib Stress Calibration (`exp58`–`exp69`, `exp82`–`exp128`)**:
   - Whole-page scans, `DINOv2` botanical crops (`0 / 110` Herbal stems, `exp85B`), **blind organ counts (`0 / 240`, `exp111A`), Zodiac `~30`-day slots (`p = 0.255`, `exp112A`), intra-page Pharma bands (`p = 0.332`), Rosettes `9`-disc topology (`p = 0.503`, `exp103`), Petersen–Stolfi's `14` plant twins (`p = 0.239`), deconfounded clock spokes (`p = 0.281`, `exp104`), and `17` `# Plant ID:` assignments (`p = 0.873`, `exp107B`)** all test null for direct species/day-numeral captioning. Conversely, pre-registered blind forecasting confirms **`'ary'` as a line/entry terminator (`69.6%` vs `'aly'` `34.3%`, $p = 0.00872$, `exp101`)** and forecasts top-10 blind stems (`Slot r = +0.697, <EOS> r = +0.515, Herbal r = +0.442`, `exp128B`).
   - Controlling out Latin noun-hub marginals (`Vitruvius PMI r = -0.022`), **11c *Macer Floridus*** aligns with Blind Even Quires under **hard-frozen `[2,0,1,3,4]` (`PMI r = +0.745, p = 0.0250`)** and **`LOCO` (`r = +0.595`, `exp91A`)**, while `M3` beats Word-Bigram LM across `8 / 8` Even Quires (`+2,386.3` raw bits, `exp90`) and correlates with the GPU Transformer (`1.834 b/ch`, `r = +0.790`, `exp115`, `exp117`). Strict **3-party blind calibration (`exp113`)** and **`voynich_crib_test.py` (`AUROC = 1.000` at `k >= 20`, `exp118`; `5/5` stress calibration across exact/50%-noisy/cross-author *Pliny->Macer* vs reversed/random in `exp128A`)** establish objective glossary screening (`exp122`).

![Figure 1 — Mid-Paragraph Line-Break Reset](figures/fig1_exp13_line_break_reset.svg)

---

## Holdout `19`-Gate, Free-Parameter (`DOF`) & Blind Perplexity Summary (`exp79`, `exp90`, `exp98`, `exp106`)

Synthetic `"workshop"` and `"ledger"` generators are evaluated strictly as **century-agnostic formal sufficiency probes** (not historical identifications). Across `226` primary tests in `results/fdr_and_integrity_audit.json`, **`146 / 150` positive claims survive global BH-FDR < 0.05** (`145 / 150` survive hierarchical claim-family BH-FDR < 0.05, **`20 / 20` survive both BH-FDR & Holm–Bonferroni < 0.05 in the Frozen 20-Claim Core Registry**, and `6 / 8` zero-pair-independence clustered claims survive `M = 1,000` adaptive-RDOF Bonferroni in `exp98A`).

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

*(All 31 publication vector figures `Fig. 1`–`Fig. 31` and experiment-by-experiment derivations are documented in **[docs/EXPERIMENTS.md](docs/EXPERIMENTS.md)**.)*

---

## Quick Start & Automated Verification

Only Python 3.10+ with `numpy` and `scipy` is required (`7.4 MB` bundled in `data/`, `24` files SHA-256 verified via `data/SHA256SUMS.txt`, zero network calls):

```bash
pip install -r requirements.txt   # exact lockfile: pip install -r requirements-lock.txt

# 1. Zero-import clean-room verification of the 4 core claims (< 3s, zero imports from src/)
python3 src/verify_core_claims_cleanroom.py

# 2. Automated integrity, Markov calibration, manifest parity & SVG bounds unit tests (< 5s)
python3 -m unittest discover -s tests -v

# 3. Evaluate any candidate text/generator (19-Gate CLI) or proposed glossary CSV (Crib CLI)
python3 voynich_bench.py --demo
python3 voynich_crib_test.py --demo

# 4. Fast CI verification (~4–8 min: runs core + fast exp42–exp128, FDR/SHA-256 audit & 31 figures from scratch)
python3 reproduce_all.py --ci-fast

# 5. Full 128-experiment reproduction from scratch (no cached JSONs)
python3 reproduce_all.py
```

---

## Epistemic Status & Methodological Limitations

> [!IMPORTANT]
> - **Pre-peer-review archive & formal undecidability (`exp76B`, `exp88`, `exp98C`, `exp100`, `exp107`, `exp113`, `exp118`, `exp122`, `exp128`)**: Zenodo DOI `10.5281/zenodo.24582518` archives deterministic code and data; it is not journal peer review, and **zero historical plaintext words are claimed**. Out-of-sample MDL, GPU Transformer/SAE causal steering (`exp109`, `exp115`, `exp119`, `exp123`), global first-occurrence `OOV` (`exp120`, `exp125`), within-subclause directional arrows (`exp116`), and zero-text `DINOv2` ink manifolds (`exp124`) separate procedural/productive-morphology models (`Model C` and `Model D`) from surface Markov (`Model A`), static templates (`Model B`), asemic books (`exp117`), and unindexed ciphers (`exp106`), whereas adjudicating between `Model C` and `Model D`—or identifying botanical/astronomical proper names—is **formally underdetermined without external bilingual cribs** (tested glossaries in `exp122` score `CompZ < 0` vs. true *Macer* cribs `+15.60`).
> - **Century-agnostic gates, hierarchical FDR & Frozen Core (`exp91B`, `exp95B`, `exp98A`)**: Legacy identifier strings (`15c_Workshop`) refer only to MS 408's radiocarbon period (`1404–1438 CE`), not century-dating tests. Because `exp1`–`exp128` evolved sequentially, global BH-FDR (`146 / 150`) is supplemented by **hierarchical claim-family BH-FDR (`145 / 150`)**, a **Frozen 20-Claim Core Registry (`20 / 20` BH-FDR & Holm < 0.05)**, **strictly Odd->Even holdout MDL**, **proper Brier/Log-Loss scoring (`ECE = 0.0289`, `exp108B`)**, and **zero-pair-independence clustered tests penalizing `M = 1,000` RDOF (`6 / 8` surviving `< 5e-5`, `exp98A`)**.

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
  version      = {6.5.0},
  doi          = {10.5281/zenodo.24582518},
  url          = {https://doi.org/10.5281/zenodo.24582518}
}
```
