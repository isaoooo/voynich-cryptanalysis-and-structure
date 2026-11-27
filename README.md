# Partial Keyless Recovery of the Naibbe Cipher and Within-Folio Structural Regularities in the Voynich Manuscript (MS 408)

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24582518.svg)](https://doi.org/10.5281/zenodo.24582518)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Reproducible](https://img.shields.io/badge/Reproducible-10%20Experiments%20%2B%20Tests-brightgreen.svg)](reproduce_all.py)

This repository provides a self-contained, reproducible empirical test suite (`python3 reproduce_all.py`) and automated invariant tests (`python3 -m unittest discover -s tests -v`) investigating ten concrete questions on Yale Beinecke MS 408 (the Voynich Manuscript):

1. **Discriminative Keyless Recovery Benchmarks (`exp1`–`exp2`)**: To what extent can verbose homophonic bigram/unigram substitution ciphers—specifically **Michael A. Greshko's (2025, *Cryptologia*) official Naibbe cipher**—as well as **3-slot tonal syllable scripts** and **Cappelli-style 15th-century Latin contractions** be partially recovered *keyless* (without cipher tables), and does MS 408 separate from a word-shuffled null under those same solvers?
2. **Folio-Clustered Structural Regularities & Multi-Transcriber Robustness (`exp3`–`exp5`)**: Building on positional and inter-word observations by Tiltman (1967), Currier (1976), Smith & Ponzi (2020), and Bowern & Lindemann (2021), how consistent are adjacent word reduplication, minimal-pair coda contrasts (`-r` vs. `-l`), single-stroke positional shifts, and diagram-register differences under folio-level clustering, 280-hypothesis Bonferroni correction, and **four independent transcriptions spanning 50 years and three alphabets** (EVA, Friedman/FSG, Currier)?
3. **Markov Order, Currier A/B Feature Decomposition, Assumption-Free Baselines & Stratum-Separated Outliers (`exp6`–`exp10`)**: Does Lag-2 word dependency vanish under exact conditional permutation given the intervening word? What minimal features drive the `98.5%` Leave-One-Quire-Out (`LOQO`) Currier A/B separation? Do generative gains hold **without** human-defined morphological slot lists, and which folios stand out when prose, composite pages, diagram labels, and circular symbol wheels are strictly separated?

---

## Quick Start & Automated Verification

Only Python 3.10+ with `numpy` and `scipy` is required (`3.4 MB` of data bundled in `data/`, zero network calls or hardcoded paths):

```bash
pip install -r requirements.txt

# Run automated integrity & invariant unit tests (< 2s)
python3 -m unittest discover -s tests -v

# Fast structural reproduction (exp3–exp10 from scratch, ~45s)
python3 reproduce_all.py --fast-structural-only

# Full 10-experiment reproduction including blind cipher solvers (~9–10 min)
python3 reproduce_all.py
```

---

## Epistemic Status & Methodological Limitations

> [!IMPORTANT]
> - **Pre-peer-review empirical archive**: The Zenodo DOI (`10.5281/zenodo.24582518`) archives a deterministic software and data snapshot; it is not journal peer review, and **no natural-language decipherment of MS 408 is claimed**.
> - **Cipher scope**: Negative results in `exp1`–`exp2` falsify only the specific cipher/script classes and solvers tested (Naibbe verbose substitution, 3-slot tonal syllabaries, and 3-slot scribal stem-inflection contractions), not arbitrary polyalphabetic systems or unattested languages.
> - **Exploratory vs. confirmatory inference**: Because MS 408 is a finite, widely studied codex, candidate contrasts can carry exploratory awareness. We mitigate selection bias via exhaustive minimal-pair extraction (`342` `-r/-l` and `288` `ch-/sh-` pairs), 280-way Bonferroni correction (`exp3`), zero-human-feature-selection Nested CV (`exp7`), and a **50% / 50% chronological codex split-half discovery-to-confirmation audit** (`Quires 1–12` $\to$ blind `Quires 13–20`, `exp9`).

---

## Summary of Main Empirical Findings

### 1. Partial Keyless Recovery Benchmark on Greshko's (2025) Official Naibbe Cipher (`src/exp1_official_naibbe_cryptanalysis.py`)

Greshko (2025) showed that encrypting spaceless Latin or Italian via a 6-table unigram/bigram substitution system (*Naibbe cipher*, with `3%` space deletion) reproduces key statistical properties of Voynichese. Without reading `naibbe_tables.csv` in the solver (verified by AST inspection in `tests/test_integrity_and_invariants.py`), our unsupervised bipartite segmenter + role-separated spectral Hellinger + 4-gram ICM solver achieves **partial lexical recovery**—producing fragmentary but recognizable Latin/Italian words and `1.6–2.0` bits/char held-out log-likelihood gains over random—whereas MS 408 remains indistinguishable from word-shuffled noise:

| Target Stream (Unseen Test Slice) | Held-Out 4-Gram LL (bits/char) | $\ge 5$-Char Attested Word Coverage | Unique $\ge 5$-Char Words | Sample Blind Output (Partial Lexical Recovery) |
| :--- | :---: | :---: | :---: | :--- |
| **Greshko Official Pliny Book XVI (`nathist_output_ciphertext_respaced.txt`)** | **`-3.627`** | **`21.8%`** *(out-of-domain Celsus med. lex.)* | **`65`** | `ea cui et ramosae at robori carnosa ero mora sua...` |
| **Greshko Official Tables on Dante *Inferno* (`3%` space-deleted)** | **`-3.197`** | **`33.9%`** | **`104`** | `...in cui usa a[v]ari[z]ia il suo soperchio e io...` |
| **Negative Control: Word-Shuffled Voynich $\to$ Latin** | `-5.164` | `1.3%` | `5` | Noise baseline |
| **Voynich MS 408 (Full / Recipes-S / Herbal-A) $\to$ Latin** | **`-5.204` to `-5.270`** | **`0.5% – 0.8%`** | **`2 – 3`** | Indistinguishable from shuffled null |
| **Voynich MS 408 (Full Corpus) $\to$ Old Italian** | **`-4.934`** | **`0.8%`** | **`3`** | Indistinguishable from shuffled null |

### 2. Non-Alphabetic Syllable & Medieval Contraction Controls (`src/exp2_syllable_and_contraction_test.py`)

- **3-Slot Tonal Syllable Benchmark (Mandarin *Bencao*)**: On encrypted unseen *Shennong Bencao Jing* (神農本草經), the keyless 3-slot solver reaches held-out bigram `LL = -5.986` and recovers **`85`** attested medical character bigrams (`身熱煩邪惡氣花主女人漏下赤白...`), whereas Voynich Herbal (`LL = -9.149`, `12` bigrams) and Recipes (`LL = -8.375`, `29` bigrams) match word-shuffled Voynich (`LL = -8.753`, `24` bigrams).
- **Cappelli-Style 15th-Century Latin Contraction Benchmark**: On encrypted unseen Celsus *De Medicina* Book VI (`Initial × Root-Skeleton × Inflection`), the keyless solver reaches `LL = -5.746` and recovers **`65`** attested two-word phrases (`incidit illa quidem nihilo minus eodem deinde...`), whereas Voynich Recipes (`LL = -7.142`, `5` phrases) and Herbal (`LL = -6.934`, `5` phrases) match shuffled null (`LL = -7.207`, `7` phrases).

---

### 3. Folio-Clustered Within-Line & Cross-Word Regularities (`src/exp3_domino_reduplication_and_strokes.py`)

1. **Exact Adjacent Word Reduplication (`w_i == w_{i+1}`) Under Within-Folio Permutation**: Non-circular cross-word `Ending(u) -> Onset(v)` self-valence (estimated strictly on `u != v`) correlates with observed-to-expected repeat ratios against a **500x Within-Folio Shuffled Null** (**Spearman $r = +0.562, p = 3.21\times 10^{-8}$**; e.g., `qokeedy` `18` vs. `6.84` = `2.63x`; `chol` `24` vs. `7.96` = `3.01x`; vs. `aiin`, freq `459`, `0` vs. `7.89` = `0.00x`).
2. **Exhaustive `342`-Pair `-r` vs. `-l` Coda Contrast & 280-Test Bonferroni Scan**: Across all `342` attested `(X+'r', X+'l')` minimal pairs (`n = 201` paired folios), `-r > -l` for next-word `a-` holds on **`115` vs. `7` folios** (mean diff **`+9.65%`**, 95% folio-block bootstrap CI `[+7.99%, +11.37%]`, paired Wilcoxon $p = 6.05\times 10^{-20}$). Across all $\binom{8}{2}\times 10 = 280$ coda-pair $\times$ initial-char combinations, `(-r vs -l) -> d-` ($p_{\text{Bonf}} = 1.3\times 10^{-17}$) and `(-r vs -l) -> a-` ($p_{\text{Bonf}} = 1.7\times 10^{-17}$) rank #1 and #2.
3. **Opposing Single-Stroke Shifts & `c..h` Bench `-y` Closure**: Folio-clustered paired Wilcoxon tests show `k -> t` shifts interior tokens rightward (`193` folios: $\Delta x = +0.0626$, $p = 9.28\times 10^{-13}$), all `288` `('ch'+Y, 'sh'+Y)` minimal pairs shift leftward (`188` folios: $\Delta x = -0.0567$, $p = 7.62\times 10^{-11}$), and `ckh/cth` bench forms increase immediate `-y/-ey` termination by **`+42.86%`** (`190` folios, $p = 6.77\times 10^{-31}$).

### 4. Diagram-Register Contrasts & Negative Controls (`src/exp4_diagram_modes_and_negative_controls.py`)

- **Same-Folio Pharmaceutical `@Lc` vs. `@Lf`**: Across all 12 folios containing `@Lc` container labels (`n = 36`), `-or/-ar` endings occur at `0.0%` (`0/36`) vs. `14.9%` (`23/154`) on `@Lf` cut-herb labels on the same folios (`9` vs. `0` non-tied folios, two-sided sign test $p = 0.0039$).
- **Spatial Gradients & Negative Botanical Controls**: Balneological `@P` lines (excluding paragraph-initial lines) drop in `qo-` from upper to lower folio halves (`27.1% -> 21.7%`, $p = 4.7\times 10^{-6}$ vs. Recipes $p = 0.31$); Astro/Cosmo `-y` decreases radially (`@Ri` `52.9%` $\to$ `@Ro` `44.4%` $\to$ `@Cc` `34.0%`); all 10 `f67–f68` panels (including the `f68r3` `34.6%` outer-ring exception) are disclosed; and cross-section "same-plant" pairs show no vocabulary convergence above unrelated pairs (`5.07%` vs. `4.79%`, $p = 0.94$).

---

### 5. Transcriber & Alphabet Independence (`src/exp5_transcriber_robustness.py`)

Re-running the exact folio-clustered tests across **four human transcriptions of MS 408 in three distinct alphabets** (EVA, Friedman's FSG where `ch=T, sh=S, ckh=DZ, cth=HZ` are single atomic characters, and Currier's 1970s alphabet) confirms robustness against EVA segmentation conventions:

| Transcription & Alphabet | Folios (`@P`) | Tokens | `(-r vs -l) -> a-` ($p$) | `k -> t` $\Delta x$ ($p$) | `ch -> sh` $\Delta x$ ($p$) | `c..h` Bench `-y` Diff ($p$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`ZL` (Zandbergen-Landini, EVA)** | `206` | `34,826` | **`+9.65%`** ($6.1\times 10^{-20}$) | **`+0.0626`** ($9.3\times 10^{-13}$) | **`-0.0567`** ($7.6\times 10^{-11}$) | **`+42.9%`** ($6.8\times 10^{-31}$) |
| **`IT` (Takeshi Takahashi, EVA)** | `206` | `34,411` | **`+9.48%`** ($1.7\times 10^{-17}$) | **`+0.0649`** ($5.8\times 10^{-14}$) | **`-0.0598`** ($2.0\times 10^{-11}$) | **`+42.6%`** ($2.4\times 10^{-31}$) |
| **`FG` (Friedman / FSG, Native FSG)** | `202` | `33,002` | **`+8.37%`** ($1.3\times 10^{-17}$) | **`+0.0683`** ($8.1\times 10^{-16}$) | **`-0.0545`** ($1.3\times 10^{-9}$) | **`+45.7%`** ($8.8\times 10^{-32}$) |
| **`CD` (Currier-D'Imperio, Currier)** | `131` | `16,088` | **`+5.84%`** ($1.3\times 10^{-9}$) | **`+0.0691`** ($1.9\times 10^{-9}$) | **`-0.0458`** ($2.2\times 10^{-4}$) | **`+40.7%`** ($5.7\times 10^{-20}$) |

---

### 6. Transition Matrix, 2,000-Shuffle Lag Decay & Exact Conditional Markov Test (`exp6` & `exp9`)

- **2,000x Line-Position-Stratified Within-Folio Null (`src/exp6_transition_matrix_memory_and_dialects.py`)**: Preserving exact folio vocabulary and line-initial / line-interior / line-final positions across `2,000` shuffles shows that `96.2%` of inter-word `Ending -> Onset` mutual information is concentrated at **`Lag 1` (`0.1866` excess bits, $z = +236.7$, empirical $p = 0.0005$)**, dropping sharply at **`Lag 2` (`0.0070` bits, $z = +8.3$, $p = 0.0005$)** and **`Lag 3` (`0.0025` bits, $z = +2.7$, $p = 0.0035$)**. Raw final-char $\to$ initial-char excess MI exhibits this same `96.7%–98.4%` drop across all four transcriptions (`ZL` `97.0%`, `IT` `96.7%`, `FG` `97.5%`, `CD` `98.4%`).
- **Exact Conditional Permutation Test (`CPT`) of Lag-2 Dependency (`src/exp9_conditional_markov_and_currier_ab_decomposition.py`)**: Permuting $O_{i+2}$ strictly within identical `(Currier Dialect, O_{i+1}, E_{i+1})` strata (`2,000` permutations, eliminating Miller-Madow marginal sparsity bias) shows that **while `>96%` of word-boundary coupling is adjacent (`Lag 1`), a small but statistically significant `0.0089`-bit residual (`z = +3.02`, empirical $p = 0.0030$) persists at `Lag 2`**, ruling out an idealized memoryless 1st-order boundary chain (consistent with weak sub-folio topic/cadence clustering).
- **Currier A/B & Line-Zone Universality**: `(-r vs -l)` holds independently inside **Currier A** (`110` folios: `-> a-` `+3.50%`, $p = 5.63\times 10^{-6}$; `-> d-` `-13.99%`, $p = 6.72\times 10^{-12}$) and **Currier B** (`82` folios: `-> a-` `+18.09%`, $p = 8.05\times 10^{-14}$; `-> d-` `-5.85%`, $p = 8.50\times 10^{-9}$), and in `Early`, `Mid`, and `Late` line zones.

---

### 7. Agnostic Nested CV, Leave-One-Quire-Out (`LOQO`) & Currier A/B Decomposition (`exp7` & `exp9`)

- **Agnostic 81-Affix Nested LOFO (`exp7`)**: Ranking 81 unlabeled 1–3 char prefixes/suffixes (`+ len>=6`) *strictly inside each $N-1$ training fold* yields **`34 / 34` (`100.0%`, two-sided sign-flip perm $p = 0.0002$)** on `@L vs. @P`, while small-$N$ tasks (`Pharma @Lc vs. @Lf` $N=12$: `10/12 = 83.3%`, exact $4,096$-flip perm $p = 0.1621$; `Balneo Top vs. Bot` $N=19$: `13/19 = 68.4%`, perm $p = 0.3923$) show the expected $p \gg N$ feature-search variance penalty.
- **Section-Quire Confounding vs. Multi-Quire Generalization (`exp7`)**: Plain-word `LOQO` succeeds on multi-quire distinctions (`Currier A vs. B`: **`98.5%`**; `Herbal vs. Celestial`: **`89.2%`** [balanced `81.9%`]; `Herbal vs. Pharma`: **`88.2%`** [balanced `79.7%`]), but collapses from **`95.5%` LOFO to `4.5%` LOQO** on single-quire `Balneological (Quire 13) vs. Recipes (Quire 20)`.
- **What Drives Currier A vs. B Across Unseen Quires? (`exp9`)**:
  - **Feature-Family Ablation (`LOQO` across 14 quires, `196` folios)**: **`Suffixes_Only` achieves `98.5%`** (`14`-quire Jaccard = `0.78`, with `-hor, -ol, -hol, -or, -hdy, -dy, -kar, -edy` selected in `14/14` folds), **`Marginal-Normalized Transition PMI Only` achieves `96.4%`** (`Jaccard = 0.87`, proving A and B also differ in inter-word transition grammar after dividing out unigram frequencies), `Prefixes_Only` achieves `87.2%`, and `Length_And_Position_Only` achieves `77.0%`.
  - **Minimal Feature Sweep & Genre Control**: Even **$K = 1$ feature achieves `95.9%` LOQO** ($K = 3$: `98.5%`; **$K = 5$: `99.5%`, `195/196` folios**). Restricting strictly to **Herbal (`Sec=H`, `n = 127` folios)** yields **`100.0%` (`127/127`) LOQO** accuracy, ruling out botanical-illustration confounding.
- **50% / 50% Codex Split-Half Discovery $\to$ Blind Confirmation (`exp9`)**: Blindly scanning all 280 coda-pair $\times$ initial hypotheses on **Quires 1–12 (`125` `@P` folios)** selects `(-r vs -l) -> d-`, which confirms on **unseen Quires 13–20 (`81` `@P` folios)** at **`-7.05%` ($p = 4.81\times 10^{-12}$)** alongside `(-r vs -l) -> a-` at **`+13.52%` ($p = 2.63\times 10^{-11}$)**.

---

### 8. Assumption-Free Model Baselines, 4-Stratum Separated Outliers & Label Probe (`exp8` & `exp10`)

- **Do Generative Gains Require Human-Defined 3-Slot Lists? (`src/exp10_model_baselines_and_stratum_anomalies.py`)**: On the `2,392` unseen held-out words, an **assumption-free model using pure unsupervised character 3-grams + raw 1-char edge positions + raw last-2 $\to$ first-2 char transitions (`M4_Raw`, zero human slot lists)** reduces cross-entropy from `12.573` (`B1` Char 1-gram) $\to$ `11.165` (`B2` Char 3-gram) $\to$ `11.153` (`B3` Word Bigram) $\to$ `10.988` (`M3_Raw` + Position) $\to$ **`10.823` bits/word (`+0.342` bits/word gain over `B2` and `+0.330` over Word Bigram)**, recovering nearly the full compression of the handcrafted 3-slot model (`10.799` bits/word, `+0.441` gain in `exp8`). In `exp8`, synthetic sampling matches $H_2$ (`2.113` vs. `2.114` bits) and `-r/-l -> a-` (`14.99%/2.29%` vs. `17.08%/2.79%`) closely, while **directionally capturing but under-predicting** boundary peak amplitudes (`line-final -m`: `11.56%` vs. `15.25%`; `Line-1 p/f`: `10.94x` vs. `16.49x`).
- **Strictly Separated 4-Stratum Leave-One-Folio-Out (`LOFO`) Outlier Scan (`exp10`)**: Separating text regimes prevents conflating non-prose diagrams with running prose:
  1. **`1_Pure_Prose_Pages_P` (`n = 162`, Currier-dialect normalized)**: Modest tail deviations (`f27v` `z = +2.43`, `f26r` `+2.29`, `f34r` `+2.15`).
  2. **`2_Composite_Prose_And_Diagram_Pages` (`n = 44`)**: Led by `f49v` (`z = +1.76`), `f11v` (`+1.58`), `f66r` (`+1.37`).
  3. **`3_Diagram_Label_Streams_L` (`n = 38`)**: Isolates **`f49v` (`z = +5.12`, `9.64` bits/char)** and **`f66r` (`z = +2.72`, `6.63` bits/char)**—pinpointing their vertical marginal columns of isolated single glyphs as structurally distinct from ordinary object labels.
  4. **`4_Circular_Ring_And_Symbol_Streams_RC` (`n = 27`)**: Even when compared *exclusively against the 26 other circular `@R/@C` ring diagrams*, **`f57v`** (four-ring repeating character sequence wheel) stands at **`z = +4.81` (`7.18` bits/char vs. `3.46–3.82` on standard astro rings)**—serving as a clean non-prose sanity check.
- **Cross-Folio Diagram Label Probe (`10C`)**: `@Lf` plant-part labels share exact words across different folios at only **`0.59%`** (vs. **`0.64%`** across unrelated `@Lf` vs. `@Ln` nymph labels), showing no recurring cross-folio botanical-part vocabulary.

---

## References & Attribution

1. **Greshko, M. A.** (2025). The Naibbe cipher: a substitution cipher that encrypts Latin and Italian as Voynich Manuscript-like ciphertext. *Cryptologia*. https://doi.org/10.1080/01611194.2025.2566408 (See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)).
2. **Zandbergen, R., & Landini, G.** (2025). Voynich MS IVTFF Transliteration Archive (`ZL3b-n.txt`, Takahashi `IT2a-n.txt`, First Study Group / Friedman / Reeds `FG2a-n.txt`, Currier & D'Imperio `CD2a-n.txt`). https://www.voynich.nu/transcr.html
3. **Currier, P.** (1976). New research on the Voynich manuscript: Proceedings of a seminar.
4. **Tiltman, J. H.** (1967). The Voynich Manuscript: "The Most Mysterious Manuscript in the World". *NSA Technical Journal*.
5. **Smith, E. M., & Ponzi, M.** (2020). Glyph combinations across word breaks in the Voynich manuscript. *Cryptologia*.
6. **Bowern, C., & Lindemann, L.** (2021). The Linguistics of the Voynich Manuscript. *Annual Review of Linguistics*, 7, 285–308.

---

## Citation

```bibtex
@software{isaoooo_2026_24582518,
  author       = {isaoooo},
  title        = {{Partial Keyless Recovery of the Naibbe Cipher and Within-Folio Structural Regularities in the Voynich Manuscript (MS 408)}},
  year         = 2026,
  publisher    = {Zenodo},
  version      = {1.3.0},
  doi          = {10.5281/zenodo.24582518},
  url          = {https://doi.org/10.5281/zenodo.24582518}
}
```
