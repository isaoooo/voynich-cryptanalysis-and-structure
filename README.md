# Keyless Cryptanalysis of the Naibbe Cipher and Generative Structural Constraints in the Voynich Manuscript (MS 408)

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24582518.svg)](https://doi.org/10.5281/zenodo.24582518)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Reproducible](https://img.shields.io/badge/Reproducible-1%20Command-brightgreen.svg)](reproduce_all.py)

This repository provides a self-contained, single-command reproducible verification suite (`python3 reproduce_all.py`) addressing eight empirical questions in quantitative Voynich Manuscript (Yale Beinecke MS 408) research:

1. **Keyless Cryptanalysis of Verbose & Non-Alphabetic Encodings (`exp1`–`exp2`)**: Can verbose homophonic bigram/unigram substitution ciphers—specifically **Michael A. Greshko's (2025, *Cryptologia*) official Naibbe cipher**—as well as **monosyllabic tonal 3-slot syllable scripts** and **Cappelli-style 15th-century Latin contractions** be recovered *keyless* without access to cipher tables, and what happens when those validated solvers are applied to MS 408?
2. **Folio-Clustered Structural, Sub-Glyph & Diagram Laws (`exp3`–`exp4`)**: Building upon foundational positional and inter-word observations by Tiltman (1967), Currier (1976), Smith & Ponzi (2020), and Bowern & Lindemann (2021), what governs exact adjacent word reduplication (`qokeedy qokeedy` vs. zero `aiin aiin`), exhaustive minimal-pair coda contrasts (`-r` vs. `-l`), opposing single-stroke shifts, and same-folio diagram-register shifts?
3. **Transcriber Independence, Memory Order, Strict Nested CV / Leave-One-Quire-Out & Anomaly Detection (`exp5`–`exp8`)**: Do these structural laws survive across **four independent historical transcriptions spanning 50 years and three alphabets** (EVA, Friedman/FSG, Currier)? Are inter-word constraints 1st-order local contact rules or multi-word syntax? What survives **zero-handpicked-feature Nested CV** and **Leave-One-Quire-Out (`LOQO`)**, and **which exact folios in MS 408 violate the standard generative rulebook**?

---

## Quick Start (One-Command Full Reproduction)

Only Python 3.9+ with `numpy` and `scipy` is required. All compact reference files (`3.3 MB` total) are included in `data/`, with zero hardcoded paths or external network calls needed:

```bash
pip install -r requirements.txt
python3 reproduce_all.py
```

Running `python3 reproduce_all.py` (~9 minutes on a laptop CPU) executes all eight experiments from scratch and writes machine-readable JSON outputs to `results/`:
- `results/exp1_official_naibbe.json` — Blind unsupervised cryptanalysis of Greshko's official published Naibbe ciphertexts vs. MS 408.
- `results/exp2_syllable_and_contraction.json` — Positive-control keyless recovery of 3-slot Mandarin *Shennong Bencao Jing* & Cappelli-contracted Celsus *De Medicina* vs. MS 408.
- `results/exp3_domino_and_strokes.json` — Within-folio permutation proof of word self-repetition, exhaustive `342`-pair `-r/-l` domino coupling (280-test Bonferroni), single-stroke shifts, and `c..h` bench closure.
- `results/exp4_diagram_and_negatives.json` — Same-folio `@Lc` vs. `@Lf` container constraints, spatial gradients, full 10-panel `f67–f68` disclosure, and negative semantic controls.
- `results/exp5_transcriber_robustness.json` — Multi-transcriber & non-EVA alphabet replication (`ZL`, Takahashi `IT`, Friedman/FSG `FG`, Currier `CD`).
- `results/exp6_transition_memory_dialects.json` — Line-position-stratified within-folio `10 × 10` `Ending -> Onset` matrix, `Lag 1–3` memory decay, and Currier A/B & line-zone invariance.
- `results/exp7_nested_cv_and_quire_generalization.json` — Agnostic 81-affix Nested LOFO with two-sided sign-flip permutation tests & Leave-One-Quire-Out (`LOQO`) page classification.
- `results/exp8_generative_and_anomalies.json` — 3-layer factored generative grammar (held-out cross-entropy & synthetic stream) and manuscript-wide anomaly folio ranking.

---

## Summary of Main Findings

### 1. Blind Unsupervised Cryptanalysis of Greshko's (2025) Official Naibbe Cipher (`src/exp1_official_naibbe_cryptanalysis.py`)

Greshko (2025) demonstrated that encrypting spaceless Latin or Italian via a 6-table card-drawn unigram/bigram substitution system (*Naibbe cipher*, with `3%` random space deletion) replicates many statistical properties of Voynichese. We test whether official Naibbe ciphertexts admit **ciphertext-only (keyless) recovery** when `naibbe_tables.csv` is unknown, via:
1. **Unsupervised Bipartite Productivity & Excess-Frequency Segmentation**: Identifies atomic unigram tokens (`U:`), productive bigram prefixes (`P:`), productive suffixes (`S:`), and merged 2-token compounds directly from raw ciphertext tokens (`naibbe_tables.csv` is never read by the solver).
2. **Role-Separated Spectral Hellinger Clustering + Coupled $S_{19}^3$ 2-Opt + Per-Role KL-Regularized 4-Gram ICM**: Solves the tripartite homophonic assignment without cross-role subspace collapse.

Evaluated on unseen held-out slices using a Latin LM trained **solely on Celsus's *De Medicina*** (zero corpus overlap with Pliny's *Naturalis Historia* Book XVI):

| Target Stream (Unseen Test Slice) | Held-Out 4-Gram LL (bits/char) | $\ge 5$-Char Attested Word Coverage | Unique $\ge 5$-Char Words | Sample Blind Decoded Output |
| :--- | :---: | :---: | :---: | :--- |
| **Greshko Official Pliny Book XVI (`nathist_output_ciphertext_respaced.txt`)** | **`-3.627`** | **`21.8%`** *(Celsus med. lex. only)* | **`65`** | `ea cui et ramosae at robori carnosa ero mora sua...` |
| **Greshko Official Tables on Dante *Inferno* (`3%` space-deleted)** | **`-3.197`** | **`33.9%`** | **`104`** | `...in cui usa a[v]ari[z]ia il suo soperchio e io...` |
| **Negative Control: Word-Shuffled Voynich $\to$ Latin** | `-5.164` | `1.3%` | `5` | Random characters |
| **Voynich MS 408 (Full / Recipes-S / Herbal-A) $\to$ Latin** | **`-5.204` to `-5.270`** | **`0.5% – 0.8%`** | **`2 – 3`** | Indistinguishable from shuffled null |
| **Voynich MS 408 (Full Corpus) $\to$ Old Italian** | **`-4.934`** | **`0.8%`** | **`3`** | Indistinguishable from shuffled null |

### 2. Non-Alphabetic Syllable & Medieval Contraction Controls (`src/exp2_syllable_and_contraction_test.py`)

Using a phonotactic SVD + bigram ICM + Viterbi solver on `3`-slot factored tokens:
- **Monosyllabic Tonal Syllable Script (Mandarin *Bencao*)**: On encrypted unseen *Shennong Bencao Jing* (神農本草經), the keyless solver achieves held-out bigram `LL = -5.986` and recovers **`85`** unique attested medical character bigrams (`身熱煩邪惡氣花主女人漏下赤白...`), whereas blind Voynich Herbal (`LL = -9.149`, `12` bigrams) and Recipes (`LL = -8.375`, `29` bigrams) match word-shuffled Voynich (`LL = -8.753`, `24` bigrams).
- **Cappelli-Style 15th-Century Latin Medical Contraction**: On encrypted unseen Celsus *De Medicina* Book VI (`Initial × Root-Skeleton × Inflection`), the keyless solver achieves held-out bigram `LL = -5.746` and recovers **`65`** unique attested two-word Latin medical phrases (`incidit illa quidem nihilo minus eodem deinde...`), whereas Voynich Recipes (`LL = -7.142`, `5` phrases) and Herbal (`LL = -6.934`, `5` phrases) match shuffled null (`LL = -7.207`, `7` phrases).

> **Scope Note**: Empirical falsification applies strictly to the cipher and script classes tested above (homophonic/verbose unigram-bigram Naibbe substitution, 3-slot tonal syllabaries, and 3-slot scribal stem-inflection contractions). It does not constitute an impossibility proof against arbitrary high-state polyalphabetic mechanisms or unattested languages.

---

### 3. Within-Folio Controlled Structural & Sub-Glyph Laws (`src/exp3_domino_reduplication_and_strokes.py`)

Trained on 216 folios and validated on 10 locked held-out folios (`f19r, f33r, f39r, f50v, f77v, f82r, f88r, f99v, f107r, f111r`) plus manuscript-wide folio-clustered paired Wilcoxon tests:

1. **Exact Adjacent Word Reduplication (`w_i == w_{i+1}`) Under Within-Folio Permutation**:
   - Computing non-circular cross-word `Ending(u) -> Onset(v)` valence strictly on **non-identical** pairs (`u != v`) against a **500-iteration Within-Folio Shuffled Null** shows that immediate word repetition is governed by **self-valence compatibility** (**Spearman $r = +0.562, p = 3.21\times 10^{-8}$**): `qokeedy` repeats at **`2.63x`** (`18` vs. `6.84`) and `chol` at **`3.01x`** (`24` vs. `7.96`), whereas high-frequency `aiin` (freq `459`) repeats **`0` times vs. `7.89` null (`0.00x`)**.
2. **Exhaustive Minimal-Pair `-r` vs. `-l` Domino Contrast (`342` Pairs + 280-Way Bonferroni)**:
   - Across **all `342` attested `(X+'r', X+'l')` minimal pairs** (zero manual selection), `-r > -l` for next-word `a-` holds on **`115` folios vs. `7` folios** (`n = 201` paired folios, mean diff **`+9.65%`**, 95% block-bootstrap CI `[+7.99%, +11.37%]`, paired Wilcoxon **$p = 6.05\times 10^{-20}$**). Across all $\binom{8}{2}\times 10 = 280$ coda-pair $\times$ initial hypotheses under familywise Bonferroni correction, `(-r vs -l) -> d-` ($p_{\text{Bonf}} = 1.3\times 10^{-17}$) and `(-r vs -l) -> a-` (**$p_{\text{Bonf}} = 1.7\times 10^{-17}$**) rank #1 and #2 in MS 408.
3. **Opposing Single-Stroke Polarity Toggles & Bench `-y/-ey` Closure**:
   - Adding the right loop (`k -> t`) shifts interior tokens **rightward** (`193` folios: mean $\Delta x = +0.0626$, $p = 9.28\times 10^{-13}$), whereas across **all `288` `('ch'+Y, 'sh'+Y)` minimal pairs**, adding the top plume (`ch -> sh`) shifts interior tokens **leftward** (`188` folios: mean $\Delta x = -0.0567$, $p = 7.62\times 10^{-11}$). Wrapping `k/t` in a `c..h` bench (`ckh/cth`) boosts immediate `-y/-ey` closure by **`+42.86%`** (`190` folios, $p = 6.77\times 10^{-31}$).

---

### 4. Diagram-Mode Couplings & Negative Semantic Controls (`src/exp4_diagram_modes_and_negative_controls.py`)

- **Same-Folio Pharmaceutical Container (`@Lc`) vs. Cut-Herb (`@Lf`) Contrast**: Across all 12 Pharmaceutical folios with `@Lc` jar labels (`n = 36`), word-final `-or/-ar` is **`0.0%` (`0/36`)** vs. **`14.9%` (`23/154`)** on `@Lf` labels on those exact same 12 folios (folio-level sign test: **`9` vs. `0` folios**, 3 zero ties, two-sided $p = 0.0039$), while length $\ge 6$ rises to `86.1%` vs. `48.7%` (`OR = 6.53x`, $p = 3.0\times 10^{-5}$).
- **Spatial Gradients, `f67–f68` Exception Disclosure & Negative Controls**: Balneological pages show a top-to-bottom drop in `qo-` (`27.1% -> 21.7%`, $p = 4.7\times 10^{-6}$) absent in Recipes (`p = 0.31`); Astro/Cosmo `-y` steps down radially (`@Ri` `52.9%` $\to$ `@Ro` `44.4%` $\to$ `@Cc` `34.0%`, $p = 3.1\times 10^{-6}$); all 10 Quire-9 `f67–f68` panels (including the `f68r3` `34.6%` outer-ring exception) are disclosed in full; and zero multi-character Herbal headers (`0/127`) match Pharmaceutical herb labels, while cross-section "same-plant" pairs show no lexical convergence (`5.07%` vs. `4.79%`, $p = 0.94$).

---

### 5. Multi-Transcriber & Non-EVA Alphabet Robustness Audit (`src/exp5_transcriber_robustness.py`)

To test whether sub-glyph and coda laws are artifacts of Zandbergen-Landini's EVA segmentation (`ch`, `sh`, `ckh`, `cth`), we replicate the exact folio-clustered paired Wilcoxon tests across **four independent human transcriptions spanning 50 years and three distinct alphabets**—including William F. Friedman's First Study Group (`FG2a-n.txt`, where EVA digraphs are single atomic symbols `T, S, DZ, HZ`) and Prescott Currier's 1970s transcription (`CD2a-n.txt`, `S, Z, X, Q`):

| Transcription & Native Alphabet | Folios (`@P`) | Tokens | `(-r vs -l) -> a-` (Wilcoxon $p$) | `k -> t` $\Delta x$ (Wilcoxon $p$) | `ch -> sh` $\Delta x$ (Wilcoxon $p$) | `c..h` Bench `-y` Closure ($p$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`ZL` (Zandbergen-Landini, 2025, EVA)** | `206` | `34,826` | **`+9.65%`** ($6.1\times 10^{-20}$) | **`+0.0626`** ($9.3\times 10^{-13}$) | **`-0.0567`** ($7.6\times 10^{-11}$) | **`+42.9%`** ($6.8\times 10^{-31}$) |
| **`IT` (Takeshi Takahashi, 1999, EVA)** | `206` | `34,411` | **`+9.48%`** ($1.7\times 10^{-17}$) | **`+0.0649`** ($5.8\times 10^{-14}$) | **`-0.0598`** ($2.0\times 10^{-11}$) | **`+42.6%`** ($2.4\times 10^{-31}$) |
| **`FG` (Friedman / FSG, 1970s, FSG)** | `202` | `33,002` | **`+8.37%`** ($1.3\times 10^{-17}$) | **`+0.0683`** ($8.1\times 10^{-16}$) | **`-0.0545`** ($1.3\times 10^{-9}$) | **`+45.7%`** ($8.8\times 10^{-32}$) |
| **`CD` (Currier-D'Imperio, 1970s, Currier)** | `131` | `16,088` | **`+5.84%`** ($1.3\times 10^{-9}$) | **`+0.0691`** ($1.9\times 10^{-9}$) | **`-0.0458`** ($2.2\times 10^{-4}$) | **`+40.7%`** ($5.7\times 10^{-20}$) |

---

### 6. Full Transition Matrix, Memory Order (`Lag 1–3`) & Currier A/B Universality (`src/exp6_transition_matrix_memory_and_dialects.py`)

- **Line-Position-Stratified Within-Folio `10 × 10` Transition Matrix**: Shuffling words strictly within each folio **and** within each line role (`Line-Initial`, `Line-Interior`, `Line-Final`—eliminating boundary artifacts from line-final `-m` and line-start `d-/y-/s-`) reveals sharp complementary channels across the entire lexicon, led by `-r -> a-` (`3.33x`, $z = +34.3$) vs. `-l -> a-` (`0.60x`, $z = -5.8$), `-s -> a-` (`5.58x`, $z = +32.7$), `-edy -> qo-` (`2.13x`, $z = +29.6$), and `-o -> l-` (`5.50x`, $z = +26.6$).
- **1st-Order Local Contact Decay (`Lag 1 -> Lag 2 -> Lag 3`)**: Excess `Ending -> Onset` mutual information above the position-stratified within-folio null drops by **`96.1%` in a single word step**:
  - **`Lag 1` (Adjacent word $w_{i+1}$)**: **`0.2032` bits** ($z = +233.5$)
  - **`Lag 2` (Two words ahead $w_{i+2}$)**: **`0.0079` bits** ($z = +8.3$)
  - **`Lag 3` (Three words ahead $w_{i+3}$)**: **`0.0024` bits** ($z = +2.8$)
  This rapid geometric decay matches a 1st-order local Markov contact mechanism rather than multi-word syntactic agreement.
- **Currier A/B Dialect & Line-Zone Universality**: The `(-r vs -l)` minimal-pair contrast holds independently inside **Currier A** (`110` folios: `-> a-` `+3.50%`, $p = 5.63\times 10^{-6}$; `-> d-` `-13.99%`, $p = 6.72\times 10^{-12}$) and **Currier B** (`82` folios: `-> a-` `+18.09%`, $p = 8.05\times 10^{-14}$; `-> d-` `-5.85%`, $p = 8.50\times 10^{-9}$), and across `Early` (`13.83% vs 2.48%`), `Mid` (`17.53% vs 2.70%`), and `Late` (`26.35% vs 4.00%`) line zones.

---

### 7. Zero-Handpicking Nested CV, Sign-Flip Permutation & Leave-One-Quire-Out (`src/exp7_nested_cv_and_quire_generalization.py`)

- **Strict Agnostic 81-Feature Nested LOFO + Two-Sided Sign-Flip Permutation**: Eliminating researcher feature selection by ranking an unlabeled bank of 81 raw 1–3 char prefixes/suffixes (`+ len>=6`) *strictly inside each $N-1$ training fold* (selecting Top-8) and permuting paired labels across the **entire nested selection + classification pipeline**:
  - **Diagram Labels (`@L`) vs. Paragraphs (`@P`)**: **`34 / 34` (`100.0%`**, two-sided nested sign-flip permutation **$p = 0.0002$**).
  - **Small-$N$ High-Dimensional Variance Disclosure**: On `Pharma @Lc vs. @Lf` ($N = 12$) and `Balneo Upper vs. Lower` ($N = 19$), Nested 81-feature LOFO achieves `10 / 12` (`83.3%`, exact $4,096$-flip perm $p = 0.1611$) and `13 / 19` (`68.4%`, perm $p = 0.3929$), illustrating the expected $p \gg N$ feature-search variance penalty relative to pre-specified 3-feature LOFO (`83.3%`, $p = 0.019$; `78.9%`, $p = 0.0096$).
- **Unknown Page Classification (`Nested LOFO` vs. `Leave-One-Quire-Out LOQO`, Plain Words Only)**: Stripping all locus tags and predicting page dialect/genre from raw affix frequencies separates genuine multi-quire generalization from single-quire confounding:

| Classification Task (Plain Words Only, $\ge 20$w) | Folios | Quires | Majority Baseline | Nested LOFO Acc (Balanced) | **Nested LOQO Acc (Balanced)** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`Currier A` vs. `Currier B` (Multi-Quire)** | `196` | `14` | `58.2%` | **`99.5%`** (`99.6%`) | **`98.5%`** (`98.5%`) |
| **`Herbal (H)` vs. `Celestial (A/C/Z)` (Multi-Quire)** | `158` | `15` | `81.0%` | **`94.3%`** (`88.8%`) | **`89.2%`** (`81.9%`) |
| **`Herbal (H)` vs. `Pharmaceutical (P)` (Multi-Quire)** | `144` | `11` | `88.9%` | **`88.2%`** (`82.4%`) | **`88.2%`** (`79.7%`) |
| **`Balneological (B)` vs. `Recipes (S)` (Single-Quire Each)** | `44` | `3` | `56.8%` | `95.5%` (`96.0%`) | **`4.5%`** (`4.0%` — *quire-confounded*) |
| **`5-Way All Thematic Sections` (`H, ACZ, B, P, S`)** | `218` | `18` | `58.7%` | **`83.0%`** (`82.3%`) | **`62.4%`** (`43.6%`) |

---

### 8. Factored 3-Layer Generative Grammar & Manuscript-Wide Anomaly Scanner (`src/exp8_generative_model_and_anomaly_ranking.py`)

- **Out-of-Sample Generative Compression & Synthetic Reproduction**: Fitted strictly on the 196 non-held-out `@P` folios and evaluated on the 10 locked unseen held-out folios (`2,392` words), progressively adding the **2D line/paragraph positional envelope** and the **cross-word domino transition kernel** reduces held-out cross-entropy from **`11.240` $\to$ `11.026` $\to$ `10.799` bits/word** (**`+0.441` bits/word out-of-sample gain**, saving `1,055` bits across unseen folios). A `15,000`-word synthetic stream sampled from this 3-layer generator reproduces MS 408's character conditional entropy ($H_2 = 2.113$ vs. $2.114$ bits), `-r/-l -> a-` asymmetry (`14.99% / 2.29%` vs. `17.08% / 2.79%`), line-final `-m` (`11.56%` vs. `15.25%`), and paragraph-initial `p/f` enrichment (`10.94x` vs. `16.49x`).
- **Manuscript-Wide Structural Rule-Violation Scanner (`220` Folios)**: Scoring every folio ($\ge 25$ words) against Currier-dialect-normalized morphological, positional, and domino expectations pinpoints the exact pages that deviate from the standard Voynich generator:
  - **#1 Global Morphological Outlier**: **`f57v`** (`MorphZ = +11.69`, `6.845` bits/char)—the unique four-ring repeating single-glyph / key-sequence wheel at the end of Quire 7.
  - **Top Paragraph-Mode Rule-Breaking Folios**: **`f67v2`** (`Composite Z = +2.26`, `PosZ = +4.51`, Cosmological corner-paragraph diagram), **`f49v`** (`Composite Z = +1.42`, Herbal folio featuring a vertical left-margin column of isolated single glyphs), **`f90r1`** (`Composite Z = +1.31`, `DominoZ = +4.10`, short-line foldout), and **`f66r`** (`Composite Z = +1.09`, `Sec=T` folio with a vertical marginal symbol column).

---

## References & Attribution

1. **Greshko, M. A.** (2025). The Naibbe cipher: a substitution cipher that encrypts Latin and Italian as Voynich Manuscript-like ciphertext. *Cryptologia*. https://doi.org/10.1080/01611194.2025.2566408 (Official benchmark files in `data/greshko_naibbe/` used under Modified MIT License; see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)).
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
  title        = {{Keyless Cryptanalysis of the Naibbe Cipher and Generative Structural Constraints in the Voynich Manuscript (MS 408)}},
  year         = 2026,
  publisher    = {Zenodo},
  version      = {v1.2.0},
  doi          = {10.5281/zenodo.24582518},
  url          = {https://doi.org/10.5281/zenodo.24582518}
}
```
