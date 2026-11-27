# Partial Keyless Recovery of the Naibbe Cipher and Within-Folio Structural Regularities in the Voynich Manuscript (MS 408)

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24582518.svg)](https://doi.org/10.5281/zenodo.24582518)
[![CI](https://github.com/isaoooo/voynich-cryptanalysis-and-structure/actions/workflows/ci.yml/badge.svg)](https://github.com/isaoooo/voynich-cryptanalysis-and-structure/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Reproducible](https://img.shields.io/badge/Reproducible-12%20Experiments%20%2B%20Tests-brightgreen.svg)](reproduce_all.py)

This repository provides a self-contained, reproducible empirical test suite (`python3 reproduce_all.py`) and automated integrity/Markov-calibration tests (`python3 -m unittest discover -s tests -v`) investigating twelve concrete questions on Yale Beinecke MS 408 (the Voynich Manuscript):

1. **Discriminative Keyless Recovery Benchmarks (`exp1`–`exp2`)**: To what extent can verbose homophonic bigram/unigram substitution ciphers—specifically **Michael A. Greshko's (2025, *Cryptologia*) official Naibbe cipher**—as well as **3-slot tonal syllable scripts** and **Cappelli-style 15th-century Latin contractions** be partially recovered *keyless* (without cipher tables), and does MS 408 separate from a word-shuffled null under those same solvers?
2. **Folio-Clustered Structural Regularities & Multi-Transcriber Robustness (`exp3`–`exp5`)**: Building on positional and inter-word observations by Tiltman (1967), Currier (1976), Smith & Ponzi (2020), and Bowern & Lindemann (2021), how consistent are adjacent word reduplication, minimal-pair coda contrasts (`-r` vs. `-l`), single-stroke positional shifts, and diagram-register differences under folio-level clustering, 280-hypothesis Bonferroni correction, and **four independent transcriptions spanning 50 years and three alphabets** (EVA, Friedman/FSG, Currier)?
3. **Scribe-Hand De-Confounding (`LOHO`), Markov-1 Surrogate Audit, Open-Word-Vocabulary (`OOV`) Prediction & Regime-Specific Models (`exp6`–`exp12`)**: Can Currier A/B separation be reduced to paleographic scribe attribution (`$H=1..5`) or single-suffix (`-edy`) frequency? Does a constructive per-folio 1st-order Markov surrogate explain the pooled `Lag 2` residual? Do positional/domino gains hold on **unseen `OOV` words** over an open word vocabulary (without test-vocab peeking or human morpheme lists), and how do prose-only, label-only, and ring-only models compare in cross-entropy and perplexity?

---

## Quick Start & Automated Verification

Only Python 3.10+ with `numpy` and `scipy` is required (`3.4 MB` of data bundled in `data/`, zero network calls or hardcoded paths; exact tested versions recorded in [requirements-lock.txt](requirements-lock.txt)):

```bash
pip install -r requirements.txt   # or: pip install -r requirements-lock.txt

# Run automated integrity & sequential Markov calibration unit tests (< 1s)
python3 -m unittest discover -s tests -v

# Structural reproduction (exp3–exp12 from scratch, ~2–4 min depending on CPU)
python3 reproduce_all.py --fast-structural-only

# Full 12-experiment reproduction including blind cipher solvers (~10–14 min)
python3 reproduce_all.py
```

---

## Epistemic Status & Methodological Limitations

> [!IMPORTANT]
> - **Pre-peer-review empirical archive**: The Zenodo DOI (`10.5281/zenodo.24582518`) archives a deterministic software and data snapshot; it is not journal peer review, and **neither natural-language decipherment nor proof that Voynichese encodes a natural language is claimed**.
> - **Cipher scope**: Negative results in `exp1`–`exp2` falsify only the specific cipher/script classes and solvers tested (Naibbe verbose substitution, 3-slot tonal syllabaries, and 3-slot scribal stem-inflection contractions), not arbitrary polyalphabetic systems or unattested languages.
> - **Single-codex & paleographic caveats**: Because MS 408 is a single finite codex, split-half tests within MS 408 (`exp9`) mitigate researcher feature selection but cannot substitute for replication on an independent manuscript. Likewise, `$H` scribe labels in `ZL3b-n.txt` reflect scholarly paleographic attributions (Currier / D'Imperio; cf. Davis 2020) rather than ground-truth authorship, and `Hand 3`'s Currier-A sample is small (`n = 2` folios: `f58r, f58v`).

---

## Summary of Main Empirical Findings

### 1. Partial Keyless Recovery Benchmark on Greshko's (2025) Official Naibbe Cipher (`src/exp1_official_naibbe_cryptanalysis.py`)

Without reading `naibbe_tables.csv` in the solver (verified by AST inspection in `tests/test_integrity_and_invariants.py`), our unsupervised bipartite segmenter + role-separated spectral Hellinger + 4-gram ICM solver achieves **partial lexical recovery** on official Naibbe ciphertexts—producing fragmentary but recognizable Latin/Italian words and `1.6–2.0` bits/char held-out log-likelihood gains over random—whereas MS 408 remains indistinguishable from word-shuffled noise:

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

### 3. Folio-Clustered Within-Line & Cross-Word Regularities (`exp3`) & Diagram Contrasts (`exp4`)

- **Adjacent Word Reduplication (`w_i == w_{i+1}`)**: Non-circular cross-word `Ending(u) -> Onset(v)` self-valence (`u != v`) correlates with observed-to-expected repeat ratios against a **500x Within-Folio Shuffled Null** (**Spearman $r = +0.562, p = 3.21\times 10^{-8}$**; `qokeedy` `2.63x`, `chol` `3.01x` vs. `aiin` `0/7.89 = 0.00x`).
- **Exhaustive `342`-Pair `-r` vs. `-l` Coda Contrast & 280-Test Bonferroni Scan**: Across all `342` attested `(X+'r', X+'l')` minimal pairs (`n = 201` paired folios), `-r > -l` for next-word `a-` holds on **`115` vs. `7` folios** (mean diff **`+9.65%`**, 95% folio-block bootstrap CI `[+7.99%, +11.37%]`, paired Wilcoxon $p = 6.05\times 10^{-20}$). Across all $280$ coda-pair $\times$ initial hypotheses, `(-r vs -l) -> d-` ($p_{\text{Bonf}} = 1.3\times 10^{-17}$) and `(-r vs -l) -> a-` ($p_{\text{Bonf}} = 1.7\times 10^{-17}$) rank #1 and #2; blinded 50/50 split-half discovery on `Quires 1–12` (`125` folios) confirms on `Quires 13–20` (`81` folios) at `-7.05%` ($p = 4.81\times 10^{-12}$) and `+13.52%` ($p = 2.63\times 10^{-11}$, `exp9`).
- **Opposing Single-Stroke Shifts, `c..h` Bench Closure & Diagram Contrasts**: Folio-clustered Wilcoxon tests confirm `k -> t` rightward shift (`+0.0626`, $p = 9.28\times 10^{-13}$), exhaustive `288`-pair `ch -> sh` leftward shift (`-0.0567`, $p = 7.62\times 10^{-11}$), `ckh/cth` immediate `-y/-ey` closure (`+42.86%`, $p = 6.77\times 10^{-31}$), same-folio Pharmaceutical `@Lc` vs. `@Lf` `-or/-ar` avoidance (`0.0%` vs. `14.9%`, `9` vs. `0` non-tied folios, $p = 0.0039$), and negative cross-folio botanical label/plant overlap (`exp4`, `exp10`).

---

### 4. Transcriber & Alphabet Independence (`src/exp5_transcriber_robustness.py` & `exp11`)

Replicating across **four human transcriptions of MS 408 in three distinct alphabets** (EVA, Friedman's FSG where `ch=T, sh=S, ckh=DZ, cth=HZ` are atomic symbols, and Currier's 1970s alphabet) confirms that neither the positional/coda regularities nor Currier A/B `LOQO` separation are EVA segmentation artifacts:

| Transcription & Alphabet | Folios (`@P`) | `(-r vs -l) -> a-` ($p$) | `k -> t` $\Delta x$ ($p$) | `ch -> sh` $\Delta x$ ($p$) | Bench `-y` Diff ($p$) | Currier A/B `LOQO` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`ZL` (Zandbergen, EVA)** | `206` | **`+9.65%`** ($6.1\times 10^{-20}$) | **`+0.0626`** ($9.3\times 10^{-13}$) | **`-0.0567`** ($7.6\times 10^{-11}$) | **`+42.9%`** ($6.8\times 10^{-31}$) | **`98.5%`** |
| **`IT` (Takahashi, EVA)** | `206` | **`+9.48%`** ($1.7\times 10^{-17}$) | **`+0.0649`** ($5.8\times 10^{-14}$) | **`-0.0598`** ($2.0\times 10^{-11}$) | **`+42.6%`** ($2.4\times 10^{-31}$) | **`99.0%`** |
| **`FG` (Friedman, FSG)** | `202` | **`+8.37%`** ($1.3\times 10^{-17}$) | **`+0.0683`** ($8.1\times 10^{-16}$) | **`-0.0545`** ($1.3\times 10^{-9}$) | **`+45.7%`** ($8.8\times 10^{-32}$) | **`96.4%`** |
| **`CD` (Currier, Currier)** | `131` | **`+5.84%`** ($1.3\times 10^{-9}$) | **`+0.0691`** ($1.9\times 10^{-9}$) | **`-0.0458`** ($2.2\times 10^{-4}$) | **`+40.7%`** ($5.7\times 10^{-20}$) | **`94.7%`** |

---

### 5. Resolving Word-Boundary Memory Order via Within-Folio CPT & Markov-1 Surrogates (`exp6`, `exp9` & `exp12`)

- **96.2% Single-Step Drop (`exp6`)**: Under `2,000` line-position-stratified within-folio shuffles, `Ending -> Onset` excess MI drops from **`0.1866` bits at `Lag 1`** ($z = +236.7$) to **`0.0070` bits at `Lag 2`** ($z = +8.3$) and **`0.0025` bits at `Lag 3`** (`96.7%–98.4%` drop across all four transcriptions in `exp9`).
- **Why Pooled Dialect CMI Showed `+0.0089` Bits — Constructive Markov-1 Surrogate & Within-Folio Resolution (`src/exp12_block_markov_oov_and_stratum_models.py`)**:
  - Conditioning on `(Currier Dialect, O_{i+1}, E_{i+1})` *pooled across folios* (`exp9`) left a small `+0.0089`-bit residual ($p = 0.0030$), concentrated in multi-genre Currier B (`+0.0106` bits, $p = 0.0020$ vs. Currier A `+0.0065` bits, $p = 0.1366$).
  - However, conditioning on **the folio itself `(folio, O_{i+1}, E_{i+1})`** reduces the Lag-2 excess CMI to **`+0.00013` bits ($p = 0.4870$, 95% Folio-Block Bootstrap CI `[-0.00459, +0.00516]` bits)** (`+0.00392` bits, $p = 0.1206$ given `(folio, O_{i+1})`).
  - **Constructive Markov-1 Surrogate Check**: Generating a synthetic manuscript strictly from each folio's 1st-order boundary chain $E_t \to O_{t+1} \to E_{t+1}$ (zero 2nd-order memory by construction) **reproduces the exact pooled residual (`+0.01253` bits, $p = 0.0020$) while collapsing within folios (`+0.00199` bits, $p = 0.2275$)**. Thus, strong 2nd-order within-line Markov syntax is unsupported; folio-to-folio vocabulary/style heterogeneity accounts for the pooled Lag-2 residual.

---

### 6. Nested CV, Quire Confounding & `@P`-Aligned Scribe-Hand Audit (`exp7`, `exp9` & `exp11`)

- **Agnostic Nested LOFO & Quire Confounding (`exp7`)**: Selecting Top-8 from 81 unlabeled affixes strictly inside each $N-1$ fold achieves **`34 / 34` (`100.0%`, two-sided perm $p = 0.0002$)** on `@L vs. @P` (vs. small-$N$ $p \gg N$ attenuation on `Pharma @Lc vs. @Lf` `83.3%`, perm $p = 0.1621$, and `Balneo Top vs. Bot` `68.4%`, perm $p = 0.3923$). Under `LOQO`, multi-quire tasks generalize (`Currier A/B` `98.5%`, `Herbal/Celestial` `89.2%`), whereas single-quire `Balneo vs. Recipes` collapses from `95.5%` LOFO to **`4.5%` LOQO**.
- **Currier A/B Feature Decomposition & `@P`-Aligned Scribe-Hand Audit (`exp9` & `src/exp11_scribe_hand_confounding_and_ab_robustness.py`)**:
  1. **Leave-One-Hand-Out (`LOHO`) & `@P`-Aligned `Hand 3` Comparison**: Under Currier/D'Imperio `$H` attributions (`@P` tokens uniformly across all metrics), training **exclusively on `Hand 1` (`112 A`) + `Hand 2` (`46 B`)** classifies **unseen `Hand 5` at `7/7` (`100.0%`)** and **unseen `Hand 3` at `29/30` (`96.7%`: `2/2` on `f58r, f58v` [`A`] and `27/28` on `Hand 3`'s `B` folios)**. Within `$H=3, $I=S` (`@P` tokens only), `-edy` is **`0.53%` on `f58r` and `1.07%` on `f58v`** vs. **median `14.05%` (IQR `[11.98%, 16.59%]`, min–max `[7.52%, 29.01%]` across all `22` Quire-20 `Hand 3` `B` folios—zero range overlap)**. Because `Hand 3`'s `A` sample is only `n = 2` folios and `$H` is a paleographic hypothesis, this does not prove distinct languages, but provides strong evidence against reducing A/B solely to personal scribal habit (whereas classifying `Hand 2` vs. `Hand 3` *within* Currier B reaches `31.1%` overall LOQO and `75.0%` [`15/20`] within Herbal-B).
  2. **Progressive Word-Deletion Audit**: Deleting all `@P` words containing `edy` (`88.3%` LOQO), `dy` or `qo` (`86.2%` LOQO), or `dy/qo/ol/or` (`83.2%` LOQO) shows Currier A/B is broader than `-edy` alone (`Marginal-Normalized Transition PMI Only` = `96.4%` LOQO in `exp9`), though on `f58r/f58v` specifically, removing `-dy` words shifts classification (`0/2`) toward `Hand 3`'s B background.

---

### 7. Open-Word-Vocabulary (`OOV`) String Models & Dedicated Regime Models (`exp8`, `exp10` & `exp12`)

- **Open-Word-Vocabulary Character Autoregression (`12B`)**: Evaluating exact character-step distributions over the training character inventory (`+ <UNK_CHAR>` and `$`, zero held-out word-type peeking and zero human-defined morpheme slot lists) on the `2,392` held-out tokens reduces loss from **`11.200` (`Open_Char3g`) $\to$ `10.983` (`+ Line Zone`) $\to$ `10.805` bits/word (`+ Raw 2-Char Domino`, `+0.394` bits/word gain)**:
  - **Seen `In-Vocabulary` tokens (`n = 2,060`, `86.1%`)**: `9.752 -> 9.299` bits/word (**`+0.453` bits/word gain**).
  - **Unseen `OOV` tokens with known 3-char affixes (`n = 326`, `13.6%`)**: `20.113 -> 20.000` bits/word (**`+0.113` bits/word gain**).
  - **Unseen `OOV` tokens with novel 3-char structure (`n = 6`, `0.3%`)**: `23.829 -> 28.455` bits/word (sample too small for standalone inference).
- **3 × 3 Cross-Regime Matrix (`bits/symbol` & `Perplexity`) & Dedicated Regime Outliers (`12C`)**: Deriving character inventories strictly from active training folds (`+ <UNK_CHAR>`), dedicated Prose (`@P`), Label (`@L`), and Ring (`@R/@C`) character 3-gram models each achieve minimum cross-entropy and perplexity ($2^H$) on their own regime:
  - **Tested on Prose (`@P`)**: **`1.977` bits/sym (`PPL = 3.94`)** on `@P`-model vs. `2.394` (`5.26`) on `@L` and `2.219` (`4.65`) on `@R/@C`.
  - **Tested on Labels (`@L`)**: **`2.370` bits/sym (`PPL = 5.17`)** on `@L`-model vs. `2.575` (`5.96`) on `@P` and `2.515` (`5.72`) on `@R/@C`.
  - **Tested on Rings (`@R/@C`)**: **`2.155` bits/sym (`PPL = 4.45`)** on `@R/@C`-model vs. `2.253` (`4.77`) on `@P` and `2.328` (`5.02`) on `@L`.
  - Judged strictly by **their own regime-specific models**, **`f57v`** remains the top ring outlier (`z = +4.21` under the Ring-only model), and **`f49v` (`z = +4.45`)** and **`f66r` (`z = +2.81`)** remain the top label-stream outliers (isolating their vertical marginal single-glyph columns).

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
  version      = {1.4.1},
  doi          = {10.5281/zenodo.24582518},
  url          = {https://doi.org/10.5281/zenodo.24582518}
}
```
