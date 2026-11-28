# Partial Keyless Recovery of the Naibbe Cipher and Within-Folio Structural Regularities in the Voynich Manuscript (MS 408)

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24582518.svg)](https://doi.org/10.5281/zenodo.24582518)
[![CI](https://github.com/isaoooo/voynich-cryptanalysis-and-structure/actions/workflows/ci.yml/badge.svg)](https://github.com/isaoooo/voynich-cryptanalysis-and-structure/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Reproducible](https://img.shields.io/badge/Reproducible-34%20Experiments%20%2B%209%20Figures%20%2B%20CLI%20Bench-brightgreen.svg)](reproduce_all.py)

This repository provides a self-contained, reproducible empirical test suite (`python3 reproduce_all.py`), standalone 9-gate benchmark CLI (`python3 voynich_bench.py`), cross-suite FDR/Holm-Bonferroni & SHA-256 data-integrity audit (`data/SHA256SUMS.txt`), and automated integrity/Markov-calibration tests (`python3 -m unittest discover -s tests -v`) investigating thirty-four concrete questions on Yale Beinecke MS 408 (the Voynich Manuscript):

1. **Discriminative Keyless Recovery Benchmarks (`exp1`–`exp2`)**: Partial keyless lexical recovery on **Michael A. Greshko's (2025, *Cryptologia*) official Naibbe cipher**, **3-slot tonal syllable scripts**, and **Cappelli-style 15th-century Latin contractions** vs. shuffled-null equivalence on MS 408.
2. **Folio-Clustered Regularities, Multi-Transcriber Robustness & Dual-Scale Line Boundaries (`exp3`–`exp6`, `exp13`, `exp17`)**: Within-folio word reduplication, exhaustive `342`-pair `-r` vs. `-l` contrasts, opposing single-stroke shifts across **four independent transcriptions (EVA, FSG, Currier)**, **complete reset of orthographic `Ending -> Onset` coupling at mid-paragraph line wraps (`exp13`)**, and **survival of cross-line 1-edit stem/lexical priming (`exp17`)**.
3. **Scribe-Hand (`Davis 2020`), Conjoint Bifolio Codicology, Lacunae & Within-Folio Markov Order (`exp7`–`exp12`, `exp14`, `exp20`)**: Agnostic Nested LOFO/LOQO CV, Leave-One-Scribe-Out (`LOSO`), **conjoint parchment bifolio (`$Q, $B`) similarity**, **within-quire leaf-lag flatness & physical lacunae (`exp20`)**, unsupervised A/B bimodality, constructive Markov-1 surrogates, and open-word-vocabulary `OOV` evaluation.
4. **Key-Table Outlier Diagnostics & 6-Axis Comparative Structural Fingerprinting (`exp15`–`exp16`)**: Character-inventory richness/periodicity/acrostic tests on `f57v`, `f49v`, and `f66r`; controlled decomposition of `@L` vs. `@P` perplexity; and unified 6-axis fingerprinting against natural languages, **15th-century Italian diplomatic nomenclator+null ciphers**, **abjad+transposition**, **Rugg-style Cardan grilles**, and **line-resetting domino FSTs**.
5. **High-Order Supra-Line Structure, Multi-Scale Constructive Sufficiency & Blind Topic Networks (`exp17`–`exp22`)**: Intra-folio **paragraph coherence**, fixed-100-word-block **lexical burstiness**, **length-controlled boundary & 1-edit neighborhood anatomy of `4,773` hapax legomena**, **9-gate constructive multi-scale & channel-capacity sufficiency (`~94.5%` residual lexical freedom)**, **paragraph-initial `p/f` gallows allomorph stripping**, and **blind text-only recovery of illustration sections within Currier A and B**.
6. **Canonical Allomorph Peeling, 2-Stage De-Allomorphing Cryptanalysis, Lexical Bridges & Ring Anatomy (`exp23`–`exp26` + `voynich_bench.py`)**: Unsupervised **commutation stem peeling (`4,876` core stems)**, a **blind 2-stage de-allomorphing 4-gram ICM solver** (recovering **`19.0%`** on stateful-armored Pliny Naibbe where 1-stage collapses to `1.0%`, vs. noise on MS 408), **cross-section bridges & archival botanical twin audits**, **circular ring (`@R/@C`) start-spoke resets**, and a standalone **9-Gate Benchmark CLI (`voynich_bench.py`)**.
7. **Scribe-Level Micro-Rule Decomposition, Codebook Co-Occurrence Topology & Cross-Suite FDR Audit (`exp27`–`exp28` + `audit_fdr_and_checksums.py`)**: Davis (2020) **5-scribe (`S1–S5`) universality vs. amplitude heterogeneity**, **density-matched PPMI co-occurrence topology** (falsifying our own `exp21A` 9/9 toy automaton on clique over-clustering `5.25x` vs. MS 408 `0.92x` and separating MS 408 from the 7,500-word Latin codebook on spectral rank `0.063` vs. `0.144`, confirmed at matched `16,497w` length), and a **cross-suite BH-FDR / Holm-Bonferroni audit (`26/26` positive claims survive BH-FDR < 0.05; `23/26` Holm < 0.05)** with bundled `data/SHA256SUMS.txt`.
8. **15th-Century Scribal Ergonomics, Manual Self-Citation, Deep Root Paradigms & Currier A↔B Grammar (`exp29`–`exp34`)**: Direct 10-gate confrontation of **Timm & Schinner-style manual self-citation** (`8/10`), **Line-1-controlled within-folio gradients**, **discrete `L-1` right-margin closing (`-m`: `1.73% -> 16.98%`)**, **domino-controlled suffix rhyme**, **Herbal-B Scribe 2 vs. Scribe 3 shared-section Vorlage (`cos = 0.751`)**, **deep root-by-suffix paradigm selectivity (`2,668` selective roots, `U = 0.526`, ruling out free combinatorial tables)**, **vertical directly-above visual priming**, and **unsupervised Currier A↔B contextual grammar alignment (`z = +14.81`)**.

---

## Quick Start & Automated Verification

Only Python 3.10+ with `numpy` and `scipy` is required (`3.4 MB` of data bundled in `data/`, zero network calls or hardcoded paths; exact tested versions recorded in [requirements-lock.txt](requirements-lock.txt)):

```bash
pip install -r requirements.txt   # or: pip install -r requirements-lock.txt

# Run automated integrity & sequential Markov calibration unit tests (< 1s)
python3 -m unittest discover -s tests -v

# Evaluate any external candidate plaintext/ciphertext/generator on the 9-Gate & 6-Axis Benchmark (< 3s)
python3 voynich_bench.py --demo
# or: python3 voynich_bench.py --input candidate.txt --name MyHypothesis --json-out report.json

# Regenerate publication vector figures from results/*.json (< 0.1s, stdlib only)
python3 src/generate_figures.py

# Structural reproduction (exp3–exp23, exp25–exp34 + FDR/SHA-256 audit + figures from scratch, ~6–9 min depending on CPU)
python3 reproduce_all.py --fast-structural-only

# Full 34-experiment reproduction including all blind 1-stage & 2-stage cipher solvers (~18–25 min)
python3 reproduce_all.py
```

---

## Epistemic Status & Methodological Limitations

> [!IMPORTANT]
> - **Pre-peer-review empirical archive**: The Zenodo DOI (`10.5281/zenodo.24582518`) archives a deterministic software and data snapshot; it is not journal peer review, and **neither natural-language decipherment nor proof that Voynichese encodes (or does not encode) a natural language is claimed**.
> - **Cipher & generator scope**: Negative results in `exp1`–`exp2` and comparative distances in `exp16` apply strictly to the specific cipher parameterizations, solvers, and toy generative models tested (e.g., `Gen_LineReset_Domino_FST` demonstrates *mechanistic sufficiency* for reproducing the 6-axis summary profile, not identification of an actual historical device).
> - **Single-codex & paleographic caveats**: Because MS 408 is a single finite codex, split-half tests within MS 408 (`exp9`) mitigate researcher feature selection but cannot substitute for an independent manuscript. Paleographic `$H` labels reflect scholarly attributions (Currier 1976; Davis 2020) rather than ground-truth authorship, and `Scribe 3`'s Currier-A sample comprises `n = 2` folios (`f58r, f58v`).

---

## Summary of Main Empirical Findings

### 1. Partial Keyless Recovery & Non-Alphabetic Controls (`exp1`–`exp2`)

- **Greshko's (2025) Official Naibbe Cipher (`src/exp1_official_naibbe_cryptanalysis.py`)**: Without reading `naibbe_tables.csv` in the solver, our unsupervised bipartite segmenter + role-separated spectral Hellinger + 4-gram ICM solver achieves **partial lexical recovery** on official Pliny Latin (`4gLL = -3.627`, **`21.8%`** out-of-domain Celsus $\ge 5$-char word coverage, `65` words: `ea cui et ramosae at robori carnosa...`) and Dante Italian (`4gLL = -3.197`, **`33.9%`**, `104` words: `...in cui usa a[v]ari[z]ia il suo soperchio e io...`), whereas MS 408 (`-5.204` to `-5.270`, **`0.5%–0.8%`**, `2–3` words) matches word-shuffled noise (`-5.164`, `1.3%`, `5` words).
- **3-Slot Tonal Syllabary & Cappelli Contraction Controls (`src/exp2_syllable_and_contraction_test.py`)**: Keyless 3-slot solvers recover **`85`** attested medical character bigrams on unseen *Shennong Bencao Jing* (`LL = -5.986` vs. Voynich `12–29`, shuffled `24`) and **`65`** two-word phrases on Cappelli-contracted Celsus Book VI (`LL = -5.746` vs. Voynich `5`, shuffled `7`).

---

### 2. Folio-Clustered Regularities, Multi-Transcriber Independence & The Mid-Paragraph Line-Break Reset (`exp3`–`exp6`, `exp13`)

- **Within-Line Regularities Across 4 Independent Transcriptions (`exp3`, `exp5`)**:
  - **Valence-Driven Word Reduplication**: Non-circular `Ending(u) -> Onset(v)` self-compatibility (`u != v`) predicts exact adjacent word repeats against a 500x Within-Folio Shuffled Null (**Spearman $r = +0.562, p = 3.21\times 10^{-8}$**; `qokeedy` `2.63x`, `chol` `3.01x` vs. `aiin` `0/7.89 = 0.00x`).
  - **Multi-Transcriber Replication**: Exhaustive minimal-pair `(-r vs -l) -> a-` (`+9.65%`, `115` vs. `7` folios, paired folio-clustered Wilcoxon $p = 6.1\times 10^{-20}$; 280-test Bonferroni #1/#2 alongside `-> d-`), `k -> t` rightward shift (`+0.0626`), exhaustive `288`-pair `ch -> sh` leftward shift (`-0.0567`), and `ckh/cth` immediate `-y/-ey` closure (`+42.9%`) replicate across Zandbergen (`ZL`), Takahashi (`IT`), Friedman/FSG (`FG`), and Currier (`CD`) ($p < 10^{-3}$ to $10^{-31}$).
- **Complete Reset of Cross-Word Coupling at Mid-Paragraph Line Breaks (`src/exp13_line_break_reset_and_layout_constraints.py`)**:
  - Testing consecutive lines **strictly inside continuous `@P` paragraphs** (`last word of line k -> first word of line k+1`, excluding paragraph breaks) reveals that MS 408's cross-word domino coupling **vanishes completely at line wraps**, unlike wrapped natural languages:

| Transition Boundary Condition | Pairs $N$ | `Ending -> Onset` Excess MI | Sample-Matched Retention | Exhaustive `(-r vs -l) -> a-` Diff ($p$) |
| :--- | :---: | :---: | :---: | :---: |
| **MS 408 Within-Line Adjacent (`w_{k,i} -> w_{k,i+1}`)** | `30,645` | **`+0.1857` bits** *(matched-$N$: `+0.1700`b)* | `100.0%` | **`+15.39%`** (`18.29% vs 2.90%`, $p = 3.0\times 10^{-126}$) |
| **MS 408 Across Mid-Line Plant Gap (`<->`, slot-stratified)** | `724` | **`+0.0411` bits** ($z = +2.78, p = 0.0080$; skip-1: `-0.0008`b, $p = 0.507$) | `24.2%` | `+1.18%` (`2.38% vs 1.20%`, $p = 1.0$) |
| **MS 408 Mid-Paragraph Right-Margin Line Wrap** | `3,374` | **`-0.0001` bits** ($z = -0.03, p = 0.489$) | **`-0.1%` (`~0%`)** | **`+0.47%`** (`0.47% vs 0.00%`, $p = 0.399$; `-> d-` `-0.25%`, $p = 1.0$) |
| **Control: Celsus Latin / Dante Italian (mechanical 9w wrap\*)** | `2,590` | `+0.0500` / `+0.0259` bits ($p = 0.002$) | **`131.5%` / `65.1%`** | Continuous across line wraps |

  *\*Methodological note on external wrap controls*: The Latin and Italian comparison streams use mechanical 9-word line breaks rather than physical medieval manuscript lineation; crucially, MS 408's line-break reset does not rely on external controls, as it is established internally by comparing within-line (`+0.1857`b) vs. mid-paragraph line-wrap (`-0.0001`b) transitions on the exact same folios.

![Figure 1 — Mid-Paragraph Line-Break Reset](figures/fig1_exp13_line_break_reset.svg)

  - **Bias-Free Illustration Intrusion (`<->`) & Gallows Step-Function (`13B`–`13C`)**: Avoiding token-count stratification (which induces mechanical `width / nt` bias), comparing illustration-interrupted `<->` lines vs. unsplit lines on the **same folio** (`n = 42` folios, excluding paragraph-start/end lines) shows **zero word-length shift** (`+0.033` chars, Wilcoxon $p = 0.708$; pre-`<->` words `-0.253` chars, $p = 0.293$), while **words immediately following `<->` exhibit a `+10.89%` jump in line-initial `d-` ($p = 0.0096$, `39` folios)**—indicating scribes partly treat post-drawing resumption as a fresh segment start while still carrying weak immediate 1-step domino state (`+0.0411`b vs. skip-1 `-0.0008`b). Paragraph `p/f` gallows acts as a discrete **Line-1 step function** (`Line 1`: **`24.68%`** $\to$ `Line 2`: **`1.15%`** $\to$ `Line 3`: `0.93%` $\to$ `Line 4`: `1.17%` $\to$ `Line 5+`: `1.67%`).

---

### 3. Within-Folio Markov Order, Codicology (`Davis 2020` & Conjoint Bifolios) & A/B Bimodality (`exp7`–`exp12`, `exp14`)

- **Constructive Resolution of `Lag 2` Memory (`exp6`, `exp9`, `exp12`)**: `Ending -> Onset` excess MI drops by `96.2%` from `Lag 1` (`0.1866`b) to `Lag 2` (`0.0070`b). While pooling triples across Currier B leaves a `+0.0089`-bit CMI residual ($p = 0.0030$), conditioning on **the folio itself `(folio, O_{i+1}, E_{i+1})`** reduces `Lag 2` excess CMI to **`+0.00013` bits ($p = 0.4870$, 95% Folio-Block Bootstrap CI `[-0.00459, +0.00516]`)**, and a synthetic **1st-order per-folio boundary-Markov surrogate corpus** (zero 2nd-order memory by construction) reproduces both the pooled residual (`+0.0125`b, $p = 0.0020$) and its within-folio collapse (`+0.0020`b, $p = 0.2275$).
- **Scribe-Hand `LOSO` (`exp11`, `exp14`)**: Under Davis's (2020) 5-scribe attribution (`@P` tokens uniformly), holding out individual scribes yields **`93.5%` (`43/46`) on Scribe 2**, **`96.7%` (`29/30`) on Scribe 3** (`2/2` on Currier-A `f58r/f58v` [`-edy = 0.53%, 1.07%`] vs. `27/28` on Scribe 3's B folios [Quire-20 `-edy` median `14.05%`, min–max `7.52%–29.01%`, zero overlap]), and **`100.0%` (`7/7`) on Scribe 5** (also `100%` under Currier's `CD` `$H=5`), whereas holding out all `112` folios of **Scribe 1** leaves only `n = 2` starred-prose Currier-A training folios (`f58r/v`), dropping recall on Scribe 1's Herbal-A folios to `11.6%` (`13/112`). Deleting all `dy/qo/ol/or` words still leaves `83.2%` `LOQO` A/B separation.
- **Conjoint Parchment Bifolio (`$Q, $B`) Sheet Similarity & Unsupervised Bimodality (`src/exp14_davis_scribes_bifolios_and_ab_continuity.py`)**:
  - **100% Bifolio Dialect Concordance**: Across all **`47 / 47`** multi-leaf folded parchment bifolia (`$Q, $B`), conjoint leaves share the exact same Currier dialect (`0` mixed-dialect sheets, even in alternating-scribe Herbal Quires 4–7).
  - **Sheet-Before-Gathering Signal (Including Strict Same-Scribe & Leaf-Block Permutation Controls)**: Within the **same quire and same Currier dialect**, **non-adjacent conjoint bifolio partners** sharing the same physical skin (`f1` & `f8`, mean cosine **`0.5004`**, $n = 144$) are significantly closer than **adjacent reading-order pages on different sheets** (`f1v` & `f2r`, **`0.3552`**, $n = 202$, Mann-Whitney $p = 2.30\times 10^{-8}$, **5,000x within-quire leaf-block permutation $p = 0.0002$**) and distant unpaired sheets (`0.3639`, $n = 662$, $p = 1.09\times 10^{-8}$, leaf-perm $p = 0.0002$). Restricting further to **identical scribe (`$H_1 = $H_2`) + same quire + same dialect** preserves the effect unchanged (**`0.4981` vs. `0.3550`**, Mann-Whitney $p = 5.94\times 10^{-8}$, **5,000x leaf-block permutation $p = 0.0002$**). Furthermore, the most divergent same-dialect conjoint pairs correspond to documented codicological anomalies: `f87r–f90r1` (`cos = 0.0035`, Quire-15 outer wrapper pairing single-plant Herbal `f87r` with two-row Pharmaceutical-layout foldout `f90r1`) and `f51–f54r` / `f26r–f31v` (folios with archival Currier A/B & Hand attribution disagreements recorded in `ZL3b-n.txt`).
  - **Discrete Unsupervised Bimodality**: Unsupervised `PC1` strongly favors a 2-component over a 1-component Gaussian model (**$\Delta\text{BIC} = +83.5$, Ashman's $D = 4.32 > 2.0$**, **`96.4%`** unsupervised agreement with Currier A/B), while isolating `8` intermediate folios—including Scribe 5's `f57r` ($P(B) = 0.389$) and `f66v`.

![Figure 2 — Conjoint Parchment Bifolio Similarity](figures/fig2_exp14_conjoint_bifolio_similarity.svg)

---

### 4. Open-Word-Vocabulary `OOV` Models, Key-Table Outlier Diagnostics & 6-Axis Fingerprinting (`exp12`, `exp15`–`exp16`)

- **Open-Word-Vocabulary `OOV` & Dedicated Regime Models (`exp12`)**: Over the training character inventory (`+ <UNK>` and `$`, zero held-out word peeking and zero human slot lists), adding line-zone + raw 2-char domino reduces held-out loss from `11.200 -> 10.805` bits/word (`+0.394`b/w overall: **`+0.453`b/w on Seen words** and **`+0.113`b/w on `326` unseen `OOV` words with known 3-char affixes**). Dedicated `@P` (`1.977`b/sym, `PPL=3.94`), `@L` (`2.370`b/sym, `PPL=5.17`), and `@R/@C` (`2.155`b/sym, `PPL=4.45`) models each win on their own regime.
- **Key-Table / Inventory Diagnostics & `@L` Perplexity Decomposition (`src/exp15_key_table_and_label_asymmetry_tests.py`)**:
  - Compared against `2,000` length-matched contiguous `@P` subsamples, **`f57v`** (`@R/@C` 4-ring wheel: `21` glyph types vs. `17.6` null, $p = 0.0045$; $H_1 = 4.005$b vs. `3.751`b, $p = 0.0005$; `61.9%` 1-char tokens; `24.4%` exact repeat at `lag = 13`) and **`f66r`** (`@L` column: `19` types vs. `16.1`, $p = 0.0095$; $H_1 = 3.955$b, $p = 0.0005$) exhibit **significantly elevated character-inventory coverage/evenness**, whereas **`f49v`** (`100%` 1-char column) draws from a **restricted 9-symbol subset** ($H_1 = 2.904$b, `30.0%` repeat at `lag = 10`). Neither `f49v` (`1/20`, $p = 0.66$) nor `f66r` (`1/32`, $p = 0.98$) aligns acrostically with adjacent `@P` line initials.
  - Downsampling `@P` prose to the exact folio/token budget of `@L` shows that **`73.6%` (`+0.298` of `+0.405` bits/sym)** of the `@L` vs. `@P` cross-entropy gap reflects **intrinsic morphological diversity of diagram labels**, vs. `20.2%` (`+0.082`b/sym) from `f49v/f66r` marginal columns and only `6.2%` (`+0.025`b/sym) from smaller training sample size.
- **Unified 6-Axis Structural Fingerprint Mapping (`src/exp16_structural_fingerprint_and_cipher_generators.py`)**:
  - *Scope & non-circularity guardrail*: All 9 streams are evaluated identically (`Line-Wrap Retention` measures raw 2-char edges globally across consecutive lines [`0.07`], whereas `exp13A` isolates within-folio mid-paragraph wraps [`-0.001`]). In the table below, **external linguistic, historical cipher, and Rugg-grille candidates** are separated from **`Gen_LineReset_Domino_FST`**, which is a synthetic sufficiency check built directly from MS 408's observed properties (its proximity [`0.96`] confirms *mechanistic sufficiency*, **not** historical identification; the empirical discriminations are that uncoupled Rugg Cardan grilles fail word self-reduplication [`Redup r = 0.00`] and 15th-century nomenclator/abjad ciphers preserve cross-line coupling [`0.81–1.38`]):

| Category | Stream / Generative Mechanism | Dist to MS 408 | Char $H_2$ (bits) | `Lag 1` Edge MI | Line-Wrap Retention | Self-Valence Redup $r$ | `OOV` Pos+Dom Gain |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Target Manuscript** | **`Voynich_MS408_Real` (`@P`)** | **`0.00`** | **`2.15`** | **`0.1193`** | **`0.07`** | **`+0.41`** | **`+0.241`** |
| **External Candidate** | **`Natural_Chinese_Pinyin_Bencao`** | `2.94` | `2.10` | `0.0503` | `0.69` | `0.00` | `+0.014` |
| **External Candidate** | **`Gen_Rugg_Cardan_Grille_Table`** *(uncoupled grille)* | `3.40` | `1.81` | `0.1318` | `0.00` | **`0.00`** | `+0.191` |
| **External Candidate** | **`Latin_Plus_Scribal_Dittography`** | `3.78` | `3.33` | `0.0384` | `1.03` | `+0.34` | `-0.117` |
| **External Candidate** | **`Natural_OldItalian_Dante` / `Natural_Latin_Celsus`** | `4.13` / `4.20` | `3.14` / `3.30` | `0.0399` / `0.0378` | `0.77` / `1.19` | `-0.28` / `+0.13` | `-0.069` / `-0.156` |
| **External Candidate** | **`Cipher_Abjad_Plus_Transposition`** | `4.53` | `3.26` | `0.0203` | `0.81` | `-0.26` | `-0.131` |
| **External Candidate** | **`Cipher_15c_Nomenclator_Plus_Nulls`** | `5.17` | `3.21` | `0.0220` | `1.38` | `-0.16` | `-0.263` |
| **Synthetic Sufficiency Check\*** | **`Gen_LineReset_Domino_FST`** *(built from axes; non-historical)* | **`0.96`** | `2.00` | `0.1548` | `0.01` | `+0.45` | `+0.245` |

![Figure 3 — 6-Axis Structural Fingerprint Map](figures/fig3_exp16_structural_fingerprint_pca.svg)

---

### 5. High-Order Lexical, Paragraph, Hapax & Leaf-Order Structure Beyond Local FSTs (`exp17`–`exp20`)

While `Gen_LineReset_Domino_FST` suffices to match MS 408's local 6-axis summary profile (`exp16`), testing higher-order lexical and codicological structure reveals four properties that **memoryless line-resetting FSTs and uncoupled Cardan grilles fail to reproduce**:

- **Dual-Scale Line Boundary Separation — Stem Priming Survives Line Wraps (`src/exp17_cross_line_stem_and_lexical_priming.py`)**:
  - Holding folio vocabulary, folio burstiness, and paragraph-initial `Line 1` fixed via **2,000x within-folio interior line-order permutations** (`n = 200,503` cross-line word pairs), adjacent paragraph lines (`Line k -> Line k+1`) exhibit highly significant local persistence of **exact word repeats** (`0.984%` vs. `0.844%` null, **`z = +6.36, p = 0.0005`**), **1-edit Levenshtein variants (`d = 1`, e.g. `qokedy/qokeedy`)** (`2.359%` vs. `1.996%`, **`z = +10.79, p = 0.0005`**; also elevated directly across slot-matched wrap pairs `w_{k,last} -> w_{k+1,0}`, `1.10%` vs. `0.74%`, `z = +2.67, p = 0.0050`), and **shared 4-char stems** (`3.908%` vs. `3.390%`, **`z = +10.95, p = 0.0005`**), decaying smoothly across `Lag 0 -> Lag 1 -> Lag 2 -> Lag 3 -> Lag 4+` within the same folio (whereas `Gen_LineReset_Domino_FST` scores `z = +0.06, -0.52, -1.39`). Thus, **surface orthographic `Ending -> Onset` coupling resets at every right margin (`exp13A`), whereas lexical/morphological stem selection carries across consecutive lines**.
- **Intra-Folio Paragraph Coherence & Fixed-Block Lexical Burstiness (`src/exp18_paragraph_coherence_and_burstiness.py`)**:
  - **Within-Folio Paragraph Clustering (`18A`)**: Across `155` multi-paragraph folios (`667` paragraphs), permuting words strictly within `(folio, is_line1, START/MID/END)` slots confirms significant within-paragraph clustering for both all words (`0.874%` same-paragraph vs. `0.618%` cross-paragraph on the same folio; slot-null `0.806%`, **`z = +7.05, p = 0.0005`**) and medium/rare words (`2 <= F <= 40`: `1.37x`, **`z = +4.02, p = 0.0010`**; note that in Quire 20's short starred paragraphs, high-frequency words cluster strongly [`z = +5.25`], while `2 <= F <= 40` rare words show a non-significant `1.29x` ratio [`z = +0.42, p = 0.342`]).
  - **Natural-Language-Grade Document Burstiness (`18B`–`18C`)**: Sliced into exact `100`-word blocks (`zero` block-length variance), MS 408 exhibits strong Katz / Church–Gale burstiness—not only globally (`Fano = 1.100, z = +40.7`, conditional repeat boost `2.64x`), but **strictly inside Currier A (`Fano = 1.161, z = +22.2, boost = 1.68x`)**, **Currier B (`Fano = 1.085, z = +23.6, boost = 1.91x`)**, and **single-scribe Quire 20 (`Scribe 3`: `Fano = 1.090, z = +12.7, boost = 1.44x, p = 0.001`)**—matching Celsus Latin (`1.151`) and Dante Italian (`1.060`), whereas **`Gen_LineReset_Domino_FST` (`0.996, z = -0.60, boost = 0.98x`) and `Gen_Rugg_Cardan_Grille_Table` (`0.958, z = -3.09`) remain Poisson-flat (`~1.00`)**. Dispersion ranking (`18C`, reported both across all frequencies and restricted to medium-frequency `12 <= F <= 80` words to avoid high-frequency register overdispersion) separates **folio-localized / register-sensitive words** (`ytedy, qokeody, otchy, kar` in B; `qoty, otaiin, dchy, chaiin` in A) from **evenly dispersed structural words** (`lkar, qopchedy, otol, qotain` in B; `okol, ckhy, odaiin` in A).
- **Anatomy & Domino Compliance of `4,773` Hapax Legomena (`src/exp19_hapax_legomena_anatomy.py`)**:
  - **Length-Controlled Physical Boundary Concentration (`19A`)**: Compared against unsplit line-interior tokens (`10.55%` hapaxes; exact `len = 5`: `5.38%`), hapax rates jump sharply at **Paragraph-Start `Line 1, w_0`** (**`47.86%`**, within-folio diff `+34.12%`, Wilcoxon $p = 4.9\times 10^{-23}$; exact `len = 5`: **`28.23%`**), **Line-Final `w_last`** (**`22.62%`**, `+11.35%`, $p = 2.3\times 10^{-23}$; exact `len = 5`: **`16.75%`** despite *shorter* mean length `4.71` chars), and **Pre-Illustration `<->` Gaps** (**`19.18%`**, `+10.14%`, $p = 9.8\times 10^{-5}$; exact `len = 5`: **`17.97%`**), while returning to baseline immediately after `<->` (`12.43%`, $p = 0.294$).
  - **Productive Variant Neighborhood & Grammar Obedience (`19B`–`19C`)**: Hapax words obey the exact same cross-word domino rules both as left triggers (`+0.1202`b, `-r vs -l -> a-` `+8.24%`, $p = 5.0\times 10^{-7}$) and right targets (`+0.1209`b, `+14.40%`, $p = 1.3\times 10^{-16}$), and **`46.3%`** of `len >= 4` hapaxes sit within **1 Levenshtein edit (`d = 1`) of a core frequent word (`freq >= 5`)**—far above length-matched Celsus Latin (`11.7%`), Dante Italian (`17.6%`), and an MS 408 Character-3-Gram null (`31.9%`).
- **Lacunae Discontinuities, Centered Leaf-Lag Flatness & Absence of Page-Order Drift (`src/exp20_lacunae_jumps_and_sequential_drift.py`)**:
  - Removing gathering-size Simpson's paradox via within-quire centering (`n = 829` non-conjoint pairs), **Same-Leaf (`recto/verso`: `+0.1774`)** and **Conjoint Same-Bifolio (`$B_1 = $B_2`: `+0.1651`)** pairs tower above a **completely flat non-conjoint leaf-distance curve** (`Lag 1 = +0.0044`, `Lag 2 = -0.0063`, `Lag 3 = -0.0361`, `Lag 4+ = +0.0133`; centered Spearman **`r = +0.043, p = 0.212`**). Strikingly, across Quire 20's missing innermost sheet (`f109–f110`), flanking pages **`f108v` and `f111r`** achieve **`cos = 0.9067`** (vs. Quire-20 intact cross-sheet neighbors `0.5126`) precisely because removing `B=7` brought the two conjoint halves of **physical bifolio `B=6`** face to face! Across homogeneous single-scribe runs (`Herbal-A Scribe 1`, `Balneo Q13 Scribe 2`, `Recipes Q20 Scribe 3`), monotonic leaf-order PC1 drift is null (`p = 0.172, 0.827, 0.889`).

![Figure 4 — High-Order Structure Beyond Local FSTs](figures/fig4_exp17_20_high_order_structure.svg)

---

### 6. Constructive Multi-Scale Sufficiency, Channel Capacity & Blind Topic Networks (`exp21`–`exp22`)

- **9-Gate Joint Sufficiency & Residual Channel Capacity (`src/exp21_minimal_multiscale_generator_and_capacity.py`)**:
  - **Constructive Multi-Scale Scorecard (`21A`)**: Evaluating all 9 empirical gates simultaneously (`Char H2`, `Within-Line Domino MI`, `Line-Wrap Reset`, `Self-Valence Reduplication`, `OOV Pos+Domino Gain`, `Cross-Line Lev-1 Priming`, `100w Block Burstiness`, `Para-Start Hapax Spike`, and `Conjoint Bifolio Gap`), sequential Latin (`1/9`), uncoupled Rugg Cardan grilles (`3/9`), and memoryless line-resetting domino FSTs (`5/9`) fail multiple supra-line gates, whereas a minimal **3-scale hierarchical sheet-line automaton** (`bifolio Dirichlet stem mixture + 1-line stem cache + per-line resetting surface domino + boundary p/f & -m allomorphs`) passes **`9 / 9` gates**, and a **100%-lossless stateful line-resetting allomorphic cipher over Celsus Latin** passes **`7 / 9` gates** (missing only `Char H2 = 2.53` vs. `2.45` cap and `Self-Redup r = 0.00` due to unrepeated Classical Latin words; *both models serve strictly as sufficiency/capacity probes, not historical identifications*).
  - **Residual Lexical Freedom & Keyless 4-Gram Opacity (`21B`)**: Correcting plug-in conditional entropy for finite cell size via 200x cell-size-matched permutations shows that all discovered surface constraints (`Currier Dialect + Layout Slot + Previous Word's Ending Class`) consume only **`0.559` bits/word** of MS 408's `10.194` bits/word unconditional word entropy, leaving **`9.636` bits/word (`94.5%`; held-out OOV cross-entropy `96.5%`) of unconstrained lexical choice per token**. Consistently, our stateful allomorphic Latin probe (7,500-word codebook) achieves **`100.0%` exact word recovery with the key** while reducing `exp1`'s blind keyless 4-gram ICM solver to **`0.60%` coverage (`4gLL = -5.242`; `~0.2%–0.6%` across CPU BLAS float implementations, matching MS 408's `0.5%–0.8%`)**.
- **Paragraph-Initial Calligraphic Allomorphs & Blind Text-Only Section Recovery (`src/exp22_header_anatomy_and_topic_networks.py`)**:
  - **Adjudicating `Line 1, w_0` Hapaxes (`22A`)**: `53.6%` (`188 / 351`) of `len >= 4` paragraph-initial hapaxes begin with `p/f` gallows, and stripping/normalizing that leading `p/f` immediately collapses **`44.7%` into attested non-initial Voynich words** (`30.3%` into `>= 5x` core words, e.g., `fochor -> chor [208x]`, `fshor -> shor [95x]`, `pocheody -> cheody [82x]`, `pochaiin/pchaiin -> chaiin [48x]`, vs. `4.3%` shuffled-tail null — **`10.5x` enrichment**). Controlling strictly for generic 1-character truncation at identical token lengths (`mean len = 7.41`), pure 1-char stripping collapses **`35.1%` of `p/f`** and **`41.2%` of `t/k`** paragraph-initial hapaxes into attested `>= 2x` stems—roughly **double** both ordinary non-gallows paragraph-initial hapaxes (**`15.9%`**, Fisher $p = 0.018$) and exact length-matched interior hapaxes (**`18.6%`**, Fisher $p = 4.5\times 10^{-4}$). Conversely, stripped `w_0` stems show **no significant specific echo inside their own paragraph's body** above other paragraphs on the same folio (`29.10%` vs. `28.01%`, 2,000x within-folio header permutation **`p = 0.170`**; weak `+2.46%` on generic 4-char substrings, `p = 0.012`) and **no coupling to same-folio `@L` diagram labels** (`17.6%` vs. `15.1%`, **`p = 0.420`**)—establishing that `w_0` hapaxes act primarily as calligraphic paragraph-opening initials (*litterae notabiliores*) rather than topical paragraph titles.
  - **Blind Text-Only Section & Sub-Topic Discovery (`22B`)**: Spectral k-means over medium-frequency `@P` TF-IDF vectors (**zero `$I, $L, $Q, $H` metadata**) blindly recovers paleographic illustration sections across the full codex (`n = 201`, `k = 5`: **`NMI = 0.415` vs. `0.032` null, `p = 0.0005`, `ARI = 0.187`, `73.1%` purity**), **strictly within Currier B** (`n = 82`, `k = 4`: **`NMI = 0.588` vs. `0.045` null, `p = 0.0005`, `ARI = 0.510`, `82.9%` purity**, cleanly isolating Balneological `19/20`, Starred Recipes `18/23`, and two Herbal-B modules), and **strictly within Currier A** (`n = 114`, `k = 2`: **`NMI = 0.377` vs. `0.027` null, `p = 0.0005`, `ARI = 0.403`, `83.3%` purity**, grouping `16/16` Pharmaceutical folios via `qokeey, cheol, qokeol, sheol, okeol`).

![Figure 5 — Multi-Scale Sufficiency, Channel Capacity & Topic Networks](figures/fig5_exp21_22_constructive_and_topics.svg)

---

### 7. Canonical Stem Peeling, 2-Stage De-Allomorphing Cryptanalysis, Bridges & Circular Rings (`exp23`–`exp26`)

- **Unsupervised Allomorph Peeling — "Canonicalized MS 408" (`src/exp23_canonical_stem_peeling_and_reanalysis.py`)**:
  - Without hardcoded affix lists, peeling empirically enriched boundary markers (`L1+L2`: paragraph-initial `p/f` + line-final/pre-gap `-m`) and Greenberg/Harris commutation prefixes (`L3`: `qo-, ch-, sh-, da-, ok-, ot-`) compresses MS 408's `@P` vocabulary from **`7,015` surface types $\to$ `4,876` core stems (`-30.5%`)**, lowering corpus hapax token density from **`13.71%` $\to$ `10.34%`** (matching Dante Italian `10.87%`, Zipf $\alpha = 1.162, R^2 = 0.967$) while **`4,876` distinct core stems still survive** (ruling out small hidden Rugg tables) and preserving single-scribe Quire-20 burstiness (`Fano = 1.091, z = +11.06`). On Quire-20 Starred Recipes, peeling raises rare-stem (`2 <= F <= 40`) intra-paragraph clustering from `z = +0.39 (p = 0.340)` to a marginal `z = +1.65 (p = 0.0625)` (all-stems `z = +3.42, p = 0.0010`), confirming that Quire-20 topic variation remains predominantly folio/block-scale rather than paragraph-isolated.
- **Two-Stage De-Allomorphing Blind Keyless Solver (`src/exp24_two_stage_deallomorph_keyless_solver.py`)**:
  - Wrapping Greshko's (2025) official Pliny Naibbe ciphertext in MS 408-style **line-resetting domino state prefixes (`qo/da/ok/ch/sh/ot/sa/yk`), paragraph `poa/fob` gallows, and line-final `-m`** collapses `exp1`'s 1-stage blind solver to **`1.0%` coverage (`4gLL = -5.122`)**, whereas our AST-verified **2-stage blind commutation peeler + 4-gram ICM solver** automatically strips `92%+` of the state armor and recovers **`19.0%` Celsus `>= 5`-char lexicon coverage (`+18.0%` gain, `4gLL = -3.801`, `58` words: `...ab i[is] et i[n] quibusdam... arundin[is]...`)**! Applied identically to Real MS 408, coverage remains at shuffled noise (`Full @P`: **`0.5%`**, `Currier A`: **`0.5%`**, `Currier B`: **`2.5%`**, `Italian`: **`0.8%`** vs. shuffled **`1.6%`**; note that `Currier B`'s `2.5%` reflects `8` short/generic accidental matches with `4gLL = -5.076` vs. 2-stage shuffled noise `-5.253` and 1-stage `-5.146`)—extending `exp1`'s falsification to this family of **stateful allomorph-armored Naibbe/homophonic substitution ciphers** (while `ScopeCtrl_7500Word_Codebook_Latin` [`0.5%`] confirms that full word-level codebooks remain outside character-solver reach).
- **Cross-Section Bridges & Archival Botanical Twin Audit (`src/exp25_cross_section_lexical_bridges.py`)**:
  - **Explaining `exp22B` Sub-Modules (`25A`)**: Half (`9 / 18 = 50.0%`) of the `Herbal-A` folios that clustered with `16/16` `Pharmaceutical` folios belong to **Late Herbal Quires 15 & 17 (`f87–f96`)** vs. `1 / 77` (`1.3%`) elsewhere (**Fisher exact $p = 3.75\times 10^{-7}$**), while `Herbal-B`'s 2-module split tracks **Quire (`NMI = 0.462`) and Davis Scribe (`NMI = 0.322`)**.
  - **Botanical Twin Falsification vs. Recipe Stem Bridge (`25B`–`25C`)**: Across all `11` same-dialect visual plant-twin pairs recorded by Petersen, FSG, Landini, and Stolfi in `ZL3b-n.txt` (`# Same plant as f102r2...`), rare peeled-stem overlap is **indistinguishable from unmatched `(Herbal, Pharma)` pairs (`1.68%` vs. `2.00%`, permutation `p = 0.655`)**, whereas within Currier B, **`Herbal-B` shares significantly more rare peeled stems with `Quire 20 Starred Recipes` (`3.08%`) than with `Balneological` (`2.46%`, permutation `p = 0.0020`)**.
- **Circular Ring (`@R/@C`) Spoke Reset & Within-Dialect `@L <-> @P` Control (`src/exp26_diagram_labels_and_zodiac_rings.py`)**:
  - **Spoke Reset on Physical Circles (`26A`)**: Across `123` `@R/@C` astronomical/Zodiac ring lines (`2,050` tokens), adjacent words around the ring exhibit strong `Ending -> Onset` domino coupling (**`+0.1618` bits, `z = +29.59, p = 0.0005`**; matched-`N = 68` within-ring subsample `+0.0988 ± 0.0999`b), whereas **where the circle closes back onto its transcriber-marked starting spoke (`w_{last} -> w_0`, `N = 68`), domino coupling drops to `-0.0965` bits (`p = 0.946`, paired bootstrap 95% CI `[-0.062, +0.376]`b)**—a directional small-sample result consistent with `exp13A` (with the explicit caveat that IVTFF `pos == 0` ring starts reflect paleographic spoke/gap cues and `N = 68` carries wide CI). Adjacent Zodiac calendar medallions (`f70v1..f73v`) also outscore distant medallions (`cos = +0.057` vs. `-0.119`, `p = 0.0185`, BH-FDR `q = 0.025`, Holm `p = 0.185`).
  - **Dialect Confounding in `@L <-> @P` Matching (`26B`)**: While pooling all `31` `@L+@P` folios creates an apparent same-folio `@L`-in-`@P` match (`9.92%` vs. `6.65%`, `p = 0.0015`) driven by Currier A/B separation, **controlling strictly within Currier A (`15` Pharma folios: `5.80%` vs. `5.63%`, `p = 0.437`; peeled stems `p = 0.700`) and within Currier B (`11` folios: `18.54%` vs. `16.00%`, `p = 0.114`) eliminates folio-specific label-to-prose stem matching**.

![Figure 6 — Canonical Stem Peeling, 2-Stage Solver, Bridges & Rings](figures/fig6_exp23_26_canonical_and_bridges.svg)

---

### 8. Scribe-Level Universality, Codebook Co-Occurrence Topology & Cross-Suite FDR Audit (`exp27`–`exp28`)

- **Davis (2020) Five-Scribe (`S1–S5`) Micro-Rule Decomposition (`src/exp27_scribe_level_microrule_decomposition.py`)**:
  - Decomposing MS 408's five core regularities separately across Davis's five paleographic hands separates **manuscript-wide shared protocol/Vorlage invariants** from **scribe-specific parameter amplitudes**:
    - **Shared Architecture**: All **`5 / 5` scribes** independently exhibit significant within-line domino MI (`+0.1095`b to `+0.2663`b, all $p < 0.001$), significant `-r -> a > -l -> a` asymmetry, and significant fixed-block lexical burstiness (`Fano = 1.109–1.403`, $z = +4.93$ to $+21.06$; `100`-word blocks on `S1–S3`, `50`-word blocks on short-prose `S4` [`503w`] and `S5` [`873w`]). All **`4 / 4` main prose scribes (`S1, S2, S3, S5`)** independently exhibit complete mid-paragraph line-break reset (`-0.7%`, `+2.3%`, `-1.6%`, `-29.5%`) and massive `Line 1, w_0` `p/f` enrichment (`39.6%–62.5%` vs. `0.6%–1.0%` interior); all **`3 / 3` large prose scribes (`S1, S2, S3`, >10,000w each)** independently exhibit cross-line `d = 1` stem priming ($z = +4.42, +8.43, +4.95$, $p = 0.001$).
    - **Scribe-Specific Amplitudes**: Between-scribe heterogeneity is nevertheless highly significant for both `p/f` opening rate ($\chi^2 = 42.47, p = 1.33\times 10^{-8}$) and `-r -> a` coupling strength (`S1`: `4.2%`, `S2`: `20.7%`, `S3`: `28.4%`, `S5`: `19.5%`; $\chi^2 = 330.09, p = 3.49\times 10^{-70}$).
- **PPMI Lexical Co-Occurrence Topology Attack on the 7,500-Word Codebook & 9/9 Automaton (`src/exp28_codebook_cooccurrence_topology_attack.py`)**:
  - Constructing strictly density-matched (`5%` edge density over top-`200` core stems, window `±4`) Positive PMI co-occurrence graphs breaks two frontiers left open by `exp21` and `exp24` (confirmed both at full length and at **strictly matched `16,497`-token length** [`28C`]):
    1. **Falsifies our own `exp21A` 9/9 Toy Automaton**: Although `Gen_Hierarchical_Sheet_Line_Automaton` passed all `9/9` local/supra-line gates, its PPMI co-occurrence graph suffers from massive **clique over-clustering (`Clust = 0.440 = 5.25x` shuffled null; `3.31x` at `16,497w`)** due to discrete Dirichlet topic buckets, whereas **MS 408 Peeled Core Stems (`0.129 = 0.92x` null; `1.13x` at `16,497w`)** match Celsus Latin (`0.111 = 1.06x`) and Dante Italian (`0.104 = 1.00x`) with zero clique artifacts.
    2. **Separates MS 408 from the 7,500-Word Latin Codebook**: Even after identical `exp23` peeling, MS 408 Peeled Core Stems exhibit half the **PPMI Effective Spectral Rank** (`0.063` vs. `0.144` for `ScopeCtrl_7500Word_Codebook_Latin`, `0.138` Latin, `0.125` Italian; at matched `16,497w`: `0.090` vs. `0.207` codebook!), negative degree assortativity (`-0.057` vs. `+0.132` codebook), and much stronger cross-line PPMI (`z = +30.37` vs. `+6.63` Latin / `+4.40` Italian)—pointing to lower-dimensional macro-register organization rather than open-domain Latin syntax.
- **Cross-Suite Multiple-Testing Audit & Data Integrity (`src/audit_fdr_and_checksums.py`, `data/SHA256SUMS.txt`)**:
  - Across all `37` primary hypothesis tests (`26` positive claims + `7` explicit null controls + `4` exploratory tests) extracted programmatically from `results/*.json`, **`26 / 26` positive claims survive Benjamini–Hochberg FDR < 0.05** and **`23 / 26` survive strict Holm–Bonferroni < 0.05** (`results/fdr_and_integrity_audit.json`), while `data/SHA256SUMS.txt` pins SHA-256 digests for all `13` bundled corpora and transcriptions (verified automatically in `tests/`).

![Figure 7 — Five-Scribe Decomposition, Gallows Controls & Codebook Topology](figures/fig7_exp27_28_scribes_and_topology.svg)

---

### 9. 15th-Century Scribal Ergonomics, Manual Self-Citation & Workshop Division (`exp29`–`exp31`)

- **Manual Self-Citation (Timm & Schinner 2020 Style) vs. 10-Gate Topology (`src/exp29_self_citation_vs_topology_benchmark.py`)**:
  - Testing whether a 15th-century quill-and-parchment **visual self-citation** process (glancing back 1–3 lines, copying with 0–1 edit, ZERO discrete Dirichlet topic buckets) can overcome `exp28`'s clique-clustering failure: pure Timm & Schinner self-citation avoids clique over-clustering (`1.36x`) yet passes only **`3 / 9` structural gates (`4 / 10` total)**. Adding line-resetting domino selection and `p/f` / `-m` boundary markers raises manual self-citation to **`7 / 9` structural gates AND passes the 10th no-clique topology gate (`1.32x` vs. `5.25x` Dirichlet automaton, `8 / 10` total)**—yet still fails to match MS 408's low PPMI spectral rank (`0.160` vs. `0.063`) and negative assortativity (`+0.059` vs. `-0.057`).
- **Within-Folio Scribal Fatigue, Discrete `L-1` Right-Margin Step & Oral Cadence (`src/exp30_scribal_ergonomics_fatigue_margin_and_rhythm.py`)**:
  - **Within-Folio vs. Within-Paragraph Top-to-Bottom Gradient (`30A`)**: Comparing the **top half vs. bottom half** of long `@P` folios (`>= 120w`, `n = 77` folios, paired Wilcoxon) shows lower bottom-half word entropy (`-0.0603`b, $p = 0.0059$, Holm `p = 0.065`), lower TTR (`-1.92%`, $p = 0.0040$), and shorter words (`-0.116` chars, $p = 0.0006$), whereas matched `250`-word Latin (`p = 0.554`) and Italian (`p = 0.159`) chunks are flat. Crucially, **excluding paragraph `Line 1` (`n = 78` folios `>= 100w`)** cuts the word-length drop to non-significance (`-0.064`c, $p = 0.084$) while a modest folio-level entropy drop persists (`dH1 = -0.0396`b, $p = 0.036$), and **within individual paragraphs (`No-Line1`, `n = 53`)** the gradient is null (`dH1 = +0.060`b, $p = 0.141$)—confirming that part of the raw length drop reflects `Line 1` gallows while a mild folio-scale lexical narrowing remains (interpretive caution: layout/topic shifts can contribute alongside fatigue).
  - **Discrete Right-Margin Closing (`30B`)**: Across `2,662` interior lines (`>= 6` words), token length (`L-4..L-2`: `4.87, 4.78, 4.83` $\to$ `L-1`: **`4.59`**), `-m` ending rate (`1.28%, 1.05%, 1.73%` $\to$ **`16.98%`**, Fisher $p = 2.66\times 10^{-92}$), and hapax rate (`9.20%, 8.90%, 9.13%` $\to$ **`20.47%`**) stay completely flat through `L-2` and jump as a **razor-sharp discrete step strictly on the final word `L-1`**—showing a line-closing convention rather than gradual right-margin compression.
  - **Cadence, Alliteration & Domino-Controlled Suffix Rhyme (`30C`)**: Against within-line word-order shuffles, MS 408 exhibits strong adjacent word-length clustering (`r = +0.163, z = +19.76`), alliteration (`17.33%, z = +3.60`), and **adjacent 2-char suffix rhyme (`14.73%, z = +8.25, p = 0.0025`)**—whereas **`Gen_LineReset_Domino_FST` scores `z = +0.70` (ruling out a pure domino byproduct!)** and Celsus Latin (`z = -4.85`) / Dante Italian (`z = -1.88`) actively avoid adjacent suffix rhyme.
- **Workshop Division (`Herbal-B` Scribe 2 vs. Scribe 3) & Line-by-Line Transitional A/B Scan (`src/exp31_workshop_and_ab_boundary_anatomy.py`)**:
  - **Shared-Section Vorlage Beats Same Scribe (`31A`)**: Inside `Herbal-B`, **Scribe 2 (`20` folios) and Scribe 3 (`6` folios)** share higher Top-250 vocabulary cosine (**`0.751`**) than either scribe shares with their own other sections (`Scribe 2 Herbal-B vs. Balneo = 0.603`; `Scribe 3 Herbal-B vs. Recipes = 0.659`), while their full `8 x 11` domino interaction matrices correlate at **`r = 0.504`** (matching Scribe 3's own split-half reliability `0.400`).
  - **Line-by-Line Anatomy of the 8 Transitional A/B Folios (`31B`)**: Scoring every line of `exp14C`'s `8` intermediate folios with an out-of-folio Currier B vs. A log-likelihood ratio reveals both **within-page top-to-bottom shifts** (`f57r`, Scribe 5: Top `-0.90` [A-like] $\to$ Bottom `+2.27` [B-like], `Lag-1 r = +0.441, p = 0.029`) and **line-by-line stylistic interleaving** (`f88v`: `8` B-like & `9` A-like lines with `11` switches, `r = -0.226, p = 0.790`; `f66v`: `7` switches, `r = -0.553, p = 0.962`; pooled `p = 0.098`).

![Figure 8 — Manual Self-Citation, Scribal Ergonomics & Workshop Anatomy](figures/fig8_exp29_31_ergonomics_and_workshop.svg)

---

### 10. Deep Root×Suffix Paradigms, Vertical Visual Priming & Currier A↔B Grammar Alignment (`exp32`–`exp34`)

- **Deep Root-by-Suffix Paradigm Anatomy (`src/exp32_root_suffix_paradigm_and_productivity.py`)**:
  - Applying an unsupervised Greenberg/Harris suffix commutation splitter on top of `exp23`'s `4,876` peeled core stems compresses MS 408 to **`2,668` final unique roots (`-45.3%`)**—matching Celsus Latin (`3,111`) and Dante Old Italian (`2,701`), and ruling out collapse into a small combinatorial table (`Gen_LineReset_Domino_FST`: `247` roots; `Synth_FreeProduct_Combinatorial`: `200` roots). Over the top-`40` roots × top-`12` suffixes, MS 408 exhibits strong **Root–Suffix Paradigm Selectivity (`Excess MI = 1.804` bits, `U = 0.526, p = 0.001`; `40.6%` fill density, `4.9` suffixes/root)**—far above a free combinatorial table (`U = 0.000`, `100%` fill) and `Domino FST` (`U = 0.347`), sitting between FSTs and richly inflected Dante Italian (`U = 0.684`) / Celsus Latin (`U = 0.746`).
- **Vertical ("Directly Above") Visual Priming vs. Line-Wide Memory (`src/exp33_vertical_visual_priming.py`)**:
  - Restricting strictly to interior tokens (`1 <= pos <= L - 2`, zero boundary confounding) across `2,880` adjacent mid-paragraph line pairs (`44,745` vertically aligned `|dx| <= 0.12` pairs vs. `54,564` distant `|dx| >= 0.35` pairs) and permuting horizontal order `1,000x` inside `Line k+1` shows **null vertical excess for exact repeats (`1.120%` vs. `1.084%` null, `z = +0.96, p = 0.184`)**, a **subtle `+0.13%` vertical boost for `d = 1` variants (`2.731%` vs. `2.603%` null, `z = +2.12, p = 0.014`)**, and marginal 4-char stem alignment (`4.117%` vs. `4.010%`, `p = 0.062`). Thus, `exp17`'s massive cross-line priming (`z = +10.79`) is overwhelmingly **line-wide lexical/topical persistence**, accompanied by a small secondary vertical eye-glance effect.
- **Unsupervised Currier A ↔ B Contextual Grammar Alignment (`src/exp34_unsupervised_currier_ab_context_alignment.py`)**:
  - Embedding words using **ONLY external context** (left-neighbor ending class, right-neighbor onset class, and line zone — zero spelling features!) reveals massive **shared-vocabulary contextual invariance across Currier A and B**: across all `100` words appearing `>= 12x` in both dialects, a word's Currier-A context matches its own Currier-B context at **`Self-Cosine = 0.4296` vs. `0.0081` null (`z = +14.81, p = 0.0005`; blind Top-1 self-retrieval `18.0%` [18x chance], Top-5 `38.0%`, `MRR = 0.298`)**. Between dialect-dominant words, unsupervised alignment discovers `20` mutual nearest-neighbor equivalents mapping Currier-A `-chy/-ty` forms directly onto Currier-B `-edy/-eey` forms in identical slots (`qokchy ↔ yteedy [0.82]`, `kchy ↔ lkeey [0.82]`, `choty ↔ lkeedy [0.76]`, `cheor ↔ chedar [0.74]`).

![Figure 9 — Deep Root×Suffix Paradigms, Vertical Priming & Currier A↔B Alignment](figures/fig9_exp32_34_roots_vertical_and_ab.svg)

---

## References & Attribution

1. **Greshko, M. A.** (2025). The Naibbe cipher: a substitution cipher that encrypts Latin and Italian as Voynich Manuscript-like ciphertext. *Cryptologia*. https://doi.org/10.1080/01611194.2025.2566408 (See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)).
2. **Zandbergen, R., & Landini, G.** (2025). Voynich MS IVTFF Transliteration Archive (`ZL3b-n.txt`, Takahashi `IT2a-n.txt`, First Study Group / Friedman / Reeds `FG2a-n.txt`, Currier & D'Imperio `CD2a-n.txt`). https://www.voynich.nu/transcr.html
3. **Davis, L. F.** (2020). How Many Glyphs and How Many Scribes? Digital Paleography and the Voynich Manuscript. *Manuscript Studies*, 5(1), 164–180.
4. **Currier, P.** (1976). New research on the Voynich manuscript: Proceedings of a seminar.
5. **Tiltman, J. H.** (1967). The Voynich Manuscript: "The Most Mysterious Manuscript in the World". *NSA Technical Journal*.
6. **Smith, E. M., & Ponzi, M.** (2019). Glyph combinations across word breaks in the Voynich manuscript. *Cryptologia*, 43(6), 466–485.
7. **Timm, T., & Schinner, A.** (2020). A possible generating algorithm of the Voynich manuscript. *Cryptologia*, 44(1), 1–19.
8. **Bowern, C., & Lindemann, L.** (2021). The Linguistics of the Voynich Manuscript. *Annual Review of Linguistics*, 7, 285–308.
9. **Layfield, E., & Davis, L. F.** (2026). Singulions and Quire Structure in the Voynich Manuscript. *Digital Medievalist*.

---

## Citation

```bibtex
@software{isaoooo_2026_24582518,
  author       = {isaoooo},
  title        = {{Partial Keyless Recovery of the Naibbe Cipher and Within-Folio Structural Regularities in the Voynich Manuscript (MS 408)}},
  year         = 2026,
  publisher    = {Zenodo},
  version      = {2.1.0},
  doi          = {10.5281/zenodo.24582518},
  url          = {https://doi.org/10.5281/zenodo.24582518}
}
```
