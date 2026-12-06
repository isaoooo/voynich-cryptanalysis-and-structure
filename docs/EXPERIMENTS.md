# Complete Technical Experiment Catalog (`exp1`–`exp253` & `Fig. 1`–`Fig. 70`, `v10.1.0`)

> **Navigation**: For a concise 1-page overview of the repository, core claims, holdout benchmark, and quick-start commands, see **[../README.md](../README.md)**. For the standing external-research leaderboard, see **[../EXTERNAL_ARENA.md](../EXTERNAL_ARENA.md)**; for an interactive browser explorer, see **[index.html](index.html)**; for the plain-Japanese continuation guide (Ch. 23–73), see **[PLAIN_GUIDE_JA.md](PLAIN_GUIDE_JA.md)**; for the auto-synced LaTeX technical report, see **[../paper/main.tex](../paper/main.tex)**; for a bilingual 5-minute executive summary, see **[../SUMMARY.md](../SUMMARY.md)**; for prior-art attribution, see **[../PRIOR_ART_AND_NOVELTY.md](../PRIOR_ART_AND_NOVELTY.md)**; and for the auto-generated comparative benchmark tables, see **[../BENCHMARK.md](../BENCHMARK.md)**. Synthetic `"workshop"` and `"apothecary ledger"` generators throughout `exp41`–`exp253` serve strictly as **century-agnostic formal sufficiency probes**, not historical identifications.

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

![Figure 1 — Mid-Paragraph Line-Break Reset](../figures/fig1_exp13_line_break_reset.svg)

  - **Bias-Free Illustration Intrusion (`<->`) & Gallows Step-Function (`13B`–`13C`)**: Avoiding token-count stratification (which induces mechanical `width / nt` bias), comparing illustration-interrupted `<->` lines vs. unsplit lines on the **same folio** (`n = 42` folios, excluding paragraph-start/end lines) shows **zero word-length shift** (`+0.033` chars, Wilcoxon $p = 0.708$; pre-`<->` words `-0.253` chars, $p = 0.293$), while **words immediately following `<->` exhibit a `+10.89%` jump in line-initial `d-` ($p = 0.0096$, `39` folios)**—indicating scribes partly treat post-drawing resumption as a fresh segment start while still carrying weak immediate 1-step domino state (`+0.0411`b vs. skip-1 `-0.0008`b). Paragraph `p/f` gallows acts as a discrete **Line-1 step function** (`Line 1`: **`24.68%`** $\to$ `Line 2`: **`1.15%`** $\to$ `Line 3`: `0.93%` $\to$ `Line 4`: `1.17%` $\to$ `Line 5+`: `1.67%`).

---

### 3. Within-Folio Markov Order, Codicology (`Davis 2020` & Conjoint Bifolios) & A/B Bimodality (`exp7`–`exp12`, `exp14`)

- **Constructive Resolution of `Lag 2` Memory (`exp6`, `exp9`, `exp12`)**: `Ending -> Onset` excess MI drops by `96.2%` from `Lag 1` (`0.1866`b) to `Lag 2` (`0.0070`b). While pooling triples across Currier B leaves a `+0.0089`-bit CMI residual ($p = 0.0030$), conditioning on **the folio itself `(folio, O_{i+1}, E_{i+1})`** reduces `Lag 2` excess CMI to **`+0.00013` bits ($p = 0.4870$, 95% Folio-Block Bootstrap CI `[-0.00459, +0.00516]`)**, and a synthetic **1st-order per-folio boundary-Markov surrogate corpus** (zero 2nd-order memory by construction) reproduces both the pooled residual (`+0.0125`b, $p = 0.0020$) and its within-folio collapse (`+0.0020`b, $p = 0.2275$).
- **Scribe-Hand `LOSO` (`exp11`, `exp14`)**: Under Davis's (2020) 5-scribe attribution (`@P` tokens uniformly), holding out individual scribes yields **`93.5%` (`43/46`) on Scribe 2**, **`96.7%` (`29/30`) on Scribe 3** (`2/2` on Currier-A `f58r/f58v` [`-edy = 0.53%, 1.07%`] vs. `27/28` on Scribe 3's B folios [Quire-20 `-edy` median `14.05%`, min–max `7.52%–29.01%`, zero overlap]), and **`100.0%` (`7/7`) on Scribe 5** (also `100%` under Currier's `CD` `$H=5`), whereas holding out all `112` folios of **Scribe 1** leaves only `n = 2` starred-prose Currier-A training folios (`f58r/v`), dropping recall on Scribe 1's Herbal-A folios to `11.6%` (`13/112`). Deleting all `dy/qo/ol/or` words still leaves `83.2%` `LOQO` A/B separation.
- **Conjoint Parchment Bifolio (`$Q, $B`) Sheet Similarity & Unsupervised Bimodality (`src/exp14_davis_scribes_bifolios_and_ab_continuity.py`)**:
  - **100% Bifolio Dialect Concordance**: Across all **`47 / 47`** multi-leaf folded parchment bifolia (`$Q, $B`), conjoint leaves share the exact same Currier dialect (`0` mixed-dialect sheets, even in alternating-scribe Herbal Quires 4–7).
  - **Sheet-Before-Gathering Signal (Including Strict Same-Scribe & Leaf-Block Permutation Controls)**: Within the **same quire and same Currier dialect**, **non-adjacent conjoint bifolio partners** sharing the same physical skin (`f1` & `f8`, mean cosine **`0.5004`**, $n = 144$) are significantly closer than **adjacent reading-order pages on different sheets** (`f1v` & `f2r`, **`0.3552`**, $n = 202$, Mann-Whitney $p = 2.30\times 10^{-8}$, **5,000x within-quire leaf-block permutation $p = 0.0002$**) and distant unpaired sheets (`0.3639`, $n = 662$, $p = 1.09\times 10^{-8}$, leaf-perm $p = 0.0002$). Restricting further to **identical scribe (`$H_1 = $H_2`) + same quire + same dialect** preserves the effect unchanged (**`0.4981` vs. `0.3550`**, Mann-Whitney $p = 5.94\times 10^{-8}$, **5,000x leaf-block permutation $p = 0.0002$**). Furthermore, the most divergent same-dialect conjoint pairs correspond to documented codicological anomalies: `f87r–f90r1` (`cos = 0.0035`, Quire-15 outer wrapper pairing single-plant Herbal `f87r` with two-row Pharmaceutical-layout foldout `f90r1`) and `f51–f54r` / `f26r–f31v` (folios with archival Currier A/B & Hand attribution disagreements recorded in `ZL3b-n.txt`).
  - **Discrete Unsupervised Bimodality**: Unsupervised `PC1` strongly favors a 2-component over a 1-component Gaussian model (**$\Delta\text{BIC} = +83.5$, Ashman's $D = 4.32 > 2.0$**, **`96.4%`** unsupervised agreement with Currier A/B), while isolating `8` intermediate folios—including Scribe 5's `f57r` ($P(B) = 0.389$) and `f66v`.

![Figure 2 — Conjoint Parchment Bifolio Similarity](../figures/fig2_exp14_conjoint_bifolio_similarity.svg)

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

![Figure 3 — 6-Axis Structural Fingerprint Map](../figures/fig3_exp16_structural_fingerprint_pca.svg)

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
  - Removing gathering-size Simpson's paradox via within-quire centering (`n = 829` non-conjoint pairs), **Same-Leaf (`recto/verso`: `+0.1774`)** and **Conjoint Same-Bifolio (`$B_1 = $B_2`: `+0.1651`)** pairs tower above a **completely flat non-conjoint leaf-distance curve** (`Lag 1 = +0.0044`, `Lag 2 = -0.0063`, `Lag 3 = -0.0361`, `Lag 4+ = +0.0133`; centered Spearman **`r = +0.043, p = 0.212`**). Notably, across Quire 20's missing innermost sheet (`f109–f110`), flanking pages **`f108v` and `f111r`** achieve **`cos = 0.9067`** (vs. Quire-20 intact cross-sheet neighbors `0.5126`) precisely because removing `B=7` brought the two conjoint halves of **physical bifolio `B=6`** face to face. Across homogeneous single-scribe runs (`Herbal-A Scribe 1`, `Balneo Q13 Scribe 2`, `Recipes Q20 Scribe 3`), monotonic leaf-order PC1 drift is null (`p = 0.172, 0.827, 0.889`).

![Figure 4 — High-Order Structure Beyond Local FSTs](../figures/fig4_exp17_20_high_order_structure.svg)

---

### 6. Constructive Multi-Scale Sufficiency, Channel Capacity & Blind Topic Networks (`exp21`–`exp22`)

- **9-Gate Joint Sufficiency & Residual Channel Capacity (`src/exp21_minimal_multiscale_generator_and_capacity.py`)**:
  - **Constructive Multi-Scale Scorecard (`21A`)**: Evaluating all 9 empirical gates simultaneously (`Char H2`, `Within-Line Domino MI`, `Line-Wrap Reset`, `Self-Valence Reduplication`, `OOV Pos+Domino Gain`, `Cross-Line Lev-1 Priming`, `100w Block Burstiness`, `Para-Start Hapax Spike`, and `Conjoint Bifolio Gap`), sequential Latin (`1/9`), uncoupled Rugg Cardan grilles (`3/9`), and memoryless line-resetting domino FSTs (`5/9`) fail multiple supra-line gates, whereas a minimal **3-scale hierarchical sheet-line automaton** (`bifolio Dirichlet stem mixture + 1-line stem cache + per-line resetting surface domino + boundary p/f & -m allomorphs`) passes **`9 / 9` gates**, and a **100%-lossless stateful line-resetting allomorphic cipher over Celsus Latin** passes **`7 / 9` gates** (missing only `Char H2 = 2.53` vs. `2.45` cap and `Self-Redup r = 0.00` due to unrepeated Classical Latin words; *both models serve strictly as sufficiency/capacity probes, not historical identifications*).
  - **Residual Lexical Freedom & Keyless 4-Gram Opacity (`21B`)**: Correcting plug-in conditional entropy for finite cell size via 200x cell-size-matched permutations shows that all discovered surface constraints (`Currier Dialect + Layout Slot + Previous Word's Ending Class`) consume only **`0.559` bits/word** of MS 408's `10.194` bits/word unconditional word entropy, leaving **`9.636` bits/word (`94.5%`; held-out OOV cross-entropy `96.5%`) of unconstrained lexical choice per token**. Consistently, our stateful allomorphic Latin probe (7,500-word codebook) achieves **`100.0%` exact word recovery with the key** while reducing `exp1`'s blind keyless 4-gram ICM solver to **`0.60%` coverage (`4gLL = -5.242`; `~0.2%–0.6%` across CPU BLAS float implementations, matching MS 408's `0.5%–0.8%`)**.
- **Paragraph-Initial Calligraphic Allomorphs & Blind Text-Only Section Recovery (`src/exp22_header_anatomy_and_topic_networks.py`)**:
  - **Adjudicating `Line 1, w_0` Hapaxes (`22A`)**: `53.6%` (`188 / 351`) of `len >= 4` paragraph-initial hapaxes begin with `p/f` gallows, and stripping/normalizing that leading `p/f` immediately collapses **`44.7%` into attested non-initial Voynich words** (`30.3%` into `>= 5x` core words, e.g., `fochor -> chor [208x]`, `fshor -> shor [95x]`, `pocheody -> cheody [82x]`, `pochaiin/pchaiin -> chaiin [48x]`, vs. `4.3%` shuffled-tail null — **`10.5x` enrichment**). Controlling strictly for generic 1-character truncation at identical token lengths (`mean len = 7.41`), pure 1-char stripping collapses **`35.1%` of `p/f`** and **`41.2%` of `t/k`** paragraph-initial hapaxes into attested `>= 2x` stems—roughly **double** both ordinary non-gallows paragraph-initial hapaxes (**`15.9%`**, Fisher $p = 0.018$) and exact length-matched interior hapaxes (**`18.6%`**, Fisher $p = 4.5\times 10^{-4}$). Conversely, stripped `w_0` stems show **no significant specific echo inside their own paragraph's body** above other paragraphs on the same folio (`29.10%` vs. `28.01%`, 2,000x within-folio header permutation **`p = 0.170`**; weak `+2.46%` on generic 4-char substrings, `p = 0.012`) and **no coupling to same-folio `@L` diagram labels** (`17.6%` vs. `15.1%`, **`p = 0.420`**)—establishing that `w_0` hapaxes act primarily as calligraphic paragraph-opening initials (*litterae notabiliores*) rather than topical paragraph titles.
  - **Blind Text-Only Section & Sub-Topic Discovery (`22B`)**: Spectral k-means over medium-frequency `@P` TF-IDF vectors (**zero `$I, $L, $Q, $H` metadata**) blindly recovers paleographic illustration sections across the full codex (`n = 201`, `k = 5`: **`NMI = 0.415` vs. `0.032` null, `p = 0.0005`, `ARI = 0.187`, `73.1%` purity**), **strictly within Currier B** (`n = 82`, `k = 4`: **`NMI = 0.588` vs. `0.045` null, `p = 0.0005`, `ARI = 0.510`, `82.9%` purity**, cleanly isolating Balneological `19/20`, Starred Recipes `18/23`, and two Herbal-B modules), and **strictly within Currier A** (`n = 114`, `k = 2`: **`NMI = 0.377` vs. `0.027` null, `p = 0.0005`, `ARI = 0.403`, `83.3%` purity**, grouping `16/16` Pharmaceutical folios via `qokeey, cheol, qokeol, sheol, okeol`).

![Figure 5 — Multi-Scale Sufficiency, Channel Capacity & Topic Networks](../figures/fig5_exp21_22_constructive_and_topics.svg)

---

### 7. Canonical Stem Peeling, 2-Stage De-Allomorphing Cryptanalysis, Bridges & Circular Rings (`exp23`–`exp26`)

- **Unsupervised Allomorph Peeling — "Canonicalized MS 408" (`src/exp23_canonical_stem_peeling_and_reanalysis.py`)**:
  - Without hardcoded affix lists, peeling empirically enriched boundary markers (`L1+L2`: paragraph-initial `p/f` + line-final/pre-gap `-m`) and Greenberg/Harris commutation prefixes (`L3`: `qo-, ch-, sh-, da-, ok-, ot-`) compresses MS 408's `@P` vocabulary from **`7,015` surface types $\to$ `4,876` core stems (`-30.5%`)**, lowering corpus hapax token density from **`13.71%` $\to$ `10.34%`** (matching Dante Italian `10.87%`, Zipf $\alpha = 1.162, R^2 = 0.967$) while **`4,876` distinct core stems still survive** (ruling out small hidden Rugg tables) and preserving single-scribe Quire-20 burstiness (`Fano = 1.091, z = +11.06`). On Quire-20 Starred Recipes, peeling raises rare-stem (`2 <= F <= 40`) intra-paragraph clustering from `z = +0.39 (p = 0.340)` to a marginal `z = +1.65 (p = 0.0625)` (all-stems `z = +3.42, p = 0.0010`), confirming that Quire-20 topic variation remains predominantly folio/block-scale rather than paragraph-isolated.
- **Two-Stage De-Allomorphing Blind Keyless Solver (`src/exp24_two_stage_deallomorph_keyless_solver.py`)**:
  - Wrapping Greshko's (2025) official Pliny Naibbe ciphertext in MS 408-style **line-resetting domino state prefixes (`qo/da/ok/ch/sh/ot/sa/yk`), paragraph `poa/fob` gallows, and line-final `-m`** collapses `exp1`'s 1-stage blind solver to **`1.0%` coverage (`4gLL = -5.122`)**, whereas our AST-verified **2-stage blind commutation peeler + 4-gram ICM solver** automatically strips `92%+` of the state armor and recovers **`19.0%` Celsus `>= 5`-char lexicon coverage (`+18.0%` gain, `4gLL = -3.801`, `58` words: `...ab i[is] et i[n] quibusdam... arundin[is]...`)**. Applied identically to Real MS 408, coverage remains at shuffled noise (`Full @P`: **`0.5%`**, `Currier A`: **`0.5%`**, `Currier B`: **`2.5%`**, `Italian`: **`0.8%`** vs. shuffled **`1.6%`**; note that `Currier B`'s `2.5%` reflects `8` short/generic accidental matches with `4gLL = -5.076` vs. 2-stage shuffled noise `-5.253` and 1-stage `-5.146`)—extending `exp1`'s falsification to this family of **stateful allomorph-armored Naibbe/homophonic substitution ciphers** (while `ScopeCtrl_7500Word_Codebook_Latin` [`0.5%`] confirms that full word-level codebooks remain outside character-solver reach).
- **Cross-Section Bridges & Archival Botanical Twin Audit (`src/exp25_cross_section_lexical_bridges.py`)**:
  - **Explaining `exp22B` Sub-Modules (`25A`)**: Half (`9 / 18 = 50.0%`) of the `Herbal-A` folios that clustered with `16/16` `Pharmaceutical` folios belong to **Late Herbal Quires 15 & 17 (`f87–f96`)** vs. `1 / 77` (`1.3%`) elsewhere (**Fisher exact $p = 3.75\times 10^{-7}$**), while `Herbal-B`'s 2-module split tracks **Quire (`NMI = 0.462`) and Davis Scribe (`NMI = 0.322`)**.
  - **Botanical Twin Falsification vs. Recipe Stem Bridge (`25B`–`25C`)**: Across all `11` same-dialect visual plant-twin pairs recorded by Petersen, FSG, Landini, and Stolfi in `ZL3b-n.txt` (`# Same plant as f102r2...`), rare peeled-stem overlap is **indistinguishable from unmatched `(Herbal, Pharma)` pairs (`1.68%` vs. `2.00%`, permutation `p = 0.655`)**, whereas within Currier B, **`Herbal-B` shares significantly more rare peeled stems with `Quire 20 Starred Recipes` (`3.08%`) than with `Balneological` (`2.46%`, permutation `p = 0.0020`)**.
- **Circular Ring (`@R/@C`) Spoke Reset & Within-Dialect `@L <-> @P` Control (`src/exp26_diagram_labels_and_zodiac_rings.py`)**:
  - **Spoke Reset on Physical Circles (`26A`)**: Across `123` `@R/@C` astronomical/Zodiac ring lines (`2,050` tokens), adjacent words around the ring exhibit strong `Ending -> Onset` domino coupling (**`+0.1618` bits, `z = +29.59, p = 0.0005`**; matched-`N = 68` within-ring subsample `+0.0988 ± 0.0999`b), whereas **where the circle closes back onto its transcriber-marked starting spoke (`w_{last} -> w_0`, `N = 68`), domino coupling drops to `-0.0965` bits (`p = 0.946`, paired bootstrap 95% CI `[-0.062, +0.376]`b)**—a directional small-sample result consistent with `exp13A` (with the explicit caveat that IVTFF `pos == 0` ring starts reflect paleographic spoke/gap cues and `N = 68` carries wide CI). Adjacent Zodiac calendar medallions (`f70v1..f73v`) also outscore distant medallions (`cos = +0.057` vs. `-0.119`, `p = 0.0185`, BH-FDR `q = 0.029`, Holm `p = 1.000`).
  - **Dialect Confounding in `@L <-> @P` Matching (`26B`)**: While pooling all `31` `@L+@P` folios creates an apparent same-folio `@L`-in-`@P` match (`9.92%` vs. `6.65%`, `p = 0.0015`) driven by Currier A/B separation, **controlling strictly within Currier A (`15` Pharma folios: `5.80%` vs. `5.63%`, `p = 0.437`; peeled stems `p = 0.700`) and within Currier B (`11` folios: `18.54%` vs. `16.00%`, `p = 0.114`) eliminates folio-specific label-to-prose stem matching**.

![Figure 6 — Canonical Stem Peeling, 2-Stage Solver, Bridges & Rings](../figures/fig6_exp23_26_canonical_and_bridges.svg)

---

### 8. Scribe-Level Universality, Codebook Co-Occurrence Topology & Cross-Suite FDR Audit (`exp27`–`exp28`)

- **Davis (2020) Five-Scribe (`S1–S5`) Micro-Rule Decomposition (`src/exp27_scribe_level_microrule_decomposition.py`)**:
  - Decomposing MS 408's five core regularities separately across Davis's five paleographic hands separates **manuscript-wide shared protocol/Vorlage invariants** from **scribe-specific parameter amplitudes**:
    - **Shared Architecture**: All **`5 / 5` scribes** independently exhibit significant within-line domino MI (`+0.1095`b to `+0.2663`b, all $p < 0.001$), significant `-r -> a > -l -> a` asymmetry, and significant fixed-block lexical burstiness (`Fano = 1.109–1.403`, $z = +4.93$ to $+21.06$; `100`-word blocks on `S1–S3`, `50`-word blocks on short-prose `S4` [`503w`] and `S5` [`873w`]). All **`4 / 4` main prose scribes (`S1, S2, S3, S5`)** independently exhibit complete mid-paragraph line-break reset (`-0.7%`, `+2.3%`, `-1.6%`, `-29.5%`) and massive `Line 1, w_0` `p/f` enrichment (`39.6%–62.5%` vs. `0.6%–1.0%` interior); all **`3 / 3` large prose scribes (`S1, S2, S3`, >10,000w each)** independently exhibit cross-line `d = 1` stem priming ($z = +4.42, +8.43, +4.95$, $p = 0.001$).
    - **Scribe-Specific Amplitudes**: Between-scribe heterogeneity is nevertheless highly significant for both `p/f` opening rate ($\chi^2 = 42.47, p = 1.33\times 10^{-8}$) and `-r -> a` coupling strength (`S1`: `4.2%`, `S2`: `20.7%`, `S3`: `28.4%`, `S5`: `19.5%`; $\chi^2 = 330.09, p = 3.49\times 10^{-70}$).
- **PPMI Lexical Co-Occurrence Topology Attack on the 7,500-Word Codebook & 9/9 Automaton (`src/exp28_codebook_cooccurrence_topology_attack.py`)**:
  - Constructing strictly density-matched (`5%` edge density over top-`200` core stems, window `±4`) Positive PMI co-occurrence graphs breaks two frontiers left open by `exp21` and `exp24` (confirmed both at full length and at **strictly matched `16,497`-token length** [`28C`]):
    1. **Falsifies our own `exp21A` 9/9 Toy Automaton**: Although `Gen_Hierarchical_Sheet_Line_Automaton` passed all `9/9` local/supra-line gates, its PPMI co-occurrence graph suffers from massive **clique over-clustering (`Clust = 0.440 = 5.25x` shuffled null; `3.31x` at `16,497w`)** due to discrete Dirichlet topic buckets, whereas **MS 408 Peeled Core Stems (`0.129 = 0.92x` null; `1.13x` at `16,497w`)** match Celsus Latin (`0.111 = 1.06x`) and Dante Italian (`0.104 = 1.00x`) with zero clique artifacts.
    2. **Separates MS 408 from the 7,500-Word Latin Codebook**: Even after identical `exp23` peeling, MS 408 Peeled Core Stems exhibit half the **PPMI Effective Spectral Rank** (`0.063` vs. `0.144` for `ScopeCtrl_7500Word_Codebook_Latin`, `0.138` Latin, `0.125` Italian; at matched `16,497w`: `0.090` vs. `0.207` codebook), negative degree assortativity (`-0.057` vs. `+0.132` codebook), and much stronger cross-line PPMI (`z = +30.37` vs. `+6.63` Latin / `+4.40` Italian)—pointing to lower-dimensional macro-register organization rather than open-domain Latin syntax.
- **Cross-Suite Multiple-Testing Audit & Data Integrity (`src/audit_fdr_and_checksums.py`, `data/SHA256SUMS.txt`)**:
  - Across all `154` primary hypothesis tests (`105` positive claims + `44` explicit null controls + `5` exploratory tests) extracted programmatically from `results/*.json`, **`105 / 105` positive claims survive Benjamini–Hochberg FDR < 0.05** and **`64 / 105` survive strict Holm–Bonferroni < 0.05** (`results/fdr_and_integrity_audit.json`), while `data/SHA256SUMS.txt` pins SHA-256 digests for all `16` bundled corpora, transcriptions, open stem-role lexicon CSV, and primary scan visual/`DINOv2` descriptors (verified automatically in `tests/`).

![Figure 7 — Five-Scribe Decomposition, Gallows Controls & Codebook Topology](../figures/fig7_exp27_28_scribes_and_topology.svg)

---

### 9. 15th-Century Scribal Ergonomics, Manual Self-Citation & Workshop Division (`exp29`–`exp31`)

- **Manual Self-Citation (Timm & Schinner 2020 Style) vs. 10-Gate Topology (`src/exp29_self_citation_vs_topology_benchmark.py`)**:
  - Testing whether a 15th-century quill-and-parchment **visual self-citation** process (glancing back 1–3 lines, copying with 0–1 edit, ZERO discrete Dirichlet topic buckets) can overcome `exp28`'s clique-clustering failure: pure Timm & Schinner self-citation avoids clique over-clustering (`1.36x`) yet passes only **`3 / 9` structural gates (`4 / 10` total)**. Adding line-resetting domino selection and `p/f` / `-m` boundary markers raises manual self-citation to **`7 / 9` structural gates AND passes the 10th no-clique topology gate (`1.32x` vs. `5.25x` Dirichlet automaton, `8 / 10` total)**—yet still fails to match MS 408's low PPMI spectral rank (`0.160` vs. `0.063`) and negative assortativity (`+0.059` vs. `-0.057`).
- **Within-Folio Scribal Fatigue, Discrete `L-1` Right-Margin Step & Oral Cadence (`src/exp30_scribal_ergonomics_fatigue_margin_and_rhythm.py`)**:
  - **Within-Folio vs. Within-Paragraph Top-to-Bottom Gradient (`30A`)**: Comparing the **top half vs. bottom half** of long `@P` folios (`>= 120w`, `n = 77` folios, paired Wilcoxon) shows lower bottom-half word entropy (`-0.0603`b, $p = 0.0059$, BH-FDR `q = 0.0106`, Holm `p = 1.000`), lower TTR (`-1.92%`, $p = 0.0040$), and shorter words (`-0.116` chars, $p = 0.0006$), whereas matched `250`-word Latin (`p = 0.554`) and Italian (`p = 0.159`) chunks are flat. Crucially, **excluding paragraph `Line 1` (`n = 78` folios `>= 100w`)** cuts the word-length drop to non-significance (`-0.064`c, $p = 0.084$) while a modest folio-level entropy drop persists (`dH1 = -0.0396`b, $p = 0.036$), and **within individual paragraphs (`No-Line1`, `n = 53`)** the gradient is null (`dH1 = +0.060`b, $p = 0.141$)—confirming that part of the raw length drop reflects `Line 1` gallows while a mild folio-scale lexical narrowing remains (interpretive caution: layout/topic shifts can contribute alongside fatigue).
  - **Discrete Right-Margin Closing (`30B`)**: Across `2,662` interior lines (`>= 6` words), token length (`L-4..L-2`: `4.87, 4.78, 4.83` $\to$ `L-1`: **`4.59`**), `-m` ending rate (`1.28%, 1.05%, 1.73%` $\to$ **`16.98%`**, Fisher $p = 2.66\times 10^{-92}$), and hapax rate (`9.20%, 8.90%, 9.13%` $\to$ **`20.47%`**) stay completely flat through `L-2` and jump as a **sharp discrete step strictly on the final word `L-1`**—showing a line-closing convention rather than gradual right-margin compression.
  - **Cadence, Alliteration & Domino-Controlled Suffix Rhyme (`30C`)**: Against within-line word-order shuffles, MS 408 exhibits strong adjacent word-length clustering (`r = +0.163, z = +19.76`), alliteration (`17.33%, z = +3.60`), and **adjacent 2-char suffix rhyme (`14.73%, z = +8.25, p = 0.0025`)**—whereas **`Gen_LineReset_Domino_FST` scores `z = +0.70` (ruling out a pure domino byproduct)** and Celsus Latin (`z = -4.85`) / Dante Italian (`z = -1.88`) actively avoid adjacent suffix rhyme.
- **Workshop Division (`Herbal-B` Scribe 2 vs. Scribe 3) & Line-by-Line Transitional A/B Scan (`src/exp31_workshop_and_ab_boundary_anatomy.py`)**:
  - **Shared-Section Vorlage Beats Same Scribe (`31A`)**: Inside `Herbal-B`, **Scribe 2 (`20` folios) and Scribe 3 (`6` folios)** share higher Top-250 vocabulary cosine (**`0.751`**) than either scribe shares with their own other sections (`Scribe 2 Herbal-B vs. Balneo = 0.603`; `Scribe 3 Herbal-B vs. Recipes = 0.659`), while their full `8 x 11` domino interaction matrices correlate at **`r = 0.504`** (matching Scribe 3's own split-half reliability `0.400`).
  - **Line-by-Line Anatomy of the 8 Transitional A/B Folios (`31B`)**: Scoring every line of `exp14C`'s `8` intermediate folios with an out-of-folio Currier B vs. A log-likelihood ratio reveals both **within-page top-to-bottom shifts** (`f57r`, Scribe 5: Top `-0.90` [A-like] $\to$ Bottom `+2.27` [B-like], `Lag-1 r = +0.441, p = 0.029`) and **line-by-line stylistic interleaving** (`f88v`: `8` B-like & `9` A-like lines with `11` switches, `r = -0.226, p = 0.790`; `f66v`: `7` switches, `r = -0.553, p = 0.962`; pooled `p = 0.098`).

![Figure 8 — Manual Self-Citation, Scribal Ergonomics & Workshop Anatomy](../figures/fig8_exp29_31_ergonomics_and_workshop.svg)

---

### 10. Deep Root×Suffix Paradigms, Vertical Visual Priming & Currier A↔B Grammar Alignment (`exp32`–`exp34`)

- **Deep Root-by-Suffix Paradigm Anatomy (`src/exp32_root_suffix_paradigm_and_productivity.py`)**:
  - Applying an unsupervised Greenberg/Harris suffix commutation splitter on top of `exp23`'s `4,876` peeled core stems compresses MS 408 to **`2,668` final unique roots (`-45.3%`; `1,596` roots at exact `16,497w` matched length)**—matching Celsus Latin (`3,111`) and Dante Old Italian (`2,701`), and ruling out collapse into a small combinatorial table (`Gen_LineReset_Domino_FST`: `247` roots; `Synth_FreeProduct_Combinatorial`: `200` roots). Over the top-`40` roots × top-`12` suffixes, MS 408 exhibits strong **Root–Suffix Paradigm Selectivity (`Excess MI = 1.804` bits, `U = 0.526, p = 0.001`; `U = 0.532` at `16,497w`; `40.6%` fill density, `4.9` suffixes/root)**—far above a free combinatorial table (`U = 0.000`, `100%` fill) and `Domino FST` (`U = 0.347`), sitting between FSTs and richly inflected Dante Italian (`U = 0.684`) / Celsus Latin (`U = 0.746`).
- **Vertical ("Directly Above") Visual Priming vs. Line-Wide Memory (`src/exp33_vertical_visual_priming.py`)**:
  - Restricting strictly to interior tokens (`1 <= pos <= L - 2`, zero boundary confounding) across `2,880` adjacent mid-paragraph line pairs (`44,745` vertically aligned `|dx| <= 0.12` pairs vs. `54,564` distant `|dx| >= 0.35` pairs) and permuting horizontal order `1,000x` inside `Line k+1` shows **null vertical excess for exact repeats (`1.120%` vs. `1.084%` null, `z = +0.96, p = 0.184`)**, a **subtle `+0.13%` vertical boost for `d = 1` variants (`2.731%` vs. `2.603%` null, `z = +2.12, p = 0.014`)**, and marginal 4-char stem alignment (`4.117%` vs. `4.010%`, `p = 0.062`). Thus, `exp17`'s massive cross-line priming (`z = +10.79`) is overwhelmingly **line-wide lexical/topical persistence**, accompanied by a small secondary vertical eye-glance effect.
- **Unsupervised Currier A ↔ B Contextual Grammar Alignment (`src/exp34_unsupervised_currier_ab_context_alignment.py`)**:
  - Embedding words using **ONLY external context** (left-neighbor ending class, right-neighbor onset class, and line zone — zero spelling features) reveals substantial **shared-vocabulary contextual invariance across Currier A and B**: across all `100` words appearing `>= 12x` in both dialects, a word's Currier-A context matches its own Currier-B context at **`Self-Cosine = 0.4296` vs. `0.0081` null (`z = +14.81, p = 0.0005`; blind Top-1 self-retrieval `18.0%` [18x chance], Top-5 `38.0%`, `MRR = 0.298`)** (*note*: `34A`'s Lag-1 edge features combine shared positional distribution with shared domino valence, which is isolated domino-free in `exp38`). Between dialect-dominant words (`34B`), unsupervised alignment discovers `20` heteromorphic mutual nearest-neighbor equivalents mapping Currier-A `-chy/-ty` forms directly onto Currier-B `-edy/-eey` forms in identical slots (`dchor ↔ sain [0.86]`, `qokchy ↔ yteedy [0.82]`, `kchy ↔ lkeey [0.82]`, `choty ↔ lkeedy [0.76]`).

![Figure 9 — Deep Root×Suffix Paradigms, Vertical Priming & Currier A↔B Alignment](../figures/fig9_exp32_34_roots_vertical_and_ab.svg)

---

### 11. Supra-Domino Syntax, Fixed Idioms, 11-Gate Spectral-Rank Resolution & Domino-Free A↔B Transfer (`exp35`–`exp38`)

- **Unsupervised Root-Class Syntax & Rényi-2 Directional Arrow of Time (`src/exp35_root_classes_syntax_and_directional_arrow.py`)**:
  - **Supra-Domino Syntax (`35A`)**: Clustering the top `250` roots into `k = 5` paradigm classes **purely from `P(suffix | root)`** (zero positional or neighbor leakage) reveals two genuine syntactic layers on boundary-excluded line interiors (`1 <= pos <= L - 2`): (1) **Interior Positional Slot Syntax** is substantial on MS 408 (`Peeled`: **`z = +25.42, p = 0.0012`**; `Raw`: **`z = +16.42`**) while mechanical 9-word Latin (`z = -0.82`), Italian (`z = +0.15`), and `Domino FST` (`z = -1.22`) are zero—confirming that MS 408's physical line interior acts as a structured morphosyntactic frame; and (2) **Domino-Exact Class-Bigram Syntax** (permuting strictly within `(folio, Onset_class, Ending_class)` so every domino transition is `100%` invariant) remains highly significant on MS 408 (`Peeled`: **`z = +3.55, p = 0.0012`**; `Raw`: **`z = +6.77, p = 0.0012`**) alongside Latin (`z = +12.14`) and Italian (`z = +5.40`), whereas **`Gen_LineReset_Domino_FST` collapses to `z = +0.67, p = 0.231`**.
  - **Rényi-2 Directional Arrow (`35B`)**: Avoiding Shannon $H_1$'s stationary cancellation via Arimoto–Rényi-2 conditional collision entropy ($\Delta H_2 = H_2(R_i \mid R_{i+1}) - H_2(R_{i+1} \mid R_i)$), Celsus Latin (`-0.0749`b, `z = -3.25, p = 0.0012`) and Dante Italian (`-0.0713`b, `z = -2.53, p = 0.0125`) exhibit strong directional branching asymmetry, whereas **MS 408 Raw is time-symmetric (`+0.0018`b, `z = +0.11, p = 0.904`; Peeled `-0.0247`b, `z = -1.81, p = 0.066`)**.
- **Supra-Domino Multi-Word Collocations ("Idioms") & Line-Wrap Avoidance (`src/exp36_supra_domino_collocations_and_idioms.py`)**:
  - Against `800x` within-folio `(Onset_class, Ending_class)`-preserving permutations (`Gen_LineReset_Domino_FST` calibration: **`z = -0.75, p = 0.755`**), Real MS 408 exhibits highly significant non-identical `>= 4x` multi-word collocations (`Raw`: **`487` types / `3,163` tokens = `10.30%` of bigrams vs. `2,722.8` null, `z = +8.54, p = 0.0012`**, led by `or aiin [54x, z = +3.69]`, `qotain oteedy [4x, z = +4.08]`, `chey keey [6x, z = +3.49]`, `ol sheey [11x, z = +3.30]`; `Peeled`: **`z = +4.81, p = 0.0012`**). Crucially, recurring `>= 5x` peeled-stem collocations **strongly avoid straddling mid-paragraph line wraps** (`22.86%` within-line vs. `10.84%` across wraps, **Fisher $p = 5.31\times 10^{-66}$**; top supra-domino idioms `186` in-line vs. `10` wrap, $p = 0.022$).
- **Solving the Low-Spectral-Rank (`0.063`) Puzzle on an 11-Gate Benchmark (`src/exp37_formulaic_registers_and_spectral_rank.py`)**:
  - Organizing real medical Latin into **4 formulaic medieval herbal/recipe section registers** (`Formulaic_Medieval_Herbarium_Latin`) drops PPMI Spectral Rank from `0.138` (literary Celsus) straight down to **`0.061`**—demonstrating that 4-section formulaic register structure accounts for MS 408's `0.063` spectral rank. Combining **4 broad section Vorlage word-lists + 3-line visual self-citation + line-reset domino + `p/f` & `-m` boundary markers** (`Gen_SectionRegister_Manual_SelfCitation`) achieves **`10 / 11` simultaneous gates** (`8/9` structural gates + **Gate 10 No-Clique `1.12x` PASS** + **Gate 11 Low Spectral Rank `0.073` PASS**, plus **Degree Assortativity `-0.060` matching MS 408's `-0.057`**).
- **Strictly Domino-Free Currier A ↔ B Equivalence & Out-of-Sample Bijective Transfer (`src/exp38_domino_free_ab_equivalence_and_transfer.py`)**:
  - **Domino-Free Self-Alignment (`38A`)**: Removing **100% of `Lag-1` adjacent features** (using ONLY Line-Zone + `Lag-2` skip-1 anchor identity, zero spelling), the `100` shared A/B words still strongly self-align (**`Cos = 0.3442` vs. `0.0280` null, `z = +7.86, p = 0.0005`**; **Line-Zone Only `z = +7.20`**; **Pure `Lag-2` Skip-1 Neighbor Only `Cos = 0.2298, z = +5.15`**).
  - **Out-of-Sample Bijective Transfer (`38B`)**: Learning a 1-to-1 domino-free contextual bijection (`45` A-dominant $\to$ `45` B-dominant words) on half of Currier-A folios and evaluating on **`1,463` mapped tokens in held-out Currier-A folios** yields a **`+0.2091` bits/token positional PMI structural gain on `LM_B`** over `1,000x` random bijections over the exact same 45-word set (`PMI_B` canceling unigram frequency mathematically; **`z = +2.96, p = 0.0010`**).

![Figure 10 — Supra-Domino Syntax, Idioms, 11-Gate Model & Domino-Free A↔B Transfer](../figures/fig10_exp35_38_syntax_idioms_and_ab_transfer.svg)

---

### 12. Fixed-Slot Line Records, Null `w_0 ↔ w_last` Brackets & The 13-Gate Manual Workshop Showdown (`exp39`–`exp41`)

- **Fixed-Slot Line Record vs. Dependency Chain & Universal 5-Slot Templates (`src/exp39_slot_record_vs_chain_and_line_templates.py`)**:
  - **Resolving the `exp35` Paradox (`39A`)**: Comparing controlled synthetic grammars over identical `5`-class root×suffix inventories confirms why MS 408 exhibits strong positional syntax yet near-zero directional arrow: an asymmetric continuous **Dependency Chain** produces `Pos-Slot z = +0.29 (p = 0.359)` and `Arrow z = +23.09 (p = 0.002)` (mirroring Celsus Latin `Pos z = -0.82, Arrow z = -3.25`), whereas a **1-Line Fixed-Slot Record** produces `Pos-Slot z = +404.4 (p = 0.002)` and `Arrow z = +1.11 (p = 0.275)`—matching **MS 408 (`Peeled Pos z = +25.42`, `Raw Arrow z = +0.11`)**.
  - **Section 5-Slot Line Templates (`39B`)**: Across all 5 major sections (`Herbal-A, Pharma-A, Herbal-B, Balneo-B, Recipes-B`), `(5 slots × 5 root classes)` positional enrichment templates share a **strong universal manuscript-wide line skeleton (`mean pairwise r = +0.689`)**, modulated by statistically significant within-dialect specialization (`Balneo-B` vs. `Recipes-B` L2 distance `1.875` vs. `1.023` folio-permuted null, **`p = 0.0170`**).
- **Null Long-Range `w_0 ↔ w_last` Bracket Closure & Line-Bound 3-Word Idioms (`src/exp40_line_bracket_coupling_and_trigram_idioms.py`)**:
  - **Absence of Long-Range Line Brackets (`40A`)**: Across `3,341` `@P` lines (`>= 6` tokens, `>= 4` intervening words), permuting `w_{last}` `2,000x` **strictly within `(folio, is_para_start_line)` strata** shows **zero long-range coupling between line start and line end** (`Onset(w_0) ↔ End(w_last)`: `-0.00054`b, `z = -0.15, p = 0.543`; `RootClass(w_0) ↔ RootClass(w_last)`: `+0.00082`b, `z = +0.47, p = 0.299`; `Gallows(w_0) ↔ -m(w_last)`: `z = +1.14, p = 0.285`)—showing that MS 408's 5-slot line frame is filled sequentially left-to-right without bracketed start-end agreement.
  - **3-Word (`Trigram`) Idioms (`40B`)**: Against `600x` domino+folio-preserving permutations (`Domino FST` calibration: `0` types, `z = -0.04`), MS 408 shows modest recurring `>= 3x` distinct 3-word phrases (`Raw`: `11` types / `40` tokens vs. `23.6` null, **`z = +2.28, p = 0.0216`**; `Peeled`: `z = +1.79, p = 0.0383`, much sparser than Latin `z = +25.25` / Italian `z = +74.53`, confirming MS 408's idioms are predominantly 2-word collocations), and peeled `>= 3x` trigrams **strongly avoid straddling mid-paragraph line wraps (`0.704%` within-line vs. `0.232%` across wraps, Fisher $p = 2.27\times 10^{-6}$)**.
- **The 13-Gate Unified Benchmark Showdown & 15th-Century Desk Protocol (`src/exp41_thirteen_gate_manual_model_showdown.py` + `voynich_bench.py`)**:
  - Upgrading `voynich_bench.py` to evaluate all **13 Empirical Gates simultaneously** (`C1–C9` + `C10` No-Clique + `C11` Low Spectral Rank + `C12` Interior Pos-Slot Syntax + `C13` Supra-Domino Idioms):
    - `Gen_LineReset_Domino_FST` (`exp16`) passes **`7 / 13`** (failing supra-line, slot, and idiom gates).
    - `Gen_Hierarchical_Sheet_Line_Automaton` (`exp21`) passes **`10 / 13`** (failing `C10 = 5.11x` clique, `C12 = -0.7`, `C13 = +2.98`).
    - `Gen_SectionRegister_Manual_SelfCitation` (`exp37`) passes **`10 / 13`** (passing `C10 = 1.10x` & `C11 = 0.073`, but failing `C12 = +0.7` & `C13 = +0.2`).
    - **`Gen_SlotTemplate_Manual_Workshop_15c`**—a 15th-century quill-and-parchment desk procedure combining **4 section Vorlagen ruled into 3 horizontal line-zone columns + 32 2-word section phrases + 3-line visual glance-back on unbound bifolia + line-resetting domino & `p/f`/`-m` boundaries**—passes **`13 / 13` gates simultaneously** (`9/9` base gates + `C10 = 1.05x`, `C11 = 0.086`, `C12 = +5.5`, `C13 = +5.2`; *honest scope note*: borrows observed MS 408 vocabulary and leaves a positive Rényi-2 arrow `z = +6.23` vs. MS 408 `z = +0.12` — both resolved in `exp43` below).

![Figure 11 — Slot-Record Anatomy & The 13-Gate Manual Workshop Showdown](../figures/fig11_exp39_41_slot_records_and_13gate_showdown.svg)

---

### 13. Out-of-Quire Blind Prediction across 4 Transcriptions, Zero-Vocab *De Novo* `14/14` Synthesis, Physical Morpheme-Seam Spaces & Page-Turn Continuity (`exp42`–`exp45`)

- **Leave-One-Quire-Out (`LOQO`) Blind Slot, Boundary & Idiom Prediction across All 4 Transcriptions (`src/exp42_blind_leave_quire_out_slot_prediction.py`)**:
  - **Zero-Leakage Out-of-Quire Slot Generalization (`42A`, `42D`)**: Re-learning the entire unsupervised `(root, suffix)` splitter, `5`-class spectral k-means clustering, and `5-slot x 5-class` line template **from scratch on `N - 1` training quires** (zero peeking at the held-out quire) positively predicts interior slot distributions on unseen quires across **all four independent transcriptions**:
    - **`ZL` (Zandbergen EVA)**: **`14 / 14` quires succeeded**, mean predicted-vs-observed template **`r = +0.743`**, out-of-sample log-likelihood gain **`+0.02836` bits/tok (Wilcoxon $p = 1.22\times 10^{-4}$)** *(weakest quires reported transparently: `Quire H` `r = +0.458`, `Quire O` `+0.638`, `Quire D` `+0.640`)*.
    - **`IT` (Takahashi EVA)**: **`13 / 14` quires succeeded**, mean **`r = +0.756`**, **`+0.02970` b/tok ($p = 2.44\times 10^{-4}$)**.
    - **`FG` (Friedman / First Study Group)**: **`14 / 14` quires succeeded**, mean **`r = +0.708`**, **`+0.03010` b/tok ($p = 1.22\times 10^{-4}$)**.
    - **`CD` (Currier 1970s)**: **`7 / 8` quires succeeded**, mean **`r = +0.738`**, **`+0.01772` b/tok ($p = 0.0156$)**.
  - **Blind Boundary Localization & Unseen-Quire Idioms (`42B`–`42C`)**: From word spelling alone (`34,826` held-out tokens), training-quire models localize paragraph-initial `Line 1, w_0` at **`AUROC = 0.7765` (`+0.0444` b/tok)** and line-final `L-1` at **`AUROC = 0.7396` (`+0.0348` b/tok)**, while `>= 4x` 2-word collocations learned on `N - 1` quires recur **`5.20%` within lines vs. `0.89%` across mid-paragraph wraps** in the held-out quire (**`5.8x`, Fisher $p = 4.42\times 10^{-40}$**).
- **Zero-Voynich-Vocabulary *De Novo* Workshop Generator & Resolving the Rényi-2 Arrow (`14 / 14` Gates, `src/exp43_de_novo_14gate_and_arrow_resolution.py`)**:
  - **Why `exp41` Had `Arrow z = +6.23` (`43A`)**: Filtering whole surface words left-to-right by initial letter (`exp41`) or tying each root to one terminal character couples adjacent roots asymmetrically (`G_fwd != G_bwd`).
  - **AST-Verified Zero-Vocabulary *De Novo* `14 / 14` Resolution (`43B`–`43C`)**: `synthesize_denovo_15c_workshop_codex()` (unit-tested via Python `ast` to read **zero files and zero words from MS 408**) synthesizes `2,100` consonant-core base roots combined with `5` **thematic vowel-grade suffix paradigms** (`edy/eol/eor/ein`, `ady/al/ar/aiin`, `ody/ol/or/oin`, etc. — every class spanning `(-y, -l, -r, -n)` evenly), a palindromic 1-line interior slot schedule, 2-line stem glance-back, and a **doubly-stochastic detachable onset-prefix domino table (`qo-, ch-, da-, ok-`)**:
    1. Reproduces `exp32` root×suffix selectivity completely *de novo* (`6,769` surviving split roots, **`Selectivity U = 0.500`** vs. MS 408 `0.526`).
    2. Restores root-level time symmetry (**`Arrow dH2 = -0.0145`b, `z = -1.23, p = 0.206`**, matching MS 408's `z = +0.12`) and passes **all `14 / 14` simultaneous gates** (`C1 = 2.21`b, `C2 = 0.198`b, `C3 = 0.00`, `C4 = +0.68`, `C5 = +0.382`, `C6 = +7.0`, `C7 = 1.197`, `C8 = +24.5%`, `C9 = +0.141`, `C10 = 1.06x`, `C11 = 0.069`, `C12 = +274.2`, `C13 = +21.9`, `C14 |Arrow z| = 1.23 <= 2.00`; *methodological caveat*: the stylized `0.34` deterministic slot schedule overshoots MS 408's `C12 = +16.4` — calibrated quantitatively in `exp46` below).
- **Physical Parchment Narrow/Uncertain Spaces (`,`) & Morpheme-Seam Hesitations (`src/exp44_uncertain_spaces_and_morpheme_seams.py`)**:
  - Exploiting IVTFF 2.0's paleographic distinction in `ZL3b-n.txt` between **clear inter-word spaces (`.`, `n = 28,159`)** and **narrow/uncertain intra-line pen-lift gaps (`,`, `n = 2,433`)** (untouched in `exp1`–`exp43`):
    - **Substantial Fusion into Attested Single Words (`44A`)**: Concatenating `u,v -> uv` across a narrow `,` gap matches an **independently attested `>= 5x` strictly `.`-bounded clear word at `23.06%` vs. `2.00%` across clear `.` spaces (`11.5x` enrichment, Fisher $p < 10^{-300}$; `>= 2x`: `32.96%` vs. `3.63%`)**, holding cleanly under **exact combined-length matching (`5 <= |uv| <= 7` chars: `30.58%` vs. `9.46%`, Fisher $p = 3.01\times 10^{-65}$)**.
    - **Proclitic–Stem Seam Concentration (`44A`–`44C`)**: **`35.68%` vs. `5.45%` (`6.5x`, Fisher $p < 10^{-300}$)** of left pieces before `,` are short proclitics/prefixes, led physically on the parchment by **`s,aiin -> saiin (27x)`**, **`or,aiin -> oraiin (26x)`** *(connecting `exp36`'s #1 `or aiin [54x]` collocation to physical proclitic–stem boundary hesitation)*, `o,l -> ol (15x)`, `r,aiin -> raiin (10x)`, `ol,shedy -> olshedy (8x)`, and `ol,chedy -> olchedy (6x)`. Narrow `,` frequency rises sharply toward the right margin (`Early 7.39%`, `Mid 6.63%`, `Late 10.23%`, $\chi^2 p = 9.01\times 10^{-21}$) and varies across Scribes `S1–S5` (`8.20%, 7.67%, 8.21%, 4.13%, 7.58%`, $p = 0.025$).
- **Cross-Page Boundary Continuity & Unified 14-Gate Public Leaderboard (`src/exp45_cross_page_continuity_and_leaderboard.py` + [BENCHMARK.md](BENCHMARK.md))**:
  - **Catalog vs. Continuous Page Turns (`45A`)**: Testing `d <= 1` variant continuity directly from the **last `@P` line of page $i$ to the first `@P` line of page $i+1`** (`2,000x` section+dialect-stratified page-order null) shows **null cross-page carry-over on single-plant Catalog Herbal pages (`1.62%` vs. `1.37%` null, `z = +1.19, p = 0.123`, `n = 93`)** and `Same-Leaf Recto -> Verso` overall (`1.55%` vs. `1.31%`, `z = +1.34, p = 0.093`, `n = 92`), vs. **modest positive carry-over in Continuous Balneological + Starred Recipes (`2.08%` vs. `1.51%`, `z = +2.30, p = 0.0140`, BH-FDR `q = 0.020`, `n = 40`)**.
  - **Public 14-Gate Leaderboard ([BENCHMARK.md](BENCHMARK.md), `45B`)**: Evaluates 9 key streams identically across `C1`–`C14` (`Voynich_MS408_Real` **`14/14`**, `Gen_DeNovo_15c_SlotMorpheme_Workshop` **`14/14`**, `Gen_SlotTemplate_Manual_Workshop_15c` **`13/14`**, `Gen_Hierarchical_Sheet_Line_Automaton` **`11/14`**, `Gen_SectionRegister_Manual_SelfCitation` **`10/14`**, `Cipher_Stateful_Allomorphic_Latin_7500w` **`8/14`** [failing `C12 = -0.37` & `C14 |Arrow z| = 2.61`], `Gen_LineReset_Domino_FST` **`8/14`**, `Gen_Rugg_Cardan_Grille_Table` **`7/14`**, `Natural_Latin_Celsus` **`3/14`**).

![Figure 12 — LOQO Blind Prediction, De Novo 14-Gate Synthesis, Physical Seam Gaps & Page-Turn Continuity](../figures/fig12_exp42_45_loqo_denovo_seams_and_pages.svg)

---

### 14. Continuous 14D Effect-Size Calibration, 4-Transcriber `,` Space Verification, Short/Cutout Line Mechanics & `14/14` Lossless 15th-Century Ledger Cipher (`exp46`–`exp49`)

- **Continuous 14D Effect-Size Distance (`Dist_14D`) & Scale-Calibrated Zero-Vocab *De Novo* Workshop (`src/exp46_calibrated_denovo_and_14d_distance.py`)**:
  - **Beyond Binary Thresholds (`46A`–`46C`)**: Adding a standardized 14-dimensional Euclidean distance (`Dist_14D`, reported both with log-dampened z-axes and raw standardized units in [BENCHMARK.md](BENCHMARK.md) and `voynich_bench.py`) separates uncalibrated `exp43` (`Dist_14D = 3.11` log-z / `4.19` raw) from **`Gen_DeNovo_Calibrated_15c_Workshop`** (AST-verified zero MS 408 files/words), which calibrates 7 human-scale workshop rates (`slot_bias = 0.058`, `domino_prob = 0.50`, `glance_prob = 0.255`, `idiom_prob = 0.0115`, `490` base roots) to pass **all `14 / 14` gates while reducing `Dist_14D` by `> 60%` (`1.22` log-z / `1.13` raw)** and matching MS 408's empirical effect sizes (`C1 = 2.19`b vs. `2.17`b, `C2 = 0.102`b vs. `0.104`b, `C6 = +9.7` vs. `+10.4`, `C7 = 1.158` vs. `1.100`, `C10 = 1.21x` vs. `1.00x`, `C11 = 0.055` vs. `0.059`, **`C12 Pos-Slot z = +11.5` vs. `+16.4`**, **`C13 Idiom z = +10.3` vs. `+9.1`**, **`Arrow z = +1.16, p = 0.256`**, `3,559` surviving split roots, `U = 0.451`; degrees of freedom audited transparently in `46C`).
- **Four-Transcriber Paleographic Verification of Narrow `,` Gaps & Re-Segmentation Survival (`src/exp47_comma_fusion_resegmentation_and_transcribers.py`)**:
  - **Multi-Paleographer Confirmation (`47A`)**: Across matched `<folio.line>` `@P` loci, independent EVA transcriber **Takahashi (`IT2a-n.txt`, 1999)** read `u + v` as **one single unbroken word** on **`29.11%` (`708 / 2,432`) of `ZL`'s narrow `,` pairs vs. `0.42%` (`117 / 28,148`) of `ZL`'s clear `.` spaces (`70.0x` enrichment, Fisher $p < 10^{-300}$)**. Independently, line word-count deficits (`N_words(ZL_split) - N_words(Transcriber)`) correlate strongly with `ZL`'s `,` count across **all three independent paleographers**: **Takahashi `IT`** (`r = +0.455`, $p = 1.57\times 10^{-197}$, `n = 3,876` lines), **Friedman / First Study Group `FG`** (`r = +0.455`, $p = 1.70\times 10^{-184}$, `n = 3,629`), and **Currier `CD`** (`r = +0.560`, $p = 1.45\times 10^{-163}$, `n = 1,977`)—demonstrating that `,` tracks genuine vellum spacing ambiguity observed across 50+ years of paleography.
  - **Survival of Core Regularities & Clear-Space `or.aiin` Idioms under 100% `,`-Fusion (`47B`)**: Even under **Maximal All-`,` Fusion** (merging all `2,433` `,` gaps so **only unambiguous clear `.` spaces remain**), within-line domino MI (`+0.1777`b vs. wrap `+0.0070`b), selective roots (`3,410` roots, `U = 0.508`), and **supra-domino collocations (`324` types, `z = +7.22, p = 0.0033`) all survive intact**—revealing that `exp36`'s #1 `or aiin` (`54x`) splits almost 50/50 into `28x` narrow-seam `or,aiin` hesitations (`oraiin` jumps `31x -> 57x`) and **`26x` genuine clear-spaced `or.aiin` two-word phrases**.
- **Short Paragraph-Final Lines, `<->` Illustration Cutouts & Visual-Regime Slot Variance (`src/exp48_short_lines_cutouts_and_illustration_slots.py`)**:
  - **Short Paragraph-Final Lines (`3..5` words, `n = 294`, `48A`)**: Interior root-class profiles show no significant global elastic compression over left-to-right truncation (`dLL = +0.00435` b/tok, Wilcoxon $p = 0.278$), **yet terminal `-m` still jumps `13x` on the final word of short mid-page lines (`8.84%` vs. `0.68%` penultimate, Fisher $p = 1.85\times 10^{-6}$)**—indicating that `-m` acts as an entry/line-closing marker even without physical right-margin crowding.
  - **Illustration-Interrupted `<->` Cutouts (`n = 278`, `48B`)**: **`Continuous_1Line_Span` significantly outperforms `Dual_SubLine_Reset` (`dLL = +0.01206` b/tok, Wilcoxon $p = 0.0250$)** while pre-`<->` `-m` stays flat (`2.88%` vs. `1.08%`, $p = 0.222$), demonstrating that scribes planned the 5-slot line frame continuously *across* central plant/nymph drawings.
  - **5-Section Illustration Slot Specialization (`48C`)**: Across MS 408's 5 visual regimes (`Herbal-A, Pharma-A, Herbal-B, Balneo-B, Recipes-B`, folio-permutation $p = 0.0010$), **`Slots 0–2` form a highly invariant grammatical core (`Var = 0.0043–0.0048`), whereas line-closing `Slot 4` exhibits `2.8x` higher cross-section specialization (`0.0132`)**.
- **Adjudicating Meaning on All 14 Gates — Continuous Prose Cipher Failure vs. `14/14` Lossless 15c Apothecary Ledger (`src/exp49_lossless_slot_cipher_14gate_sufficiency.py`)**:
  - **Falsifying Continuous Prose Ciphers (`49A`)**: Even when sequential Celsus *De Medicina* Latin (`100.0%` keyed word recovery) is encrypted with Voynich-identical root+suffix stems and doubly-stochastic detachable domino prefixes (`Cipher_Continuous_Latin_DeNovoArmor`), preserving **continuous sentence order across line breaks fails at `11 / 14` (`Dist_14D = 3.35`, failing `C12 Pos-Slot z = -1.20`, `C4 = -0.11`, `C9 = +0.033`)**.
  - **Constructive Sufficiency of a Meaningful 15c 5-Slot Ledger Cipher (`49B`)**: Conversely, encoding a structured **4-section 15th-century apothecary/herbal ledger** (`[ Rubric | Substance | Preparation | Humoral_Quality | Organ_Use | ... | Closing ]`, **`8.54` bits/token of semantic entropy**, verified **`100.00%` exact token-for-token & line-for-line keyed recovery across all `34,560` tokens** via prefix-disjoint 1-edit homophonic nomenclator pairs) passes **all `14 / 14` simultaneous gates with `Dist_14D = 1.30`** (`C1 = 2.13`b, `C2 = 0.100`b, `C10 = 1.17x`, `C11 = 0.071`, `C12 = +8.8`, `C13 = +10.4`, `Arrow z = +0.65, p = 0.515`). Thus, MS 408's 14 structural gates falsify naive and continuous-sentence ciphers while isolating **two statistically isomorphic 15th-century workshop candidates**: a scale-calibrated procedural slot-morpheme system (`exp46`) vs. a lossless 1-line tabular apothecary/shorthand ledger (`exp49B`).

![Figure 13 — 14D Calibration, 4-Transcriber Narrow-Space Proof, Cutout Mechanics & 14/14 Ledger Cipher](../figures/fig13_exp46_49_calibration_reseg_cutouts_and_ledger.svg)

---

### 15. Non-Adjacent Relational Tie-Breaker, Mahalanobis & Adversarial `Gate 15/16` Critic, Paleographic Doubt Map & The 9-Circle Rosettes Foldout (`exp50`–`exp53`)

- **Intra-Line Non-Adjacent Relational Coupling Tie-Breaker (`src/exp50_relational_slot_coupling_tiebreaker.py`)**:
  - Testing whether MS 408's 1-line records exhibit **non-adjacent relational coupling** (`Substance <-> Organ` across slots) beyond folio topic, 5-slot position, and `Onset/Ending` domino constraints (`500x` exact `(folio, slot_zone, onset_cls, end_cls)`-stratified permutations across `3,341` `@P` lines `>= 6w`):
    - **Short-Span `Lag-2` Skip-1 Coupling vs. Null Long-Range Joins**: Real MS 408 exhibits significant **`Lag-2` skip-1 root coupling (`+0.00678`b excess MI, `z = +3.02, p = 0.0020`, `n = 18,385` pairs)**—exposing a genuine blind spot in independent-slot `Gen_DeNovo_Calibrated_15c_Workshop` (`exp46`: `z = +0.38, p = 0.361`)—**yet drops completely to null at `Lag-3` (`z = +0.25, p = 0.407`) and across `Early Slot (1..2) <-> Late Slot (L-3..L-2)` (`z = +1.31, p = 0.104`)**, whereas a line-wide relational ledger (`PosCtrl_Relational_15c_Apothecary_Ledger`: `Early↔Late z = +1.81, p = 0.042`) and Celsus Latin (`Lag-2 z = +11.87, Lag-3 z = +1.82`) sustain wider dependencies. Thus, supra-domino structure inside a line operates over **local 2–3 word sub-phrases** rather than line-wide `Slot 1 ↔ Slot 4` relational joins.
- **Model-Set-Invariant Mahalanobis 14D Distance & Adversarial `Gate 15 / Gate 16` Critic (`src/exp51_adversarial_gate15_critic_and_bootstrap_dist.py`)**:
  - **Quire-Bootstrap Fixed-Anchor & Shrinkage-Mahalanobis 14D (`51A`)**: Anchoring 14D scaling and covariance **strictly to `B = 28` quire/bifolio-preserving folio-bootstrap resamples of MS 408** (zero dependence on which external candidate models are in [BENCHMARK.md](BENCHMARK.md)) confirms that both `Gen_DeNovo_Calibrated_15c_Workshop` (`Fixed_14D = 2.40`, 95% CI `[2.05, 4.57]`; **`Maha_14D = 2.74`**) and `Cipher_Lossless_15c_5Slot_Apothecary_Ledger` (`Fixed_14D = 2.76`, 95% CI `[2.63, 4.75]`; **`Maha_14D = 3.36`**) lie within MS 408's finite-codex bootstrap band (`95% CI [1.52, 3.53]`) while reducing uncalibrated `exp43` (`Fixed_14D = 6.31`, `Maha_14D = 7.48`) by `> 55%`.
  - **Out-of-Sample Adversarial Critic Discovering `Gate 15` & `Gate 16` (`51B`)**: Training a 5-fold cross-validated L2 linear critic on **`10` strictly non-layout orthographic/ergonomic folio features NOT enforced by `C1`–`C14`** still separates Real MS 408 (`147` folios `>= 80w`) from both `exp46` and `exp49B` at **`CV AUROC = 1.0000`**, automatically pinpointing the exact residual blind spots for next-generation `Gate 15` & `Gate 16` models: **(1) Word-Length Compactness (`word_len_mean = 4.91` chars in MS 408 vs. `9.13` in `exp46` [`d = -12.91`] & `9.76` in `exp49B` [`d = -16.66`])** and **(2) Prefix-over-Suffix 2-Char Entropy Asymmetry (`H1(pre2) - H1(suf2) = +0.59` bits in MS 408 vs. `-0.87` [`d = +5.04`] & `-0.77` [`d = +4.75`], alongside lower medial-gallows density `41.0%` vs. `65.1%–78.6%`)**.
- **Paleographic Glyph-Doubt (`[o:a]`, `?`) Anatomy & `ZL ↔ IT` Confusion vs. `exp17` Morphological `d = 1` (`src/exp52_paleographic_glyph_doubt_and_confusion_map.py`)**:
  - **Physical & Ergonomic Doubt Map (`52A`)**: Across `ZL3b-n.txt`'s `838` `[x:y]` bracketed character hesitations + `?` uncertainties (led by **`a↔o [141x]`**, **`r↔s [91x]`**, **`o↔y [42x]`**, **`ch↔ee [24x]`**), glyph doubt spikes **`2.2x` on the right-margin final word `L-1` (`4.03%` vs. `1.85%` interior, Fisher $p = 2.31\times 10^{-16}$)** and **`1.75x` on word-final characters (`0.68%` vs. `0.39%` medial, $p = 1.34\times 10^{-10}$)**—yet shows **zero within-folio Top-vs-Bottom rise (`1.97%` vs. `2.07%`, Wilcoxon $p = 0.204$, `n = 77` folios)**, indicating independently that `exp30A`'s top-to-bottom lexical narrowing is **not** handwriting degradation down the leaf.
  - **Disentangling Paleographic Confusion from `exp17` Cross-Line `d = 1` Variants (`52B`)**: Comparing `1,107` matched `ZL ↔ IT` `d = 1` human paleographic disagreements against `5,315` clean adjacent-line `d = 1` pairs (`exp17` domain) shows that human misreadings are **`83.5%` same-length substitutions (`SUB:a↔o [301x]`, `SUB:r↔s [133x]`) and only `16.5%` length-changing INDELs**, whereas MS 408's cross-line `d = 1` priming is **`56.7%` length-changing INDELs (`INDEL:+e [679x]`, `INDEL:+d [620x]`, `INDEL:+q [414x]`, `INDEL:+i [302x]`, Fisher $p = 2.43\times 10^{-140}$, edit-vector cosine `0.329`)**—ruling out transcription noise as the source of `exp17`.
- **Pinpoint Structural & *Vorlage* Bridge Diagnosis of the 9-Circle Rosettes Foldout (`Quire N`: `<fRos>` + `f85r1–f86v6`, `src/exp53_rosettes_foldout_structural_diagnosis.py`)**:
  - **Blind Protocol Conformance on `<fRos>` (`53A`)**: Parsing all 7 panels of `Quire N`—including the non-numeric **`<fRos>` 9-rosette map face (`Scribe 4`, `155` clean loci, `528` tokens, skipped by standard `<f\d+[rv]>` prose regexes in `exp1`–`exp52`)** alongside `f85r1–f86v6` (`Scribe 2`, `1,602` scored `@P` tokens)—shows that non-Quire-N prose **blindly predicts Quire-N's 5-slot line template (`r = +0.678`, OOS gain `+0.0137` b/tok)**, Quire-N `@P` prose obeys strong within-line domino MI (`+0.2683`b, $p = 0.0010$) with **complete mid-paragraph line-wrap reset (`+0.0081`b, $p = 0.423$)**, **`<fRos>` map/ring streams obey strong within-locus domino MI (`+0.1578`b, $p = 0.0010`)**, and `41.6%` (`n = 173`) of Quire-N narrow `,` gaps fuse into `>= 2x` clear words.
  - **Botanical/Balneological *Vorlage* Bridge Overriding Scribe Hand (`53B`)**: Even though `<fRos>` was penned by **`Scribe 4`** (otherwise the Astronomical/Zodiac hand), medium/rare peeled-stem (`2 <= F <= 60`) affinity links **both `<fRos>` (`16.98%` Jaccard, folio-permutation $p = 0.00067$; runner-up `Balneo-B` `14.17%`, ahead of `Astro/Cosmo` `13.24%`) and `Quire-N` surrounding prose (`25.74%`, $p = 0.0020$; runner-up `Recipes-S` `24.73%`, `Balneo-B` `23.56%`) most strongly to `Herbal-B`**—extending `exp31A`'s "*Vorlage* beats Scribe" principle directly to MS 408's central 9-circle Rosettes map.

![Figure 14 — Relational Tie-Breaker, Mahalanobis & Gate-15 Critic, Paleographic Doubt Map & Rosettes Foldout](../figures/fig14_exp50_53_relational_critic_doubt_and_rosettes.svg)

---

### 16. The 17-Gate Compact (`~5c`) Rematch, Nonlinear LZMA Compression, `@L` Diagram Labels & 206-Folio Out-of-Sample Prediction (`exp54`–`exp57`)

- **17-Gate Expansion (`C15–C17`) & Compact `~5`-Char Adversarial Rematch (`src/exp54_compact_17gate_adversarial_rematch.py`)**:
  - Formalizing `exp50` & `exp51B`'s blind spots as **`C15` Word-Length Compactness (`[4.30, 5.60]`c)**, **`C16` Prefix > Suffix 2-Char Entropy (`[+0.15, +1.15]`b) & Medial Gallows `<= 52%`**, and **`C17` Short-Span `Lag-2` Coupling (`z >= +2.00`, `|Early↔Late z| <= 2.20`)** drops legacy `exp46` and `exp49B` to `14 / 17`.
  - Redesigning both hypotheses with a **strictly prefix-free mixed 1/2-char detachable domino onset code (`{o, d, y, l}` + `{qo, ch, sh, ke}` + `{po, fo, pa, fa}`)**, compact `2–3`c low-$H_2$ digraph cores, `1–2`c endings, `1`-char tabular particles, and `pos 1 -> pos 3` `Lag-2` sub-phrases demonstrates that:
    1. **`Cipher_Compact_Lossless_15c_Ledger` passes all `17 / 17` empirical gates simultaneously** (`H2 = 2.31`b, **`Len = 5.58`c**, `ΔH(pre2-suf2) = +0.24`b, `Gal = 35.5%`, `PosSlot z = +36.95`, `Idiom z = +7.38`, `Arrow z = -1.12 [p = 0.272]`, `Lag-2 z = +2.29 [p = 0.0133]` vs. `Early↔Late z = -0.92`), while achieving **`100.00%` exact token-for-token & line-for-line keyed recovery across `29,933` tokens (`6.56` bits/token semantic entropy)** and reducing worst-feature adversarial `|Cohen's d|` by **`> 83%` (`16.66 -> 2.83`)**.
    2. **Zero-vocabulary `Gen_DeNovo_Compact_15c_Workshop`** (AST-verified zero MS 408 files/words) passes **`16 / 17` gates** (`Len = 5.26`c, `ΔH = +0.56`b, `Lag-2 z = +4.11`, `Max |d|` cut `12.91 -> 3.49`, missing only `C14 Arrow z = +6.46` due to short-stem prefix–root coupling).
    3. **Candidate `Gate 18` (`54B`)**: Even at `17 / 17`, the out-of-sample adversarial linear critic (`AUROC = 0.9984`) transparently surfaces the next micro-constraint: **`line_final_len_drop_chars`**—in Real MS 408 (`exp30B`), `L-1` words **shrink (`-0.24`c)** because `-m` replaces/truncates endings rather than appending `+m` onto full words.
- **Nonlinear Algorithmic Compression (`zlib`, `bz2`, `lzma`) & Multiscale Shuffle Audit (`src/exp55_nonlinear_compression_and_shuffle_audit.py`)**:
  - Across strictly length-matched `140,000`-byte streams, **MS 408 (`LZMA = 2.392` bpc, `BZ2 = 2.300` bpc)** shows **small cross-line order compressibility (`LineOrd Δ = +0.0047` bpc, half of Celsus Latin's `+0.0090` bpc)**—ruling out hidden long-range multi-line algorithmic cipher repeats—while concentrating `95%` of supra-lexical redundancy **strictly inside individual lines (`WordOrd Δ = +0.0863` bpc, `z = +50.4`)** and internal word morphology (`Morph Δ = +1.366` bpc), closely matched by both compact 15c models (`WordOrd Δ = +0.0829` & `+0.0819` bpc; 4-scale L2 distance `0.21` vs. Latin `0.31`).
- **Complete Non-Prose `@L` Diagram-Label Anatomy — Zodiac `294` Nymphs (`@Lz`) & Pharma Jars (`@Lc`) vs. Plants (`@Lf`) (`src/exp56_zodiac_nymphs_and_pharma_jar_labels.py`)**:
  - **Zodiac `@Lz` Nymph/Star Labels (`n = 294` across `12` medallions, `56A`)**: Clockwise adjacent nymph labels exhibit **significant `d <= 1` 1-edit priming (`17` vs. `7.7` null, `z = +3.59, p = 0.0020`; 4-char stem `z = +2.96, p = 0.0087`)** alongside `73.1%` hapax uniqueness (vs. `51.5%` matched `@P` prose) and null within-sign stem localization (`+0.11%, p = 0.187`).
  - **Pharmaceutical `@Lc` Apothecary Jars (`n = 36`) vs. `@Lf` Botanical Parts (`n = 189`) on Identical Currier-A Pages (`56B`)**: `@Lc` container labels are **significantly longer (`6.94`c vs. `5.79`c, Mann–Whitney $p = 4.19\times 10^{-5}$)**, carry **4x fewer `-r/-l` endings (`8.3%` vs. `31.2%`, Fisher $p = 0.00396$)**, and share **only `16.7%` of their peeled stems with `@P` body prose** (vs. `59.8%` for `@Lf` plants, `61.6%` `@Lz`, `62.2%` `@Ls`, and `85.5%` `@Ln` Balneo nymphs)—isolating `@Lc` jar headers as a distinct compound morphological register.
- **206-Folio Out-of-Sample Joint Lexical & Generative Predictive Stack (`src/exp57_heldout_folio_joint_prediction.py`)**:
  - In zero-leakage 5-fold cross-validation across all `206` `@P` folios (`34,826` unseen tokens), held-out peeled-stem cross-entropy drops monotonically with **Currier Dialect (`9.425 -> 9.119` b/stem)**, **Section *Vorlage* (`9.058` b/stem, Wilcoxon $p = 3.01\times 10^{-15}$)**, **Scribe (`9.032`)**, and **strictly opposite-leaf conjoint bifolio partners (`9.030 -> 9.001` b/stem across `198` folios, excluding same-leaf recto/verso, Wilcoxon $p = 4.40\times 10^{-7}$)**, while our normalized open-vocabulary factored word stack achieves **`+0.313` bits/word out-of-sample gain (`M0 = 11.775 -> M4 = 11.462`, Wilcoxon $p = 7.28\times 10^{-35}$)**.

![Figure 15 — Compact 17-Gate Rematch, Nonlinear LZMA Redundancy, @L Labels & 206-Folio OOS Prediction](../figures/fig15_exp54_57_compact_17gate_lzma_labels_and_oos.svg)

---

### 17. Multimodal `v3.0`: Primary RGB Scan Pixels × Peeled Stems Across `132` Illustrated Folios (`exp58`–`exp59`)

- **Deterministic Primary Scan Computer-Vision Dataset (`src/extract_ms408_visual_descriptors.py` $\to$ `data/ms408_folio_visual_descriptors.json`)**:
  - Extracts parchment-normalized **16D botanical/pigment features** (`blue, red/crimson, green foliage, morphologically-opened dark root umber, 3-zone vertical canopy/stem/root anatomy, leaf-edge serration, root branching complexity, polychromatic hue entropy`) and **32D spatial opponent-color & edge patch embeddings** directly from `132` verified 1-to-1 single-leaf RGB scans (`112` Single-Plant Herbals + `20` Single-Scribe `Quire 13` Balneological pages) in the public-domain 213-stream Yale Beinecke MS 408 facsimile PDF (SHA-256 pinned in `data/SHA256SUMS.txt`).
- **6,216-Pair Herbal Visual-to-Stem Mantel Hierarchy & Confound Collapse (`src/exp58_multimodal_herbal_visual_mantel.py`)**:
  - **Exposing the Naive Multimodal Trap (`58A`)**: Across all `112` single-plant Herbal scans (`6,216` pairs), an **uncontrolled naive Mantel test** yields an apparently strong positive correlation between plant scan pixels and peeled-stem TF-IDF similarity (`16D`: **`r = +0.0714, z = +5.70, p = 0.0004`**; `32D`: **`r = +0.0511, z = +4.25, p = 0.0016`**).
  - **Collapse under Strict Dialect + Scribe + Quire Control (`58A`–`58B`)**: Permuting strictly within `(Currier_Lang, Davis_Scribe)` cuts the correlation to marginal (`16D z = +1.87, p = 0.0392`; `32D z = +1.26, p = 0.105`; `Slot-4` closing stems `z = +0.79, p = 0.217`), and controlling for **Quire batch (`Cross-Quire Same Dialect+Scribe`) reduces it to statistical null (`r = +0.0545, p = 0.0848`)**, while the **Top-20 Pixel Visual Twins** (`same dialect+scribe, different sheet`) share no excess rare peeled stems over background (`5.06%` vs. `4.48%`, permutation **`p = 0.244`**)—extending `exp25B`'s 11-pair human twin falsification (`p = 0.655`) across all `6,216` computer-vision pairs.
- **Physical Currier A/B Red-Pigment Shift, 684-Test BH-FDR Grid & Quire-13 Balneo Pools (`src/exp59_multimodal_pigment_root_and_balneo_grounding.py`)**:
  - **Why Naive Mantel Spiked — Physical Vellum Palette Divergence (`59A`)**: Directly on the primary RGB scans, **Currier-B / Scribe-2 Herbal illustrations (`n = 24`) carry `+51%` more red/crimson pigment (`4.06%` vs. `2.69%`, Mann–Whitney $p = 0.00588$)** than Currier-A / Scribe-1 Herbals (`n = 87`, while green foliage is identical at `3.45%` vs. `3.23%`, $p = 0.900$)—demonstrating a physical workshop palette shift between the A and B production batches.
  - **684-Test Stratified Trait × Stem Scan & Quire-13 Natural Experiment (`59B`–`59C`)**: Across `6` botanical visual traits × `114` peeled stems (`684` tests), `13` pairs show uncontrolled raw `p < 0.005`, **yet `0 / 684` survive `(Dialect + Scribe)`-stratified BH-FDR < 0.05 (`best q = 0.342`)**; likewise, inside **single-scribe `Quire 13` Balneological (`19` Scribe-2 Currier-B pages**, green water-pool coverage `0.00%–6.86%`), pool color vs. peeled-stem Mantel is completely null (**`r = -0.112, p = 0.778`**). Thus, macro-section exemplars (*Vorlagen*) govern vocabulary while individual page illustrations decouple from prose stems—matching medieval workshop copying from text exemplars onto pre-illustrated bifolia.

![Figure 16 — Multimodal v3.0: Herbal Pixel-to-Stem Mantel Collapse & Pigment/Pool Grounding Audit](../figures/fig16_exp58_59_multimodal_pixels_and_pigments.svg)

---

### 18. Paint-Stripped Ink-Shape Mantel & Weber Photometry, Pharmaceutical Multimodal Roles, Historical Genre/Abjad Controls + Quire `LOQO`, and `Gate C18` (`18/18`) Split-Codex Rematch (`exp60`–`exp63`)

- **Paint-Stripped `24D` Botanical Ink-Shape Mantel & Physical Text-Ink Weber Photometry (`src/exp60_ink_only_silhouette_and_optical_contrast.py`)**:
  - **Erasing Polychrome Paint Batch Confounds (`60A`)**: Because `exp59A` uncovered a `+51%` Currier-B red-paint increase (`post-hoc colorist batching`), we strip `100%` of RGB hue channels (`blue/red/green` collapsed into colorless binary silhouette + non-prose pen-ink outlines, represented by `8` radial contour sectors, `8` unsigned `HOG` orientation bins, and `8` aspect/solidity/taper ratios) across all `112` Herbal scans (`6,216` pairs). Even on pure monochrome shape, naive Mantel (`r = +0.0439, z = +3.46, p = 0.0044`) drops to non-significance under `(Dialect, Scribe)` stratification (**`z = +1.13, p = 0.1340`**) and **collapses to zero cross-quire (`r = +0.0167, z = +0.10, p = 0.4534`)**, while Top-20 Pure Shape Twins share `3.97%` vs. `4.49%` background rare stems (`p = 0.7185`).
  - **Physical Text-Ink Weber Contrast & Recto/Verso `[x:y]` Symmetry (`60B`)**: Across `123` single-leaf scans with `>= 4` full-span prose bands outside a `13x13` illustration halo, local inter-glyph Weber ink contrast shows **no right-margin fading (`L-1 - Mid = +0.32%`, paired Wilcoxon $p = 0.3388$)** and **no top-to-bottom page fading (`Bottom - Top = -0.11%`, $p = 0.8677$)**. Moreover, Zandbergen/Landini `[x:y]` reading doubts at `L-1` spike identically on **Rectos (`3.47%` vs. `1.54%`, `2.25x`, outer fore-edge on right)** and **Versos (`3.46%` vs. `1.57%`, `2.21x`, inner binding gutter on right; Recto-vs-Verso Fisher $p = 1.0000$)**—ruling out quill ink depletion and spine-gutter shadow, and isolating right-margin glyph crowding as the physical driver of `L-1` ambiguity.
- **Pharmaceutical Container (`@Lc`) vs. Plant-Part (`@Lf`) Multimodal Scan & Co-Occurrence Audit (`src/exp61_pharma_jar_plant_cooccurrence_and_scans.py`)**:
  - **Section-Register Sharing Without Page/Row Indexing (`61A`)**: Across `15` `$I=P` Pharmaceutical folios with `@Lf` + `@P` (`29` paired row-recipe tiers), although `59.8%` of `@Lf` stems appear in `@P` prose globally (`peaking at 33.54% in line-closing Slot 4`), **same-folio `@Lf -> @P` stem matching (`17.73%`) is indistinguishable from cross-folio shuffled null (`17.69%`, `z = +0.02, p = 0.5494`; paired row-tier `11.36%` vs. `10.79%`, `p = 0.3758`)**—extending the workshop decoupling result of `exp58`–`exp60` to Section `$I=P`.
  - **Single-Leaf Pharma Scan Tiers & Zero-Leakage `LOFO` Role Prediction (`61B`–`61C`)**: Across `15` horizontal tiers on the `5` non-foldout `$F=a/b` Pharmaceutical scans (`f88r, f99r, f99v, f100r, f100v`), scan root-vs-leafy `@Lf` morphology shows `min BH-FDR q = 0.254` (`archival f88r roots vs. f89 complete plants min q = 0.0315`), while pure word-internal morphology predicts **unseen-folio `@Lc` Containers (`n = 36`) vs. `@Lf` Plant Parts (`n = 203`)** under Leave-One-Folio-Out (`LOFO`) cross-validation at **`AUROC = 0.6756` (`perm p = 0.0004`)**.
- **Historical Medieval Genre/Abjad Controls on 17 Gates & Strict Leave-One-Quire-Out (`LOQO`) Group CV (`src/exp62_medieval_formulaic_abjad_controls_and_quire_cv.py`)**:
  - **Realistic Medieval Pharmacopoeia, Abjad & Cappelli Controls (`62A`)**: Reorganizing unencrypted medical Latin (`De Medicina`) into **4-register, 1-line-per-entry formulaic pharmacopoeia clauses** raises gate passage from `3 / 14` (continuous prose) to **`11 / 17` (`9 / 14`)** (`Control_Medieval_1Line_Latin_Pharmacopoeia`), alongside **`9 / 17`** for **Cappelli-abbreviated 1-line recipes** (`4.26`c) and **`7 / 17`** for a **proclitic consonant-skeleton medical abjad** (`3.50`c). Crucially, all three remain cleanly separated from MS 408 on conditional character entropy (`C1`: `3.06–3.22`b vs. `[1.85, 2.45]`b), self-valence reduplication (`C4 = 0.00..+0.12`), cross-line `d = 1` priming (`C6`), `Line 1` header hapaxes (`C8`), Rényi-2 symmetry (`C14`), and `Lag-2` locality (`C17`).
  - **Strict `LOQO` Group Cross-Validation (`62B`)**: Holding out **entire MS 408 quires (`16` independent `@P` quires, zero same-quire or conjoint folios in training)** and fitting both the stem peeler and generative word stack (`M0 -> M4`) strictly on the remaining `15` quires improves out-of-sample cross-entropy on **`16 / 16` held-out quires (`+0.247` bits/word, exact quire-level Wilcoxon $p = 1.53\times 10^{-5}$; inline Domino step $p = 1.53\times 10^{-5}$)**.
- **Formalizing `Gate C18` (`-m` Suffix Truncation) & Strict Split-Codex (`Odd -> Blind Even Quires`) `18 / 18` Rematch (`src/exp63_gate18_m_truncation_and_split_codex_auroc.py`)**:
  - Replacing additive `+ "m"` at `L-1` with **bijective `2–3` char `-m` closing allomorphs** plus deterministic `1`-char right-margin onset compression formalizes **Gate `C18` (`line_final_len_drop_chars` in `[-0.55, -0.04]`c, `-m >= 8%`)**: **both** AST-verified Voynich-free `Gen_DeNovo_Gate18_15c_Workshop` **and** `100.00%`-lossless `Cipher_Gate18_Lossless_15c_Ledger` (`29,933` tokens, `6.56` bits/token semantic entropy; constructed as an isomorphic surface pair at `seed=5402`) clear **all `18 / 18` gates simultaneously** (`Len = 5.45`c, `L-1 Drop = -0.125`c, `-m = 22.4%`, `|Arrow z| = 0.94 / 0.97`, matching Blind Held-Out Even Quires `18 / 18`).
  - Under strict **Odd-Quire (`8Q` train) $\to$ Blind Even-Quire (`8Q` unseen test)** adversarial evaluation (`63B`), worst-feature out-of-quire `Max |Cohen's d|` drops **`86.3%` across model generations (`13.02` in `v2.5` $\to$ `3.48` in `v3.0` $\to$ `1.79` in `v3.1`)**, while `Blind AUROC = 0.9995` transparently identifies within-folio word-length dispersion (`word_len_std`: `1.75`c vs. `1.99`c) as the next micro-structural residual.

![Figure 17 — Paint-Stripped Ink Mantel & Weber Contrast, Pharma Multimodal Roles, Medieval Genre Controls/LOQO & Gate-18 Split-Codex Showdown](../figures/fig17_exp60_63_ink_pharma_controls_and_gate18.svg)

---

### 19. Copying-Error Forensics, Zero-Width-Leakage Line-Margin Sync, Cross-Section Tie-Breakers & Inverse HMM, Blind Functional Root Roles, and `DINOv2-ViT-S/14` Part-Crop Audit (`exp64`–`exp68`)

- **Scribal Copying-Error Forensics: Vertical Eyeskip (*Homoeoteleuton*) & Exact-Repeat Dittography (`src/exp64_copying_error_forensics_eyeskip_and_dittography.py`)**:
  - **Absence of Vertical Multi-Word Eyeskip (`64A`)**: Across `2,886` interior adjacent line pairs, when a word on line $k+1$ echoes a horizontally aligned word (`|dx| <= 0.15`) on line $k$, `d <= 1` similarity on the immediately following word (`6.58%`, `138 / 2,099`) does not exceed horizontally distant (`|dx| >= 0.35`) anchors (`5.77%`, `98 / 1,698`, Fisher $p = 0.3117$) and matches `Gen_DeNovo_Gate18` (`4.73%` vs. `4.41%`, $p = 0.8240$), ruling out classic exemplar-copying vertical eyeskip.
  - **Clean Deliberate Reduplication vs. Accidental Scribal Dittography (`64B`)**: Adjacent exact word repeats (`w_i == w_{i+1}`, `n = 236`) exhibit **`4.5x` fewer** Zandbergen/Landini `[x:y]`/`?` paleographic doubts than non-repeated adjacent pairs (**`0.85%` vs. `3.82%`, Odds Ratio `= 0.215`, Fisher $p = 0.00971$**), while doubtful interior tokens show *lower* vertical `2`-char suffix echo with the line above (`10.79%` vs. `17.12%`, $p = 0.00241$).
- **Zero-Width-Leakage Line-by-Line Image×Text Margin Synchronization (`src/extract_ms408_line_margins_and_dinov2.py`, `src/exp65_line_by_line_margin_slack_and_truncation.py`)**:
  - **Out-of-Loop Horizontal Line-Width Validation**: Matching IVTFF `@P` lines to horizontal ink bands across `26` unobstructed single-leaf prose scans using **only** left-interior (`18%..52%`) vertical row peaks and autocorrelation line pitch (zero horizontal width or right-margin input) yields **`Spearman r = +0.4400` ($p = 1.64\times 10^{-58}$) across all `1,211` lines** and **`r = +0.5378` ($p = 2.20\times 10^{-40}$) across `521` validated synced lines (`11` pages with `r >= 0.40`)**, with paragraph-ending lines leaving `33.66%` blank right parchment vs. `15.75%` on mid-paragraph lines ($p = 2.34\times 10^{-22}$).
  - **`-m` Shortening & Narrow `,` Gaps Decouple from Physical Right-Margin Squeeze (`65A`–`65B`)**: Strictly on mid-paragraph interior lines (`n = 388`), `-m` lines (`n = 96`) and non-`-m` lines (`n = 292`) leave **indistinguishable physical right-margin slack (`16.31%` vs. `15.57%`, Mann–Whitney $p = 0.1256$, paired within-folio Wilcoxon $p = 0.8984$)**, and on wide-open slack lines (`>= 35%` blank right parchment remaining, `n = 99`), `-m` still occurs at `13.13%` with **`-m` final words remaining `-1.02` chars shorter than non-`-m` words (`4.77` vs. `5.79`c, $p = 0.0220$)**. Likewise, mid-paragraph lines carrying late narrow `,` gaps (`n = 143`) show no tighter right-margin slack (`15.43%` vs. `15.94%`, paired Wilcoxon $p = 0.3188$) or end-of-line stroke crowding ($p = 0.8651$).
- **Multi-Seed `18`-Gate Audit, Cross-Section Stem-Pair Tie-Breaker & Unsupervised Inverse Latent-Slot HMM (`src/exp66_breaking_18gate_tie_and_latent_bottleneck.py`)**:
  - **Multi-Seed Sampling & Word-Length Calibration (`66A`)**: Across `5` consecutive uncherry-picked seeds (`6601..6605`) independent of `Cipher_Gate18` (`seed=5402`), `Gen_DeNovo_Gate18` averages **`17.00 / 18` gates (`[17, 17, 17, 18, 16]`, hitting full `18 / 18` independently at `seed=6604`)**, reflecting expected two-sided `2`-sigma sampling variance on null-band gates `C14` and `C17b`, while `Gen_CompactLen18_DeNovo` (`5.32`c, AST-verified zero MS 408 words) trims blind Even-Quire `Max |Cohen's d|` to **`1.72`**.
  - **Breaking the Global Codebook Tie & Solving the Inverse Slot Bottleneck (`66B`)**: Learning top enriched non-adjacent (`|i - j| >= 2`) peeled-stem pairs in Odd Quires and testing strictly on **different thematic sections** of Blind Held-Out Even Quires yields **`4.341x` enrichment (`z = +15.49, p = 0.00200`)** on `Control_Global_CrossSection_Ledger`, whereas **Real MS 408 shows `1.060x` (`z = +1.10, p = 0.14770` null)** alongside `Gen_CompactLen18_DeNovo` (`0.860x, p = 0.7784`) and `Cipher_Gate18_SectionLocal_Ledger` (`1.282x, p = 0.1058`), ruling out a codex-wide cross-section relational codebook. Fitting an **unsupervised `K = 6` Baum-Welch HMM** on Odd Quires with zero positional labels recovers MS 408's forward-minus-reverse line log-likelihood asymmetry on Blind Even Quires (**`+0.3390` bits/line, `58.4%` forward-preferred lines, Viterbi slot monotonicity `r = +0.1488`, $p < 10^{-30}$**).
- **Blind Odd-to-Even Quire Functional Root-Role Prediction & 4-Transcriber Stability (`src/exp67_functional_root_roles_and_transcriber_stability.py`)**:
  - **Out-of-Quire Role Generalization & Late-Nominal `@L` Alignment (`67A`)**: Clustering `236` Odd-Quire peeled stems purely from `@P` distributional profiles (`k = 5` ordered roles `R0..R4`) predicts **Blind Held-Out Even-Quire stem positions across `227` stems at `Spearman r = +0.6422` ($p = 8.70\times 10^{-28}$, `5,000x` permutation $p = 0.00020$)** with **`80.58%` non-decreasing interior role transitions**. On unseen Even Quires, **`82.5%` (`47 / 57`) of `@L` diagram/pharma label hits fall in late/closing nominal roles (`R3 + R4`, with `0` hits in `R0` paragraph openers)**, falsifying the hypothesis that `@L` labels derive from paragraph-opening header stems.
  - **Multi-Alphabet Stability Across `ZL`, `IT`, `FG` & `CD` (`67B`)**: Running the identical alphabet-agnostic peeler + `k = 5` role induction independently inside EVA (`ZL`, `IT`), Friedman First Study Group (`FG`), and Currier 1970s (`CD`) yields **mean pairwise folio role-profile `Pearson r = +0.7622`** and **mean exact-token role `Spearman r = +0.5939`** across all `6` transcriber pairs (`p < 10^{-300}`).
- **Second-Generation Multimodal Audit: `DINOv2-ViT-S/14` Whole-Leaf vs. Botanical Part Crops & Page-Clustered Pharma Tiers (`src/exp68_dinov2_foundation_and_part_crops_audit.py`)**:
  - **Whole-Leaf Null vs. Localized Root & Foliage Cross-Quire Signal (`68A`)**: Using self-supervised **`DINOv2-ViT-S/14` (`facebookresearch/dinov2`, Rank-64 exact SVD preserving `r = 0.9981..0.9987` of 384-D pairwise cosines)** across `112` Herbal scans (`6,216` pairs; `3,380` cross-quire same-dialect/same-scribe pairs), **whole-leaf `DINOv2` collapses cross-quire (`r = +0.0447, p = 0.2023`; partialing out text length & illustration area `r = +0.0431, p = 0.2403`)**, replicating `exp58` and `exp60A`. By contrast, localized **`root_rhizome_crop` (`r = +0.0762, p = 0.0016`; layout-partial `r = +0.0756, p = 0.0016`)** and **`foliage_leaf_crop` (`r = +0.0641, p = 0.0036`; layout-partial `r = +0.0627, p = 0.0072`)** retain modest (`< 1%` pairwise variance) cross-quire visual-to-stem covariance, while Top-20 `DINOv2` `canopy_blossom_crop` twins (`same dialect+scribe, non-conjoint`) share excess rare stems (`Jaccard = 0.0535` vs. `0.0341`, $p = 0.0040$).
  - **Page-Clustered Pharmaceutical `15`-Tier `DINOv2` Audit (`68B`)**: Across the `15` horizontal plant-row tiers on `f88r, f99r, f99v, f100r, f100v`, `DINOv2` plant-row embeddings classify root-dominant vs. leafy tiers out-of-folio at **`LOFO AUROC = 0.8600`**, yet cross-folio `DINOv2` plant-row similarity vs. `@Lf` label similarity is completely null under **exact `120`-permutation (`5`-folio) page-clustered block permutations (`r = -0.1013, p = 0.7333`)**.

![Figure 18 — Copying Forensics, Line-Margin Sync, Cross-Section Tie-Breakers/HMM, Blind Functional Root Roles & DINOv2 Part-Crop Audit](../figures/fig18_exp64_68_forensics_margins_roles_and_dinov2.svg)

---

### 20. Hue- & Prose-Erased `DINOv2` × Stem Roles, 5-Scribe `LOSO` & `K`-Free Role Generalization, Terminal `-m/-g` Flourish Doubts, and HMM `MDL` / Hungarian Stability (`exp69`–`exp72`)

- **Grayscale & Prose-Erased `DINOv2` Dissection + `Exp67 × Exp68` Role Bridging (`src/exp69_dinov2_grayscale_and_role_bridging.py`)**:
  - **Eliminating Residual Color Confounds (`69A`)**: Desaturating all `112` Herbal `root` and `foliage` crops to single-channel luminance (`L -> (L,L,L)`, `RGB↔Gray` pairwise cosine $r = 0.906$ / $0.922$) before `DINOv2-ViT-S/14` leaves the layout-partialed cross-quire correlation intact (`root_gray`: **`r = +0.0807, p = 0.0004`**; `foliage_gray`: **`r = +0.0618, p = 0.0104`**), ruling out residual polychrome pigment leakage (`exp59A`).
  - **Role Decomposition & Flanking-Prose Texture Resolution (`69B`–`69C`)**: Splitting `@P` stems by `exp67`'s functional roles shows **`R3–R4` late/closing nominal stems (the exact layer hosting `82.5%` of `@L` botanical labels) have zero correlation with `DINOv2` root or foliage crops (`r = -0.0195, p = 0.8561` and `r = -0.0152, p = 0.7893`)**, whereas `100%` of the rectangular crop signal sits in `R0–R2` frequent operator/medial stems (`r = +0.0795, p = 0.0004`). Masking out non-illustration `@P` prose pixels around the narrow plant stalk/root with flat median parchment **halves `r` (`+0.0807 -> +0.0410, p = 0.0252` on root; `+0.0618 -> +0.0415, p = 0.0300` on foliage)**, and strict Leave-One-Quire-Out (`LOQO`) within-quire stem retrieval from prose-erased `DINOv2` embeddings is statistically null (**`+0.00382`, Wilcoxon $p = 0.1605$** across `105` folios)—demonstrating that roughly half of `exp68A`'s `r = +0.076` reflected `DINOv2` reading adjacent `@P` handwriting texture rather than botanical species/organ semantics.
- **Leave-One-Scribe-Out (`LOSO`) Transfer Across All 5 Scribes & Zero-5-Slot-Assumption Audit (`src/exp70_cross_scribe_loso_and_open_closed_roles.py`)**:
  - **Cross-Scribe Universality (`70A`)**: Holding out each of Davis's (2020) **five scribal hands (`S1`–`S5`)** completely from commutation peeling and role clustering yields significant blind positional role prediction on **all `5 / 5` unseen human scribes** (`Scribe 1`: `r = +0.5325, p = 1.89e-15`; `Scribe 2`: `r = +0.5599, p = 2.22e-20`; `Scribe 3`: `r = +0.5330, p = 8.49e-19`; `Scribe 4`: `r = +0.5210, p = 9.45e-4`; `Scribe 5`: `r = +0.4941, p = 3.86e-5`; **`mean LOSO r = +0.5281`**, `78.4%–84.2%` non-decreasing transitions).
  - **`K`-Free Continuous & Top-50-Deleted Robustness (`70B`)**: Predicting Blind Even-Quire stem positions directly from **unclustered Odd-Quire continuous mean position (zero K-means, zero 5-slot assumption)** raises accuracy to **`Spearman r = +0.7564` ($p = 3.58\times 10^{-43}$, `Pearson r = +0.7974`)**; deleting the **Top-50 most frequent Odd-Quire stems** (`n = 176` medium/low-frequency stems remaining) preserves **`Role r = +0.6433` ($p = 6.12\times 10^{-22}$) and `Continuous r = +0.7492`**; and sweeping `K = 3..8` maintains `r = +0.489..+0.652` across every cluster count (peaking at `K = 5`).
- **Physical Right-Margin Slack vs. Cursive `-m/-g` Closing Flourish `[x:y]` Doubts (`src/exp71_margin_double_dissociation_m_vs_doubt.py`)**:
  - Testing `[x:y]` / `?` paleographic reading doubts directly on `exp65`'s `521` validated synced scan lines (`388` mid-paragraph interior lines) shows that **late-line `[x:y]` doubts (`15.92%` right-margin slack) do not occur on physically tighter right-margin lines than clean lines (`15.73%`, Mann–Whitney $p = 0.3865$, paired within-folio Wilcoxon $p = 0.5000$)**, while local end-of-line stroke transitions are elevated (`8.09` vs. `7.52` per `100px`, $p = 0.0559$).
  - Across all `4,093` `@P` lines in MS 408 (`71C`), `L-1` reading doubts concentrate **`1.91x` higher on line-final `-m / -g` closing words (`6.49%` [`47 / 724`] vs. `3.50%` [`118 / 3,369`] on other `L-1` words, Fisher $p = 0.00052$, vs. `1.55%` on interior words)** and remain elevated (`2.62%`) even on short `2–5` word paragraph-ending lines with wide-open blank parchment—revising `exp60B` by showing that `L-1` `[x:y]` ambiguity stems from cursive record-closing flourishes rather than hitting the physical page edge.
- **Unsupervised HMM State-Count (`K = 2..12`) MDL Competition & Multi-Seed Hungarian Reproducibility (`src/exp72_hmm_state_competition_and_mdl_elbow.py`)**:
  - Sweeping `K = 2, 3, 4, 5, 6, 8, 10, 12` in unsupervised Odd-Quire Baum-Welch EM (`72A`) selects **MDL/BIC-optimal state count $K^* = 6$ on `Voynich_MS408_Real`** (using sparse Zipf-effective emission degrees of freedom `K * 45`, reported alongside unpenalized held-out Even-Quire cross-entropy optimum `K = 6` vs. $K^* = 10$ on `Control_Medieval_1Line_Latin_Pharmacopoeia`, while `K = 12` overfits MS 408 at `-0.0014` b/tok), with explicit Fixed 5-Slot (`+0.0373` b/tok, `Fwd-Rev +0.34` b/line) and Stem Bigram Markov (`+0.0485` b/tok) capturing complementary positional and adjacent-collocation structure on Blind Even Quires.
  - Across `5` independent random Dirichlet EM initializations (`10` seed pairs, `72B`), exact Hungarian state alignment yields **mean emission cosine similarity `= 0.7986` (`K = 5`) and `0.7940` (`K = 6`)**, with Blind Even-Quire forward-minus-reverse asymmetry positive on **all `5 / 5` seeds (`+0.5596 ± 0.1102` bits/line at `K = 6`; `+0.2976 ± 0.1422` at `K = 5`)**.

![Figure 19 — Grayscale & Prose-Erased DINOv2 × Roles, 5-Scribe LOSO, Margin Flourish Doubts & HMM MDL Competition](../figures/fig19_exp69_72_grayscale_roles_loso_flourish_and_mdl.svg)

---

### 21. Zero-Shot `OOV` Sub-Stem Morphology, Cross-Dialect `Lag-2` Twins & Circular Rings, `K = 9` Open Stem-Role Lexicon, Blind Identifiability Ceiling, and Singulion Bifolium Audit (`exp73`–`exp77`)

- **Zero-Shot Out-of-Vocabulary (`OOV`) Sub-Stem Morphology $\to$ Line-Position Prediction (`src/exp73_zeroshot_oov_morphology_slot_prediction.py`)**:
  - **Productive Compositional Morphology vs. Memorized Lexical Codebooks**: Training a Ridge regression model strictly on Odd-Quire stem spellings (`1–3` char onsets/codas, internal character bigrams, gallows presence, length — zero corpus frequency or test-quire input) and evaluating on **`100%` unseen Even-Quire `OOV` types (`count_odd == 0, count_even >= 3`)** predicts Blind Even-Quire continuous line positions at **`Spearman r = +0.4953` (`n = 124` peeled `OOV` stems, 95% CI `[+0.3243, +0.5316]`, `5,000x` permutation $p = 0.00020$)** and **`r = +0.6040` (`n = 165` raw `OOV` surface words, 95% CI `[+0.4376, +0.6141]`, $p = 0.00020$)**.
  - **Breaking the `18/18` Arbitrary-Stem Cipher Tie**: Bijectively scrambling stem spellings (`Control_Arbitrary_Spelling_Codebook`, preserving exact In-Vocabulary lookup `r = +0.4082` vs. `+0.4006` across all `count >= 1` types, and `+0.7564` on `count >= 8` frequent stems) collapses `OOV` prediction to **`r = -0.1397` ($p = 0.9384$)**, and `exp63`'s `18 / 18` **`Cipher_Gate18_Lossless_Ledger` likewise collapses on peeled `OOV` stems to `r = +0.0847` ($p = 0.2767$ null)** because its lexical concepts map to arbitrary root strings, whereas productive `Gen_CompactLen18_DeNovo` retains **`r = +0.4301` ($p = 0.00040$)**.
- **Cross-Dialect (`Currier A ↔ B`), `5`-Genre `LOSecO`, and Margin-Free Circular Ring (`@R/@C`) Role Invariance (`src/exp74_cross_dialect_section_and_ring_role_invariance.py`)**:
  - **Cross-Dialect Transfer & Zero-Position `Lag-2` Bijective Twins (`74A`)**: Shared peeled stems transfer continuous positional roles across dialects (`Currier A -> B`: **`r = +0.5704`, `n = 186`, perm $p = 0.00020$**; `Currier B -> A`: **`r = +0.5430`, `n = 205`, perm $p = 0.00020$**). Crucially, matching `45` Currier-A-dominant words 1-to-1 to `45` Currier-B-dominant words via Hungarian assignment using **only `Lag-2` (`w_{t-2}, w_{t+2}`) skip-neighbor vectors (zero positional features)** aligns their independent continuous line positions at **`Spearman r = +0.7839` ($p = 1.91\times 10^{-10}$, perm $p = 0.00020$; e.g., `chol [0.430] ↔ qokain [0.475]`, `chor [0.424] ↔ qokeey [0.441]`, `shol [0.392] ↔ qokey [0.439]`)**.
  - **Leave-One-Section-Out (`LOSecO`) Across All `5` Illustration Genres (`74B`)**: Holding out entire thematic/illustration sections from both peeler and role estimation yields significant blind positional prediction across **`5 / 5` genres** (`Herbal`: `r = +0.5693`; `Pharmaceutical`: `r = +0.5995`; `Balneological`: `r = +0.6604`; `Starred Recipes`: `r = +0.5613`; `Astro/Zodiac/Cosmo`: `r = +0.5325`; **`mean LOSecO r = +0.5846`**, all 5 perm $p = 0.00020$, with both stem-bootstrap and folio-clustered token-bootstrap 95% CIs strictly positive).
  - **Margin-Free Circular `@R/@C` Rings (`74C`)**: Scoring `75` astronomical/Zodiac circular rings (`length >= 6`, `1,289` tokens — zero rectangular left/right page margins) with `@P`-trained stem roles yields a **flat clockwise slope (`Spearman r = +0.0317, p = 0.2548`)** confirming non-linear list enumeration rather than wrapped prose, **combined with spoke-boundary bracketing (`Spoke-0 = 0.4785` $\to$ `Mid = 0.5111` $\to$ `Spoke-End = 0.5999`)** and **overall late-nominal enrichment (`0.5129` vs. `@P` interior `0.4892`, Mann–Whitney $p = 6.96\times 10^{-16}$)**.
- **Model-Free `8-D` Stem Vector Taxonomy (`K = 2..10`) & Open Machine-Readable Lexicon (`src/exp75_unsupervised_stem_taxonomy_and_lexicon_export.py`, [`data/ms408_stem_role_lexicon.csv`](../data/ms408_stem_role_lexicon.csv))**:
  - **Interior `BIC` Optimum Without Pre-Fixing `K = 5` (`75A`)**: Clustering `366` peeled `@P` stems (`count >= 10`) on `8` standardized distributional and affix-paradigm features (`mean_rel_pos, sd_rel_pos, p0_rate, end_rate, left_ctx_norm_H, right_ctx_norm_H, affix_paradigm_H_bits, stem_char_len`) across `K = 2..10` reaches an **interior Diagonal GMM `BIC` minimum at $K^* = 9$ (`BIC = 6126.34`, vs. `K = 8: 6140.05` and `K = 10: 6140.97`, subsample stability `ARI = 0.7104`)**. Out-of-view validation on withheld external modalities strongly separates **`@L` diagram-label share (`Kruskal–Wallis H = 37.24, p = 1.04e-5`; continuous pos vs. `@L` share `r = +0.2377, p = 4.27e-6`)** while remaining statistically independent of withheld Section HHI ($p = 0.1006$) and Currier-B share ($p = 0.1139$).
  - **Public Stem-Role Lexicon CSV (`75B`)**: Exports [`data/ms408_stem_role_lexicon.csv`](../data/ms408_stem_role_lexicon.csv) (`569` peeled stems with `count >= 5`, covering **`84.04%` [`28,315 / 33,692`]** of all `@P` peeled tokens, SHA-256 pinned in `data/SHA256SUMS.txt`).
- **Verbatim Historical Corpora Comparison & Blind Keyless Semantic Identifiability Ceiling (`src/exp76_authentic_medieval_corpora_and_identifiability_ceiling.py`)**:
  - **Unmodified Historical Prose vs. Hendecasyllabic Verse (`76A`)**: Across bundled, unmodified historical texts, wrapped prose corpora (`Celsus De Medicina` Latin: `r_pos = +0.0447, p = 0.317`; `Old Italian` prose: `r_pos = +0.0656, p = 0.202`; `Bencao Gangmu` pharmacopoeia: `r_pos = -0.0208, p = 0.675`; `Pliny Naibbe` ciphertext: `r_pos = +0.0641, p = 0.227`) exhibit near-zero split-half line-position invariance vs. **`Voynich_MS408_Real` (`r_pos = +0.6208`, `r_oov = +0.5424`, `Fano = 1.78`)**. Notably, **Dante's *Inferno* in authentic manuscript verse lines (`r_pos = +0.5800`, `r_oov = +0.3866`)** confirms that line-unit metrical syntax can induce positional gradients, while remaining separated from MS 408 on lexical burstiness (`Fano = 1.10` vs. `1.78`), line-wrap reset (`exp13`), and prefix-suffix commutation (`exp23/41`).
  - **Information-Theoretic Ceiling of Blind Keyless Cryptanalysis (`76B`)**: Across `20` random cipher keys on a ground-truth `3,600`-entry medieval 5-slot apothecary ledger (`66` concepts; `32` botanical species across `4` symmetric 8-herb humoral guilds) with zero plaintext cribs, blind distributional analysis recovers **Tier 1 (`5` Macro-Syntactic Slot Roles) at `69.9% ± 4.1%` (`ARI = 0.608` vs. `20.0%` chance)** and **Tier 2 (`4` Humoral Herb Guilds via Co-Occurrence SVD) at `100.0%` (`ARI = 1.000` vs. `25.0%` chance)**, whereas **Tier 3 (`32` Exact Botanical Species Identities without cribs, even granting exact context-word oracle identities)** hits **`15.5% ± 6.2%`**—bounded by the **`1 / 8 = 12.5%` within-guild exchangeability ceiling** (`random = 3.1%`). *(Methodological scope note: this `12.5%` bound applies specifically to symmetric humoral-guild ledger models in the absence of external cribs or asymmetric real-world co-occurrence priors, rather than constituting an unconditional impossibility proof for MS 408.)*
- **Singulion / Bifolium Codicology, Winner's-Curse LSA Reordering Audit & `52`-Fold `LOBO` Invariance (`src/exp77_singulion_bifolium_codicology_and_order_cv.py` — Testing Layfield & Davis 2026)**:
  - **Exact `50 / 52` Single-Scribe Bifolium Reproduction (`77A`)**: Grouping extant folios in `ZL3b-n.txt` by physical bifolium `($Q, $B)` reproduces Layfield & Davis's (2026) exact **`50 / 52` (`96.15%`) single-scribe (`$H`) concordance** (exceptions: `H.1` `f57r/v–f66r/v` and `T.2` `f104r/v–f115r/v`) and **`48 / 48` (`100.0%`) single-dialect (`$L=A/B`) purity**, with folio-to-folio scribe switches dropping from **`29 / 224` (`12.95%`) in Current Binding** to **`20 / 224` (`8.93%`) in 4-Page Singulion Blocks** and **`6 / 224` (`2.68%`) in Scribe-Grouped Singulions** (`15 / 224 = 6.70%` under greedy LSA-ordered singulions).
  - **Winner's-Curse & Disjoint Split-Vocabulary Audit of "+20% LSA Gain" (`77B`)**: Exhaustively searching all `6! = 720` (`Quire 20`) and `5! = 120` (`Quire 13`) 4-page singulion permutations yields apparent in-sample LSA similarity gains of **`+17.8%` (`Quire 20`), `+32.9%` (`Quire 13`), and `+13.3%` (`Herbal Scribe-1`)**, matching the `~20%` magnitude highlighted in secondary reports. However, `500x` paragraph-shuffled **Winner's-Curse controls** (applying the identical `720`/`120` maximizer to randomized quires) yield **`+24.1%`, `+26.6%`, and `+19.6%` (`selection-bias-corrected p = 0.6826, 0.3773, 0.7166` — all null)**, demonstrating that `+20%` exhaustive LSA optimization gain alone cannot establish true historical page order. Meanwhile, zero-leakage **Split-Vocabulary CV (`Even-Rank Stems -> Odd-Rank Stems`)** reveals genuine inter-sheet lexical drift in `Quire 20 Starred Recipes` (`720`-perm landscape `Spearman r = +0.6328, p = 8.0e-82`, OOS delta `+0.1697`) vs. complete sheet independence in `Herbal Scribe-1` (`r = -0.0250, p = 0.504`, OOS delta `-0.0105`).
  - **Conjoint Jumps & `52`-Fold Leave-One-Bifolium-Out (`LOBO`) Role Invariance (`77C`)**: Across `21` same-scribe non-centerfold bifolia, conjoint `p2 -> p3` jumps (`e.g. f10v -> f15r`) show `0.7967` vs. `0.7211` stem cosine ($p = 0.1633$) and **`0 / 21` cross-page `d <= 1` word wraps**; **Leave-One-Bifolium-Out (`LOBO`)** stem-role prediction holds across all `50` multi-page bifolia (**`mean bifolium stem r = +0.4602`, `49 / 50` positive bifolia, bifolium Wilcoxon $p = 1.78\times 10^{-15}$, quire-block sign-flip perm $p = 0.00020$**) and strictly within single scribes (`Scribe 1 Herbal-A`: `r = +0.4328`, `26 / 27` bifolia, Wilcoxon $p = 7.45\times 10^{-8}$, quire sign-flip perm $p = 0.00120$; `Scribe 3 Starred-B`: `r = +0.4657`, `5 / 5` bifolia, exact bifolium sign-flip perm $p = 0.03259$), while all within-line grammatical metrics remain mathematically invariant (`delta = 0.0`) under any singulion permutation.

![Figure 20 — Zero-Shot OOV Morphology, Cross-Dialect Lag-2 Twins, K=9 Stem Taxonomy, Identifiability Ceiling & Singulion Bifolium Audit](../figures/fig20_exp73_77_oov_twins_ceiling_and_singulions.svg)


---

### 22. Clean-Room Verification, Segmentation Marginalization, Gate-Free Perplexity & `Gate C19`, `8`-Rule Mental `OOV` Grammar, `Quire 20` Drift Decomposition, and Pre-Registered One-Root Challenge (`exp78`–`exp82`)

- **Zero-Import Clean-Room Verification (`src/verify_core_claims_cleanroom.py`)**:
  - Re-implements the four foundational structural measurements in `~150` lines of standalone Python stdlib + `numpy` (importing **zero** modules from `src/`), independently confirming on raw `data/ZL3b-n.txt`: inline `Ending -> Onset` domino excess MI (`0.1877` bits) vs. mid-paragraph line-wrap excess MI (`0.0038` bits, **`2.04%` retention**), **`50 / 52` (`96.15%`) single-scribe** and **`48 / 48` (`100%`) single-dialect** physical singulions, **`11.54x`** attested-word fusion across narrow `,` gaps vs. clear `.` spaces (`23.07%` vs. `2.00%`), and **`mean Spearman r = +0.5133`** raw unpeeled `5`-scribe Leave-One-Scribe-Out (`LOSO`) line-position transfer.
- **Probabilistic Segmentation & Paleographic Doubt Marginalization (`src/exp78_probabilistic_segmentation_marginalization.py`)**:
  - Marginalizes narrow `,` spaces (`p_fuse in {0.0, 0.2911 Takahashi empirical prior, 0.50 max-entropy, 1.00 all-comma fused}`) jointly with `[x:y]` alternate glyph readings across `4,119` `@P` lines (`25x` Monte Carlo draws on stochastic priors). While surface vocabulary size (`7,018 -> 7,987`) and hapax token share (`13.70% -> 17.63%`) are segmentation-sensitive, **all four architectural invariants hold across every regime** (`line-wrap retention = -0.0137..+0.0483`, `Odd -> Even continuous stem r = +0.7015..+0.7701`, `Zero-Shot OOV stem r = +0.4996..+0.6303`, and `5-Scribe LOSO mean r = +0.5606..+0.5825`).
- **Holdout `19`-Gate + `DOF` Audit, Productive `19/19` Slot Cipher & Gate-Free Perplexity/MDL (`src/exp79_holdout_19gate_perplexity_and_productive_cipher.py`)**:
  - **Holdout `Gate C19` & Explicit Free-Parameter (`DOF`) Audit (`79A`)**: Evaluates all candidate models on `C1`–`C19` (`Gate C19: Zero-Shot OOV Stem Position r >= +0.25`) alongside explicit counts of continuous rate parameters (`k_rates`) and discrete lexicon/rule entries (`k_vocab`). **`Voynich_MS408_EvenQuires_BlindTest` clears `19 / 19` (`OOV r = +0.4953`, `0` fitted test parameters)**, and equipping `exp63`'s `18 / 18` lossless ledger (`Cipher_Gate18_Arbitrary_Ledger`: `18 / 19`, `OOV r = +0.0847`) with position-indexed sub-stem allomorphs (`Cipher_Gate19_Productive_Slot_Ledger`, `9` rates + `640` stems, **`100.00%` exact keyed token/line recovery**) restores **`19 / 19` (`OOV r = +0.3093`)**.
  - **Gate-Free Held-Out Character Perplexity & MDL Bit Savings (`79B`)**: Fitting normalized Witten-Bell interpolated character language models strictly on Odd Quires and scoring **`114,674` unseen Even-Quire characters**, adding 1-line `5-Slot + Boundary` (`LM1`) and `Within-Line Domino` (`LM2`) conditioning to a pure Character 4-gram baseline (`LM0`: `BPC = 1.9925`, `PPL = 3.979`) lowers held-out cross-entropy to **`BPC = 1.9331` (`PPL = 3.819`)**, saving **`+6,813.1` raw bits (`+1,350.8` net MDL/BIC bits after parameter penalties)** across **`8 / 8` unseen Even Quires (Wilcoxon $p = 0.00391$)**, whereas wrapped `Verbatim_Celsus_DeMedicina_Latin` loses `-4,972.6` raw / `-10,551.0` MDL bits (`0 / 8` quires improved, $p = 1.0$).
- **`569`-Stem Stability Lexicon, Substitutability & `8`-Rule Human-Memorizable `OOV` Checklist (`src/exp80_lexicon_stability_substitutability_and_minimal_oov_rules.py`)**:
  - **Lexicon Enrichment & Same-Position Substitutability (`80A`)**: Enriches [`../data/ms408_stem_role_lexicon.csv`](../data/ms408_stem_role_lexicon.csv) (`20` columns) with Odd/Even positional drift, 4-transcriber positional SD, cross-section contextual cosine, and stability tiers (**`107 GOLD_ANCHOR`, `170 STABLE_ROLE`, `201 CONTEXT_SHIFT`, `91 LOCAL_DOMAIN`**). Among stems sharing virtually identical mean line position (`|Δpos| <= 0.04`), pairs sharing the same terminal character have nearly half the next-word continuation Jensen–Shannon divergence of different-terminal pairs (`0.0469` vs. `0.0895`, Mann–Whitney $p = 2.11\times 10^{-137}$).
  - **Minimal `8`-Rule Sub-Stem Checklist (`80B`)**: Orthogonal Matching Pursuit (`OMP`) strictly on Odd Quires shows that an **`8`-cue integer mental checklist** (`-m` `+2`, `sh` `-1`, `ly` `+3`, `ry` `+3`, `ld` `+2`, initial gallows `-1`, `-ydy` `+2`, `yc-` `-2`) captures **`84.6%`–`85.3%` of full `368`-feature Ridge accuracy** on `100%` unseen Even-Quire `OOV` items (**`r = +0.4577` peeled `OOV` stems; `r = +0.5266` raw `OOV` words, both `5,000x` perm $p = 0.00020$**).
- **`Quire 20` (`$Q=T`) Singulion Drift Decomposition: Rare-Stem Topic vs. Scribe-3 Micro-Habits (`src/exp81_quire20_singulion_drift_decomposition.py`)**:
  - Splitting every Quire 20 folio horizontally into disjoint Top-Half vs. Bottom-Half lines across all `6! = 720` singulion permutations shows that **both** the `524`-stem rare/medium recipe vocabulary (`Top <-> Bottom landscape Spearman r = +0.7428`, $p = 3.10\times 10^{-127}$, OOS delta `+0.0324`) **and** `12` closed-class Scribe-3 orthographic micro-habits (`-eedy` doubling, `qo-` share, `l-` onset, `,` density, `-m` closure, `d/s` alternation — zero rare stems: **`r = +0.6390`, $p = 6.88\times 10^{-84}$, OOS delta `+0.2359`**) carry genuine inter-singulion continuity, and the two independent landscapes **co-align across the 720 permutations at `Spearman r = +0.5059` ($p = 4.81\times 10^{-48}$)** along joint production trajectory `T.1 (f103/116) -> T.6 (f108/111) -> T.2 (f104/115) -> T.3 (f105/114) -> T.5 (f107/112) -> T.4 (f106/113)`.
- **Pre-Registered Celsus Procedural Graph Alignment & One-Root (`'ary'`) Challenge (`src/exp82_preregistered_relational_and_one_root_challenge.py`)**:
  - **Celsus Books V–VI Compounding Graph Alignment (`82A`)**: Selecting the optimal `5`-state procedural bijection (`[2, 0, 1, 3, 4]`) between Celsus Books V–VI Pharmacopoeia (`ACTION, PREP, INGREDIENT, MEASURE, TARGET`) and MS 408 strictly on Odd Quires (`r = +0.9226`) and testing **frozen** on Held-Out Even Quires yields **`off-diagonal transition Pearson r = +0.9240` (`exact 120-permutation p = 0.00833 = 1 / 120`, #1 of 120)**, with matching forward procedural asymmetry (`Celsus 1.123x`, `MS 408 1.255x`).
  - **Blind Botanical-Part $\to$ `K=9` Cluster & One-Root (`'ary'`) Challenge (`82B`–`82C`)**: Blind `LOQO` Ridge prediction of `exp75`'s `K = 9` stem clusters from `DINOv2` + colorimetry botanical part features does not survive 9-cluster FDR (`strongest C1 raw r = +0.588, raw p = 0.0320, min BH-FDR q = 0.2878`). Pre-registering the Top-5 Odd-Quire `@L` Gold-Anchor stems (**primary candidate `'ary'`, plus `'aly', 'aldy', 'okam', 'ols'`**) and testing blind on Even Quires confirms **both late-nominal slot replication (`'ary': Odd 1.000 -> Even 0.901`) and `4.33x` `@L` diagram-label enrichment (`perm p = 0.00160`)**, while frozen Odd-Quire visual botanical correlates fail blind Even-Quire replication (`'ary' p = 0.144`, `'aly' p = 0.969`, `'aldy' p = 0.393`, `'okam' p = 0.540`, `'ols' raw p = 0.044 / 5-stem FDR q = 0.22`), empirically corroborating `exp76B` on Real MS 408.

![Figure 21 — Segmentation Priors, Gate-Free Perplexity & Gate 19, 8-Rule OOV Checklist, Quire 20 Drift Decomposition & Pre-Registered One-Root Challenge](../figures/fig21_exp78_82_marginalization_perplexity_rules_q20_and_anchors.svg)

---

### 23. Cross-Corpus Medieval Herbal Transition PMI, Pre-Registered `'ary'` 4-Hypothesis Discrimination & `569`-Stem Hypothesis Ledger, Cross-Scribe Habit Drift, and Dante Verse Sparsity (`exp83`–`exp86`)

- **Cross-Corpus Medieval Pharmacopoeia & Negative-Control Graph Generalization (`src/exp83_cross_corpus_pharmacopoeia_graph_generalization.py`)**:
  - **Exposing the Raw Latin Noun-Hub Confound (`83A`)**: Freezing `exp82A`'s exact heuristic Latin tagger and Odd-Quire bijection `[2, 0, 1, 3, 4]` with zero retuning, raw row-normalized `5 x 5` transition probabilities `P(b | a)` align on `Celsus Book VI` (`r = +0.9425`, `1/120`), 11th-century *Macer Floridus* (`De viribus herbarum`, `r = +0.9594`, `3/120`, $p = 0.0250$), `Pliny XXV–XXVI` (`r = +0.9348`, `1/120`), and `Apicius` (`r = +0.8712`, `1/120`), **but also** align on non-recipe Latin controls `Vitruvius De Architectura` (`r = +0.8636`) and `Celsus Books VII–VIII Surgery` (`r = +0.8850`) while failing on Classical Chinese *Shennong/Bencao* (`r = +0.3500, p = 0.192`)—revealing that raw `P(b | a)` in Latin is partly inflated by the high-frequency nominal case hub (`Cat 1`).
  - **Marginal-Controlled Transition PMI Resolution (`83B`)**: Controlling out state marginals via **Transition Pointwise Mutual Information (`log2 P(b|a) / P(b)`)** collapses `Vitruvius Architecture` to **`PMI r = -0.0313` (`68/120`, $p = 0.5667$)** and `Celsus Surgery` to **`PMI r = +0.1752` ($p = 0.2583$)**, whereas **11th-century *Macer Floridus* (`De viribus herbarum`) ranks #1 across all corpora at `PMI r = +0.7328` (`4/120`, exact $p = 0.0333$)** alongside `Celsus Book VI` (`+0.5279`), `Apicius` (`+0.4684`), and `Pliny XXV–XXVI` (`+0.4657`), separating Latin pharmacopoeia/recipe texts from non-recipe Latin treatises (**`mean PMI r = +0.5487` vs. `+0.1580`, Mann–Whitney $p = 0.0286$**).
- **Pre-Registered `'ary'` 4-Hypothesis Semantic Discrimination & `569`-Stem Falsifiable Hypothesis Scoring Ledger (`src/exp84_ary_hypothesis_discrimination_and_569stem_ledger.py`, [`../data/ms408_stem_hypothesis_ledger.csv`](../data/ms408_stem_hypothesis_ledger.csv))**:
  - **Why `'ary'` & `'aly'` Failed Plant-Scan Correlation (`84A`)**: Testing four pre-registered competing functional/semantic hypotheses across `@Lf` botanical labels, `@Lc` apothecary container labels, `@Lz/@La` astronomical/Zodiac labels, `@RC` circular rings, and Blind Even `@P` prose falsifies **`H1` (Botanical-Organ Specific)**, **`H2` (Medial Recipe Ingredient)**, and **`H3` (Apothecary Container Noun: `@Lc = 0` on `4 / 5` anchors)** while supporting **`H4` (Cross-Domain Nominal / Entry Closer)**: `'ary'` occurs **`9x` in `@Lz/@La` Astro/Zodiac labels and `3x` in `@RC` rings vs. only `2x` in `@Lf` plant labels** (`Even @P pos = 0.9006`, `Even @L enrich = 3.58x`), and `'aly'` occurs **`14x` in `@Lz/@La` and `15x` in `@RC` vs. `2x` in `@Lf`** (`Even @P pos = 0.7099`, `Even @L enrich = 9.41x`).
  - **Falsifiable Hypothesis Scoring Ledger (`84B`)**: Exports [`../data/ms408_stem_hypothesis_ledger.csv`](../data/ms408_stem_hypothesis_ledger.csv) (`569` stems, `12` governance columns) recording primary/competing hypotheses, blind Odd->Even evidence, explicit falsification criteria, and a **structural confidence score strictly capped at `<= 85.0 / 100` in the absence of external bilingual cribs** (**`97 TIER_A_STRUCTURAL_ANCHOR`, `158 TIER_B_REPLICATED_ROLE`, `273 TIER_C_CONTEXT_DEPENDENT`, `41 TIER_D_LOCAL_UNCONFIRMED`**).
- **Cross-Scribe Singulion Orthographic Drift & Zero-Text Inverse Visual Archetype `LOQO` Test (`src/exp85_cross_scribe_orthographic_drift_and_inverse_vision.py`)**:
  - **Zero-Leakage Top/Bottom-Half Drift Across Scribes (`85A`)**: Computing all `12` closed-class orthographic habit features (`including comma and paleographic doubt rates`) strictly separately on Top-Half vs. Bottom-Half lines of each folio (`and standardizing rare-stem block frequency to 2..25 across all scribes, accounting for the shift from exp81's whole-folio comma/doubt baseline +0.743/+0.639 to +0.828/+0.368 on Quire 20`) shows distinct production regimes across scribes: in **`Scribe 3 Quire 20 Starred Recipes`**, rare-stem topic continuity dominates (`Topic r = +0.8278` vs. `Habit r = +0.3680`, cross-view `r = +0.5910`); in **`Scribe 2 Quire 13 Balneological` (`5! = 120`)**, closed-class orthographic habit dominates (`Habit r = +0.7704`, $p = 8.17\times 10^{-25}$, OOS `+0.304` vs. `Topic r = +0.6176`); and in **`Scribe 1 Herbal-A Early Quires` (`6! = 720`)**, independent plant monographs have weak topic continuity (`r = +0.3194`) yet strong local Scribe-1 spelling-habit correlation (**`Habit r = +0.6965`, $p = 1.42\times 10^{-105}$, OOS `+0.128`**) before stabilizing in mid-quires (`Habit r = +0.1370`, OOS `-0.198`).
  - **Inverse Visual Botanical Archetype -> Blind `LOQO` Stem Null (`85B`)**: Clustering `112` Herbal folios strictly on training quires from color-free `ink_shape_24d` + text-erased grayscale `DINOv2` part crops yields **zero `LOQO` stem-profile cosine gain over `(Dialect, Scribe)` (`-0.0164`, `n = 106` folios, Wilcoxon $p = 1.000$)**, and across all **`110` frequent Herbal stems (`count >= 15`)**, **`0 / 110` survive `(Dialect, Scribe)`-stratified `BH-FDR < 0.05` (`min q = 0.5664`)**.
- **Dante *Inferno* Verse `OMP` Sparsity, Same-Slot Substitutability & Homophony Audit (`src/exp86_dante_omp_sparsity_substitutability_and_allomorphy.py`)**:
  - **Single-Rule Concentration vs. Natural Poetic Rhyme (`86A`)**: Under identical `exp76A` quire splits and commutation peeling, **a single `OMP` rule (`k = 1`) captures `89.5%` of full Ridge `OOV` positional correlation on MS 408 (`r = +0.447` of `+0.4991`)**, whereas on **Dante's *Inferno* authentic hendecasyllabic verse (`full Ridge r = +0.2970`)**, **`k = 1` captures `0.0%` (`r = 0.000`)**, requiring multi-rule combinations (`k = 8: +0.213 = 71.9%`) because Italian poetic meter/rhyme distributes weak cues across dozens of inflectional endings.
  - **Exact Same-Slot (`|Δpos| <= 0.03`) Bilateral Substitutability (`86B`–`86C`)**: Even restricting to stem pairs at virtually identical continuous positions (`|Δpos| <= 0.03`), shared-coda pairs exhibit significantly lower bilateral `(prev, next)` JSD than different-coda pairs (`0.4534` vs. `0.4855` bits, Mann–Whitney $p = 1.27\times 10^{-9}$, vs. distant-slot `0.5487` bits), and pairwise context substitutability replicates across Currier `A ↔ B` (`Spearman r = +0.2694`, $p = 2.76\times 10^{-111}$).

![Figure 22 — Herbal PMI Graphs, 'ary' 4-Way Discrimination & 569-Stem Ledger, Cross-Scribe Drift & Dante Verse OMP Sparsity](../figures/fig22_exp83_86_pharma_pmi_ledger_scribe_drift_and_dante.svg)

---

### 24. Blind Folio `LOQO` Content Prediction, Multi-Cue Decipherability MI Budget, Intra-Scribe Multiplicity, and Exact-Normalized Generative Showdown (`exp87`–`exp90`)

- **Blind Folio Structural & Functional Content Prediction (`src/exp87_blind_folio_structural_content_prediction.py`)**:
  - Across `206` `@P` folios in `16` quires under strict Leave-One-Quire-Out (`LOQO`) cross-validation (`peeler, 5-role bins, and K=9 clusters fit strictly on Q != Q_hold`), an unseen folio's `5-Role Mix` already sits within **`JSD = 0.0249` bits of the global training centroid (`> 97%` codex-wide balance)** and tightens by **`-15.5%` (`-> 0.0211` bits, Wilcoxon $p = 1.42\times 10^{-5}$) under `(Section, Dialect, Scribe)` priors** (`K = 9` cluster mix `-6.5%`, $p = 2.39\times 10^{-4}$; Top-250 content-stem cosine `0.4579 -> 0.4816`, $p = 4.76\times 10^{-7}$), while line-boundary opener/closer role vectors remain universal across sections (`0.1143 -> 0.1139` bits, $p = 0.109$) and adding color-free visual scan features yields **zero out-of-sample content-stem improvement (`0.5042 -> 0.4560`, $p = 1.000$)**.
- **Information-Theoretic Decipherability & Multi-Cue Mutual Information Budget (`src/exp88_information_theoretic_decipherability_budget.py`)**:
  - Evaluating strictly out-of-sample log-loss reduction (`Odd -> Blind Even`, eliminating finite-sample plug-in MI inflation) across Position, Affix Frame, Bilateral Context, and Sub-Stem Spelling (without stem-ID lookup) shows that on **`Voynich_MS408_Real` (`K = 9` clusters, `H0 = 2.18`b)**, **Sub-Stem Spelling carries the largest functional signal (`0.693` bits)** ahead of Affix Frame (`0.243`b) and Line Position (`0.066`b; **`Joint = 0.857`b = `39.2%`**), whereas `Celsus` (`Joint = 1.087`b = `64.7%`) and `Macer Floridus` (`0.807`b = `49.4%`) carry **`0.000` bits in Line Position**. On the ground-truth `Cipher_Gate19` hierarchy, the same 4 structural cues resolve **`84.2%` of 5-Role entropy (`0.37`b residual)** and **`83.2%` of 20-SubGuild entropy (`0.72`b residual)** while leaving **`1.90` bits/token of exact 300-concept lexical identity unrecovered** without external cribs.
- **Allomorphy / Homophony vs. Polysemy Across Strata & Diagrams (`src/exp89_synonymy_homophony_vs_polysemy_across_strata.py`)**:
  - **Dialect Replacement vs. Orthographic Minimal Pairs (`89A`)**: Projecting Currier-`A`-biased (`n = 26`) and `B`-biased (`n = 124`) stems into a shared `50`-bridge-stem context + slot space shows no preference for `1–2` edit orthographic minimal pairs over `>= 4` edit pairs at the same slot (`cos = 0.7821` vs. `0.7849`, Mann–Whitney $p = 0.7458$), indicating whole-stem dialectal register replacement rather than simple 1-letter sound shifts.
  - **Diagram-Label Specificity & Intra-Scribe Twins (`89B`–`89C`)**: Across `218` distinct `@L` stems (`165 @Lf`, `34 @Lc`, `38 @Lz/@La`), **`91.3%` (`199 / 218`) are strictly single-domain**, and the `8.7%` (`19 / 218`) multi-domain stems show no prose slot broadening (`std = 0.2804` vs. `0.2944`, $p = 0.1439$). Restricting from the pooled 5-scribe codex (`28.6%` bilateral context twins `cos >= 0.75`) to **individual scribal hands** cuts twin density nearly in half (**`Scribe 1 Herbal-A: 15.8%`, `Scribe 2 Balneo-B: 17.5%`, `Scribe 3 Quire 20: 16.1%`**, matching `Pliny Naibbe 16.8%` and `Celsus 20.4%`), decomposing MS 408's lexical multiplicity into `~44%` cross-scribe/dialect register shift and `~56%` genuine intra-scribe co-hyponymy/homophony.
- **Exact-Normalized Procedural Pharmacopoeia Generative Showdown on Held-Out Even Quires (`src/exp90_semantic_pharmacopoeia_generative_comparison.py`)**:
  - Calibrating all models strictly on MS 408 Odd Quires (`scalar bigram weight tuned on an internal 85/15 Odd split; exact sum_{w in Sigma*} P(w) == 1.0 verified to 1e-12`) and scoring **`18,799` unseen Even-Quire tokens across all `8` active Even Quires**, the **Procedural 5-Role Graph + Productive Morphology + Domino model (`M3`: `12.0071` bits/tok, `BIC-MDL = 12.4266` b/tok, `+1,130` transition/affix/domino params; even counting discrete stem-to-5-role assignments, total degrees of freedom remain `< 1/5` of `M1`'s `+12,828` bigram params)** outperforms **`M0` Unigram (`12.1525` b/tok)**, **`M1` Unstructured Surface Word-Bigram LM (`12.1341` b/tok, `BIC-MDL = 16.8955` b/tok, `+12,828` bigram params; `+2,386.3` raw bits saved across `8 / 8` Even Quires, Wilcoxon $p = 0.0039$)**, and **`M2` Static 5-Slot Role+Morphology without Role Transitions (`12.1064` b/tok; `+1,865.3` raw bits saved across `8 / 8` Even Quires, Wilcoxon $p = 0.0039$)**. Injecting the zero-parameter external 11th-century *Macer Floridus* PMI matrix (`M3_Macer11c`) ranks **`10 / 120` against scrambled role bijections ($p = 0.0833$)** without surpassing `M2` uncalibrated (`-116.1` bits)—confirming structural procedural affinity without overclaiming direct Latin generative plug-in.

![Figure 23 — Blind Folio LOQO Prediction, Multi-Cue Decipherability MI Budget, Intra-Scribe Multiplicity & Procedural Generative Showdown](../figures/fig23_exp87_90_folio_loqo_mi_budget_strata_and_generative.svg)

---

### 25. Hard-Frozen & `LOCO` *Macer Floridus* Audit, Authentic Medieval Lineation Controls, `@L`/`@P` System Equivalence & `'ary'`/`'aly'` Separation, Global Seriation Falsification, Interior `-m`-Free `OMP`, and Continuum Gap Audit (`exp91`–`exp95`)

- **Hard-Frozen Bijection, Leave-One-Corpus-Out (`LOCO`) & Authentic Medieval Verse/Recipe Controls (`src/exp91_macer_frozen_loco_and_authentic_verse_recipe_controls.py`)**:
  - **Three-Regime Bijection Audit & `76`-Chapter Bootstrap (`91A`)**: Explicitly separating bijection selection degrees of freedom across all 8 corpora confirms that *Macer Floridus* (`De viribus herbarum`, 11th c.) aligns with MS 408 Held-Out Even Quires under **(Tier 1) Hard-Frozen `Exp82` `[2, 0, 1, 3, 4]` (`PMI r = +0.7450`, exact `120`-perm $p = 0.0250$)**, **(Tier 2) Leave-One-Corpus-Out `LOCO` learned strictly on `Celsus + Pliny + Apicius x MS 408 Odd Quires` with zero access to *Macer* (`LOCO r = +0.5945`, raw `120`-perm $p = 0.0417$, 184-test BH-FDR $q = 0.0604$ borderline)**, and **(Tier 3) Unconstrained `120`-perm ceiling (`r = +0.8298`)**, with Held-Out Even Herb Chapters scoring `r = +0.6857` and `2,000x` chapter-block bootstrap 95% CI `[+0.2800, +0.7129]` ($p \le 0 = 0.0000$), vs. `Vitruvius Architecture` (`Frozen r = -0.0222, p = 0.558`).
  - **Authentic Medieval Lineation Controls Without Mechanical 9-Word Wrapping (`91B`)**: Evaluating **`2,268` authentic dactylic hexameter verse lines of *Macer Floridus*** and **`204` authentic recipe clauses of *Apicius*** shows that hexameter cadence genuinely shares positive `5-Slot + Domino` Character-LM savings (`+2,271.8` bits across `8 / 8` chapter blocks, $p = 0.0039$), validating the critique that mechanical 9-word wrapping understates poetic cadence; nevertheless, authentic medieval verse and recipe clauses remain separated from MS 408 on conditional character entropy (`H2 = 3.31`b and `3.20`b vs. `2.10`b), exact adjacent word reduplication (`0.00%` vs. `0.94%`), and line-wrap domino retention (`10.1%` and `75.6%` vs. `1.7%`).
- **`@L`/`@P` Morphological System Equivalence & `'ary'` vs. `'aly'` Grammatical Separation (`src/exp92_label_vs_prose_system_and_ary_aly_separation.py`)**:
  - **Shared Productive Morphological System (`92A`)**: Treating `@P`, `@Lf`, `@Lc`, `@Lz/@La` (`351` tokens including `&Lz` continuation tags), and `@RC` (`2,166` tokens) as separate sub-corpora shows high peeled-stem type overlap over character-matched nulls (`z = +17.2` to `+122.3`), `19.4%`–`34.8%` `@P`-commutation affix usage, and—even on **`@P`-unseen (`OOV`) diagram stems**—strongly positive `@P` `8`-rule nominal/closer scores (`@Lf +0.623`, $p = 1.4\times 10^{-23}$; `@Lc +0.586`, $p = 6.4\times 10^{-5}$; `@Lz/@La +0.605`, $p = 1.0\times 10^{-33}$; `@RC +0.186`, $p = 3.9\times 10^{-35}$ vs. `@P` mean `-0.181`).
  - **`'ary'` vs. `'aly'` Finality Split (`92B`)**: In `@P` prose, **`'ary'` (`n = 39`, `mean_pos = 0.916`) occurs strictly at line-end `j == L-1` `79.5%` of the time**, whereas **`'aly'` (`n = 62`, `mean_pos = 0.708`) occurs at `j == L-1` only `30.6%` of the time (`Fisher exact p = 1.84e-6`, `Pos MW p = 8.71e-6`)**, with distinct bilateral contexts (`JSD = 0.3724`b, perm $p = 0.0128$; non-`<EOS>` `JSD = 0.5818`b, $p = 0.0492$), `'ary' > 'aly'` finality across **`3 / 3` multi-token scribes (`S1, S2, S3`)**, and `'aly'` predominating in continuous `@RC` rings (`15` vs. `3`).
- **Falsification of Global 1-D Scribe-1 `Herbal-A` Seriation & Held-Out Visual Twins (`src/exp93_scribe1_herbal_chronology_and_visual_twins.py`)**:
  - Extending `exp85A`'s 12 closed-class orthographic habits to **all `21` intact 4-page Scribe-1 `Herbal-A` singulions (`84` pages)** via 1-D Laplacian Fiedler Spectral Seriation yields **null Top-Half vs. Bottom-Half global ordering concordance (`Spearman r = -0.0143`, `5,000x` perm $p = 0.9470$)** and null quire correlation (`r = +0.1422, p = 0.539`), showing that local 6-sheet habit similarity in early quires does not form a single monotone 7-quire production timeline. Held-out Even-Quire visual nearest twins also show no excess rare-stem sharing (`Jaccard = 0.0490` vs. `0.0440`, $p = 0.4109$).
- **Pure Interior (`1 <= pos <= L-2`, `-m/-g` Deleted) `OMP` Sparsity & Position-Controlled Domain Prediction (`src/exp94_interior_m_free_omp_and_contrastive_pairs.py`)**:
  - Deleting **`100%` of line-initial (`j = 0`), line-final (`j = L-1`), and `-m/-g` words/stems** reduces MS 408's full Ridge `OOV` correlation from `+0.499` to **`r = +0.2168` (`n = 102` `OOV` interior stems, `5,000x` perm $p = 0.0144$)** while **`k = 1` single interior rule still achieves `r = +0.254`**—confirming both that boundary `-m`/gallows amplify whole-line `OOV` correlation and that genuine sub-stem slot coding persists inside line interiors. Moreover, on `82` unseen Even-Quire `OOV` stems, internal spelling predicts **thematic section (`Herbal` vs. `Balneo/Recipes`) after partialling out continuous line position (`r = +0.3131, p = 0.0042`)**, and uncovers minimal-frame contrastive pairs (`'cheody'` [Recipes `S`] vs. `'cthor'` [Herbal `H`] at `pos = 0.500`, `FrameCos = 0.784, SectionJSD = 0.447`b).
- **`569`-Stem Confound-Controlled Network, Gaussian Continuum Gap Audit & Out-of-Sample Coverage (`src/exp95_confound_controlled_569stem_network_and_continuum_audit.py`)**:
  - Controlling `(Dialect, Scribe)` marginals across the `569` stems yields network modularity `Q = 0.1132` (`vs. Macer 0.0470`), with Odd-Quire communities partitioning the Held-Out Even-Quire graph significantly (`Q_blind = 0.0209` vs. null `-0.0016`, perm $p = 0.0010$). Crucially, Tibshirani's **Covariance-Matched Gaussian Continuum Gap Statistic selects `1-SE K* = 1`** (`Gap(1) = +0.001`, bootstrap `ARI = 0.643` at `K = 5` vs. `0.511` at `K = 9`), demonstrating that `K = 5` and `K = 9` represent **practical discretizations of a continuous positional-morphological manifold rather than isolated clusters**, with strictly out-of-sample stem token coverage measured at **`80.03% ± 3.90%` (`20`-fold `LOQO`)** and **`72.04%` (`Blind Odd -> Even`)** vs. `84.04%` in-sample.

![Figure 24 — Frozen/LOCO Macer & Authentic Verse, Shared @L/@P System & 'ary'/'aly' Split, Scribe-1 Seriation Null, Interior OMP & Continuum Audit](../figures/fig24_exp91_95_macer_loco_ary_aly_seriation_interior_and_network.svg)

---

### 26. Zodiac Semantic Anchor & `5`-Hypothesis Astro Audit, Unsupervised Viterbi Sub-Clause Parsing, Clustered `M = 1,000` RDOF & `4`-Model Undecidability Boundary, `1`-Page Human Rule Card, and `6`-State Ledger + Exemplar Folio Structural Reading (`exp96`–`exp100`)

- **Zodiac Medallion (`f70v–f73v`) Anchor Audit & Pre-Registered `5`-Hypothesis Astro Test (`src/exp96_zodiac_astro_anchor_and_ary_5hypothesis_test.py`)**:
  - Across all `10` extant Zodiac signs (`342` `@Lz/&Lz` tokens), within-sign stem repetition is modest and non-significant (`obs = 34` vs. null `27.05`, perm $p = 0.1002$; calendar month adjacency `cos = 0.341` vs. `0.325`, $p = 0.223$), showing nymph labels are largely individualized rather than sign-repeating headers. Across the 5 pre-registered astronomical hypotheses on `'ary'` (`10` hits / `7` folios) and `'aly'` (`28` hits / `14` folios), **`H1` (`1`-per-diagram star proper name)**, **`H4` (`1`-char index key)**, and **`H5` (`Zodiac month sequence`: `r = -0.156, p = 0.667` and `r = +0.013, p = 0.972`)** are falsified, leaving **`H2 + H3` (`Recurring Nominal Tag & Multi-Token String Terminator`, with `'ary'` at `mean_pos = 0.9583` [`5/6` terminal] vs. `'aly'` at `0.7133`)**.
- **Unsupervised Intra-Line Sub-Clause Viterbi Parsing & Word-Order Grammar (`src/exp97_viterbi_subclause_parsing_and_word_order_grammar.py`)**:
  - Decoding `1,998` Held-Out Even-Quire `@P` lines with Odd-trained `M3` Viterbi shows **`mean = 1.591` procedural sub-clauses per line**, scaling monotonically with line length (`4–6w: 1.26` $\to$ `7–10w: 1.57` $\to$ `>=11w: 1.78`), with **`70.6%` monotone non-decreasing role steps (`R_t >= R_{t-1}`)** (`matching Macer Floridus 74.2%, Apicius 79.5%, Celsus Book VI 68.3%`) and **`0.571` resets per `9` tokens** (`matching Celsus Book VI 0.613`). On short `4–6w` lines, **`R2` (`82.0%` present) and `R1` (`76.6%` present) form the obligatory clause core**, while `R0` (`58.6%`), `R3` (`53.8%`), and `R4` (`47.3%`) are optional peripheral slots (`matching Macer and Apicius`).
- **Zero-Pair-Independence Clustered `M = 1,000` RDOF Audit, Calibrated *Macer* Blend & `4`-Model Boundary (`src/exp98_unseen_vault_holdout_and_4model_mdl_synthesis.py`)**:
  - Re-evaluating `8` core claims strictly at the Folio (`n = 158..206`), Bifolium (`n = 50`), or Quire (`n = 8..16`) level without token-pair independence assumptions shows **`6 / 8` claims survive even a `1,000`-hypothesis Bonferroni penalty (`alpha = 5.0e-5`, $p = 1.1\times 10^{-28}$ to $1.5\times 10^{-5}$)**, while the remaining `2 / 8` (`8 / 8` unseen Even Quires won on Char-LM and Word-M3 MDL) attain the exact mathematical sign-flip floor `1 / 2^8 = 0.00391`. Synthesizing four generative families (`Model A` surface Markov, `Model B` static slot+morphology, `Model C` unencrypted procedural register, `Model D` lossless slot-indexed cipher ledger) establishes that out-of-sample MDL and `OOV` rules separate `{C, D}` from `{A, B}`, whereas **`C` vs. `D` is formally underdetermined absent external bilingual cribs**.
- **`1`-Page Printable Human Rule-Card (`31` Items) Decodability Benchmark (`src/exp99_human_rule_card_blind_decodability_challenge.py`)**:
  - A pure mental-arithmetic `31`-item rule card (`3` surface boundary cues + `8` integer sub-stem rules + `20` Odd-Quire anchor stems) evaluated blind on Held-Out Even Quires achieves **`74.54%` (`68.5%` of full `368`-feature model signal)** on `OOV` pairwise role ordering, **`73.44%` (`80.2%`)** on intra-line `Slot 1` vs. `Final` ordering, **`0.8994 AUROC` (`97.7%`)** on `@L` diagram label vs. `P0` header discrimination, and **`0.7085 AUROC` (`85.7%`)** on line-closer detection without line breaks.
- **`6`-State `569`-Stem Epistemic Ledger & Out-of-Quire Exemplar Folio Structural Reading (`src/exp100_exemplar_folio_structural_reading_and_6state_ledger.py`, [`../data/ms408_stem_hypothesis_ledger.csv`](../data/ms408_stem_hypothesis_ledger.csv))**:
  - Upgrades [`../data/ms408_stem_hypothesis_ledger.csv`](../data/ms408_stem_hypothesis_ledger.csv) (`13` columns) with standardized `6`-state verification labels (**`134 REPLICATED`, `116 SUPPORTED`, `178 CANDIDATE`, `86 UNTESTED`, `37 CONTRADICTED`, `18 REJECTED`**) and produces out-of-quire (`Q != Q_hold`) forward-backward structural role & sub-clause parses of **`f2r` (`Herbal-A`, `MeanPosterior = 0.894`)**, **`f72v3` (`Zodiac Leo`, `0.803`)**, and **`f103r` (`Starred Recipes`, `0.906`)** with **`0` plaintext words claimed** *(note: unsmoothed HMM state posteriors represent peaked latent role assignments rather than empirical line-quintile hit rates [`position-blind quintile ECE = 0.67–0.68`]; properly smoothed predictive calibration [`ECE = 0.0289`] is evaluated in `exp108B`)*.

![Figure 25 — Zodiac 5-Hypothesis Audit, Viterbi Sub-Clauses, Clustered M=1000 RDOF, 31-Item Human Rule Card & 3-Folio Structural Reading](../figures/fig25_exp96_100_zodiac_viterbi_rdof_rulecard_and_milestone.svg)

---

### 27. Pre-Registered Blind `'ary'`/`'aly'` Terminator Challenge, 2D Orthogonal `[Core-Domain x Coda-Grammar]` Sub-Stem Decomposition, Local Diagram Topology, and Internal Rosetta Plant-Twin & Clock-Sector Audits (`exp101`–`exp104`)

- **Pre-Registered Blind `'ary'` vs. `'aly'` Terminator Forecast & Medieval Latin Parallel (`src/exp101_preregistered_ary_aly_blind_terminator_challenge.py`)**:
  - **Blind Out-of-Sample Forecast on Held-Out Even Quires (`101A`)**: Locking the functional hypothesis strictly on Odd Quires (`n = 61`) and scoring `65` unseen Even-Quire `'ary'`/`'aly'` tokens via proper scoring rules reduces **Brier Score monotonically (`M0 Random 0.2500 -> M1 Marginal 0.2330 -> M2 Position-Only 0.2082 -> M3 Terminator+PostReset+Locus 0.2038`, `Log-Loss = 0.8552`b, `Acc = 69.23%`, `AUROC = 0.7144`)**, with Even-Quire `@P` line-final `<EOS>` rate reaching **`69.6%` (`16 / 23`) for `'ary'` vs. `34.3%` (`12 / 35`) for `'aly'` (`Fisher exact p = 0.00872`)** (`mid-line post-reset after -ary vs. -aly is minor and non-significant: 0.491 vs. 0.500, MW p = 0.2774`).
  - **Authentic Medieval Clause-Terminator Parallel (`101B`)**: In *Apicius* (`204` authentic Latin recipe clauses), procedural closing verbs (`inferes, ministrabis, bulliat...`) occupy clause-final `<EOS>` **`81.8%` vs. `15.2%`** for medial ingredient nouns ($p = 1.98\times 10^{-9}$), and in *Macer Floridus* (`2,268` hexameters), therapeutic outcome predicates (`dolorem, medetur, pellit...`) sit at `<EOS>` **`58.8%` vs. `12.6%`** for plant-part nouns ($p = 6.39\times 10^{-19}$).
- **2D Orthogonal Sub-Stem Decomposition (`Grammar ⊥ Domain`) & `569`-Stem Differential Meaning Taxonomy (`src/exp102_substem_2d_axes_and_differential_semantics.py`)**:
  - **Spatial Factorization Inside Stems (`102A`)**: Residualizing thematic domain (`Procedural B+S+P` vs. `Botanical/Astro H+Z+C`) on **both continuous line position AND Currier A/B dialect** strictly on Odd Quires and projecting `w_domain` onto the exact orthogonal complement of `w_slot` (`w_slot · w_dom = 2.9e-17`) evaluates zero-shot on **`77` Held-Out Even-Quire `OOV` stems**: **`Axis 1 (Grammar Slot)` achieves `r = +0.3798` ($p = 6.57\times 10^{-4}$)** while **`Axis 2 (Domain ⊥ Grammar)` achieves `r = +0.1932` (`5,000x` perm raw $p = 0.0458$, `201`-test BH-FDR $q = 0.0672$ borderline exploratory)**. Partitioning `197` sub-stem features by intra-stem zone reveals clear structural localization: **internal `CORE` glyphs carry `58.26%` of Domain weight energy vs. `41.88%` of Slot energy (`+16.38%` Core tilt)**, whereas **terminal `CODA` glyphs carry `39.01%` of Slot energy vs. `21.14%` of Domain energy (`+17.87%` Coda tilt)** (`[Onset + Domain-Root Core] + [Grammatical-Slot Coda]`).
  - **Differential Meaning Taxonomy (`102B`)**: Pairwise context substitutability across `22,578` stem pairs replicates blind from Odd to Even Quires (`r = +0.3775`, $p < 10^{-100}$), separating `36` intra-dialect allograph pairs (`kain <-> kaiin`), `6` cross-dialect cognates (`cheody <-> cthor`), `3` same-slot contrastive co-hyponyms (`shy <-> keeody`), and `89` nested hypernym/hyponym pairs (`aiin <-> dain`).
- **Local Diagram Band & Planar Graph Topology Falsification (`src/exp103_local_diagram_topology_and_spatial_correspondence.py`)**:
  - Segmenting `15` `$I=P` Pharmaceutical folios into `34` horizontal `[Container @Lc + Plant-Part @Lf -> Subjoined @P Paragraph]` bands (`12` multi-band pages) shows **non-significant intra-page band specificity** (`same-band <=1-edit match 16.84%` vs. `other-band on same page 13.09%`, within-page perm $p = 0.3319$) and **zero count isomorphism** between `@Lf` label count and `@P` token count (`r = -0.0250, p = 0.888`) or sub-clauses (`r = -0.1400, p = 0.430`). Similarly, `<fRos>` `3x3` planar `9`-disc grid proximity (`Mantel r = -0.0130, p = 0.5029`) and `Quire 13` `@Ln` nymph-to-same-page bath prose (`53.75%` vs. `53.63%`, $p = 0.4969$) are null.
- **Internal Rosetta Stone Search — Petersen–Stolfi Botanical Twins & Deconfounded Clock Sectors (`src/exp104_internal_rosetta_cross_folio_plant_twins.py`)**:
  - Testing all **`14` Petersen–Stolfi–Friedman cross-folio visual plant/root matches** in `ZL3b-n.txt` (`Herbal full-page drawing <-> Pharma miniature row/item`, annotated from botanical form without reading Voynich text) yields **null rare-stem Jaccard (`0.0537` vs. dialect-matched null `0.0489`, perm $p = 0.2388$)** and **null `@Lf -> Herbal` `<=1`-edit match (`9.29%` vs. `9.81%`, $p = 0.6363$)**. Across `471` clock-angle (`<!HH:MM>`) and cardinal (`<!N/S/E/W>`) loci on `28` circular diagrams, apparent raw angular alignment (`9.19%` vs. `7.72%`, $p = 0.0005$) is exposed by deconfounding as a **`10:30/12:00` ring-start convention**: restricting to non-initial `&Lz/+L` spoke labels collapses angular alignment to **`3.11%` vs. `2.91%` ($p = 0.2809$)**.

![Figure 26 — Pre-Registered Blind 'ary' vs 'aly' Terminator Forecast, 2D Orthogonal Sub-Stem Axes, Local Diagram Topology & Internal Rosetta Audit](../figures/fig26_exp101_104_ary_blind_2d_axes_topology_and_rosetta.svg)

---

### 28. Scribal Process Forensics & Cognitive Load, `5`-Family Cipher Fingerprinting, Anchor-Count Identifiability Phase Transition, and Reading-Order / `4`-Specialist Proper-Scoring Tournament (`exp105`–`exp108`)

- **Scribal Production Process Forensics — Out-of-Sample Surprisal, Hesitation & `d = 1` Inflection (`src/exp105_process_forensics_cognitive_load_and_slips.py`)**:
  - **Pre-Error Cognitive Load, Length-Controlled `,` Audit & Margin Ergonomics (`105A`)**: Cross-fitting `M3` out-of-quire across all `4,035` `@P` lines shows elevated surprisal not only on `[a:b]/?/<!corr?>` altered tokens (`3.669` vs. `2.637` b/ch, $p = 1.27\times 10^{-83}$), but crucially on **`100%` clean unaltered tokens `w_{j-1}` immediately preceding an alteration (`2.6932` vs. `2.5832` b/ch, `n = 573`, Mann–Whitney $p = 0.0085$, zero typo-OOV confound)**. Crucially, although raw token surprisal after narrow `,` gaps (`n = 2,419`) is lower (`10.544`b vs. `.` `11.637`b), this is explained by shorter fragment length (`3.815` vs. `5.019` chars): on **length-matched `4–5`-char words, `,` vs. `.` bits/char is null (`2.2705` vs. `2.2661` b/ch, $p = 0.2381$)**, whereas physical right-margin slack (`n = 1,165` lines) robustly anti-correlates with line-final clean word surprisal (`r = -0.0838, p = 0.0042`).
  - **Within-Folio `d = 1` Inflection vs. Visual Minim Copy Slips Across `S1`–`S5` (`105B`)**: Visual minim/loop confusions (`e/c, a/o, i/n, k/t, p/f`) at similar slots account for only **`3.3%–7.7%`** of local `d = 1` pairs across all 5 hands, whereas **directional slot-inflection concordance holds across `5 / 5` scribes (`56.9%–62.5%`; Blind Even Quires `3,928 / 6,924 = 56.73%` vs. `50.0%` random-slip null, exact binomial $p = 1.92\times 10^{-29}$)**.
- **Systematic `5`-Family Cryptographic Fingerprinting (`src/exp106_cipher_family_fingerprinting_and_cross_scribe_invariants.py`)**:
  - Encrypting authentic `76`-chapter *Macer Floridus* lines through `F1` Monoalphabetic (`Dist_8D = 11.83`, `6/8` invariants excluded `>3σ`), `F2` Verbose Homophonic (`15.09`, `7/8` excluded: `OOV r = +0.043, Wrap = 1.33`), `F3` Polyalphabetic Alberti (`26.00`, `8/8` excluded: `H2 = 4.61`b), and `F4` Arbitrary Nomenclator Codebook (`9.31`, `6/8` excluded: `OOV r = -0.006, Dom = 0.001`) quantitatively rules out classical unindexed substitution and codebook families against `F5` Position-Indexed Hybrid Productive Ledger (`Dist_8D = 7.42`, `OOV r = +0.395, Dom = 0.197, Wrap = 0.02`).
- **Anchor-Count (`k`) Identifiability Phase-Transition Curve & Botanical-ID Falsification (`src/exp107_crib_propagation_curve_and_botanical_id_falsification.py`)**:
  - **Crib Propagation Curve (`107A`)**: Across split halves (`N = 180` shared vocabulary) via Sinkhorn-calibrated relational belief propagation, `Top-1 / Top-5` lexical recovery scales from `k = 0` (`Macer 7.2% / 22.8%`; `MS 408 Odd<->Even 2.8% / 13.9%`) to `k = 20` (`Macer 15.8% / 34.1%`; `MS 408 8.0% / 25.2%`), `k = 40` (`Macer 23.9% / 45.2%`; `MS 408 12.4% / 33.0%`), and `k = 80` (`Macer 36.0% / 58.1%`; `MS 408 15.9% / 39.2%`), establishing that **`k ≈ 20–40` confirmed anchors** are needed to reach `25%–33%` Top-5 candidate propagation on MS 408.
  - **Published `# Plant ID:` Propagation Falsification (`107B`)**: Matching **`17` `ZL3b-n.txt` `# Plant ID:` Herbal folios (`87` same-dialect distinct-herb pairs)** to *Macer Floridus* Latin chapters yields **zero positive therapeutic-to-stem Mantel correlation (`r = -0.1753`, `5,000x` perm $p = 0.8732$)**, falsifying classical visual species identifications.
- **Reading-Order Geometry, `1`-Line Record Shuffle Hierarchy & `4`-Specialist Proper-Scoring Tournament (`src/exp108_reading_order_columnar_arrow_and_brier_tournament.py`)**:
  - **Horizontal vs. Columnar Coupling & Record Granularity (`108A`)**: Exact permutation-null-subtracted Stem MI (`N = 2,500` matched pairs) ranks **Horizontal `L -> R` (`0.1098` bits) `2.8x` above Vertical Same-Slot Columns (`0.0389` bits, paragraph topic priming) and `8.3x` above Line-Wrap (`0.0133` bits)** (`Rényi-2 arrow asymmetry ΔH2 = -0.0205`b on MS 408 lines vs. `+0.0296`b on *Macer*). On Held-Out Even Quires, shuffling paragraphs (`+0.00012` b/ch) or lines within paragraphs (`+0.00095` b/ch) barely changes cross-entropy, whereas **shuffling (`+0.15694` b/ch) or reversing (`+0.19087` b/ch) words within lines causes a `165x`–`201x` larger penalty**, proving MS 408 is organized as **self-contained `L -> R` 1-line records**.
  - **`4`-Specialist Blind Hypothesis Tournament (`108B`)**: Forecasting hidden 5-slot quintiles across `18,286` unseen Even-Quire tokens with line position completely masked, **`Specialist_A_Procedural_SubStem_Linguist` wins on every proper scoring rule (`Brier = 0.7233`, `Log-Loss = 2.0691`b, `Acc = 37.51%`, `Calibration ECE = 0.0289`)**, decisively outperforming `Specialist_B_Homophonic_Surface_Cipher` (`Brier = 0.7866, LL = 2.2897`b), `Specialist_D_MaxEnt_Marginal_Skeptic` (`Brier = 0.7973, LL = 2.3124`b), and `Specialist_C_Medieval_Herbal_Transfer` (`Brier = 0.8127, LL = 2.3934`b).

![Figure 27 — Scribal Process Forensics, 5-Family Cipher Fingerprinting, Anchor Phase-Transition Curve & 4-Specialist Brier Tournament](../figures/fig27_exp105_108_process_forensics_cipher_cribs_and_tournament.svg)

---

### 29. GPU Causal Transformer Primitive BPE Audit, Quill Ink-Dip Cycle, Blind Botanical Organ Counts, Zodiac `~30`-Day Number Anchors, Encrypted *Macer* Ground-Truth Patients, and *Vorlage* / Cross-Scribe Key Audits (`exp109`–`exp114`)

- **MDL-Optimal Primitive Glyph Alphabet & GPU Causal Transformer Audit (`src/exp109_mdl_optimal_primitive_alphabet_and_neural_lm.py`, `data/ms408_colab_gpu_transformer_mdl.json`)**:
  - **Tokenization-Invariant GPU Neural Sweep (`109A`)**: Training `15` PyTorch Causal Transformers (`3` layers, `d = 128, 4` heads) on a Google Colab Tesla T4 GPU across `merges = 0, 15, 35, 70, 110` on Odd Quires -> Blind Even Quires shows that merging `35` EVA compound ligatures (`ch, ol, dy, ok, ai, sh, che, in, qok, ee, aiin, or`) lifts MS 408's single-step symbol entropy `H2_sym` from `2.141`b to **`3.382`b — identical to raw Latin *Macer* (`3.383`b)**. Yet tokenization-invariant **Causal Transformer bits per raw character** is already minimal at `merges = 0` (**`1.9437` b/raw_ch**, rising to `1.9905` at `BPE-35` and `2.0299` at `BPE-110`), remaining **`0.49–0.97` b/raw_ch lower than *Macer* (`2.6289 -> 2.4358`) and *Dante* (`2.9401 -> 2.9169`)** — proving MS 408's deep neural predictability is not an EVA over-segmentation illusion.
  - **Primitive-Glyph `BPE-35` Structural Invariance (`109B`)**: Re-running zero-shot `OOV` Ridge/`OMP` and exact-normalized line-shuffle tests directly on the `H2`-matched `BPE-35` primitive glyph alphabet (`V = 64`) preserves **`OOV Ridge r = +0.5044` (`n = 125, 5,000x` perm $p = 0.00020$, `OMP k = 1: +0.4481 = 88.8%`)** and strong intra-line shuffle (`+0.0913` b/raw_ch) and reversal (`+0.1230` b/raw_ch) penalties.
- **Physical Quill Ink-Dip Cycle vs. Viterbi Sub-Clauses & `M3` Surprisal (`src/exp110_ink_dip_cycle_and_surprisal_sync.py`, `data/ms408_colab_ink_dip_and_vision_objects.json`)**:
  - Extracting parchment-normalized per-token ink darkness across `26` prose pages (`8,549` tokens) of the Yale Beinecke MS 408 PDF shows on validated-sync pages (`sync_r >= 0.35`, `5` pages, `1,473` tokens, `81` quill ink-dip events; mean inter-dip span `122.0` chars, `CV = 0.92`) that **quill ink-dips do NOT align with Viterbi sub-clause resets (`3.70%` vs. baseline `6.11%`, page-clustered `2,000x` perm $p = 0.8886$; all-26-page $p = 0.3558$)**, while tokens written immediately at an ink-dip exhibit **elevated `M3` surprisal (`2.8149` vs. `2.4633` b/ch, MW $p = 0.0213$, page-clustered `2,000x` perm $p = 0.0100$; all-26-page page-clustered $p = 0.0070$)**.
- **Text-Blind Botanical Organ Counts & Page-Layout Close-Wrap Geometry (`src/exp111_blind_organ_counts_and_page_layout_geometry.py`)**:
  - Counting segmented visual botanical organs (`leaves, flowers, roots`) blind to Voynich text across `85` homogeneous Currier-A Scribe-1 Herbal folios yields **null correlation with folio token volume (`r = -0.0374, p = 0.7341`) and paragraph count (`r = +0.1534, p = 0.1611`), and `0 / 240` top-80 stems x 3 organ counts surviving `BH-FDR < 0.05` (`min q = 0.6009`)**. Conversely, physical **text-close-wrap `%` around the plant drawing** significantly shortens mean words per line (`r = -0.2563, p = 0.0179`) without altering line-final `-m` closure (`r = -0.1309, p = 0.2324`).
- **Number Anchors Without Lexical Assumptions — Zodiac `~30`-Day Nymph Slots & Countable Elements (`src/exp112_number_anchors_zodiac_day_slots.py`)**:
  - Across `10` Zodiac signs (`294` ordered `@Lz` nymph labels), labels at matching calendar day-slots (`|Δk| <= 1`) show **no excess stem similarity (`0.0090` vs. distant `0.0080`, `3,000x` independent per-sign circular-shift perm $p = 0.2552$)** and **no monotonic day-index drift** in word length (`p = 0.125`), `ok-` (`p = 0.649`), or `ot-` (`p = 0.929`), ruling out overt day numerals. Across `31` diagram folios (`>= 4` labeled items), higher countable element density correlates with shorter mean label length (`r = -0.3676, p = 0.0419`) and lower label TTR (`r = -0.3706, p = 0.0402`).
- **Strict 3-Party Zero-Leakage Blind Calibration on `5` Encrypted *Macer Floridus* Patients (`src/exp113_end_to_end_encrypted_macer_benchmark.py`)**:
  - Under a strict 3-party blind protocol (`Party A` encrypts `Even` chapters with a withheld secret key; `Party B` receives ONLY `plain_odd` + opaque `enc_even` + `k` cribs with ZERO ground-truth leakage; `Party C` grades frozen predictions after decoding): **Tier 1 (Macro Role Accuracy)** reaches **`88.2%–90.7%`** on `P1–P4` (`69.6%` on `P5 Alberti`); **Tier 2 (`OOV` char-to-slot `r`)** cleanly separates `Nomenclator` (`-0.045`) vs. `Monoalphabetic` (`+0.276`) vs. `Odd-only Slot-Indexed` (**`+0.582` — matching MS 408's `+0.604`**) vs. `Homophonic 2:1` (`+0.086`) vs. `Alberti` (`-0.278`); and **Tier 3 (Blind Exact Plaintext Top-1)** reaches **`14.8%–25.9%` (`k = 0`) -> `37.2%–38.1%` (`k = 40`)** on bijective ciphers, dropping to **`7.3% -> 16.6%`** on 2-to-1 homophony and **`0.7% -> 4.9%`** on polyalphabetic Alberti.
- ***Vorlage* Exemplar Line-Width Periodicity & Cross-Scribe Key Conversion Audit (`src/exp114_vorlage_line_width_periodicity_and_scribe_maps.py`)**:
  - Testing `Lag 1..20` alteration autocorrelation across paragraphs (`>= 25` words) yields **null fixed *Vorlage* line-width periodicity across all 3 major scribes after max-lag correction** (`Scribe 1` peak `12w, z = +2.74, p = 0.0919`; `Scribe 2` peak `8w, z = +1.81, p = 0.5185`; `Scribe 3` peak `15w, z = +1.39, p = 0.8152`, with significant immediate `Lag-1` smudge clustering `z = +3.25` in Scribe 3). Across matched cross-scribe functional twins (`S1<->S2: 86`, `S2<->S3: 36`, `S1<->S3: 79`), **only `0.0%–2.5%` are explained by a 1-char cipher-key substitution**, falsifying simple single-letter key swaps between scribes.

![Figure 28 — GPU Causal Transformer BPE MDL Audit, Quill Ink-Dip & Blind Organ Counts, Zodiac 30-Day Slots, Encrypted Macer Patients & Vorlage/Scribe Audits](../figures/fig28_exp109_114_primitive_bpe_ink_dip_numbers_patients_and_vorlage.svg)

---

### 30. GPU Transformer vs. Human `M3` Residual & Attention Anatomy, Within-Subclause Arrow of Time, Historical 1-Line Record Formats & Automated Crib-Screening CLI (`exp115`–`exp118`, `voynich_crib_test.py`)

- **GPU Causal Transformer vs. Human `M3` Residual & Attention Head Anatomy (`src/exp115_transformer_vs_m3_residual_and_attention_anatomy.py`, `src/colab_gpu_transformer_residual_and_formats.py`, `data/ms408_colab_gpu_transformer_residual_and_attn.json`)**:
  - Pairing `17,227` Blind Even-Quire tokens scored by the 3-layer Colab Tesla T4 Causal Transformer (`1.8341 b/ch` full stream / `2.1219 b/ch` on words) against human `M3` (`2.5992 b/ch`) shows **`Spearman r = +0.7898` (`p < 1e-300`)** token-level surprisal agreement. Dissecting the residual gap (`M3 - Transformer`) proves the neural advantage is driven by **same-folio lexical caching (`Tr = 1.722` vs. `M3 = 2.285 b/ch`, MW $p = 1.67\times 10^{-14}$; `47.5%` of Top-200 neural-wins tokens vs. `32.4%` baseline)** and **`2–4`-word local sub-clause attention (`L1: 17.9%`, `L2: 17.4%` vs. `prev1_domino 13.9%–15.2%`; `L0` focuses `33.5%` on intra-word morphology; `L2` allocates `50.9%` to cross-line page cache)** — rather than hidden long-range cipher keys.
- **Within-Subclause Directional Arrow of Time & Reversed-Viterbi Selection-Bias Control (`src/exp116_within_subclause_arrow_of_time_and_predictability.py`)**:
  - Segmenting Blind Even Quires into `2,770` Viterbi sub-clauses (`exp97`) resolves the whole-line arrow-of-time puzzle: **within sub-clauses, MS 408 exhibits a strong directional arrow (`Rényi-2 ΔH2 = +0.1316b, z = +7.11, p = 0.0010`; exact-normalized 1st-order stem Markov `Fwd - Rev = +0.3325b`, clause $p = 6.00\times 10^{-14}$, folio-clustered `n = 83` folios Wilcoxon $p = 4.73\times 10^{-6}$), matching 11th-century Latin *Macer Floridus* (`+0.3256b`)**, whereas **cross-subclause reset boundaries (`1,002` pairs) carry the opposite sign (`ΔH2 = -0.1630b`)**. Crucially, running the **exact same Odd-trained Viterbi parser on time-reversed Blind Even lines (`ws[::-1]`) yields a clean null (`ΔH2 = +0.0024b, z = +0.15, p = 0.9141`; Markov `Δ = +0.0730b, p = 0.198`)**, proving the signal is not a Viterbi selection-bias artifact.
- **Historical 1-Line Record Formats & Constructed Asemic Script Benchmark (`src/exp117_historical_record_formats_and_asemic_comparison.py`)**:
  - Benchmarking on Colab Tesla T4 GPU positions **MS 408 (`1.8341 b/ch`, `2.3x` multi-line intra/inter shuffle ratio, `OOV r = +0.604`)** squarely between a **Synthetic 15c-Style 9-Slot Tabular Ledger Probe (`0.4975 b/ch`, dynamic `OOV r = +0.748`)** and authentic medieval verse (***Macer* `2.4358 b/ch`, dynamic `OOV r = +0.322`**, ***Dante* `2.9169 b/ch`**), while cleanly separating MS 408 from **Constructed Asemic Phonotactic Books (`2.7303 b/ch`, zero intra-line shuffle penalty, `OOV r = 0.000`)**.
- **Automated Crib-Screening CLI Calibration (`voynich_crib_test.py`, `src/exp118_blind_crib_screening_and_glossary_benchmark.py`)**:
  - Evaluates any proposed `voynich_stem,plaintext_word` CSV glossary on anchor-submatrix relational alignment permutation `z/p`, positional slot concordance, and `<EOS>` alignment. Across `30` draws per `k`, separates true encrypted-*Macer* cribs (`CompZ = +7.32..+14.12`) from bogus/random Voynich-Latin glossaries (`CompZ ≈ 0.0`) at **`AUROC = 0.9867` (`k = 10`, `TPR = 70.0%`) -> `1.0000` (`k = 20`, `TPR = 96.7%`) -> `1.0000` (`k = 35`, `TPR = 100.0%, FPR = 0.0%`)**.

![Figure 29 — GPU Transformer Residual & Attention Anatomy, Within-Subclause Arrow of Time, Historical Record Formats & Crib-Screening CLI Calibration](../figures/fig29_exp115_118_gpu_residual_subclause_arrow_formats_and_crib_cli.svg)

---

### 31. GPU Sparse Autoencoder & Cache Closure, Cache-Masked First-Occurrence Generalization, Non-Circular Interior `-m/-g` Audit & Glossary Screening (`exp119`–`exp122`)

- **`M3 + Folio Cache` Structural Closure & Colab GPU Sparse Autoencoder (`src/exp119_m3_cache_closure_and_sae_mechanistic.py`, `src/colab_gpu_transformer_sae_mechanistic.py`, `data/ms408_colab_gpu_sae_mechanistic.json`)**:
  - Adding a 1-parameter causal same-folio unigram lexical cache (`λ = 0.14`, exact `sum_w P == 1.0`) to `M3` saves **`+1,878.2` bits across `7 / 7` multi-line Even Quires (`Wilcoxon p = 0.00781`; note: Quire `L` has no `@P` prose pairs, leaving `7` of `8` Even Quires eligible for same-folio prose caching)**, confirming real page-level lexical caching while closing `4.3%` of the word-level `M3` vs. char-level Transformer gap (`+0.0206` of `+0.4773 b/ch`). Training an L1-regularized **`128 -> 512` ReLU Sparse Autoencoder** on `17,228` Layer-2 word-final residual vectors on Colab Tesla T4 GPU (`R^2 = 0.9985`, `443` active features `>=30` firings) shows strong monosemantic macro features (`|r| >= 0.25`) self-organizing around **`rel_pos` (`15`), `-y` (`12`), `-n` (`4`), `Currier B` (`4`), `-dy` (`4`), and `-m` (`3`)**.
- **Cache-Masked First-Occurrence-Only Generalization Audit (`src/exp120_cache_masked_novel_token_generalization.py`)**:
  - Masking **`100%` of same-folio repeated tokens** (`7,569` strictly first-occurrence tokens on Blind Even folios) **strengthens** Odd->Even slot transfer (**`r = +0.2732, p = 1.22e-129`** vs. repeated tokens `r = +0.1485`) and preserves **zero-shot `OOV` Ridge predictability (`n = 99` unseen stems, first occurrences only: `r = +0.5498, 3,000x perm p = 0.00033`)**, proving MS 408's sub-stem grammar is genuine generalizable structure rather than page-copying memory.
- **Sub-Clause Syntactic Archetypes & Non-Circular Interior `-m/-g` Self-Correction (`src/exp121_subclause_syntactic_archetypes_vs_medieval_recipes.py`)**:
  - Across `2,770` Blind Even-Quire sub-clauses (`mean = 6.40` words vs. *Macer* `6.27w`, *Apicius* `9.22w`; top templates `R1->R4`, `R1->R3`, `R0->R3`, `R1->R2`), a **non-circular (zero-Viterbi) verification** testing whether the word immediately following a strictly line-interior `-m/-g` token (`n = 69`) resets to an earlier Odd-trained slot yields a **clean NULL (`next-word Odd slot = 0.5316` vs. non-`-m` `0.4988`, position-matched `Δ = +0.0442`, MW $p = 0.9568$)** — showing that the raw Viterbi `3.94x` interior `-m/-g` spike was Viterbi emission circularity and confirming `-m/-g` is primarily a physical line-final marker (reclassified as `null_result` in `results/fdr_and_integrity_audit.json`).
- **Representative Published Glossary Screening via `voynich_crib_test.py` (`src/exp122_published_decipherment_proposals_screening.py`)**:
  - Applying `voynich_crib_test.py` (`500x` random-bijection permutations) passes the **Positive Control (`25` true *Macer* cribs: `RelZ = +16.90, p = 0.0020, Slot r = +0.834, EOS r = +0.960, CompZ = +15.60 -> PASS`)**, while rejecting representative test sets **Proposal A (Latin/Romance function & herbal glosses, `k = 15: RelZ = -0.78, CompZ = -1.79 -> REJECT`)**, **Proposal B (Botanical content noun/verb glosses, `k = 13: RelZ = -0.30, CompZ = -1.39 -> REJECT`)**, and the **Negative Control (`25` random pairs: `CompZ = -1.34 -> REJECT`)**.

![Figure 30 — GPU Sparse Autoencoder & Cache Closure, Cache-Masked OOV Generalization, Non-Circular Interior -m/-g Audit & Published Glossary Screening](../figures/fig30_exp119_122_sae_cache_mask_clause_archetypes_and_glossary_screen.svg)

---

### 32. GPU SAE Causal Activation Steering, Zero-Text `DINOv2` Handwriting Manifold, Strict Global First-Occurrence `OOV`, Lexical Cache Decay, Counterfactual Mutation & Crib Stress Calibration (`exp123`–`exp128`)

- **Causal Activation Steering & Feature Ablation on Colab GPU SAE (`src/exp123_sae_causal_steering_and_ablation.py`, `src/colab_gpu_sae_causal_steering.py`, `data/ms408_colab_gpu_sae_causal_steering.json`)**:
  - Moving from correlational probing to **causal intervention** on Tesla T4 GPU: zero-ablating the `12` `rel_pos` SAE features degrades Blind Even-Quire cross-entropy by **`+0.06384 b/ch` (`22.0x` larger than ablating `12` random features `+0.00290 b/ch`)**, ablating `8` `currier_B` features adds `+0.03203 b/ch` (`11.0x`), and ablating `6` `ends_m_g` features adds `+0.02243 b/ch` (`7.7x`). Injecting `+1.5 * v_pos` during inference **causally lifts `P('m')` from `0.00586 -> 0.00803` (`1.37x`, vs. `-1.5`: `0.00422`) and `P('\n')` from `0.02987 -> 0.04837` (`1.62x`, `2.80x` swing vs. `-1.5`: `0.01730`, random ctrl `0.02732`)**, while `v_CurB` steering cleanly modulates `P('y'|'d')` (`0.1836` vs. `0.2486`, random flat at `0.2154`).
- **Zero-Text `DINOv2-ViT-S/14` Handwriting Manifold on Yale Beinecke Scans (`src/exp124_dinov2_handwriting_manifold.py`, `src/colab_gpu_dinov2_handwriting_manifold.py`, `data/ms408_colab_gpu_dinov2_handwriting.json`)**:
  - Extracting **`1,639` raw ink patches across `137` folios** directly from the public-domain Yale Beinecke MS 408 PDF (zero EVA text input, PCA-32 explains `87.7%` variance) achieves **`46.0%` (`63 / 137`) blind `LOQO` 5-scribe classification accuracy (`3,000x` quire-level perm $p = 0.00033$)** and aligns raw ink-pixel distance with EVA lexical distance across all `136` prose folios (**`Mantel r = +0.2044, 2,000x perm p = 0.00050`**), whereas within Scribe-1 Herbal (`87` folios) the correlation is null (`r = +0.0380, p = 0.0755`), proving the pixel-to-text coupling is driven by cross-scribe paleography <-> lexical dialect alignment.
- **Strict Global First-Occurrence `OOV` Generalization & Folio-Clustered 95% CI (`src/exp125_global_first_occurrence_oov.py`)**:
  - Restricting evaluation strictly to **globally novel singletons** appearing for the very first time in the entire manuscript on Blind Even Quires (`0` Odd-Quire occurrences, `83` folios) yields **`r = +0.3967` (`n = 2,694` peeled stems, `3,000x perm p = 0.00033`, folio-clustered bootstrap 95% CI `[0.3523, 0.4393]`)** and **`r = +0.4513` (`n = 3,030` raw words, `p = 0.00033`, 95% CI `[0.4138, 0.4881]`)**.
- **Lexical Cache Spatial Decay Curve & Working-Memory Horizon (`src/exp126_lexical_cache_spatial_decay.py`)**:
  - Content-word Jaccard enrichment decays monotonically with line distance from **`3.08x` at Lag 1** (`n = 3,547` line pairs) -> `2.87x` (Lag 2–3) -> `2.73x` (Lag 5) -> `2.42x` (Lag 8) -> **`1.76x` at Lag 12** (**`Spearman r = -0.929, p = 0.0025`, fitted exponential half-life = `13.2` lines**). At macro codicological scales, same-dialect content Jaccard drops from **`2.03x` (`SameLeaf Recto<->Verso`, `n = 117`)** / `1.83x` (`SameBifolio Conjoint`, `n = 200`) / `1.93x` (`SameQuire Non-Conjoint`, `n = 864`) to `1.00x` (`DiffQuire` baseline, `n = 8,581`).
- **Counterfactual Sub-Stem Mutation & Information-Channel Masking (`src/exp127_counterfactual_mutation_and_masking.py`)**:
  - Synthetically mutating `Prefix`, `Core`, or `Coda` across `300` unseen `OOV` stems proves **`|Δ Slot|: Coda (0.0515) > Prefix (0.0407) > Core (0.0347)` (`Coda > Core Wilcoxon p = 3.77e-19`)**. On Blind Even-Quire 5-role classification (`All 4 Channels = 58.86%`), masking **`Prefix + Core` collapses accuracy to `42.32%` (`-16.54 pp`)**, whereas masking `Line Position` (`59.84%`), `PrevWord Context` (`60.27%`), or `Coda` (`60.43%`) does not hurt accuracy.
- **Crib CLI 5-Regime Stress Calibration & Pre-Registered Top-10 Blind Forecast (`src/exp128_crib_stress_and_top10_forecast.py`)**:
  - Stress-testing `voynich_crib_test.py` achieves **`5 / 5` exact calibration**: `Exact Macer (CompZ = +14.49 -> PASS)`, `50% Corrupted Macer (+7.86 -> PASS)`, and `Cross-Author Pliny vs. Macer (+4.04 -> PASS)` all pass, while `Word-Order Reversed Macer (-3.57 -> REJECT)` and `Random-25 (+0.16 -> REJECT)` are cleanly rejected. Pre-registered top-10 Odd stems forecast Blind Even multi-cue behavior at **`Slot r = +0.697 (MAE = 0.027)`**, **`<EOS> r = +0.515 (MAE = 0.023)`**, and **`Herbal-Share r = +0.442 (MAE = 0.120)`**.

![Figure 31 — GPU SAE Causal Activation Steering, Zero-Text DINOv2 Handwriting Manifold, Global 1st-Occurrence OOV, Cache Decay, Mutation/Masking & Crib Stress Calibration](../figures/fig31_exp123_128_causal_steering_dinov2_hw_decay_mutation_and_stress.svg)

---

### 33. Zero-EVA Raw-Pixel Visual Glyphs, 6-Layer Full-Page Transformer Horizon, Currier A→B Twin Steering, Unsupervised `DINOv2` Botanical Twins, Multi-Corpus Geometry & Constrained EM Decipherment Boundary (`exp129`–`exp134`)

- **Zero-EVA Mechanical Visual Glyph Quantization & Paint-Free Text-Band Scribe Re-Audit (`src/exp129_zero_eva_dinov2_visual_glyphs.py`, `src/colab_gpu_v660_breakthrough_suite.py`, `data/ms408_colab_gpu_v660_breakthrough.json`)**:
  - Segmenting `2,627` raw ink glyphs directly from horizontal text bands of `45` dense prose folios in the public-domain Yale Beinecke MS 408 PDF (zero human EVA transcription!) and quantizing `DINOv2-ViT-S/14` embeddings into `K = 25, 40, 60` visual alphabets reproduces **mid-paragraph line-break reset directly on raw pixels (`K = 25: InLine MI = +0.871b, p = 0.0025 vs Wrap +0.043b, p = 0.244, Retention = 4.9%`; `K = 40: +1.021b vs +0.025b, Retention = 2.4%`; `K = 60: +0.762b vs +0.019b, Retention = 2.5%`)**. Crucially, restricting `DINOv2` 5-scribe `LOQO` strictly to **low-saturation paint-free text-band patches (`136` folios, `129B`)** drops accuracy from `Exp124`'s `46.0%` down to **`30.15%` (`3,000x` quire-perm `p = 0.351`, null)** — honestly exposing that whole-page visual scribe classification was aided by illustration/section layout cues.
- **6-Layer `d = 256` Full-Page Context Transformer vs. `Exp55` LZMA Horizon (`src/exp130_full_page_deep_transformer_horizon.py`)**:
  - Scaling a `~5M`-parameter 6-layer `d = 256` Causal Transformer on Tesla T4 GPU from **`ctx = 64` (1-line: `1.9178 b/ch`, LineShuf `1.9257`, OrderGain `+0.0079`)** to **`ctx = 256` (`1.9582 b/ch`, OrderGain `+0.0112`)** and **`ctx = 1024` (full-page: `2.1908 b/ch`, OrderGain `+0.0071`)** confirms `Exp55`'s local horizon: expanding context to full pages does not reveal hidden long-range cross-line syntax.
- **Word-Level `Currier A -> B` Causal Steering onto `Lag-2` Twin Pairs (`src/exp131_currier_ab_twin_causal_steering.py`)**:
  - On Blind Even Currier-A contexts (`466` positions across `13` Odd-learned `Lag-2` twin pairs), the paired Currier-B twin already carries a strong baseline margin (`+0.8903` nats above non-twin B words), while injecting `+2.0 * v_CurB` shifts all B words broadly (`margin = +0.8093`, specific twin lift `-0.0810`, vs random `+0.8626`), characterizing Currier-B steering as a global dialect register shift rather than a 1-to-1 lexical substitution table.
- **Unsupervised `DINOv2` Botanical Visual Twins Re-Match of `Exp104` (`src/exp132_unsupervised_dinov2_botanical_twins.py`)**:
  - Top-25 cross-quire, same-dialect/same-scribe unsupervised `DINOv2` plant twins show elevated rare content-stem Jaccard on RGB crops (`canopy: 1.49x, p = 0.0014`; `foliage: 1.44x, p = 0.0016`; `root: 1.40x, p = 0.0058`), **whereas stripping color pigments and ink text (`foliage_texterased_gray`) drops the signal to null (`1.20x, p = 0.0842`)**, matching `whole` (`1.20x, p = 0.0830`) and reconciling `Exp68B` with `Exp104`.
- **Position- & Dialect-Controlled Residual Semantic Persistence & Multi-Corpus Transformer Geometry (`src/exp133_residual_semantic_space_and_cka_geometry.py`)**:
  - Restricting strictly to **same-slot (`|Δpos| <= 0.05`) Currier-B stem pairs (`1,131` pairs across `98` shared stems)** confirms strong Odd->Even residual semantic neighborhood persistence (**`Spearman r = +0.5735, p = 6.89e-100`**). Across `7` corpora, 3-layer Transformer Layer-2 effective rank places **`MS 408` (`13.35`, `Top10Var = 88.9%`)** between `Constructed Asemic Book` (`10.29`) and `Old Italian` (`14.17`) / `Synthetic 15c Tabular Probe` (`20.79`) / `Pliny` (`21.79`) / `Macer` (`24.84`) / `Apicius` (`30.98`).
- **Constrained Structural-Prior Hungarian-EM Decipherment Attempt & SHA-256 Pre-Registered Forecast (`src/exp134_constrained_em_decipherment_and_prereg_semantic.py`)**:
  - Combining all structural priors (`slot`, `<EOS>`, frequency rank, and iterative transition-PMI EM) cracks **strictly held-out Encrypted *Macer* (`53.3%` exact Top-1 recovery, `RelZ = +6.99, CompZ = +8.53 -> PASS`)**, yet on **Blind Even MS 408** yields only **`RelZ = +0.56 (p = 0.2537), Slot r = +0.649, CompZ = +3.48 -> BORDERLINE`** — proving unanchored statistical alignment cannot recover plaintext words without external bilingual cribs. A cryptographically SHA-256-hashed 10-stem pre-registered blind forecast (`196c63e246b41938...`) beats the `0.2500` uninformative Brier baseline on all three axes (`LateSlot = 0.2309`, `<EOS> = 0.0807`, `Herbal = 0.1736`).

![Figure 32 — Zero-EVA Raw-Pixel DINOv2 Visual Glyphs, 6-Layer Full-Page Transformer Horizon, Currier A->B Twin Steering, Unsupervised DINOv2 Twins, Multi-Corpus Geometry & Constrained EM Boundary](../figures/fig32_exp129_134_zero_eva_glyphs_fullpage_lm_twin_steer_cka_and_em.svg)

---

### 34. Strictly Binarized Zero-EVA Visual Grammar, Gromov-Wasserstein Graph Geometry, Single-Model RoPE Window Scaling & Pigment/Soft-EM Final Audits (`exp135`–`exp138`)

- **Strictly Binarized & Height-Normalized Zero-EVA Visual Grammar & OOV (`src/exp135_binarized_zero_eva_visual_grammar.py`, `src/colab_gpu_v670_suite.py`, `data/ms408_colab_gpu_v670_suite.json`)**:
  - Applying per-folio adaptive binarization (pure black-on-white `0`/`255`) and fixed `140px` height normalization centered on a `224x224` white canvas across `3,495` ink glyphs (`64` Odd + Even prose folios, `K = 40`, zero human EVA text!) physically eliminates illumination, parchment tint, and line-height continuity leaks. Even under strict binarization, **within-line coupling matches EVA's exact magnitude (`InLine MI = +0.1527b, p = 0.0025`) while across-line-wrap coupling collapses to statistical null (`Wrap MI = +0.0341b, p = 0.1596`, Retention `22.3%`)**, and **zero-EVA visual word morphology trained on Odd Quires predicts blind Even-Quire line position (`All n = 1,095: r = +0.0732, p = 0.0154`; `Visual OOV n = 280: r = +0.1157, p = 0.0532`)**.
- **Entropic Gromov-Wasserstein (GW) Optimal Transport Graph Geometry (`src/exp136_gromov_wasserstein_graph_geometry.py`)**:
  - Computing entropic GW distances on GPU between MS 408 Currier-B co-occurrence distance matrices and medieval corpora yields `Null_Shuffled_MS408 (0.0369, mean_D = 0.166) < Pliny (0.0671) < Vitruvius (0.0945) < Isidore (0.1450) < Macer (0.1925) < Apicius (0.2380)` — honestly showing that unnormalized GW tracks graph density (`mean_D`) and does not uniquely single out *Macer*, whereas `Exp133A`'s `2,000x` **stem-node-level Mantel permutation test** rigorously confirms residual same-slot co-occurrence persistence (`r = +0.5735, p = 0.00050`).
- **Single-Model RoPE Causal Transformer Inference-Window Scaling (`src/exp137_rope_single_model_window_scaling.py`)**:
  - Resolving `Exp130`'s training-budget confound by evaluating **ONE single 4-layer `d = 192` RoPE Transformer (`1.8M` params)** across sliding inference windows `W ∈ {16, 32, 64, 128, 256, 512, 1024}` on Blind Even Quires yields **`W=16: 1.94831 -> W=32: 1.92130 -> W=64: 1.89536 -> W=128: 1.88158 -> W=256: 1.87424 -> W=512: 1.86942 b/ch`** (`W=1024` extrapolates to `1.93327`). Exactly **`67%`** of the total window gain (`-0.0530` of `-0.0789 b/ch`) occurs inside a **single line (`W = 16 -> 64`)**, and the remaining **`33%`** (`W = 64 -> 512`) decays over ~`8–10` lines, matching `Exp126`'s `13.2`-line lexical cache half-life!
- **Scribe-1 Herbal Pigment Palette Audit & Many-to-Many Soft Sinkhorn-EM (`src/exp138_pigment_palette_and_soft_em_audit.py`)**:
  - Grouping all `87` Scribe-1 Herbal-A folios by dominant z-scored pigment palette (`Blue_Teal: 28`, `Green_Foliage: 22`, `Dark_Umber: 20`, `Red_Crimson: 17`) yields **`0 / 50` top Herbal stems surviving BH-FDR `< 0.05` (`min q = 0.6507`)**, closing the final categorical color-to-stem hypothesis. Relaxing `Exp134`'s 1-to-1 Hungarian constraint to **many-to-many soft Sinkhorn / Variational EM (`k = 30, τ = 0.25`)** recovers **`56.7%` Top-3 (`40.0%` Top-1, `MeanMaxP = 0.275`, entropy `3.47b`)** on strictly held-out encrypted *Macer* while producing a diffuse posterior on MS 408 (`MeanMaxP = 0.143`, entropy `4.13b`).

![Figure 33 — Binarized Height-Normalized Zero-EVA Visual Grammar, Gromov-Wasserstein Graph Geometry, Single RoPE Window Scaling & Pigment/Soft-EM Audit](../figures/fig33_exp135_138_binarized_zero_eva_gw_rope_window_and_pigment_em.svg)

---

### 35. Strictly Inductive Zero-EVA, 8-Typology Writing-System Map, Rank-Normalized GW & Residual Topics, Held-Out Multi-Cipher Soft-EM & Final Graduation Critic (`exp139`–`exp143`)

- **Strictly Inductive Odd-Only Zero-EVA Visual Grammar & Neural BPC (`src/exp139_strictly_inductive_zero_eva.py`, `src/colab_gpu_v680_suite.py`, `data/ms408_colab_gpu_v680_suite.json`)**:
  - Resolving `Exp135`'s transductive clustering caveat: fits `DINOv2-ViT-S/14` K-means (`K = 25, 40, 60`) **strictly on `5,182` Odd-Quire binarized, height-normalized ink glyphs ONLY**, SHA-256 freezes the centroids, and assigns `2,371` Blind Even-Quire glyphs without ever touching Even images during clustering. Across **all three `K` values**, Blind Even reproduces both **mid-paragraph line-break reset (`K=25: +0.1747b, p = 0.0025 vs Wrap -0.0132b, p = 0.599`; `K=40: +0.0889b vs +0.0182b, p = 0.284`; `K=60: +0.0698b vs +0.0258b, p = 0.247`)** and **blind visual word slot transfer (`K=25: r = +0.0682, p = 0.0073`; `K=40: r = +0.0658, p = 0.0096`; `K=60: r = +0.0735, p = 0.0038`)**, while a Zero-EVA `K=40` Causal Transformer scores `4.0900` intact vs `4.1393` word-shuffled BPC.
- **Cross-Typological & Writing-System Fingerprint Map (`src/exp140_cross_typological_writing_system_map.py`)**:
  - Benchmarking `8` writing systems/typologies under an identical 3-layer Causal Transformer (`BPC`, Layer-2 `EffRank`) places **`MS408_Voynich` (`BPC = 1.9606, EffRank = 13.55`)** closer to the **synthetic** `Agglutinative_Suffix_Stack` probe (`1.4945, 11.29`) and `Constructed_Asemic` (`1.9651, 10.86`) than to regex-transformed `Semitic_Abjad_Consonantal` (`3.1101, 19.53`), `Macer_Latin_Inflected` (`2.9953, 24.38`), regex-transformed `Medieval_Abbreviated_Latin` (`3.1246, 23.52`), `Chinese_Bencao` (`7.4151, 67.79`), or `Mandarin_Pinyin` (`10.4386`). *(Note: `Exp147` replaces all synthetic/regex probes with authentic real-world natural languages!)*
- **Rank-Normalized Gromov-Wasserstein & Residual Currier-B Topic Axes (`src/exp141_rank_normalized_gw_and_residual_topics.py`)**:
  - Quantile-normalizing every distance matrix to `mean_D = 0.4889` identically removes `Exp136`'s density confound: **`Apicius_Recipes` ranks `#1` closest to MS 408 (`GW = 0.09731 < Null_Shuffled 0.10858`)**, while spectral decomposition of `Exp133A`'s Currier-B residual co-occurrence matrix uncovers a strong out-of-sample **Topic Axis 1 (`Odd -> Blind Even |r| = 0.6003`)** and Axis 2 (`|r| = 0.3525`).
- **Strictly Disjoint 3-Way Multi-Cipher Soft-EM & Anchor-Diversity Phase Transition (`src/exp142_multicipher_blind_soft_em_and_anchor_diversity.py`)**:
  - Using strictly disjoint 3-way splits (`plain_ref`, `cipher_train`, `cipher_test`), Soft Sinkhorn-EM cleanly separates **Bijective (Token `Top-3 = 61.3%`, Type `Top-3 = 59.1%`)** and **Homophonic 2:1 (Token `Top-3 = 66.0%`, Type `Top-3 = 46.4%`)** ciphers from **Random Null (Token `42.0%`, Type `34.8%`)**, and climbs to **`67.5%–69.8%` unanchored Top-3** with `k = 5` external anchors.
- **Final "Graduation Exam" Sufficient Generator vs. Adversarial Critic (`src/exp143_final_graduation_generator_and_adversarial_critic.py`)**:
  - Across `74` Blind Even-Quire folios, a 5-fold CV adversarial critic drops from `AUROC = 0.9565` (Memoryless Unigram) to **`0.7922`** (Dialect + 5-Slot) and **`0.8055`** (Dialect + 5-Slot + Sub-Clause Reset + `13.2`-Line Cache), eliminating `H2` and Lag-1 cache discrepancies while pinning the chief remaining residual to **folio-specific hapax novelty (`hapax_ratio Cohen's d = 0.742`)**.

![Figure 34 — Strictly Inductive Zero-EVA, 8-Typology Writing-System Map, Rank-Normalized GW, Held-Out Multi-Cipher Soft-EM & Final Graduation Critic](../figures/fig34_exp139_143_inductive_zero_eva_typology_norm_gw_anchors_and_graduation.svg)

---

### 36. Folio Hapax Anatomy & Graduation Re-Exam, Semantic-vs-Meaningless LOCO, Slot-Orthogonalized Pure Topics, Authentic 9-Language Typology & Zero-EVA Cache Ceiling (`exp144`–`exp148`)

- **Folio-Specific Hapax Taxonomy & 6-Tier Graduation Re-Exam (`src/exp144_folio_hapax_anatomy_and_graduation_reexam.py`, `src/colab_gpu_v690_suite.py`)**:
  - Decomposing all `9,694` Blind Even-Quire folio hapax types reveals `27.1%` global hapax, `27.1%` folio-exclusive, and **`36.72%` OOV morphological innovations** (within Levenshtein `d=1` or Odd prefix+coda recombination); section identity significantly predicts folio hapax rate beyond length and dialect (**partial `r = +0.2251, p = 0.0420`**). Under strictly **inside-fold standardized 5-fold CV**, `M1 (Dialect+5-Slot)` achieves `AUROC = 0.8009` (`hapax d = 0.095`), whereas naively adding global cache (`M2: 0.9059`), small topic draw (`M3: 0.9484`), or prefix+stem+coda splicing (`M4: 0.9914`, `char_H2 d = 1.542`) degrades realism, and a **Colab GPU 5-fold Neural 1D-CNN Critic** still catches `M1 (0.9729)`, `M4 (0.9979)`, and `M5` Neural Char LM + Cache (`0.9976`) — demonstrating that real MS 408 simultaneously balances local cache reuse, high folio-hapax novelty (`0.829`), and tight bigram phonotactics (`H2`).
- **Meaning-Bearing vs. Structure-Matched Meaningless LOCO Benchmark (`src/exp145_semantic_vs_meaningless_loco_benchmark.py`)**:
  - Evaluating an alphabet-agnostic 12-feature discriminator across `5` authentic Latin semantic corpora vs. `4` structure-matched meaningless generators under strict Leave-One-Corpus-Out (LOCO) validation yields **`LOCO AUROC = 0.4636`** (chance; blind MS 408 projection `P = 0.419`), establishing an honest methodological limit: **surface distributional statistics alone cannot separate semantic from structure-matched meaningless texts across unseen genres**.
- **Slot-Orthogonalized Pure Currier-B Residual Topic Axes (`src/exp146_slot_orthogonalized_pure_topics_and_external_alignment.py`)**:
  - Fixing both `Exp141B` caveats by selecting vocabulary **strictly on Odd Quires only** (`count >= 12`) and projecting linear + quadratic line-slot position (`pos, pos²`) out of Currier-B co-occurrence via OLS (`|slot_r| <= 0.034`), **Pure Axis 1** replicates blind Odd→Even at **fixed-axis energy `z = +39.44 (p < 0.001)`, 1-to-1 `|r| = 0.7056`**, and **Pure Axis 2** replicates at **`z = +6.01 (p = 0.0020)`, 1-to-1 `|r| = 0.6354`** while blindly separating **Herbal-B (`-0.0101`) vs. Starred Recipes (`+0.0181`) at `p = 4.27e-04`**.
- **Authentic Real-World 9-Language Typology Map & 6-Metric Grammatical Agglutination Audit (`src/exp147_authentic_natural_language_typology_and_agglutination.py`)**:
  - Replacing `Exp140`'s synthetic/regex probes with **9 genuine real-world corpora** (Turkish, Finnish, Hungarian, unvocalized Arabic, unvocalized Hebrew, Esperanto, *Macer* Latin, *Apicius* Latin, MS 408) under matched 3-layer Causal Transformers + 6 grammatical agglutination diagnostics proves that **MS 408 (`BPC = 2.0445, EffRank = 14.21, Fill = 0.289, MI = 2.59b, PosFree = 0.507`) is NOT like real natural agglutinative languages** (Turkish/Finnish/Hungarian: `BPC = 3.02–3.22, EffRank = 26.29–31.46, Fill = 0.036–0.061, MI = 5.16–6.47b, PosFree = 0.953–1.000`). MS 408 has **4x–8x denser stem×suffix paradigm fill** and **half the stem–suffix MI** of every natural language tested; its nearest real language on both Neural 2D (`d = 2.11`) and Grammatical 6D (`d = 5.10`) is **Esperanto**.
- **Strictly Inductive Zero-EVA Cache Decay & Visual Folio Hapax Ceiling (`src/exp148_inductive_zero_eva_cache_and_visual_hapax.py`)**:
  - Extending `Exp139`'s Odd-only frozen `K=40` visual glyph centroids (`3,668` Odd glyphs, `14` blind Even pages) to within-folio lexical cache decay yields **`Lag 1 Jaccard = 0.0111` vs. `Cross-Folio = 0.0128` (`p = 0.381`, null)** and visual folio hapax `0.894` vs. cross-page null `0.919`, honestly documenting that while glyph-level line-break reset and slot transfer survive pixel-only clustering (`Exp139`), subtle lexical-level cache decay remains masked by `K=40` 2-glyph clustering noise.

![Figure 35 — Hapax Graduation Re-Exam, LOCO Semantic Limit, Slot-Free Pure Topics, Authentic Real-World Typology & Zero-EVA Cache Ceiling](../figures/fig35_exp144_148_hapax_reexam_loco_pure_topics_real_typology_and_pixel_cache.svg)

---

### 37. Logit-Space Neural kNN-LM Saliency, Shorthand/Notation Typology & Currier-A Pure Topics (`exp149`–`exp150`)

- **Logit-Space Continuous Neural `kNN-LM`, 1D-CNN Gradient Saliency & OOV Neighbor Context (`src/exp149_logit_knn_lm_saliency_and_hapax_cooccurrence.py`)**:
  - Eliminating post-hoc word overwriting via true logit-space neural `kNN-LM` interpolation (`λ ∈ {0.0, 0.20, 0.35}`, `hapax = 0.840–0.852`, `H2 = 1.725–1.770`) still yields 5-fold 1D-CNN critic **`AUROC = 0.9843–0.9896`**, and **Input-Gradient Saliency** pinpoints the exact remaining neural signature: paragraph-initial gallows/bench 4-grams (`pche, ypch, pcho`) and word-final suffixes (`ain , thy , aiin`). Blind OOV coda -> known-neighbor context (`149B`, `n = 2,510`) tests null (`r = +0.0281, p = 0.159`).
- **Shorthand / Musical Notation / Taxonomic / Slot-Cipher Typology & Currier-A Pure Topics (`src/exp150_shorthand_notation_typology_and_currier_a_topics.py`)**:
  - Adding 4 structured recording systems onto `Exp147`'s 9-real-language map reveals **`#1 ABC_Musical_Notation` (`4D Dist = 0.806`)** and **`#2 Tironian_Shorthand_Latin` (`4D Dist = 0.939`, `EffRank = 13.87`, `Fill = 0.268`, `MI = 3.41b`)** land dramatically closer to MS 408 (`14.21, 0.289, 2.59b`) than every real natural language tested (`Esperanto 2.435`, `Turkish 3.716`). Applying `Exp146`'s strict Odd-only Gram-Schmidt orthogonalized pipeline to **Currier A** (`150B`) confirms **`Currier-A Pure Axis 1` (`slot_r = +0.0177`, Even Energy `z = +48.61, p = 0.0010`, 1:1 `|r| = 0.6546`)** and Axis 2 (`z = +19.69, p = 0.0010`).

![Figure 36 — Logit kNN-LM Saliency, Shorthand/Notation Typology & Currier-A Pure Topics](../figures/fig36_exp149_150_logit_knn_saliency_shorthand_notation_and_currier_a_topics.svg)

---

### 38. Phase 7: 202-Model GPU Discovery Farm (Track A/B/C) & Agnostic Bayesian/MDL Tournament `H1`–`H6` (`exp151`–`exp155`)

- **Strict 3-Way Quire Split**: `TRAIN_Q = {A,C,E,G,I,K,M,O,Q}`, `VAL_Q = {B,D,F,H}` (selection only), `LOCKED_TEST_Q = {J,L,N,P,R,S,T}` (evaluated once on winners; `src/colab_gpu_v700_phase7_farm.py`).
- **Track A — 72-Model Latent Script & Tokenization Farm (`src/exp151_phase7_trackA_latent_script_farm.py`)**:
  - Across 6 latent-unit families, **`#1 Hierarchical_Line_VAE (z=32)`** wins Locked Test at **`1.7296 b/ch`** (`Val = 1.7083`, tiny `+0.0213` gap), confirming line-level latent record structure, while **`BPE-75` (`1.9275 b/ch`)** practically ties raw **`Byte_Char_Transformer` (`1.9279 b/ch`)** and outperforms `MDL_Segmental` (`2.0939`), `Discrete_VQVAE` (`3.2702`), and `Neural_HMM` (`4.0109`).
- **Track B — 80-Trial Neural & Metaheuristic Cipher Farm (`src/exp152_phase7_trackB_neural_cipher_farm.py`)**:
  - Genetic Algorithm recovers **`59.7%`** monoalphabetic and **`57.5%`** homophonic Latin characters on held-out *Macer*, whereas blind Simulated Annealing on Locked-Test MS 408 yields **`6.3%` Latin DictHit (`BPC = 3.884`)** vs. **Shuffled MS 408 Null `5.8%` (`BPC = 3.776`)** (Real Latin `63.6%`, `3.357`).
- **Track C — 50-Run Contrastive `DINOv2`-CLIP Image-Text Farm (`src/exp153_phase7_trackC_clip_image_text_farm.py`)**:
  - Across `136` paired Yale Beinecke folios, both **RGB Full Botanical (`Locked MRR = 0.375 vs Null 0.517, p = 0.819`)** and **Paint-Stripped Grayscale Ink (`MRR = 0.521 vs Null 0.526, p = 0.523`)** test statistical null on Locked Test Quires (`n = 4` locked botanical folios).
- **Agnostic Bayesian/MDL Tournament `H1`–`H6` & 202-Model Capstone Registry (`src/exp154_phase7_bayesian_mdl_tournament.py`, `src/exp155_phase7_capstone_registry.py`)**:
  - Combining Locked-Test compression, 4D typology, and structural/decipherment evidence yields **`#1 H5 Hybrid Dialect+Slot+Topic+Cache (P = 0.466)`** and **`#2 H3 Structured Notation/Slot Cipher (P = 0.363)`** (`82.9%` combined posterior), far ahead of `H6 Non-EVA Segmentation (0.133)`, `H4 Meaningless Generator (0.032)`, `H2 Constructed Language (0.006)`, and `H1 Natural-Language Cipher (0.000)`.

![Figure 37 — Phase 7 202-Model GPU Discovery Farm (Track A/B/C) & Agnostic Bayesian/MDL Tournament H1–H6](../figures/fig37_exp151_155_phase7_202model_farm_and_bayesian_mdl_tournament.svg)

---

### 39. Phase 8: Padding-Free Causal HierVAE Audit, 100% Real Notation Corpora, `@P0` Header Functional Test, High-Power 5-Fold Quire-CV CLIP & 7-Cipher Meta-Cryptanalyst (`exp156`–`exp160`)

- **Padding-Free Audit & Strictly Causal Hierarchical Line+Folio VAE (`src/exp156_causal_hierarchical_vae_and_padding_fix.py`)**:
  - Honestly resolves `Exp151`'s padding-dilution bug (`ignore_index=PAD`, exact real-char denominator, `TRAIN_Q`-only vocab): non-causal `HierLineVAE` corrects from `1.7296` to **`1.9261 b/ch`** (matching `Byte_Char_Transformer 1.9279` & `BPE-75 1.9275`). Under strictly causal prediction (`P(x_t | x_<t, z_prev_line, z_folio_past)`), a matched line-only causal GRU (**`1.9028 b/ch`**) slightly outperforms causal `HierVAE` (`1.9217 b/ch`), while past-line causal `z` still blindly encodes Currier A/B dialect (`AUROC = 0.6430`).
- **100% Authentic Real-World Recording & Notation Corpora (`src/exp157_authentic_real_notation_typology.py`)**:
  - Replaces `Exp150A`'s synthetic probes with **100% authentic public-domain non-linguistic recording corpora** (SHA-256 verified): **`#1 Real_Nottingham_ABC_Music` (`4D Dist = 1.805, BPC = 2.006, Fill = 0.221, MI = 4.07b`)** and **`#2 Real_SMILES_Chemical_Notation` (`4D Dist = 2.647, BPC = 1.967, EffRank = 11.60`)** BOTH land closer to MS 408 (`2.045, 14.21, 0.289, 2.59b`) than **all 9 real natural languages** (`Esperanto 3.768`, `Turkish 5.407`, etc.)!
- **`@P0` Paragraph-Header Functional Test, `@P0`-Conditioned `kNN-LM` & Unsupervised Latent Roles `K = 2..32` (`src/exp158_p0_header_and_latent_role_discovery.py`)**:
  - Conditioning logit `kNN-LM` on `<dialect, is_para_start>` wipes out `pche/ypch/pcho` saliency and shifts 1D-CNN attention (`AUROC = 0.9927`) to cross-word domino boundaries (`r ch, hy d, y ch`). Direct blind testing across `404` Even paragraphs (`158B`) falsifies topical header function (`@P0` section `16.34%` vs interior `13.86%, p = 0.377`; dialect `68.07%` vs `72.03%, p = 0.249`). Meanwhile, unsupervised Currier-A latent roles (`K = 4..16`, `158C`) transfer blindly to Currier-B Even at **`r = +0.5705..+0.5841`**.
- **High-Power Stratified 5-Fold Quire-CV CLIP (ALL 136 Folios) & Diagram Topology (`src/exp159_stratified_clip_and_diagram_topology.py`)**:
  - Resolving `Exp153`'s `n=4` power limit across **all `136` paired folios**: overall 5-fold Leave-Quire-Group-Out CLIP achieves `RGB MRR = 0.1909 (p = 0.0040)` and `Grayscale MRR = 0.2509 (p = 0.0010)`, **dropping to `p = 0.0939` (null) strictly within Scribe-1 (`n = 92`)** — isolating cross-scribe layout confounds. Diagram structural node count (`n = 40` diagram+prose folios) shows null correlation with fixed-30 prose TTR (`r = +0.022, p = 0.891`) and word length (`p = 0.699`).
- **7-Cipher Meta-Cryptanalyst Zero-Shot Transfer (`src/exp160_meta_cryptanalyst_7cipher_transfer.py`)**:
  - Trained on 6 cipher families, the Meta-Cryptanalyst transfers identically to an unseen 7th Hybrid cipher (`23.88%` char acc, `21.13%` dict hit), while blind Locked-Test MS 408 (`37.24%`) equals Shuffled Null (`37.75%`).

![Figure 38 — Phase 8: Padding-Free Causal HierVAE Fix, 100% Real Notation Corpora, @P0 Header Test & High-Power 5-Fold Quire-CV CLIP](../figures/fig38_exp156_160_phase8_causal_vae_real_notation_p0_header_and_5fold_clip.svg)

---

### 40. Final Capstone: Formal Grammar Diagnostics, Pure `T = 1.00` Domino Audit & Unified `128/240` Medieval Non-Prose Typology (`exp161`–`exp162`)

- **Formal Grammar (Nesting & Bar Periodicity) & Pure `T = 1.00` Unbiased Domino Audit (`src/exp161_formal_grammar_nesting_and_temp1_domino.py`)**:
  - Using the corrected per-pair random Jaccard denominator `len(lsets[a] | lsets[b])`, MS 408 (`SSM Bar Periodicity = 1.18x`, `Nesting MI = +0.0292b`, `LZMA = 2.697b`) sits cleanly between `Real_Nottingham_ABC_Music` (`4.93x, +0.1346b, 2.349b`) and `Real_SMILES_Chemical_Notation` (`0.97x, +0.1318b, 2.206b`) / `Macer_Latin` (`0.97x, -0.0431b, 2.994b`). Removing temperature sharpening (`T = 1.00, λ = 0.00`) lowers cross-word domino KL (`0.2014 -> 0.1604 bits`) yet retains 1D-CNN **`AUROC = 0.9744`** at 300 steps (`T = 1.00, λ = 0.15: 0.9836, KL = 0.1867b`).
- **100% Unified-Condition (`seq_len = 128, steps = 240`) Real Notation & Ephemeris Probe Map (`src/exp162_unified_medieval_nonprose_typology.py`)**:
  - Eliminating `Exp157`'s `96/200` micro-difference by training under **100% identical conditions to `Exp147` (`seq_len = 128, steps = 240, d = 128, L = 3, H = 4`)**, among **100% authentic real-world corpora**, **`#1 Real_Nottingham_ABC_Music` (`4D Dist = 2.299, BPC = 1.914, Fill = 0.221`)** and **`#2 Real_SMILES_Chemical` (`2.350, BPC = 1.895, EffRank = 15.04`)**—alongside the synthetic **`Deterministic_Alfonsine_Style_Ephemeris_Probe` (`1.758, Fill = 0.281, EffRank = 16.68`)**—all decisively beat **every real natural language** (`Esperanto 3.465`, `Macer 3.812`, `Finnish 4.312`, `Apicius 4.395`, `Hebrew 4.603`, etc.).

![Figure 39 — Formal Grammar & T=1.00 Domino Audit + Unified 128/240 Medieval Notation Map](../figures/fig39_exp161_162_formal_grammar_temp1_domino_and_unified_medieval_notation.svg)

---

### 41. Entry-Level MSA, `T = 1.00` Domino Scaling & Top-20 Pairs, Zodiac/Rosettes & 4-Transcriber Ensemble (`exp163`–`exp165`)

- **Quire 20 Starred-Recipe Bioinformatics Multiple Sequence Alignment (`src/exp163_quire20_msa_boilerplate_vs_slots.py`)**:
  - Aligning `260` individual Quire 20 starred-recipe paragraphs (`145` Train `f103r`–`f108v`, `115` Blind Test `f111r`–`f116r`) via Needleman-Wunsch Center-Star MSA using strictly Odd-Quire-blind roles reveals a sharp **line-vs-paragraph double dissociation**: blind held-out paragraphs match their assigned cluster medoid significantly better than wrong-cluster medoids (**`+0.1805, z = +3.32, p = 0.00050`**), and **Line-Level MSA** (`n = 180` blind lines vs. within-line shuffle) is strongly significant (**`+0.0752, z = +3.28, p = 0.00100`**), whereas full-paragraph MSA yields **`91.8%` `VARIABLE_SLOT` (`191 / 208` columns) vs. `1.0%` `FIXED_FRAME` (`2 / 208`)** and borderline-null within-paragraph shuffle (`z = +1.46, p = 0.068`). Exported to [`data/ms408_quire20_msa_templates.csv`](../data/ms408_quire20_msa_templates.csv).
- **Direct Top-20 Domino Mismatch Pairs & `300 -> 1,200` Step Scaling Under Pure `T = 1.00` (`src/exp164_domino_mismatch_pairs_and_scaling.py`)**:
  - Scaling pure unbiased `T = 1.00, λ = 0.00` training `4x` (`300 -> 1,200` steps) on Colab GPU slashes 5-fold 1D-CNN critic AUROC from **`0.9338` down to `0.7425` (`-19.1 pp`)** (`L6_1200steps`: `0.7603`, Even BPC `1.7214`) and reduces cross-word domino KL by **`-24.5%` (`0.2127 -> 0.1605 bits`)**—proving over half of the earlier `0.97–0.99` adversarial gap was 300-step under-training. Direct pair extraction pinpoints the remaining `0.1605b` residual specifically to **`y -> q` over-production (`10.32%` LM vs. `5.02%` real, `2.06x`)** coupled with under-production of **`y -> c` (`5.63% vs 8.05%`), `y -> d` (`4.42% vs 6.38%`), `y -> o` (`4.77% vs 6.48%`), and `y -> k` (`1.60% vs 3.00%`)**.
- **Zodiac / Rosettes Confound-Controlled Prediction & 4-Transcriber Ensemble (`src/exp165_zodiac_rosettes_and_4transcriber_ensemble.py`)**:
  - Blind Leave-One-Folio-Out (LOFO) classification across all `11` Zodiac folios cleanly separates circular ring bands (`@R/@C`) from nymph/star labels (`@L`) at **`AUROC = 0.7125` (`1,000x` perm `p = 0.0010`)**, while Rosettes (`fRos`) within-locus `d <= 1` morphological cohesion tests honestly null (`4.75%` vs. null `4.31%, z = +1.18, p = 0.1277`). Across all **4 independent transcriptions (`ZL`, `IT`, `FG`, `CD`)**, within-line domino MI is significant (`p = 0.0033`) in **`4 / 4`** transcriptions and blind Odd→Even word-slot stability holds at consensus **`r = +0.5756 ± 0.0646` (`CV = 11.2%`)**.

![Figure 40 — Quire 20 MSA, T=1.00 Domino Scaling & Top-20 Pairs, Zodiac & 4-Transcriber Ensemble](../figures/fig40_exp163_165_quire20_msa_domino_pairs_and_ensemble.svg)

---

### 42. Unconventional Approaches: 2D Torus Embedding, Persistent Homology TDA, Physical-Ink Seams, Minimal PFST & Rosettes Spatial Network Archaeology (`exp166`–`exp170`)

- **Differentiable 2D Torus (`T^2`) & Circle (`S^1`) Physical-Table Embedding (`src/exp166_torus_manifold_physical_table.py`)**:
  - Optimizing 40-node word-boundary affinity graphs directly onto `S^1`, `R^2`, and `T^2` via GPU gradient descent reveals that **MS 408 folds onto a 2D torus with `-26.1%` lower weighted stress than *Macer* Latin (`T^2 = 0.3088, r = +0.213` vs. `0.4178, r = +0.017`)**, beating `Real_SMILES_Chemical` (`0.3629, r = +0.203`) and `Real_Nottingham_ABC_Music` (`0.4105, r = +0.119`) across every tested low-dimensional manifold.
- **Exact Vietoris-Rips Persistent Homology TDA (`src/exp167_tda_persistent_homology.py`)**:
  - Computing exact `H0 / H1` persistence diagrams (`ripser`) on 3-layer Transformer hidden-state trajectories separates periodic `Real_Nottingham_ABC_Music` (`84` `H1` loops, `6` long loops `> 0.08`, `MaxH1 = 0.2235`, `H1/H0 = 0.0406`) from **MS 408 (`46` loops, `2` long loops, `MaxH1 = 0.1026`, `H1/H0 = 0.0270`)**, `Real_SMILES` (`0.0244`), and `Macer_Latin` (`0.0249`)—confirming MS 408 lacks musical bar-loop topology.
- **Physical Ink-Optics Seams vs. Statistical Lexical/Cache Seams (`src/exp168_physical_ink_seams_vs_lexical_seams.py`)**:
  - Across `130` Yale Beinecke folios (`129` consecutive pairs), uncontrolled ink-optics jumps correlate with vocabulary jumps (`r = +0.2005, p = 0.0227`; pigment 16D `r = +0.2645, p = 0.0025`). However, strictly within same-quire, same-scribe, same-dialect, same-section strata (`n = 102` pairs, `2,000x` permutation), both **ink-optics vs. vocabulary (`r = +0.1754, p = 0.2269`)** and **ink-optics vs. cache breaks (`r = +0.0074, p = 0.8436`; changepoint Fisher `p = 0.420`)** test honestly null, and conjoint bifolia show lexical unity (`MW p = 0.0422`) without ink-optics unity (`p = 0.428`).

![Figure 41 — 2D Torus Embedding, Persistent Homology TDA & Physical Ink vs. Lexical Seams](../figures/fig41_exp166_168_torus_tda_and_physical_seams.svg)

- **Minimal Discrete PFST Auto-Discovery (`src/exp169_minimal_discrete_pfst_discovery.py`)**:
  - Training explicit discrete character HMM/PFSTs (`S = 4, 8, 12, 16` states) via exact GPU forward-algorithm log-likelihood shows that just **`S = 16` explicit discrete states (`688` parameters)** achieve blind Even **`BPC = 1.9038`** (matching a 5M-param Transformer's `1.918`) and slash domino KL from `2.233 -> 0.3977b`, yet still fail the 1D-CNN critic (`AUROC = 0.9956` vs. 1,200-step Transformer `0.7425`), cleanly bounding minimal generator complexity.
- **Rosettes 9-Disc Topological Archaeology (`src/exp170_rosettes_topological_archaeology.py`)**:
  - Modeling the 9-medallion Rosettes foldout (`<fRos>`) purely as a spatial connectivity graph (`E = 16`, cyclomatic number `beta_1 = 8.0`) yields significantly elevated **degree centralization (`0.714`, vs. Erdos-Renyi `p = 0.0030`; vs. random 3×3 planar king-graph `p = 0.1029`)** and **clustering (`0.624`, vs. ER `p = 0.0450`)**, matching **Medieval Wheel / T-O Hub-and-Ring Cosmography** far closer than `Alchemical Process Flowchart` (`6D d = 5.253`) or branching trees. Across the `9` `<fRos.>` disc label regions, graph degree vs. token count (`r = +0.550, p = 0.125`) and mean word length (`r = -0.411, p = 0.272`) test honestly null at `N = 9`.

![Figure 42 — Minimal Discrete PFST Discovery & Rosettes 9-Disc Topological Archaeology](../figures/fig42_exp169_170_minimal_pfst_and_rosettes_topology.svg)

---

### 43. Torus Grid Decoding, Non-Equilibrium Probability Current, Modulation Spectrum, Fold-State Archaeology & Phylogenetic Splits (`exp171`–`exp175`)

- **2D Torus Coordinate Grid Discreteness & Orthogonal Axis Semantics (`src/exp171_torus_coordinate_grid_and_axes.py`)**:
  - Extracting optimal 2D torus coordinates (`64` top words) confirms **MS 408 maintains the lowest `T^2` stress (`0.3976`) and highest angular grid harmonic (`GridR = 0.6561, k = 6x10, p = 0.0020` vs. uniform null `0.2112`)**, beating `Real_Nottingham_ABC_Music` (`0.6334`), `Real_SMILES` (`0.5705`), and `Macer_Latin` (`0.5528`), with **Axis 2 correlating significantly with word length (`R = 0.3937, p = 0.0040`)**.
- **Non-Equilibrium Statistical Mechanics — Probability Current & Entropy Production (`src/exp172_nonequilibrium_probability_current.py`)**:
  - Computing Schnakenberg entropy production `sigma` over top-50 word transitions reveals **MS 408 is `7.0x` closer to detailed-balance equilibrium than *Macer* Latin (`ExcessSigma = +0.0795, Asym = 0.642, p = 0.0050` vs. Latin `+0.5605, Asym = 0.934`)**, yet hosts **by far the most directed 3-word probability-current cycles (`70` positive cycles vs. ABC `4`, SMILES `16`, Latin `27`)** — the physical signature of a dense, near-reversible cyclic state/table traversal.
- **Modulation Spectrum (PSD) & DFA Hurst Exponent (`src/exp173_modulation_spectrum_and_hurst.py`)**:
  - Converting word-length sequences into 1D physical waveforms places **MS 408 (`H_wlen = 0.6159`, `PSD Peak = 11.13x`, `LF/HF = 1.110`)** squarely between persistent `Real_Nottingham_ABC_Music` (`0.7219, 23.16x, 1.341`) and `Real_SMILES` (`0.5410, 9.90x`) / anti-persistent `Macer_Latin` (`0.4811, 7.50x, 0.899`).

![Figure 43 — 2D Torus Grid, Non-Equilibrium Probability Current & Modulation Spectrum / Hurst](../figures/fig43_exp171_173_torus_grid_noneq_current_and_modulation.svg)

- **Rosettes 6-Panel Fold-State Information Archaeology (`src/exp174_rosettes_fold_state_archaeology.py`)**:
  - Modeling the 6-panel (`2×3`) Rosettes foldout as a physical viewing-state machine reveals `10 / 16 (62.5%)` of causeways cross creases and `87.5%` remain hidden in `<= 3` panels, while MS 408's actual disc layout preserves **significantly more intact edges in `2×2` (4-panel) half-unfold (`56.2%` vs. `41.8%` random disc-panel permutation null, `p = 0.0145`)**.
- **Evolutionary-Biology Phylogenetic Splits Network & Quartet Delta-Score (`src/exp175_phylogenetic_splits_network_reticulation.py`)**:
  - Across `201` prose folios, **MS 408 is globally far more tree-like (`delta = 0.3338`) than *Macer Floridus* (`0.4715`) and Shuffled Null (`0.4241`)** due to sharp macro-clades (`Balneological f78v/f78r/f83r` & `Starred Recipes f108v/f106r` at `0.225–0.250`), while within `Herbal-A` (`0.4409`) and `Herbal-B` (`0.4321`) folios exhibit strong reticulated recombination (`top hybrid folio: f113r = 0.425`).

![Figure 44 — Rosettes 6-Panel Fold-State Archaeology & Phylogenetic Splits Network Delta-Score](../figures/fig44_exp174_175_fold_state_and_phylogenetic_splits.svg)

---

### 44. Functional Design Audits: Error-Correcting Code (ECC), Accounting Conservation Laws & 4-Workshop Manuscript Genesis (`exp176`–`exp178`)

- **Coding Theory — Error-Correcting Code (ECC) Audit (`src/exp176_error_correcting_code_audit.py`)**:
  - Training identical 3-layer Bidirectional Masked Character Transformers (`80%` train -> `20%` blind test) reveals that **MS 408 blindly detects `80.80%` and uniquely auto-corrects `51.60%` of single-character substitution errors** — **`8.1x` higher than *Macer* Latin (`6.40%`), `2.9x` higher than `Real_Nottingham_ABC_Music` (`17.60%`), and beating `Real_SMILES_Chemical` (`42.40%`)** — with **`60.47%` 1-char erasure Top-1 recovery** (`4.7x` Latin `12.90%`) and `93.88%` invalid-codeword detection.
- **Accounting Conservation Laws & Ledger Balance Audit (`src/exp177_conservation_laws_and_ledger_balance.py`)**:
  - Across `55` same-section, same-dialect facing-page openings (`f_k v <-> f_{k+1} r`), debit-credit negative-correlation conservation tests honestly null (`min conservation perm p = 0.3077`; facing pages instead co-vary positively: `qo- r = +0.604`, `-y r = +0.478`). Similarly, across `2,658` 8-word lines, all four functional classes are strictly **super-Poisson** relative to exact binomial-shuffle nulls (`-m/-ary Fano = 1.223 vs 0.991, p_sub = 1.000`), ruling out rigid per-line accounting quotas.
- **Experimental Manuscript Genesis — 4-Workshop Manufacturing Fingerprint Showdown (`src/exp178_manuscript_genesis_4workshops.py`)**:
  - Under a strict 3-way quire holdout (`TRAIN_Q` -> evolutionary search on `VAL_Q` -> blind evaluation on `LOCKED_TEST_Q {J,L,N,P,R,S,T}`), **`#1 WorkshopC_Evolved_Structured_Notation_Scribe` (`Locked 9D Dist = 1.833`, `1D-CNN AUROC = 0.9355`)** beats `WorkshopA_Natural_Language_Scribe` (`5.740`, `1.0000`), `WorkshopB_Homophonic_Cipher_Scribe` (`20.453`, `1.0000`), and `WorkshopD_Asemic_SelfCitation_Scribe` (`35.951`, `1.0000`) by **`3.1x–19.6x`**.

![Figure 45 — Error-Correcting Code Audit, Ledger Conservation & 4-Workshop Manuscript Genesis](../figures/fig45_exp176_178_ecc_conservation_and_manuscript_genesis.svg)

---

### 45. Strict ECC Mechanism Audit & Self-Repair, 5-Workshop Showdown w/ 6-Table Cipher & Parchment Provenance Archaeology (`exp179`–`exp181`)

- **Strict ECC Mechanism Decomposition & Real MS 408 Self-Repair (`src/exp179_ecc_audit_and_self_repair.py`)**:
  - Under strict zero-leakage quire holdout (`TRAIN_Q -> LOCKED_TEST_Q {J,L,N,P,R,S,T}`), MS 408 achieves **`68.37%`** blind 1-char auto-correction (**`45.76%` on unseen OOV words alone**), exceeding both `MS408_Slot_Independent_Null` (`48.09%`, **`+20.28 pp` excess beyond tight slot constraints**) and `MS408_WithinWord_Permuted_Null` (`23.72%`, `+44.65 pp`). A non-Transformer bidirectional 5-gram control confirms the same hierarchy (`MS408 = 61.73%` > `Celsus_Latin = 45.36%` > `Old_Italian = 38.84%`).
  - Turning ECC from measurement into repair on **317 unseen `ZL`-vs-`IT` single-char EVA disagreement sites** in `LOCKED_TEST_Q`, the blind ECC model selects modern consensus `ZL` at **`60.57%`** (**exact binomial `p = 0.00020`** vs. `50%`) and elevates `TRAIN_Q` vocabulary agreement to **`66.88%` vs. `47.32%`** (`+19.56 pp`). On unseen `ZL` uncertain brackets (`[a:o]`), the ECC-selected reading matches `TRAIN_Q` vocabulary at **`60.74%` vs. `39.26%`** (`+21.48 pp`).
- **5-Workshop Blind Manuscript Genesis Showdown (`src/exp180_five_workshop_showdown.py`)**:
  - Adds external challenger **`WorkshopE_6Table_Verbose_Cipher`** (6 verbose syllable tables + intra-line reuse + section table bias + word-boundary sandhi + scribe orthography habits, tuned under the same 24-candidate `TRAIN_Q -> VAL_Q` budget as `WorkshopC`). On blind `LOCKED_TEST_Q`, **`#1 WorkshopC_Evolved_Structured_Notation`** (`Locked 9D Dist = 3.43`, `CNN AUROC = 0.9129`, `BPC = 2.092`, `ECC = 67.92%` closely tracking real MS 408 `65.45%`) decisively outperforms `WorkshopA_Natural_Language` (`11.84`, `ECC = 6.40%`), `WorkshopB_Homophonic_Cipher` (`19.13`, `ECC = 5.20%`), **`WorkshopE_6Table_Verbose_Cipher` (`21.64`, `CNN AUROC = 0.9994`, `ECC = 40.82%`)**, and `WorkshopD_Asemic_SelfCitation` (`43.45`, `ECC = 12.40%`).
- **Parchment Provenance Archaeology (`src/exp181_parchment_provenance_archaeology.py`, `src/extract_parchment_patches.py`)**:
  - Extracts 4 text-free, paint-free, border-free pure parchment substrate patches per page (`mean impurity = 2.8%`) across all **164 verified single-leaf Beinecke MS 408 scans**, combining Colab T4 **`dinov2_vits14` (384D)** self-supervised embeddings with **16D physical substrate descriptors** (chromaticity, yellowing, Sobel fiber anisotropy, high-frequency Laplacian grain, mottle, local blemishes).
  - **Physical Ground-Truth Validations**: (a) Same-leaf Recto-Verso pairs (`n = 81`) strongly beat non-same-leaf pairs (**`Cohen's d = +1.086, perm p = 0.0002`**); (b) **Within-Quire Conjoint Bifolio pairs** (same physical animal skin vs. non-conjoint leaves *in the same quire*, controlling for quire-level lighting/preservation) are significantly more similar (**`Cohen's d = +0.212, perm p = 0.0092`**); (c) Within-quire pairs exceed cross-quire pairs (**`d = +0.833, p = 0.0002`**).
  - **Optical Material Batch Cross-Analysis**: 5 unsupervised substrate clusters align significantly with Quires (`NMI = 0.2845, p = 0.0005`), **Currier A/B (`NMI = 0.2308, p = 0.0005`)**, and Scribes (`NMI = 0.2348, p = 0.0005`), while surfacing top cross-quire candidate same-batch pairs (e.g., `f18r [Q=C,A] <-> f41v [Q=F,B]`, `cos = 0.9493`). *Epistemic note*: Optical fingerprinting narrows candidate parchment batches from facsimile scans; definitive animal-hide identity requires physical ZooMS/DNA.

![Figure 46 — Strict ECC Audit & Self-Repair, 5-Workshop Showdown & Parchment Provenance Archaeology](../figures/fig46_exp179_181_ecc_repair_5workshops_and_parchment.svg)

---

### 46. Direct External-Research Integration, Leaf-Block Parchment Audit & Skin-Order Collision, and Codex Event Stratigraphy (`exp182`–`exp184`)

- **Direct External-Research Integration & Cross-Team Audit (`src/exp182_external_research_integration_audit.py`)**:
  - **182A — Torsten Timm & Andreas Schinner (2020, *Cryptologia*) Official Output (`data/external_benchmarks/timm_schinner_official_generated_text.txt`, MIT License, 1,200 lines)**: Directly benchmarking the unmodified official Self-Citation generator reveals a crucial insight: Timm & Schinner's official output matches MS 408's 5-gram ECC (`54.20%` vs `50.21%`), line-final `-m/-ary` enrichment (`4.73x` vs `4.12x`), and cross-half slot `r_pos` (`+0.527` vs `+0.632`), **yet fails catastrophically on line-wrap MI reset (`196.26%` retention vs MS 408 `47.63%`; strict mid-paragraph `-0.1%` in `exp13`)** — pinpointing autonomous line-wrap reset as the decisive structural separator.
  - **182B — Antenore (`voynich-toolkit`, MIT License) Cross-Team Replication**: Independently confirms strong paragraph-initial enrichment of **simple gallows (`t,k,p,f`: `z = +6.84, p = 7.98e-12`)** vs. much weaker **split/bench gallows (`cth,ckh,cph,cfh`: `z = +2.31`)**, while showing unattributed `Hand ?` Section C aligns closest to `Hand_1` in character bigram space (contrasting with entropy-based `Hand_3` clustering).
  - **182C — Vitaly Averyanov (2026, Paper II: *Thirty Names per Sign*, Zenodo `21761982`)**: Confirms heavy concentration of top-5 2-letter prefixes in zodiac ring labels (`62.08%`), while clockwise adjacent 2-letter sigla priming tests honestly null (`within-folio shuffle perm p = 0.792`).
- **Parchment Leaf-Block Permutation Audit & "Skin Order vs. Binding Order" Collision (`src/exp183_parchment_block_audit_and_skin_order.py`)**:
  - **Zero-Pair-Dependence Leaf-Block Audit**: Permuting leaf/bifolio labels strictly as indivisible blocks (3,000x) confirms **Recto-Verso (`z = +9.44, p = 0.00033`)** and **within-quire Conjoint Bifolio (`z = +3.02, p = 0.00267`)**. Stripping ALL RGB color information to **pure grayscale 6D fiber/grain texture alone** still recovers both Recto-Verso (`p = 0.00033`) and within-quire Conjoint Bifolio (`p = 0.02133`). Across `k = 3, 4, 5, 6, 8, 10`, Currier A/B batch alignment remains invariant (`NMI >= 0.1916`, all `p <= 0.0010`).
  - **Skin Order vs. Current Binding Order**: Reconstructing 1D Spectral Skin Order (`adj lex cos = 0.2911`) and Greedy Skin Path (`0.2762`) from zero-text parchment similarity beats random order (`0.2307`, `p = 0.0005`), yet **Current Binding Order (`0.3205`)** remains highest (cross-quire same-section/dialect Mantel `r = +0.052, p = 0.086`), supporting writing along bound/assembled quire batches rather than chaotic rebinding.
- **Codex Event Stratigraphy — Facing-Page Mirror-Offset Transfer & Ink-vs-Paint Overlap (`src/exp184_codex_event_stratigraphy.py`, `src/extract_stratigraphy_features.py`)**:
  - **184A — Facing-Page Mirror-Offset Transfer**: Across `68` facing openings (`f_k v <-> flipped f_{k+1} r`) vs. `526` non-facing `(verso, recto)` pairs *within the same quires*, strict within-quire recto-label block permutation confirms significantly higher mirror-offset residual correlation (**`z = +3.455, p = 0.00033`**) — independent optical evidence of long-term physical leaf contact in the current binding order.
  - **184B — Ink-vs-Paint Overlap Order**: Global chroma excess across all `164` leaves is mild (`61.6%` positive, `p = 0.204`), but splits sharply by section: **Balneological (`n = 19`) shows `84.2%` positive paint-over-ink chroma bleed (`+2.82`)** and **Herbal A (`n = 87`) `66.7%` (`+0.46`)**, vs. Herbal B `45.8%` (`-0.02`), revealing section-specific illustration/coloring workflows.

![Figure 47 — External Research Integration, Leaf-Block Parchment Audit & Codex Event Stratigraphy](../figures/fig47_exp182_184_external_integration_leafblock_and_stratigraphy.svg)

---

### 47. Standing External Research Arena, Project GHOST CODEX Contact Network & Physics-vs-Text Boundary Alignment (`exp185`–`exp187`)

- **Standing External Voynich Research Arena (`src/exp185_external_generator_arena.py`, `EXTERNAL_ARENA.md`)**:
  - Evaluates 6 published/external models on matched 1,200-line windows across 6 unified structural axes + failure-mode diagnosis: `WorkshopC_Evolved_Structured_Notation` (`6/6, d6 = 1.14`), `Timm_Schinner_2020_Official_SelfCitation` (`5/6, d6 = 1.69`, failing only `NoWrapReset(196%)`), `Averyanov_2026_Style_6Table_Verbose_Cipher` (`5/6, d6 = 3.83`, failing `NoWrapReset(157%)`), `Greshko_2025_Official_Naibbe_Pliny` (`3/6, d6 = 4.29`, failing wrap-reset, `-m`, and slot syntax), `Celsus_Historical_Latin_Prose` (`2/6, d6 = 4.00`), and `Rugg_2004_Cardan_Grille` (`2/6, d6 = 4.34`, collapsing to `138` vocab types). Also independently audits `antenore/voynich-toolkit`'s published `FULL_MAPPING` EVA-to-Hebrew Abjad (`Shin` spikes, closer to uniform random than Hebrew).
- **Project GHOST CODEX — Full 81x83 Shift-Tolerant Mirror-Offset Contact Network (`src/exp186_ghost_codex_contact_network.py`, `src/extract_ghost_codex_network.py`)**:
  - Scales mirror-offset transfer across all `6,642` cross-leaf `(verso, recto)` pairs with `+/-2px` shift tolerance and directional asymmetry (`v->r` vs. `r->v`). Global recto-label block permutation confirms facing-opening contact at **`z = +6.445, p = 0.00033`** (`Top-5 retrieval = 16.22%`, `2.7x` random `6.1%`; median rank `23 / 82`), orthogonal to parchment similarity (`r = -0.073`). Known historical missing-leaf gaps split cleanly: `f58v <-> f65r` (`f59–f64` missing) sits at **`96.7%ile`** (long-term post-loss contact), whereas `f11v <-> f13r` (`39.1%ile`) and `f108v <-> f111r` (`39.6%ile`) show no strong contact.
- **Unified Physics-vs-Text Production Boundary Alignment (`src/exp187_physics_text_boundary_alignment.py`)**:
  - Across all `81` consecutive cross-leaf transitions, zero-text pure-parchment jumps correlate significantly with both **lexical jumps (`Spearman r = +0.2047, perm p = 0.0354`)** and **character-bigram jumps (`r = +0.2028, p = 0.0370`)**, with strong lexical discontinuity at quire boundaries (`p = 0.00067`) and top joint seams at `f65v -> f75r` (`joint z = +3.18`, quire boundary) and `f42v -> f43r` (`joint z = +3.13`, strongest within-quire simultaneous physical+textual seam).

![Figure 48 — External Research Arena, Project GHOST CODEX Contact Network & Physics-vs-Text Boundary Alignment](../figures/fig48_exp185_187_external_arena_ghost_codex_and_boundary_alignment.svg)

---

### 48. Ghost Line-Breaks Vorlage Scan, Semantic-Prior x Slot QAP Decoder & True Chromatic Ghost Contacts (`exp188`–`exp190`)

- **Ghost Line-Breaks — Copied-Vorlage Periodicity Scan (`src/exp188_ghost_line_breaks_vorlage_scan.py`)**:
  - Scans long MS 408 prose lines (`>= 9` words) for hidden periodic interior secondary resets ("ghost line-breaks" from a lost exemplar). Interior `-m/-ary` rates remain flat at `0.40%–0.91%` across `w1..w8` before a **`34x` cliff to `22.26%` at true line-end**, with **zero within-line periodicity (`strict within-line perm p = 0.502`)** and interior gap MI `>= 0.2134` bits vs. true line-wrap MI `0.0434` bits (`5x` cliff). Confirms the physical MS 408 line itself is the primary autonomous compositional unit.
- **Semantic-Prior x Slot Joint QAP Decoder & Stolfi (1997) Benchmark (`src/exp189_semantic_prior_slot_decoder.py`)**:
  - Optimizes a bijective assignment between top-36 PMI co-occurrence + positional-slot graphs and real *Celsus* Latin medical prose via multi-start Simulated Annealing. On encrypted held-out *Celsus* Latin (positive control), it recovers `4` exact plaintext words without cribs (`z = +2.42`). On MS 408, **Herbal A exhibits strong PMI-graph structural isomorphism (`z = +4.24`, exploratory)** vs. null on Quire 20 (`z = +1.62, p = 0.231`), without yielding confirmed plaintext cribs. Also adds Jorge Stolfi's (1997) 3-layer Crust-Mantle-Core grammar to `EXTERNAL_ARENA.md` (`1/6` axes, ECC `22.9%`, wrap `513%`).
- **True Chromatic Ghost Contacts — Hue-Matched Pigment Mirror-Offset Transfer (`src/exp190_chromatic_ghost_contacts.py`, `src/extract_chromatic_ghost_contacts.py`)**:
  - Strips grayscale shading by testing hue-matched pigment mirror-offset (`Red -> Red` and `Cool [Green/Blue] -> Cool`) across all `81x83` pairs. Proves facing-opening pigment transfer across `74` openings (**`Red -> Red block z = +3.734, p = 0.00033`**, `Cool z = +1.702, p = 0.046`, **`Combined Chroma z = +3.749, p = 0.00067`**). Independently corroborates early `f59–f64` loss (`f58v <-> f65r joint z = +2.62` vs. `f12` `-0.87`), and surfaces **`f56v` (final leaf of Early Herbal Quire G) `<->` `f87r` (first leaf of Late Herbal Quire O)** (`joint z = +5.645`, `Red = 0.581, Cool = 0.417, Lum = 0.284`) alongside `f25v <-> f56r` (`z = +5.754`) as prime pre-rebinding physical contact candidates.

![Figure 49 — Ghost Line-Breaks, Semantic-Prior Decoder & True Chromatic Ghost Contacts](../figures/fig49_exp188_190_ghost_linebreaks_semantic_qap_and_chromatic_ghosts.svg)

---

### 49. High-Pass Spatial Forensics, Degree-Preserving PMI Showdown & The Vertical-vs-Wrap Paradox (`exp191`–`exp193`, 50-Figure Milestone)

- **High-Pass Spatial Forensics — Layout Confound Filter (`src/exp191_highpass_rebinding_forensics.py`, `src/extract_highpass_forensics.py`)**:
  - Applies 15x15 local-mean subtraction (`128x176`, `+/-3px` shift) to eliminate broad central-plant layout confounds across all `74` facing openings and `380` non-adjacent Herbal-to-Herbal pairs.
  - **Honest Self-Falsification**: `f56v <-> f87r` (Exp190's top-2 candidate) collapses completely (`hp_dark = 4.5%ile`, `hp_red = 48.2%ile`), proving it was a low-frequency central-plant layout false positive. In contrast, the historical missing-leaf gap **`f58v <-> f65r` (`f59–f64` missing) survives high-pass filtering at `hp_red = 94.2%ile` (`hp_dark = 67.9%ile`)** vs. `f11v <-> f13r` (`f12` missing).
- **Degree-Preserving PMI Graph Isomorphism Showdown (`src/exp192_degree_preserving_pmi_showdown.py`)**:
  - Replaces raw edge-shuffle nulls with strict **degree/strength-preserving rewiring nulls**. Only the positive control (**encrypted held-out *Celsus* Latin**) passes (`z = +2.916, p = 0.0385`), while MS 408 Herbal A drops from `z = +4.24` (`exp189`) to `z = +2.163 (p = 0.0769)`, comparable to Timm Official (`+1.758`) and Quire 20 (`+1.416`) — isolating degree-hub structure from true semantic graph isomorphism.
- **Timm+LineReset Adversarial Duel — The Irreducible Vertical-vs-Wrap Paradox (`src/exp193_timm_plus_reset_adversarial_duel.py`)**:
  - Patches Timm & Schinner's official output by shuffling line order (`Timm_Official_Plus_ForcedLineReset`) to eliminate cross-line memory. Yet this triggers an **irreducible paradox**: forcing reset destroys cross-line `d=1` priming (`1.043x` vs. **MS 408 `1.450x`**), while Timm's line-edge biases still leave wrap retention elevated (`155.6%` vs. **MS 408 `47.6%`**) and zero-shot OOV morphological slot predictability trailing (`r = +0.469` vs. **MS 408 `+0.6205`**).

![Figure 50 — High-Pass Spatial Forensics, Degree-Preserving PMI Showdown & Timm+LineReset Adversarial Paradox](../figures/fig50_exp191_193_highpass_pmi_and_timm_reset_paradox.svg)

---

### 50. Adversarial 2,000-Step GPU Neural Forgery, Full 6,642-Pair High-Pass Scan & 8-Corpus 3-Way Paradox (`exp194`–`exp196`)

- **Adversarial 2,000-Step GPU Neural Forgery vs. MS 408 (`src/colab_gpu_v820_adversarial_forgery.py`, `src/exp194_adversarial_forgery_audit.py`)**:
  - Trained a 4-layer Causal Character Transformer (`d_model=192`, `2,000` steps on NVIDIA L4 GPU, final CE loss `0.6614`) directly on real MS 408 `(prev_line -> cur_line)` pairs and generated `600` temperature-`1.00` adversarial forged lines conditioned on real previous lines from held-out `LOCKED_TEST_Q`. Even though the neural forgery **overshoots local 5-gram ECC (`73.95%` vs. real MS 408 `57.98%`, `+15.97 pp`)**, it **collapses on cross-line `d=1` priming (`1.060x` vs. real `1.441x`)**, weakens line-wrap MI reset (`89.13%` vs. `78.82%`), trails on zero-shot OOV morphological slot predictability (`r = +0.4344` vs. `+0.5501`), more than doubles directed 3-word probability-current cycles (`411` vs. `185`, `2.22x`), and is separated by a lightweight 1D-CNN critic at **`AUROC = 0.8232`**.
- **Full 6,642-Pair High-Pass Ghost-Contact Scan (`src/extract_full_highpass_matrix.py`, `src/exp195_full_highpass_ghost_scan.py`)**:
  - Scales 15×15 / 9×9 local-mean high-pass filtering across all `81 × 83` (`6,642`) verso-recto pairs of the Beinecke facsimile. Global facing-page dark-ink mirror transfer remains statistically significant after macro-layout removal (**`hp_dark block_z = +3.299, p = 0.001`**; `hp_red z = +1.489, p = 0.0656`), and the historical missing-leaf boundary **`f58v <-> f65r` (`f59–f64` missing) stays elevated at `92.02%ile` (`joint hp_z = +1.681`)**. Inspecting the `15` cross-quire pairs exceeding Bonferroni `z > 4.2` (`top f107v <-> f54r, z = +6.056`) reveals a clear **star-margin hub-page artifact** (`f108v` in Quire T matching 4 unrelated Herbal rectos `f46r, f50r, f42r, f44r` with `hp_red = 0.33–0.38`), demonstrating that hub-removal / Sinkhorn mutual-nearest-neighbor normalization is required before claiming non-adjacent rebinding contacts.
- **8-Corpus 3-Way Paradox Showdown (`src/exp196_cross_corpus_3way_paradox.py`)**:
  - Tests three simultaneous constraints (`[1] Wrap MI Retention < 75%`, `[2] Cross-Line d=1 Priming > 1.15x`, `[3] Zero-Shot OOV Morph Slot r > 0.35`) across 8 corpora. **ONLY real MS 408 passes `3 / 3`** (`Wrap = 47.6%`, `d=1 = 1.450x`, `OOV r = +0.6205`), whereas **`0 / 7` external corpora pass all 3**: Timm 2020 Official Self-Citation (`2/3`: fails Wrap `196.3%`), Timm+ForcedReset (`1/3`: fails Wrap `155.6%` & `d=1 = 1.043x`), Rugg 2004 Cardan Grille (`1/3`: passes Wrap `34.1%` only), Stolfi 1997 Crust-Mantle-Core (`1/3`: passes `d=1 = 2.400x` only), Greshko 2025 Official Naibbe (`0/3`), Celsus Latin (`0/3`), and Old Italian (`0/3`).

![Figure 51 — Adversarial Neural Forgery, Full 6,642-Pair High-Pass Ghost Scan & 8-Corpus 3-Way Paradox Showdown](../figures/fig51_exp194_196_adversarial_forgery_highpass_scan_and_3way_paradox.svg)

---

### 51. First Constructive 3/3 Paradox Solver, Sinkhorn Hub-Free Ghost Scan & Per-Scribe/Paradigm Peeling (`exp197`–`exp199`)

- **Anatomy of the 3-Way Paradox & First Constructive 3/3 Solver (`src/exp197_paradox_anatomy_and_3of3_solver.py`)**:
  - Dissecting MS 408's `1,372` adjacent-line `d=1` pairs reveals **`90.16%` are affix edits (`47.38%` prefix + `42.78%` suffix)** vs. only `9.84%` interior core edits (whereas `Exp194`'s GPU Transformer had `20.69%` interior noise), with **zero vertical column-copying (`same_slot_vertical_enrichment = 1.006x`)**. Building a transparent 2-mechanism encoder (`SlotInflected_TopicStream_Encoder`: topic-coherent content-stem recurrence across lines + autonomous 1-line 5-slot productive inflection resetting at line breaks) becomes the **first constructive model to pass ALL `3/3` Paradox Gates (`Wrap = 9.33%`, `d=1 = 7.495x`, `OOV r = +0.9214`)**.
- **Sinkhorn Doubly-Stochastic Hub-Free MNN Ghost Scan (`src/exp198_sinkhorn_mnn_ghost_contacts.py`)**:
  - Applying symmetric row/col Z-score + 30-iteration Sinkhorn normalization across all `81 × 83` high-pass pairs completely eliminates `f108v` star-margin hub bias (`4/10 -> 0/10` in Top-10), lifts facing-page Top-5 retrieval (`raw_hp_dark 10.81% -> 13.51%`, `raw_hp_joint 5.41% -> 10.81%`), and preserves `f58v <-> f65r` at `83.23%ile`, while honestly noting softened global Sinkhorn `block_z` (`+1.277, p = 0.105` dark; `+1.623, p = 0.069` joint) and modest raw `sym_z` (`0.92–2.57`) among 10 strict MNN cross-quire candidates.
- **Per-Scribe/Dialect 3/3 Invariance, 10-Corpus Arena & Decipherment Paradigm Peeling (`src/exp199_decipherment_paradigm_and_scribe_invariance.py`)**:
  - All **`5 / 5`** MS 408 subsets pass `3/3` independently (`Davis Scribe 1/2/3`, `Currier A`, `Currier B`), ruling out multi-scribe mixture artifacts, whereas *Macer Floridus* (`0/3`) and *Apicius* (`1/3`) fail (`0 / 9` external corpora pass `3/3` across `exp196`+`exp199`). Peeling productive slot affixes extracts **`109` multi-form content paradigms** (`ch`: 157 forms, `qok`: 19, `da`: 12, `sh`: 94, `ok`: 54) and yields positive PMI spectral alignment gain on both Positive Control (`+0.0067`) and MS 408 (`+0.0013`), establishing a clean de-inflected layer for decipherment attacks.

![Figure 52 — 3/3 Paradox Solver, Sinkhorn Hub-Free Ghost Scan & Per-Scribe/Paradigm Peeling](../figures/fig52_exp197_199_paradox_solver_sinkhorn_and_decipherment_paradigms.svg)

---

### 52. 200-Experiment Milestone: Peeled-Core Multi-Language QAP, Zodiac Proper-Noun Crib Attack & H+P+S Triad Ingredient Dossier (`exp200`–`exp202`)

- **Peeled-Core Multi-Language QAP Decipherment Attack (`src/exp200_peeled_core_multilingual_decipherment.py`)**:
  - Strips productive slot affixes before running blind Simulated-Annealing QAP on Top-30 content-core PMI graphs against 4 historical corpora. Peeling jumps MS 408's relational alignment against Medieval Latin (*Macer Floridus*: `Raw +2.756 -> Peeled +3.771`; *Apicius Latin Recipes*: **`+4.792, perm_p = 0.0323`**). Honest positive-control calibration on split-half encrypted *Macer* shows unanchored QAP alone yields `0%` exact `Top-1` recovery — demonstrating that pure PMI QAP detects genre/relational topology rather than exact lexical identity without frequency-rank and section-profile anchors.
- **Zodiac Month-Name & Constellation Proper-Noun Crib Attack (`src/exp201_zodiac_month_crib_phonetic_attack.py`)**:
  - Tests 1-to-1 phonetic/character-pattern isomorphism across 12 Zodiac folios (`f70v2`–`f73v`) with 1,000x folio-label permutations. Validated on encrypted Occitan month names planted among 20 decoys/folio (`z = +3.835, p = 0.003`), the attack **rules out** direct monoalphabetic encoding of 15c marginal Occitan month glosses (`z = +0.223, p = 0.507`) and Latin constellation names (`z = -1.187, p = 0.903`), while flagging Latin month names (*martius..december*) as borderline exploratory (`z = +2.273, p = 0.0240`, below 3-test Bonferroni).
- **Herbal (`H`) × Pharma (`P`) × Starred Recipes (`S`) Triad Ingredient-Candidate Dossier (`src/exp202_hps_triad_ingredient_dossier.py`)**:
  - Isolates **`105`** peeled content cores bridging all three of `H`, `P`, and `S` with strong blind Odd->Even replication (**`Spearman r = +0.6816, p = 1.32e-23, perm p = 0.00033`**). **All `25 / 25` (`100%`) Top-25 ingredient-candidate cores replicate positively in both Odd and Even quires**, led by `cfh` (`100.0%` HPS, `0` in B/A/Z), `old` (`96.6%` HPS, 30 forms), `chod` (`96.0%` HPS, 27 forms), and `cthe` (`94.9%` HPS, 9 forms), establishing an open, falsifiable decipherment target dossier (zero historical plaintext words claimed).

![Figure 53 — 200-Exp Milestone: Peeled-Core QAP, Zodiac Proper-Noun Crib Attack & H+P+S Triad Ingredient Dossier](../figures/fig53_exp200_202_decipherment_qap_zodiac_cribs_and_hps_dossier.svg)

---

### 53. Zodiac LOFO Deep Audit, 4-Cue Anchored Decipherment Solver & Peeled H+P+S Visual Botanical Audit (`exp203`–`exp205`)

- **Zodiac Latin-Month Make-or-Break LOFO Audit (`src/exp203_zodiac_latin_month_deep_audit.py`)**:
  - Tests `Exp201`'s borderline Latin-month signal (`p = 0.024`) across 5,000x permutations + Leave-One-Folio-Out (LOFO) character-key generalization. Encrypted Latin months achieve **`94.49%` LOFO accuracy (`z = +17.55, p = 0.002`)**, whereas MS 408 tests null on vowel-stripped Latin Abjad (`p = 0.918`), abbreviated Latin months (`p = 0.414`), and ring-start tokens (`p = 0.960`), with weak `42.31%` LOFO (`p = 0.010`, likely driven by `-ber` suffix clustering on `f72v2..f73v`) — decisively ruling out a simple monoalphabetic Latin-month cipher (`FALSIFIED_COINCIDENCE`).
- **4-Cue Anchored Decipherment Solver (`src/exp204_multicue_anchored_decipherment_solver.py`)**:
  - Fuses log-frequency rank + mean line slot + morphological paradigm size + iterative peeled PMI neighborhood matching. Lifts strictly disjoint Positive Control recovery from `0.0%` (`Exp200`) to **`8.70%` Top-1 / `17.39%` Top-5**, and achieves **`29.63%`** blind Odd-vs.-Even split-half consistency against *Macer Floridus* (`z = +7.193, p = 0.002`, vs. *Old Italian* `22.22%`, *Apicius* `7.41%`) — confirming structural profile stability without claiming unproven lexical translation.
- **Peeled H+P+S Top-25 Ingredient Cores vs. Scribe-1 Botanical Visual Descriptors (`src/exp205_hps_top25_visual_botanical_alignment.py`)**:
  - Evaluates all `368` (peeled H+P+S core × 16D visual botanical descriptor) pairs strictly within Scribe-1 Herbal-A (`n = 87` folios). **`0 / 368` pairs survive BH-FDR < 0.05** (`min q = 0.3941`, global max `|r| = 0.3449`, 500x FWER `p = 0.2156`), ruling out visual drawing-shape/pigment captioning even at the peeled content-core level and focusing future decipherment on non-visual pharmacological properties.

![Figure 54 — Zodiac LOFO Audit, 4-Cue Anchored Solver & Peeled H+P+S Visual Botanical Audit](../figures/fig54_exp203_205_zodiac_lofo_4cue_solver_and_hps_visual_audit.svg)

---

### 54. Syllabic/Ligature Block Probe, Scribe-1 Galenic Anti-Co-Occurrence Grid & Crib Phase-Transition Frontier (`exp206`–`exp208`)

- **Syllabic / Ligature Block Decipherment Probe (`src/exp206_syllabic_ligature_decipherment_probe.py`)**:
  - Tokenizing MS 408 into canonical multi-glyph EVA blocks (`ch, sh, qo, ok, ot, aiin, edy, ...`) matches Medieval Latin syllable granularity (`2.754` blocks/word vs. *Macer* `2.253` syllables/word; within-word `H2 = 3.868b` vs. `3.265b`). On the 12 Zodiac month folios, honest positive-control testing (`PosCtrl = 8.33%, p = 0.836` vs. `MS 408 = 8.33%, p = 0.863`) reveals a statistical power ceiling: 12 short month names lack sufficient cross-folio syllable overlap for LOFO syllabic key recovery.
- **Scribe-1 Herbal-A Galenic Anti-Co-Occurrence Grid (`src/exp207_galenic_humoral_antipmi_grid.py`)**:
  - Strictly within Scribe-1 Herbal-A (`n = 95` folios, zero scribe/dialect confound), MS 408's 35 informative peeled content cores exhibit **strongly structured mutual exclusivity (negative-PMI anti-co-occurrence: `z = +4.965, p = 0.002`, `5.8x` stronger than *Macer* `z = +0.857`)**, with the full signed folio co-occurrence matrix **replicating blindly from Odd to Even Herbal-A folios at `Spearman r = +0.3005, p = 6.91e-14`** (surviving strict Holm-Bonferroni across all 308 tests!). Extracts **`100` blind-replicated opposition pairs** led by `cth <-> kc` (`phi = -0.375`, Odd `-0.334`, Even `-0.422`), `qo <-> ckh` (`-0.340`), and `qok <-> or` (`-0.313`).
- **Known-Plaintext Crib Phase-Transition Frontier (`src/exp208_multicue_crib_phase_transition.py`)**:
  - Benchmarks `k = 0, 3, 5, 10, 15, 20` anchored cribs on strictly disjoint Slot-Inflected Encrypted *Macer* (`Top-30`). Anchoring **`k = 15` PMI-Hub bridge stems** triggers a **`62.5%` Top-1 / `100.0%` Top-5** avalanche on the remaining unanchored stems (**nearly 2x** random cribs `35.0%` and `2.5x` top-frequency cribs `25.0%`), hitting **`100.0%` Top-1** at `k = 20`.

![Figure 55 — Syllabic Blocks, Scribe-1 Anti-Co-Occurrence Grid & Crib Phase-Transition Frontier](../figures/fig55_exp206_208_syllabic_blocks_humoral_grid_and_crib_frontier.svg)

---

### 55. Scribe-1 Spectral Dissection, Golden PMI-Hub Top-15 Ledger & 10,000-Word Block-vs-Syllable QAP (`exp209`–`exp211`)

- **Scribe-1 Herbal-A Spectral Dissection: Codicology vs. Pure Plant Semantics (`src/exp209_scribe1_opposition_spectral_dissection.py`)**:
  - Parallel analysis (500x column-shuffled null) of the `35 × 35` signed `phi` matrix across `95` Scribe-1 Herbal-A folios isolates **3 significant latent axes** (`Axis 1 z = +13.964, p = 0.002`; **`Axis 2 z = +4.519, p = 0.002`**; `Axis 3 z = +3.282, p = 0.004`), with blind Odd->Even Axis-1 core loading replication `|r| = 0.8168 (p = 2.18e-9)`. Kruskal-Wallis across Quires cleanly separates **Axis 1 (quire-clustered codicological sub-dialect: `H = 35.39, p = 2.27e-5`)** from **Axis 2 (100% quire-independent cross-quire plant property axis: `H = 10.31, p = 0.2443`; folio-order `p = 0.449`)**, contrasting `[eo, otc, ee, os, qo]` against `[ok, yt, ct, cth, ckh]`.
- **MS 408 Golden PMI-Hub Top-15 Decipherment Target Ledger (`src/exp210_golden_pmi_hub_top15_dossier.py`)**:
  - Extracts MS 408's Top-15 highest-centrality peeled PMI-hubs (matching `Exp208`'s avalanche criterion). Hub centrality replicates strongly Odd->Even (**`Spearman r = +0.6920, p = 9.19e-10, perm p = 0.00033`**). Crucially, the Top-3 Golden Hubs — **`#1 os` (`deg = 20.82`, `chos/shos/osaiin`, `91.2%` H+P+S)**, **`#2 ho` (`19.47`, `sho/shoky/shoiin`, `92.0%` H+P+S)**, and **`#3 eeo` (`19.15`, `cheeo/qokeeo/okeeo`, `95.1%` H+P+S)** — all sit almost exclusively in Herbal+Pharma+Recipes (`1.0%–1.3%` Balneo), and `#1 os` directly anchors Axis 2 Pole-Neg (`Exp209`)!
- **Full-Corpus (10,000-Word) EVA Block vs. Latin/Italian Syllable Directed QAP (`src/exp211_full_corpus_block_syllable_qap.py`)**:
  - Overcomes `Exp206`'s 12-word Zodiac power ceiling. On disjoint Syllable-Encrypted *Macer* Latin, the 25×25 directed transition solver recovers **`52.38%` exact Top-1 / `85.71%` Top-5 (`RelZ = +7.243`)**. On real MS 408, EVA blocks test completely null against Old Italian syllables (`z = -0.963, p = 0.830`) and show modest alignment with Medieval Latin syllables (`z = +2.070, p = 0.0319`) — ruling out a simple 1-to-1 bijective syllable cipher while favoring Latin over Italian phonotactics.

![Figure 56 — Scribe-1 Spectral Axes, Golden PMI-Hub Top-15 & 10k-Word Block-Syllable QAP](../figures/fig56_exp209_211_spectral_axes_golden_hubs_and_block_syllable_qap.svg)

---

### 56. Axis-2 Cross-Section Transfer, Golden Hub Roles & External Phonetic Key / Homophonic Showdown (`exp212`–`exp214`)

- **Axis-2 Cross-Section Blind Transfer (`src/exp212_axis2_cross_section_blind_transfer.py`)**:
  - Freezing `Exp209`'s Scribe-1 Herbal-A `Axis 2` poles (`[eo, otc, ee, os, qo]` vs. `[ok, yt, ct, cth, ckh]`) with zero refitting shows consistent negative opposition direction across all three Currier-B prose sections — Herbal-B (`r = -0.2246, p = 0.103`), Starred Recipes (`r = -0.0832, p = 0.087`), and Balneological (`r = -0.1464, p = 0.084`) — though individually weak/borderline outside Scribe-1 Herbal-A (`r = -0.3469`).
- **Golden PMI-Hub Functional-Role Anatomy (`src/exp213_golden_hub_role_anatomy.py`)**:
  - Top-3 Golden PMI-Hubs (`os`, `ho`, `eeo`) all behave as early-medial clause-body stems (`mean_slot = 0.459, 0.358, 0.340`; `@P0` enrichment `0.88x–1.06x`), not paragraph headers or line-final closers.
- **External Phonetic Keys & Homophonic Multi-Script Showdown (`src/exp214_external_keys_and_homophonic_multiscript_showdown.py`)**:
  - Calibrated on monoalphabetic-encrypted Latin (**`100.0%` exact lexicon hit rate**), direct testing cleanly falsifies **Stephen Bax's (2014) provisional key (`1.0%` Latin hits, `p = 0.305` NULL)** and **Antenore's EVA->Abjad key (`0.0%` consonant hits, `p = 1.000` NULL)**. In the 10k-word directed block-transition QAP (`len >= 3`), a **2:1 Homophonic Latin Syllable Cipher** scores `RelZ = +2.055`, whereas MS 408 scores only `+0.686` vs. Latin syllables and `-0.281 (p = 0.565)` vs. Latin Consonant Abjad — ruling out direct phonetic, abjad, and 2:1 homophonic syllable keys on MS 408.

![Figure 57 — Axis-2 Blind Transfer, Golden Hub Roles & External Key / Homophonic Multi-Script Showdown](../figures/fig57_exp212_214_axis2_transfer_hub_roles_and_external_key_showdown.svg)

---

### 57. Sorted-Letter Anagram Falsification, Renaissance Productive-Affix Nomenclator & Definitive 12-Cipher Elimination Scorecard (`exp215`–`exp217`, `v8.9.0`)

- **Sorted-Letter / Intra-Word Anagram Cipher Audit (`src/exp215_sorted_letter_anagram_cipher_audit.py`)**:
  - Directly tests the classic Stolfi/Schinner/Guy hypothesis that MS 408's low $H_2$ and rigid word template result from sorting letters alphabetically inside each word prior to encryption.
  - **Part 1 (3-Way Paradox)**: Both `Sorted_Letter_Medieval_Latin` (`H2 = 2.540`b, `Wrap = 425.2%`, `d=1 = 1.014x`, `OOV r = -0.0043`) and `Sorted_Letter_Old_Italian` (`H2 = 2.679`b, `Wrap = 262.8%`, `d=1 = 1.047x`, `OOV r = -0.0291`) fail **`0 / 3`** Paradox Gates (vs. MS 408 **`3 / 3`**, `H2 = 2.180`b).
  - **Part 2 (Order-Invariant Multiset Co-Occurrence QAP)**: Because intra-word sorting destroys letter order while preserving exact unordered letter co-occurrence multisets, our calibrated multiset QAP solver recovers **`100.0%` exact characters (`z = +12.406, p = 0.002`)** on `Positive_Control_Sorted_Encrypted_Latin`, whereas **MS 408 tests completely null against both Medieval Latin (`z = -0.779, p = 0.776`) and Old Italian (`z = -0.100, p = 0.489`)** — decisively falsifying the Sorted-Letter Anagram Cipher.
- **Renaissance Productive-Affix Nomenclator Test (`src/exp216_renaissance_nomenclator_cipher_test.py`)**:
  - Evaluates a realistic Renaissance Productive-Affix Nomenclator encoding real *Macer Floridus* Latin via fixed word-level root codewords + productive slot prefixes/suffixes (matching MS 408's `Exp197` 90.2% affix-edit profile).
  - Even without an adjacent-line topic cache, the Nomenclator passes **`2 / 3` Paradox Gates** (`Wrap Reset = 3.46%`, `OOV Morph r = +0.8608`; `d=1 = 0.917x`, reaching `3 / 3` with topic cache as in `Exp197`) and **precisely reproduces MS 408's directed block-vs.-Latin-syllable QAP null (`z = -1.086, p = 0.884`)** because word-level codebook roots erase sub-word syllable transitions.
- **Definitive 12-Cipher & Language Hypothesis Elimination Scorecard (`src/exp217_12cipher_elimination_scorecard.py`)**:
  - Consolidates all `12` major Voynich cipher and language hypotheses audited with calibrated positive controls across `exp1`–`exp216`: **`10 / 12` are FALSIFIED** (Greshko Naibbe, Monoalphabetic Latin/Italian, Homophonic Char, Polyalphabetic/Alberti, 1:1 Syllabic, 2:1 Homophonic Syllable, Consonant Abjad, Sorted-Letter Anagram, Stephen Bax 2014 Key, Antenore EVA->Abjad Key), leaving **only `2 / 12` formally compatible classes**: **`[11] Productive-Affix Renaissance Nomenclator`** and **`[12] Structured Non-Linguistic Notation`** (formally underdetermined absent external historical bilingual cribs).

![Figure 58 — Sorted-Letter Anagram Falsification, Renaissance Nomenclator Test & Definitive 12-Cipher Elimination Scorecard](../figures/fig58_exp215_217_sorted_anagram_nomenclator_and_12cipher_scorecard.svg)

---

### 58. Final 2-Class Showdown, Word-Level Nomenclator Graphlet Attack & Top-100 Crib Dossier (`exp218`–`exp220`, `v9.0.0` Milestone)

- **Final 2-Class Showdown: Class `[11]` Nomenclator vs. Class `[12]` Structured Notation (`src/exp218_final_2class_nomenclator_vs_notation_showdown.py`)**:
  - Pits the only two surviving hypothesis classes from `Exp217` head-to-head on matched `N = 10,000` peeled-core token streams across 4 macro-lexical growth & dispersion axes (`Heaps beta`, `Zipf alpha`, `Hapax %`, `100-token block Fano`).
  - Even after peeling all productive slot affixes, **MS 408 Peeled Cores** exhibit open-vocabulary growth (`V = 1,063`, `Heaps beta = 0.640`, `Hapax = 64.2%`, `Fano = 1.179`), landing **`1.76x` closer to the Class `[11]` Productive-Affix Nomenclator centroid (`4D d = 2.479`; *Celsus* `2.431`, *Macer* `2.435`, *Old Italian* `2.599`) than the Class `[12]` Finite-Notation centroid (`d = 4.351`; *Alfonsine* `4.144`, *Finite Workshop-C* `4.582`, *ABC Bar Motifs* `4.949`)**.
- **Word-Level Nomenclator Graphlet & 3-Word Triad Attack (`src/exp219_nomenclator_word_graphlet_attack.py`)**:
  - Evaluates whether opaque word-level Nomenclator codebooks can be cracked using strictly word-level graph invariants (`1-hop PMI` + `2-hop triad closure` + `node degree/triangle strength`).
  - `PosCtrl1` (held-out same-text *Macer* Nomenclator) achieves `z = +6.719 (p = 0.0033)` with `10.8%` Top-1 / `40.5%` Top-5 exact word recovery. Crucially, `PosCtrl2` (cross-author *Macer* Nomenclator vs. *Celsus* Latin) achieves `z = +6.798 (p = 0.0033)` yet **`0.0%` exact Top-1**, proving mathematically that unanchored cross-author graphlets detect shared domain topology without pinpointing exact words.
  - Attacking MS 408's Top-40 peeled H+P+S cores yields strong graphlet topology alignment against all three Latin medical/recipe corpora (**`Celsus z = +11.462`**, **`Apicius z = +8.035`**, **`Macer z = +6.850`**, all `perm p = 0.00332`), confirming shared medical-text network geometry while demonstrating why external historical cribs are strictly required for plaintext word recovery.
- **External Historical Crib-Hunting Dossier — Top-100 Priority Peeled Cores (`src/exp220_nomenclator_crib_targets_dossier.py`)**:
  - Exports **[`data/ms408_nomenclator_crib_targets_top100.csv`](../data/ms408_nomenclator_crib_targets_top100.csv)** (`100` rows × `21` columns, SHA-256 verified, `0` plaintext words claimed), ranking MS 408's Top-100 peeled cores by PMI hub degree (`blind Odd->Even hub Spearman r = +0.7492, p = 3.103e-19`; `55/100` H+P+S >= 75% pharmacopoeia-dominant; `12/100` Balneological-heavy) with slot role, section profile, `Axis-2` polarity, top-3 PMI neighbors, and explicit falsification rules for external crib verification.

![Figure 59 — Final 2-Class Showdown (Nomenclator vs Notation), Word-Level Graphlet Attack & Top-100 Crib Dossier](../figures/fig59_exp218_220_nomenclator_vs_notation_graphlet_and_crib_dossier.svg)

---

### 59. Function-Word Nomenclator QAP, Herbal Line-1 Title Falsification & Preposition-Fused Renaissance Nomenclator (`exp221`–`exp223`, `v9.1.0` — 60-Figure Milestone)

- **Cross-Author Function-Word & Operator Nomenclator Attack (`src/exp221_function_word_nomenclator_attack.py`)**:
  - Keeping all high-frequency function words and operators (`Top-35` unfiltered), `PosCtrl2` (split-half Old Italian Nomenclator) recovers **`34.4%` exact Top-1** and `PosCtrl1` (cross-author *Macer* Nomenclator vs. *Celsus* Latin) achieves **`z = +4.494` (`28.6%` exact Top-5)**, lifting cross-author recall from `0%` (`Exp219`) while still hitting `0.0%` Top-1 across verse vs. prose genres.
  - Real MS 408 Raw Top-35 words align strongly with directed Latin (`Celsus z = +5.491, p = 0.00332`) and Old Italian (`z = +4.409, p = 0.00332`) function-word transitions (Peeled Top-35 vs. Celsus `z = +4.069, p = 0.00332`).
- **Herbal Line-1/2 "Chapter-Title Plant Name" Signature Extractor (`src/exp222_herbal_line1_plant_name_extractor.py`)**:
  - Calibrated on **11c *Macer Floridus*'s 76 authentic Latin herb chapters**, the #1 chapter-specific TF-IDF stem appears in Lines 1–2 in **`60.53%` of chapters vs. `22.13%` line-shuffled null (`2.74x` enrichment, `z = +8.85, p = 0.002`)**, recovering the exact Latin chapter-title herb name at `32.6%` precision.
  - Applying the identical test to MS 408's `128` Herbal folios tests **completely null on both Raw Words (`43.75%` vs. `40.47%`, `z = +0.75, p = 0.263`) and Peeled Cores (`44.53%` vs. `41.56%`, `z = +0.74, p = 0.263`)**, decisively falsifying the popular assumption that Line 1 of each MS 408 Herbal folio introduces a folio-specific plant title.
- **Preposition-Fused / Affix-Absorbing Renaissance Nomenclator (`src/exp223_preposition_fused_nomenclator_test.py`)**:
  - Fusing medieval Latin/Italian clitics (`et, in, de, ad, cum, ex, per, non...`) as word-initial prefixes onto opaque root codewords + slot-bound codas + adjacent-line stem reuse yields the **first real-language cipher in the entire 223-experiment suite to pass `3 / 3` Paradox Gates on both Latin (`Wrap 12.28%`, `d=1 2.568x`, `OOV +0.8368`) and Old Italian (`3 / 3`)**, while simultaneously matching MS 408's **`62.75%` peeled-core hapax ratio** (vs. MS 408 `64.2%`), open-vocabulary Heaps growth (`0.778`), and directed Top-35 Latin QAP (`z = +6.868` vs. MS 408 `+5.491`).

![Figure 60 — Function-Word QAP, Herbal Line-1 Plant-Name Audit & Preposition-Fused Renaissance Nomenclator](../figures/fig60_exp221_223_funcwords_herbal_line1_and_fused_nomenclator.svg)

---

### 60. Prefix-to-Preposition Alignment, Fused Nomenclator Graduation Audit & Circumfix Government CMI (`exp224`–`exp226`, `v9.2.0`)

- **Direct Prefix-to-Preposition Alignment Attack (`src/exp224_prefix_preposition_alignment_attack.py`)**:
  - `PosCtrl1` (same-author held-out *Macer* clitics) recovers `30.0%` exact Top-1 (`z = +3.045`), whereas `PosCtrl2` (cross-author *Macer* vs. *Celsus* clitics) drops to `10.0%` (= chance, `z = +0.938`). MS 408's Top-10 prefixes show exploratory alignment across both Latin (`Celsus z = +2.004, p = 0.040`; `Macer +1.835, p = 0.046`) and Old Italian (`+1.894, p = 0.046`), confirming generic clitic-like transitions without uniquely identifying individual prepositions.
- **Adversarial Graduation Audit of `PrepositionFused_Nomenclator` (`src/exp225_fused_nomenclator_graduation_audit.py`)**:
  - Subjects our first-generation `Exp223` `PrepositionFused_Latin/Italian_Nomenclators` to 5-gram blind ECC and an 8-feature 5-fold CV linear critic against Real MS 408. The critic separates uncoupled Fused Nomenclators at `AUROC = 1.000`, pinpointing the exact 3 remaining blind spots: `char_H2` (`2.873b` vs. MS 408 `1.921b`, `d = -12.52`), `mean_word_len` (`7.11c` vs. `4.96c`, `d = -9.92`), and 5-gram ECC (`20.0%` Latin / `15.8%` Italian vs. MS 408 `52.56%`).
- **Prepositional Government / Circumfix Coupling CMI (`src/exp226_prepositional_government_prefix_suffix.py`)**:
  - Measures excess Conditional Mutual Information $I(\text{Prefix}; \text{Suffix} \mid \text{Exact Stem})$ above 500x within-stratum prefix shuffles: Medieval Latin exhibits `+0.0391b (z = +13.32, p = 0.002)` and Old Italian `+0.0461b (z = +7.60, p = 0.002)`.
  - Remarkably, **MS 408 `@P` exhibits `+0.1608b (z = +85.72, p = 0.002)` holding exact peeled core constant, and `+0.1597b (z = +63.47, p = 0.002)` holding BOTH exact peeled core AND exact line slot (`0..4`) constant (`99.3%` retention, `4.1x` Latin!)** — proving MS 408 prefixes and suffixes form tightly coupled **circumfix / paradigm frames** (`qo-...-edy`, `d-...-aiin`, `ch-...-ol`), explaining the exact missing mechanism for low `char_H2` and `52.6%` ECC!

![Figure 61 — Prefix Alignment, Nomenclator Graduation Audit & Circumfix Government CMI](../figures/fig61_exp224_226_prefix_align_graduation_and_circumfix_cmi.svg)

---

### 61. Circumfix Frame Inventory, Compact Circumfix Nomenclator v2 & Currier A/B Dissection (`exp227`–`exp229`, `v9.3.0`)

- **Complete Circumfix Frame Inventory & Blind Replication (`src/exp227_circumfix_inventory_and_replication.py`)**:
  - Across all MS 408 `@P` tokens (`len >= 3`), **`79.11%`** carry a `(Prefix, Suffix)` circumfix frame. The Top-25 frames cover `57.62%` and Top-40 cover **`71.79%`** of all circumfixed tokens.
  - The full Prefix × Suffix PMI matrix replicates blindly from Odd Quires to Held-Out Even Quires at **`Spearman r = +0.9213 (1,000x perm p = 0.001)`**, led by `d-...-in` (`n = 1,063`, `PMI = +2.66`), `d-...-l` (`+2.37`), `d-...-r` (`Odd +2.13 / Even +2.13`), and `d-...-m` (`+2.04`, `slot = 0.85`).
- **2nd-Generation Compact Circumfix-Coupled Nomenclator (`src/exp228_compact_circumfix_nomenclator_v2.py`)**:
  - Upgrading the *Macer* Latin Nomenclator with Zipf-compact Voynich-phonotactic cores + slot-conditioned circumfix frames **cuts `max |Cohen's d|` by `55%` (`12.52 -> 5.58`)**, lowers `char_H2` (`2.873b -> 2.354b`), shortens `mean_word_len` (`7.11c -> 6.19c`), and maintains **`3 / 3` Paradox**. Its remaining 5-gram ECC gap (`16.67%` vs. MS 408 `52.56%`) demonstrates that MS 408's internal cores also obey rigid low-entropy syllable phonotactics.
- **Functional Dissection of Top-15 Circumfix Frames (`src/exp229_circumfix_functional_dissection.py`)**:
  - Contingency analysis across Currier A vs. B (`chi2 = 2,283.2, p < 1e-300`) reveals **`10 / 15` Universal Grammar Frames** shared across both dialects and all sections (`d-...-in`, `ch-...-y`, `ch-...-ey`, `o-...-aiin`, `ch-...-ol`, `H_sec = 1.74–1.97b`) alongside **`5 / 15` Currier-B Frames** dominated by `99.2%–99.7%` Currier-B-exclusive `-edy` circumfixes (`qo-...-edy 99.7%`, `o-...-edy 99.5%`, `ch-...-edy 99.2%`) and `0 / 15` Currier-A-exclusive frames.

![Figure 62 — Circumfix Frame Inventory, Compact Circumfix Nomenclator v2 & Currier A/B Dissection](../figures/fig62_exp227_229_circumfix_inventory_nomenclator_v2_and_dissection.svg)

---

### 62. Currier B `-edy` Replacement Law, Rigid-Phonotactic Nomenclator v3 & Open Top-40 Paradigm Table (`exp230`–`exp232`, `v9.4.0`)

- **Currier B `-edy` Replacement Map (`src/exp230_currier_b_edy_replacement_map.py`)**:
  - Across all `38` shared peeled content cores (`>= 5` tokens in Currier A, `>= 5` in Currier B, `>= 10%` `-edy` in Currier B), `-edy` drops by **`-32.03 pp` (`Wilcoxon p = 7.725e-8`)** in Currier A and is replaced **100% by `{-ol (+17.15 pp, 3.3% -> 20.4%, p = 2.70e-7), -or (+11.94 pp, 2.3% -> 14.2%, p = 1.35e-6), -ody (+4.50 pp, 1.6% -> 6.1%, p = 3.75e-5)}`** (`sum = +33.59 pp`), isolating the exact Currier A↔B paradigm substitution rule on identical stems.
- **3rd-Generation Rigid-Phonotactic Circumfix Nomenclator v3 (`src/exp231_rigid_phonotactic_nomenclator_v3.py`)**:
  - Restricting real *Macer* Latin root codewords to strict Voynich-phonotactic CV/bench templates + empirical circumfixes + local folio word reuse boosts **5-gram blind ECC from `16.67% -> 48.75%`** (within `3.8 pp` of MS 408 `52.56%`), drops **`char_H2` to `1.945b`** (within `0.024b` of MS 408 `1.921b`), brings `mean_word_len` to `5.50c` (vs. `4.96c`), and slashes 8-feature critic `max |Cohen's d|` by **`77.7%` (`12.52 -> 2.79`)**.
- **Open Machine-Readable Top-40 Circumfix Paradigm Table (`src/exp232_circumfix_paradigm_export.py`)**:
  - Exports **[`data/ms408_circumfix_paradigm_table.csv`](../data/ms408_circumfix_paradigm_table.csv)** (`40` rows × `18` cols, SHA-256 verified, `0` plaintext words claimed), covering `71.79%` of all circumfixed `@P` tokens (`23` Universal Grammar, `16` Currier-B Grammar, `1` Currier-A Grammar) with Odd/Even PMI, slot, Currier A/B counterpart mapping, and top surface exemplars.

![Figure 63 — Currier B -edy Replacement Map, Rigid-Phonotactic Nomenclator v3 & Top-40 Paradigm CSV](../figures/fig63_exp230_232_edy_replacement_nomenclator_v3_and_paradigm_export.svg)

---

### 63. Currier A↔B Unified Normalization, Nomenclator `v1 -> v4` Pareto Frontier & 235-Experiment Preprint Audit (`exp233`–`exp235`, `v9.5.0`)

- **Currier A↔B Unified Dialect Normalization Test (`src/exp233_currier_ab_unified_normalization_test.py`)**:
  - Applying `Exp230`'s exact `-edy/-ody/-ol/-or -> ED` suffix normalization across Currier A and B lifts **Top-80 shared vocabulary Jaccard from `0.2500 -> 0.2903` (`+16.1%`)** and shared `freq >= 5` vocabulary from **`195 -> 222` (`+13.8%`, full peeled Jaccard `0.4679`)**, while strengthening H+P+S vs. *Macer Floridus* word-level graphlet QAP from **`+6.85 -> +8.171`** (*Celsus* `+9.478, p = 0.0033`), confirming that Currier A and B are dialectal inflections of a single shared core lexicon.
- **4th-Generation Calibrated Nomenclator v4 & `v1 -> v4` Pareto Frontier (`src/exp234_calibrated_nomenclator_v4_showdown.py`)**:
  - Adding length-matched core templates (`char_H2 = 2.081b, ECC = 39.58%, OOV = +0.899`) further drops 8-feature critic `max |Cohen's d|` to **`2.60`** (down `79.2%` from `v1`'s `12.52`), while mapping the exact **`v1 -> v4` Pareto trade-off**: `v1/v2` pass `3/3` Paradox at low ECC (`16.7%–20.0%`), `v3` hits `48.75%` ECC and `1.945b` `H2` at `2/3` Paradox, and `v4` minimizes `max |d| = 2.60` at `1/3` Paradox—demonstrating that only real MS 408 occupies `3/3` Paradox + `52.6%` ECC + `1.92b` `H2` simultaneously.
- **Unified 235-Experiment Synthesis & Preprint Integrity Audit (`src/exp235_unified_235exp_preprint_audit.py`)**:
  - Audits all `4` open machine-readable SHA-256 CSV ledgers (`data/ms408_stem_role_lexicon.csv` `569` rows, `data/ms408_stem_hypothesis_ledger.csv` `569` rows, `data/ms408_nomenclator_crib_targets_top100.csv` `100` rows, `data/ms408_circumfix_paradigm_table.csv` `40` rows — **`1,278` total rows, `0` plaintext words claimed**) and compiles the 6-pillar synthesis table for preprint archival.

![Figure 64 — Currier A/B Dialect Normalization, Nomenclator v1→v4 Pareto Frontier & 235-Experiment Audit](../figures/fig64_exp233_235_ab_norm_nomenclator_v4_and_235exp_synthesis.svg)

---

### 64. Pareto-Breakthrough Nomenclator v5, Normalized A↔B Slot Transfer & Quire 20 Starred-Recipe Atlas (`exp236`–`exp238`, `v9.6.0`)

- **5th-Generation Pareto-Breakthrough Nomenclator v5 (`src/exp236_pareto_breakthrough_nomenclator_v5.py`)**:
  - Combining within-line `Ending -> Onset` domino coupling (resetting cleanly at line wraps) + `Exp197`'s adjacent-line 1-char affix-edit reuse + rigid Voynich-phonotactic core templates on real *Macer* Latin yields the **first real-language cipher to clear `3 / 3` Paradox (`Wrap = 14.57%`, `d=1 = 1.34x`, `OOV = +0.9224`) + exact `char_H2 = 1.915b` (vs. MS 408 `1.921b`) + `max |Cohen's d| = 2.37` (`-81.1%` vs. `v1`'s `12.52`, `AUROC = 0.9875`, `7/8` critic features within `|d| < 1.0`)**, with an honest residual on 5-gram ECC (`37.50%` vs. `52.56%`).
- **Normalized Currier A↔B Cross-Dialect Bridge Slot Transfer & Latin QAP (`src/exp237_normalized_ab_cross_dialect_crib_attack.py`)**:
  - Under `Exp233`'s `-edy/-ody/-ol/-or -> ED` normalization, all `116` cross-dialect bridge tokens (`>= 10x` in both A and B) transfer line-slot positions blindly A→B at **`Spearman r = +0.4521 (p = 3.49e-7)`**, and restricting strictly to the **`28` newly unified `ED` bridge tokens** (merging A `-ol/-or/-ody` with B `-edy`) strengthens blind A→B slot transfer to **`r = +0.4866 (p = 0.00865)`**, proving identical lexical roots keep identical grammatical positions across dialects (Top-40 bridge graphlet QAP: *Celsus* `z = +11.05`, *Apicius* `+7.13`, *Macer* `+5.98, p = 0.00332`).
- **Quire 20 Starred-Recipe 5-Zone × Circumfix Atlas & Open CSV (`src/exp238_quire20_recipe_template_and_csv.py`)**:
  - Across all `292` Quire 20 starred-recipe paragraphs (`10,599` tokens), Top-30 circumfix frames (`57.85%` coverage) show massive zone specialization (**`chi2 = 1,082.3, p = 1.67e-156`**; blind Odd-folio → Even-folio replication across `150` cells **`r = +0.9456, p = 4.91e-74`**): `Z1_Line1_Body` enriched in `sh-...-edy (1.87x)` & `qo-...-edy (1.64x)`, `Z2_ContLine_Start` dominated by `d-...-in (4.70x)`, `Z3_Body_Interior` by `ch-...-ey (1.49x)`, and `Z4_LineEnd` by `o-...-y (2.93x)`. Exports **[`data/ms408_quire20_recipe_templates.csv`](../data/ms408_quire20_recipe_templates.csv)** (`30` rows × `12` cols, SHA-256 verified, `0` plaintext words claimed).

![Figure 65 — Nomenclator v5 Pareto Breakthrough, Normalized A/B Slot Transfer & Quire 20 Recipe Atlas](../figures/fig65_exp236_238_nomenclator_v5_cross_dialect_and_q20_templates.svg)

---

### 65. Quire 20 5-Zone Latin Recipe Alignment, 10×10 Case Paradigm Audit & Anchored Avalanche Litmus Test (`exp239`–`exp241`, `v9.7.0`)

- **Quire 20 5-Zone + Directed Transition Joint QAP vs. Medieval Latin (`src/exp239_q20_recipe_zone_latin_alignment.py`)**:
  - Partitioning Medieval Latin recipes (*Apicius*, *Celsus*, *Macer*) into `Exp238`'s exact 5 recipe zones (`Z0`–`Z4`), joint 5-zone + directed transition QAP recovers `16.0%` exact Top-1 on split *Celsus* (`PosCtrl1 z = +8.27, p = 0.00332`) and `12.5%` cross-author (*Celsus* → *Apicius* `PosCtrl2 z = +5.67`). Real MS 408 Quire 20 Top-25 circumfix frames align strongly with **Celsus (`z = +7.26`), Macer (`+7.12`), and Apicius (`+6.97`, all `p = 0.00332`)**, while individual word assignments still vary across source authors absent external cribs.
- **10×10 Bipartite Circumfix vs. Latin/Italian `Preposition × Case` Inversion (`src/exp240_circumfix_case_paradigm_inversion.py`)**:
  - Bipartite `10 × 10` PMI matrix QAP recovers **`40%` exact Latin prepositions and `50%` exact Latin case endings blind across different authors** (`Celsus -> Macer PosCtrl z = +3.17, p = 0.00664`). Applied identically to MS 408's `10 × 10` `(Prefix × Suffix)` circumfix matrix, alignment tests honestly **null/borderline against both Medieval Latin (`corr = 0.574, z = +1.64, p = 0.0698`) and Old Italian (`corr = 0.561, z = +1.45, p = 0.0731`)**, falsifying a naive 1:1 `Voynich Prefix = Latin Preposition & Suffix = Latin Case` mapping.
- **Anchored Quire 20 Recipe Avalanche Litmus Test (`src/exp241_anchored_q20_recipe_avalanche_test.py`)**:
  - Fixing `k = 12` anchors triggers a **`57.1%` Top-1 / `89.3%` Top-5 unanchored-word avalanche** on split *Celsus* (`z = +5.32, p = 0.00498`) and `14.3%` Top-1 / `21.4%` Top-5 (`z = +2.25`) cross-author (*Celsus* → *Macer*). Injecting `Exp239`'s `k = 12` exploratory Quire 20 → *Celsus* anchors raises unanchored cosine `0.3188 -> 0.4152` (**exploratory `z = +2.63, p = 0.00498`**; caveat: `13/28` unanchored frames overlapped `Exp239`'s Top-25 pool — motivating a strictly disjoint Odd→Even holdout on unseen ranks `26..60` in `v9.8.0`).

![Figure 66 — Q20 5-Zone Latin Alignment, 10x10 Case Paradigm Audit & Anchored Avalanche Test](../figures/fig66_exp239_241_q20_latin_case_paradigm_and_avalanche.svg)

---

### 66. Zero-Leakage Avalanche Audit, Intrinsic Circumfix Anatomy & 5-Language Pure-Root Showdown (`exp242`–`exp244`, `v9.8.0`)

- **Strict Zero-Leakage Odd→Even Holdout Avalanche Audit (`src/exp242_zero_leakage_odd_even_avalanche_audit.py`)**:
  - Fitting `k = 12` anchors strictly on Odd Folios (`Top-25`) and evaluating ONLY on Held-Out Even Folios × 100% unseen ranks `26..60` (`35` frames) preserves strong avalanches on **PosCtrl1 Split Celsus (`31.4%` Top-1 / `74.3%` Top-5, `z = +5.14, p = 0.00332`)** and **PosCtrl2 Cross-Author Celsus→Macer (`25.7%` Top-5, `z = +2.40, p = 0.0133`)**, while honestly falsifying `Exp241`'s exploratory MS 408 signal (**`cos = 0.3637` vs. null `0.3366`, `z = +0.69, p = 0.2558`** → `FALSIFIED_AS_IN_SAMPLE_OVERLAP_BIAS`).
- **Causal Anatomy of MS 408's Circumfix Coupling (`src/exp243_circumfix_causal_anatomy_phonotactic_vs_topic.py`)**:
  - Progressively conditioning `I(Prefix; Suffix)` across 6 strata (`300x` perm each) shows edge phonotactics accounts for `43%` of unconditional coupling (`+0.2762b -> +0.1562b`), while **`95.9%` of Exact-Core+Slot CMI (`+0.1594b -> +0.1529b`) survives Currier A/B dialect**, **`92.2%` (`+0.1470b, z = +41.5, p = 0.00332`) survives Dialect + Scribe + Section**, and **`69.5%` (`+0.1109b, z = +23.4, p = 0.00332`) survives even on the exact same physical folio for the exact same root**, proving circumfix coupling is an intrinsic word-internal morpho-cipher rule.
- **Pure-Root Layer 5-Language Multilingual Showdown (`src/exp244_pure_root_multilingual_network_showdown.py`)**:
  - At strictly matched `N = 10,000` peeled root tokens, **Abjad Consonantal Latin** (vowel-stripped consonantal roots) wins BOTH 4D macro-distance (**`d4D = 3.217`** vs. Celsus `3.949`, Old Italian `4.220`, Chinese Bencao `5.115`, Macer `5.242`) AND 40×40 Root Graphlet QAP (**`z = +9.65, p = 0.00332`**), while exposing that MS 408's peeled root hapax (`64.2%`) still exceeds all 5 natural-language root streams (`34.2%–42.4%`)—pointing to residual unpeeled allomorphy/homophony inside the cores.

![Figure 67 — Zero-Leakage Avalanche Audit, Circumfix Causal Anatomy & 5-Language Pure-Root Showdown](../figures/fig67_exp242_244_zero_leakage_avalanche_circumfix_anatomy_and_5lang_roots.svg)

---

### 67. Root-Internal Allomorph Discovery, Skeleton 5-Language Showdown & Chao1 Lexicon Convergence (`exp245`–`exp247`, `v9.9.0`)

- **Root-Internal Allomorph / Homophone Discovery (`src/exp245_root_internal_allomorph_homophone_discovery.py`)**:
  - Scanning all same-folio Levenshtein `d = 1` peeled-core pairs strictly inside Odd Quires isolates enriched root-internal edits led by **`run:ee->e` (`1.78x`, `92` obs vs. `51.6` exp)**, **`sub:l<->r` (`1.69x`, `113` obs vs. `66.9` exp)**, and **`del:a` (`1.55x`)**. Collapsing the Odd-discovered Stage-2 skeleton map blindly lifts **Currier A↔B Top-80 Jaccard from `0.4815 -> 0.5686` (`+18.1%`)** while preserving blind Odd→Even slot transfer (`r = +0.6208, p = 2.36e-17`).
- **Stage-2 & Stage-3 Consonantal Skeleton 5-Language Showdown (`src/exp246_skeleton_root_5language_showdown.py`)**:
  - Comparing Stage-1 Peeled (`beta = 0.659, hapax = 64.2%, QAP +9.65`), Stage-2 Allomorph (`beta = 0.600, d4D = 3.046, Macer QAP +11.31`), and Stage-3 Consonantal Skeletons (stripping `{e, o, a, i, y}` + runs) at matched `N = 10,000` shows **Stage-3 lands directly inside the natural-language envelope (`Heaps beta = 0.542`, `Root Bigram H2 = 4.24b`)** and boosts **Abjad Consonantal Latin QAP to `z = +11.95 (p = 0.00332)`**.
- **Chao1 Lexicon Size Convergence & Top-50 Skeleton CSV (`src/exp247_skeleton_lexicon_size_and_top50_dossier.py`)**:
  - At matched length, **Stage-2 Allomorph Skeleton MS 408 (`Chao1 V = 4,000.8`, `Good-Turing unseen = 3.14%`) converges directly onto `Latin_Celsus_Abjad_MatchedN` (`Chao1 V = 4,230.3`, `3.28%`)** and `Old_Italian_Abjad` (`4,699.6`, `3.90%`). Meanwhile, Top-50 Stage-3 Consonantal Skeletons cover **`93.49%` of all `@P` tokens** (`Currier A↔B Top-50 Jaccard = 0.6949`, blind slot `r = +0.6058, p = 3.14e-6`), yet lose H+P+S topical specificity (`r = +0.199, p = 0.166`), proving Voynich `{e, o, a, i, y}` carry real lexical contrast. Exports **[`data/ms408_skeleton_roots_top50.csv`](../data/ms408_skeleton_roots_top50.csv)** (`50` rows, SHA-256 verified, `0` plaintext words claimed).

![Figure 68 — Root Allomorph Discovery, Skeleton 5-Language Showdown & Chao1 Lexicon Convergence](../figures/fig68_exp245_247_root_allomorphs_skeleton_showdown_and_chao1_lexicon.svg)

---

### 68. 250-Experiment Milestone: Stage-2 Lossless Validation, 3-Front Decipherment Attack & 14-Mechanism Frontier (`exp248`–`exp250`, `v10.0.0`)

- **Stage-2 Allomorph Skeleton Lossless Validation (`src/exp248_stage2_root_topic_and_ab_validation.py`)**:
  - Benchmarking Stage-1 Peeled vs. Stage-2 Allomorph vs. Stage-3 Consonantal on identical blind Odd→Even tests confirms **Stage-2 (`Chao1 V = 4,001`) is MS 408's minimal lossless normalized root layer**: it boosts blind PMI Hub centrality (`+0.6123 -> +0.6546`) and H+P+S topical specificity (`+0.0490 -> +0.1936`, `4x` Stage-1) while keeping blind Odd→Even slot (`+0.7486`) and Currier A→B transfer (`+0.6236`, `n = 84`) intact, whereas Stage-3 drops across all four axes.
- **3-Front Calibrated Decipherment Attack on Stage-2 Roots (`src/exp249_stage2_triple_decipherment_attack.py`)**:
  - **Attack A (14×14 Char Bigram QAP)** recovers **`100.0%` exact characters** across Latin authors (`PosCtrl corr = 0.935, z = +9.46`) while MS 408 Stage-2 hits half (`corr = 0.497` Latin / `0.493` Italian). **Attack B (12×12 Abjad Consonantal Bigram QAP)** recovers **`100.0%` exact consonants** (`PosCtrl corr = 0.894`) while MS 408 Stage-2 hits `0.473–0.487`. This eliminates 1:1 character AND 1:1 Abjad substitution even on MS 408's cleaned Stage-2 roots—pointing to opaque word/root-level Nomenclator codewords. **Attack C (50×50 Word Graphlet QAP on Stage-2 H+P+S)** peaks on **Apicius (`z = +10.81`) and Macer (`+9.67`, `p = 0.00332`)**.
- **250-Experiment Milestone & Top-30 Golden Stage-2 Crib Dossier (`src/exp250_250exp_golden_stage2_crib_dossier.py`)**:
  - Consolidates all `14` major mechanisms audited across `Exp1`–`Exp250` (**`12 / 14` falsified**, leaving only Phonotactic Circumfix Nomenclators & Structured Non-Linguistic Notation), validates blind Odd→Even replication on the Top-30 Golden Stage-2 Cross-Dialect Roots (**`Slot r = +0.8260, p = 1.90e-8`; `Hub r = +0.6196, p = 2.61e-4`**), and exports **[`data/ms408_stage2_golden_roots_top30.csv`](../data/ms408_stage2_golden_roots_top30.csv)** (`7` open CSV ledgers = `1,388` rows, `0` plaintext words claimed).

![Figure 69 — 250-Experiment Milestone: Stage-2 Validation, Triple Attack & 14-Mechanism Frontier](../figures/fig69_exp248_250_stage2_validation_triple_attack_and_250exp_milestone.svg)

---

### 69. 70-Figure Milestone: Stage-2 Phrase Collocations, Balneo↔Recipes Bridges & PPMI Network Verdict (`exp251`–`exp253`, `v10.1.0`)

- **Stage-2 Formulaic Phrase Collocation Audit (`src/exp251_stage2_phrase_collocation_and_dosage_audit.py`)**:
  - Across `552` shared non-identical Stage-2 root bigrams, blind Odd→Even PMI replicates at **`Spearman r = +0.5632 (p = 1.65e-47)`** (vs. verbatim Celsus Latin `r = +0.9521`), and Top-50 Odd-discovered formulaic phrases occur on Held-Out Even Quires at **`1.55x` within-line shuffle null (`205` vs. `131.8`, `z = +7.47, p = 0.00332`)**, led by `tc + kc` (Odd `+4.19` / Even `+4.33`), `ho + ct` (`+2.45 / +2.93`), and `cho + kc` (`+2.44 / +2.62`).
- **Strictly Within-Currier-B `Balneo <-> Recipes` Liquid/Bath Bridge Audit (`src/exp252_balneo_recipes_liquid_bridge_cribs.py`)**:
  - Controlling 100% for Currier A/B dialect across `116` Currier-B Stage-2 roots (`freq >= 15`), blind Odd→Even log-odds replicate at **`r = +0.7055 (p = 9.45e-19)` for `Balneo vs. Herbal-B`** and **`r = +0.5255 (p = 1.39e-9)` for `Recipes vs. Herbal-B`**, while cross-split `Balneo(Odd) vs. Recipes(Even)` is weak (`r = +0.160, p = 0.086`)—isolating **`13` blindly replicated `Balneo + Recipes` bridge roots** (`fsh, fche, fk, ft, fa`, `0` plaintext words claimed).
- **Stage-2 PPMI Network Community Showdown: Nomenclators vs. Notations (`src/exp253_stage2_network_nomenclator_vs_notation_verdict.py`)**:
  - On strictly density-matched (`5%`, Top-120 roots, window `±4`, `N = 10,000`) PPMI co-occurrence graphs, MS 408 Stage-2 (`Clust = 2.28x`, `EffRank = 0.148`, `Assort = -0.019`, `ModQ = 0.228`) lands **`1.94x` closer to Class [13] Opaque-Root Nomenclators (`mean d = 2.040`: Macer `1.921`, Old Italian `2.062`, Celsus `2.138`) than Class [14] Structured Notations (`mean d = 3.966`: Workshop C `4.595`, ABC Bar Motifs `5.233`, which over-cluster `5.2x–13.4x`)**.

![Figure 70 — 70-Figure Milestone: Stage-2 Phrases, Balneo-Recipes Bridges & Network Nomenclator Verdict](../figures/fig70_exp251_253_stage2_phrases_balneo_bridges_and_network_verdict.svg)

---

### 70. Direct Syllable-Block Falsification, 4-Domain Rosetta CSP & PMI-Gap Diagnostic (`exp254`–`exp256`, `v10.2.0`)

- **Calibrated 25-Block Syllable/Abbreviation QAP+SA LM Decoder (`src/exp254_syllable_abbreviation_block_lm_decoder.py`)**:
  - Using medieval orthographic normalization (`19` base letters + `6` frequent abbreviations = `25` lossless blocks) with Block-Bigram QAP warm-start + Simulated Annealing optimizing Char-3-Gram LM cross-entropy and `len>=4` exact dictionary hit rate, the calibrated Positive Control on authentic *Macer Floridus* hexameters recovers **`100.0%` (`25/25`) of secret blocks**, **`81.94%` `len>=4` exact Latin words**, and **`66.16%` valid 2-word phrases** blindly on unseen Even lines (`'herbarum quasdam dicturus carmine uires'`).
  - Run identically on MS 408 (`Odd Folios -> Even Folios`), the decoder collapses to **`10.19%` Latin (`0.97%` valid bigrams, `68x` below PosCtrl)** and **`6.03%` Old Italian (`0.31%` valid bigrams, `213x` below PosCtrl)** — permanently falsifying 1:1 EVA syllable/abbreviation block ciphers (`13 / 15` mechanisms falsified).
- **4-Domain Physical Crib × Q20 Recipe Joint Constraint Solver (`src/exp255_rosetta_4domain_csp_recipe_decoder.py`)**:
  - Across `131` Stage-2 roots (`n >= 20`), all 4 physical domains replicate blindly Odd→Even (`Herbal r = +0.8647`, `Balneo +0.7465`, `Recipes +0.7359`, `Pharma +0.6844`). Assigning 5 Functional Recipe Roles strictly from Odd Folios predicts unseen Even-Folio Q20 5-role×5-zone slots at **`chi2 = 222.38` (`perm z = +3.58, p = 0.004`, exceeding Apicius Latin `92.46`)** and transfers `Liquid vs. Botanical` roles to unseen Even `Balneo vs. Pharma/Herbal` illustrations at **`AUROC = 0.9360` (`p = 0.001`, `n = 42`)**. Exported to `data/ms408_stage2_4domain_crib_matrix.csv` (`0` historical plaintext words claimed).
- **Stage-2 PMI-Gap Diagnostic & Blind Stage-2H De-Homophonization Litmus Test (`src/exp256_pmi_gap_homophone_polysemy_diagnostic.py`)**:
  - Comparing token-matched Celsus Latin (`pmi_r = 0.9353`, `NN cos = 0.5179`) under Homophone Splitting (`1:2`–`1:3`), Polysemous Merging (`2:1`–`3:1`), and Line-Internal Scrambling (`50%`–`100%`) against MS 408 Stage-2 (`pmi_r = 0.6932`, `top50_enr = 1.141`, `NN cos = 0.7605`) shows Line-Scrambling (`50%–100%`) is closest in PMI/enrichment while MS 408's `NN cos = 0.7605` (`ch/sh = 0.954, ca/ch = 0.939`) exceeds every Latin model (`0.456–0.535`). Merging the top `15` Odd-Folio high-cosine pairs (`Stage-2H`) **drops** blind Even PMI `r` (`0.6932 -> 0.5546, -0.1386`), falsifying naive distributional homophone merging.

![Figure 71 — Syllable-Block Falsification, 4-Domain Rosetta CSP & PMI-Gap Diagnostic](../figures/fig71_exp254_256_syllable_falsification_rosetta_csp_and_pmi_gap.svg)

---

### 71. Codebook Inversion, Pharma→Recipes 100% Transfer & Rank-3 Context Collapse (`exp257`–`exp259`, `v10.3.0`)

- **50-Word Role+Zone+Bigram Codebook Inversion vs. Medieval Latin Recipes (`src/exp257_rosetta_codebook_inversion_vs_latin.py`)**:
  - Calibrated on a true Opaque-Root Latin Nomenclator Positive Control (`N = 50` opaque codewords, split Odd→Even), the QAP codebook inverter achieves **`z = +6.62`** blind bigram transfer and **`22.0%` exact Top-1 word recovery**. On real MS 408 vs. Medieval Latin, blind Even-Folio bigram transfer tests null (**`z = +1.07, p = 0.130`**; 5-zone `z = +1.34, p = 0.116`).
- **Pharma Jar/Root Labels × Herbal Plant Folios 1-to-1 Crib Triangulation (`src/exp258_pharma_jar_to_herbal_folio_1to1_cribs.py`)**:
  - Pharma short-label Stage-2 roots (`n = 67` appearing `>= 3` times in Herbal) are **NOT** concentrated on individual Herbal folios (`max_share = 0.1265` vs. matched non-label control `0.1298`, `MWU p = 0.526`; only `4` specific cribs exported to `data/ms408_pharma_label_to_herbal_folio_cribs.csv`), **yet `100.0%` (`67/67`) of them appear in Quire 20 Starred Recipes (`S`)** vs. **`85.07%`** for frequency-matched non-label controls (**`perm p = 0.002`**) — indicating shared general pharmacological/part/attribute terms rather than unique single-folio plant species names.
- **Solving the `NN Cosine = 0.761` Mystery: Context SVD Effective Rank (`src/exp259_nn_cosine_symmetry_language_vs_lookup_table.py`)**:
  - Across `80 × 160` left+right log-context matrices, **`86.06%` of MS 408 Stage-2 context variance collapses into just 3 SVD axes (`EffRank = 3.02`, `NN cos = 0.8328`, `65.0%` twins `>= 0.80`, Top-10 twins folio Jaccard `0.800`)**, whereas ALL 3 real natural languages sit at `EffRank = 18.2–21.5` (`Latin 18.20`, `Old Italian 18.51`, `Classical Chinese 21.54`; `frac >= 0.80 = 0.0%–2.5%`). In 4D standardized space, MS 408 Stage-2 lands **~3× closer to 4-Slot Template/Lookup-Table Codes (`Hybrid_4Slot_Template_Latin d = 1.370`, `LookupTable_4Slot_Code d = 1.401`) than to natural languages (`3.948–4.577`)**.

![Figure 72 — Codebook Inversion, Pharma-to-Recipes Transfer & Rank-3 Context Collapse](../figures/fig72_exp257_259_codebook_inversion_pharma_transfer_and_rank3_collapse.svg)

---

### 72. 3-Axis SVD Anatomy, `K=4` HMM Cyclic-Table Falsification & Pharma Axis-2 Map (`exp260`–`exp262`, `v10.4.0`)

- **Complete Anatomy of the 3 Dominant Context SVD Axes (`src/exp260_rank3_svd_axes_complete_anatomy.py`)**:
  - Fitting the `80 × 160` log-context SVD on Odd Folios and testing blindly on unseen Even Folios proves all 3 axes replicate (`Axis 1 r = 0.9543`, `Axis 2 r = 0.8432`, `Axis 3 r = 0.6812`). Critically, **Axis 1 (`77.1%` of variance) is purely `log_freq` (`r = -0.9383, p = 1.03e-37`)** — demonstrating that MS 408's within-line root context is overwhelmingly a flat unigram-frequency outer product — while **Axis 2 (`2.0%`)** separates `-dy / Balneo / Currier-B` (`dy_suffix_rate -0.474`, `balneo_lo -0.443`, `currier_B_share -0.405`) from `Herbal` (L2-normalized freq-free Axis 2: `dy -0.553, Currier-B -0.516, Herbal +0.470`).
- **Unsupervised `K=4` HMM Slot-Record Decoder (`src/exp261_3to4_slot_record_grammar_and_line_decoder.py`)**:
  - Trained on Odd Folios and evaluated blindly on Even Folios, a rigid 4-slot cyclic record table (PosCtrl) achieves **`+1.981` bits/tok HMM gain** and **`0.000` bits next-slot entropy**, whereas MS 408 scores **`-0.0338` bits/tok** and **`1.132` bits** — **honestly falsifying cyclic 4-column tables**. Yet MS 408's blind **positional slot purity (`R^2 = 0.0233`) is `11×–14×` higher than Latin (`0.0021`), Old Italian (`0.0021`), and Classical Chinese (`0.0017`)**, driven by `Slot 3` locking onto line-final position (`0.604`).
- **Pharma Jar Labels on 3 Axes & 4 HMM Slots (`src/exp262_pharma_labels_on_3axes_and_4slots.py`)**:
  - The `41` Pharma-label roots inside Top-80 separate strongly on **Axis 2 (`MWU p = 0.000264`, Herbal/non-`-dy` side)** and **Axis 1 (`p = 0.0403`)**, while spreading uniformly across all 4 HMM slots (`chi2 = 1.87, p = 0.601`).

![Figure 73 — 3-Axis SVD Anatomy, K=4 HMM Slot Test & Pharma Labels Map](../figures/fig73_exp260_262_svd_axes_anatomy_hmm_slot_test_and_pharma_map.svg)

---

### 73. Folio-Level Topic Rank Recovery, Line-Shuffle Verdict & Margin-Anchor Closed Set (`exp263`–`exp265`, `v10.5.0`)

- **Order-Free Folio-Level Topic Co-occurrence vs. *Macer Floridus* 77 Plant Chapters (`src/exp263_folio_level_topic_cooccurrence_vs_macer.py`)**:
  - Abandoning within-line word order completely and computing centered TF-IDF document-level co-occurrence across `224` MS 408 folios restores full natural-language topic dimensionality: **MS 408 `EffRank = 38.16`, `nn_corr = 0.4609`**, directly matching **authentic *Macer Floridus* (`76` plant chapters: `EffRank = 39.05`, `nn_corr = 0.4255`)** and far stronger in topical clustering than the Folio-Shuffled Null (`nn_corr = 0.3576`). Across all `3,160` root pairs (`80×80`), MS 408's folio co-occurrence matrix replicates blindly Odd→Even at **`r = +0.7951` (`p < 1e-300`)**!
- **Line-Interior Transposition Cipher vs. Margin-Anchored Bulleted List (`src/exp264_line_transposition_vs_bulleted_list_verdict.py`)**:
  - Across the 4-invariant joint signature (`EffRank, NN cos, K=4 HMM gain, Pos R^2`), within-line shuffling/transposition (`D_Full_Line_Shuffle d = 2.480`, `B_LineInterior_Transposition d = 2.496`) matches MS 408 **`~1.8×` closer than continuous Latin prose (`d = 4.431`)**, while `C_MarginAnchored_Bulleted_List` reproduces `NN cos = 0.819` (vs. MS 408 `0.833`).
- **Minimal Closed Set of Margin-Anchor Stage-2 Roots (`src/exp265_margin_anchor_closed_set_vs_latin_frames.py`)**:
  - Across `145` Stage-2 roots (`n >= 20`), blind Odd→Even replication hits **`Line-Start r = +0.7601` (`p = 1.49e-28`, stronger than Apicius Latin `+0.6597`)**, **`@P0 r = +0.7130` (`p = 8.37e-24`)**, and **`Line-End r = +0.6789` (`p = 6.35e-21`)**. Exported `56` strictly replicated margin-anchor roots (`21` `@P0`, `16` Line-Start, `19` Line-End) to `data/ms408_margin_anchor_roots.csv` (`0` historical plaintext words claimed).

![Figure 74 — Folio-Level Topic Recovery, Transposition vs List & Margin Anchors](../figures/fig74_exp263_265_folio_topic_recovery_transposition_and_margin_anchors.svg)

---

### 74. 75-Figure Milestone: Order-Free Folio-Graph QAP, Transposition Key Audit & Zero-Label Folio Clustering (`exp266`–`exp268`, `v10.6.0`)

- **Order-Free Folio-Level `50×50` Topic Graph QAP vs. *Macer* & *Celsus* (`src/exp266_folio_topic_graph_qap_vs_macer.py`)**:
  - On self-split MS 408 (`Odd -> Even`), `50×50` order-free folio-graph QAP recovers **`92.0%` (`46/50`) exact Top-1 Stage-2 roots (`z = +12.19`)**. Across corpora on blind Even holdouts (where within-line `Exp257` failed at `z = +1.07, p = 0.130`), order-free folio-graph QAP detects significant macro-community transfer to ***Macer Floridus* (`z = +3.14, p = 0.00332`)** and ***Celsus* Latin (`z = +8.11, p = 0.00332`)** (honest note: Celsus self-split gets `z = +15.36` yet `4%` exact Top-1, confirming macro-community alignment without 1:1 lexical identifiability).
- **Exhaustive Line-Internal Deterministic Transposition / Sort-Key Audit (`src/exp267_line_internal_transposition_key_audit.py`)**:
  - Auditing `3,993` lines across 6 candidate sort keys (`word_char_len, stage2_root_len, first_char_alpha, last_char_alpha, word_log_freq, dy_suffix_flag`) rules out any deterministic interior sorting key (**`max |r| = 0.0297`** across interior tokens `1..L-2`); all significant trends are margin-driven (`full_line first_char_alpha r = -0.163, z = -27.98`).
- **Zero-Label Folio Topic Clustering & Within-Herbal-A Sub-Topic Discovery (`src/exp268_folio_topic_clustering_and_herbal_subtopics.py`)**:
  - Unsupervised spherical K-means on `224` folios' Stage-2 TF-IDF profiles recovers MS 408's 7 physical illustrated sections at **`NMI = 0.6294` (`K=6, p = 0.001`)** (`K=4 NMI = 0.5467`, cleanly separating `83` Herbal-A, `30` Herbal-B, `25` Recipes + `19` Balneo, and `16` Pharma + Diagrams). Strictly within Herbal-A alone (`n = 95`, zero Currier confound), unsupervised `K=3` sub-clusters replicate blindly across each folio's Odd vs. Even lines at **`NMI = 0.1992` (`p = 0.001`)**. Exported to `data/ms408_folio_topic_clusters.csv` (`0` historical plaintext words claimed).

![Figure 75 — 75-Figure Milestone: Folio-Graph QAP, Transposition Audit & Unsupervised Folio Clusters](../figures/fig75_exp266_268_folio_graph_qap_transposition_audit_and_folio_clusters.svg)

---

### 75. Herbal-A Sub-Topic Anatomy, 3-Cue Folio QAP & Zodiac 4-Season Bridge (`exp269`–`exp271`, `v10.7.0`)

- **Herbal-A 3 Sub-Topics Anatomy (`src/exp269_herbalA_3subtopics_vs_visual_and_quire_features.py`)**:
  - Strictly within Herbal-A (`n = 95` folios, fit on Odd lines -> evaluated blindly on Even lines), the 3 sub-topics track **Quire stratigraphy (`NMI = 0.1754, p = 0.001`)**, folio chronology (`KW H = 6.51, p = 0.039`), and **mean word length (`KW H = 17.16, p = 0.000188`: `4.944c / 4.746c / 4.591c`)**, while showing identical Pharma (`p = 0.860`) and Recipes (`p = 0.949`) vocabulary overlap — indicating orthographic/codicological sub-registers rather than Pharma-vs-non-Pharma plant classes.
- **3-Cue Anchored Folio-Graph QAP (`src/exp270_3cue_anchored_folio_graph_qap.py`)**:
  - Fusing document co-occurrence + margin anchors + frequency rank yields simultaneous blind Even transfer to *Celsus* on both **document co-occurrence (`z = +5.47, p = 0.00332`)** and **margin anchors (`z = +2.93, p = 0.00332`)** with `13` pairs reaching `>= 4/5` seed consensus, yet Celsus self-split PosCtrl remains at `2%` Top-1 (`z = +14.73`), confirming macro-structural alignment without 1:1 lexical identifiability.
- **Zodiac 12-Month Seasonal 4-Element Split × Body-Text Stage-2 Roots (`src/exp271_zodiac_4seasons_vs_body_stage2_roots.py`)**:
  - Across all `12` physically anchored Zodiac folios (`f70v2`–`f73v`), Stage-2 roots exhibit significant internal **adjacent-month coherence (`0.7252` vs. `0.6941, p = 0.0270`)** and **same-season coherence (`0.7346` vs. `0.6886, p = 0.0300`)**, whereas cross-section `Zodiac Moist -> Body Balneo` humoral transfer (`n = 58` shared roots) tests honestly null (`r = -0.121, p = 0.366`; `0` historical plaintext words claimed).

![Figure 76 — Herbal-A Sub-Topics, 3-Cue Folio QAP & Zodiac 4-Season Bridge](../figures/fig76_exp269_271_herbalA_subtopics_3cue_qap_and_zodiac_seasons.svg)

---

### 76. Cross-Folio Near-Duplicate Lines, Multilingual Folio QAP Showdown & Bridge-Folio Audit (`exp272`–`exp274`, `v10.8.0`)

- **Cross-Folio Near-Duplicate Line & Recipe Variant Discovery (`src/exp272_near_duplicate_lines_and_recipe_variants.py`)**:
  - Scanning all `3,708` lines (`len >= 5`) uncovers **`311` cross-folio Stage-2 near-duplicate pairs (`Jaccard >= 0.50` vs. `190.6` within-section shuffled null, `z = +9.12, p = 0.032`)** and `39` pairs `>= 0.60` (`2.0×` null `19.9`), peaking at `0.75`. Strikingly, `f78v(B) <-> f86v3(C)` shares **`0.0%` raw tokens yet `71.4%` Stage-2 roots** (`qokedy/qokeedy/qokaiin`, `olfchedy/tchedy/olpchey`), visually confirming cross-folio root reuse under varying affixes. Exported `30` pairs to `data/ms408_near_duplicate_line_pairs.csv`.
- **Multilingual `50×50` Order-Free Folio-Graph QAP Showdown (`src/exp273_multilingual_folio_graph_qap_showdown.py`)**:
  - Under identical `224`-document chunking, **all 5 natural languages score `z >= +3.88` (`p = 0.0033`)** vs. `Celsus_DocShuffled_Null` (`z = +2.41`), proving folio-graph transfer reflects universal document-topic structure rather than Latin-specificity; **Classical Chinese *Bencao* Herbal leads #1 (`z = +10.10, cos = 0.7171`)**, followed by `Pinyin_Mandarin` (`+4.36`), `Medieval_Latin_Celsus` (`+3.98`), `Abjad_Latin` (`+3.89`), and `Old_Italian` (`+3.88`).
- **Forensic Audit of MS 408's Unique Bridge & Key Folios (`src/exp274_external_script_and_key_folios_audit.py`)**:
  - `f116v`'s 2 embedded Voynichese tokens (`oror` `n = 6` in B/S/P; `sheey` `n = 148` across S/B/H/P) and `f57v`'s `178` 4-ring tokens (`21` unique glyphs, `mean_len = 2.50c`) achieve **`100.0%` exact body word hit rate**, while `f66r`'s `46`-token vertical margin key (`30` short `<=2c` symbols) is non-frequency-ordered (`r = -0.025, p = 0.869`; `0` historical plaintext words claimed).

![Figure 77 — Cross-Folio Near-Duplicate Lines, Multilingual Folio QAP & Bridge Folios](../figures/fig77_exp272_274_near_dups_multilingual_qap_and_bridge_folios.svg)

---

### 77. Parallel-Line Affix-Swap Grammar, `f57v` 4-Ring Volvelle & 2×2 Herbal Showdown (`exp275`–`exp277`, `v10.9.0`)

- **Affix-Swap Grammar Matrix Across 311 Parallel Lines (`src/exp275_parallel_lines_affix_swap_grammar.py`)**:
  - Across `1,659` matched same-root pairs, **`59.7%` swap suffixes** (`suffix 8×8 chi2 = 4,504.09, p < 1e-300`, led by `edy <-> ey` [63], `in <-> r` [62], `ol <-> or` [47]) and **`33.4%` swap prefixes** (`NONE <-> o/ch/qo`). Crucially, the swap rate is **`68.9%` even strictly within the same Currier dialect** (vs. `72.7%` across dialects, Fisher `p = 0.243`), proving productive within-section morphological inflection/allomorphy rather than dialect spelling drift.
- **`f57v` 4-Ring Circular Diagram Cipher-Wheel / Volvelle Audit (`src/exp276_f57v_4ring_cipher_wheel_audit.py`)**:
  - While the 4 concentric rings do not separate into prefix-only vs. suffix-only rings (`KW p = 0.623`), **Ring 3 (`n = 52` single-char tokens) exhibits `92.31%` exact `4×13` quarter-circle periodicity (`p = 0.001` vs. `6.75%` null)**, and pairwise concatenation of `f57v`'s `72` unique ring tokens generates **`23.68%` of ALL MS 408 body tokens** (`3.3×` random short-token wheel `7.16%`, `z = +6.58, p = 0.0196`).
- **2×2 Controlled Showdown: Herbal Genre vs. Uninflected Root-Peeling (`src/exp277_bencao_vs_shennong_macer_celsus_genre_control.py`)**:
  - Stemming Latin (`4-char stem`) lifts both *Macer* (`+3.07 -> +4.31`, `+1.24z`) and *Celsus* (`+3.70 -> +4.22`, `+0.52z`), yet **BOTH terse uninflected Chinese herbals (*Shennong Bencaojing* `z = +10.94, cos = 0.788` and *Bencao* `z = +10.60, cos = 0.744`) still outscore Stemmed Latin by `>2.5×`** (`0` historical plaintext words claimed).

![Figure 78 — Parallel-Line Affix Swaps, f57v 4-Ring Wheel & 2x2 Herbal Showdown](../figures/fig78_exp275_277_affix_swaps_f57v_wheel_and_2x2_herbal_showdown.svg)

---

### 78. 280-Experiment Milestone: Suffix Grammar Audit, Concrete Botanical Cribs & 3-Way Plaintext Existence Verdict (`exp278`–`exp280`, `v11.0.0`)

- **`f57v` Ring-3 13-Glyph Key & Controlled Same-Root Suffix Audit (`src/exp278_f57v_13glyph_key_and_suffix_allomorph_verdict.py`)**:
  - `f57v` Ring 3 repeats the consensus 13-glyph cycle `['o','l','d','r','v','x','k','m','f','t','r','y','c']` (`12` unique glyphs, `Jaccard = 0.471` vs. Top-13 global glyphs). Controlling 100% for the exact same Stage-2 root proves **`5/6` top suffix pairs are genuinely distinct grammatical/section markers** (`edy <-> ol` Cramer's `V = 0.635, p < 1e-300`; `ey <-> ol` `V = 0.355`; `edy <-> ey` `V = 0.305`; `NONE <-> y` `dPos = -0.071, p = 4.4e-13`), whereas only **`in <-> r`** (`dPos = +0.029, V = 0.058`) behaves as a near-free allomorph.
- **Concrete Folio-by-Folio Botanical Crib Attack (`src/exp279_concrete_botanical_folio_crib_attack.py`)**:
  - Testing `12` famous literature-proposed Herbal folio identifications (`f2r Centaurea`, `f9r Viola`, `f33v Calendula`, `f93r Helianthus`, etc.) across Medieval Latin (`p = 0.879`), Old Italian (`p = 0.579`), and Middle High German (`p = 0.531`) plus visible physical traits (`flower_color p = 0.061`, `root_type p = 0.169`) yields an **honest null across all tests**.
- **280-Experiment 3-Way Plaintext Existence Verdict (`src/exp280_plaintext_existence_3way_verdict.py`)**:
  - Evaluating **Class I (Natural-Language Latin Nomenclator)**, **Class II (A Priori Taxonomic/Categorical Code — Wilkins/Llull style)**, and **Class III (Non-Plaintext Self-Citation Generator)** against MS 408 across 5 orthogonal invariants proves **Class II (`d5D = 4.508`) beats BOTH Class III (`7.627`, which fails cross-folio topic replication `r = +0.200` vs. MS 408 `+0.806`) AND Class I (`7.738`, which fails within-line rank `18.43` vs. `3.02` and `posR2 = 0.0036` vs. `0.0488`) by `1.69×`** (`0` historical plaintext words claimed).

![Figure 79 — 280-Experiment Milestone: Suffix Audit, Botanical Cribs & 3-Way Origin Verdict](../figures/fig79_exp278_280_suffix_allomorphs_botanical_cribs_and_3way_verdict.svg)

---

### 79. 80-Figure Milestone: Taxonomic Factorability, `Prefix × Suffix` Grid & Suffix Semantic Classifiers (`exp281`–`exp283`, `v11.1.0`)

- **Compositional Factorability Decomposition (`src/exp281_taxonomic_code_factorability_decomposition.py`)**:
  - Decomposing MS 408 tokens into `(Prefix, Stage-2 Root, Suffix)` reveals sharp division of labor: **Prefix (`8.43%`, `4.9×` Latin `1.73%`) and Suffix (`6.84%`, `5.7×` Latin `1.20%`) govern Line Zone** (`@P0`, Line-Start, Interior, Line-End); **Stage-2 Root governs Domain (`17.62%`, blind Even acc `48.9%` vs. `50.0%` full token) and Folio identity (`20.76%`)**; and **Suffix carries `7.03%` of Domain entropy (`3.1×` more than Prefix `2.27%`)**.
- **Complete `Prefix × Suffix` Taxonomic Table Atlas (`src/exp282_prefix_x_suffix_taxonomic_table_atlas.py`)**:
  - Profiling MS 408's Top-10 Prefixes and Top-10 Suffixes across 7 orthogonal axes (`H, B, S, P, @P0, Line-Start, Line-End` = `70` cells each) achieves near-perfect blind Odd→Even replication: **Suffixes `r = +0.9728` (`p = 6.71e-45`)** and **Prefixes `r = +0.9478` (`p = 1.75e-35`)**. Clear functional roles emerge: Line-Start gallows (`p- 6.28×`, `t- 3.77×`, `y- 3.19×`), Balneo/Liquid markers (`-edy B=+1.57/H=-2.03`, `qo- B=+0.76/H=-1.13`, `sh- B=+0.59`), and Herbal/Pharma markers (`-or H=+1.18/B=-1.24`, `-y H=+0.93/End 1.32×`, `-ol H=+0.73`). Exported to `data/ms408_taxonomic_prefix_suffix_grid.csv` (`20` rows, `0` historical plaintext words claimed).
- **Smoking-Gun Litmus Test: Same-Affix + Different-Root Folio Topic Coherence (`src/exp283_taxonomic_prefix_semantic_coherence_test.py`)**:
  - Testing word pairs with **completely different Stage-2 roots (`R1 != R2`)** that share the **exact same suffix** strictly within a single Currier dialect (`0%` dialect confound):
    - **MS 408 Currier B alone**: `Same Suffix + Diff Root` folio topic coherence **`z = +14.65` (`p = 0.00332`)**; `Same Prefix + Diff Root` **`z = +3.50` (`p = 0.00332`)**.
    - **MS 408 Currier A alone**: `Same Suffix + Diff Root` **`z = +11.88` (`p = 0.00332`)**; `Same Prefix + Diff Root` **`z = +7.36` (`p = 0.00332`)**.
    - **Real Medieval Latin (`Celsus`) control**: `Same Suffix2 + Diff Root` **`z = +0.05` (ZERO!)**; `Same Prefix2 + Diff Root` `z = +5.27`.
  - **Breakthrough Conclusion**: Unlike Latin grammatical endings (`z = +0.05`), **MS 408's suffixes function as SEMANTIC / TAXONOMIC TOPIC CLASSIFIERS (`z = +14.65` B / `+11.88` A)** encoding domain/category independently of the root (`0` historical plaintext words claimed).

![Figure 80 — 80-Figure Milestone: Taxonomic Factorability, Prefix x Suffix Grid & Suffix Classifiers](../figures/fig80_exp281_283_taxonomic_factorability_grid_and_suffix_classifiers.svg)

---

### 80. Decoding Suffix Classifiers, Same-Root Minimal Pairs & 2-Block Code Architecture (`exp284`–`exp286`, `v11.2.0`)

- **Individual Suffix Classifier Topic & Physical Diagram-Locus Anatomy (`src/exp284_suffix_classifier_topic_and_label_anatomy.py`)**:
  - Breaking down `Exp283`'s `R1 != R2` folio-topic coherence per suffix reveals **`4/10` suffixes in Currier B (`-ey +6.84, -aiin +6.45, -edy +3.80, -ol +2.40`)** and **`5/10` in Currier A (`-ey +7.56, -ol +5.48, -ar +4.53, -r +2.82, -y +2.75`)** independently drive topic clustering. Across 6 physical loci (`PROSE, LABEL_PLANT, LABEL_JAR, LABEL_NYMPH, LABEL_ASTRO, RING`), `Suffix × Locus` reaches **`chi2 = 631.0` (`p < 1e-300`)** and replicates blindly Odd→Even across all 60 cells at **`r = +0.7322` (`p = 2.97e-11`)**, cleanly separating **Object/Diagram-Label classifiers (`-ar +1.02, -y +0.71, NONE +0.68, -or +0.17, -ol +0.09`)** from **Prose/Process classifiers (`-in -2.31, -edy -1.66, -ey -1.07`)**. Exported to `data/ms408_suffix_classifier_profiles.csv` (`10` rows, `0` historical plaintext words claimed).
- **Same-Root Minimal-Pair Classifier Grammar (`src/exp285_same_root_minimal_pair_classifier_grammar.py`)**:
  - Holding the Stage-2 root 100% identical across `94` roots appearing in both `@L*` diagram labels and `@P` body prose proves the exact same root morphs sharply (**`chi2 = 171.2, p = 1.38e-33`**), dropping **`-aiin` (`-4.63 pp, p = 1.24e-6`), `-in` (`-3.43 pp, p = 4.77e-7`), and `-edy` (`-3.00 pp, p = 1.00e-4`)** in labels while taking `-y, -ar, NONE, -ol`. Even after exact within-folio token-frequency control (`n1 / (n1 + n2)` null), two pairs show significant directional ordering on the exact same root within a folio: **`edy -> aiin` (`z = -3.54, p = 0.000406`)** and **`edy -> ey` (`z = +2.60, p = 0.00929`)**.
- **`12×12` `Prefix × Suffix` Taxonomic Block-Code Architecture vs. Medieval Latin (`src/exp286_prefix_x_suffix_taxonomic_hierarchy_and_block_code.py`)**:
  - MS 408's `12×12` `Prefix × Suffix` grid has **fewer forbidden cells (`7.44%` vs. Latin `21.05%`)** and lower raw MI (`0.3950b` vs. `0.5566b`, `0.71×`), yet exhibits **`94.74%` 2-Block spectral purity** (vs. Latin `84.61%`) and near-perfect blind Odd→Even replication across all 144 cells (**`r = +0.9302, p = 2.00e-58`**), cleanly splitting a **`92.6%`-Cartesian Open Taxonomic Grid (`{o, ch, qo, sh, y, p, f} × {-edy, -y, -ey, -ol, -aiin, -ar, -or, -al, -ain}`)** from a **Closed Structural/Operator Layer (`{NONE, d, k, t} × {NONE, -in, -r}`)** (`0` historical plaintext words claimed).

![Figure 81 — Decoding Suffix Classifiers, Same-Root Minimal Pairs & 2-Block Code Architecture](../figures/fig81_exp284_286_suffix_anatomy_minimal_pairs_and_2block_code.svg)

---

### 81. Block 0/1 Operator Grammar, Route A External Ground-Truth Hunt & Route B Anchor Propagation (`exp287`–`exp289`, `v11.3.0`)

- **Block 0/1 Functional Grammar & Object × Process Bipartite Collocations (`src/exp287_block1_operator_and_block0_object_process_grammar.py`)**:
  - `Block 1` closed operators account for `20.58%` of prose (vs. Latin top-10 function words `11.2%`), led by **`aiin` (`n = 395`, `BOS = 0.3%`, `R_PROC = 31.4%` vs. `L_PROC = 4.3%` — a `7.3×` right-attaching pre-process particle)** and **`daiin` (`n = 763`, `BOS = 18.5%`, `EOS = 15.9%`, `L_OBJ = 39.8%` — an object-flanked delimiter)**. The `4×4` class transition matrix (`B0_OBJ, B0_PROC, B1_OP, B0_OTHER`) hits **`chi2 = 981.7` (`p = 1.56e-205`)**, and **`231` Block-0 Object × Process root pairs replicate blindly Odd→Even at `PMI r = +0.6881` (`p = 9.54e-34`)**.
- **Route A — External Ground-Truth Hunt on Zodiac, `f57v` & `f116v` (`src/exp288_routeA_astronomical_zodiac_f57v_f116v_anchor_hunt.py`)**:
  - Across the 12 physically illustrated Zodiac folios (`f70v2`–`f73v`), suffix and prefix profiles test honestly null against Classical 4 Elements (`p = 0.115`), 2 Polarities (`p = 0.267`), and 4 Seasons (`p = 0.207`). Conversely, **`f57v` Ring-3's 12 unique glyphs cover `77.8%` of all Zodiac initial glyphs vs. `66.7%` in body text (`chi2 = 69.2, p = 8.71e-17`)**, directly tying `f57v`'s 4×13 wheel to the Zodiac initial-glyph inventory. On `f116v`, the two embedded Voynichese tokens map to **`sheey` (`n = 149`, medial `pos = 0.435`, Block-0 Process across all sections)** and **`oror` (`n = 7`, late `pos = 0.767`, Object `-or` nominal)**.
- **Route B — Zero-Leakage `k=10 → 40` Multilingual Anchor Propagation (`src/exp289_routeB_historical_taxonomic_and_multilingual_crib_propagation.py`)**:
  - Fixing 10 rank/structural anchors and evaluating Hungarian-matched co-occurrence propagation on `40` unanchored roots succeeds strongly on self-split Positive Controls (**MS 408 Odd→Even `z = +9.88, Top-1 = 42.5%`**; **Celsus Latin `z = +4.66, Top-1 = 12.5%`**). On blind MS 408 Even, propagation is null/weak against continuous European prose (**Medieval Latin `r = +0.084, z = +1.61, p = 0.068`**; **Old Italian `r = +0.084, z = +2.01, p = 0.032`**) yet surges **`5.8×` stronger against a terse structured materia medica catalog (*Shennong Bencaojing* `r = +0.4839, z = +8.49, p = 0.002`)** — confirming catalog-structure isomorphism while claiming `0` historical plaintext words.

![Figure 82 — Block 0/1 Grammar, Route A Astro/f57v/f116v Audit & Route B Anchor Propagation](../figures/fig82_exp287_289_block_grammar_routeA_astro_and_routeB_propagation.svg)

---

### 82. 290-Experiment Milestone: Honest `f57v` Ablation, Catalog Modularity Audit & Block 0/1 MDL (`exp290`–`exp292`, `v11.4.0`)

- **Honest `'o'`-Removal Ablation on `f57v` Ring-3 vs. Zodiac 12 Signs (`src/exp290_f57v_ring3_vs_zodiac_12signs_dissection.py`)**:
  - Auditing `Exp288`'s `77.8%` vs. `66.7%` hit reveals `'o'` alone surges from `21.44%` (Body) to `47.79%` (Zodiac, `+26.35 pp`). Removing `'o'` completely drops the remaining 11 Ring-3 glyphs to **`57.42%` Zodiac vs. `57.06%` Body (`chi2 = 0.02, p = 0.885` pure null)**, with only `2/12` distinct dominant non-`'o'` glyphs across the 12 signs — cleanly falsifying a 1:1 12-sign `f57v` cipher-index wheel.
- **Random-Anchor Ablation & Stemmed *Macer* 76-Herb Catalog Control (`src/exp291_shennong_catalog_propagation_anatomy_and_latin_catalog_control.py`)**:
  - On *Shennong Bencaojing*, random-10 anchor permutations already achieve `r = +0.4338` (vs. rank-10 `r = +0.4839`, lift `+0.0501`), whereas `Shennong_DocShuffled_Null` collapses to `z = +1.00` (`EffRank = 24.97` vs. real `6.46` and MS 408 `4.42`), honestly diagnosing `Exp289` as **shared low-rank catalog modularity** rather than 1:1 Chinese lexical translation. Meanwhile, **Stemmed *Macer* 76-Herb Catalog** rises from raw `z = +2.62` to **`z = +5.43` (`r = +0.2265`, anchor-specific lift `+0.0624`)**.
- **290-Experiment Milestone — Blind Even-Quire MDL Compression of Block 0/1 Syntax (`src/exp292_block0_block1_syntax_mdl_compression_and_290_milestone.py`)**:
  - Across **`15,458` 100% unseen Even-Quire tokens (`13` quires)**, MS 408's normalized Block 0/1 4-class syntax + 3-zone protocol (`M1`) saves **`+4,770.1` bits (`+0.3086 b/tok`, `13/13` quires, Wilcoxon `p = 0.00012`)** over Unigram (`10.5645 -> 10.2559 b/tok`), and section-conditioned `M2` saves **`+8,237.5` bits (`+0.5329 b/tok`, `13/13` quires, `p = 0.00012`, `10.0316 b/tok`)** (`0` historical plaintext words claimed).

![Figure 83 — 290-Experiment Milestone: f57v Ablation, Catalog Modularity Audit & Block 0/1 MDL](../figures/fig83_exp290_292_290exp_milestone_f57v_ablation_catalog_and_mdl.svg)

---

### 83. Cracking the Stage-2 Root Black Box: Root-Internal Classifiers, Gallows `{k,t,p,f}` & 3-Layer Information Tree (`exp293`–`exp295`, `v11.5.0`)

- **Stage-2 Root-Internal Semantic Classifier Test (`src/exp293_stage2_root_internal_semantic_classifier_test.py`)**:
  - Applying `Exp283`'s zero-dialect-confound folio-topic coherence test directly to Stage-2 root types reveals that **even inside the Stage-2 root itself**, the right half encodes folio topics: **Root-Final char `R[-1]` (`Currier A z = +10.22, Currier B z = +7.71, p = 0.002` vs. Medieval Latin `z = +1.72, p = 0.054` NULL!)**, **Dominant Vowel `{e, o, a, NONE}` (`A z = +11.60, B z = +7.16`)**, and **Gallows Class (`A z = +5.11, B z = +4.49`)**.
- **Functional & Topical Dissection of the 4 Gallows `{k, t, p, f}` (`src/exp294_gallows_4letters_ktpf_functional_dissection.py`)**:
  - Across 28 functional cells (`4 gallows × 7 axes`), blind Odd→Even replication reaches **`r = +0.8845` (`p = 4.27e-10`)**. `p` is a `2.27×` Line-Start / Starred-Recipes (`S = +0.61`) marker, `f` is Herbal-enriched (`H = +0.87, B = -1.09`), and `k` vs. `t` are strongly opposed across domains (**`chi2 = 288.5, p = 3.03e-62`**) and across Currier B folios (**`r = -0.9039, p = 2.90e-28`**).
- **3-Layer `(Prefix, Root-Head, Suffix)` Information Tree (`src/exp295_3layer_hierarchy_prefix_root_suffix_information_tree.py`)**:
  - Conditioning on Root-Head `R0` **increases** `Prefix <-> Suffix` mutual information from `0.3878b -> 0.5266b` (**`135.78%` retention, negative co-information `-0.1388b` = synergistic 3-coordinate coding**), while MS 408's total 3-way redundancy (`18.03%`) is far lower than Medieval Latin (`29.20%`) — confirming a freer combinatorial code table (`0` historical plaintext words claimed).

![Figure 84 — Root-Internal Semantic Classifiers, Gallows k/t/p/f & 3-Layer Information Tree](../figures/fig84_exp293_295_root_internal_classifiers_gallows_and_3layer_tree.svg)

---

### 84. 85-Figure Milestone: Vowel Minimal Pairs, Root-Final Atlas & `91.4%` Zero-Dictionary 5-Slot Classifier (`exp296`–`exp298`, `v11.6.0`)

- **Identical-Skeleton Vowel Minimal Pairs `e` vs. `o` vs. `a` (`src/exp296_vowel_eoa_minimal_pair_semantic_coordinates.py`)**:
  - Profiling `{e, o, a}` across 6 axes replicates blindly Odd→Even at **`r = +0.8452` (`p = 1.01e-5`)**. Holding the consonantal skeleton 100% identical (`n = 52` shared skeletons), switching `'e' <-> 'o'` shifts Herbal share by **`-23.81 pp` (`p = 1.35e-8`)**, Balneo share by **`+5.60 pp` (`p = 0.042`)**, and Label share by **`-3.13 pp` (`p = 0.005`)** (`'e'` = Prose/Pharma/Recipes, `'o/a'` = Herbal/Label).
- **Stage-2 Root-Final Classifier Atlas (`src/exp297_root_final_classifier_atlas_and_5slot_codebook.py`)**:
  - Top-10 Stage-2 Root-Final characters replicate blindly Odd→Even across all 70 cells at **`r = +0.9358` (`p = 1.67e-32`)**, separating physical domains strictly within **Currier B alone (`chi2 = 730.3`)** and **Currier A alone (`chi2 = 738.0`)** (`R[-1]='k'` Balneo `+0.92`, `'e'` Pharma `+1.08`, `'i'` Recipes `+1.04`, `'s'` Herbal `+0.83`/Label `2.26×`, `'f'` Label `2.33×`). Exported to `data/ms408_root_final_and_vowel_codebook.csv` (`13` rows, 15th CSV ledger).
- **Zero-Dictionary 28-Slot Code Folio Classifier (`src/exp298_zero_dictionary_5slot_code_folio_classifier.py`)**:
  - Throwing away **100% of word and root identities**, just **28 compositional character-slot frequencies** (`Prefix, Gallows, Vowel, Root-Final, Suffix`) blindly classify 5 physical sections on `101` unseen Even Folios at **`79.21%` (`z = +13.23, p = 0.001`)** and strictly within **Currier B alone (`Herbal-B vs. Balneo vs. Recipes`, `n = 35` unseen Even Folios, `0%` dialect confound)** at **`91.43%` (`32/35`, `z = +7.38, p = 0.001`)**, virtually tying 200-word full-dictionary accuracy (`94.29%`, `33/35`; `0` historical plaintext words claimed).

![Figure 85 — 85-Figure Milestone: Vowels, Root-Final Atlas & 91.4% Zero-Dict Classifier](../figures/fig85_exp296_298_85fig_milestone_vowels_rfinals_and_zerodict_classifier.svg)

---

### 85. 300-Experiment Milestone: Latin Zero-Dict Control, Zero-Shot OOV 5-Slot Decoder & Exact Bit-Level Budget (`exp299`–`exp301`, `v12.0.0`)

- **Natural-Language 3-Genre & Same-Author Control on Zero-Dict 28-Slot Classification (`src/exp299_zero_dict_28slot_vs_natural_latin_3genre_control.py`)**:
  - Benchmarking `Exp298`'s **`91.43%`** Zero-Dictionary Currier-B accuracy against matched real Medieval Latin controls shows that same-author single-style *Celsus* collapses to **`44.44%` (`z = +1.52, p = 0.101` NS — `-47.0 pp` below MS 408)**, and even cross-author 3-genre Latin (*Macer/Pliny/Apicius*) trails at `80.56%` (`-10.9 pp` below MS 408 despite `100.0%` Top-200 word accuracy).
- **300-Experiment Milestone — Deterministic 5-Slot Code Decoder & Zero-Shot OOV Verification (`src/exp300_300exp_milestone_5slot_code_decoder_and_structural_translation.py`)**:
  - Strictly on **100% unseen OOV words (`count_odd == 0`)** in Blind Even Folios, MS 408's 5-slot character code (`Prefix, Gallows, Vowel, Root-Final, Suffix`) achieves **`AUROC = 0.8797` (Line-Start vs. End, `n = 1,132` OOV)**, **`0.7915` (Diagram-Label vs. Prose, `n = 3,249` OOV)**, and **`0.6925` (Balneo vs. Herbal, `n = 1,398` OOV)**. Exported `30` structurally decoded exemplar lines (`f2r, f78r, f103r`) to `data/ms408_300exp_5slot_decoder_exemplars.csv` (16th SHA-256 CSV ledger; `0` unproven plaintext words claimed).
- **Exact Bit-Level Boundary Between 5-Slot Code & Opaque Root IDs (`src/exp301_5slot_code_vs_residual_root_id_information_budget.py`)**:
  - MS 408's 5-slot code captures **`91.08%`** of word entropy, **`71.99%` of ALL word→domain MI (`0.5021 / 0.6974b`)**, and **`80.12%` of ALL word→folio topic MI**, isolating exactly **`0.6571 bits/token`** (`10×` Latin's `0.0668b`) locked inside opaque folio-specific root IDs (`0` historical plaintext words claimed).

![Figure 86 — 300-Experiment Milestone: Latin Control, Zero-Shot OOV Decoder & Bit Budget](../figures/fig86_exp299_301_300exp_milestone_latin_control_oov_decoder_and_bit_budget.svg)

---

### 86. Balneo Visual Audit, Pharma Jars vs. Plants 5-Slot LOFO & Semitic vs. Wilkins 4D Showdown (`exp302`–`exp304`, `v12.1.0`)

- **Single-Scribe Quire-13 Balneo Visual Water & Nymphs Audit (`src/exp302_balneo_visual_water_nymphs_vs_5slot_code.py`)**:
  - Across `19` Scribe-2 Balneological folios (`50` 5-slot × visual tests covering green pool area, blue water, green/blue ratio, total paint, and `@Ln` nymph counts), **`0/50` survive BH-FDR < 0.05 (`min q = 0.345`)**, honestly ruling out direct water-color/nymph-count captioning even on 5-slot codes.
- **Pharmaceutical Painted Jars (`@Lc`) vs. Plant Parts (`@Lf`) 5-Slot LOFO (`src/exp303_pharma_jar_plant_counts_vs_5slot_code.py`)**:
  - Under strict Leave-One-Folio-Out CV across `16` Pharma folios (`36` Jar tokens vs. `205` Plant-Part tokens), MS 408's 5-Slot Code blindly distinguishes Jars from Plant Parts at **`AUROC = 0.6612` (`OOV zero-shot = 0.6586`, `z = +3.05, p = 0.002`)** (`-ol` and `-or` appear `0/36` times on Jars vs. `10.2% / 8.8%` on Plant Parts; `G:k` surges `47.2%` vs. `26.3%`).
- **4D Smoking-Gun Showdown: Wilkins 5-Slot Code vs. Semitic Templatic Language vs. Medieval Latin (`src/exp304_semitic_templatic_vs_apriori_taxonomic_5slot_showdown.py`)**:
  - Across MS 408's 4 smoking-gun invariants (`Suffix-Topic z = +14.65`, `Root-Final z = +10.22`, `Zero-Dict Domain Acc = 91.4%`, `3-Layer Redundancy = 18.0%`), **A Priori Wilkins 5-Slot Code (`d4D = 1.503`)** decisively beats BOTH **Semitic Templatic Language (`d4D = 4.171`, failing suffix `z = -0.83` & root-final `+1.56`)** AND **Real Medieval Latin (`d4D = 4.264`)** by **`2.78×`** (`0` historical plaintext words claimed).

![Figure 87 — Balneo Visuals, Pharma Jars vs Plants & Semitic vs Wilkins 4D Showdown](../figures/fig87_exp302_304_balneo_visuals_pharma_jars_and_semitic_vs_wilkins.svg)

---

### 87. Full-Manuscript 6-Class Physical Label Taxonomy, Jar vs. Plant Recipe Flow & 5D Historical Code Showdown (`exp305`–`exp307`, `v12.2.0`)

- **Full-Manuscript 6-Class Physical-Object Label 5-Slot Taxonomy (`src/exp305_all_label_types_5slot_physical_taxonomy.py`)**:
  - Across all 6 objective illustrated physical-object label classes in MS 408 (`Lc` Pharma Jars `n = 36`, `Lf` Pharma Plant Parts `205`, `Ln` Balneo Nymphs `64`, `Lt` Balneo Tubes `56`, `Ls` Astro Stars `84`, `Lz` Zodiac Star-Nymphs `344`), strict Leave-One-Folio-Out (`LOFO`) 5-slot-only classification achieves **`24.70%` balanced accuracy vs. `16.67%` chance (`z = +4.86, p = 0.0010`)**, **`30.44%` OOV accuracy**, and **macro OvR `AUROC = 0.6284`**, with **`20/240` Slot × Physical-Object enrichments surviving BH-FDR < 0.05**.
  - Controlled pairwise contrasts show **Astro Stars (`Ls`) vs. Zodiac (`Lz`)** separates at **`LOFO AUROC = 0.6770` (`OOV = 0.6542, z = +5.00, p = 0.0005`)** and **Pharma Jars (`Lc`) vs. Plant Parts (`Lf`)** at **`0.6612` (`p = 0.0025`)**, whereas **Within-Balneo Scribe-2 Nymphs (`Ln`) vs. Tubes (`Lt`)** tests honestly null (`AUROC = 0.5248, p = 0.311`).
- **Tracking Physical-Object Labels into Same-Folio Prose & Quire-20 Recipes (`src/exp306_physical_label_to_prose_and_recipe_tracking.py`)**:
  - **Pharma Jar labels (`Lc`) are uniquely longer (`6.94` vs. `5.67` chars for `Lf` Plant Parts, Mann-Whitney `p = 1.29e-5`) and `7.3×` rarer in Quire-20 Recipes `S` (`5.6%` vs. `40.6%`, `OR = 0.09, p = 1.54e-5`) and `0.0%` (`0/36`) in Pharma prose `P`** — holding even when strictly length-matched at `len >= 6` (`3.2%` vs. `19.4%`, `OR = 0.14, p = 0.0428`), matching compound/finished preparation names on vessels vs. reusable raw plant ingredients.
  - Meanwhile, Balneo labels (`Ln + Lt`) flood Quire-20 Recipes (`58.2%` vs. Celestial `40.6%`, `p = 1.42e-3`), while same-folio exact-word label→prose echo tests honestly null across all classes (`1.02×–1.15×, p > 0.21`).
- **5D Historical Code Showdown: Real Wilkins (1668) vs. Medieval Pharmacopoeia vs. Semitic vs. Latin (`src/exp307_historical_wilkins_and_pharmacopoeia_code_showdown.py`)**:
  - Adding `Exp301`'s 5th invariant (`H(Word | 5-Slot) = 0.6571 b/tok`), **Real John Wilkins (1668) 40-Genus Real Character (`d5D = 3.979`)** beats **Real Medieval Latin (*Celsus*, `4.991`)**, **Medieval Antidotarium/Pharmacopoeia Code (`5.197`, failing `rf_z = +0.02` vs. MS 408 `+10.22`)**, and **Semitic Templatic (`7.267`, exploding to `H(W|5Slot) = 3.505 b/tok`)** (`0` historical plaintext words claimed).

![Figure 88 — 6-Class Physical Labels, Jar vs Plant Flow & 5D Historical Code Showdown](../figures/fig88_exp305_307_physical_label_taxonomy_jar_vs_plant_flow_and_5d_showdown.svg)

---

### 88. 310-Experiment Milestone: Pharma Jar Left-Headed Compounds, Vertical Shelf Gradient & Hand-4 Celestial Double Dissociation (`exp308`–`exp310`, `v12.3.0`)

- **Pharma Apothecary Jar (`@Lc`) Compound Decomposition Test (`src/exp308_pharma_jar_lc_compound_decomposition_test.py`)**:
  - Falsifies generic unspaced two-word concatenation (`Lc` splits into two `freq >= 5` words at `22.2%` vs. `35.1%` for length-matched MS 408 prose, `0.63×`, `z = -1.75`) and same-folio `Lc ↔ Lf` 3-gram overlap (`p = 0.521`), while uncovering **`4.09×` enrichment of asymmetric left-headed `[Lf_left + extension]` compounds (`11.1%` vs. `2.7%` prose, `z = +3.03, p = 0.021`; reverse `[word + Lf_right] = 0.0%`)**, e.g. `okoraldy = okor + aldy`, `okoldody = okol + dody`.
- **Pharma `@Lf` Vertical Shelf Gradient & Jar-Proximity Audit (`src/exp309_pharma_lf_shelf_row_position_and_jar_proximity.py`)**:
  - Across `202` `@Lf` plant-part labels on `13` Pharma folios, **`3/18` vertical top-to-bottom shelf correlations survive BH-FDR < 0.05 (`q = 0.0451`)**: top shelves hold shorter (`word_len r = +0.1941, p = 0.0056`), high-reuse core materia medica shared with Herbal (`in_H_prose r = -0.2070, p = 0.0031`) and Quire-20 Recipes (`in_S_recipes r = -0.1875, p = 0.0075`), while bottom shelves hold longer, rarer items; local jar-proximity coupling tests null (`p = 0.909`).
- **Single-Scribe Hand-4 Celestial Double Dissociation (`src/exp310_celestial_stars_ls_vs_zodiac_lz_confound_controlled_audit.py`)**:
  - **100% of `Ls` (`84/84`) and `Lz` (`344/344`) are written by Davis Hand 4** (zero scribe confound). Within Hand 4, a **2-level 5-slot physical code** emerges: **Level-1 Prefix `P:o`** separates Labels from Rings (`Within-Astro LOFO AUROC = 0.7161, OOV = 0.7215, z = +6.22`; `Within-Zodiac LOFO AUROC = 0.7383, OOV = 0.7306, z = +13.46`), while **Level-2 `V:NONE` and `RF:h`** diverge in **opposite directions** from identical ring baselines (`A_Rings 13.8% / 10.0%`, `Z_Rings 13.4% / 10.8%`), surging on **Astro Stars `Ls` (`25.0% / 19.1%`)** and dropping on **Zodiac Nymphs `Lz` (`9.0% / 6.7%`)** (`0` historical plaintext words claimed).

![Figure 89 — 310-Exp Milestone: Jar Compounds, Shelf Gradient & Celestial Double Dissociation](../figures/fig89_exp308_310_jar_compounds_shelf_gradient_and_celestial_double_dissociation.svg)

---

### 89. 90-Figure Milestone: Productive `o-` Labelization Operator, Quire-20 Top-Shelf Ingredient Slots & Unified 22-Rule 5-Slot Codebook (`exp311`–`exp313`, `v12.4.0`)

- **Productive `'o-'` Labelization Operator & Same-Folio Root Stripping (`src/exp311_po_stripped_label_root_to_ring_and_prose_matching.py`)**:
  - Stripping the leading `'o-'` from `'o'`-prefixed labels (`len >= 4`) yields an attested Ring/Prose stem **`49.9%` (`200/401`)** of the time vs. **`38.5%` (`95/247`)** for 1-char stripping on non-`o` labels (**`OR = 1.59, p = 0.0057`**), surging inside **Pharma Plant Parts (`@Lf`)** to **`57.8%` vs. `33.0%` (`OR = 2.78, p = 9.77e-4`)**. Meanwhile, same-folio `o`-peeled and core-stem echo remains null (`Zodiac p = 0.36`, `Pharma p = 0.58`), confirming domain-lexicon sharing rather than verbatim folio captioning.
- **Top-Shelf Pharma Ingredients Inside Quire-20 Starred Recipes (`src/exp312_pharma_top_shelf_ingredients_in_quire20_recipes.py`)**:
  - Top-Shelf Pharma Ingredients (`Lf_top`) reappear in Quire-20 Recipes `S` at **`50.6%` vs. Bottom-Shelf `29.9%` (`OR = 2.40, p = 0.0064`)** and exhibit a clean **three-way syntactic segregation** inside `S`: `Lf_top` (`n = 693`) **strongly repels following `-edy` process verbs (`6.9%` vs. baseline `12.9%`, `p = 1.13e-6`; vs. `-edy 21.8%`, `p = 4.19e-20`)** and occupies independent boundary slots (`10.2% / 10.1%`), whereas `Ln` Balneo terms sit late (`pos = 0.555`) right after `aiin` (`17.2%`) and `-edy` process words chain with `-edy` (`21.8%`).
- **90-Figure Milestone — Unified 22-Rule 5-Slot Physical & Functional Rulebook (`src/exp313_90fig_milestone_unified_5slot_physical_functional_rulebook.py`)**:
  - Exports the 17th SHA-256 CSV ledger (`data/ms408_90fig_5slot_physical_functional_rulebook.csv`, `22` replicated rules, `0` unproven plaintext words claimed). Strictly on unseen Even Quires (`n = 19,280`), **`100.0%`** receive `>= 1` tag and **`99.51%`** (`98.80%` on `3,836` 100% OOV tokens) receive `>= 2` simultaneous tags (`mean = 3.06` tags/tok), achieving 22-rule-only blind OOV `AUROC = 0.8036` (LineStart/End) and `0.6777` (Label/Prose).

![Figure 90 — 90-Figure Milestone: Productive o- Operator, Q20 Ingredient Slots & 22-Rule Codebook](../figures/fig90_exp311_313_90fig_milestone_o_operator_q20_ingredient_slots_and_rulebook.svg)

---

### 90. Within-5-Slot Residual Wall Anatomy, Quire-20 Directed 6×6 Recipe Flow Grammar & Paragraph Burstiness Null vs. Latin (`exp314`–`exp316`, `v12.5.0`)

- **Within-5-Slot Residual Wall Anatomy & Single-Scribe Folio Locking (`src/exp314_within_5slot_residual_0657bits_anatomy.py`)**:
  - Across all `3,806` 5-slot cells (`1,591` multi-word cells, exact `H(Word | 5-Slot) = 0.9651 b/tok`), **`70.28%`** of frequent within-cell pairs (`freq >= 5`, `n = 397`) differ by just `d = 1` character (`18.39%` pure `e<->ee / i<->ii`), `24.69%` by `d = 2`, and only `5.04%` by `d >= 3`.
  - Strictly within a single scribe, residual word choice inside identical 5-slot cells locks onto specific Currier-B folios (**Scribe 2 Balneo `+3.05 pp, z = +7.19, p = 0.0010`**, **Scribe 3 Quire-20 Recipes `+3.12 pp, z = +6.61, p = 0.0010`**) while testing null in **Scribe 1 Herbal A (`+0.44 pp, z = +0.51, p = 0.299`)**.
- **Quire-20 Starred Recipe Directed 6×6 Flow Grammar (`src/exp315_quire20_starred_recipe_4element_flow_grammar.py`)**:
  - Across `1,164` Quire-20 `@P` lines (`239` multi-line starred recipes), **`17/36` directed functional transitions survive BH-FDR < 0.05** over 1,000x within-line shuffles, defining a clean directed recipe pipeline: **`PLANT_INGR -> AIIN_OPER` (`1.22×, z = +3.00`) -> `BALNEO_FLUID` (`1.44×, z = +4.17`) / `CLOSER_M_AR` (`1.24×, z = +3.16`)**, plus **`PROCESS_EDY -> PROCESS_EDY` (`1.30×, z = +6.45`)**, with strongly forbidden reversals (`CLOSER -> OPENER 0.41×, z = -4.91`; `CLOSER -> EDY 0.67×, z = -4.44`; `EDY -> PLANT 0.69×, z = -4.31`; `AIIN -> AIIN 0.76×, z = -3.99`).
  - The 18-cell (`3` paragraph zones × `6` functional classes) recipe progression curve replicates blind Odd→Even folios at **`Spearman r = +0.8885, p = 8.39e-7`**.
- **Within-Folio Paragraph Burstiness Inside Identical 5-Slot Cells vs. Real Medieval Latin (`src/exp316_residual_id_burstiness_and_local_topic_vs_latin.py`)**:
  - Controlling simultaneously for BOTH exact folio `f` AND exact 5-slot cell `sig`, MS 408 exhibits **ZERO paragraph-level burstiness** (`All Prose +0.15 pp, z = +0.32, p = 0.378`; `Currier A +0.08 pp, p = 0.472`; `Currier B +0.17 pp, p = 0.385`; `Quire-20 Recipes +0.30 pp, p = 0.381`) vs. **Real Medieval Latin (*Celsus*) `+17.84 pp` (`71.43% vs 53.59%, z = +1.65`)** — demonstrating that within-5-slot residual variation is folio-level scribal/orthographic drift rather than per-recipe lexical nouns (`0` historical plaintext words claimed).

![Figure 91 — Within-5-Slot Residual Wall Anatomy, Q20 Flow Grammar & Paragraph Burstiness](../figures/fig91_exp314_316_residual_wall_anatomy_q20_flow_grammar_and_para_burstiness.svg)

---

### 91. Pure 5-Slot Paragraph Burstiness Double Dissociation, Quire-20 3 Recipe Archetypes & 127-Folio Herbal-to-Recipe Bridge (`exp317`–`exp319`, `v12.6.0`)

- **Pure 5-Slot Sequence & Phrase Paragraph Burstiness (`src/exp317_5slot_sequence_phrase_burstiness_within_recipes.py`)**:
  - Completing the double dissociation vs. `Exp316` (where within-5-slot residual spellings had `+0.15 pp` null paragraph burstiness), throwing away ALL residual spellings and keeping ONLY pure 5-slot codes captures **100% of Quire-20 paragraph burstiness (`1.161×, z = +4.67, p = 0.0010` vs. Raw Words `1.162×, z = +4.46, p = 0.0010`)**, as well as **All Prose Pure 5-Slot Unigrams (`1.100×, z = +7.73, p = 0.0010`)**, **All Prose 5-Slot Bigrams (`1.184×, z = +2.73, p = 0.0050`)**, and **Quire-20 5-Slot Bigrams (`1.346×, z = +2.22, p = 0.0230`)**.
- **Unsupervised 5-Slot Recipe Typology on Quire-20 Starred Recipes (`src/exp318_quire20_239_recipes_unsupervised_5slot_clustering.py`)**:
  - Fitting K-means strictly on Odd-Folio Quire-20 recipes (`n = 239` multi-line starred recipes) using ONLY the 22 replicated 5-slot features (`Exp313`) transfers blind to Even-Folio recipes across `K = 2, 3, 4` (`K3 Even R^2 = 0.0993 vs null 0.0194, z = +8.66, p = 0.0033`), with **`22/25` folios (`88.0%`) mixing `>= 2` archetypes on the exact same page**: **`Arch0` Balneo/Fluid (`16.7%`, `RF:k / S:edy / V:o`, `cos = 0.985` to Balneo)**, **`Arch1` Nominal/Timing (`49.0%`, `P:o / RF:t / G:t`, `cos = 0.944` to Astro)**, and **`Arch2` Botanical/Pharma (`34.3%`, `V:NONE / RF:h / P:ch`, `cos = 0.938` to Pharma)**.
- **Reverse-Matching All 127 Herbal Folios to Quire-20 Recipe Archetypes (`src/exp319_herbal_128folios_to_quire20_recipe_archetypes_matching.py`)**:
  - Projecting all `127` Herbal folios (`95 H_A + 32 H_B`) onto `Exp318`'s `K = 3` Quire-20 archetypes achieves **`66.93%` within-folio split-half agreement** (vs. `33.3%` chance), with highly reliable continuous affinities (`All Herbal`: `Arch2 r = +0.637, p = 7.73e-16`; `Arch0 r = +0.444, p = 1.77e-7`; `Arch1 r = +0.387, p = 6.95e-6`; strictly within Currier-B Herbal-B: `Arch2 r = +0.619, p = 1.60e-4`) (`0` historical plaintext words claimed).

![Figure 92 — Pure 5-Slot Burstiness, Quire-20 Recipe Archetypes & 127-Folio Herbal Bridge](../figures/fig92_exp317_319_pure_5slot_burstiness_q20_archetypes_and_herbal_bridge.svg)

---

### 92. 320-Experiment Milestone: Quire-20 Archetype Length Separation, Scribe-1 Herbal Visual Root-vs-Canopy Hit & 9-Recipe Structural Gloss CSV (`exp320`–`exp322`, `v12.7.0`)

- **Out-of-Feature Quire-20 Archetype Structure & Boundary Audit (`src/exp320_320exp_milestone_q20_archetypes_structure_and_gallows.py`)**:
  - Testing properties never seen by `Exp318`'s clustering, **`Arch0` Balneo/Fluid recipes are significantly shorter (`38.3` tokens / `3.95` lines) than `Arch1` Nominal (`45.4`w / `4.57`L) and `Arch2` Botanical (`45.9`w / `4.45`L)** (Kruskal-Wallis token **`H = 11.19, p = 0.00372`**; lines **`H = 9.01, p = 0.0110`**), while all 3 archetypes share universal paragraph-initial gallows (`chi2 = 6.28, p = 0.616`) and final closers (`p = 0.101`).
- **Herbal 5-Slot Archetype Affinities vs. 16D Botanical Visual Descriptors (`src/exp321_herbal_archetypes_vs_16d_botanical_visual_features.py`)**:
  - Strictly inside **single-scribe Scribe-1 Currier-A Herbal (`n = 87` folios)**, **`5/48` correlations survive BH-FDR < 0.05 (`min q = 0.0207`)** (`4/48` across All Herbal `n = 112`, `min q = 0.0254`; Currier-B Herbal `n = 24` underpowered/null `0/48, min q = 0.497`): **`Arch1` tracks root-heavy plants (`vertical_paint_centroid r = +0.3509, q = 0.0207`; `root_to_canopy_ratio r = +0.3150, q = 0.0358`)**, while **`Arch2` tracks canopy-heavy plants (`r = -0.3532, q = 0.0207`; `r = -0.3148, q = 0.0358`)**.
- **18th SHA-256 CSV Ledger: 9 Prototypical Quire-20 Recipes Token-by-Token Structural Gloss (`src/exp322_q20_3archetypes_structural_translation_catalog_csv.py`)**:
  - Exports **`data/ms408_320exp_q20_3archetypes_structural_gloss.csv`** (`9` prototypical recipes across `Arch0/Arch1/Arch2`, `370` token rows with full 5-slot code, flow class, and replicated 22-rule tags; `0` unproven historical plaintext words claimed).

![Figure 93 — 320-Exp Milestone: Q20 Archetype Length, Herbal Visual Root/Canopy & Gloss CSV](../figures/fig93_exp320_322_320exp_milestone_q20_length_herbal_visuals_and_gloss_csv.svg)

---

### 93. Confound-Proof Root-vs-Canopy Hit, 6/6 Blind 5-Slot Meaning Table, Ramon Llull 1305 Wheel & Zodiac 12-Month Calendar Anchor (`exp323`–`exp326`, `v12.8.0`)

- **Strict Within-Quire & Layout-Controlled Verdict on Scribe-1 Herbal Root-vs-Canopy (`src/exp323_scribe1_herbal_root_canopy_quire_controlled_verdict.py`)**:
  - **`4/4` correlations SURVIVE simultaneous Within-Quire centering + Text/Paint Layout control** across all `87` Scribe-1 Currier-A Herbal folios: `Arch2 × vertical_paint_centroid r = -0.356 (p = 0.0007; within-Quire alone strengthens to -0.383, p = 0.0002)`, `Arch1 × vertical_paint_centroid r = +0.348 (p = 0.0009)`, `Arch1 × root_to_canopy_ratio r = +0.309 (p = 0.0036)`, `Arch2 × root_to_canopy_ratio r = -0.288 (p = 0.0068)`, with zero Quire-order drift (`r = -0.018, p = 0.872`) — the first confound-proof botanical organ (root-heavy vs. canopy-heavy) visual hit in the suite.
- **Big Swing 1: Concrete 5-Slot Taxonomic Meaning Table Blind Even-Quire & OOV Test (`src/exp324_5slot_hypothetical_meaning_table_blind_consistency_test.py`)**:
  - **`6/6` pre-specified blind predictions PASS** on unseen Even Quires (`19,280` tokens, `3,836` 100% OOV): `P1 P:o Label OOV OR = 3.11 (p = 1.61e-5)`, `P2 P:qo(S) / P:ch(H) OR = 1.63 / 1.41`, `P3 G:t(H) OR = 1.70 (p = 6.81e-8)`, `P4 V:e(S) / V:o(H) OR = 1.66 / 2.03 (p = 6.77e-15)`, `P5 S:m Closer OOV OR = 14.52 (p = 3.63e-19)` & `S:edy chain OR = 2.14 (p = 4.79e-26)`, `P6` zero-parameter composite `S vs H` OOV `AUROC = 0.6132 (n = 3,122)`.
- **Big Swing 2A: Authentic 1305–1438 CE Ramon Llull *Ars Magna* 4-Ring Combinatorial Wheel Showdown (`src/exp325_raimundus_lullus_ars_magna_combinatorial_wheel_showdown.py`)**:
  - An authentic 14c–15c Ramon Llull 4-ring wheel (`Figura Quarta`, matching MS 408's `f57v` 4-ring volvelle and exact `1404–1438 CE` radiocarbon era) with folio-level `d = 1` scribal drift reproduces MS 408's 3-layer redundancy (`20.3%` vs. `18.0%`) and `H(W|5Slot)` (`0.955b` vs. `Exp314` `0.965b`) while overshooting `suf_z / rf_z` (`+49.6 / +20.2` vs. `+14.7 / +10.2`), identifying MS 408 as a soft Lullian/Wilkins combinatorial code.
- **Big Swing 2B: External Historical Anchors — 12 Zodiac Marginal Month Names & `f116v` (`src/exp326_marginal_month_names_and_f116v_anchor_5slot_bridge.py`)**:
  - **Zodiac `Lz` labels track cyclic 12-month calendar distance (`marz..dec`) at `Spearman r = -0.670 (5,000x Mantel p = 0.0002)` and 4-season cohesion `diff = +0.570 (p = 0.0034)`** (4-element null `p = 0.890`), whereas **Zodiac Rings on the exact same 12 folios test completely null (`r = -0.071, p = 0.251`; season `p = 0.805`)**. On `f116v`, embedded Voynichese `oror` decodes as `[LABEL + BOTANICAL_OBJECT]` and `sheey` as `[OPERATIONAL + PROCESS]` (`0` historical plaintext words claimed).

![Figure 94 — Root/Canopy Verdict, 6/6 Meaning Table, Llull 1305 Wheel & Zodiac Calendar](../figures/fig94_exp323_326_root_canopy_meaning_table_llull_and_zodiac_calendar.svg)


---

## Section 94: 95-Figure Milestone — Zodiac Solar-Seasonal Vowel Dial, Scribe-1 Herbal `t`-Root Markers & Soft Llull 5D + `f57v` Ring-3 (`exp327`–`exp329`, `v12.9.0`)

- **Experiment 327 — Zodiac 12-Month Solar-Seasonal Slot Drivers (`src/exp327_zodiac_12month_seasonal_slot_drivers_and_humoral_axes.py`)**:
  - Single-slot-only ablation on 100% single-scribe Hand-4 Zodiac `Lz` labels proves the **Vowel slot alone (`r = -0.619`)** drives `Exp326`'s `r = -0.670` cyclic 12-month correlation (dropping Vowel collapses `r` from `-0.670` to `-0.480`).
  - Comparing Warm Half (Mar–Aug, `n = 225`) vs. Cold Half (Sep–Dec, `n = 119`), **`5 / 22` 5-slot features survive BH-FDR < 0.05**: **`V:e`** surges in Cold Half (`57.1%` vs `19.6%`, `-37.6 pp, Fisher p = 3.93e-12, q < 0.0001`, 12-mo harmonic `R^2 = 0.658`, peak month `10.8` = late Oct); **`V:a`** surges in Warm Half (`32.9%` vs `5.9%`, `+27.0 pp, p = 1.97e-9, q < 0.0001`, harmonic `R^2 = 0.852`, peak month `4.5` = mid-April, `q = 0.0165`); **`S:edy`** jumps `21×` in Cold Half (`8.4%` vs `0.4%`, `p = 1.47e-4, q = 0.0011`, harmonic `R^2 = 0.856`, peak month `11.1` = Nov, `q = 0.0110`); **`G:k`** rises in Cold Half (`41.2%` vs `24.9%`, `p = 2.13e-3, q = 0.0117`).
- **Experiment 328 — Scribe-1 Herbal-A Root-vs-Canopy Exact Slot Drivers (`src/exp328_herbal_root_vs_canopy_slot_drivers_and_pharma_bridge.py`)**:
  - Under simultaneous Within-Quire + Layout residualization across `n = 87` Scribe-1 Herbal-A folios, **both `t`-slots independently code Root-Heavy plants** and survive BH-FDR < 0.05: **`RF:t`** (`vert_centroid r = +0.326, p = 0.0020, q = 0.045`; `root_to_canopy r = +0.306, p = 0.0040, q = 0.049`) and **`G:t`** (`root_to_canopy r = +0.302, p = 0.0045, q = 0.049`; `vert_centroid r = +0.276, p = 0.0096`), while **`RF:h`** (`vert r = -0.257, p = 0.0164`) and **`P:ch`** (`vert r = -0.253, p = 0.0183`) code Canopy-Heavy plants.
- **Experiment 329 — 95-Figure Milestone: Calibrated Soft Ramon Llull 1305 4-Ring Wheel 5D Showdown & `f57v` Ring Inventory (`src/exp329_calibrated_lullian_wheel_5d_victory_and_f57v_ring_map.py`)**:
  - Introducing stochastic slot-selection softness to the 14c–15c **Soft Ramon Llull 1305 4-Ring Wheel** drops its 5D distance to MS 408 to **`d5D = 4.406`** (`red = 19.4%`, `H(W|5Slot) = 0.899b`), beating **Real Medieval Latin (`4.991`)**, **Medieval Pharmacopoeia (`5.197`)**, and **Semitic (`7.267`)**, and landing right behind **Wilkins 1668 (`3.979`)**.
  - Direct character-inventory mapping of MS 408's physical 4-ring volvelle **`f57v`** shows **Ring 3 (`+Cc, n = 52`) drops vowels (`e/o/a`) to `7.7%`** (vs. `28.8%–36.8%` on Rings 2, 4, 5) while surging to **`23.1%` Gallows (`k/t/p/f`) + `38.5%` Suffix-consonants (`y/l/r/n/m`) = `61.6%`** — a physically separated consonantal key ring.

![Figure 95 — 95-Fig Milestone: Zodiac Vowel Dial, Herbal t-Roots & Soft Llull 5D + f57v Ring-3](../figures/fig95_exp327_329_95fig_milestone_zodiac_vowel_dial_herbal_t_roots_and_f57v_ring3.svg)


---

## Section 95: Cross-Section Warm-Cold Vowel Audit, Blind Pharma/Herbal-B `t`-Root Validation & `f57v` 4-Ring Combinatorial Audit (`exp330`–`exp332`, `v12.10.0`)

- **Experiment 330 — Cross-Section & Humoral Audit of `Exp327`'s Zodiac Warm-Cold Vowel Dial (`src/exp330_zodiac_warm_cold_vowel_axis_cross_section_and_humoral_test.py`)**:
  - Across all prose sections, **Balneo (`B`, water/baths)** exhibits the **lowest `V:a` (`11.5%`)** — significantly lower than same-dialect **Herbal-B (`18.9%`, `p = 1.96e-22`)**, **Recipes (`17.9%`, `p = 1.42e-29`)**, and **Herbal-A (`13.5%`, `p = 4.47e-4`)** — while surging to the **highest `S:edy` (`25.3%`)**, mirroring `Exp327`'s Zodiac Cold-Half signature (`V:a` collapse + `S:edy` `21×` jump).
  - **Astronomical Stars (`Ls, n = 84`)** sit on the Cold end (`V:a = 6.0%`, `V:e = 21.4%`, `(a-e) = -15.5 pp`), while inside Scribe-1 Herbal-A (`n = 87`, Quire+Layout controlled) `(V:a - V:e)` shows **`0 / 16` visual pigment hits (`min p = 0.221`)**, ruling out a drawing-color artifact.
- **Experiment 331 — Blind Cross-Section & Cross-Dialect Validation of `Exp328`'s Herbal `t`-Root Markers (`src/exp331_herbal_t_root_markers_blind_pharma_lf_cross_validation.py`)**:
  - Zero-parameter blind transfer of `score_rc = RF:t + G:t - RF:h - P:ch`:
    - **Test A (Currier-A Pharma Zandbergen `f88r` roots `n = 13` vs `f89r2+v2` complete plants `n = 29`)**: All `4/4` features shift in the predicted direction (`RF:t 15.4% vs 0.0%`, `P:ch 0.0% vs 20.7%`, `any_canopy 0.0% vs 24.1%`, `diff = +0.454, MW p1 = 0.0694`, power-limited by small `n`).
    - **Test B (Objective 15 Pharma Scan Tiers, `n = 32` vs `68`)**: Same direction on `RF:t` (`9.4% vs 4.4%`) and `RF:h` (`3.1% vs 16.2%`), but **statistically null (`MW p1 = 0.273`, continuous `r = +0.032, p = 0.921`)**.
    - **Test C (Unseen Currier-B Herbal-B, `n = 24`, Scribes 2 & 3)**: **Null (`vert r = -0.185, p = 0.386`; `root/canopy r = -0.204, p = 0.340`)**, proving `t`-Root coding is **Currier-A-specific**.
- **Experiment 332 — Physical `f57v` 4-Ring Volvelle Combinatorial Slot-Alignment & Generation Test (`src/exp332_f57v_4ring_volvelle_combinatorial_generation_test.py`)**:
  - The **Full 4-Ring Union (`21` chars)** covers **`99.90%` of all MS 408 prose tokens and `100.00%` of Top-100 words**.
  - However, **Ring 3 alone (`13` non-vowels `cdfiklmprtvxy`, missing `h, q, s`) is FALSIFIED as a universal prose consonant generator (`28.9%` vs matched-size random null `41.8%, z = -0.92, p = 0.805`)**; instead, Ring 3 covers **`2.14×` more Zodiac `Lz` labels (`61.9%` vs prose `28.9%`)** and uniquely flips the highest Gallows cosine (`0.3815` vs `0.208–0.243`) and lowest Vowel cosine (`0.2082` vs `0.584–0.713`).

![Figure 96 — Cross-Section Warm-Cold Audit, Blind Pharma/Herbal-B t-Roots & f57v 4-Ring Audit](../figures/fig96_exp330_332_cross_section_warm_cold_pharma_t_roots_and_f57v_4ring.svg)


---

## Section 96: Currier `A↔B` 5-Slot Conversion Table, Exact Zodiac 12-Month Solstice Flip & `f57v` Ring-3 `4×13` Key Motif (`exp333`–`exp335`, `v12.11.0`)

- **Experiment 333 — Currier-A ↔ Currier-B 5-Slot Conversion Table & Unbiased Herbal-B Visual Scan (`src/exp333_currier_a_vs_b_5slot_conversion_table_and_herbal_b_visual_audit.py`)**:
  - Across `n = 87` shared Stage-2 root skeletons attested `>= 10×` in both Currier A and Currier B, **internal root slots are 93–100% invariant (`Vowel = 100.0%`, `Root-Final = 100.0%`, `Gallows = 93.1%`)**, whereas **outer grammatical frames systematically shift (`Prefix = 77.0%`, `Suffix = 60.9%`: `ol -> edy` [8 roots], `or -> edy` [3 roots])**.
  - Between Herbal-A (`7,967` tokens) and Herbal-B (`3,462` tokens), `16 / 22` 5-slot features shift significantly (`BH-FDR < 0.05`: `G:k +13.0 pp`, `S:edy +12.6 pp`, `RF:k +11.8 pp`, `S:ol -8.4 pp`, `S:or -7.0 pp`), while an unbiased 22-feature visual scan on Herbal-B (`n = 24`) yields **`0 / 22` BH-FDR survivors (`min q = 0.312`)**.
- **Experiment 334 — Exact 12-Month Zodiac Vowel Trajectory & Within-Month Decan / Ring Audit (`src/exp334_zodiac_12month_trajectory_and_within_month_decan_vowel_audit.py`)**:
  - **Cancer (`f72r3`, M07)** is the exact zero-crossing (`(a-e) = -2.6 pp`) and physical Recto/Verso foldout boundary separating **Pisces–Gemini (M03–M06, `V:a = 38–48%`, `V:e = 0–20%`, `S:edy = 0.0%` across `0/152` tokens)** from **Leo–Sagittarius (M08–M12, `V:a = 0–10%`, `V:e = 38–68%`, `S:edy = 2.9%–13.3%`)**.
  - Within each folio, **Half 1 vs. Half 2 (`V:a p = 0.899`, `V:e p = 0.300`)**, **Inner 15 vs. Outer 15 (`V:a p = 0.655`)**, and **within-month slope vs. solar derivative (`r = -0.278, p = 0.382`)** are all flat — proving the Zodiac Vowel Dial operates strictly at the **month/folio level** (not day-by-day or decan-by-decan).
- **Experiment 335 — `f57v` Ring-3 Circular Periodicity & Direct Zodiac Bigram Audit (`src/exp335_f57v_ring3_17char_periodicity_vs_zodiac_lz_direct_mapping.py`)**:
  - Exact circular autocorrelation on `f57v` Ring 3 (`n = 52`) confirms a **4-fold period-13 repeating key motif (`4 × 13 = 52`, lag-13 match `92.3%`, lag-26 `88.5%`, `perm p = 0.00050`)**: **`o l d r v x k m f t r y c`**.
  - Its 14-char frequency vector aligns highest with Zodiac `Lz` (`r = +0.365`, non-significant `p = 0.200`), and its adjacent character bigrams test **null** against both MS 408 prose (`z = +0.24, p = 0.392`) and Zodiac `Lz` (`z = +0.03, p = 0.457`), proving Ring 3 is a **4-quadrant cyclic index/key alphabet**, not a word-spelled bigram chain.

![Figure 97 — Currier A<->B 5-Slot Conversion, Zodiac Solstice Flip & f57v Ring-3 4x13 Motif](../figures/fig97_exp333_335_ab_5slot_conversion_zodiac_solstice_and_f57v_4x13.svg)


---

## Section 97: Zodiac Solstice Labels-vs-Rings Double Dissociation, `f57v` Singularity Across 70 Rings & `A↔B` Unification vs. Latin (`exp336`–`exp338`, `v12.12.0`)

- **Experiment 336 — Zodiac Solstice Flip Confound Control: Labels vs. Circular Rings on the Exact Same 12 Pages (`src/exp336_zodiac_solstice_flip_labels_vs_rings_confound_control.py`)**:
  - Comparing Pre-Solstice (`f70v2..f72r3`) vs. Post-Solstice (`f72v3..f73v`) on the **EXACT same 12 pages written by Hand 4**:
    - **Zodiac `Lz` Nymph Labels**: **`V:a`** flips `37.2% -> 6.5%` (`+30.6 pp, p = 3.50e-12`), **`V:e`** flips `16.2% -> 52.9%` (`-36.7 pp, p = 5.70e-13`), **`G:k`** flips `24.1% -> 38.6%` (`p = 4.63e-3`), and `Month vs (V:a - V:e)` hits **`r = -0.7263 (p = 0.0075)`**.
    - **Zodiac Circular Rings (SAME 12 PAGES)**: **`V:a`** stays flat (`21.5% -> 18.6%, p = 0.282`), **`V:e`** is literally identical (`43.0% -> 43.2%, p = 1.000`), **`G:k`** moves in the opposite direction (`24.6% -> 19.4%, p = 0.066`), and `Month vs (V:a - V:e)` is **`r = -0.0421 (p = 0.8966)`**! (Only `S:edy` rises modestly on both Labels `0.0% -> 7.2%` and Rings `2.6% -> 6.7%, p = 0.0036`.)
  - **Verdict**: Physical writing-session / recto-verso drift is cleanly **FALSIFIED** for the `V:a / V:e` Vowel Dial — it is a **100% label-specific solar/calendar code**.
- **Experiment 337 — `f57v` Singularity Audit Across All `70` Circular Rings in MS 408 (`src/exp337_f57v_4x13_motif_vs_all_circular_diagrams.py`)**:
  - Across all `70` circular rings (`n_tokens >= 8`) in MS 408 (`66` non-`f57v` rings including `f67–f69` Astronomical diagrams), **`f57v.3`** (`100.0%` 1-char tokens, `92.3%` lag-13 periodicity, `7.7%` vowels, `61.5%` Gallows+Suffix) is **100% unique**: across all `66` non-`f57v` rings, max circular periodicity is `18.2%`, max 1-char rate is `27.3%`, and min vowel rate is `30.8%` (mean `40.1%`).
- **Experiment 338 — Currier `A↔B` `ol/or/edy` Unification vs. External Latin *Macer*/*Celsus* QAP (`src/exp338_ab_unified_ol_or_edy_roots_vs_latin_alignment.py`)**:
  - Collapsing ONLY `ol/or/edy/eedy -> _E` boosts Currier `A↔B` full-vocabulary cosine **`1.40×` (`0.4981 -> 0.6973`)** and Top-100 Jaccard `0.2987 (46/100) -> 0.3699 (54/100)` (Stage-2 skeletons: `0.5748 (73/100)`, `cos = 0.8255`).
  - Yet unanchored Top-30 PMI QAP alignment against real medieval Latin (*Macer Floridus* `z = -0.40, p = 0.663`; *Celsus* `z = -1.15, p = 0.875`) tests **null**, confirming Currier A/B unification clarifies an internal 5-slot combinatorial system rather than a 1:1 Latin prose cipher.

![Figure 98 — Zodiac Solstice Labels vs Rings, f57v Singularity & A/B Unification vs Latin](../figures/fig98_exp336_338_zodiac_labels_vs_rings_f57v_singularity_and_ab_latin.svg)


---

## Section 98: 340-Experiment Milestone — Productive Zodiac `a↔e` Solstice Operator, Zodiac-to-Herbal/Recipes Bridge & 19th CSV Unified 5-Slot Meaning Atlas (`exp339`–`exp341`, `v12.13.0`)

- **Experiment 339 — Exact `a↔e` Minimal Pairs & Fixed-Frame Solstice Operator Inside Zodiac `Lz` (`src/exp339_zodiac_lz_a_vs_e_minimal_pairs_and_slot_template_anatomy.py`)**:
  - Holding ALL FOUR non-vowel slots (`P + G + RF + S`) strictly identical (`n = 11` shared frames), **`9 / 11` (`81.8%`, `binom p = 0.0327`)** have `V:a` earlier than `V:e`, with a pooled 2×2 solstice flip of **`Pre (a=18, e=4)` vs `Post (a=1, e=11)` -> `OR = 49.5, p = 4.81e-5`**.
  - Independently replicates across **three distinct Prefix+Gallows templates**: `P:o + G:t` (`n = 86`, Pre `a=31.7%/e=21.7%` -> Post `a=0.0%/e=53.8%, p = 1.60e-4`), `P:o + G:k` (`n = 84`, `OR = 19.2, p = 7.09e-5`), and bare `P:NONE + G:NONE` (`n = 42`, Pre `a=78.8%/e=3.0%` -> Post `a=44.4%/e=33.3%, OR = 19.5, p = 0.0211`).
- **Experiment 340 — 340-Experiment Milestone: Zodiac Warm/Cold Root Bridge to Herbal-A & Quire-20 Recipes (`src/exp340_340exp_milestone_zodiac_warm_cold_bridge_to_herbal_and_q20.json`)**:
  - Exclusive Pre-Solstice (`68` peeled skeletons) vs. Exclusive Post-Solstice (`45` peeled skeletons) Zodiac `Lz` roots differentially populate **Herbal-A (`Pre 12.74% vs Post 8.27%`) vs. Quire-20 Recipes (`Pre 9.87% vs Post 12.03%`, Fisher `OR = 1.88, p = 7.21e-22`)** and **Pharma (`Pre 10.46% vs Post 14.19%`)**, and order Q20 archetypes on `(V:a - V:e)` (`Kruskal H = 6.78, p = 0.0337`), while Herbal-A root visuals test null (`p = 0.97`).
- **Experiment 341 — 19th Open SHA-256 CSV Ledger: Unified Verified 5-Slot Meaning Atlas (`src/exp341_unified_verified_5slot_meaning_atlas_csv.py`, `data/ms408_340exp_verified_5slot_meaning_atlas.csv`)**:
  - Compiles `21` empirically verified, confound-controlled 5-slot meanings across all `5` slot layers with explicit replication domains, explicit null/falsified boundaries, and hard epistemic cap `<= 85/100` (`0` historical plaintext words claimed), covering **`100.00%` of all MS 408 tokens with `>= 1`**, **`92.78%` with `>= 2`**, and **`60.64%` with `>= 3`** verified slot meanings.

![Figure 99 — 340-Exp Milestone: Zodiac Fixed-Frame Flip, Herbal/Recipes Bridge & 5-Slot Atlas CSV](../figures/fig99_exp339_341_340exp_milestone_zodiac_frames_herbal_bridge_and_5slot_atlas.svg)


---

## Section 99: 100-Figure Milestone (`v13.0.0`) — Zodiac 12-Sign Root Network, 5-Way Medieval Taxonomy Knockout & Full-Manuscript 21-Rule 5-Slot Audit (`exp342`–`exp344`)

- **Experiment 342 — Zodiac 12-Sign Nymph Root-Sharing Network (`src/exp342_zodiac_12signs_nymph_root_sharing_and_cross_month_network.py`)**:
  - Across all `344` Zodiac `Lz` Nymph Labels, surface TTR is `81.1%` (`279/344`), yet peeled root skeletons collapse by half to **`140` skeletons (`41.7%` TTR)**.
  - Cross-sign peeled-root Jaccard tracks the 12-month cycle (`r = -0.2563, Mantel p = 0.0140`) and Within-Solstice-Half sharing beats Cross-Half (`0.1189 vs 0.0871, p = 0.0140`), while same-sign `Lz` -> Ring root overlap tests **null (`31.91% vs 34.51%, p = 0.937`)**.
- **Experiment 343 — 5-Way Medieval Astrological & Humoral Taxonomy Showdown (`src/exp343_medieval_4humors_7planets_12signs_llull9_information_match.py`)**:
  - Competing 5 authentic 14c–15c classifications on the exact same 12 Zodiac folios (`5,000x` permutations):
    - **`#1 M1_2Polarity_Solstice_Half (K = 2)`**: **`coh = +0.7533 (z = +5.75, p = 0.0018)`**, `22D adjR2 = +0.382`, **`Vowel(a-e) adjR2 = +0.761`**!
    - **`#2 M2_4Seasons_Calendar (K = 4)`**: **`coh = +0.5698 (z = +3.84, p = 0.0022)`**, `22D adjR2 = +0.404`, `Vowel(a-e) adjR2 = +0.637`.
    - **`#3 M4_3Modalities (Cardinal/Fixed/Mutable)`**: `z = -0.83, p = 0.822` (**FALSIFIED**).
    - **`#4 M3_4Elements/4Humors (Fire/Earth/Air/Water)`**: `z = -1.12, p = 0.888` (**FALSIFIED**).
    - **`#5 M5_7Planets Classical Rulership`**: `z = -1.25, p = 0.912` (**FALSIFIED**).
  - **Verdict**: MS 408's Zodiac is organized as an **empirical solar/seasonal almanac**, NOT classical horoscopic astrology.
- **Experiment 344 — 100-Figure Milestone: Full-Manuscript 21-Rule 5-Slot Atlas Audit (`src/exp344_100fig_milestone_full_manuscript_5slot_decoder_audit.py`)**:
  - Evaluates the frozen `Exp341` 21-rule atlas across all `36,000+` tokens of MS 408: blind Odd->Even replication hits **`r = +0.9203 (p = 6.80e-18)`**, 8-section fingerprints cleanly separate Balneo (`46.9%` Fluid, `11.6%` Warm `V:a`) from Zodiac (`46.6%` Label `P:o`), and 100% OOV blind Even-Quire decoding achieves Start/End **`AUROC = 0.8079`** (`n = 1,240`), Label/Prose **`0.6828`** (`n = 3,563`), and Herbal-A vs Currier-B **`0.5805`** (`n = 2,803`) (`0` plaintext words claimed).

![Figure 100 — 100-Figure Milestone: Zodiac Root Network, Medieval 5-Taxonomy Showdown & Full-MS 5-Slot Audit](../figures/fig100_exp342_344_100fig_milestone_zodiac_network_medieval_showdown_and_5slot_audit.svg)


---

## Section 100: Zodiac 140-Root Fixed-Day Audit, Exhaustive 330-Pair Herbal-A Visual Scan & Balneo Autonomous Folio Structure (`exp345`–`exp347`, `v13.1.0`)

- **Experiment 345 — Zodiac 140 Peeled Roots Fixed-Day & Adjacent-Nymph Audit (`src/exp345_zodiac_140_peeled_roots_recurrent_calendar_rules.py`)**:
  - Of `140` peeled skeletons across `344` Zodiac `Lz` labels, `96` are unique to 1 folio and `44` recur across `>= 2` folios (`11` across `>= 4`).
  - Recurrent roots do **NOT** occupy fixed day-of-month circular positions (`obs R = 0.4473` vs null `0.4857, z = -1.05, p = 0.855`), and adjacent nymphs do **NOT** cluster by same root (`5.36%` vs null `4.00%, z = +1.42, p = 0.106`), confirming a month-level combinatorial pool rather than fixed lunar/feast days.
- **Experiment 346 — Exhaustive Simultaneous Quire+Layout Controlled 22-Slot × 15-Visual Herbal-A Scan (`src/exp346_herbalA_remaining_slots_vs_16d_visual_anatomy_ctrl.py`)**:
  - Across all `330` controlled pairs on Scribe-1 Herbal-A (`n = 87`), **`0 / 330` survive global BH-FDR < 0.05 (`min q = 0.0827`, top pair `G:p × red_crimson_pct r = +0.383, p = 0.00025`)** and **`0 / 242` non-vertical pairs survive (`min q = 0.0606`)**, confirming Herbal-A is not a visual pigment catalog beyond its Root-vs-Canopy axis.
- **Experiment 347 — Resolving the Balneo Paradox: Order-Free Yet Folio-Locked Autonomous Pages (`src/exp347_balneo_20folios_hidden_subclusters_and_sequential_structure.py`)**:
  - Across all `19` Balneo prose folios (`f75r..f84v`, 100% Scribe 2), sequential page-order continuity is **completely null** (`5-slot r = +0.0526, p = 0.740`; `non-conjoint p = 0.912`; `Stage-2 root r = +0.0044, p = 0.459`).
  - Yet **blind Top-Half -> Bottom-Half PC1 replicates at `r = +0.5579 (p = 0.0131)`**, driven by **6 folio-locked 5-slot settings** (`P:ch r = +0.644 p = 0.0029`, `V:e +0.635 p = 0.0035`, `V:o +0.540`, `G:k +0.538`, `P:o +0.507`, `P:qo +0.463`, all page-order `p > 0.44`), proving each Balneo page is an **autonomous, self-contained formula unit**.

![Figure 101 — Zodiac 140-Root Audit, 330-Pair Herbal-A Visual Scan & Balneo Autonomous Folios](../figures/fig101_exp345_347_zodiac_140roots_herbal330_and_balneo_autonomous.svg)


## Section 101: 350-Experiment Milestone — Balneo Conjoint Bifolium Locking, 18/18 Unanimous Line-Final `V:a` Switch & Q20 280-Recipe 3-Zone Grammar (`exp348`–`exp350`, `v13.2.0`)

- **Experiment 348 — Balneo 6 Folio-Locked Settings vs. 16D Visuals, Conjoint Bifolia & Structural Layout (`src/exp348_balneo_6locked_slots_vs_16d_visual_and_bifolium_structure.py`)**:
  - Across the `19` Scribe-2 Balneo prose folios (`f75r..f84v`), **conjoint bifolium sheets** (`f75/f84`, `f76/f83`, `f77/f82`, `f78/f81`, `f79/f80`) share strong 5-slot similarity (**`cos = +0.3319` vs non-conjoint `-0.1128, p = 0.00017`**), and same-leaf `r/v` sides also lock (`cos = +0.2616` vs `-0.0634, p = 0.0230`), while Recto vs Verso PC1 is flat (`p = 0.438`).
  - On the 5 pre-registered water-visual features, **`Balneo_PC1 × blue_pigment_pct`** correlates at **`r = -0.6456 (p = 0.00283, q5 = 0.0142)`**, whereas exhaustive `112`-pair visual (`0/112, min q = 0.182`) and `49`-pair structural (`0/49, min q = 0.226`, top `P:qo × nymph_label_density r = +0.598, p = 0.00686`) scans remain null. This explains `Exp347`: Scribe 2 composed Quire 13 **bifolium sheet by bifolium sheet**, not in bound page order.
- **Experiment 349 — Cross-Section, Positional & Syntactic-Neighbor Anatomy of `V:a <-> V:e` Inside Identical `(P, G)` Stem-Onset Frames (`src/exp349_zodiac_va_ve_minimal_pairs_positional_and_cross_section_semantics.py`)**:
  - Across all `22` productive `(P, G)` stem-onset frames (`12,265` tokens = `94.2%` of all `V:a`/`V:e` prose tokens), **`V:a` surges at Line-Final vs Line-Medial unanimously in `18 / 18` frames (`+20.38 pp`, Wilcoxon `p = 7.63e-6`, pooled `OR = 3.556`)**, while Line-Initial (`p = 0.338`) and Para-First-Line (`p = 1.000`) are flat.
  - Inside identical `(P, G)` frames, `V:a` and `V:e` take **distinct left and right syntactic neighbors** (`Left JSD = 0.4562 vs null 0.4076, p = 1.22e-4`; `Right JSD = 0.5021 vs 0.4277, p = 4.27e-4`), whereas `Herbal-A vs Balneo` is flat (`10/20, -1.17 pp, p = 0.852`) and `Pharma vs Balneo` flips (`1/19, -10.94 pp, p = 0.00121`). Thus prose `V:a <-> V:e` inside identical `(P, G)` is a unanimous clause/line-final syntactic switch.
- **Experiment 350 — 350-Experiment Milestone: Quire-20 `280` Star-Paragraphs 3-Zone Recipe Grammar & Within-Recipe "Ingredient Echo" Test (`src/exp350_q20_star_paragraphs_autonomous_recipe_templates_and_zone_grammar.py`)**:
  - Unlike Balneo pages, Q20 star-paragraphs (`n = 280` across `23` folios) exhibit real within-folio sequential continuity (`Adj vs NonAdj 5-slot cos = 0.8785 vs 0.8598, p = 2.9e-6`; `Same vs Diff folio p = 2.32e-11`).
  - Across `Start (20%) -> Middle (60%) -> End (20%)`, **`17 / 22` 5-slot features survive BH-FDR < 0.05** (`Odd vs Even 44D r = +0.6543, p = 1.46e-6`), anchored by **`G:p` Start (`16.14% -> 4.39% -> 0.93%, p = 4.55e-49`)**, `P:d` Middle (`p = 5.80e-13`), **`P:ch` End (`10.02% -> 15.57% -> 21.02%, p = 5.66e-18`)**, and `V:a` End (`13.13% -> 17.74% -> 18.83%, p = 6.31e-8`).
  - Crucially, **within-recipe `Start -> Body` content-root "Ingredient Echo" tests completely null** (`17.58%` same-recipe vs `16.71%` other-recipe on the same folio, `1.052x, p = 0.470`) — proving Q20 paragraphs share folio-level vocabulary and a strict 3-zone template grammar rather than narrative ingredient back-reference.

![Figure 102 — Balneo Bifolia, 18/18 Line-Final V:a Switch & Q20 3-Zone Grammar](../figures/fig102_exp348_350_balneo_bifolium_va_linefinal_and_q20_3zone.svg)


## Section 102: Fixed-Suffix `V:a` Line-Final Law, Authentic Latin Recipe Echo Positive Controls & Cross-Section 3-Zone Grammar Universality (`exp351`–`exp353`, `v13.3.0`)

- **Experiment 351 — Reconciling the Prose Line-Final `V:a` Law vs. Zodiac Solstice Flip (`src/exp351_va_ve_linefinal_law_vs_zodiac_solstice_reconciliation.py`)**:
  - Holding **suffix `S` strictly fixed**, **`V:a` STILL surges at Line-Final in `18 / 22` suffix classes (`pooled OR = 3.510, p = 2.10e-113`)**, proving `V:a`'s Line-Final preference is an intrinsic Vowel-slot law rather than a suffix artifact.
  - Meanwhile, Prose `(LF - LM)` and Prose `(V:a - V:e)` suffix shifts correlate at `r = +0.478 (p = 0.0244)`, and **Zodiac Pre-Solstice `Lz` labels align with Prose Line-Final (`cos = 0.8051` vs Line-Medial `0.6645`)** whereas Post-Solstice labels converge toward Line-Medial (`0.8083` vs `0.7855`).
- **Experiment 352 — Authentic Medieval Latin Recipe Positive Controls for `Exp350`'s Ingredient-Echo Test (`src/exp352_q20_ingredient_echo_vs_authentic_latin_recipe_positive_controls.py`)**:
  - Matched to the **exact `280`-paragraph / `23`-folio token-length geometry of Q20**, authentic Latin recipes (**_Apicius_ `1.528x, p = 3.42e-6`** on 4-char stems; `1.644x, p = 2.62e-6` raw words) and medical prose (**_Celsus_ `1.434x, p = 9.39e-5`**) exhibit strong `Start(20%) -> Body(80%)` echo, directly outperforming Q20 peeled roots (`1.052x, p = 0.470; MW p = 3.94e-4`).
  - Crucially, **Q20 RAW SURFACE WORDS DO ECHO inside the same paragraph (`50/50: 7.99% vs 6.23%, lift = 1.283x, p = 7.45e-5`; `20/80: 9.53% vs 7.78%, 1.225x, p = 0.0217`)**, whereas peeling off `P` + `S` erases the echo (`1.052x`) — localizing Q20's paragraph-specific coherence to outer affixes / full word forms!
- **Experiment 353 — Cross-Section 3-Zone Grammar Universality & Paragraph Echo Across Herbal-A, Balneo & Q20 (`src/exp353_cross_section_3zone_grammar_and_paragraph_echo_herbalA_balneo_q20.py`)**:
  - The 44D `(Start-Mid, End-Mid)` 5-slot grammar replicates **across Currier A and B**: **`Herbal-A <-> Q20 r = +0.5473 (p = 1.21e-4)`** (`17/22` FDR in both!) and **`Balneo <-> Q20 r = +0.5215 (p = 2.83e-4)`** (`12/22` FDR).
  - Within-paragraph peeled-root echo splits cleanly by genre: **Balneo (`n = 81`) DOES echo (`20/80 1.352x, p = 0.0210`; `50/50 1.249x, p = 0.0199`)**, Q20 peeled roots are flat (`1.052x, p = 0.470`), and **Herbal-A (`n = 179`) anti-echoes (`0.760x, p = 0.939`)** since the plant topic is already fixed at the folio level.

![Figure 103 — Fixed-Suffix V:a Law, Authentic Latin Echo Controls & Universal 3-Zone Grammar](../figures/fig103_exp351_353_fixed_suffix_va_latin_echo_and_universal_3zone.svg)


## Section 103: 5-Slot Tuple Wins `#1` in Q20 & Balneo Paragraph Echo, Top Q20 Repeating Anchors & Balneo 3-Scale Hierarchy (`exp354`–`exp356`, `v13.4.0`)

- **Experiment 354 — 10-Way 5-Slot Factor Ablation of Q20 Within-Paragraph Echo (`src/exp354_q20_paragraph_echo_5slot_factor_ablation.py`)**:
  - Across `280` Q20 star-paragraphs (`23` folios), the exact **`5Slot_Tuple (P|G|V|RF|S)` wins `#1` (`50/50 1.296x, p = 2.20e-5`; `df <= 25% rare items: 1.456x, p = 5.83e-4`)**, outperforming even `Full_Surface_Word` (`1.283x, p = 7.45e-5`; `df <= 25%: 1.429x, p = 1.94e-5`), `Outer_Frame_PS` (`1.185x, p = 1.39e-3`), `Stage2_Peeled_Root` (`1.133x, p = 0.110`), and `Shuffled_Null` (`0.925x, p = 0.988`).
- **Experiment 355 — Reverse-Mapping Q20's Top Within-Paragraph Repeating Surface Words (`src/exp355_q20_top_repeating_surface_words_cross_section_reverse_map.py`)**:
  - Top repeating Q20 anchors (`n = 166` candidates) are led by `chear (+39.1 pp)`, `cheal (+37.1 pp)`, `shckhy (+33.6 pp)`, `qokam (+32.1 pp)`, `oteey (+32.0 pp)`, `am (+31.7 pp)`, `lkaiin (+31.4 pp)`, and `shey (+28.0 pp)`.
  - Compared to bottom-30 non-repeating Q20 words, top-30 anchors enrich `S:aiin` (`5/30 vs 0/30, p = 0.052`) & `S:ar` (`4/30 vs 0/30`) and deplete `S:edy` (`1/30 vs 7/30, OR = 0.113, p = 0.052`), while cross-section reverse-mapping tests flat (`MW p = 0.24..1.00`), confirming paragraph-local shared vocabulary.
- **Experiment 356 — Balneo 81-Paragraph Echo Ablation & Complete 3-Scale Hierarchy (`src/exp356_balneo_paragraph_root_echo_and_bifolium_blue_water_coupling.py`)**:
  - **`5Slot_Tuple` ALSO wins `#1` in Balneo (`50/50 1.298x, p = 4.15e-3`; `20/80 1.219x, p = 0.0232`)**, beating `Full_Surface_Word` (`1.214x`) and `Inner_Core_GVRF` (`1.064x, p = 0.350`).
  - Within each Balneo page, **adjacent paragraphs ARE more similar in 5-slot profile than non-adjacent paragraphs (`cos = 0.9232 vs 0.9025, p = 0.0105`)**, completing Balneo's 3-scale hierarchy: within-page adjacent paragraphs flow (`p = 0.0105`), conjoint bifolium sheets lock (`p = 0.00017`), and bound page-to-page order is flat (`p = 0.740`).

![Figure 104 — 5-Slot Tuple Wins Q20 & Balneo Echo + Top Q20 Anchors](../figures/fig104_exp354_356_5slot_tuple_wins_q20_balneo_echo_and_anchors.svg)


## Section 104: Routes 1 & 2 — Medieval Crib Triangulation, 5-Slot Lexicon Compression & 8-Gate Meaningful Code vs. Non-Semantic Hoaxer Showdown (`exp357`–`exp359`, `v13.5.0`)

- **Experiment 357 (Route 1A) — Direct Medieval 15c Crib Triangulation (`src/exp357_route1_medieval_galenic_and_calendrical_crib_triangulation.py`)**:
  - **Crib H1 (Galenic 2×2 Zodiac Qualities): FALSIFIED** — `Temp (Hot/Cold)` `OR = 0.592 (p = 0.0815)` and `Humidity (Moist/Dry)` `OR = 0.884 (p = 0.8419)`, confirming Zodiac `V:a`/`V:e` tracks astronomical Solstice Half rather than 4-Elements/Humors.
  - **Crib H2 (Recipe 3-Zone Steepness vs *Apicius*)**: Q20 `G:p` Start-vs-End (`14.45% vs 0.97%, OR = 17.20, p = 2.93e-72`) is **`2.63×` steeper** than the steepest single formula word in authentic *Apicius* Latin recipes (`'aut' OR = 6.53, p = 0.007`), indicating a mechanical record-opener tag.
  - **Crib H3 (Blind `t`-root `"radix"` Test)**: Blind on Q20, `t`-roots surge in `Start` vs `End` (`19.04% vs 12.73%`), yet do NOT prefer solid prefixes (`P:o/P:ch`) over fluid `P:qo` (`Q20 OR = 1.086, p = 0.238`; `Pharma OR = 1.039, p = 0.914`).
- **Experiment 358 (Route 1B) — 5-Slot Lexicon Compression & Compositional Anchor Audit (`src/exp358_route1_5slot_vocabulary_compression_and_ab_crib_dictionary.py`)**:
  - Collapsing `7,919` raw surface types into `3,806` 5-slot tuples (`2.08×` compression) lets **Top-100 cover `50.80%`**, **Top-250 cover `66.65%`**, and **Top-500 cover `78.07%`** of MS 408, while **Currier A↔B Jaccard more than doubles (`0.1587 -> 0.3316, 2.09×`)**.
  - Testing Top-150 atomic 5-slot tuples against all 4 physical anchors simultaneously yields `0 / 150` multi-anchor tuples (`2 / 150` single-anchor), proving physical meaning is **compositional across slots**, not concentrated in atomic "Rosetta words".
- **Experiment 359 (Route 2) — 8-Gate Constructive Showdown: Meaningful Structured 5-Slot Code vs. Non-Semantic Generators (`src/exp359_route2_meaningful_code_vs_nonsemantic_generator_showdown.py`)**:
  - **`MS 408 Observed`: `8 / 8` gates** | **`M3 (Meaningful Structured 5-Slot Code)`: `8 / 8` gates** | **`M2 (Non-Semantic Session-Drift Hoaxer)`: `4 / 8` gates** (fails `G3` 5-slot echo, `G4` 5-slot > root echo, `G7` Zodiac same-page Labels-vs-Rings Double Dissociation, `G8` External Visual Root Anchor) | **`M1 (Non-Semantic Markov)`: `2 / 8` gates**.

![Figure 105 — Routes 1 & 2: Medieval Cribs, 5-Slot Lexicon & 8-Gate Showdown](../figures/fig105_exp357_359_routes1_2_cribs_5slot_lexicon_and_8gate_showdown.svg)


## Section 105: 360-Experiment Milestone — 5-Dial Compositional Orthogonality, Blind 4-Task Decoder (20th CSV) & Causal Sufficiency Stress-Test (`exp360`–`exp362`, `v13.6.0`)

- **Experiment 360 — 360-Experiment Milestone: 5-Dial Compositional Independence vs. Authentic Latin (`src/exp360_360exp_milestone_5dial_compositional_independence_and_capacity.py`)**:
  - MS 408 packs **`9.404` joint bits** across `(P, G, V, RF, S)` out of `13.904` marginal bits = **`67.6%` compositional independence** (`mean pairwise NMI = 0.231`, dropping to **`0.168`** in Physical Labels), vs. authentic Latin (*Apicius* `41.3%`, `NMI = 0.443`; *Macer* `46.0%`, `NMI = 0.359`) — **`1.6×` more orthogonal than natural Latin**.
- **Experiment 361 — Blind 4-Task Compositional 5-Dial Structural Decoder + 20th SHA-256 CSV (`src/exp361_compositional_5dial_structural_decoding_of_real_pages.py`)**:
  - Strictly additive 5-dial Naive Bayes (trained on Odd folios only, zero lexical memorization) achieves: **`100.0%` (`66/66`) Blind Even 3-Domain Accuracy** (`Herbal-A` / `Balneo` / `Q20`), **`1.000` (`12/12`, `p = 0.0013`) Zodiac LOSO Solstice AUROC**, **`0.9376` (`p = 9.04e-35`) Q20 Start/End AUROC**, and **`0.7408` (`p = 3.73e-267`) Line-Final AUROC**.
  - Exports the 20th open SHA-256 CSV (`data/ms408_360exp_compositional_5dial_page_decoding.csv`, `322` token-by-token compositional 5-dial decoded rows covering `f103r` P1, `f71r`, `f72v1`, and `f75r` P1; `0` unproven historical plaintext words claimed).
- **Experiment 362 — Causal Sufficiency Stress-Test: Ruling Out Any Hidden 6th Sub-Slot Lexical Layer (`src/exp362_residual_semantic_information_beyond_5dials_stress_test.py`)**:
  - Replacing every surface word `w` with a random spelling variant drawn from the **EXACT SAME 5-slot tuple `(P|G|V|RF|S)`** (`50×` Monte Carlo) preserves **`89.7%` of Q20's within-paragraph echo (`obs 1.2809x` vs `swapped 1.2520x`, `emp_p = 0.1569` null; rare `df <= 25% emp_p = 0.1176`)** and **`100%+` of Balneo's echo (`obs 1.2218x` vs `swapped 1.3239x`, `emp_p = 0.9804` null)**, proving the 5-dial tuple is **causally sufficient** for paragraph-level word identity.

![Figure 106 — 360-Exp Milestone: 5-Dial Orthogonality, Blind 4-Task Decoder & Causal Sufficiency](../figures/fig106_exp360_362_360exp_milestone_5dial_orthogonality_decoder_and_sufficiency.svg)


## Section 106: Folio-Level 6th-Layer Audit, `f57v` 4-Ring Wheel vs. 5-Dial Orthogonality & Full-Manuscript 7-Section 5-Dial Projection (`exp363`–`exp365`, `v13.7.0`)

- **Experiment 363 — Folio-Level Causal Sufficiency Across All 4 Major Prose Sections (`src/exp363_folio_level_6th_layer_causal_sufficiency_across_all_sections.py`)**:
  - Swapping every token `w` with a random spelling variant inside the **exact same 5-slot tuple `(P|G|V|RF|S)`** (`50×` Monte Carlo) at the **folio level** (`Top-50% -> Bottom-50%`) proves **Herbal-A (`95`f: `107.5%` explained, `p = 0.765`), Herbal-B (`32`f: `113.8%`, `p = 0.667`), and Q20 (`23`f: `86.3%`, `p = 0.137`) have ZERO hidden 6th sub-slot lexical layer even for rare `df <= 20%` words**.
  - **Balneo (`19`f) is the sole exception**: `df <= 50%` `1.554x vs 1.391x (p = 0.0196)` and rare `df <= 20%` **`2.503x vs 1.862x` (`57.3%` explained, `p = 0.0196`)** — isolating a real sub-5-slot folio-specific spelling layer uniquely inside Balneo!
- **Experiment 364 — `f57v` 4-Ring Wheel vs. 5-Dial Orthogonality (`src/exp364_f57v_4ring_wheel_vs_5dial_orthogonality_and_slot_mapping.py`)**:
  - MS 408 (`67.6%` indep, `NMI = 0.231`) sits midway between a 4-ring combinatorial wheel with `RF-S` coupling (`88.3%, NMI = 0.037`) and authentic Latin (*Apicius* `41.3%, NMI = 0.443`), while `f57v` Ring 2 (`14` chars) specifically isolates Gallows (`G: 100.0%` vs `V: 47.3%`, `RF: 54.4%`, `P: 59.7%`).
- **Experiment 365 — Blind 5-Dial Projection of All 65 Unmapped Folios (Pharma, Cosmo, Astro, Herbal-B) (`src/exp365_blind_5dial_decoder_full_manuscript_pharma_cosmo_astro_map.py`)**:
  - Blind 3-domain projection assigns **`35 / 35` (`100%`) unmapped Currier-B folios to Q20/Balneo** (`Herbal-B: 31 Q20, 1 Balneo`) vs Currier-A Pharma splitting `8 Herbal-A / 8 Q20` (`Fisher p = 2.02e-5`).
  - Across all **7 manuscript sections**, Zodiac Solstice Polarity separates sharply (**`KW = 94.41, p = 3.66e-18`**): Warmest = **Herbal-A (`+0.208`)** & **Cosmo (`+0.165`)**; Coldest = **Astro (`-0.647`)** & **Balneo (`-0.730`)**.

![Figure 107 — Folio-Level 6th-Layer Audit, f57v Wheel & 7-Section 5-Dial Map](../figures/fig107_exp363_365_folio_6th_layer_f57v_wheel_and_7section_map.svg)


## Section 107: Balneo 6th Layer = Micro-Allography, Herbal-A Rare 5-Slot Proximity & Line-Medial-Only 7-Section Solstice Polarity (`exp366`–`exp368`, `v13.8.0`)

- **Experiment 366 — Unmasking Balneo's Unique Sub-5-Slot "6th Layer" (`src/exp366_balneo_6th_layer_sub5slot_variant_anatomy.py`)**:
  - Across `45` multi-variant 5-slot tuples in Balneo, exactly `3 / 45` survive BH-FDR < 0.05 (`q = 0.030`): **`qol/sol` (`chi2 = 104.6`)**, **`qokedy/qokeedy` (`chi2 = 57.2`)**, and **`daiin/dain` (`chi2 = 44.6`)** (with `chedy/cheedy p = 0.006`, `okedy/okeedy p = 0.008`).
  - Folio-level `ee`-doubling (`18.7%..50.0%`) is completely independent of Conjoint Bifolia (`p = 0.471`), Page Order (`p = 0.297`), Balneo PC1 (`p = 0.789`), Blue Pigment (`p = 0.110`), and Line Length (`p = 0.502`) — confirming Scribe-2 orthographic micro-allography rather than a hidden semantic layer, so **100% of all 4 sections' semantics live inside the 5-Dial Code `(P, G, V, RF, S)`**.
- **Experiment 367 — Herbal-A Rare 5-Slot Sharing: Codicological Proximity vs. Cross-Quire Visual Similarity (`src/exp367_herbalA_95folios_5slot_shared_pairs_visual_vs_quire_control.py`)**:
  - Rare Herbal-A 5-slot tuples (`df <= 20%`, `660` tuples) cluster significantly in adjacent folios (`0.0484 vs 0.0346, p = 1.06e-5`) and same quires (`0.0388 vs 0.0343, p = 1.02e-3`), while strictly cross-quire visual similarity tests null (`Root/Canopy Mantel p = 0.641`, `16D Visual Mantel p = 0.928`).
- **Experiment 368 — Strictly Line-Medial-Only & Line-Length-Controlled 7-Section Solstice Polarity (`src/exp368_7section_solstice_polarity_line_medial_only_confound_control.py`)**:
  - Removing **100% of Line-Final and Line-Initial tokens**, the 7-section Solstice Polarity **STRENGTHENS from `KW = 94.41` to `KW = 99.80 (p = 2.77e-19)`** (`Herbal-A > Balneo p = 4.89e-11`, identical ordering: Herbal-A `+0.128`, Cosmo `+0.121` ... Astro `-0.816`, Balneo `-0.931`) and survives line-length residualization (`KW = 72.78, p = 1.10e-13`).

![Figure 108 — Balneo Micro-Allography, Herbal-A Quire Proximity & Line-Medial-Only Solstice Axis](../figures/fig108_exp366_368_balneo_allography_herbalA_quire_and_medial_solstice.svg)


## Section 108: 370-Experiment Milestone — 5-Dial Schema Fit, 224-Folio Anomaly Scanner (`f57v #1`) & Landmark Dissociations (`exp369`–`exp371`, `v13.9.0`)

- **Experiment 369 — 5-Dial Information-Budget Distance Across 6 Historical/Formal Schemas (`src/exp369_5dial_entropy_allocation_vs_historical_schemas.py`)**:
  - In 5D standardized `(H_joint, Indep_Ratio, Mean_NMI, Max_Pair_MI, Min_Dial_H)` space, **`#1 Medieval 5-Attr Pharmacopoeia Schema` (`d5D = 1.934`)** sits closest to MS 408 (`9.40b, 67.6%, NMI 0.231`), ahead of Natural Latin *Macer* (`2.036`), *Apicius* (`2.482`), Soft Lullian (`2.502`), Old Italian (`2.898`), and Hard Lullian (`3.617`).
- **Experiment 370 — 370-Experiment Milestone: 224-Folio 5-Dial Anomaly & Key-Page Scanner (`src/exp370_370exp_milestone_full_ms_226folio_5dial_anomaly_and_key_scanner.py`)**:
  - Scanning all `224` folios (`>= 10` tokens) in 22D 5-dial space automatically ranks **`f57v` `#1 / 224` most anomalous folio in MS 408 (`anom = 9.23`, `P:NONE +6.6z`, `G:f +3.3z`)**, while `f1r` (`#190/224, 3.59`) and `f66r` (`#192/224, 3.56`) sit inside ordinary prose (`mean = 4.59`).
- **Experiment 371 — Deep 5-Dial Structural Profiling of `f1r`, Rosettes (`f85–f86`), `f66r` & `f116v` (`src/exp371_f1r_rosettes_f85v2_and_f116v_5dial_decoding_profile.py`)**:
  - **`f66r` Same-Page Split**: `Margin_Labels` (`n = 51`) decodes as **Herbal-A / Warm (`Zod LLR = +1.432`)**, whereas `Body_Prose` (`n = 294`) decodes as **Q20-Recipes / Cold (`Zod LLR = -0.799`, `MW p = 5.75e-11`)**!
  - **Rosettes (`f85–f86`)**: Circular `Rings` (`n = 187`) surge `V:e` to `29.95%` vs `Prose` (`n = 1,655`) `16.92%` (`OR = 0.467, p = 0.00127`); `f1r` (`n = 208`) is standard Herbal-A (`z = +0.85`); `f116v` (`oror`, `sheey`) maps to Q20-Recipes (`-1.178`).

![Figure 109 — 370-Exp Milestone: Schema Fit, f57v #1/224 Anomaly & Landmarks](../figures/fig109_exp369_371_370exp_milestone_schema_f57v_rank1_and_landmarks.svg)


## Section 109: 110-Figure Milestone (`v14.0.0`) — `f66r` Bi-Register Audit, Universal Labels `V:a + P:o` Law & Anomalous Folios (`exp372`–`exp374`, `v14.0.0`)

- **Experiment 372 — `f66r` 3-Zone Audit (`src/exp372_f66r_margin_key_column_vs_body_prose_index_audit.py`)**:
  - Excluding single-char glyphs, `f66r`'s **15 top-margin words (`Zone 1`: `rary..raral`)** decode as **Herbal-A / Warm (`Zod LLR = +0.851`, `V:a = 50.0%`)** vs `f66r`'s **Body Prose (`Zone 3`: `Q20-Recipes / Cold`, `-0.799`, `MW p = 0.0020`)** and are enriched **`2.04×` in Currier A (`p = 1.78e-32`)** — proving `f66r` is a bi-register page! Meanwhile, `Zone 2`'s 31 left-margin single glyphs do **not** row-align with adjacent body-line onsets (`3 vs null 2.68, p = 0.527`).
- **Experiment 373 — Universal Same-Section Labels vs. Body Polarity Across All 5 Labeled Sections (`src/exp373_all_sections_same_page_labels_vs_prose_5dial_dissociation.py`)**:
  - Physical labels carry significantly higher `V:a / (V:a + V:e)` than same-section body in **`4 / 5` sections**: **`f66r` (`68.8% vs 36.6%, OR = 3.81, p = 0.016`)**, **`Pharma` (`48.8% vs 28.2%, OR = 2.43, p = 1.20e-4`)**, **`Balneo` (`61.3% vs 40.8%, OR = 2.30, p = 0.026`)**, and **`Zodiac` (`42.0% vs 32.1%, OR = 1.53, p = 0.015`)**, while surging `P:o` in `4 / 4` diagram sections (`45%..67%` vs `16%..39%`). Standalone 1-word labels thus behave as closed records obeying `Exp351`'s Line-Final `V:a` + `P:o` law.
- **Experiment 374 — 110-Figure Milestone: Top Non-`f57v` Anomalous Prose Folios (`src/exp374_110fig_milestone_top_anomalous_folios_f3r_f4r_f65v_anatomy.py`)**:
  - Across `206` prose folios, `G:p + G:f` tracks paragraph-start density (`r = +0.264, p = 1.28e-4`), whereas `S:m` is independent of `1 / line_len` (`r = +0.107, p = 0.126`). On **`f3r` (`#2 / 224`)**, `S:m` hits `12.3%` with **`79%` occurring inside the line** (vs `0%` interior on `f4r`/`f41r`/`f65v`).

![Figure 110 — 110-Fig Milestone: f66r Bi-Register Split, Universal Labels V:a+P:o Law & f3r](../figures/fig110_exp372_374_110fig_milestone_f66r_biregister_labels_va_and_f3r.svg)


## Section 110: Interior `-m` Clause-Reset Falsification, Full-MS Bi-Register Scan & 25-Pair 5-Dial Transition Matrix (`exp375`–`exp377`, `v14.1.0`)

- **Experiment 375 — Interior-Line `-m` Audit & Clause-Reset Test (`src/exp375_f3r_interior_m_anomaly_and_all_ms408_interior_m_audit.py`)**:
  - `f3r` is genuinely singular for interior-line `-m` (`16 / 22 = 72.7%` vs corpus `30.16%`, `OR = 6.50, p = 3.80e-5`). However, tokens immediately following interior `-m` (`n = 272`) do **NOT** reset to Line-Initial (`L2 = 0.3084` to Line-Initial vs `0.1912` to Ordinary Medial; `G:p` drops `0.74% vs 3.33%`, `P:ch` rises `24.26% vs 16.82%, p = 0.0019`).
- **Experiment 376 — Full-Manuscript Bi-Register Folio Scanner (`src/exp376_cross_section_bi_register_pages_and_currierAB_bridge_audit.py`)**:
  - Across `28` folios with `>= 10` labels & `>= 30` prose tokens, exactly `2 / 28` cross the Currier A/B boundary at BH-FDR < 0.05: **`f66r` (`L = +0.636` vs `P = -0.773, q < 1e-4`)** and **`f68v3` (`L = -0.766` vs `P = +0.180, q = 0.0067`)**. Within prose (`85` folios `>= 3` paras), `14 / 85` show paragraph shifts (`FDR < 0.05`), with **`f75r` (`-2.63..+0.36, q = 0.0029`)** and **`f3r` (`-0.38..+1.09, q = 0.0374`)** crossing zero.
- **Experiment 377 — Complete `5 × 5 = 25`-Pair Cross-Word 5-Dial Transition Matrix (`src/exp377_5dial_bigram_transition_grammar_and_markov_predictability.py`)**:
  - Across `30,707` within-line vs `3,345` mid-paragraph wrap bigrams (`0.8032 b` inline vs `0.1734 b` wrap = `21.6%` overall retention), the 25-pair matrix cleanly separates **Local Syntax resetting at every line wrap** (`S->G 0.0%`, `RF->P 6.0%`, `S->P 7.9%` retention) from **Cross-Line Topic Harmony** (`RF->RF 37.3%`, `S->RF 26.5%`, `S->S 20.9%` retention).

![Figure 111 — Interior -m Audit, Bi-Register Scan & 25-Pair 5-Dial Transition Matrix](../figures/fig111_exp375_377_interior_m_biregister_scan_and_25pair_5dial_matrix.svg)


---

## 111. 380-Experiment Milestone: Exact `S->P/G` Syntax Rules, Wrapped-Latin Line-Reset Contrast & Unified Blind 5-Tier MDL Audit (`exp378`–`exp380`, `Fig. 112`)

- **Exact `S_t -> P_{t+1}` & `S_t -> G_{t+1}` Syntax Rules & Currier A↔B Invariance (`exp378`)**: Across `30,707` inline prose bigrams (`9,674` Currier A, `20,580` Currier B), local cross-word 5-dial syntax is **universal across Currier A and B** (`S->P` Spearman `r = +0.4962, n = 162, p = 1.89e-11`; `S->G` `r = +0.4776, n = 86, p = 3.32e-6`). Top attracted `S->P` rules: `S:edy -> P:qo` (`1,378` vs `533.1` exp, `PMI = +1.370b`, `OR = 4.67, p = 1.52e-307`), `S:ly -> P:d` (`OR = 2.56, p = 1.06e-5`), `S:NONE -> P:k` (`OR = 2.84, p = 6.51e-46`), `S:ey -> P:t` (`OR = 2.23, p = 1.94e-12`). Top repelled `S->P` rules: `S:ain -> P:k` (`3` vs `35.7` exp, `PMI = -3.571b`, `OR = 0.08, p = 1.92e-12`), `S:r -> P:qo` (`OR = 0.23, p = 1.79e-35`), `S:s -> P:qo` (`OR = 0.26, p = 4.6e-18`).
- **MS 408 vs. Authentic Wrapped Medieval Latin 25-Pair Line-Wrap Contrast (`exp379`)**: Wrapping authentic medieval Latin (*Apicius* and *Macer Floridus*) to the exact line-length sequence of MS 408 and decomposing every Latin word into matched 5-dials (`P, G, V, RF, S`), continuous Latin retains **`65.1%` (*Apicius*, `S->P = 56.7%`)** and **`62.9%` (*Macer*, `S->P = 62.3%`)** of cross-word MI across mid-paragraph line wraps — **`7.2x–7.9x` higher** than MS 408's `S->P` wrap retention (`7.9%`, overall `21.6%`), confirming MS 408's line-unit syntax boundary is structurally alien to continuous wrapped prose.
- **380-Experiment Milestone — Unified Blind 5-Tier Chain-Rule MDL & Perplexity Audit (`exp380`)**: Training a strictly nested, properly normalized 5-dial chain-rule generative model (`P(P)*P(G|P)*P(V|P,G)*P(RF|P,G,V)*P(S|P,G,V,RF)`) strictly on Odd folios (`17,387` tokens) and evaluating BLIND on the Bottom-Half of `103` held-out Even folios (`8,633` tokens), **every single structural layer monotonically reduces blind bits/token**:
  - `Tier 0` (Independent 5-Dials): `13.8605 b/tok` (`PPL = 14,874`)
  - `Tier 1` (+Within-Word 5-Dial Coupling): `9.8251 b/tok` (`+4.0354 b/tok`, Wilcoxon `p = 6.23e-19`)
  - `Tier 2` (+Position & 3-Zone Grammar): `9.6322 b/tok` (`+0.1929 b/tok`, `p = 1.05e-15`)
  - `Tier 3` (+Within-Line `S_{t-1}` Syntax, reset at line breaks): `9.5304 b/tok` (`+0.1018 b/tok`, `p = 1.10e-11`)
  - `Tier 4` (+Blind Top-Half Folio Topic Adaptation): `9.4579 b/tok` (`+0.0724 b/tok`, `p = 8.75e-7`)
  - **Total Blind Gain (`T0 -> T4`)**: **`+4.4026 b/tok` (`38,007.5` bits saved, `p = 6.23e-19`)**, reducing blind 5-dial perplexity **`21.15x` (`14,874 -> 703`; `0` historical plaintext words claimed)**.

![Figure 112 — 380-Exp Milestone: S->P/G Syntax, Wrapped-Latin Contrast & Blind 5-Tier MDL](../figures/fig112_exp378_380_380exp_milestone_syntax_rules_latin_wrap_and_mdl.svg)


---

## 112. Dial-by-Dial Residual Entropy, 4-Dial-Fixed Minimal Pairs & Syntax-Controlled 5-Dial Idioms (`exp381`–`exp383`, `Fig. 113`)

- **Dial-by-Dial Blind Residual Entropy Decomposition (`exp381`)**: Decomposing `Exp380`'s `9.45 b/tok` blind residual entropy across all 5 dials (`103` Even folios, `8,633` tokens), **`P_Prefix` (`2.757 b/tok`, `29.2%` of payload, only `-6.8%` cut from `T0`)** and **`S_Suffix` (`2.534 b/tok`, `26.8%`)** hold **`56.0%`** of all remaining unpredicted information, whereas `RF_RootFinal` is the most predictable dial (`3.333 -> 1.590 b/tok`, `-52.3%` cut), followed by `S_Suffix` (`-36.6%`) and `G_Gallows` (`-31.9%`). Across sections (`Kruskal-Wallis H = 20.76, p = 3.53e-4`), **Balneo (`8.303 b/tok`)** is the most formulaic/predictable, followed by Q20-Recipes (`9.349`), Herbal-B (`9.561`), Herbal-A (`9.689`), and Pharma/Astro/Zodiac (`9.841`).
- **Exact 4-Dial-Fixed Minimal-Pair Semantic & Syntactic Commutation Atlas (`exp382`)**: Holding 4 of 5 dials 100% identical and flipping only 1 dial at a time, **all 5 dials replicate domain shifts blind from Odd to Even folios**: `S_Suffix` (`n = 405`, `Odd<->Even r = +0.614, p = 3.58e-37`), `RF_RootFinal` (`n = 114`, `r = +0.532, p = 8.75e-7`), `P_Prefix` (`n = 385`, `r = +0.467, p = 1.15e-18`), `V_Vowel` (`n = 91`, `#1` mean Domain JSD `0.2169`, `r = +0.405, p = 9.00e-4`), and `G_Gallows` (`n = 150`, `r = +0.325, p = 6.86e-4`). `P_Prefix` exhibits the sharpest Left-vs-Right syntactic asymmetry (`Left_S JSD = 0.3663` vs `Right_P = 0.1702`, `2.15x`, Wilcoxon `p = 1.22e-56`) and `#1` positional shift (`0.1064`).
- **Syntax-Controlled High-PMI 5-Dial Phrase & Idiom Atlas (`exp383`)**: Conditioning out `S_{t-1} -> P_t` and `S_{t-1} -> G_t` local syntax, `251` shared inline 5-dial bigrams replicate their syntax-residual PMI blind Odd→Even at **`Spearman r = +0.7892 (p = 1.24e-54)`**. The `65` strictly Odd-discovered idioms (`cnt >= 5, PMI >= +1.5b`) hit **`388` observed vs `120.5` syntax-expected in blind Even folios (`3.22x` lift, Wilcoxon `p = 4.04e-11`)**, including Currier A+B universal phrases (`25/65 = 38.5%`, e.g., `s aiin` `29 -> 32` vs `4.14` exp) and section-locked formulas (e.g., Balneo `chedy qol` `9 -> 10` vs `1.05` exp; `0` historical plaintext words claimed).

![Figure 113 — Residual Entropy by Dial, 4-Dial-Fixed Minimal Pairs & Syntax-Residual Idioms](../figures/fig113_exp381_383_dial_entropy_minimal_pairs_and_syntax_idioms.svg)


---

## 113. Idiom Line-Wrap Cohesion, Complete 11-Prefix Atlas & Trigram Markov Ceiling (`exp384`–`exp386`, `Fig. 114`)

- **Idiom Line-Wrap Split Resistance & Label Composition (`exp384`)**: Evaluating the `65` Odd-discovered syntax-residual idioms strictly BLIND on Even folios, they occur at `388 / 15,373` (`2.52%`) within lines vs only `2 / 1,702` (`0.12%`) across mid-paragraph line wraps (**`OR = 22.01x, Fisher p = 1.02e-15`**), replicate relative line position (`n = 48`, `r = +0.2917, p = 0.0443`), and `59 / 65` (`90.8%`) contain at least one diagram-label (`@L`) 5-dial tuple (`26` both, `19` W1-only, `14` W2-only, `6` neither).
- **Complete 11-Prefix Functional Coordinate Atlas (`exp385`)**: Mapping all `11` `P_Prefix` values (`>= 50` tokens) across `10` domain/structural coordinates (`110` cells), Odd↔Even blind replication reaches **`Spearman r = +0.9589 (p = 6.68e-61)`**, cleanly separating 4 orthogonal prefix families: (1) **Gallows Paragraph Openers** (`P:p 63.2% P0 / 71.6% Init`, `P:f 29.9% P0`, `P:t 18.3% P0`, `P:k 6.5% P0`); (2) **Line-Initial Openers** (`P:y 37.0% Init`, `P:d 21.5% Init / 34.7% Herbal-A`); (3) **Entity/Label Opener** (`P:o 7.0% Label` = `35x` `P:qo`'s `0.2%`); and (4) **Interior Process/Recipe Core** (`P:qo 65.5% Balneo+Q20 / 0.2% Label`, `P:ch 0.0% P0 / 2.6% Init`, `P:sh`).
- **Higher-Order Trigram Idioms Beyond 1st-Order Bigram Markov (`exp386`)**: Conditioning out pairwise bigram transitions (`E_bg = c(t1,t2)*c(t2,t3)/c(t2)`), exact 3-word 5-dial trigrams yield only `4` Odd candidates (`EvenObs = 4` vs `BgExp = 3.09`, `1.29x`, `p = 1.000` NULL), matching authentic medieval Latin wrapped to MS 408 line lengths (*Macer* `1` vs `0.95`, *Apicius* `0` vs `0.52`, both `p = 1.0`) — confirming MS 408's phrase layer is pairwise bigram + 1-line slot scaffold, not 3-word rigid boilerplate (`0` historical plaintext words claimed).

![Figure 114 — Idiom Line-Wrap Cohesion, 11-Prefix Atlas & Trigram Markov Ceiling](../figures/fig114_exp384_386_idiom_cohesion_prefix_atlas_and_trigram_ceiling.svg)


---

## 114. All-3-Routes External Breakthrough: Real Medieval Latin 5-Attr Code, Physical Landmarks & 8-System Collision (`exp387`–`exp389`, `Fig. 115`)

- **Route A — Real Medieval Latin 1-Line 5-Attribute Pharmacopoeia Code (`exp387`)**: Deterministically encoding real *Macer Floridus* + *Apicius* + *Celsus* medical Latin into 1-line 5-attribute pharmacopoeia records hits **`#1 d5D = 1.488`** against MS 408's 5 killer invariants (`I1=66.2%` vs `67.6%`, `I2=0.0%` vs `7.9%`, `I3=25.2%` vs `29.2%`, `I5=+5.05b` vs `+4.33b`), outperforming continuous 5-attr without line-reset (`1.876`) and raw wrapped Latin (`4.366`, **`2.93x` closer**).
- **Route B — Direct External-Anchor Attack on Pharma, Zodiac & `f116v` (`exp388`)**:
  - **Pharma Jars (`Lc`) vs Plant Parts (`Lf`)**: Matched-size 5-dial entropy falsifies the closed-preparation jar hypothesis (`H(Lc) = 5.170b` vs `H(Lf) = 5.088b`, `p = 1.000`), and same-folio `Lc <-> Lf` coupling is null (`cos = 0.623` vs `0.641`, `p = 0.820`).
  - **Zodiac 12 Signs**: **Solstice (`OR = 14.32, p = 3.40e-16`)** crushes Animal-vs-Human (`OR = 3.76`), North/South Equinox (`OR = 2.82, p = 1.37e-3`), and Classical Melothesia Head-to-Foot (`r = -0.488, p = 0.108` null).
  - **`f116v` Marginalia**: Embedded Voynich tokens (`n = 2`) score closest to `Q20-Recipes` (`-13.078`) over Balneo (`-13.520`), Herbal-A (`-13.964`), and Labels (`-14.122`).
- **Route C — 5 Untested Real-Corpus Encodings & Languages Collision (`exp389`)**: Across 5 newly tested real-corpus systems, **`#2 Real_5Col_Grid_Table_Cipher` (`d5D = 1.658`, `I2=0.0%`)** joins Route A's 1-line 5-attr code at the top, while **`Real_Mandarin_Pinyin_Bencao` (`2.484`)**, **`Real_Semitic_Abjad_Celsus` (`3.518`, `I2=85.0%`)**, **`Real_Medieval_Abbrev_Celsus` (`4.753`)**, and **`Real_Old_Italian_Wrapped` (`5.255`)** are eliminated. Crucially, both top winners miss MS 408 only on `I4` (`RF` entropy cut `-26%..-28%` vs MS 408 `-52.3%`), pinpointing Dial 4 (`RF`) as table-constrained rather than free plaintext consonants (`0` historical plaintext words claimed).

![Figure 115 — All-3-Routes External Breakthrough: Real 5-Attr Code, Physical Landmarks & 8-System Collision](../figures/fig115_exp387_389_routesABC_real_5attr_landmarks_and_8system_collision.svg)


---

## 115. 390-Experiment Milestone: `(P,G,V)->RF` Lookup Table Reverse-Engineering, Table-Bound Real-Latin Encoder (`d5D = 1.145`) & Exact Invertibility Audit (`exp390`–`exp392`, `Fig. 116`)

- **Reverse-Engineering MS 408's `(P,G,V) -> RF` Lookup Table (`exp390`)**: Evaluating blind Odd→Even `RF` prediction across `103` Even folios, `(P,G,V)` slashes `RF` cross-entropy from `3.3064` down to **`1.5599 b/tok`** (`p = 6.23e-19` vs Marginal and `p = 6.23e-19` vs `V`-only `2.3031`), hitting **`62.49%` Top-1** and **`89.50%` Top-3** accuracy! Across all `102` `(P,G,V)` keys with `cnt >= 10` in Odd, `69 / 102` (`67.6%`) exceed `50%` Top-1 purity (e.g., `P:sh|G:NONE|V:NONE -> RF:h`: `96.7%` Odd → `97.9%` blind Even; `P:qo|G:p|V:o -> RF:f`: `94.7%` Odd → `100.0%` blind Even).
- **Table-Bound Real-Latin 5-Column Encoder (`exp391`)**: Equipping `Exp387`'s real *Macer*+*Apicius*+*Celsus* encoder with a deterministic 4-entry `(P,G,V) -> RF` lookup sub-table reduces 5D distance to MS 408 from `1.488` down to **`1.145` (`-23.0%`)**, matching `I1` Orthogonality (`66.4%` vs `67.6%`), `I2` Wrap Reset (`2.4%` vs `7.9%`), and `I3` `P`-Share (`30.3%` vs `29.2%`) within `1–5pp` (`3.8x–4.6x` closer than raw Latin `4.37` or Old Italian `5.26`).
- **Exact Invertibility & Information-Loss Audit (`exp392`)**: Encoding `8,109` unique Latin words through this table-bound 5-column encoder produces `4,223` unique 5-dial codes (**`1.92` Latin words/code**, matching MS 408's **`2.08` surface words/5-dial code** from `Exp358`), retaining **`88.3%`** of Latin word entropy (`9.770b` of `11.068b`) while irreversibly merging **`1.298 bits/token`** of exact-word equivocation. Even WITH the exact key, blind Even recovery hits **`100.0%` Domain Semantic Class**, **`56.1%` Top-1**, and **`68.3%` Top-5** exact word — proving that a table-bound 5-column pharmacopoeia encoding behaves as **semi-lossy structured shorthand**, not a 1-to-1 letter substitution cipher (`0` historical plaintext words claimed).

![Figure 116 — 390-Exp Milestone: (P,G,V)->RF Table, Table-Bound Real Latin d5D=1.145 & Invertibility Audit](../figures/fig116_exp390_392_390exp_milestone_rf_table_d5d_closure_and_invertibility.svg)


---

## 116. Direct Code-to-Latin Matching, MHG German/Occitan Collision & Full-Page Operational Decoding (`exp393`–`exp395`, `Fig. 117`)

- **Option 1 — Direct 50×50 MS 408 ↔ Real-Latin 5-Attr Code Matching (`exp393`)**: Fitting a 1-to-1 bijection strictly on Odd folios (4 positional/freq cues + 50×50 inline PPMI QAP) yields only a weak Zipfian graph echo on blind Even folios (`r = +0.0503` vs null `-0.0075`, `z = +2.97, p = 0.0020`), fails line-position alignment (`r = -0.0190, p = 0.896` null), and does **not** produce coherent Latin sentences — confirming blind code-to-code matching remains formally underdetermined.
- **Option 2 — First-Ever Middle High German (`f116v` Language) & Old Occitan Medical Collision (`exp394`)**: Raw wrapped MHG German (`76.9%` `S->P` wrap retention) and Old Occitan (`80.5%`) both fail MS 408's `7.9%` line-wrap reset by `9.7x–10.2x`, while applying `Exp391`'s 1-line table-bound 5-col encoder eliminates wrap retention (`0.0%`; small-clause vocab caveat explicitly noted).
- **Option 3 — Full-Page Blind LOFO Operational Data-Table Decoding (`exp395`)**: Decoding complete flagship pages strictly blind (trained on all OTHER folios), both **`f75r` (Balneo, `53` lines, `418` tokens: `r = +0.2977, p = 5.29e-10`)** and **`f107r` (Q20 Recipes, `51` lines, `487` tokens: `r = +0.2901, p = 6.74e-11`)** exhibit highly significant operational slot ordering and a clean register inversion (`f75r`: `PROC 23.4% > ENT 13.9%` vs `f107r`: `ENT 22.0% > PROC 12.3%`, `OPEN` doubling `6.2% -> 10.7%`; `0` historical plaintext words claimed).

![Figure 117 — Code-to-Latin Matching, MHG/Occitan Collision & Full-Page Operational Decoding](../figures/fig117_exp393_395_code_matching_mhg_occitan_and_fullpage_decoding.svg)


---

## 117. 400-Experiment Milestone: Paleographic 15c Cappelli Glyph-Shape Match, Zipf Stroke Ergonomics, Full-Codex 226-Folio Atlas (`21st` CSV) & Grand Decipherment Boundary (`exp396`–`exp400`, `Fig. 118`–`Fig. 119`)

- **Paleographic 15c Cappelli Glyph-Shape-to-Position Audit (`exp396`)**: Testing `15` visually matched `EVA <-> 15c Latin Cappelli` glyph pairs across `45` word-position cells (`Init/Med/Final`), the visual-shape bijection hits **`Spearman r = +0.5028`** vs `10,000x` random bijection null `+0.1429` (**`z = +2.40, perm_p = 0.00890`**). Iconic matches include `y/9` Final (`86.6%` vs `100.0%`), `q/4` Initial (`99.4%` vs `80.2%`), and `d/d` (`L1 = 0.14`), demonstrating that MS 408's script creator borrowed 15th-century Latin/Cappelli glyph shapes together with their word-positional habits.
- **Zipf Stroke Ergonomics & 5-Dial Stroke Hierarchy (`exp397`)**: Using Davis (2020) paleographic stroke counts, MS 408 obeys Zipf's Law of Abbreviation **`3.3x`** more strongly than 15c Latin minuscule (`r = -0.6737, p = 0.00113` vs `-0.2016, p = 0.368` null) and exhibits an engineered 5-dial stroke hierarchy (`KW = 56,962.9, p < 1e-300`: `G_Gallows 4.10` > `S_Suffix 3.55` > `P_Prefix 2.79` > `RF 2.40` > `V_Vowel 1.22` strokes).
- **Antidotarium / Circa Instans vs. MS 408 Q20 Recipes (`exp398`)**: Both exhibit steep Start-Opener grammar (Antidotarium `OR = inf, p = 7.15e-15`; Q20 `OR = 13.47, p = 8.92e-114`), yet Q20 retains strong 50/50 within-paragraph 5-dial echo (`1.663x, p = 4.10e-13`) unlike Latin recipes that switch from ingredients to disease indications (`0.226x, p = 1.00`).
- **Full-Codex 226-Folio Operational Table Atlas (`exp399`, `21st` SHA-256 CSV) & 400-Experiment Grand Synthesis (`exp400`)**: Exporting `data/ms408_400exp_224folio_operational_table_atlas.csv` (`226` folios), **`205 / 206` (`99.5%`) prose folios** achieve positive blind LOFO operational slot-order correlation (`176 / 206` individually `p < 0.05`, **`mean r = +0.3034, Wilcoxon p = 7.57e-36`**). Across all 400 experiments, MS 408 behaves universally as a 1-line, table-bound 5-dial operational/shorthand notation built on 15c Latin/Cappelli paleographic habits, while unique historical plaintext word recovery remains formally underdetermined absent an external bilingual crib (`0` historical plaintext words claimed).

![Figure 118 — Paleographic Cappelli Shapes, Zipf Stroke Law & Antidotarium vs Q20](../figures/fig118_exp396_398_paleographic_cappelli_strokes_and_antidotarium.svg)

![Figure 119 — 400-Exp Milestone: Full-Codex 226-Folio Operational Atlas & Grand Decipherment Boundary](../figures/fig119_exp399_400_400exp_milestone_full_codex_atlas_and_boundary.svg)


---

## 118. Direct 15c Cappelli Abbreviation Phonetic, Anchor & Double-Dissociation Test (`exp401`–`exp403`, `Fig. 120`)

- **Direct 15c Cappelli Abbreviation Lexical Expansion (`exp401`)**: Directly testing whether `Exp396`'s visual `EVA <-> 15c Cappelli Latin` glyph-shape bijection (`r = +0.5028, p = 0.0089`) expands MS 408 into readable Latin or Old Italian, the positive control (*Cappelli-abbreviated Macer Latin* expanded back) achieves **`92.06%`** dict4 lexical hits! In contrast, fixed visual Cappelli expansion on MS 408 blind Even folios yields only **`0.77%` Latin** (vs random bijection null `0.27%`, `1,000x perm p = 0.0589` — marginal/null) and **`0.12%` Old Italian** (vs null `0.28%`, `p = 0.3606` null). Anchored Odd→Even coordinate search (fixing `y,q,d,a,o,e` and optimizing the remaining 12 glyphs) overfits Odd (`19.06%`) and collapses on blind Even (`9.23%`), ruling out unencrypted 1:1 15c Cappelli shorthand (`0` historical plaintext words claimed).
- **Cappelli Expansion on External Physical Anchor Zones (`exp402`)**: Applying the same visual Cappelli expansion to three external anchor zones yields strictly null alignment: (1) **Zodiac Sign/Month names** (`12` folios): observed mean normalized Levenshtein similarity `0.2521` vs `1,000x` shuffled sign null `0.2472` (`p = 0.1748` null); (2) **Pharma Labels (`241` labels) vs Prose** against medieval botanical nouns: `0.3805` vs prose `0.3895` (`500x perm p = 0.9581` null); (3) **`f116v` Voynich words** expand to non-Latin `oror -> oror`, `sheey -> seeeus`.
- **3-Axis Cappelli Shape vs. Phonetic Double Dissociation (`exp403`)**: Testing the visual bijection across three orthogonal statistical axes reveals an unexpected **`PHONETIC_AND_POSITIONAL_MATCH`** without plain Latin words:
  1. **Axis 1 — Word-Position (`45` cells, `Exp396`)**: **`r = +0.5028`** (`z = +2.40, 10,000x perm p = 0.00890`).
  2. **Axis 2 — Glyph Frequency (`15` glyphs)**: `r = +0.2964` (`z = +1.11, 10,000x perm p = 0.14249`, ns).
  3. **Axis 3 — Character Bigram Transition Matrix (`15 × 15 = 225` cells)**: **`r = +0.2358`** vs random null `+0.0080` (**`z = +2.10, 10,000x perm p = 0.01990`** — survives global BH-FDR `< 0.05` across `645` primary tests!).
  - **Takeaway**: MS 408's script creator borrowed 15th-century Latin/Cappelli **both** at the word-boundary/positional level AND at the character-bigram transition level (e.g., `qu-`, `de`, `-us`, vowel-consonant alternation) to construct a 5-dial structured code, WITHOUT writing unencrypted Latin plaintext (`0` historical plaintext words claimed).

![Figure 120 — Direct 15c Cappelli Expansion, External Anchors & 3-Axis Double Dissociation](../figures/fig120_exp401_403_cappelli_expansion_anchors_and_bigram_dissociation.svg)


---

## 119. Cappelli Interior Bigram Dissection, Multi-Char Ligature Expansion & Vowel-Elided Abjad Skeleton Test (`exp404`–`exp406`, `Fig. 121`)

- **Strict Word-Interior Dissection of the `15 × 15` Cappelli Bigram Match (`exp404`)**: Testing whether `Exp403`'s `15 × 15` bigram correlation (`r = +0.2358, p = 0.01850`) is merely a word-boundary artifact (`q`-initial / `y`-final), excluding BOTH `w[0]` and `w[-1]` proves that **strictly word-interior bigrams STILL correlate with 15c Cappelli Latin (`r = +0.2398, z = +1.96, 10,000x perm p = 0.02690`)**! Dropping `y/9` and `q/4` simultaneously (`13 × 13`) reduces `r` to `+0.1838` (`z = +1.60, p = 0.06249`), showing BOTH `q<->4` (`qo~4o`, `z_prod = 20.00`, LOGO `Δr = +0.1033`) AND genuine interior pairs (`in~in`, `ke~te`, `ra~ra`, `ka~ta`, `ck~ct`, `mo~mo`, `da~da`) contribute, while the three negative drags (`i/i -0.0845`, `y/9 -0.0713`, `e/e -0.0625`) reflect MS 408's EVA minim/loop repetitions (`ii`, `ee`).
- **Multi-Character EVA Ligature & Syllable Cappelli Expansion (`exp405`)**: Expanding multi-character EVA blocks (`aiin, cth, ckh, iin, qo, ch, sh, dy, ee, ol, or, al, ar`) hits **`100.00%`** on the multi-char Cappelli *Macer* positive control, whereas fixed 15c ligature expansion on MS 408 Even folios hits only **`4.02%` Latin (`p = 0.0569` null)** and **`2.67%` Old Italian (`p = 0.1878` null)**. Unconstrained Odd→Even block optimization (`Odd 15.27% -> Even 15.94%`) is exposed as **degenerate many-to-one collapse** (`ch=sh=p`, `ol=or=aiin=o`, `al=ar=i`, `k=t=p=t`), matching only `35` unique Latin types (`chedy/shedy -> pede`, `qokaiin/qokol -> orto`).
- **Vowel-Elided / Consonantal-Skeleton (Tachygraphic Abjad) Test (`exp406`)**: Stripping vowels (`o,a,e,i,y`, keeping skeletons `len >= 3`) hits **`100.00%`** on *Macer* Latin positive controls (vs `12.33%` random consonant perm), whereas fixed Cappelli visual consonants on MS 408 Even folios hit **`18.51%` vs `17.56%` random null (`p = 0.4296` strictly NULL)** for Latin and `20.13%` vs `13.50%` (`p = 0.2438` NULL) for Old Italian. Unconstrained consonant optimization (`81.07% -> 80.89%`, vs shuffled control `60.31%`) is likewise exposed as degenerate collapse (`k,t,p,f,d -> t` and `n,m,r,l -> s`), falsifying vowel-elided Latin/Italian tachygraphy (`0` historical plaintext words claimed).

![Figure 121 — Cappelli Interior Bigram Dissection, Multi-Char Ligatures & Abjad Skeletons](../figures/fig121_exp404_406_cappelli_interior_bigrams_ligatures_and_abjad.svg)


---

## 120. Word-Internal Transposition/Anagram, Strictly Bijective 1:1 MCMC Cipher Solver & 5-Language Paleographic Fingerprint (`exp407`–`exp409`, `Fig. 122`)

- **Word-Internal Transposition, Reversal, Cyclic-Shift & Exact Multiset Anagram Test (`exp407`)**: Positive controls (reversed & anagrammed *Macer* Latin) both recover **`100.00%`**. Under 15c Cappelli visual expansion on MS 408 blind Even folios, **word reversal (`1.35%` vs `0.19%` null, `p = 0.1718`)** and **cyclic shift (`2.50%` vs `0.99%` null, `p = 0.1099`)** test null. Exact multiset anagram matching (simultaneously testing every possible within-word transposition) yields **`16.93%` Latin (`p = 0.0020`)** and **`20.05%` Old Italian (`p = 0.0010`)** vs `5.99%/5.10%` random-bijection null — far below the `100.0%` anagram control (ruling out a pure transposition cipher) while reflecting the shared European vowel/consonant unigram inventory (`o,a,e,i,r,l,n,s,d,t`).
- **Strictly Bijective (1-to-1) MCMC / Simulated Annealing Cipher Solver (`exp408`)**: Eliminating the many-to-one collapse trap of `Exp405`–`Exp406` by enforcing a strict mathematical 1-to-1 bijection across the top 18 glyphs (swap-only SA maximizing target char-bigram log-likelihood + dict4 hits on Odd folios -> evaluated blind on Even folios): on the **secret 1-to-1 encrypted *Macer* Latin positive control**, the solver achieves **`100.00%` blind Even recovery (`874` unique Latin words, `18 / 18` EXACT key letters!)**. Under the exact same solver, MS 408 hits only **`8.81%` Latin (`53` types, `LL = -2.4879` vs control `-2.2981`)**, **`6.73%` Old Italian (`43` types)**, and **`0.00%` MHG German** — an airtight `100.0%` vs `8.8%` falsification of monoalphabetic 1-to-1 substitution!
- **5-Language Paleographic Fingerprint Showdown (`exp409`)**: Comparing `Exp396`/`Exp404`'s visual bijection across 5 real languages (`5,000x` permutation tests on both Word-Position and Strict Word-Interior Bigrams): under the 15-glyph Cappelli map, **ALL FOUR European languages** pass both axes (`15c Cappelli MHG German MeanZ = +2.69`, `Old Occitan +2.31`, `Latin +2.18`, `Old Italian +2.05`; all `Pos p <= 0.0148` & `IntBg p <= 0.0336`). Under the pure 13-letter raw alphabet (zero Cappelli `9/4`), all 4 European languages (`Raw MHG German MeanZ = +2.18` down to `Raw Old Italian +0.86`) decisively beat **Mandarin Pinyin (`MeanZ = +0.10`, interior bigram `r = -0.1284, p = 0.8774`)** (caveat: MHG/Occitan are smaller corpora than Latin/Italian; the European vs. Non-European orthographic split is the robust signal; `0` historical plaintext words claimed).

![Figure 122 — Transposition/Anagram, Strictly Bijective 1:1 MCMC Solver & 5-Language Fingerprint](../figures/fig122_exp407_409_transposition_bijective_mcmc_and_5lang_fingerprint.svg)


---

## 121. 410-Experiment Milestone: Polyalphabetic/Alberti IoC, 15c Homophonic Clustering & `7/7` Classical Cipher Elimination (`exp410`–`exp412`, `Fig. 123`)

- **Polyalphabetic (Vigenère / 1467 Alberti Disk) & Position-Dependent 3-Alphabet Cipher Test (`exp410`)**:
  - *Part A — Friedman Index of Coincidence (`IoC`) Periodic Scan (`p = 1..20`)*: Period-5 Vigenère *Macer* (`1.542x` spike at `p* = 15`) and Period-7 Alberti *Macer* (`1.672x` spike at `p* = 7`) show unmistakable periodic peaks, whereas MS 408 is completely flat (**`1.002x`**, base `IoC = 0.0789`, matching raw *Macer* `1.002x`).
  - *Part B — Position-Dependent 3-Alphabet Bijective SA (`Init / Medial / Final`)*: Cracks a 3-key position-dependent *Macer* Latin cipher at **`46.83%`** blind Even recovery (`LL = -2.4463`), whereas MS 408 hits only **`7.82%`** — falsifying polyalphabetic, Alberti-disk, and position-dependent substitution ciphers.
- **15th-Century Homophonic (1-to-Many) Diplomatic Cipher Test (`exp411`)**:
  - *Entropy Signature*: True 28-symbol homophony RAISES both unigram and conditional bigram entropy (`H1 = 4.711b, H2|1 = 3.793b` vs Raw *Macer* Latin `4.072 / 3.290b`), whereas MS 408 drops sharply in the **opposite** direction (**`H1 = 3.853b, H2|1 = 2.150b`**).
  - *Unsupervised Context-Vector Homophone Merge + Bijective SA*: Automatically clustering 28 cipher symbols back into 18 by left+right character context profiles and running strictly bijective SA cracks 28-symbol Homophonic *Macer* Latin at **`100.00%` blind accuracy (`874` unique Latin words!)**, whereas the exact same pipeline on MS 408 (`22 -> 18` merged) hits only **`11.20%` (`31` unique types)** -> **`HOMOPHONIC_CIPHER_FALSIFIED`**.
- **410-Experiment Grand Cipher-Elimination Scorecard (`exp412`)**: Across `Exp401`–`Exp411`, **`7 / 7`** classical character/word cipher & shorthand families (**Direct Cappelli `92.1% vs 0.77%`, Multi-Char Ligatures `100% vs 4.02%`, Vowel-Elided Abjad `100% vs 18.51%`, Reversal/Transposition `100% vs 1.35%`, Bijective 1:1 Monoalphabetic `100% vs 8.81%`, Polyalphabetic/Alberti `46.8% vs 7.82%`, 15c Homophonic `100% vs 11.20%`**) are falsified with high-accuracy positive controls. Only **Class #8 — 15c European-Orthography Table-Bound 5-Dial Structured Pharmacopoeia Code** survives (`d5D = 1.145, 205/206 = 99.5%` prose folios blind LOFO, European paleography `MeanZ = +2.05..+2.69`; `0` historical plaintext words claimed).

![Figure 123 — 410-Exp Milestone: Polyalphabetic, Homophonic & 7/7 Classical Cipher Elimination](../figures/fig123_exp410_412_410exp_milestone_polyalphabetic_homophonic_and_scorecard.svg)


---

## 122. 125-Figure Milestone — Full Routes A & B: Stego/Grille/Book-Cipher Elimination, Q20-Apicius Flow, Currier A→B Conversion Table & Top-10 Rosetta Folios (`exp413`–`exp418`, `Fig. 124`–`Fig. 125`)

- **Route A1 — Steganographic Null-Char Stripping (`exp413`)**: Injecting 40% random dummy letters into encrypted *Macer* Latin and stripping them recovers **`100.00%` (`874` words)** under strictly bijective SA, whereas systematically stripping 9 candidate EVA null subsets (`o, e, y, h, oy, qo, ch, ey, oey`) from MS 408 peaks at only **`14.30%` (`37` types, `strip_ey`)** -> **`NULL_CHAR_STEGANOGRAPHY_FALSIFIED`**.
- **Route A2 — Cardan Grille / Acrostic / Telestic / Periodic Extraction (`exp414`)**: Extracting a continuous *Macer* Latin stream hits **`71.03%`** sliding 4–6-char Latin coverage (vs `5.16%` shuffled null, `p = 0.0099`), whereas all 6 MS 408 steganographic channels (`w[0] 1.30%`, `w[1] 5.10%`, `w[-1] 1.95%`, `w[-2] 3.30%`, `Every2nd 6.88%`, `Every3rd 5.00%`) fail by `10x–50x` -> **`CARDAN_GRILLE_ACROSTIC_FALSIFIED`** (bringing total eliminated classical & stego cipher families to **`9 / 9`**!).
- **Route A3 — 15c Book Cipher / Coordinate-Index Diagnostic (`exp415`)**: A 15c wrapped-Latin book cipher (`d5D = 2.171`, `H2|1 = 2.722b`, `RF cut = 24.4%`, `I1 = 76.4%`) beats raw prose (`4.37–5.26`) yet trails `Exp391`'s Table-Bound 5-Col Pharmacopoeia Code (`d5D = 1.145, H2|1 = 2.150b`) by `1.9x`.
- **Route B1 — Q20 3-Zone Recipe Dynamics vs. *Apicius* Latin (`exp416`)**: MS 408 Q20 (`110` paragraphs) exhibits strong forward Start→Mid→End directional flow (**`1.706x`**) mirroring authentic *Apicius* Latin recipes (**`2.378x`**) vs symmetric shuffled Q20 (`0.971x`), with 3×3 transition matrix correlation `r = +0.6167` (`p = 0.0769`).
- **Route B2 — Currier A → B Deterministic 5-Dial Suffix Conversion Table (`exp417`)**: Predicting blind Even Currier-B suffixes purely from each shared root's dominant Odd Currier-A suffix jumps accuracy from `18.24%` marginal to **`40.12%` Top-1 (`2.20x`)** and **`66.39%` Top-3**, saving **`+1.0168 bits/token`** across Even-B folios (**`Wilcoxon p = 2.274e-13`**) — proving Currier A and B are deterministically table-linked registers of ONE 5-dial system.
- **Route B3 — Codex-Wide Top-10 Highest-Leverage Rosetta Candidate Folios (`exp418`)**: Ranking all folios on 4 objective leverage axes (same-page Label-Prose 5-dial Jaccard, within-folio rare-word self-repetition, blind LOFO slot `r`, external anchor presence) pinpoints **`#1 f49v`, `#2 f75v`, `#3 f67r2`, `#4 f66r`, `#5 f99v`, `#6 f15v`, `#7 f67r1`, `#8 f99r`, `#9 f18r`, `#10 f68v3`** as top priority targets for external archival/botanical crib matching (`0` historical plaintext words claimed).

![Figure 124 — Route A: Null-Char Stego, Cardan Grille / Acrostic & 15c Book Cipher](../figures/fig124_exp413_415_routeA_null_stego_cardan_grille_and_book_cipher.svg)

![Figure 125 — Route B: Q20 vs Apicius 3-Zone Flow, Currier A->B Conversion Table & Top-10 Rosetta Folios](../figures/fig125_exp416_418_routeB_q20_apicius_ab_conversion_and_top10_rosetta.svg)


---

## 123. 420-Experiment Milestone — Top-5 Rosetta Bridges, `f49v`/`f66r`/`f76r` Margin-Key Audit & Pharma `Lf -> Q20` Recipe Trace (`exp419`–`exp421`, `Fig. 126`)

- **Top-5 Rosetta Folios Label-to-Prose Bridge Anatomy (`exp419`)**: Across `#1 f49v`, `#2 f75v`, `#3 f67r2`, `#4 f66r`, and `#5 f99v`, same-page 5-dial label-to-prose overlap consistently exceeds the `1,000x` cross-folio null (`f49v 55.6% vs 37.5%`, `f75v 48.4% vs 21.4% p = 0.080`, `f66r 35.5% vs 20.4% p = 0.101`, `f99v 25.0% vs 13.5% p = 0.097`), yet **no single folio passes `p < 0.05` alone**, and exact shared anchors are dominated by high-frequency structural words (`daiin, qokal, dar, chor, o, r, s, d`).
- **Famous Margin-Key Columns Row-by-Row Audit (`exp420`)**: Testing whether the vertical left-margin character columns on `f49v` (`20` short keys), `f66r` (`30` short keys), and `f76r` (`9` short keys) act as row-by-row acrostic line keys yields strictly **NULL** results across all three pages (`f49v 1/20, p = 0.6467`; `f66r 1/32, p = 0.9852`; `f76r 2/9, p = 0.4473`) and null alphabet-diversity enrichment (`p = 0.207–0.671`).
- **Pharma Plant-Part (`Lf`) vs. Jar (`Lc`) Labels Traced Into Quire-20 Recipes (`exp421`)**: Across all Pharma folios (`f88r`–`f102v`), **`39.3%` (`48 / 122`) of plant-part labels (`Lf`)** reappear verbatim inside Quire-20 starred recipes (`f103r`–`f116r`), compared to **`0.0%` (`0 / 14`) of pharmaceutical jar labels (`Lc`)** (**`OR = inf, Fisher p = 2.164e-03`**). Moreover, across `703` Q20 occurrences, `Lf`-matched plant labels cluster significantly in the **mid-to-late** body of Q20 recipe paragraphs (**`mean pos = 0.5489` vs background `0.4966`, `Mann-Whitney p = 6.111e-06`**; top `f99r/f99v -> Q20` anchors: `y (74x), ain (56x), otal (52x), dar (43x), okar (41x), r (40x)`; `0` historical plaintext words claimed).

![Figure 126 — 420-Exp Milestone: Rosetta Bridges, Margin Keys & Pharma Lf->Q20 Trace](../figures/fig126_exp419_421_420exp_milestone_rosetta_bridges_margin_keys_and_pharma_q20.svg)


---

## 124. Pharma `Lf` Syntactic Slot, Herbal–Pharma–Q20 3-Section Triangle & Jar `Lc` vs. Plant `Lf` Anatomy (`exp422`–`exp424`, `Fig. 127`)

- **Q20 Syntactic Context Around the `48` Pharma Plant-Part (`Lf`) Words (`exp422`)**: Within Quire-20 recipes (`f103r`–`f116r`), the left-neighbor 5-dial enrichment profile around `Lf` plant-part words replicates blind from Odd to Even folios (**`Spearman r = +0.5251, p = 1.008e-03`**). `Lf` words sit in a dedicated **`-ar -> [Lf] -> V:a`** nominal/ingredient slot, attracting left `-ar` (`OR = 1.893, p = 5.20e-6`) and right `V:a` (`OR = 1.785, p = 1.51e-10`) while sharply repelling left `-ey` (`OR = 0.497, p = 3.90e-7`), left `-edy` (`OR = 0.517, p = 4.74e-7`), and right `P:qo` (**`OR = 0.321, p = 5.464e-16`**).
- **Codex-Wide 3-Section Materia Medica Triangle: Herbal ↔ Pharma `Lf` ↔ Q20 (`exp423`)**: Among all `122` unique Pharma plant-part labels (`Lf`), **`79.2%` (`38 / 48`)** of those appearing in Q20 recipes ALSO appear in Herbal plant pages (`f1r`–`f57r`, `f65r`–`f66v`), compared to only **`13.5%` (`10 / 74`)** of non-Q20 `Lf` labels (**`OR = 24.32, Fisher p = 2.061e-13`**; core triangle hubs: `y, chor, dar, okaiin, chy`; top Herbal triangle folios: `f27r 19.4%`, `f33v 18.4%`, `f40r 17.7%`, `f15v 17.4%`, `f6v 16.4%`).
- **Pharma Jar (`Lc`) vs. Plant-Part (`Lf`) Structural Anatomy (`exp424`)**: Across the entire MS 408 codex, Pharma jar labels (`Lc`) are **`92.9%` (`13 / 14`) global hapax legomena** vs `41.0%` for `Lf` (**`OR = 18.72, Fisher p = 2.756e-04`**), appear in ANY prose at only **`7.1%` (`1 / 14`)** vs **`56.6%` (`69 / 122`, `p = 4.005e-04`)**, and are significantly longer (**`7.21` vs `5.37` chars, `Mann-Whitney p = 2.240e-05`**) — confirming `Lc` jars are unique compound/vessel titles while `Lf` plant parts are reusable materia medica ingredients (`0` historical plaintext words claimed).

![Figure 127 — Pharma Lf Syntactic Slot, 3-Section Triangle & Jar Lc vs Plant Lf](../figures/fig127_exp422_424_pharma_lf_slot_3section_triangle_and_lc_jars.svg)


---

## 125. Frequency-Controlled Rare/Medium Triangle, Pharma Shelf vs. Herbal Visuals & Q20 Two-Channel `PROC`/`MAT` Grammar (`exp425`–`exp427`, `Fig. 128`)

- **Brutal Frequency Control & Localization of the `38` Triangle Words (`exp425`)**: Restricting strictly to rare/medium words (`global_cnt <= 30`) proves `Exp423`'s 3-section Herbal↔Pharma↔Q20 triangle is NOT a Zipfian high-frequency artifact: **`61.5%` (`16 / 26`)** of rare/medium Q20-entering `Lf` words ALSO appear in Herbal vs **`13.5%` (`10 / 74`)** of non-Q20 `Lf` words (**`OR = 10.24, Fisher p = 5.984e-06`**). Frequency-matched Herbal burstiness (`1.304` vs background `1.336, p = 0.456`) shows they behave like normal reusable herbal ingredients (top localized `df <= 25` candidates: `okar [f33v 4x]`, `olky [f39v 2x]`, `otar [f48v 4x]`, `char [f1v 2x]`, `otol [f5v 2x]`).
- **Pharma Vertical Shelf Tier (`Top` vs. `Bottom` Rows) ↔ Scribe-1 Herbal-A Objective Beinecke Visuals (`exp426`)**: Within `87` Scribe-1 Currier-A Herbal folios (strictly controlling scribe & dialect), Herbal folios enriched in Top-shelf vs. Bottom-shelf Pharma `Lf` labels correlate positively with objective Yale Beinecke PDF **`root_to_canopy_ratio`** (**`Spearman r = +0.2308, p = 0.0315`**; `vertical_paint_centroid r = +0.1922, p = 0.0744`).
- **Q20 Recipe Two-Channel Structural Decomposition (`exp427`)**: Partitioning Q20 tokens into `PROC` (`P:qo / S:edy / S:ey`, `37.14%`), `MAT` (`Lf / S:ar / S:al`, `13.22%`), and `OTHER` (`49.64%`), the blind Odd→Even 3×3 transition matrix replicates at **`Spearman r = +1.0000` (exact 9/9 rank identity!)**. Within lines (`1,000x` shuffle), `PROC -> PROC` strongly self-clusters (`49.11%` vs `40.85%, p = 0.0010`) while `MAT -> PROC` repels (`29.26%` vs `34.12%, p = 0.0010`). Across paragraph quintiles (`Q1 -> Q5`), `PROC` drops monotonically (`38.98% -> 33.61%`) while `MAT` rises to `14.04% -> 14.44%` in `Q4–Q5` (`0` historical plaintext words claimed).

![Figure 128 — Freq-Controlled Triangle, Pharma Shelves vs Visuals & Q20 2-Channel PROC/MAT](../figures/fig128_exp425_427_freq_triangle_pharma_shelves_and_q20_2channel.svg)


---

## 126. 430-Experiment Milestone — Individual `Lf` Visual Granularity Limit, Q20 Directed Micro-Syntax & Pharma Q20 Co-Occurrence (`exp428`–`exp430`, `Fig. 129`)

- **Individual Triangle `Lf` Words vs. 16D Scribe-1 Herbal-A Objective Beinecke Visuals (`exp428`)**: Testing `22` individual Herbal↔Pharma↔Q20 `Lf` words (`>= 4` folios) against `10` core botanical visual descriptors across `87` Scribe-1 Currier-A Herbal folios (`220` pairs) yields **`0 / 220` BH-FDR < 0.05** (`13 / 220` raw `p < 0.05`, omnibus `2,000x` permutation `mean|z| p = 0.0620`) and **null blind Odd→Even replication** (`200` pairs: **`Spearman r = +0.0957, p = 0.1777`**) — establishing an honest granularity limit that blocks single-word botanical glosses.
- **Q20 `PROC` Sub-Channel Phase Staging & Directed Micro-Syntax (`exp429`)**: Decomposing Q20's `PROC` channel into `PROC_QO` (`P:qo`), `PROC_EDY` (`S:edy` non-`qo`), `PROC_EY` (`S:ey` non-`qo`), and `MAT` (`Lf / S:ar / S:al`) across `285` Q20 paragraphs (`L >= 10`) uncovers a sharp phase split (**`Kruskal-Wallis H = 27.30, p = 5.097e-06`**): `PROC_QO` (`mean pos = 0.4716`, `Q1 18.4% -> Q5 13.4%`) and `PROC_EDY` (`0.4752`, `Q1 12.5% -> Q5 10.0%`) peak early, whereas `MAT` (`0.5093`) and **`PROC_EY` (`0.5206`, `Q1 8.1% -> Q4 10.6%`)** peak late (**`EDY vs EY Mann-Whitney p = 2.145e-04`**). Blind Odd→Even `4×4` transitions replicate at **`Spearman r = +0.9118 (p = 8.819e-07)`**, and within-line `1,000x` shuffles reveal a rigid directed clause template **`MAT -> S:edy -> P:qo`** (`EDY->QO 440 vs QO->EDY 206, 2.14x, p = 0.0010`; `EY->QO 281 vs QO->EY 151, 1.86x, p = 0.0010`; `MAT->EDY 158 vs EDY->MAT 100, 1.58x, p = 0.0010`).
- **Pharma Same-Folio / Same-Shelf `Lf` Co-Occurrence on Herbal & Q20 (`exp430`)**: `Lf` pairs sharing the same Pharma folio (`f88r`–`f102v`) co-occur weakly inside the **same Q20 recipe paragraphs** (**`Jaccard = 0.0208` vs different-folio `0.0150`, `1.388x, 1,000x perm p = 0.0330`**), while co-occurrence on Scribe-1 Herbal-A folios (`1.289x, p = 0.1419`) and finer same-shelf row permutations (`p = 0.646–0.697`) are non-significant (`0` historical plaintext words claimed).

![Figure 129 — 430-Exp Milestone: Lf Visual Null, Q20 Directed Micro-Syntax & Pharma Co-Occurrence](../figures/fig129_exp428_430_lf_visual_null_q20_microsyntax_and_pharma_coocc.svg)


---

## 127. 130-Figure Milestone — Post-`P:qo` Chain, Q20 = Balneo Shared Micro-Syntax & Apicius Latin Word-Order Collision (`exp431`–`exp433`, `Fig. 130`)

- **Dissecting Q20's `OTHER` Channel & What Immediately Follows `P:qo` (`exp431`)**: `P:qo` strongly avoids line-final position (**`6.44%` vs baseline `10.00%`, `OR = 0.574, Fisher p = 1.246e-08`**), confirming it is a forward-chaining medial marker. Immediately after `P:qo`, Q20 selects **another `P:qo` (`22.51%` vs `17.57%, OR = 1.464, p = 1.64e-08`)** or **`OTH_BENCH_Y` (`ch/sh-...-y`, `4.77%` vs `3.58%, OR = 1.451, p = 5.70e-03`)**, while repelling `-aiin/-ain` (`OR = 0.803, p = 9.41e-03`) and `OTH_REST` (`OR = 0.761, p = 2.21e-05`; top right-neighbors: `qokchedy 1.89x, qoteedy 1.77x, chckhy 1.70x, otal 1.70x`).
- **Currier-B Cross-Section Micro-Syntax Universality (`exp432`)**: Comparing `Q20_Recipes` (Scribe 3), `Balneo` (`f75r`–`f84v`, Scribe 2), and `Herbal_B` proves **Q20 and Balneo share the exact same 4×4 directed micro-syntax (`Spearman r = +0.9265, p = 2.56e-07`)**! All three directional arrows replicate independently in Balneo (`EDY->QO 1.56x, p = 0.0010`; `EY->QO 1.86x, p = 0.0010`; `MAT->EDY 1.34x, p = 0.0100`), whereas `Herbal_B` shares only `EDY->QO` (`1.62x, p = 0.0130`; overall `r = +0.397, p = 0.128`) — proving a cross-scribe procedural grammar rather than one scribe's personal quirk.
- **Collision Against Authentic Latin *Apicius* Recipe Word Order (`exp433`)**: Authentic *Apicius* Latin recipes exhibit classic SOV signatures (`NOUN->VERB 1.73x`, `VERB->PREP 2.81x`). Our pre-registered naive SOV mapping (`MAT = NOUN`, `S:edy = VERB`, `P:qo = PREP`) **fails (`Spearman r = +0.1000, p = 0.7125`)**. Instead, the best of all `24` bijections (`r = +0.5529, cell p = 0.0263, 24-perm p = 0.080`) maps **`P:qo` onto the self-looping `NOUN/OBJECT` class** and **`S:edy` onto `PREP/LINK`** — a testable structural hypothesis (`0` historical plaintext words claimed).

![Figure 130 — 130-Fig Milestone: Post-P:qo Chain, Q20=Balneo Shared Micro-Syntax & Apicius Latin Test](../figures/fig130_exp431_433_post_qo_currierb_universality_and_apicius_order.svg)


---

## 128. `MAT` = `#1` Content Channel, Balneo-vs-Q20 Topic Sensitivity & Period-2 `[S:edy][P:qo]` Cadence vs. Latin (`exp434`–`exp436`, `Fig. 131`)

- **Open-Class Content vs. Closed-Class Operator Audit (`exp434`)**: Sample-size-matched (`N = 500`, `200x` bootstrap) across Currier B definitively resolves `Exp433`'s role question: **`MAT` (`Lf / -ar / -al`) is #1 most open (`TTR@500 = 0.372, H = 6.60b, Folio MI = 3.700b, IDF = 3.20b`; `MAT > PROC_QO p = 4.44e-67`)**, followed by `PROC_EY` (`0.281`), `PROC_QO` (`0.276`), and **`PROC_EDY` (`0.222, H = 5.28b, IDF = 1.77b` — most closed/formulaic; `PROC_QO > PROC_EDY p = 2.05e-66`)**. Compared to authentic Latin *Apicius*, `PROC_EDY` (`0.222`) matches formulaic recipe verbs (`0.222`), while NONE of MS 408's four channels is as closed as bare Latin prepositions (`0.044`).
- **Balneo (Water/Baths) vs. Q20 (Recipes) Topic Sensitivity Showdown (`exp435`)**: Controlling at `N = 400` tokens per section, **`MAT` shifts `2.3x` more across topics than `PROC_EDY` (`JSD@400 = 0.5973b` vs `0.2631b, p = 4.83e-67`)** and achieves **`100.0%` (`AUROC = 1.0000, p = 2.30e-08`)** blind Leave-One-Folio-Out separation of Balneo vs Q20, confirming `MAT` is the primary topic-bearing content channel (`PROC_EY 0.320b / 86.0%`, `PROC_QO 0.318b / 86.0%`, `PROC_EDY 0.263b / 83.7%`).
- **Line-Level Rhythm & Autocorrelation vs. Authentic Latin *Apicius* (`exp436`)**: Both Q20 and Balneo lock into a **period-2 alternating `[S:edy] [P:qo] [S:edy] [P:qo]` cadence** (`Q20 S:edy lag-2 = 1.442x, p = 0.0010` while `lag-1` is null `p = 0.645`; `Q20 P:qo lag-2 = 1.474x, p = 0.0010`; `Balneo S:edy` strictly rhythmic `CV = 0.622 vs null 0.690, p = 0.0010`, `lag-2 = 1.247x, p = 0.0020`; `Balneo P:qo lag-2 = 1.224x, p = 0.0010`). Authentic Latin recipes (*Apicius*) show **ZERO** period-2 oscillation (`NOUN 0.988x p = 0.664`, `VERB 0.950x p = 0.764`, `PREP 1.022x p = 0.060`; `0` historical plaintext words claimed).

![Figure 131 — MAT Content Class Confirmation & Period-2 [S:edy][P:qo] Cadence vs Latin](../figures/fig131_exp434_436_mat_content_topic_and_period2_cadence.svg)


---

## 129. Free `[S:edy][P:qo]` Slots, Split-Word Hypothesis Falsified & Codex-Wide Period-2 Rhythm Map (`exp437`–`exp439`, `Fig. 132`)

- **Inside `[S:edy] -> [P:qo]` Pairs: Free Combinatorial Slots vs. Fixed Idioms (`exp437`)**: Across `n = 911` adjacent `[S:edy] -> [P:qo]` pairs (`Balneo + Q20`), exact word-level excess MI is tiny (`+0.0737b, p = 0.013`), `Prefix(EDY) × Suffix(QO)` is null (`chi2 = 20.04, p = 0.129`), and **blind Odd→Even pair PMI replication is completely null (`r = -0.1078, p = 0.642`)** — proving `[S:edy]` and `[P:qo]` are two independent, freely combining grammatical slots rather than fixed memorized idioms.
- **Direct Falsification of the Split-Word Hypothesis (`exp438`)**: Testing whether `[S:edy] [P:qo]` could be a single word split by a space fails on all three diagnostics: (1) inline `S:edy -> P:qo` (`40.93%`) drops in half across line wraps (`21.36%, p = 5.10e-05`); (2) narrow/uncertain comma spaces (`,`) in `ZL3b-n` are **8× RARER** inside `[S:edy] [P:qo]` (**`1.09%` (`10/917`) vs background `8.49%`, `OR = 0.119, Fisher p = 3.35e-22`**); and (3) joint length anti-correlation is null (`r = +0.0448, p = 0.177`; mean lengths `5.90 + 6.23`). `[S:edy]` and `[P:qo]` are unmistakably two separate words separated by an extra-clear space.
- **Codex-Wide Period-2 Alternating Rhythm Scan Across All 6 Sections (`exp439`)**: ALL three Currier-B sections (`Q20_Recipes_B P_qo L2 = 1.474x p = 0.0010`, `Balneo_B 1.224x p = 0.0010`, `Herbal_B 1.434x p = 0.0360`) plus `Pharma_Prose_A` (`S_y 1.344x p = 0.0010`) exhibit period-2 alternating rhythm, whereas **Herbal-A (`n = 782` lines) is completely NULL across all three markers (`P_qo p = 0.725`, `P_ch/sh p = 0.089`, `S_y p = 0.287`)** (`0` historical plaintext words claimed).

![Figure 132 — Free Slots, Split-Word Falsified & Currier-B vs Herbal-A Period-2 Rhythm](../figures/fig132_exp437_439_free_slots_split_word_falsified_and_codex_rhythm.svg)


---

## 130. 440-Experiment Milestone — Unsupervised Period-2 vs. 5 Real Corpora, Herbal-A Entry-Header Anatomy & Blind 5-Channel Predictor (`exp440`–`exp442`, `Fig. 133`)

- **Corpus-Agnostic Blind Odd→Even Period-2 Cadence Showdown (`exp440`)**: Using an unsupervised skew-symmetric top-40 word partition trained strictly on Odd lines and tested blind on Even lines, the `2-Column Formula Table` positive control wins `#1` (`Osc = 3.882, L2 = 1.282, p = 0.0070`), while all authentic Latin & Italian prose/verse corpora (`Apicius p = 0.716`, `Macer Hexameter p = 0.691`, `Celsus p = 0.132`, `Old Italian p = 0.999`) test strictly NULL. At the raw top-40 word level, `MS408_Herbal_A` (`L2 = 1.892, p = 0.0140`) and `Chinese_Bencao` (`L2 = 1.510, p = 0.0380`) show word-level oscillation, whereas Currier-B's period-2 beat (`Exp436, p = 0.0010`) lives at the morphological slot level (`S:edy`/`P:qo`).
- **Herbal-A Line-Internal Structure: Entry-Header & Formulaic-Closer Anatomy (`exp441`)**: Across `n = 957` Herbal-A lines (`L >= 5`), the 18-feature `Start (w0) vs End (w_last)` profile replicates blind from Odd to Even folios at **`Spearman r = +0.9200 (p = 6.562e-08)`**. Crucially, Herbal-A `w0` line-openers are **massively more folio-specific (`IDF = 4.24b` vs medial `3.29b, MW p = 7.38e-35`)** and enriched in `S:or` (`9.01x, p = 1.0e-26`) and `S:ol` (`4.29x, p = 5.1e-13`), while `w_last` closers are more closed (`TTR = 0.602`) and enriched in `V:a` (`28.42% vs 8.05%, p = 6.3e-32`) and `S:m` (`11x, p = 1.0e-11`) — matching a structured plant-attribute card layout.
- **Blind Even-Folio 5-Channel Sequence Predictor (`exp442`)**: Trained strictly on Odd folios of `Q20 + Balneo` and evaluated blind on `21` Even folios (`5` channels: `PROC_QO, PROC_EDY, PROC_EY, MAT, OTHER`), every nested layer delivers significant out-of-sample cross-entropy gain: `M1 (Markov-1) > M0` (`+0.0557 b/tok, 21/21 folios, p = 4.77e-07`), `M2 (Period-2 Markov-2) > M1` (`+0.0038 b/tok, 14/21, p = 0.0323`), and `M3 (+Line-Zone) > M2` (`+0.0063 b/tok, 18/21, p = 6.53e-05`; `Top-1 = 48.29%`, `Top-2 = 67.27%`; `0` historical plaintext words claimed).

![Figure 133 — 440-Exp Milestone: Period-2 vs Real Corpora, Herbal-A Headers & Blind Predictor](../figures/fig133_exp440_442_440exp_milestone_period2_corpora_herbalA_and_predictor.svg)


---

## 131. Herbal-A `w0` Visuals, `P0_w0` Title Echo & Vertical Prefix Rotation (`exp443`–`exp445`, `Fig. 134`)

- **Herbal-A `w0` Headers vs. Pharma `Lf` Labels & 16D Objective Beinecke Visuals (`exp443`)**: Herbal-A line-opening `w0` words strongly **avoid** Pharma `Lf` plant-part labels (`4.81%` vs medial `10.56%, OR = 0.428, Fisher p = 2.50e-10`), localizing Pharma `Lf` ingredients strictly to the medial body. Across `8` `w0`-only 5-dial features × `8` core Beinecke visual traits (`64` pairs, `n = 87` Scribe-1 Herbal-A folios), **`1 / 64` survives BH-FDR < 0.05**: **`w0 S:ol × green_foliage_pct` (`Spearman r = -0.3694, p = 0.00043, BH-q = 0.0275`)**.
- **Herbal-A Paragraph-Opening `P0_w0` Titles vs. Body `w0` Headers & Same-Folio Echo (`exp444`)**: Paragraph-opening `P0_w0` words are **`45.98%` global hapaxes** vs `17.35%` for `Body_w0` (**`OR = 4.05, p = 6.44e-15`**), longer (`6.09` vs `5.06` chars, `p = 8.29e-12`), higher IDF (`5.527b` vs `3.882b`), and **`40.23%` tall `p/f` gallows** vs `0.43%` (**`OR = 155.48, p = 4.94e-57`**). Crucially, despite being `46%` global hapaxes, **`P0_w0` echoes (`Lev <= 1`) inside the rest of the SAME plant folio at `32.76%` vs cross-folio null `26.41%` (`1.24x, 1,000x perm p = 0.0070`)**.
- **Same-Folio `w0` Header Cohesion & Vertical Prefix Anti-Repetition (`exp445`)**: Across Herbal-A plant folios (`>= 4` lines), `w0` headers on the same page share `Lev <= 1` similarity **`1.35x` above cross-folio null (`3.028%` vs `2.244%, p = 0.0010`)**, yet **consecutive adjacent lines actively avoid repeating the same prefix (`5.46%` vs within-folio shuffled null `11.84%` — `2.17x` anti-repetition)**, matching a non-repeating vertical item-field card (`0` historical plaintext words claimed).

![Figure 134 — Herbal-A w0 Visuals, P0_w0 Title Echo & Vertical Prefix Rotation](../figures/fig134_exp443_445_herbalA_w0_visual_p0_echo_and_prefix_rotation.svg)


---

## 132. 135-Figure Milestone — Bulletproof `w0 S:ol` vs. Green Foliage, `P0` Collapse & `3.93×` Vertical Prefix Anti-Repetition (`exp446`–`exp448`, `Fig. 135`)

- **Strict Confound Control & Split-Half Replication of `w0 S:ol × green_foliage_pct` (`exp446`)**: Across `87` Scribe-1 Currier-A Herbal folios, the negative correlation between line-opening `w0 S:ol` rate and objective Yale Beinecke PDF `green_foliage_pct` (`r = -0.3694, p = 0.00043`) survives folio-order control (`r = -0.3687, p = 0.00044`), survives **simultaneous control for folio-order + line-count + total illustration area (`partial r = -0.2925, p = 0.00597`)**, and **replicates independently in BOTH Odd folios (`r = -0.3875, p = 0.0085`) and Even folios (`r = -0.3510, p = 0.0226`)**, while Medial `S:ol` is completely NULL (`r = -0.1071, p = 0.323`) — isolating a genuine header-specific visual-text link.
- **Gallows-Stripped Herbal-A `P0_w0` Title Roots (`exp447`)**: Replacing/stripping tall `p/f` gallows collapses **`35.42%` (`17 / 48`)** of `p/f` `P0_w0` global hapaxes onto attested non-initial words (`>= 2x`, e.g. `pshy -> shy`, `fshor -> shor`, `pchaiin -> chaiin`), and collapsed forms echo inside the **same plant folio** (`21.95%` vs null `16.06%, 1.367x, p = 0.0360`), while `0` appear in Pharma `Lf`.
- **Herbal-A Vertical Prefix Anti-Repetition & Off-Diagonal Transition Order (`exp448`)**: Strictly on Herbal-A body lines (excluding `P0`), consecutive lines repeat the same opening prefix only **`3.23%`** of the time vs within-folio shuffled null **`12.71%` (`3.93x` anti-repetition, `p = 0.0010`)**, led by **`P:ch` (`0.00%` vs `10.27%, p = 0.0050`)**, **`P:o` (`1.96%` vs `16.13%, p = 0.0010`)**, and **`P:qo` (`2.22%` vs `15.82%, p = 0.0010`)**. Moreover, the blind Odd→Even off-diagonal `30`-cell vertical transition matrix replicates at **`Spearman r = +0.9278 (p = 1.66e-13)`** (`0` historical plaintext words claimed).

![Figure 135 — 135-Fig Milestone: w0 S:ol vs Green Foliage, P0 Collapse & 3.93x Vertical Anti-Repetition](../figures/fig135_exp446_448_135fig_milestone_w0_green_p0_collapse_and_antirepeat.svg)


---

## 133. 450-Experiment Milestone — Vertical Anti-Repetition vs. 5 Real Languages, Scribe 1 & 2 vs. Scribe 3 Split & High-`w0 S:ol` Plants (`exp449`–`exp451`, `Fig. 136`)

- **Vertical Line-Start Anti-Repetition: MS 408 vs. 5 Authentic Languages (`exp449`)**: Wrapping 5 authentic historical corpora (`Latin Celsus`, `Latin Apicius`, `Latin Macer Hexameter`, `Old Italian`, `Chinese Bencao`) into identical 10-line folio geometry yields **`0 / 5` anti-repetition (`1.00x–2.04x`, all `p > 0.51`)**, in stark contrast to MS 408 Herbal-A (`6.24%` vs `16.56%, 0.38x, p = 0.0010`; top-5 chars `0.41x, p = 0.0010`). No wrapped natural-language prose or verse avoids repeating the previous line's opening letter.
- **450-Experiment Milestone: Codex-Wide Scan by Scribe & Section (`exp450`)**: Scanning all 5 Davis scribes and 6 sections reveals a **cross-scribe, cross-dialect protocol**: BOTH **Scribe 1 (`Herbal-A`, Currier A: `3.50%` vs `14.37%, 0.24x, p = 0.0010`)** AND **Scribe 2 (`Balneo`, Currier B: `4.89%` vs `17.22%, 0.28x, p = 0.0010`)** plus `Pharma_Prose_A (0.37x, p = 0.027)` strictly obey vertical prefix anti-repetition, whereas **Scribe 3 (`Q20_Recipes_B: 0.92x, p = 0.233`)** and **Scribe 5 (`0.99x, p = 0.482`)** do NOT! Combined with `Exp432`, **Balneo (Scribe 2)** uniquely bridges BOTH Q20's horizontal micro-syntax (`r = +0.927`) AND Herbal-A's vertical line-start anti-repetition (`0.28x`).
- **Anatomical & Lexical Dissection of High-`w0 S:ol` Herbal-A Plants (`exp451`)**: Driven by `shol (10x), chol (9x), otchol (7x), qotol (7x), qokol (5x), dchol (5x), ychol (5x)`, the Top-20 High-`w0 S:ol` Herbal-A folios vs `25` Zero-`w0 S:ol` folios show **`3x` less green foliage paint (`1.61%` vs `5.08%, Cohen's d = -1.02, MW p = 0.0003`)**, smaller total illustration area (`d = -1.11, p = 0.0021`), less mid-foliage paint (`d = -0.97, p = 0.0102`), and higher leaf-edge serration (`d = +0.67, p = 0.0259`; `0` historical plaintext words claimed).

![Figure 136 — 450-Exp Milestone: Vertical Anti-Repeat vs 5 Languages, Scribe Split & High-ol Plants](../figures/fig136_exp449_451_450exp_milestone_antirepeat_5lang_scribes_and_sol_plants.svg)


---

## 134. Left-Margin-Only Spatial Double Dissociation, Lag-2 vs. Lag-3 Rebound Cycles & Q20 Within-Paragraph Anti-Repetition (`exp452`–`exp454`, `Fig. 137`)

- **Spatial Double Dissociation: Left-Margin `w0` Prefix Only (`exp452`)**: Comparing vertical line-to-line repetition across 5 simultaneous positions proves the anti-repetition constraint is **100% localized to the Left-Margin `w0` Prefix**: in Herbal-A (Scribe 1), `Left_w0_Prefix = 3.23% vs 13.65% (0.24x, p = 0.0010)` while `Medial_wMid_Prefix (1.15x, p = 0.958)`, `Right_wLast_Prefix (1.04x, p = 0.687)`, `Left_w0_Suffix (0.98x, p = 0.422)`, and `Right_wLast_Suffix (0.88x, p = 0.109)` are all NULL. Balneo (Scribe 2) shows the exact same spatial lock: `Left_w0_Prefix = 5.28% vs 17.45% (0.30x, p = 0.0010)` vs all 4 controls NULL (`0.99x–1.31x`).
- **Vertical Memory Depth: Distinct 2-Line vs. 3-Line Rebound Cycles (`exp453`)**: Measuring left-margin prefix repetition across lags `k = 1..4` uncovers section-specific cyclic rebounds: **Balneo (Scribe 2)** suppresses `lag-1 (4.89% vs 17.15%, 0.28x, p = 0.0010)` and immediately **rebounds at `lag-2 (23.03% vs 17.19%, 1.34x, p = 0.0030)`** (a 2-line alternating `A -> B -> A` cycle), whereas **Herbal-A (Scribe 1)** suppresses `lag-1 (3.35% vs 14.23%, 0.23x, p = 0.0010)`, stays flat at `lag-2 (1.05x, p = 0.311)`, and **rebounds at `lag-3 (19.95% vs 14.33%, 1.39x, p = 0.0010)`** (a 3-line `A -> B -> C -> A` cycle, with `lag-4 = 1.22x, p = 0.049`).
- **Scribe 3 / Q20 Mystery Resolved — Within-Paragraph Anti-Repetition (`exp454`)**: Restricting Q20 Recipes strictly to **within starred recipe paragraphs** (`n = 115` paragraphs with `>= 3` body lines) reveals that **even Scribe 3 obeys vertical prefix anti-repetition (`10.29% vs 13.71%, 0.75x, p = 0.0270`)** (`Balneo` within-paragraph: `5.08% vs 15.72%, 0.32x, p = 0.0010`), whereas consecutive starred recipe openers (`P0_w0` of recipe `k` vs `k+1`) reset completely (`prefix 1.10x, p = 0.949`; `gallows 1.07x, p = 0.831`). Thus all 3 major scribes (`S1`, `S2`, and `S3` within-paragraph) obey left-margin vertical prefix anti-repetition (`0` historical plaintext words claimed).

![Figure 137 — Left-Margin-Only Spatial Lock, Lag-2 vs Lag-3 Rebound Cycles & Q20 Within-Paragraph Anti-Repeat](../figures/fig137_exp452_454_left_margin_only_rebound_cycles_and_q20_within_para.svg)


---

## 135. Balneo 1-Line Memory vs. Herbal-A Directed 2-Line Loop (`P:o -> P:qo -> P:ch -> P:o`) & `w0`-Interior Decoupling (`exp455`–`exp457`, `Fig. 138`)

- **Balneo (Scribe 2) `A -> B -> A` Dissection & Pure Lag-1-Avoidance Control (`exp455`)**: Against within-folio shuffle, Balneo's `A -> B -> A` alternation is `44.12%` vs `19.99% (2.21x, p = 0.0010)`, driven by `P:d <-> P:qo (n = 20, 1.87x, p = 0.0070)`, `P:ch <-> P:qo (n = 12, 6.46x, p = 0.0010)`, and `P:qo <-> P:sh (n = 8, 4.74x, p = 0.0010)`, and its Blind Odd→Even `20`-cell off-diagonal vertical transition matrix replicates at **`Spearman r = +0.8782 (p = 3.58e-7)`**. Crucially, however, a **Pure Lag-1-Avoidance Markov control** (forbidding only `A -> A`) ALREADY predicts `20.44%` lag-2 (vs observed `23.03%, p = 0.140`) and `45.32%` `A -> B -> A` (vs `44.12%, p = 0.564`), proving Scribe 2's 2-line bounce is the mathematical consequence of **1-line vertical avoidance** on a `P:qo`-dominant vocabulary.
- **Herbal-A (Scribe 1) Genuine 2-Line Memory & Directed Vertical Loop (`exp456`)**: In stark contrast to Balneo, a Pure Lag-1-Avoidance Markov model predicts Herbal-A's `lag-2` repeat rate should be **`25.58%`**, whereas observed Herbal-A `lag-2` is suppressed to **`14.99% (p = 0.0010)`** — proving **Scribe 1 enforces a genuine 2-line vertical memory** (pushing the rebound to `lag-3 = 19.95%`, led by `P:ch = 2.27x, p = 0.0070`). Even more remarkably, on an exact **folio top-to-bottom flip time-reversibility test**, Herbal-A exhibits significant **directed vertical pairwise asymmetry (`chi2 = 23.35` vs null `9.05, p = 0.0070`)**, whose top-3 directed edges form ONE coherent one-way cycle: **`P:o -> P:qo` (`52 vs 30`) -> `P:ch` (`22 vs 11`) -> `P:o` (`15 vs 3`)** (with 3-step `o -> qo -> ch = 20` vs reverse `6`).
- **Left-Margin `w0` Prefix vs. Line Interior `w2..wLast` Coupling — 100% Decoupled (`exp457`)**: Strictly within-folio across all 3 sections (`Herbal-A n = 551`, `Balneo n = 357`, `Q20 n = 373`), `w0`'s prefix carries **ZERO excess mutual information** with `w2..wLast` prefixes (`p = 0.748, 0.999, 0.505`), `w2..wLast` suffixes (`p = 0.855, 0.738, 0.139`), or line length (`p = 0.964, 0.296, 0.644`), and Blind Even `w2..wLast -> w0` Naive Bayes yields negative log-likelihood gain (`-0.23` to `-0.47` b/line) in all 3 sections (only Q20 has minor immediate `w0 -> w1` domino bleed `+0.034b, p = 0.018`). Thus the left-margin `w0` prefix is an **autonomous vertical-axis margin channel**, not a syntactic header governing the rest of the line (`0` historical plaintext words claimed).

![Figure 138 — Balneo 1-Line Memory, Herbal-A Directed 2-Line Loop & w0-Interior Decoupling](../figures/fig138_exp455_457_balneo_1line_herbalA_directed_loop_and_w0_decoupling.svg)


---

## 136. 460-Experiment Milestone — Cross-Scribe Directed `P:o -> P:qo -> P:ch -> P:o` Loop, 5-Dial Vertical Polarity Split & `f49v`/`f66r`/`f57v` Key Audit (`exp458`–`exp460`, `Fig. 139`)

- **Cross-Scribe & Split-Half Replication of the Directed Vertical Loop (`exp458`)**: All 3 edges of **`P:o -> P:qo -> P:ch -> P:o`** point in the exact same clockwise direction in **9 / 9 independent checks** across 3 disjoint corpora: **Herbal-A Odd** (`32 vs 18`, `12 vs 4`, `5 vs 0`), **Herbal-A Even** (`20 vs 12`, `10 vs 7`, `10 vs 3`), AND **Balneo Scribe 2 (Currier B!)** (`17 vs 9`, `17 vs 10`, `2 vs 1`; Balneo folio-flip `chi2 = 13.02` vs `6.69, p = 0.0370`). Moreover, Herbal-A's directed asymmetry survives a strict **vertical page-position-preserving null (`chi2 = 23.35` vs `7.98, p = 0.0010`)**, ruling out top-to-bottom page-position drift.
- **All-5-Dial Vertical `w0` Column Scan & Opposite Polarity in Balneo (`exp459`)**: Scanning all 5 dials down the `w0` column reveals a striking **opposite-polarity split** in Balneo (S2): the left side of `w0` (**`D1_Prefix 0.67x, p = 0.0010`** and **`D2_Gallows 0.89x, p = 0.0040`**) actively **anti-repeats** vertically, whereas the right side of `w0` (**`D5_Suffix 17.41% vs 13.63%, 1.28x, p_gt = 0.0010`**) actively **repeats** vertically! In Herbal-A (S1), only `D1_Prefix (0.47x, p = 0.0010)` anti-repeats while `D3–D5` and peeled roots (`0.77x, p = 0.217`) are flat. Vertical 1st-character `H2` drops `-0.149b` (Herbal-A) and `-0.123b` (Balneo, both `p = 0.0010`).
- **460-Experiment Milestone: `f49v`, `f66r`, `f57v` Key Folios vs. Vertical Loop (`exp460`)**: Both **`f49v`'s left-margin key column (`n = 20`: `0.0%` repeats vs `10.91%, p = 0.092`)** and **`f57v`'s Ring 2 (`n = 52`: `0.0%` vs `6.63%, p = 0.040`) & Ring 4 (`n = 33`: `0.0%`)** exhibit zero-repeat aesthetics, yet `f49v`'s margin chars do not match adjacent `=P0` `w0` initials (`1/20, p = 0.744`), and neither `f57v` (`r = -0.090, p = 0.705`) nor `f66r` (`r = +0.139, p = 0.559`) matches Herbal-A's 20-cell vertical transition matrix (`0` historical plaintext words claimed).

![Figure 139 — 460-Exp Milestone: Cross-Scribe Loop, 5-Dial Vertical Polarity Split & f49v/f66r/f57v Key Audit](../figures/fig139_exp458_460_460exp_milestone_cross_scribe_loop_5dial_split_and_keys.svg)


---

## 137. 140-Figure Milestone — Vertical-Only Loop vs. Horizontal Syntax, Dual-Channel `w0` Suffix Sync & Canonical S1+S2 Flowchart (`exp461`–`exp463`, `Fig. 140`)

- **Vertical Margin vs. Horizontal Inline Axis Showdown (`exp461`)**: Testing horizontal inline prefix transitions (`w_i -> w_{i+1}`) directly against vertical left-margin transitions (`w0(k) -> w0(k+1)`) proves the two axes are completely decoupled — and in Balneo, **opposite**: horizontally, `P:o -> P:qo` runs **BACKWARDS** in BOTH Herbal-A (`44 vs 50`) and Balneo (`144 vs 204`), whereas vertically it runs **FORWARD** in both (`52 vs 30` & `17 vs 9`); horizontal self-repetition in Herbal-A is NULL (`1.08x, p = 0.996` vs vertical `0.23x, p = 0.001`), and Vertical-vs-Horizontal 10-flux alignment is NULL (`Herbal-A r = +0.309, p = 0.385`; `Balneo r = -0.455, p = 0.187`). The clockwise loop is **100% a vertical-axis-only protocol**.
- **Balneo Dual-Channel `w0` Architecture (`exp462`)**: Balneo's vertical `w0` suffix clustering (`1.282x, p = 0.0010` folio-wide vs `1.102x, p = 0.105` within-paragraph) is driven by paragraph-level **`S:edy` blocks (`34.12%` vs `26.83%, 1.27x, p = 0.0060`)**. Crucially, **unlike `w0`'s prefix (`Exp457` NULL), `w0`'s SUFFIX syncs with the line interior (`w2..wLast`)** (`12.51%` vs `11.44%, p = 0.0170`), establishing a **1-word dual-channel design** where `w0`'s prefix obeys the vertical margin protocol while `w0`'s suffix tracks the paragraph/line content register.
- **140-Figure Milestone: Canonical S1+S2 Vertical Flowchart (`exp463`)**: Directly correlating Scribe 1 (Herbal-A, Currier A) vs. Scribe 2 (Balneo, Currier B) yields **`20`-cell conditional-probability `Spearman r = +0.4974 (p = 0.0257)`** and **`6 / 8` directed flux sign agreement (`r = +0.503`)**. Moreover, both scribes **enter the paragraph body after `P0` at `{P:o, P:d}`** (`S2 P:o = 2.81x`, `S1 P:d = 1.64x`, strongly avoiding `P:qo` `0.43x–0.60x` and `P:sh` `0.32x–0.56x`), yielding one canonical cross-scribe 4-stage vertical flowchart: **`P0 -> {P:o, P:d} -> P:qo -> P:ch -> {P:o, P:d}`** (`0` historical plaintext words claimed).

![Figure 140 — 140-Figure Milestone: Vertical vs Horizontal Dissociation, Dual-Channel w0 & Canonical S1+S2 Flowchart](../figures/fig140_exp461_463_140fig_milestone_vert_vs_horiz_dual_w0_and_flowchart.svg)


---

## 138. 5/5 Codex-Wide Flowchart Universality, Zero Fatigue & 4-Gate Vertical Mechanism Showdown (`exp464`–`exp466`, `Fig. 141`)

- **5/5 Codex-Wide Universality of the Canonical 4-Stage Flowchart (`exp464`)**: Scanning ALL 5 prose sections of MS 408 proves the exact `2:1` clockwise vertical flowchart **`P0 -> {P:o, P:d} -> P:qo -> P:ch -> {P:o, P:d}`** generalizes blindly to EVERY prose section in the manuscript: **Herbal-A** (`87 vs 42 = 67.4%, p = 0.0001`), **Balneo** (`35 vs 18 = 66.0%, p = 0.0135`), **Q20 Recipes** (`17 vs 9 = 65.4%`), **Herbal-B** (`8 vs 5 = 61.5%`), and **Pharma Prose** (`5 vs 1 = 83.3%`). Pooling the **3 blind unseen sections** yields **`30 vs 15 = 66.67% (p = 0.0179)`**, and pooling all 5 yields **`152 vs 75 = 66.96% (p = 1.7e-7)`**; ALL 5/5 sections avoid `P:qo` immediately after `P0` (`0.17x–0.65x`) while enriching `{P:o, P:d}` (`1.18x–1.55x`).
- **Zero Page Fatigue & Zero Visual Confound (`exp465`)**: Clockwise loop compliance is completely flat from top-half to bottom-half of every folio (`Herbal-A 67.61% vs 66.67%, p = 1.000`; `Balneo 70.37% vs 58.62%, p = 0.412`), uncorrelated with botanical visual features (`green_foliage_pct r = +0.028, p = 0.795`; `root_to_canopy r = +0.104, p = 0.338`), and actually becomes **stricter** across Balneo (`folio order r = -0.450, p = 0.047`).
- **4-Gate Vertical Mechanism Showdown (`exp466`)**: Evaluating 4 concrete mechanisms against the 4 simultaneous empirical gates (`V1` Left-Margin-Only lock, `V2` Vertical-Only Clockwise Loop, `V3` `w0`-to-`w2..wLast` Decoupling, `V4` Dual-Channel `w0` Suffix Sync): **`M1` Wrapped Latin Prose (`1/4`)**, **`M2` Line-Keyed Polyalphabetic Cipher (`0/4` — leaks into right margin `0.75x` & interior `MI = +0.366b`)**, and **`M3` Medieval Bulleted Field-List (`2/4` — leaks into interior `MI = +0.780b`)** all FAIL, whereas **ONLY `M4` (Autonomous Left-Margin Prefix Dial grafted onto register-coherent words)** matches Real MS 408 at **`4 / 4`** (`0` historical plaintext words claimed).

![Figure 141 — 5/5 Codex-Wide Flowchart Universality, Zero Fatigue & 4-Gate Vertical Mechanism Showdown](../figures/fig141_exp464_466_codex_5of5_flowchart_zero_fatigue_and_mechanism_showdown.svg)


---

## 139. Unmasked Left-Margin Stems, Compound `w0 S:l/S:ol` Visual Anchors & Right-Margin `wLast` U-Shaped Hapax Profile (`exp467`–`exp469`, `Fig. 142`)

- **Unmasking the Left-Margin Dial (`exp467`)**: Strictly restricting to Herbal-A `w0` tokens that NEVER appear raw anywhere in their own folio's body (`w1..wLast`), peeling the rotating left-margin prefix (`qo, ch, sh, o, d`) **unmasks genuine same-folio body stems (`15.76%` vs cross-folio null `10.89%, 1.45x, p = 0.0010`)**! Moreover, raw Herbal-A `w0`'s strong avoidance of Pharma `Lf` (`OR = 0.475, p < 1e-5`) vanishes completely once peeled (`OR = 0.896, p = 0.342`), proving the raw avoidance was purely an artifact of the left-margin prefix mask. Currier B (`Balneo 0.99x`, `Q20 0.99x`) shows no folio-specific unmasked echo.
- **Dissecting Herbal-A's #1 Visual-Text Anchor (`exp468`)**: Across `87` Scribe-1 Herbal-A folios, **5 / 5 rotating prefixes (`P:ch, P:sh, P:qo, P:o, P:d`) paired with `S:ol`** correlate negatively with objective `green_foliage_pct`, driven specifically by **longer compound `w0` words (`len >= 5, n = 81: r = -0.3560, p = 0.00071`)** rather than short 3–4 char words (`len <= 4, n = 30: r = -0.0874, p = 0.421` NULL). Across all `24` cells (`4 Zones × 6 Suffixes`), **`w0 S:l (r = -0.3762, p = 0.00033)`** and **`w0 S:ol (r = -0.3694, p = 0.00043)`** rank #1 and #2.
- **Right-Margin `wLast` Anatomy & Universal U-Shaped Line Profile (`exp469`)**: Across all 3 major sections, BOTH margins (`w0` and `wLast`) form a sharp **U-shaped hapax & IDF profile** (`wLast` is `2.0x–2.6x` more hapax-rich than `wMid`: Herbal-A `20.8% vs 10.6%`, Balneo `13.6% vs 5.5%`, Q20 `23.4% vs 8.9%`). Furthermore, Herbal-A `wLast` suffixes weakly preview the **next line's interior (`10.82%` vs `9.61%, 1.126x, p = 0.0070`)**, whereas Balneo `wLast` matches its own line (`1.081x, p = 0.049`; `0` historical plaintext words claimed).

![Figure 142 — Unmasked w0 Stems, Compound w0 S:l/S:ol Visual Anchor & Right-Margin wLast U-Shaped Hapax Profile](../figures/fig142_exp467_469_unmasked_w0_stems_compound_sol_anchor_and_wlast_ushape.svg)


---

## 140. 470-Experiment Milestone — Right-Margin `wLast` Suffix Unmasking, Dual-Margin Same-Folio Stems & Herbal-A/Pharma `-l/-ol` Tracking (`exp470`–`exp472`, `Fig. 143`)

- **470-Experiment Milestone: Right-Margin `wLast` Unmasking (`exp470`)**: Swapping/stripping line-closing `-m/-g` collapses **`66.0%` (`33/50`)** of Herbal-A, **`50.0%`** of Balneo, and **`49.0%`** of Q20 `-m/-g` `wLast` global hapaxes onto attested words (`>= 2x`). Even more decisively, strictly for `wLast` tokens that NEVER appear raw in their own folio's interior (`w0..wLast-1`), peeling the line-closing suffix **unmasks genuine same-folio stems in BOTH Herbal-A (`20.48%` vs `14.17%, 1.45x, p = 0.0010` — matching Left `w0`'s exact `1.45x`!) AND Q20 Recipes (`29.12%` vs `23.47%, 1.24x, p = 0.0010`)**.
- **Dual-Margin Unmasked Stems: Left `w0` <-> Right `wLast` (`exp471`)**: Peeling BOTH left-margin prefixes and right-margin suffixes proves that `w0` and `wLast` on the SAME Herbal-A plant folio share exact pure stems above cross-folio null (`Jaccard 0.0626` vs `0.0548, 1.14x, p = 0.0350`), while raising the rare/medium (`freq <= 30`) 3-section triangle (`Herbal-A × Pharma Lf × Q20`) odds ratio from `0.99` (raw) to `2.24` (`p = 0.176`, non-significant trend).
- **Cross-Section Tracking of Low-Green Compound `-l/-ol` Stems (`exp472`)**: The top peeled stems behind Herbal-A's #1/#2 visual anchor (`tchol, chol, tol, kol, ychol, tshol, kchol, ycheol`) concentrate overwhelmingly in **Herbal-A (`7.56%`) and Pharma (`5.14%`, including `9/205` Pharma `Lf` plant labels: `okol, chol, shol, oteol, ytchol, otol`)** vs Balneo (`1.54%`, **`OR = 5.22x, p = 1.18e-73`**), Q20 (`1.49%`), Herbal-B (`1.36%`), and Zodiac (`1.63%`; `0` historical plaintext words claimed).

![Figure 143 — 470-Exp Milestone: Right-Margin wLast Unmasking, Dual-Margin Same-Folio Stems & Herbal-A/Pharma -l/-ol Tracking](../figures/fig143_exp470_472_470exp_milestone_wlast_unmasking_dual_stems_and_ol_tracking.svg)


---

## 141. `58.7%` Dual-Peeled Vocabulary Compression, Distant-Quire Mantel Control & Strictly `w0`-Localized Visual Lock (`exp473`–`exp475`, `Fig. 144`)

- **Margin-Unmasked & Dual-Peeled Vocabulary Compression vs. Latin & Old Italian (`exp473`)**: At matched `N = 20,000` tokens, raw MS 408 (`V = 4,486`, `HapTok = 15.22%`, `Zipf = 1.047`, `Heaps = 0.722`) closely tracks authentic Old Italian (`V = 4,785`, `HapTok = 15.30%`, `Zipf = 1.018`, `Heaps = 0.734`); margin-unmasking (`P0 p/f`, `w0` rot-prefix, `wLast -m/-g`) trims `-3.50%` (`V = 4,329`), whereas **full dual-peeling collapses `58.72%` of surface types (`4,486 -> 1,852` stems)** and cuts token hapax rate by `-9.30` pp (`15.22% -> 5.92%`), exposing a remarkably compact `~1,850`-stem combinatorial core.
- **Distant-Quire (`|df| >= 10`) Herbal-A Visual Mantel Control (`exp474`)**: Although dual-peeling lifts all-pairs Herbal-A 16D visual × lexical Mantel from `r = +0.0197 (p = 0.100)` to `r = +0.0316 (p = 0.024)`, restricting strictly to **distant folio pairs (`|df| >= 10`, eliminating quire proximity)** collapses ALL 3 representations to **NULL** (`Raw r = +0.007, p = 0.394`; `Margin-Unmasked r = +0.008, p = 0.344`; `Full Dual-Peeled r = +0.019, p = 0.182`).
- **Pharma Shelf-Tier & Body-Only (`w1..wLast`) Visual Localization Check (`exp475`)**: On Pharma `Lf` plant labels, `-l/-ol` labels (`0.461` vs `0.505`, `p = 0.550`) and top-15 peeled stems (`0.419` vs `0.503`, `p = 0.456`) show no significant shelf-tier bias. Crucially, on Herbal-A, **body-only (`w1..wLast`) top-15 `-l/-ol` stems vs `green_foliage_pct` are NULL (`r = -0.117, p = 0.281`)**, proving the strong `r = -0.376 (p = 0.00033)` visual anchor lives **strictly in the Left-Margin `w0` slot** (`0` historical plaintext words claimed).

![Figure 144 — 58.7% Stem Compression, Distant-Quire Mantel Control & w0-Only Visual Lock](../figures/fig144_exp473_475_vocab_compression_distant_mantel_and_w0_visual_lock.svg)


---

## 142. 145-Figure Milestone — `1,852` Core-Stem 5D Multilingual Showdown, Unified Currier A/B Syntax & Blind 4-Class POS Discovery (`exp476`–`exp478`, `Fig. 145`)

- **5D Multilingual Typology of the `1,852` Core Stems (`exp476`)**: At matched `N = 20,000`, MS 408's dual-peeled core (`mean len = 2.58ch`, `H1 = 3.691b`, `H2 = 2.478b`, `TTR = 0.0926`, `Zipf = 1.475`) sits nearest **Consonantal Abjad Latin (`dist5D = 2.003`, `len = 3.04, H1 = 3.656`)**, followed by Stemmed Old Italian (`2.561`), Mandarin Pinyin (`2.810`), Stemmed Latin (`2.971`), Raw Old Italian (`3.134`), and Raw Latin (`4.269`). MS 408's stripped core is dramatically shorter and more compact than inflected European stems, lying geometrically between consonantal skeletons and syllabic blocks.
- **Unified Currier A/B Core-Stem Syntax (`exp477`)**: Dual-peeling increases Currier A vs. Currier B Top-100 Jaccard **`1.64x` (`0.307 -> 0.504`, freq `r = +0.4788, p = 5.57e-9`)**, reveals strong **cross-dialect line-position invariance (`n = 61` shared stems `>= 20x`: `Spearman r = +0.7356, p = 1.46e-11`)**, and aligns **within-line directed stem bigrams (`n = 180` pairs: `r = +0.2056, p = 0.0056`)** with universal cross-dialect pairs (`s -> ar` `8-1 / 13-1`, `ka -> ar` `7-0 / 42-12`, `s -> or` `7-0 / 4-1`, `or -> al` `4-0 / 8-1`).
- **145-Figure Milestone: Unsupervised 4-Class POS Discovery (`exp478`)**: Fitting SVD + K-Means (`K = 4`) strictly on **Odd-folio contextual vectors** of the Top-100 core stems yields 4 crisp functional classes that replicate on **Blind Even folios at `Spearman r = +0.9866 (p = 1.10e-34)`** (`cosine silhouette = 0.232` vs Stemmed Latin *Celsus* `0.299`, `0.78x`): **Class 0** (`n = 27`, Currier-B Procedural Core: `ke, ka, ed, te, ee`), **Class 1** (`n = 41`, Herbal-A Botanical Core: `ai, ch, sh, ol, eo`), **Class 2** (`n = 17`, Universal Line-Initial Openers, `w0 = 33.5%`: `sa, y, so, sho, yke`), and **Class 3** (`n = 15`, Universal Line-Final Closers, `wLast = 21.7%`: `ta, da, al, lk, dy`; `0` historical plaintext words claimed).

![Figure 145 — 145-Figure Milestone: Core-Stem 5D Typology, Unified A/B Syntax & Unsupervised 4-Class POS](../figures/fig145_exp476_478_145fig_milestone_core_typology_ab_syntax_and_4class_pos.svg)


---

## 143. 480-Experiment Milestone — `4×4` Core-Stem Grammar & `5.14×` Line-Spread, Zero-Leakage Abjad-Latin QAP Holdout & `5/5` Section Bracket Lock (`exp479`–`exp481`, `Fig. 146`)

- **`4×4` Core-Stem POS Grammar vs. Latin & Old Italian (`exp479`)**: MS 408's `4×4` core-stem transition matrix replicates Odd→Even at **`Spearman r = +0.9853 (p = 3.84e-12)`** and Currier A vs. Currier B at **`r = +0.8706 (p = 1.15e-5)`**. Crucially, the line-position spread (`max - min` class mean position) is **`0.259`** in MS 408 vs **`0.050` in Stemmed Latin (`5.14x` sharper!)** and **`0.027` in Stemmed Old Italian (`9.6x` sharper!)**, cleanly distinguishing MS 408's line-bounded bracket syntax from wrapped prose.
- **480-Experiment Milestone: Zero-Leakage QAP Holdout Attack vs. Abjad Latin & Italian (`exp480`)**: Fitting a Top-30 core-stem QAP bijection strictly on Odd folios / Half-1 and evaluating BLIND on Even folios / Half-2: Positive Control Encrypted Abjad Latin (4 disjoint quarters) recovers **`blind r = +0.1532 (z = +4.13, p = 0.0010, Top-1 = 20.0%)`**; **MS 408 Core vs. Consonantal Abjad Latin *Celsus* hits `blind r = +0.1043 (z = +3.22, p = 0.0020)`**, whereas MS 408 Core vs. Stemmed Old Italian is **NULL (`r = +0.0323, z = +1.43, p = 0.0759`)** (degree-marginal confound control scheduled next; `0` plaintext words claimed).
- **`5/5` Codex-Wide Positional Bracket Lock (`exp481`)**: Class 3 (`wLast` closers) follows Class 2 (`w0` openers) in **ALL 5 / 5 prose sections** at extreme significance (`Q20 +0.330, p = 1.15e-70`; `Balneo +0.310, p = 6.58e-42`; `Herbal-A +0.269, p = 7.14e-34`; `Herbal-B +0.232, p = 1.98e-12`; `Pharma Prose +0.259, p = 4.20e-10`), and Class 2 opens EVERY line (`body w0 = 24.0%`, `P0 = 29.3%, p = 0.097`).

![Figure 146 — 480-Exp Milestone: 4x4 Core-Stem Grammar, Zero-Leakage Abjad-Latin QAP Holdout & 5/5 Bracket Lock](../figures/fig146_exp479_481_480exp_milestone_4x4_grammar_abjad_qap_and_bracket_lock.svg)


---

## 144. Falsification of the Abjad-Latin QAP Mirage: Torture Test, Negative Controls & Character-Level Acid Test (`exp482`–`exp484`, `Fig. 147`)

- **Torture Test Across 4 Matrix Transforms (`exp482`)**: Re-running `Exp480`'s Abjad-Latin *Celsus* QAP attack with a fresh random seed collapses `Raw_Standardized_PMI` from `z = +3.22` to **NULL (`z = +0.91, p = 0.178`)**; `Zero_Diagonal_PMI` is NULL (`z = +1.41, p = 0.079`, while PosCtrl passes at `z = +3.30, p = 0.001, Top-1 = 10%`); and `Double_Centered_Zero_Diag` is NULL (`z = +1.61, p = 0.055`).
- **Cross-Genre & Negative-Control Check (`exp483`)**: Under Double-Centered Zero-Diagonal QAP, the **non-Latin Negative Control (`Abjad_Old_Italian_NegCtrl`: `z = +3.40, p = 0.0010`)** and **non-medical Negative Control (`Abjad_Vitruvius_NegCtrl`: `z = +2.24, p = 0.0090`)** match or exceed Latin medical corpora (`Macer +2.68`, `Apicius +1.61`, `Pliny +1.09`), proving the occasional `z ~ 2–3` holdout scores reflect **generic cross-language community alignment**, not language-specific Latin decipherment.
- **Character-Level 1:1 Consistency Acid Test (`exp484`)**: Evaluating `Exp480`'s exact 30 proposed `(MS408_stem <-> Abjad_Latin_stem)` pairs finds **0 / 3 consistency signals**: character-pair MI is NULL (`+0.056b, p = 0.264`), stem length correlation is NULL (`r = -0.054, p = 0.776` vs PosCtrl `+0.458`), and frequency-rank correlation is negative (`r = -0.288, p = 0.122`). Thus the Abjad-Latin QAP mirage is cleanly falsified (`0` historical plaintext words claimed).

![Figure 147 — Falsification of Abjad-Latin QAP Mirage: Torture Test, NegCtrls & Character Acid Test](../figures/fig147_exp482_484_abjad_latin_qap_mirage_falsification_and_char_acid_test.svg)


---

## 145. External Anchors vs. 1,852 Core, Direct Syllabary Falsification & Countable Diagram Audit (`exp485`–`exp487`, `Fig. 148`, `v15.28.0`)

- **`exp485_f116v_and_zodiac_marginal_anchors_vs_1852_core_stems.py`**: Audits external physical/marginal anchors (`f116v`, `Zodiac Lz`, `f1r`) directly against the dual-peeled `1,852` core-stem lexicon (`Exp473`).
  - `f116v` Voynichese tokens (`n = 2`: `oror -> ro`, `sheey -> ee`) are **`2/2` (`100%`) high-frequency core stems** (`ro = 70` prose hits, peaking in Balneo `29` & Q20 `28`; `ee = 694` prose hits, peaking in Q20 `264` & Balneo `178`).
  - `Zodiac Lz` (`n = 344` nymph labels): raw prose coverage jumps from **`58.14% -> 77.91%`** (`+19.77 pp`) after dual-peeling, AND the Pre-Solstice (`117 a vs 20 e`) vs Post-Solstice (`35 a vs 88 e`) vowel split survives **inside the peeled core stems** at **`OR = 14.709` (`Fisher p < 1e-20`)**!
  - `f1r` opening folio (`n = 208` tokens): prose coverage rises from `83.17% -> 89.42%`.
- **`exp486_syllabary_1char_per_syllable_latin_italian_compression_test.py`**: Direct matched-sample (`N = 20,000` words) test of the 1-glyph-per-syllable European hypothesis against `MS 408` (raw EVA, `43` multi-char blocks, dual-peeled core).
  - Cleanly **falsifies** uncollapsed Latin/Italian syllabaries by an order of magnitude: `Latin_Celsus_Syllabary` needs **`508` symbols** for `95%` coverage (`H1 = 8.250b`, `H2 = 3.989b`) and `Old_Italian_Syllabary` needs **`576` symbols** (`H1 = 8.068b`), which is **`20.32x`** larger than MS 408 multi-char blocks (`25` symbols, `H1 = 4.571b`, `+3.679b` gap) and **`36.29x`** larger than raw EVA (`14` symbols, `H1 = 3.868b`). MS 408 sits strictly in alphabetic inventory size (`13`–`25`), not syllabic (`500+`).
- **`exp487_countable_diagram_elements_vs_text_and_stem_counts_audit.py`**: Audits whether prose length, paragraph count, or peeled `TTR40` scales with countable diagram elements across 3 illustrated sections.
  - Honest **0/5 NULL** result: Herbal-A `green_foliage_pct` (`n = 87`) vs words (`r = -0.105, p = 0.333`), vs paragraphs (`r = +0.004, p = 0.972`), vs peeled `TTR40` (`r = -0.117, p = 0.282`); Pharma (`n = 16`) `Lf` vs words (`r = +0.119, p = 0.660`), `Lc` jars vs words (`r = +0.258, p = 0.335`); Zodiac (`n = 12`) `Lz` nymphs vs ring words (`r = +0.545, p = 0.0668` NS). Zero historical plaintext words claimed.

![Figure 148 — External Anchors, Syllabary Falsification & Countable Diagram Audit](../figures/fig148_exp485_487_anchors_syllabary_falsification_and_diagram_counts.svg)


---

## 146. 490-Experiment Milestone: Peeled-Core `a/e` Minimal Pairs, Compact 13–25 Symbol Showdown & Core Internal Anatomy (`exp488`–`exp490`, `Fig. 149`, `v15.29.0`)

- **`exp488_peeled_core_a_vs_e_minimal_pairs_cross_section_anatomy.py`**: Dissects all `8` attested `a <-> e` minimal pairs (`ka/ke, ta/te, da/de, ea/ee, ak/ek, cha/che, sha/she, as/es`; both `count >= 10`) inside dual-peeled core stems against `48` `k <-> t` minimal-pair internal controls.
  - **100% Double Dissociation**: **`8 / 8` (`100%`)** `a <-> e` pairs place the `a`-member systematically later in the line (`mean pos_diff = +0.1789, Wilcoxon p = 0.0078125`), their `a/(a+e)` ratio replicates blind Odd→Even at **`r = +0.9762 (p = 3.31e-5)`**, Herbal-A vs Balneo shifts sharply (`0.517 vs 0.341, p = 0.0391`), and `2/2` Zodiac-active pairs (`ta/te 86.7% -> 16.7%`, `ka/ke 57.1% -> 41.7%`) drop Pre→Post Solstice! By contrast, `48` `k <-> t` control pairs are **flat NULL** in line position (`-0.0029, p = 0.8909`) and section (`p = 0.3615`).
- **`exp489_compact_13to25_symbol_encoding_mechanisms_showdown.py`**: Pits `6` compact `13`–`25`-symbol mechanisms (`N = 20,000` words each) against `MS408_DualPeeled_Core` on `7` invariants (`mean_len, len_CV, alpha95, H1, H2, TTR_20k, pos_lock_ratio`).
  - **`Old_Italian_Abjad_Consonants` ranks #1 (`dist7D = 1.403`, `alpha95 = 13` exact, `H1 = 3.72b` vs `3.69b`, `pos_lock = 0.941` vs `0.913`)**, ahead of `Latin_Collapsed_16Class_Syllabary` (`2.332`), `Latin_Abjad` (`2.460`), `Mandarin_Pinyin` (`2.655`), and `Latin_Abbrev_Trunc3` (`2.930`). A rigid `Combinatorial_3Slot_Taxonomic_Code` finishes **dead last (`dist7D = 5.078`, `pos_lock = 0.501`)**.
- **`exp490_490exp_milestone_1852_core_stems_internal_anatomy_and_residual_bits.py`** (**490-Experiment Milestone**): Maps internal character entropy (`H_global = 3.670b -> H_last = 3.231b` vs shuffled `3.637b`), blind Odd→Even prediction from just `12` internal core cues (**Seen `r = +0.4830, p = 6.74e-17`**, **Zero-Shot OOV `n = 33, r = +0.5632, p = 6.44e-4`**, Section `r = +0.5761, p = 4.42e-19`), and the exact core bit budget (`H(Core) = 7.459b`, `I(Sec) = 0.398b`, `I(Zone|Sec) = 0.463b`, `I(Folio|Sec) = 1.356b`, leaving **`5.705 bits/token`** unexplained within-folio). Zero historical plaintext words claimed.

![Figure 149 — 490-Experiment Milestone: Core a/e Minimal Pairs, Compact 13–25 Symbol Showdown & Core Bit Budget](../figures/fig149_exp488_490_490exp_milestone_core_ae_compact_showdown_and_bit_budget.svg)


---

## 147. 150-Figure Milestone: 43-Contrast Core Scan, Consonant Skeleton Cohesion & 3-Gate Compact Showdown (`exp491`–`exp493`, `Fig. 150`, `v15.30.0`)

- **`exp491_core_stem_all_char_contrasts_grammar_vs_lexical_scan.py`**: Exhaustively scans all `43` testable single-character minimal-pair contrasts (`>= 6` pairs each, `count >= 10`) inside dual-peeled core stems.
  - Identifies **`12` BH-FDR `< 0.05` line-position grammar switches** (led by `o<->d: -0.111, q = 0.00113`, `l<->y: +0.200, q = 0.00115`, `c<->s: +0.077, q = 0.00182`, `l<->p: +0.194, q = 0.00247`, `o<->a: -0.100, q = 0.00247`, `o<->l: -0.122, q = 0.00262`) and **`15` Herbal-A vs Balneo domain switches**, cleanly separated from **`23` pure lexical contrasts** (such as `k<->t`).
- **`exp492_vowel_neutralized_consonant_skeleton_cohesion_and_compression.py`**: Neutralizes the internal vowel dial (`a, e, o, y, i`) on top of dual-peeling.
  - Compresses all `34,685` prose tokens from `6,961` raw words -> `2,840` peeled core stems -> **`849` consonant skeletons** (`Top-50` cover **`92.2%`** of all prose!).
  - Same-folio topic cohesion survives in **`3/3` sections at `p = 0.001`** (`Herbal-A 1.36x`, `Balneo 1.13x`, `Q20 1.33x`), and `Pharma Lf -> Herbal-A` coverage leaps from `36.1% -> 56.1% -> 81.46%`.
- **`exp493_150fig_milestone_abjad_vs_collapsed_syllabary_3gate_showdown.py`** (**150-Figure Milestone**): Pits `MS408_DualPeeled_Core` against `Exp489`'s compact winners (`Old_Italian_Abjad`, `Latin_Abjad`, `Latin_Collapsed_16Class_Syllabary`, plus `LineShuffled_NegCtrl`) on 3 hard gates (`N = 20,000`):
  - **Gate 1 (Top-50 Line-Position Std)**: `MS408 = 0.0906` (`range 0.484`) — **`2.78x`** `Old_Italian_Abjad` (`0.0326`), **`2.72x`** `Latin_Abjad` (`0.0333`), **`3.33x`** `Latin_16Class_Syllabary` (`0.0272`).
  - **Gate 2 (100-Word Block Fano Burstiness)**: `MS408 = 1.264` vs `1.052–1.180`.
  - **Gate 3 (Internal `L -> R` Character Bigram Asymmetry `KL(P(a,b)||P(b,a))`)**: `MS408 = 3.965 bits` — **`2.62x`** `Old_Italian_Abjad` (`1.511b`), **`2.71x`** `Latin_16Class_Syllabary` (`1.461b`), **`4.95x`** `Latin_Abjad` (`0.801b`). Zero historical plaintext words claimed.

![Figure 150 — 150-Figure Milestone: Core Contrasts, Consonant Skeleton & 3-Gate Compact Showdown](../figures/fig150_exp491_493_150fig_milestone_core_contrasts_skeleton_and_3gate_showdown.svg)


---

## 148. Blind Word-Internal Character DAG, Top-30 Skeletons Atlas & 4-Gate Mechanism Showdown (`exp494`–`exp496`, `Fig. 151`, `v15.31.0`)

- **`exp494_core_stem_strict_char_dag_topological_order_audit.py`**: Learns the optimal 1D topological character order strictly on Half 1 (Odd folios for MS 408) and evaluates blind forward-order compliance (`%` of non-self adjacent bigrams `c1 != c2` flowing strictly `L -> R`) on Half 2 (Even folios).
  - `MS408_Raw_Words` reaches **`79.77%` (`z = +4.70, p = 0.001`)** and `MS408_DualPeeled_Core` reaches **`77.59%` (`z = +3.56, p = 0.001`)**, sitting **`+9` to `+17` pp** above `Old_Italian_Abjad` (`68.84%`), `Latin_Abjad` (`65.38%`), and `Latin_Celsus` (`60.94%`), approaching strict phonological-DAG `Mandarin_Pinyin` (`91.42%`).
- **`exp495_top30_consonant_skeletons_cross_domain_and_vowel_atlas.py`**: Maps the Top-30 consonant skeletons (`88.74%` of all MS 408 prose) across all 6 codex domains (`Herbal_A, Balneo, Q20, Pharma_Lf, Pharma_Lc, Zodiac_Lz`) and internal vowel shares (`a/e/o`).
  - Blind Odd→Even replication across Top-30 skeletons: line position **`r = +0.8763 (p = 2.22e-10)`**, Herbal-A share **`r = +0.8403 (p = 6.31e-9)`**. Clean specializations emerge (`sh/ch/kch` early Herbal-A; `r` late Pharma `Lf`; `t` peak Zodiac `Lz`; `k/d/l` Balneo).
- **`exp496_dag_plus_line_slot_4mechanism_final_showdown.py`**: 4-gate simultaneous showdown (`DAG >= 75%`, `KL >= 2.50b`, `PosStd >= 0.075`, `Fano >= 1.20`, matched `N = 20,000`):
  - **ONLY real `MS408_DualPeeled_Core` passes `4/4`** (`DAG = 79.5%`, `KL = 3.97b`, `PosStd = 0.0906`, `Fano = 1.264`). `M2_Mandarin_Pinyin` (`3/4`) passes DAG+KL+Fano but fails 1-line `PosStd (0.031)`, while `M3_Apicius_1Line_Abjad` (`2/4`) passes PosStd+Fano but fails word DAG (`67.0%`) and KL (`1.57b`). Zero historical plaintext words claimed.

![Figure 151 — Blind Word-Internal Character DAG, Top-30 Skeletons Atlas & 4-Gate Mechanism Showdown](../figures/fig151_exp494_496_blind_char_dag_top30_skeletons_and_4gate_showdown.svg)


---

## 149. 500-Experiment Grand Milestone: Shennong 1-Line Pinyin, DAG-Seam Compounds, `30×30` Skeleton Syntax & 10 Mandatory Constraints (`exp497`–`exp500`, `Fig. 152`, `v15.32.0`)

- **`exp497_authentic_shennong_bencao_pinyin_1line_herbal_4gate_test.py`**: Converts authentic Classical Chinese herbal entries (`data/corpora_compact/shennong_test.txt`) into 1-line Mandarin Pinyin clauses via `pinyin_mandarin.tsv`.
  - Even with authentic 1-line herbal clause boundaries, *Shennong Bencao* passes only `3/4` gates (fails Gate 3 `PosStd = 0.0565` vs MS 408 `0.0906`) AND fails mid-paragraph Line-Wrap Reset (`InLine 0.0741b -> Wrap 0.1269b`, `171.1%` retention vs MS 408's drop to `27.8%` raw / `~0%` bias-corrected).
- **`exp498_core_stem_dag_violation_20pct_syllable_boundary_anatomy.py`**: Dissects the `~20%` backward DAG violations (`Exp494`) by stem length on Blind Even folios.
  - **`MS408_DualPeeled_Core`** backward violations spike monotonically with length: `len 2 = 14.8% -> len 3 = 23.5% -> len 4 = 28.5% -> len 5+ = 30.2%` (**`OR = 2.41, p = 4.36e-139`**), and **`MS408_Raw_Words`** jumps `7.7% -> 20.2%` (**`OR = 3.01, p = 5.66e-29`**). Matches the exact signature of 2-block compound concatenation (`PosCtrl Pinyin 1+2Syl Mix OR = 1.67, p = 2.78e-25` vs `NegCtrl 1Syl Only = 0.0%` at `len >= 4`).
- **`exp499_top30_consonant_skeleton_bigram_syntax_and_fixed_idioms.py`**: Audits the `30 × 30` directed bigram PMI matrix of the Top-30 consonant skeletons (`88.74%` of prose):
  - **Blind Odd→Even**: `r = +0.5571 (p = 1.61e-74)`; **Currier A vs B**: `r = +0.3459 (p = 1.07e-26)`; **Top-12 fixed skeleton idioms avoid line wraps**: `InLine 3.595% vs Wrap 1.907%` (**`OR = 1.92x, p = 6.98e-9`**).
- **`exp500_500exp_grand_milestone_10_mandatory_constraints_and_decipherment_frontier.py`** (**500-Experiment Grand Milestone**): Synthesizes all **500 experiments (`Exp1`–`Exp500`)** into **10 Mandatory Quantitative Constraints (`C01`–`C10`)** and **8 Falsified Hypothesis Families**, recording `5.705 bits/token` of unexplained within-folio core entropy and **`0` historical plaintext words claimed**.

![Figure 152 — 500-Experiment Grand Milestone: Shennong 1L Pinyin, DAG-Seam Compounds, 30x30 Skeleton Syntax & 10 Mandatory Constraints](../figures/fig152_exp497_500_500exp_grand_milestone_shennong_dag_seams_syntax_and_10constraints.svg)


---

## 150. Blind DAG-Seam 2-Block Segmentation, 745 Atomic Blocks & `[Left Grammar | Right Content]` Split (`exp501`–`exp503`, `Fig. 153`, `v15.33.0`)

- **`exp501_dag_seam_automatic_2block_segmentation_test.py`**: Splits Blind Even-folio long words (`len >= 4`) strictly at the Odd-learned backward DAG seam (`pos(c_i) > pos(c_{i+1})`) with zero hand-coded rules.
  - Recovers BOTH independently attested Odd-folio morphemes at **`57.58%` vs `37.77%` matched random split in Core (`OR = 2.236, p = 7.06e-40`)** and **`62.82%` vs `20.49%` in Raw (`OR = 6.557, p < 1e-300`)** (auto-splitting `daiin -> d + aiin`, `chol -> ch + ol`, `chor -> ch + or`, `cheo -> ch + eo`, `okch -> o + kch`).
  - Furthermore, **`62.36%`** of split Even compounds echo a standalone `Block A` or `Block B` on the **exact same Even folio**, vs `47.97%` on another folio (**`OR = 1.80, p = 6.45e-22`**).
- **`exp502_atomic_dag_block_vocabulary_compression_and_typology.py`**: Recursively splits all `34,685` core stems at backward DAG seams into 100% forward-ordered **Atomic DAG Blocks**.
  - Compresses vocabulary from **`2,840` core stems -> `745` Atomic DAG Blocks (`-73.8%` reduction; `1.34` blocks/stem; `V95 = 97` blocks cover 95% of prose; `Top-50 = 88.5%`; `H1 = 5.97b`, `H2 = 4.71b` matching Old Italian syllables)** while preserving **`3/3` within-folio topic cohesion at `p = 0.001`** (`Herbal-A 1.45x, Balneo 1.19x, Q20 1.31x`).
- **`exp503_compound_blockA_vs_blockB_functional_asymmetry_audit.py`**: Audits `n = 2,216` Blind Even 2-block compounds `[Block A | Block B]`:
  - **`Block A` (Left Half) = Compact Grammatical/Positional Head**: `V = 229`, `H1 = 5.937b`, low folio specificity (`IDF = 1.383b`), stronger control over compound line position (`r = +0.4090, p = 1.63e-5` vs `Block B r = +0.2608`).
  - **`Block B` (Right Half) = Open Folio-Specific Content Nucleus**: **`2.24x` wider vocabulary (`V = 512`, `H1 = 7.010b`)** and massively higher folio specificity (**`IDF = 2.171b` vs `1.383b`, `diff = +0.789 bits`, Wilcoxon `p = 7.89e-35`**). Zero historical plaintext words claimed.

![Figure 153 — Blind DAG-Seam Splits, 745 Atomic DAG Blocks & Block A vs Block B Asymmetry](../figures/fig153_exp501_503_dag_seam_splits_745_atomic_blocks_and_blockA_vs_blockB.svg)


---

## 151. Pure Block B 3-Section Bridge, Herbal-A 16D Visual Null & Strict `A -> B` Word-Formation Grammar (`exp504`–`exp506`, `Fig. 154`, `v15.34.0`)

- **`exp504_pure_blockB_3section_herbal_pharma_q20_bridge_test.py`**: Strips Left Grammar `Block A` so every token maps to its Rightmost Atomic Content Block (`Block B`).
  - `Pharma Lf -> BOTH Herbal-A & Q20` coverage jumps from **`53.17%` (Core) -> `90.73%` (Block B)**, and medium-frequency (`5..150`) 3-section triangle share hits **`100.0%`**, while `3/3` sections retain within-folio cohesion at `p = 0.001` (`Herbal-A 1.45x, Balneo 1.17x, Q20 1.33x`).
- **`exp505_pure_blockB_herbalA_16d_visual_mantel_and_trait_scan.py`**: Retests Herbal-A (`n = 87` folios) `16D` objective visuals on Pure `Block B` profiles.
  - Honest **NULL**: Mantel all pairs `r = +0.0211 (p = 0.079)`, distant `|df| >= 10` pairs `r = +0.0118 (p = 0.267)`, and exhaustive `30 × 8 = 240`-test scan yields **`0 / 240` BH-FDR `< 0.05` (`min q = 0.417`)** — confirming visual grounding is restricted to `w0` headers (`Exp468`/`Exp475`).
- **`exp506_atomic_97blocks_A_to_B_word_formation_grammar_audit.py`**: Audits internal `[Block A -> Block B]` word-formation across `n = 4,489` 2-block compounds (`20 × 25 = 500` cells):
  - **Tightly Gated Morphotactics**: Blind Even `MI = 3.611b` vs shuffled null `2.617b` (**`+0.994b` excess MI, `U = 0.608`, `p = 0.001`**); `20 × 25` PMI matrix replicates **Blind Odd→Even at `r = +0.9327 (p = 1.08e-222)`** and **Currier A vs B at `r = +0.4689 (p = 1.06e-28)`**. Zero historical plaintext words claimed.

![Figure 154 — Pure Block B 3-Section Bridge, 16D Visual Null & Strict A->B Word-Formation Grammar](../figures/fig154_exp504_506_blockB_3sec_bridge_visual_null_and_AB_word_formation.svg)


---

## 152. 155-Figure Milestone: Whole-Block `A -> B` Grammar, Natural-Language Benchmark & 97-Block 3-Role Map (`exp507`–`exp509`, `Fig. 155`, `v15.35.0`)

- **`exp507_AB_grammar_boundary_char_vs_whole_block_class_dissection.py`**: Decomposes `Exp506`'s `r = +0.9327` `A -> B` rule into junction-character phonotactics (`last(A) -> first(B)`) vs whole-block morphological selection.
  - Boundary chars explain only **`14.6%` of $R^2$ (`r = +0.3559`)**. After removing boundary-char expectations completely, **residual whole-block `A -> B` selection still replicates blind Odd→Even at `r = +0.9202 (p = 5.34e-205)`**, and within-junction stratified permutation (`1,000x`) confirms `+0.207 bits` excess MI (`p = 0.001`).
- **`exp508_AB_selectivity_benchmark_vs_latin_italian_and_chinese_compounds.py`**: Benchmarks MS 408's `A -> B` selectivity (`n = 4,489` matched pairs) against 4 authentic natural-language compound systems.
  - `MS408_2Block_Compounds` (`r = +0.9270, exMI = +0.999b`) closely mirrors **authentic `Latin_Real_Prefix_Plus_Stem` (`r = +0.9637, exMI = +1.010b`)**, far tighter than `Old_Italian_2Syl` (`+0.759`), `Latin_2Syl` (`+0.655`), and `Mandarin_Bencao_2Char` (`+0.350`).
- **`exp509_155fig_milestone_97_atomic_blocks_3role_taxonomy_and_atlas.py`** (**155-Figure Milestone**): Classifies all **`97` core atomic blocks (`94.21%` prose coverage)** into `15` Left-Head Dominant (early `pos 0.414`: `o, c, a, d, r, qo, ...`), `14` Right-Core Dominant (late `pos 0.539`: `l, e, k, th, kh, y, ...`), and `68` Standalone-Universal blocks (`pos 0.486, IDF 1.548b`: `ch, ai, ka, ke, sh, ed, ...`), with blind Odd→Even replication **`r = +0.9560` (Standalone), `+0.9189` (Left-A), `+0.8503` (Right-B)**. Zero historical plaintext words claimed.

![Figure 155 — 155-Figure Milestone: Whole-Block A->B Grammar, Natural-Language Benchmark & 97-Block 3-Role Map](../figures/fig155_exp507_509_155fig_milestone_wholeblock_AB_benchmark_and_97block_map.svg)


---

## 153. 68 Standalone Roots Domain Map, 15 Left-Head Directional Shifts & 3-Block Stacked Compounds (`exp510`–`exp512`, `Fig. 156`, `v15.36.0`)

- **`exp510_68_standalone_roots_cross_section_and_domain_map.py`**: Maps all `68` standalone universal atomic roots (`Exp509`) across `Herbal-A`, `Balneo`, and `Q20`.
  - Cleanly partitions into **`15` `Herbal_A_Specialist` (`ch, kch, tch, s, od, ko`), `25` `Q20_Specialist` (`ar, lk, lke, kee, eod, eeo`), `6` `Balneo_Specialist` (`ka, ke, ed, sa, so, lt`), and `22` `Codex_Universal` (`ai, sh, eo, ta, ee, da`)**.
  - Blind Odd→Even section-share replication: **Herbal-A `r = +0.9148 (p = 1.09e-27)`**, **Q20 `r = +0.8370 (p = 6.09e-19)`**, **Balneo `r = +0.7655 (p = 2.92e-14)`**.
- **`exp511_15_left_head_blocks_paired_line_position_shift_atlas.py`**: Controls out root identity (`n = 99` paired `[Left_A + Root_B]` vs standalone `[Root_B]`) to measure each Left-Head block's exact line-position shift.
  - Pooled shift across all `15` blocks is null (`-0.0337, p = 0.514`) **because the `15` left blocks split into two opposite directional grammatical poles** that replicate Blind Odd→Even at **`r = +0.8531 (p = 4.18e-4)`**:
    - **Pull-Early operators**: `ych (-0.432)`, `ysh (-0.426)`, `po (-0.381)`, `psh (-0.311)`.
    - **Neutral**: `o (-0.036, n = 32)`.
    - **Push-Late operators**: `r (+0.178, p = 0.016)`, `qo (+0.165)`, `c (+0.099)`.
- **`exp512_3block_stacked_compounds_left_root_right_anatomy.py`**: Audits `n = 1,268` (`3.66%` of prose) 3+-block stacked compounds `[Slot1 | Slot2 | Slot3]`.
  - Peaks **`2.3x` in Herbal-A (`5.72%`)** vs Balneo (`2.44%`) & Q20 (`2.64%`); stays line-position neutral (`0.484` vs 1-block `0.495`, `p = 0.209` null); and places the widest vocabulary and highest folio specificity in the **Middle root slot (`V = 132, IDF = 0.79b`)** vs Left (`121, 0.70b`) and Right (`120, 0.66b`). Zero historical plaintext words claimed.

![Figure 156 — 68 Standalone Roots Domain Map, 15 Left-Head Directional Shifts & 3-Block Stacked Compounds](../figures/fig156_exp510_512_68roots_domain_map_15left_shifts_and_3block_compounds.svg)


---

## 154. 14 Right-Core Push-Late Atlas, 22 Codex-Universal Roots Burstiness & Pure 68-Root Inline Grammar (`exp513`–`exp515`, `Fig. 157`, `v15.37.0`)

- **`exp513_14_right_core_blocks_paired_shift_and_selectivity_atlas.py`**: Mirror of `Exp511` on the `14` Right-Core blocks (`n = 121` paired `[Left_A + Right_B]` vs standalone `[Left_A]`).
  - Unlike Left-Head blocks (pooled zero), Right-Core blocks exert a **strong net Push-Late shift (`+0.0762, Wilcoxon p = 1.29e-5`)**, replicating **Blind Odd→Even at `r = +0.8112 (p = 0.00136)`**:
    - **Push-Late core**: `t (+0.210, p = 9.8e-4)`, `y (+0.186, p = 0.023)`, `ld (+0.184)`, `l (+0.165, n = 28, p = 7.45e-8)`.
    - **Pull-Early exception**: `e (-0.0752, n = 25, p = 0.00613)` with the widest left-partner entropy (`4.36b`, attaching to `ch, lch, sh`).
- **`exp514_22_codex_universal_roots_function_word_vs_content_audit.py`**: Audits the exact `22` `Codex_Universal` roots (`Exp510`) vs `46` Section-Specialists.
  - Universals cover significantly more folios (`48.56% vs 34.37%, IDF p = 0.00791`) and take wider neighbor contexts (`5.154b vs 4.810b, p = 0.01187`), **yet exhibit identical within-folio burstiness (`Fano 3.984 vs 3.999, p = 0.291`)**, with `12 / 22` strongly bursty and only `1 / 22` flat function-like. Blind Odd→Even replication: **burstiness `r = +0.9266 (p = 6.04e-10)`**, **line position `r = +0.8656 (p = 1.97e-7)`** — proving they are cross-domain content/process roots rather than flat function words.
- **`exp515_pure_68roots_inline_order_and_section_skeleton_grammar.py`**: Strips all outer affixes AND all Left-Head/Right-Core wrappers so every line becomes a pure sequence of `68` standalone roots.
  - Even wrapper-free, the `68` pure roots retain **strong blind-replicated inline position order (`Odd→Even r = +0.8062, p = 1.10e-16`; `Balneo vs Q20 r = +0.716`, `Herbal-A vs Q20 r = +0.537`)**, significant adjacent root-to-root excess MI (`+0.0563b, p = 0.0050`), and blind-replicated `25 × 25` transition PMI (`Odd→Even r = +0.4737, p = 2.78e-36`). Zero historical plaintext words claimed.

![Figure 157 — 14 Right-Core Push-Late Shifts, 22 Universal Roots Burstiness & Pure 68-Root Inline Grammar](../figures/fig157_exp513_515_14right_shifts_22universal_roots_and_pure68_order.svg)


---

## 155. Pure 68-Root 3-Zones, 4-Class Diagram Label Alignment & Historical 1-Line Grammar Showdown (`exp516`–`exp518`, `Fig. 158`, `v15.38.0`)

- **`exp516_pure_68roots_3zone_partition_and_within_line_repeat_audit.py`**: Partitions the `68` pure standalone roots into `25` Early (`sh, eo, ee, tch, sa, lke`), `30` Mid (`ai, ch, ka, ke, ed, te`), and `13` Late (`ta, da, ar, lk, s, lo`) with **`75.0%` exact Blind Odd→Even 3-zone agreement**. When the same pure root repeats inside one line, it shows a slight **adjacent `d = 1` echo attraction (`36.73%` vs `33.81%` null, `1.086x, p = 0.0066`)**.
- **`exp517_pure_68roots_vs_pharma_and_zodiac_diagram_labels_alignment.py`**: Aligns all 4 physical diagram label classes (`Pharma_Lf`, `Pharma_Lc`, `Zodiac_Lz`, `Balneo_Ln`) against the `68` pure prose roots.
  - All 4 classes draw **`64.4%–68.8%`** of their tokens from the exact `68` prose roots, sitting slightly mid/late in prose (`0.515–0.534` vs `0.460–0.484` absent) with **no Early-zone bias (`pooled r = +0.1936, p = 0.114` null)**.
- **`exp518_pure_68roots_inline_grammar_vs_latin_italian_and_chinese_prose.py`**: Benchmarks MS 408's wrapper-stripped pure `68`-root stream against `Top-68` roots of 4 authentic historical corpora on matched 1-line records:
  - **`MS408_Pure68_Roots`**: `pos_std = 0.118, OE_pos_r = +0.830, exMI = +0.061b, PMI_r = +0.560`.
  - **`#1 Latin_Macer_1Line_Verse_Top68` (`dist_4d = 1.175`)**: `pos_std = 0.169, OE_pos_r = +0.897, exMI = +0.281b, PMI_r = +0.542`.
  - **`#2 Latin_Apicius_1Line_Recipe_Top68` (`dist_4d = 1.376`)**: `pos_std = 0.197, OE_pos_r = +0.744, exMI = +0.153b, PMI_r = +0.552`.
  - Far closer than `#3 Old_Italian_Wrapped_Top68` (`3.101`, `OE_pos_r = -0.123`) and `#4 Chinese_Shennong_1Line_Herbal_Top68` (`4.236`, `OE_pos_r = +0.203`). Zero historical plaintext words claimed.

![Figure 158 — Pure 68-Root 3-Zones, 4-Class Diagram Labels & Historical 1-Line Showdown](../figures/fig158_exp516_518_pure68_3zones_diagram_labels_and_latin_1line_showdown.svg)


---

## 156. 520-Experiment Milestone: Blind Top-25 Root QAP vs Latin Macer/Apicius & 3 Latin Matches vs 3 Remaining Decipherment Walls (`exp519`–`exp520`, `Fig. 159`, `v15.39.0`)

- **`exp519_pure_top25_roots_vs_latin_macer_apicius_direct_qap_attack.py`**: Strict Odd-fit → Blind Even-holdout QAP alignment on double-centered, zero-diagonal `25 × 25` transition PMI matrices.
  - **Disjoint Positive Control (`Encrypted Macer`, PosW=4)**: `40.0%` Top-1 recovery (`10x` random), Blind PMI `z = +2.98 (p = 0.010)`.
  - **Target A (`MS408 Pure-25 vs Latin Macer`)**: `PosW = 4` gives **`z = +3.31 (p = 0.002)`**, and **even with ZERO position hint (`PosW = 0`) gives `z = +3.24 (p = 0.002)`**!
  - **Target B (`MS408 Pure-25 vs Latin Apicius`)**: `PosW = 4` gives **`z = +3.05 (p = 0.002)`**, and `PosW = 0` gives **`z = +2.07 (p = 0.016)`**!
  - **Negative Control (`MS408 Pure-25 vs Vitruvius Architecture`)**: **`z = -1.15 (p = 0.868)` NULL**.
- **`exp520_520exp_milestone_3layer_atomic_grammar_vs_latin_morphology_wall.py`** (**520-Experiment Milestone**): Consolidates MS 408's `97`-block (`94.21%` prose) 3-layer atomic grammar (`15` Left + `68` Roots + `14` Right) against authentic Medieval Latin:
  - **3 Exact Latin Matches**: (1) Word-internal `A->B` selectivity (`+0.927` vs Latin Prefix+Stem `+0.964`); (2) Pure-68 1-line position order (`+0.830` vs Macer `+0.897` / Apicius `+0.744`); (3) Pure-25 inline bigram PMI (`+0.560` vs Apicius `+0.552` / Macer `+0.542`).
  - **3 Remaining Decipherment Walls**: (4) Hard line-wrap reset (`-0.74%` excess MI retention vs Macer `15.78%` & Apicius `52.27%`); (5) Extreme `V95` vocabulary compression (`97` blocks vs Macer `1,024` [`10.6x`] & Apicius `417` [`4.3x`]); (6) Resulting many-to-one root compression blocking lossless 1:1 Latin word recovery. Zero historical plaintext words claimed.

![Figure 159 — 520-Experiment Milestone: Blind Top-25 Root QAP & 3 Latin Matches vs 3 Remaining Decipherment Walls](../figures/fig159_exp519_520_520exp_milestone_blind_qap_and_3matches_vs_3walls.svg)


---

## 157. 160-Figure Milestone: 3 Latin Compression Mechanisms, Zero Homonymy Drift & Top-25 QAP Role Inspection (`exp521`–`exp523`, `Fig. 160`, `v15.40.0`)

- **`exp521_latin_3compression_mechanisms_vs_ms408_97blocks_showdown.py`**: Applies 3 distinct many-to-one compression mechanisms to authentic Latin (`Macer + Apicius`) 1-line records:
  - **`#1 C3_Latin_97Code_Context_Notation` (`dist_4d = 2.269`)**: ONLY context-category clustering preserves BOTH 1-line position order (`+0.905`) AND adjacent bigram PMI (`+0.537` vs MS 408 `+0.596`).
  - **`#2 C1_Latin_2Char_Consonant_Abbrev` (`dist = 2.412`)** & **`#3 C2_Latin_7Class_Phonetic_Collapse` (`dist = 2.841`)**: Random consonant/phonetic collisions crush adjacent bigram PMI in half (`+0.303 / +0.298`). Uncompressed Latin (`V95 = 1,126`) is dead last (`2.868`).
- **`exp522_68_pure_roots_cross_section_context_homonymy_audit.py`**: Tests whether MS 408's `68` pure roots drift in neighbor context across sections (as expected under random homonymy):
  - **Refutes random homonymy**: MS 408 keeps **`7.3x` higher cross-section context stability** (`Herbal-A <-> Q20 cos = 0.736` vs within `0.767`, `gap = +0.031, p = 0.118`; `Balneo <-> Q20 cos = 0.805` vs within `0.744`) compared to Uncompressed Latin (`Macer <-> Apicius cos = 0.101, gap = +0.316, p = 4.77e-7`) and C1 Consonant-Compressed Latin (`cos = 0.216, gap = +0.239, p = 3.56e-10`).
- **`exp523_160fig_milestone_top25_qap_matched_pairs_role_anatomy.py`** (**160-Figure Milestone**): Inspects the exact `25` matched `(MS408_Root <-> Latin_Stem)` pairs from `Exp519`.
  - Macro 1-line zones align cleanly (`Early` maps `4/6` to Latin Connectors; `Late` maps `6/6` to Latin Nouns), but exact cross-corpus Macer↔Apicius role agreement is **`12 / 25` (`48.0%`) vs `10.84 / 25` random null (`p = 0.3616` NULL)** — confirming `Exp519` aligns macro 1-line flow of a coherent ~97-category notation, not 1:1 Latin translations. Zero historical plaintext words claimed.

![Figure 160 — 160-Figure Milestone: 3 Latin Compression Modes, Zero Homonymy Drift & Top-25 QAP Role Inspection](../figures/fig160_exp521_523_160fig_milestone_compression_homonymy_and_qap_roles.svg)


---

## 158. 68-Root Continuum Check, 1-Line Canonical Templates & 6-System 3-Gate Notation Showdown (`exp524`–`exp526`, `Fig. 161`, `v15.41.0`)

- **`exp524_68_pure_roots_unsupervised_family_clustering_and_replication.py`**: Clusters the `68` pure roots strictly on Odd folios (`K = 3..8`, peak silhouette `K* = 5` at `0.3415`), then tests Blind Even neighbor-vector cohesion.
  - Honest continuum result: `same-family Even cos = 0.5650` vs `diff-family = 0.5548` (`gap = +0.0102, p = 0.2927` NULL), confirming the `68` pure roots form a **smooth continuous spectrum** rather than discrete isolated islands (`Exp95`).
- **`exp525_97block_1line_template_grammar_and_entropy_compression.py`**: Encodes all `1,850` Blind Even prose lines into canonical Early (`E`) / Mid (`M`) / Late (`L`) run-length templates (zones learned strictly on Odd folios).
  - **`16` canonical templates cover `50%` of all Blind Even lines** (`65` cover `80%`); Top-50 template frequencies replicate **Blind Odd→Even at `r = +0.8642 (p = 6.30e-16)`**; real template entropy (`6.538b`) is significantly tighter than within-line shuffled null (`6.673b`, **`saved +0.135b, p = 0.0050`**); and **forward `E -> L` lines (`197`) outnumber reverse `L -> E` lines (`18`) by `10.94x`**.
- **`exp526_cross_system_notation_showdown_stability_pmi_and_reset.py`**: Benchmarks 6 real and formal systems on MS 408's 3-axis signature (Cross-Domain Context Stability, Top-25×25 Blind PMI, Line-Wrap Reset):
  - **`#1 C3_Latin_97Code_Notation` (`dist_3d = 0.917`)**: `cos = 0.574, PMI = +0.531, wrap = +21.5%` (closest to MS 408 `cos = 0.417, PMI = +0.535, wrap = -0.52%`).
  - Beats `#2 Latin_Uncompressed` (`1.196`), `#3 Formal_1Line_97Code` (`2.227`, too rigid), `#4 Timm_Schinner_2020` (`2.362`, too loose), and `#5 Real_Python_Code` (`3.585`). Zero historical plaintext words claimed.

![Figure 161 — 68-Root Continuum Check, 1-Line Canonical Templates & 6-System 3-Gate Notation Showdown](../figures/fig161_exp524_526_68root_continuum_1line_templates_and_6system_showdown.svg)


---

## 159. Section vs `P0` 1-Line Templates, Herbal-A `P0` Visual Null & Independent 1-Line Card Closure (`exp527`–`exp529`, `Fig. 162`, `v15.42.0`)

- **`exp527_1line_templates_by_section_and_paragraph_header_vs_body.py`**: Compares Blind Even 1-line `E/M/L` templates across sections and between paragraph-start (`P0`, `n = 340`) vs body (`n = 1,510`) lines.
  - **3/3 Section Specialization**: `Herbal-A vs Q20` (`JSD = 0.2914b, p = 0.0020`), `Balneo vs Q20` (`0.2565b, p = 0.0140`), `Herbal-A vs Balneo` (`0.2264b, p = 0.0020`).
  - **`P0 == Body` (Equal 1-Line Records)**: `JSD = 0.1851b (p = 0.5868` NULL), `E`-start `35.3% vs 38.3% (p = 0.322)`, `L`-end `30.3% vs 31.8% (p = 0.606)`.
- **`exp528_herbalA_header_line_templates_and_roots_vs_16d_visuals.py`**: Tests Herbal-A `P0` header-line pure-68 roots (`n = 82` folios) against 16D botanical visual descriptors.
  - Honest **NULL**: Mantel all `r = +0.0115 (p = 0.218)`, distant `|df| >= 10` `r = +0.0222 (p = 0.172)`, `0 / 80` BH-FDR `< 0.05` (`min q = 0.482`) — confirming visual grounding stays strictly on `w0` prefixes (`Exp468`/`Exp475`).
- **`exp529_independent_1line_card_latin_97code_3gate_closure_test.py`**: Formats authentic `C3 97-Code Latin Notation` as **independent 1-line cards** (100% intact within-line Latin word order, independent across lines):
  - Cuts 3D distance to MS 408 by **`-22.8%` (`1.336 -> 1.032`)** and closes the final gap (`line_wrap_retention`: `+19.98% -> -0.90%`, matching MS 408 `-1.52%`), outperforming Continuous Poem (`1.336`), Uncompressed Latin Cards (`1.561`), and Timm-Schinner (`3.796`). Zero historical plaintext words claimed.

![Figure 162 — Section vs P0 1-Line Templates, Herbal-A P0 Visual Null & Independent 1-Line Card Closure](../figures/fig162_exp527_529_section_p0_templates_visual_null_and_1line_cards.svg)


---

## 160. 530-Experiment Milestone: 1-Line Card Chaining, 1-Slot Minimal-Pair Substitutions & Q20 Starred-Paragraph Progression (`exp530`–`exp532`, `Fig. 163`, `v15.43.0`)

- **`exp530_530exp_milestone_pure68_1line_card_similarity_and_within_folio_clustering.py`** (**530-Experiment Milestone**): Measures pairwise Jaccard similarity of pure-68 1-line cards across `Herbal-A` (`n = 848`), `Balneo` (`701`), and `Q20` (`1,024`).
  - **3/3 Same-Folio Clustering**: `Herbal-A 1.175x (p = 1.06e-18)`, `Balneo 1.108x (p = 2.49e-30)`, `Q20 1.174x (p = 2.96e-97)`; near-duplicate cards (`Jaccard >= 0.50`) jump `1.5x–1.8x` within folios.
  - **3/3 Adjacent-Line Card Chaining**: Adjacent lines (`i, i+1`) share significantly more pure roots than non-adjacent lines on the **same folio** (`Herbal-A p = 0.0059`, `Balneo p = 1.52e-7`, `Q20 p = 0.00043`) despite hard character line-wrap reset!
- **`exp531_near_duplicate_1line_cards_1slot_substitution_paradigm_extractor.py`**: Extracts exact 1-slot minimal-pair substitutions `[L1, L2, X, R1] <-> [L1, L2, Y, R1]`:
  - Finds **`101` full-line `L=4..8` 1-slot pairs** and **`6,016` 4-gram minimal pairs** (led by `ka<->ke: 119`, `ch<->ka: 83`, `ed<->ke: 83`, `ai<->ch: 80`).
  - **Blind Odd→Even validation**: Odd-discovered substitute couples achieve massively higher Blind Even context cosine (`0.7539 vs 0.5458, Mann-Whitney p = 7.62e-102`).
- **`exp532_q20_star_paragraph_line_progression_first_vs_mid_vs_last_card.py`**: Audits `n = 231` Q20 starred paragraphs (`>= 3` lines):
  - Opening (`10.65w`) → Middle (`11.37w`) → short Closing (`6.66w`) cards show **3/3 significant vocabulary progression** (`Opening vs Middle JSD = 0.0773b, p = 0.0020`; `Closing vs Middle 0.0223b, p = 0.0040`; `Opening vs Closing 0.1068b, p = 0.0020`).
  - **Blind Odd→Even vertical root position across `n = 51` Q20 roots**: **`r = +0.5013 (p = 1.79e-4)`**. Zero historical plaintext words claimed.

![Figure 163 — 530-Experiment Milestone: 1-Line Card Chaining, 1-Slot Minimal-Pair Substitutions & Q20 Progression](../figures/fig163_exp530_532_530exp_milestone_card_chaining_substitutions_and_q20_progression.svg)


---

## 161. Vertical-Axis Orthogonality, Substitution Pairs Split & Shared Balneo↔Q20 Vertical Grammar (`exp533`–`exp535`, `Fig. 164`, `v15.44.0`)

- **`exp533_q20_opening_vs_closing_roots_vs_pharma_labels_and_herbal_map.py`**: Correlates Q20 vertical paragraph positions (`n = 51` roots) against 4 external axes:
  - **Independent 2nd Grammar Axis**: orthogonal to horizontal 1-line position (`r = -0.1109, p = 0.425`), `Pharma_Lf` (`-0.206, p = 0.135`), `Pharma_Lc` (`-0.223, p = 0.105`), and `Herbal-A` share (`+0.210, p = 0.128`).
- **`exp534_top20_1slot_substitution_pairs_synonym_vs_topic_contrast_audit.py`**: Audits Top-15 1-slot substitution couples (`Exp531`) across `n = 200+` folios:
  - Splits into **`9` Topic/Section Contrasts** (`ch<->ka shift=0.48`, `ed<->ke 0.40`, `ai<->ka 0.38`, `ed<->ka 0.41`) vs **`5` Co-Occurring Synonyms/Partners** (`ka<->ta all_r = +0.588, Q20 r = +0.458, shift = 0.03`; `ka<->ke shift = 0.03`) and `1` Independent Slot Mate.
- **`exp535_herbalA_and_balneo_paragraph_vertical_progression_vs_q20.py`**: Extends vertical paragraph progression (`>= 3` lines) across `Herbal-A` (`178` paras), `Balneo` (`87`), and `Q20` (`231`):
  - **3/3 short Closing lines & `Opening vs Closing JSD p = 0.002`**, AND **Balneo (`Scribe 2`) & Q20 (`Scribe 3`) share the EXACT SAME vertical opening & closing pure roots (`cross-section r = +0.5514, p = 0.00019, n = 41`)**, whereas Currier-A `Herbal-A` shows no vertical root gradient (`Odd→Even r = +0.033, p = 0.837` NULL). Zero historical plaintext words claimed.

![Figure 164 — Vertical-Axis Orthogonality, Substitution Pairs Split & Shared Balneo<->Q20 Vertical Grammar](../figures/fig164_exp533_535_vertical_axis_substitutions_and_balneo_q20_grammar.svg)


---

## 162. 165-Figure Milestone: Line-0 Confound Control, Zero-Shot Codex Transfer & 2D Grammar vs Authentic Latin *Macer* (`exp536`–`exp538`, `Fig. 165`, `v15.45.0`)

- **`exp536_shared_balneo_q20_opening_vs_closing_roots_gallows_and_affix_atlas.py`**: Dissects `Exp535`'s `Balneo <-> Q20` vertical grammar (`r = +0.5514, p = 1.87e-4`) via a strict Line-0 removal confound control.
  - **Line-0 Removed (`Lines 1..N` only)**: correlation collapses to **`r = +0.0522 (p = 0.759` NULL, `n = 37`)**!
  - Strongest morphological drivers of vertical position: **`qo-` prefix (`r = -0.5608, p = 1.4e-4`)**, `k/t` gallows (`-0.359, p = 0.021`), `-edy` (`-0.345, p = 0.027`); Top-6 Opening Roots are `fch, pch, pa, tsh, ted, to` vs Closing `ea, sa, so, lo, yk, ar` — proving a sharp **2-stage `[Line-0 Header] -> [Homogeneous Body]`** architecture.
- **`exp537_herbalB_and_astro_paragraph_vertical_progression_transfer.py`**: Freezes the `Balneo + Q20` vertical root vector and tests strictly zero-shot on unseen sections:
  - **`Unseen_Other_Prose` (`n = 104` Cosmo/Pharma/Astro paragraphs)**: **`r = +0.5843 (p = 4.35e-6, n = 53 roots)`**!
  - **`Unseen_Herbal_B` (`n = 63` paragraphs)**: **`r = +0.3386 (p = 0.0186, n = 48 roots)`**!
  - **`Contrast_Herbal_A` (`n = 178` Currier-A paragraphs)**: `r = +0.2113 (p = 0.163` NULL).
- **`exp538_165fig_milestone_latin_macer_apicius_paragraph_vertical_progression_benchmark.py`** (**165-Figure Milestone**): Benchmarks authentic 11c Latin *Macer Floridus* (`76` multi-line chapters) on the exact same 2D test:
  - **`Authentic_Latin_Macer`**: Vertical Odd→Even **`r = +0.6059 (p = 4.38e-8)`**, Vertical-vs-Horizontal **`r = +0.012` (orthogonal!)**, Opening-vs-Closing JSD **`0.5549b (p = 0.002)`** (vs shuffled null `r = -0.233, p = 0.565`). Matches MS 408's 2D orthogonality, whereas MS 408's vertical shift concentrates specifically on Line 0 (`Exp536`). Zero historical plaintext words claimed.

![Figure 165 — 165-Figure Milestone: Line-0 Dissection, Zero-Shot Codex Transfer & 2D Grammar vs Authentic Latin Macer](../figures/fig165_exp536_538_165fig_milestone_line0_dissection_zeroshot_and_macer_2d.svg)


---

## 163. Line-0 Own-Body Preview, Full-Line Header Mode & Paragraph-Final vs Line-Final Marker Audit (`exp539`–`exp541`, `Fig. 166`)

Building directly on the 2-stage `[Line-0 Header] -> [Homogeneous Body]` architecture established in `Exp536`–`Exp538`, we test what Line 0 actually does, whether its special grammar is confined to Word 0 (drop-cap) or spans the entire line, and whether the short paragraph-closing line carries a dedicated closer:

1. **Line-0 Header Previews Its Own Paragraph Body Above Same-Folio Peers (`exp539`)**:
   - Across `468` Currier-B/Other-Prose paragraphs with at least one same-folio peer paragraph, Line 0's pure-root vector matches its **own paragraph body (`cos = 0.3661`)** significantly better than **other paragraph bodies on the exact same folio (`0.3289`, `delta = +0.0372, Wilcoxon p = 3.67e-8`; blind Odd `+0.0335`, Even `+0.0413`)**. The effect peaks in **Q20 Starred Recipes (`n = 231`: `0.3806 vs 0.3273`, `delta = +0.0533, p = 1.10e-8`, raw words `p = 0.00158`)** and `Other_Prose` (`+0.0301, p = 0.048`).
   - Crucially, **Top-6 Opening Roots (`fch, pch, pa, tsh, ted, to`)** repeat in their own body only **`13.1%`** of the time (vs `12.5%` in same-folio peers — Line-0-dedicated framing markers!), whereas the **Other-62 Pure Roots** on Line 0 repeat in their own body **`57.3%`** of the time (vs `53.6%` in same-folio peers — topic preview!).
2. **Word-0 Removal Confound Control Proves Full-Line Header Mode (`exp540`)**:
   - Removing **Word 0** of Line 0 completely STILL preserves the cross-scribe `Balneo<->Q20` vertical root correlation (**`r = +0.5135, p = 0.00070, n = 40`** vs full `+0.5514`).
   - Dissecting all 4 intra-line slots shows that **`p/f`-gallows** are enriched not only on Word 0 (`60.69% vs 1.97%`, `30.9x`), but across **every remaining slot of Line 0**: Early `w1..2` (`14.1x`), Mid (`18.2x`), and Final Word (`17.0x`) — pooling across `Words 1..end` to **`15.86% vs 0.92%` (`17.26x, p = 2.02e-306`; blind Odd `13.89x`, Even `22.86x`)**. Likewise, **Top-6 Opening Roots** stay **`8.18x`** enriched across `Words 1..end` (`9.86% vs 1.21%, p = 6.13e-136`). Thus Line 0 is a **full-line Header Mode**, not a drop-cap first word!
3. **Paragraph-Final Word vs Body Line-Final Word Dissociation (`exp541`)**:
   - Comparing `485` paragraph-final words against `1,752` body line-final words reveals a sharp, blind-replicating split (`ending JSD = 0.0720 bits, perm p = 0.002`; **Odd→Even ending enrichment `r = +0.6052, p = 0.00365`**).
   - Surprisingly, **`-m` (`-am`) DROPS by `2.4x`** at paragraph end (**`8.66% vs 20.43%`, `0.424x, p = 3.19e-9`**; `-am 7.01% vs 17.01%, p = 6.32e-8`), while paragraph-final words are longer (`5.46 vs 4.50` chars) and surge in **`-y` (`50.31% vs 38.41%, p = 3.13e-6`)**, **`-edy` (`13.20% vs 7.08%, 1.86x, p = 2.61e-5`)**, and **`-in` (`17.53% vs 10.27%, 1.71x, p = 1.75e-5`)**. Combined with `Exp48` (`8.84%` on short closing lines) and `Exp65` (no physical right-margin squeeze, `p = 0.898`), this proves `-m/-am` is specifically a **non-paragraph-final / continuing line-end marker** (`20.4%` when another line follows vs `8.7%` at paragraph end and `~1%` mid-line), NOT a paragraph closer, while a length-matched closing-interior control still shows a small residual shift (`JSD = 0.0153 bits, p = 0.002`; `0` historical plaintext words claimed).

![Figure 166 — Line-0 Own-Body Preview, Word-0 Removal Control & Paragraph-Final vs Line-Final Marker Audit](../figures/fig166_exp539_541_line0_preview_word0_removal_and_closing_marker.svg)


---

## 164. Length-Matched Continuing `-m` Marker, Line-0 `p/f` Stripping Null & Top-6 Framing Root Body Typology (`exp542`–`exp544`, `Fig. 167`, `v15.47.0`)

Following prior-experiment lineage verification (`src/check_prior_experiments.py` against `Exp30`, `Exp48`, `Exp65`, `Exp121`, `Exp294`, `Exp320`, `Exp447`, `Exp470`, `Exp539`–`Exp541`), we run three strict confound-controlled follow-ups:

1. **Exact Word-Count Length-Matched Continuing vs Paragraph-Final `-m` Marker (`exp542`)**:
   - In `Exp541`, continuing body lines were longer (`10.06` words) than paragraph-final lines (`6.46` words), leaving line length as a potential confound. Stratifying all `739` prose paragraphs (`>= 2` lines) by **exact word count (`3..14` words)** shows that in **Currier-B / Other prose**, continuing line-ends STILL carry `-m` at **`1.78x` the odds** of length-matched paragraph-final lines (**Mantel-Haenszel pooled `OR = 1.78`, `CMH chi2 = 8.763, p = 0.00307`**, `7/9` strata continuing > final; blind Odd `OR = 1.52`, Even `OR = 1.986, p = 0.00963`).
   - Moreover, within continuing lines `-m` rises steeply with line word count (**`Spearman r = +0.9441, p < 1e-5`**, from `4.76%` at 3 words to `29.05%` at 13 words), whereas within paragraph-final lines it is flat (`r = +0.2594, p = 0.500` NULL). In **Herbal-A (Currier A)** the stratified effect is NULL (`MH OR = 0.562, p = 0.078`). Combined with `Exp65` (physical right-margin slack null `p = 0.898`), `-m` is confirmed as a genuine Currier-B continuing-line-end marker.
2. **Line-0 `Words 1..end` `p/f` Gallows Stripping vs Own-Body Echo (`exp543` — Honest Null / Falsification)**:
   - `Exp540` showed `p/f`-gallows are `17.3x` enriched across `Line-0 Words 1..end`, and `Exp539` showed Line-0 pure roots preview their own body (`p = 3.7e-8`). Testing the hypothesis that `Line-0 Words 1..end` `p/f` words (`n = 793`) are merely ordinary own-body words wearing a `p/f` header wrapper yields a clean **falsification**: minimal `p/f` collapse to attested non-Line-0 words (`63.93%`) is **LOWER** than the symmetric `Body k/t` control (`69.65%`, `Fisher OR = 0.772, p = 0.0009`), and collapsed bases do **NOT** echo in their own paragraph body above same-folio peers (`n = 283` paragraphs: `16.26% vs 14.61%`, `Wilcoxon p = 0.692`, `1,000x within-folio perm p = 0.2088` NULL). Thus `Line-0` `p/f` words form a distinct header lexicon, while own-body topic preview (`Exp539`) is carried by non-`p/f` roots.
3. **Line-0 Top-6 Framing Roots (`fch, pch, pa, tsh, ted, to`) vs Paragraph Body Typology (`exp544` — Honest Partial)**:
   - Respecting `Exp320`'s null (`Word-0` gallows vs Q20 archetypes `p = 0.616`, retained here as an internal negative control), we test whether the dominant `Line-0 Words 1..end` Top-6 framing root predicts paragraph body pure-root distribution (`n = 485` Currier-B/Other paragraphs, `40` body pure roots).
   - Across `ALL_CurrierB_Other`, grouping paragraphs by dominant Top-6 framing root achieves statistically significant within-section body cohesion (**`within-label JSD = 0.19551` vs null `0.19704`, `1,000x perm p = 0.001`**) and blind `Odd -> Even` nearest-centroid accuracy above permutation chance (`acc = 0.2284, 500x perm p = 0.024`, though effect size is tiny and below the `NONE`-majority baseline `0.4784`). By contrast, paragraph length is completely **NULL** (`lines Kruskal p = 0.493`, `tokens p = 0.631`), `Q20_only` is borderline (`cohesion p = 0.0939`), and the `Exp320` Word-0 gallows comparator fails blind `Odd -> Even` (`p = 0.407` NULL). Zero historical plaintext words claimed.

![Figure 167 — Length-Matched -m Marker, Line-0 p/f Stripping Null & Top-6 Framing Root Body Typology](../figures/fig167_exp542_544_length_matched_m_pf_stripping_null_and_top6_typology.svg)


---

## 165. Line-0 Non-`p/f` Preview Dissociation, Length-Matched `-m` Next-Line Coupling & Within-Folio Dispersion Null (`exp545`–`exp547`, `Fig. 168`, `v15.48.0`)

Following prior-experiment lineage verification (`src/check_prior_experiments.py` against `Exp13`, `Exp65`, `Exp121`, `Exp314`, `Exp517`, `Exp524`, `Exp533`, `Exp539`, `Exp542`, `Exp543`):

1. **Line-0 Non-`p/f` vs `p/f` Own-Body Preview Dissociation & Pharma `Lf` Bridge (`exp545`)**:
   - Splitting Line 0 into **non-`p/f` tokens (`n = 466` paragraphs)** vs **`p/f`-only tokens (`n = 307`)** proves that `Exp539`'s own-body preview lives **100% in the non-`p/f` words (`cos 0.3755 vs 0.3384, delta = +0.0370, Wilcoxon p = 3.85e-7`; Odd `+0.0316`, Even `+0.0432`; excluding Top-6 `+0.0371, p = 7.92e-7`)**, whereas `p/f`-only Line-0 tokens are **NULL (`0.0852 vs 0.0790, p = 0.596`)**, independently confirming `Exp543`.
   - Per-root preview lift does NOT form a fixed Odd→Even ranking (`r = +0.122, p = 0.454` NULL) and does NOT enrich Pharma `Lf` labels (`r = +0.227, p = 0.117` NULL; Fisher `p = 0.542`).
2. **Length-Matched Continuing `-m` vs Non-`-m` Line Anatomy & Next-Line Coupling (`exp546`)**:
   - Across `1,323` exact length-matched (`8..12` words) continuing body lines (`272` `-m` vs `1,051` non-`-m`), `-m`-ending lines differ significantly in their **interior pure-68 roots (excluding the final word)**: **`JSD = 0.00881 bits, 500x length-stratified perm p = 0.008`**, and the root-by-root enrichment **replicates blind Odd→Even (`r = +0.3561, p = 0.0241`)**.
   - Crucially, even though character-level `Ending -> Onset` domino resets across line breaks (`Exp13`), an `-m`-ending line significantly shifts the **NEXT line's opening `w0` prefix (`JSD = 0.01925 bits, 500x perm p = 0.004`)** and is followed by slightly longer next lines (`9.33 vs 8.94` words, `MW p = 0.0118`; penultimate-line effect borderline `OR = 1.30, p = 0.082`).
3. **Within-Folio Paragraph-to-Paragraph Dispersion Decomposition (`exp547` — Honest Null)**:
   - On `67` multi-paragraph Currier-B/Other folios (body lines `1..N` only), `40/56` pure-68 roots exceed Poisson-null `1.0` (`median = 1.103`), yet the root-level switching ranking fails blind Odd→Even replication (**`r = -0.032, p = 0.833` NULL**) and Q20↔Balneo agreement (`r = -0.032, p = 0.871` NULL). Nearly all 68 roots participate mildly and interchangeably rather than splitting into a fixed topic-only subset (`0` historical plaintext words claimed).

![Figure 168 — Line-0 Non-p/f Preview, Length-Matched -m Next-Line Coupling & Within-Folio Paragraph Dispersion](../figures/fig168_exp545_547_nonpf_preview_m_nextline_and_para_dispersion.svg)


---

## 166. 550-Experiment Milestone: `-m` → Next-Line `qo-` Drop, Line-0 `p/f` Lexicon & 4-Channel Within-Folio Paragraph Split (`exp548`–`exp550`, `Fig. 169`, `v15.49.0`)

Following prior-experiment lineage verification (`src/check_prior_experiments.py` against `Exp13`, `Exp294`, `Exp317`, `Exp457`, `Exp464`, `Exp511`, `Exp513`, `Exp540`, `Exp542`, `Exp543`, `Exp545`–`Exp547`):

1. **`-m` Line-End → Next-Line `w0` Prefix Dissection (`exp548`)**:
   - Dissecting `Exp546`'s next-line shift across `1,323` length-matched (`8..12w`) continuing lines reveals a sharp, surgical **`2.5x` avoidance of `[-m] -> [newline] -> [qo-]`** (`8.46% vs 18.84%, Fisher OR = 0.398, p = 2.33e-5`), with no corresponding `qo-` bias on the line's own `w0` and a non-significant dip in `Exp464`'s clockwise flowchart (`50.0% vs 72.7%, p = 0.117`).
2. **Line-0 Distinct `p/f` Header Lexicon Anatomy (`exp549`)**:
   - Inside Line 0 (`n = 485` paragraphs), `p`-words sit significantly **earlier (`mean pos 0.414`, `29.8%` at Word 0)** than `f`-words (`0.513`, `9.7%` at Word 0; `MW p = 5e-5`, `Word-0 OR = 3.96, p < 1e-10`).
   - `Balneo` and `Q20` share a highly standardized `Line-0` `p/f` lexicon (**`cos = 0.862, Spearman r = +0.450, p = 0.00355`**; blind Odd→Even `r = +0.464, p = 0.00255`; top stems `pch, pa, cph, fch, po`), and `p/f` stems selectively co-occur with specific non-`p/f` pure roots on the same Line 0 (**`MI = 0.1395b vs null 0.1068b, 500x perm p = 0.002`**).
3. **550-Experiment Milestone — 4-Channel Within-Folio Paragraph Differentiation (`exp550`)**:
   - Splitting each paragraph's body lines (`1..N`) into even vs odd lines across `468` multi-paragraph Currier-B/Other paragraphs proves that same-folio paragraphs are strongly distinct across **ALL 4 channels**: **68 pure roots (`0.454 vs 0.399, +0.055, p = 1.13e-9`)**, **29 modifiers (`0.418 vs 0.363, +0.055, p = 2.12e-6`)**, **2-root bigrams (`1.503x, p = 0.042`)**, and **raw words (`1.280x, p = 1.78e-8`)**. As with `Exp547`, the 29 modifiers' switching rank is NULL Odd→Even (`p = 0.209`), confirming flexible whole-inventory encoding (`0` historical plaintext words claimed).

![Figure 169 — 550-Experiment Milestone: -m -> Next qo- Drop, Line-0 p/f Lexicon & 4-Channel Paragraph Split](../figures/fig169_exp548_550_550exp_milestone_m_qo_drop_pf_lexicon_and_4channel_split.svg)


---

## 167. 170-Figure Milestone: 5-Ending → Next `qo-` Ladder, Section `p/f` Split & Complementary 68-Root + 29-Modifier Retrieval (`exp551`–`exp553`, `Fig. 170`, `v15.50.0`)

Following prior-experiment lineage verification (`src/check_prior_experiments.py` against `Exp13`, `Exp283`, `Exp294`, `Exp431`, `Exp542`, `Exp546`–`Exp550`):

1. **Scope, 5-Ending Ladder & Cross-Section Audit of `[-m] -> [newline] -> [qo-]` Avoidance (`exp551`)**:
   - The `qo-` drop after `-m` holds in **all 4/4 Currier-B/Other sections** (`Q20 OR=0.505`, `Balneo 0.538`, `Herbal_B 0.567`, `Other_Prose 0.452`) and replicates blind in both **Odd (`OR = 0.482, p = 0.018`)** and **Even (`OR = 0.325, p = 0.00035`)**.
   - Across all 5 major line-final endings, next-line `w0` `qo-` forms a blind-replicating ladder (`-m 8.46% < -n 13.25% < -y 19.43% < -l 19.88% < -r 22.64%`, **Odd→Even `r = +0.900, p = 0.037`**). Spatially, the effect peaks at next-line `w0` (`p = 2.33e-5`), leaks mildly into next-line interior (`14.74% vs 17.58%, p = 0.020`), and is **NULL on the `-m` line's own interior (`19.02% vs 20.67%, p = 0.237`)**.
2. **Line-0 `p`-Only vs `f`-Only Functional Dissection (`exp552`)**:
   - Line-0 `f`-share shows a dramatic section split (**`chi2 = 33.08, p = 3.1e-7`**): `Herbal_B` uses **`35.12%` `f`** (`2.2x` higher than `Q20 16.16%` and `Balneo 16.15%`; `Other_Prose 26.58%`).
   - Within the same section, however, `P_ONLY` (`n = 240`) vs `F_ONLY` (`n = 27`) paragraphs show **NULL** difference in body pure-68 roots (`perm p = 0.525`) and paragraph length (`p = 0.385`), and only borderline difference in same-Line-0 non-`p/f` partners (`p = 0.080`).
3. **170-Figure Milestone — Complementary Independence of `68` Pure Roots vs `29` Modifiers (`exp553`)**:
   - Across `468` multi-paragraph Currier-B/Other paragraphs (body lines `1..N`), `68`-root lift and `29`-modifier lift correlate only weakly (**`r = +0.1437, p = 0.00184`**, `R^2 ~ 2%`).
   - Combining both channels lifts within-folio Top-1 own-paragraph retrieval to **`32.05%`** (**Odd `32.66%` / Even `31.36%`**), beating `68` pure roots alone (`29.49%`), `29` modifiers alone (`27.99%`), and random chance (`19.87%`) in both halves (`0` historical plaintext words claimed).

![Figure 170 — 170-Figure Milestone: 5-Ending -> Next qo- Ladder, Section p/f Split & Complementary Retrieval](../figures/fig170_exp551_553_170fig_milestone_m_qo_ladder_pf_section_and_complementary_retrieval.svg)


---

## 168. `-m` Template Null, 2x2 Scribe-Controlled Herbal-B `f`-Header Proof & 4-Layer Paragraph Retrieval Ablation (`exp554`–`exp556`, `Fig. 171`, `v15.51.0`)

Following prior-experiment lineage verification (`src/check_prior_experiments.py` against `Exp13`, `Exp27`, `Exp31`, `Exp525`, `Exp539`, `Exp545`, `Exp549`–`Exp553`):

1. **`-m` Next-Line 1-Line Template & Continuity Audit (`exp554` — Honest Null/Borderline)**:
   - On `1,323` length-matched (`8..12w`) continuing lines, `-m` does NOT significantly switch the next line's 1-line canonical template (`JSD = 0.0207b, perm p = 0.0579`; switch rate `97.8% vs 97.2%, p = 0.679`) or alter line-to-next-line root cosine (`0.321 vs 0.345, p = 0.158`), localizing `Exp551`'s forward effect specifically to `w0` `qo-`.
2. **2x2 Davis Scribe × Genre Control on Herbal-B's Line-0 `f`-Header Surge (`exp555`)**:
   - Holding **Scribe 2** constant: `Herbal_B (S2)` uses **`33.96%` `f`** vs `Balneo (S2)` **`16.15%`** (**`Fisher OR = 2.67, p = 0.00105`**).
   - Holding **Scribe 3** constant: `Herbal_B (S3)` uses **`52.17%` `f`** vs `Q20 (S3)` **`16.14%`** (**`Fisher OR = 5.67, p = 0.00013`**).
   - Holding **Genre (`Herbal_B`)** constant: `S2 (34.0%)` vs `S3 (52.2%)` is non-significant (`p = 0.152`), proving Herbal-B's `f`-header convention is **100% genre / source-text driven**, not a scribal habit.
3. **4-Layer Within-Folio Paragraph Retrieval Ablation (`exp556`)**:
   - Across `468` multi-paragraph Currier-B/Other paragraphs (chance `19.87%`), **Outer Affixes ALONE (`32.69%`, Odd `32.66%` / Even `32.73%`, `Wilcoxon p = 8.59e-17`)** rank **#1** among all single layers — beating `68` pure roots (`29.49%`), `29` modifiers (`27.99%`), and `Line-0` non-`p/f` (`20.51%`). Combining all 3 body layers (`Roots + Mods + Affixes`) reaches **`33.55%`** (`Odd 32.66%` / `Even 34.55%`, `p = 2.66e-15`; `0` historical plaintext words claimed).

![Figure 171 — -m Template Null, 2x2 Scribe-Controlled Herbal-B f-Header & 4-Layer Paragraph Retrieval](../figures/fig171_exp554_556_m_template_null_herbalB_genre_f_and_4layer_ablation.svg)


---

## 169. Suffix-Driven Blind Switching Hierarchy, Herbal-B `f`-Lexicon & External Latin/Diagram Showdown (`exp557`–`exp559`, `Fig. 172`, `v15.52.0`)

Following prior-experiment lineage verification (`src/check_prior_experiments.py` against `Exp538`, `Exp549`, `Exp550`, `Exp552`, `Exp553`, `Exp555`, `Exp556`):

1. **Prefix vs Suffix Dissection & Per-Affix Switching Hierarchy (`exp557`)**:
   - Splitting `Exp556`'s #1 channel proves **Suffixes ONLY (`32.69%`, Odd `31.45%` / Even `34.09%`, `Wilcoxon p = 7.75e-13`)** beat Prefixes ONLY (`28.63%`) and 68 Pure Roots (`29.49%`).
   - Crucially, unlike 68 pure roots (`Exp547 p = 0.833`) and 29 modifiers (`Exp550 p = 0.209`), the per-affix within-folio paragraph-switching dispersion rank **replicates blind Odd→Even (`r = +0.6510, p = 0.00103, n = 22`)**, led by **`S:m` (`2.02`), `S:ey` (`1.63`), `S:n` (`1.61`), `S:edy` (`1.51`), `S:or` (`1.39`), `S:ol` (`1.35`)** vs constant `P:ch` (`0.90`), `S:r` (`0.88`), `S:am` (`0.84`).
2. **Herbal-B Genre-Driven Line-0 `f`-Header Vocabulary (`exp558`)**:
   - Herbal-B's Line-0 `f`-tokens are `54.2%` Herbal-B-exclusive and `44.1%` shared with `Q20+Balneo` (`cos = 0.642` vs `Herbal_A 0.536`, overlap `p = 0.345`), centered on `fch / efch / ef / fa`.
3. **External Decipherment Probe (`exp559` — Authentic Latin & Physical Diagram Showdown)**:
   - Running the exact same within-page split-half retrieval on authentic Medieval Latin proves **Content Stems CRUSH Inflections** in both **11c *Macer Floridus* (`34.2% vs 25.0%`, `Affix/Stem = 0.462x`)** and ***Apicius* Recipes (`41.2% vs 23.5%`, `0.250x`)** — the exact opposite of MS 408 (`1.333x`).
   - Bridging `Exp557`'s top prose-switching suffixes to physical diagram labels (`@Lf` plants, `@Lc` jars, `@Lz` zodiac) reveals that **`S:edy` (`0.00% @Lf / 0.00% @Lc`) and `S:ey` (`1.21% @Lf / 0.00% @Lc`)** are virtually absent from physical object labels (`r = -0.374, p = 0.154`), proving MS 408's dominant paragraph-switching suffixes are **prose-only operational predicates**, not concrete object nouns (`0` historical plaintext words claimed).

![Figure 172 — Suffix Switching Hierarchy, Herbal-B f-Lexicon & External Latin/Diagram Showdown](../figures/fig172_exp557_559_suffix_switching_herbalB_f_and_external_latin_showdown.svg)


---

## 170. 560-Experiment Milestone: Within-Folio Suffix Trade-Offs, Line-0 Suffix Preview & External *Apicius*/Visual Probe (`exp560`–`exp562`, `Fig. 173`, `v15.53.0`)

Following prior-experiment lineage verification (`src/check_prior_experiments.py` against `Exp302`, `Exp538`, `Exp539`, `Exp545`, `Exp556`, `Exp557`, `Exp559`):

1. **560-Experiment Milestone — Folio-Centered Suffix-Register Trade-Off Matrix (`exp560`)**:
   - Across `456` folio-centered Currier-B/Other paragraphs (body lines `1..N`), the 15-pair trade-off matrix among `-edy, -ey, -or, -ol, -in, -y` **replicates blind Odd→Even (`r = +0.5893, p = 0.0208`)**.
   - Specifically, `-edy` and `-ey` trade off negatively inside the same folio (**`r = -0.1593, p = 0.00064`**), holding in BOTH **`Q20 (r = -0.198, p = 0.0025)`** and **`Balneo (r = -0.327, p = 0.0024)`**, alongside `-edy vs -in` (`r = -0.184, p = 8.1e-5`) and `-ey vs -y` (`r = -0.163`).
2. **Line-0 Suffix Preview of Own-Body Suffix Register (`exp561`)**:
   - Line-0 outer suffixes preview own-body outer suffixes above same-folio peers (**`cos 0.5943 vs 0.5629, delta = +0.0315, Wilcoxon p = 5.98e-7`; Odd `+0.0312` / Even `+0.0317`**), driven by non-`p/f` words (`p = 3.42e-6`) while `p/f`-only suffixes (`p = 0.078`) and `p/f` stem classes (`Kruskal p = 0.299`) are null.
3. **External Decipherment Probe (`exp562` — Authentic Latin Verb/Noun Trade-Off & Physical Illustration Bridge)**:
   - MS 408's folio-centered `-edy/-ey` vs `-or/-ol` trade-off (**`r = -0.2054, p = 9.82e-6`**) mirrors authentic ***Apicius* Recipes' Verb-vs-Noun trade-off (`r = -0.6460, p = 3.68e-5`)** rather than 11c *Macer* verse (`r = -0.063, p = 0.589` NULL).
   - By contrast, the targeted physical illustration test on `19` Balneo folios (`blue_pigment p = 0.383`, `total_illustration p = 0.943`) and `24` Herbal-B folios (`green_foliage p = 0.777`, `root_to_canopy p = 0.388`) is **NULL** (`0` historical plaintext words claimed).

![Figure 173 — 560-Experiment Milestone: Suffix Trade-Offs, Line-0 Suffix Preview & External Apicius/Visual Probe](../figures/fig173_exp560_562_560exp_milestone_suffix_tradeoff_line0_preview_and_apicius_probe.svg)


---

## 171. Same-Stem `-edy` vs `-ey` Minimal Pairs, `-edy` vs `-in` Paragraph Dissection & Torture-Tested `6! = 720` Latin Bijection (`exp563`–`exp565`, `Fig. 174`, `v15.54.0`)

Following prior-experiment lineage verification (`src/check_prior_experiments.py` against `Exp431`, `Exp480`, `Exp482`, `Exp483`, `Exp541`, `Exp560`, `Exp562`):

1. **Same-Stem `-edy` vs `-ey` Minimal-Pair Anatomy (`exp563`)**:
   - Across all `24` Currier-B/Other same-stem minimal pairs (`>= 15` occ each; `chedy/chey`, `shedy/shey`, `qokeedy/qokeey`, `okeedy/okeey`, etc.), `-edy` sits **systematically later in the line (`20/24` pairs, `mean +0.0601, Wilcoxon p = 0.00011`; Odd `+0.057` / Even `+0.076`)**, attracts a following `qo-` word **more strongly (`18/24` pairs, `+8.48 pp, p = 0.00109`)**, and occurs more often at line-end (`20/24, +3.2 pp, p = 0.00137`).
2. **`-edy`-Dominant vs `-in`-Dominant Same-Folio Paragraphs (`exp564`)**:
   - Splitting `456` folio-centered paragraphs by `-edy - -in` shows sharp divergence in **body pure-68 roots (`JSD = 0.0209b, 500x within-folio perm p = 0.002`; blind Odd→Even root log-OR `r = +0.4433, p = 0.00417`)** and `qo-` prefix rate (`17.91% vs 14.60%, MW p = 0.00039`), with zero difference in paragraph length (`p = 0.512`) or Line-0 `p/f` rate (`p = 0.746`).
3. **Torture-Tested `6! = 720` Bijection to Authentic Latin Inflections (`exp565` — `Exp482` Safeguard Protocol)**:
   - Applying strict zero-diagonal, iterative double-centering, blind Odd→Even permutation freezing, and negative controls reveals that MS 408's 6-suffix transition matrix (`Odd<->Even self r = +0.8411`) aligns significantly on blind Even with ***Apicius* Recipes (`r = +0.5422, rank 9/720, p = 0.0125`)**, **11c *Macer* Verse (`r = +0.5467, rank 4/720, p = 0.00556`)**, **AND *Vitruvius* Architecture NegCtrl (`r = +0.5458, rank 8/720, p = 0.0111`)** equally — mapping `-edy -> VERB` and `-or -> NOUN` across all three! The negative control thus proves the alignment captures **generic Latin Verb/Noun syntactic flow**, NOT recipe-only specificity (`0` historical plaintext words claimed).

![Figure 174 — Same-Stem -edy vs -ey Pairs, -edy vs -in Paragraphs & Torture-Tested 720-Perm Latin Bijection](../figures/fig174_exp563_565_edy_ey_pairs_edy_in_dissection_and_720perm_latin_bijection.svg)


---

## 172. Suffix-Disjoint `-edy/-in` Control, `-edy/-ey` Left-Context Self-Chains & Shuffled-720 Refutation + Physical Label Anchor (`exp566`–`exp568`, `Fig. 175`, `v15.55.0`)

Following prior-experiment lineage verification (`src/check_prior_experiments.py` against `Exp306`, `Exp388`, `Exp424`, `Exp482`, `Exp517`, `Exp563`–`Exp565`):

1. **Strict Suffix-Disjoint Control on `EDY_HIGH` vs `IN_HIGH` Paragraphs (`exp566` — Honest Partial Refinement)**:
   - Excluding ALL tokens ending in `-edy` or `-in` from `Exp564`'s `456` folio-centered paragraphs proves that surrounding disjoint tokens STILL shift significantly in **pure-68 root JSD (`0.00934b, within-folio perm p = 0.0020`)** and **`qo-` prefix rate (`16.59% vs 13.20%, MW p = 8.50e-4`)**.
   - However, the individual disjoint root ranking narrows to **NULL on blind Odd→Even (`r = +0.212, p = 0.188`)** and **Q20↔Balneo (`r = -0.092, p = 0.572`)**, showing that `Exp564`'s `r = +0.443` was largely carried by roots directly hosting `-edy/-in` (`ed, keed, ai`), while surrounding disjoint tokens shift mainly in `qo-` and folio-local vocabulary.
2. **Section-by-Section Invariance & Left-Context Self-Chains on `24` `-edy` vs `-ey` Minimal Pairs (`exp567`)**:
   - Across all `24` Currier-B/Other same-stem pairs, `-edy` and `-ey` exhibit **massive sticky left-context self-chaining**: `-edy` is preceded by another **`-edy` by `+9.68 pp` (`23/24` stems, `Wilcoxon p = 0.00002`)** and by `qo-` (`+5.38 pp, p = 0.00345`), whereas `-ey` is preceded by another **`-ey` by `+12.65 pp` (`23/24` stems, `Wilcoxon p < 1e-5`)** and is slightly more line-initial (`+2.12 pp, p = 0.025`).
   - By section, the `Exp563` position/next-`qo-` split is driven overwhelmingly by **Q20 (`24` stems: `pos +0.096, p < 1e-4`; `next qo- +12.4pp, p = 0.0002`)**, with **Balneo** matching direction (`17` stems: `pos +0.071, p = 0.057`; `next qo- +7.7pp`) and Herbal-B too sparse (`8` stems).
3. **External Decipherment Probe (`exp568` — Cross-Language Shuffled-720 Refutation & Physical Diagram-Label Anchor)**:
   - **Part A (Refutes `Exp565`'s `6!=720` Bijection as a Frequency-Hierarchy Mirage)**: Applying `Exp565`'s exact double-centered off-diagonal blind Odd→Even protocol yields **Celsus Latin (`r = +0.561, p = 0.0069`)**, **Old Italian (`r = +0.717, rank 1/720, p = 0.0014`)**, **AND Shuffled Italian Negative Control (`r = +0.678, rank 2/720, p = 0.0028`!)**. Even randomly shuffled words pass because Laplace-smoothed `6x6` PMI + `720`-perm Odd selection aligns marginal frequency hierarchies that transfer to Even! `Exp565`'s `6!=720` match is therefore formally **refuted**.
   - **Part B (Dialect-Controlled Physical Diagram-Label Anchor)**: On MS 408's `382` physical object labels vs `12,351` Currier-B prose tokens, **`-edy` collapses `31.62% -> 7.07%` (`OR = 0.1645, p = 1.34e-30`; Odd `0.203` / Even `0.121`)**, `-in` vanishes (`5.97% -> 0.26%`), and **`-y` surges `20.56% -> 59.69%`**. Crucially, this survives **strictly within-Balneo (`@Ln` vs Balneo prose: `-edy OR = 0.350, p = 2.66e-4`; `-y OR = 4.30, p = 4.74e-8`)** and **within-Currier-A (`@Lf` vs Currier-A prose: `-y OR = 1.89, p = 0.0034`, `-in = 0.0%, p = 0.049`)**, and the 4 physical label types (`@Lf` plants `0% -edy`, `@Lc` jars `100% -y`, `@Lz` zodiac `66% -y`, `@Ln` balneo `23% -edy`) separate sharply (**`chi2 = 70.30, p = 3.95e-9`**; `0` historical plaintext words claimed).

![Figure 175 — Disjoint -edy/-in Control, -edy/-ey Self-Chains & Shuffled-720 Refutation + Physical Label Anchor](../figures/fig175_exp566_568_disjoint_edy_in_self_chains_and_label_anchor.svg)


---

## 173. 570-Experiment Milestone: `-edy/-ey` Cross-Line Chains, Balneo Same-Stem Label-vs-Prose Switch & Zodiac/Pharma Physical Label Transfer (`exp569`–`exp571`, `Fig. 176`, `v15.56.0`)

Following prior-experiment lineage verification (`src/check_prior_experiments.py` against `Exp13`, `Exp327`, `Exp421`, `Exp424`, `Exp475`, `Exp485`, `Exp567`, `Exp568`):

1. **Inline vs Cross-Line-Break Persistence & Switch-Trigger Anatomy of `-edy/-ey` Self-Chains (`exp569`)**:
   - Across Currier-B/Other prose paragraphs, `-edy` vs `-ey` self-chains hold strongly **strictly inline (`adj OR = 3.72, 66.8% vs 51.9%, p = 1.01e-50`; skip-other `OR = 3.13, p = 1.25e-76`)** AND **persist across mid-paragraph line wraps (`Last -edy/-ey -> Next Line First -edy/-ey: OR = 2.49, 60.6% vs 49.7%, p = 1.57e-20`)**, despite character-level domino resetting (`Exp13`).
   - Once each paragraph's own `-edy/(edy+ey)` mean is subtracted, line-to-next-line residual autocorrelation turns slightly negative (`r = -0.119, p = 9.68e-5`; Odd `-0.125` / Even `-0.117`), and no 1-word intervening prefix acts as a switch trigger (`min p = 0.175` NULL), proving the cross-line persistence is driven by paragraph/folio-level register.
2. **570-Experiment Milestone — Same-Stem Label-vs-Prose Suffix Switching in Balneo (`exp570` — Honest Partial)**:
   - Strictly holding **stem identity constant (`n = 38` shared stems appearing in BOTH Balneo `@Ln` labels and Balneo prose)**, the exact same stems flip from `-edy` in Balneo prose (`228 -y / 746 -edy`, `23.4% -y`) to **`-y` on Balneo physical labels (`14 -y / 13 -edy`, `51.9% -y`, `Fisher OR = 3.52, p = 0.00201`, Odd `7/6` / Even `7/7`; e.g., `lchy/lchedy 51x`, `oty/otedy 45x`, `olky/olkedy 19x`)**.
   - However, **same-folio** label-to-prose stem matching inside Balneo is completely **NULL (`52` vs null `53.0`, `perm p = 0.662`; `-y -> X+edy` `3` vs `2.82`, `p = 0.648`)**, proving Balneo nymph labels draw from the section-wide Balneo stem pool rather than the single page's prose.
3. **External Physical-Anchor Probe (`exp571` — Zodiac Solstice Suffix Shift & Pharma `@Lf` `-y` vs `-ol/-or` Prose Transfer)**:
   - **Part A (Zodiac 12-Month Solstice Cycle on `@Lz` Labels)**: Pre-Solstice labels (`Pisces–Gemini`, `n = 43`) carry **`81.4% -y` and `0.0% -edy`**, whereas Post-Solstice labels (`Cancer–Sagittarius`, `n = 87`) drop to **`58.6% -y` and jump to `12.6% -edy`** (`-y` vs `-edy/-ey` `OR = 3.71, p = 0.0152`).
   - **Part B (Pharma `@Lf` Plant-Part Labels Transfer to Q20 & Herbal-A Prose)**: `Lf_OLOR` (`-ol/-or`) plant labels transfer into prose `~1.7x` more often than `Lf_Y` (`-y`) (`Q20 52.9% vs 31.9%, p = 0.070`; `Herbal-A 47.1% vs 25.5%, p = 0.059`), AND when transferred they split massively in syntactic line position: in **Q20**, `Lf_Y` sits late at **`0.715` (`n = 67`)** vs `Lf_OLOR` mid-line at **`0.451` (`n = 211`, `MW p = 1.99e-09`, Odd `p = 2.52e-5` & Even `p = 1.95e-5`)**; in **Herbal-A**, `0.552 vs 0.432` (**`p = 1.71e-06`**) (`0` historical plaintext words claimed).

![Figure 176 — 570-Exp Milestone: -edy/-ey Cross-Line Chains, Balneo Same-Stem Switch & Zodiac/Pharma Physical Label Transfer](../figures/fig176_exp569_571_570exp_milestone_chains_balneo_switch_and_label_anchors.svg)


---

## 174. `-edy/-ey` Register Drivers, Unanimous Same-Stem `X+y` vs `X+ol/or` Control & Zodiac Solstice Ring+Label `-edy` Anchor (`exp572`–`exp574`, `Fig. 177`, `v15.57.0`)

Following prior-experiment lineage verification (`src/check_prior_experiments.py` against `Exp336`, `Exp485`, `Exp561`, `Exp569`, `Exp571`):

1. **Decomposing Independent Drivers of Paragraph-Level `-edy` vs `-ey` Register (`exp572`)**:
   - Across `412` multi-paragraph Currier-B/Other paragraphs (body lines `1..N`), body `-edy / (-edy + -ey)` is shaped by **3 additive independent drivers**: (a) same-folio peer mean (`r = +0.5101, p = 1.15e-28`), (b) within-folio centered Line-0 (`r = +0.1556, p = 0.00543`, Odd `+0.094` / Even `+0.213`), and (c) **within-folio Top→Bottom vertical page drift (`r = -0.1755, p = 3.44e-4` — `-edy` drops and `-ey` rises toward the bottom of a page!)**, alongside adjacent-paragraph carryover (`|diff| 0.236 vs 0.276, p = 0.00296`).
   - On blind Odd→Even out-of-sample prediction, combining all three **nearly doubles $R^2$ (`0.1385 -> 0.2085 -> 0.2705`)**.
2. **Same-Stem Minimal-Pair Control (`X+y` vs `X+ol/or`) for Pharma `@Lf` Position Split (`exp573`)**:
   - Strictly holding stem identity constant, `X+y` sits dramatically later than `X+ol/or` on **14/14 unanimous Currier-B stems (`+0.1846, Wilcoxon p = 0.000122`; Even `13/13, +0.2142`)**, **10/10 unanimous Q20 stems (`+0.2023, p = 0.00195`)**, and **23/27 Herbal-A stems (`+0.1041, p = 0.000209`)**.
   - Conversely, once `-y/-ol/-or` are stripped, the disjoint bare stems of Pharma `Lf_Y` vs `Lf_OLOR` show **ZERO position difference in Q20 (`0.5087 vs 0.5244, p = 0.705` NULL)** and null/borderline in Herbal-A (`p = 0.090`), proving `Exp571B`'s split is a **100% pure suffix positional operator**.
3. **External Physical-Anchor Audit (`exp574` — Zodiac Solstice `-edy` Confound Control, Circular Rings & `f116v`)**:
   - Folio-by-folio across all 12 Zodiac folios (`f70v2`–`f73v`), **`0/6` Pre-Solstice folios (`0/43 = 0.0%`)** vs **`5/6` Post-Solstice folios (`Leo..Sagittarius: 11/87 = 12.6%, p = 0.0157`)** carry `-edy` labels.
   - **Independent Confirmation in Zodiac Circular Rings (`@Cc`/`@Cr`)**: Unlike `Exp336`'s `V:a/V:e` vowel flip (which was NULL in circular rings, `p = 0.282`), **`-edy` NEARLY TRIPLES Post-Solstice in the circular rings (`5.2% -> 13.4%, OR = 2.80, p = 0.00658`) while `-ey` actually DROPS (`38.4% -> 31.2%`)** — establishing a genuine second solstice physical anchor independent of `V:a/V:e` (`f116v` has only 2 clean Voynichese tokens `oror, sheey`; `0` historical plaintext words claimed).

![Figure 177 — -edy/-ey Register Drivers, Same-Stem X+y vs X+ol/or & Zodiac Solstice Ring+Label -edy Anchor](../figures/fig177_exp572_574_register_drivers_same_stem_y_olor_and_zodiac_rings.svg)


---

## 175. Sawtooth Page `-edy->-ey` Drift, Complete 6-Suffix Same-Stem Grammar Table & Single-Scribe-4 12-Month Solar `-edy` Progression (`exp575`–`exp577`, `Fig. 178`, `v15.58.0`)

Following prior-experiment lineage verification (`src/check_prior_experiments.py` against `Exp52`, `Exp336`, `Exp465`, `Exp563`, `Exp572`, `Exp573`, `Exp574`):

1. **Sawtooth Per-Page Top→Bottom `-edy → -ey` Drift by Section & Recto/Verso (`exp575`)**:
   - Dissecting `Exp572`'s vertical page drift (`r = -0.1755, p = 3.44e-4`) proves it holds in **BOTH Q20 (`r = -0.3204, p = 9.70e-7`, Scribe 3)** and **Balneo (`r = -0.2420, p = 0.0295`, Scribe 2)**, replicating in Odd (`p = 0.043`) and Even (`p = 0.0022`), AND at the within-paragraph line level (`n = 1,021` lines, `r = -0.0933, p = 0.00283`).
   - Crucially, the drift is concentrated on **Verso pages (`r = -0.3638, p = 1.00e-6` vs Recto `-0.055, p = 0.440`)** and **resets upward at the Recto-Bottom → Verso-Top page turn (`0.497 -> 0.633`, `+0.136`, `19/31` leaves, `Wilcoxon p = 0.0148`)**, proving a per-page sawtooth layout pattern rather than monotonic session drift.
2. **Complete 6-Suffix Same-Stem Minimal-Pair Grammar Table (`exp576`)**:
   - Extending `Exp563` & `Exp573` across all `10/15` suffix pairs sharing `>= 6` identical stems yields **`9/10` transitivity** and massive blind Odd→Even replication for **both line position (`r = +0.8303, p = 0.00294`) and next-word `qo-` attraction (`r = +0.8182, p = 0.00381`)**.
   - Unified stem-controlled ladder (earliest → latest): **`-ol` (`-0.083`, `next qo- -8.3pp`) < `-or` (`-0.043`, `next qo- -14.7pp`) < `-ey` (`-0.031`, `+6.2pp`) < `-edy` (`+0.035`, `#1 next qo- +20.7pp`) < `-y` (`#1 latest +0.121`, `#1 line-final +16.2pp`)**.
3. **External Physical-Anchor Audit (`exp577` — Single-Scribe-4 12-Month Solar `-edy` Progression)**:
   - All `12/12` Zodiac folios (`f70v2`–`f73v`) are **Davis Hand 4** (zero scribe-change confound). Across `month = 1..12` (Pisces → Sagittarius), **`-edy` climbs monotonically on Nymph Labels (`Spearman r = +0.8714, p = 2.23e-4`) and Pooled Labels+Rings (`r = +0.7684, p = 0.00350`)**, AND survives strictly **inside the single `f72` foldout (`3.80% -> 12.16%, OR = 3.51, p = 0.0465`)** while Recto vs Verso is NULL (`p = 0.100`).
   - Crucially, non-`-edy` Currier-B dialect markers stay **100% FLAT** across the 12 months (**`qo- r = +0.196, p = 0.542`**, **`-in r = -0.294, p = 0.354`**), ruling out a generic Currier-A→B drift (`0` historical plaintext words claimed).

![Figure 178 — Sawtooth Page Drift, Complete 6-Suffix Same-Stem Table & Single-Scribe-4 Zodiac 12-Month Solar -edy Progression](../figures/fig178_exp575_577_sawtooth_drift_6suffix_table_and_zodiac_12month_edy.svg)


---

## 176. 580-Experiment Milestone: Verso Sawtooth Anatomy, Isolated `-in` Closed Class & Zodiac 12-Month Solstice-Step Showdown (`exp578`–`exp580`, `Fig. 179`, `v15.59.0`)

Following prior-experiment lineage verification (`src/check_prior_experiments.py` against `Exp327`, `Exp485`, `Exp575`, `Exp576`, `Exp577`):

1. **Why Verso Pages Drive the Top→Bottom `-edy → -ey` Sawtooth Drift (`exp578`)**:
   - In a `Section x Side 2x2` breakdown, **BOTH Q20 Verso (`Scribe 3: r = -0.4599, p = 1.16e-6`) and Balneo Verso (`Scribe 2: r = -0.4391, p = 0.00287`)** exhibit nearly identical `r ~ -0.45` Top→Bottom `-edy → -ey` gradients (vs `Q20 Recto -0.190, p = 0.036`; `Balneo Recto -0.003, p = 0.988` NULL).
   - Across **facing 2-page openings (`fNv` bottom → facing `f(N+1)r` top)**, `-edy` ALSO resets sharply upward (**`0.436 -> 0.633, jump +0.197, Wilcoxon p = 0.036`**), confirming a per-page sawtooth concentrated on Verso across two independent scribes.
2. **Anatomy of the Isolated `-in` Closed-Class Stem Family vs the 5-Suffix Productive Paradigm (`exp579`)**:
   - Quantifying the `6 x 6` stem-vocabulary cosine matrix proves **`-in` is 99.8% stem-disjoint (`mean_cos = 0.0021`)** from the 5 productive suffixes (`-ol/-or/-ey/-edy/-y`, **`mean_cos = 0.6617`, `MW p = 0.00134`** — `315x` higher!).
   - `-in` attaches to only `22` unique stems across `737` tokens, with **Top-5 stems (`ai-, da-, sa-, ka-, oi-` → `aiin, daiin, saiin, kaiin, oiin`) accounting for `91.7%`** of all occurrences, and strongly repels following `qo-` (**`2.3%` vs `-edy 39.1%`** — a `17x` drop!). MS 408's 6 major suffixes thus divide cleanly into **5 open-class inflectional suffixes (`V = 248–826`) + 1 closed-class function-word family (`-in`)**.
3. **580-Experiment Milestone (`exp580` — Zodiac 12-Month Full Scan & Linear vs Solstice-Step vs Solar-Cycle Showdown)**:
   - Scanning all 6 suffixes across the 12 Zodiac months proves **`-y` is the exact mirror-image drop (`Label r = -0.817, p = 0.00118`, `81.4% -> 58.6%`)** opposite `-edy`'s climb (`+0.871, p = 2.23e-4`), while the other 4 suffixes are null on labels (`p > 0.28`; top shifting stems `ta -0.624`, `sh -0.585`).
   - In a strict **Leave-One-Month-Out (LOO)** model-selection showdown on Pooled Zodiac `-edy%`, **`#1 M2 Binary Solstice Step (Pre m<=6 vs Post m>=7)` wins decisively (`LOO R^2 = +0.5709, RMSE = 3.688, AICc = 35.95`)**, beating both `M3 Circular Sinusoid` (`+0.5055, AICc = 39.84`) and `M1 Monotonic Linear` (`+0.3722, AICc = 40.31`, `delta AICc = -4.36`), directly aligning with `Exp327/485`'s physical Summer Solstice boundary (`0` historical plaintext words claimed).

![Figure 179 — 580-Exp Milestone: Verso Sawtooth Anatomy, Isolated -in Closed Class & Zodiac Solstice-Step Showdown](../figures/fig179_exp578_580_580exp_milestone_verso_sawtooth_in_class_and_zodiac_step.svg)


---

## 177. 180-Figure Milestone: Closed-Class `-in` Top-5 Grammar, Verso 4-Feature Sawtooth Register & Dual Zodiac Solstice Anchor vs Latin (`exp581`–`exp583`, `Fig. 180`, `v15.60.0`)

Following prior-experiment lineage verification (`src/check_prior_experiments.py` against `Exp327`, `Exp336`, `Exp434`, `Exp485`, `Exp578`, `Exp579`, `Exp580`):

1. **Syntactic & Contextual Dissection of the Closed-Class `-in` Top-5 Function Words (`exp581`)**:
   - The 5 closed-class `-in` words (`saiin, oiin, daiin, kaiin, aiin`, `91.7%` of `-in`) split into sharp, non-overlapping syntactic slots (**`Kruskal p = 4.96e-15`**, **blind Odd→Even position `r = +1.000` (5/5 exact rank match!)**, section `chi2 = 313.2, p = 4.79e-57`):
     - **`saiin`**: `52.1%` line-initial (`pos 0.296`) — line-opening initiator.
     - **`daiin`**: `27.0%` line-initial (`pos 0.416`) — clause connector (`chedy/qokeey -> daiin -> chey/chedy/shey`).
     - **`aiin`**: **`0.0%` line-initial** (`pos 0.551`) — strictly post-particle second element, preceded by `or/ol/ar/al` **`21.14%` vs `3.19%` for `daiin` (`OR = 8.12, p = 6.69e-14`)** (`or aiin 52x`, `s aiin 49x`, `ar aiin 25x`).
     - **`kaiin`**: `1.6%` line-initial (`pos 0.533`), preceded by `ol/l/o`.
2. **Full 12-Feature Top→Bottom Co-Variation Scan on Verso vs Recto Pages (`exp582`)**:
   - Across `178` Verso paragraphs in Q20 + Balneo, **`4/12` features survive BH-FDR < 0.05**: **`+ey_pct` (`r = +0.375, p = 2.54e-7`)**, **`-edy_pct` (`-0.336, p = 4.41e-6`)**, **`-mean_word_len` (`-0.275, p = 2.08e-4`)**, and **`-qo_pct` (`-0.236, p = 0.00151`)**, while `-ol, -or, -y, -in` stay flat (`q = 0.44..0.80`).
   - Crucially, **Q20 (Scribe 3) and Balneo (Scribe 2) share the exact same 12-feature Verso vertical profile (`r = +0.7063, p = 0.0102`)**, confirming a cross-scribe shift from a long-word `qo- + -edy` top register to a shorter-word `-ey` bottom register on Verso pages.
3. **180-Figure Milestone (`exp583` — Dual Zodiac Solstice Physical Anchors & External Latin Regime Contrast)**:
   - On the 12 single-scribe-4 Zodiac folios (`f70v2`–`f73v`), **Anchor 1 (`@Lz` core vowel `V:e%`)** and **Anchor 2 (pooled `-edy%`)** lock together at **`r = +0.8877 (p = 1.16e-4)`** and achieve **`11/12 (91.7%)` blind LOFO solstice classification** (`Anchor 1: 10/12`, `Anchor 2: 11/12`, `Combined: 11/12`).
   - Contrasting effect sizes against authentic Medieval Latin 12-block binary splits reveals MS 408 flips **BOTH stem vowel (`d = +2.74`) and suffix (`d = +2.80`)** at ~`2.8 SD`, far sharper than *Macer* (`Ending d = +0.67, Vowel d = -0.39, r = -0.126 NULL`) or *Apicius* (`Ending d = -1.84, Vowel d = -1.42, r = +0.587`) (`0` historical plaintext words claimed).

![Figure 180 — 180-Fig Milestone: Closed-Class -in Top-5 Grammar, Verso 4-Feature Sawtooth & Dual Zodiac Solstice Anchor vs Latin](../figures/fig180_exp581_583_180fig_milestone_in_top5_verso_4feat_and_dual_solstice.svg)


---

## 178. `[P+aiin]` vs `daiin` Contexts, Verso 7/7 Controls & Astro/Cosmo Zero-Shot Dual-Anchor Null (`exp584`–`exp586`, `Fig. 181`, `v15.61.0`)

Following prior-experiment lineage verification (`src/check_prior_experiments.py` against `Exp340`, `Exp581`, `Exp582`, `Exp583`):

1. **Context Equivalence Test — `[or/ar/ol/al/s] + aiin` vs `daiin` (`exp584`)**:
   - Comparing `138` `[P + aiin]` two-word phrases against `429` `daiin` and `283` bare `aiin` tokens proves `[P + aiin]` occupies the **same mid-line position as `daiin` (`0.448 vs 0.416, p = 0.162`; bare `aiin` `0.550`)** and launches the **same right-hand continuation (`cos = 0.9452, JSD = 0.036b, p = 0.052`)**.
   - However, its **left-hand trigger differs significantly (`JSD = 0.103b, 500x perm p = 0.002, cos = 0.841`)** and folio rates are uncoupled (`r = +0.109, p = 0.274`), proving `[P + aiin]` is a genuine parallel grammatical construction rather than a random space-split of `daiin`.
2. **Codicological & Interior-Paragraph Dissection of the Verso Sawtooth Shift (`exp585`)**:
   - Across Q20 + Balneo Verso pages (`n = 146`, `r = -0.438, p = 3.24e-8`), the Top→Bottom `-edy → -ey` gradient survives **7/7 strict subgroup controls**: removing top para (`-0.340, p = 0.00011`), removing bottom para (`-0.382, p = 1.2e-5`), **strictly interior paragraphs `1..K-2` (`r = -0.2736, p = 0.00539`)**, low density (`-0.419, p = 0.014`) & high density (`-0.469, p = 1.8e-7`), both quire halves (`-0.493` & `-0.370`), and outer (`-0.474`) & inner (`-0.362`) bifolia.
3. **External Physical-Diagram Zero-Shot Probe (`exp586` — Honest Null: Dual-Anchor Lock Is Zodiac-Specific)**:
   - Projecting `Exp583`'s frozen Dual Zodiac Solstice Anchor (`V:e%` × `-edy%`, Zodiac `r = +0.888`) zero-shot onto `17` unseen Astro (`f67–f70`), `f57v`, and Cosmo/Rosettes (`f85–f86`) folios yields **NULL (`OOS V:e <-> -edy r = +0.0962, p = 0.713`; Astro vs Cosmo `MW p = 0.645`)**. This honest null proves the `V:e × -edy` dual lock is **specific to the 12-month Zodiac calendar**, not a generic Astro/Cosmo correlation (`0` historical plaintext words claimed).

![Figure 181 — [P+aiin] vs daiin Contexts, Verso 7/7 Controls & Astro/Cosmo Zero-Shot Null](../figures/fig181_exp584_586_pair_aiin_verso_controls_and_astro_cosmo_null.svg)


---

## 179. `[P+aiin]` Left Triggers, Same-Leaf Paired Recto vs Verso Audit & Zodiac Outer/Inner Concentric Ring Solstice Anchor (`exp587`–`exp589`, `Fig. 182`, `v15.62.0`)

Following prior-experiment lineage verification (`src/check_prior_experiments.py` against `Exp583`, `Exp584`, `Exp585`, `Exp586`):

1. **Left-Context Trigger Dissection of `[or/ar/ol/al/s + aiin]` vs `daiin` (`exp587`)**:
   - Across `8` left-context categories, blind Odd→Even log-OR replicates at **`r = +0.9286 (p = 8.63e-4)`**.
   - **`daiin`** is triggered by **`LINE_START` (`27.0% vs 5.8%, OR = 0.17, p = 1.32e-8`)**, **`qo-` (`OR = 0.41, p = 0.0042`)**, and **`-edy` (`8.2% vs 2.2%, p = 0.011`)**; conversely, **`[P + aiin]`** follows **bare/non-6-suffix stems (`53.6% vs 27.3%, OR = 3.08, p = 2.81e-8`)** and **`-or` (`5.1% vs 1.4%, p = 0.020`)** consistently across `or`, `s`, and `ar`.
2. **Same-Leaf Paired Recto vs Verso Physical & Register Audit (`exp588`)**:
   - Strictly pairing `21` physical parchment leaves (`12` Q20 + `9` Balneo, Recto vs Verso of the exact same leaf), Verso's `-edy` slope is **`3.2x` steeper (`-0.255 vs -0.079, 16/21 leaves, paired Wilcoxon p = 0.0127`)** and overall `edy_pct` is slightly lower (`17.30% vs 19.26%, p = 0.0384`).
   - Yet **EVERY physical layout metric is identical** between Recto and Verso of the same leaf (`n_paragraphs p = 0.751`, `words/line p = 0.473`, `line_final_m p = 0.585`, `line0_pf p = 0.304`, `total_tokens p = 0.131`), ruling out layout/density confounds.
3. **External Concentric Wheel Probe (`exp589` — Outer vs Inner Zodiac Concentric Ring Solstice Anchor)**:
   - Dissecting all 12 Zodiac folios into `OUTER_NYMPHS`, `INNER_NYMPHS`, `OUTER_RING (@Cc1)`, and `INNER_RINGS (@Cc2+)` proves **ALL 4 concentric layers flip uniformly across the Summer Solstice**: `OUTER_NYMPHS` (`V:e 8.5% -> 66.7%, OR = 21.6, p = 7.19e-12`; `-edy 0% -> 7.9%`), `INNER_NYMPHS` (`V:e 15.7% -> 60.7%, OR = 8.31, p = 3.06e-7`; `-edy 0% -> 16.3%`), `OUTER_RING` (`V:e 60.2% -> 72.4%, OR = 1.73, p = 0.0254`; `-edy 5.7% -> 14.9%`), and `INNER_RINGS` (`-edy 4.8% -> 12.0%`). Physically, Post-Solstice folios carry more nymphs (`29.3 vs 19.7, p = 0.024`) while outer ring word count stays constant (`39.2 vs 37.8, p = 0.290`; `0` historical plaintext words claimed).

![Figure 182 — [P+aiin] Left Triggers, Same-Leaf Recto vs Verso & Zodiac Outer/Inner Concentric Rings](../figures/fig182_exp587_589_left_triggers_same_leaf_verso_and_zodiac_concentric.svg)


---

## 180. 590-Experiment Milestone: Currier-A Left Triggers, Same-Leaf Currier-A Verso `qo- -> ch/sh-` Gradient & External Medieval Corpora Showdown (`exp590`–`exp592`, `Fig. 183`, `v15.63.0`)

1. **590-Exp Milestone — Currier-A Left-Context Trigger Dissection of `[or/ar/ol/al/s + aiin]` vs `daiin` (`exp590`)**:
   - In Currier-A prose (`Herbal-A` & `Pharma`), `[P + aiin]` is **`14.5x` rarer** relative to `daiin` (`n = 34` vs `495`, `6.4%`) than in Currier-B (`138` vs `429`, `24.3%`).
   - Excluding `-edy` (virtually absent in Currier-A: only `2` tokens), the 7-category left-trigger log-OR profile **correlates positively across Currier-A and Currier-B (`Spearman r = +0.7857, p = 0.0362`)** (`LINE_START` negative in both, `-y` negative in both, `-in` and bare `other` positive in both; `s aiin` in Currier-A has `0.0%` `LINE_START` and `45.5%` bare `other`), though within Currier-A alone the small `n = 34` yields `Odd->Even r = +0.2275 (p = 0.588)`.
2. **Same-Leaf Paired Recto vs Verso Gradient & Physical Audit in Currier-A (`exp591`)**:
   - Strictly pairing **`50` exact physical parchment leaves** (`45` Herbal-A + `4` Pharma + `1` other, Recto vs Verso of the exact same leaf), all 4 suffix slopes (`-y`, `-in`, `-ol`, `-or`) and physical layout metrics (`n_lines`, `words/line`, `word_len`, `line_final_m`, `line0_pf`) are flat/identical (`p = 0.19..0.93`).
   - Yet **Currier-A Verso pages exhibit a massive Top→Bottom `qo-` prefix drop (`-0.0843`, Verso vs 0 `p = 3.82e-6`; same-leaf paired Recto vs Verso `Wilcoxon p = 0.00673`, `35/50` leaves) mirrored by a Verso-only `ch/sh-` rise (`+0.0719`, Verso vs 0 `p = 0.00912`, paired `p = 0.0390`)**, while Recto pages are completely flat (`p = 0.212` / `0.901`)! Together with `Exp588` (Currier-B `-edy -> -ey`), this proves the **Verso-only Top→Bottom register gradient is manuscript-wide across both Currier-A and Currier-B**.
3. **External Corpus Decipherment Confrontation (`exp592` — Left vs Right JSD Asymmetry vs Authentic Medieval Latin & Old Italian)**:
   - Confronting MS 408's `daiin` vs `[P + aiin]` directly against `Apicius`, `Macer Floridus`, `Celsus`, and `Old Italian` reveals a razor-sharp structural separation:
     - **MS 408 Currier-B (`daiin` vs `[P + aiin]`)**: **`JSD_left = 0.2170b >> JSD_right = 0.0954b` (`Asym = +0.1216b`, `L/R = 2.274x`, `boot p = 0.000`, `cos_L = 0.697` vs `cos_R = 0.9154`)**; within-line shuffled negative control collapses to symmetric (`0.1319b` vs `0.1144b`).
     - **ALL 4 Medieval Preposition Contrasts** (`et` vs `{in,cum,de,ad}` in Apicius, Macer, Celsus; `e` vs `{in,con,di,a}` in Old Italian) AND Right-Conditioned Allomorphs (`{a,e}` vs `{ab,ex}`) go **strictly the opposite way (`Right >> Left`, `L/R = 0.294x..0.734x, boot p = 0.992..1.000`)**.
     - **ONLY ONE natural-language class matches MS 408**: **Latin 2nd-position postpositive discourse particles (`et` vs `{autem, enim, vero}` in Celsus: `JSD_left = 0.1184b >> JSD_right = 0.0702b`, `Asym = +0.0482b`, `L/R = 1.687x`, `boot p = 0.000`, `cos_R = 0.9432`)** (`0` historical plaintext words claimed).

![Figure 183 — 590-Exp Milestone: Currier-A Triggers, Same-Leaf Verso qo->ch/sh & Medieval Corpora](../figures/fig183_exp590_592_590exp_milestone_curA_triggers_verso_qo_and_medieval_corpora.svg)


---

## 181. Verso-Only Gradient Root Cause, 15/22 Left-Triggered Closed-Class Atlas & External Latin Wackernagel Micro-Syntax Showdown (`exp593`–`exp595`, `Fig. 184`, `v15.64.0`)

1. **Root-Cause Dissection of the Manuscript-Wide Verso-Only Top→Bottom Gradient (`exp593`)**:
   - Extends `Exp588` (Currier-B `-edy -> -ey`) and `Exp591` (Currier-A `qo- -> ch/sh-`) to **Herbal-B** (`13` same-leaf pairs: Verso `qo-` slope `-0.0670, vs 0 p = 0.0171` vs Recto NS `p = 0.216`), **physical facing openings (`fNv` left page vs `f(N+1)r` right page)** (`18` Q20/Balneo spreads: Verso `-ey` rises steeper than its facing Recto `+0.0957 vs +0.0108, paired Wilcoxon p = 0.0342`, `13/18` spreads; `34` Currier-A spreads: Verso `qo-` `-0.0872, p = 1.21e-4` vs facing Recto NS `p = 0.203`), and **single-paragraph vs multi-paragraph Verso pages** (Currier-A `qo-` drops on BOTH single-paragraph Verso `p = 0.0110` and multi-paragraph Verso `p = 1.22e-4`, paired `p = 0.00471`).
   - **Within-Paragraph Smoking Gun & Line-Shuffle Negative Control**: Measuring strictly **within individual paragraphs** (`49` Currier-A leaves), Verso paragraphs STILL drop `qo-` significantly steeper than Recto paragraphs (**`-0.0814 vs -0.0231, paired Wilcoxon p = 0.0360`, Verso vs 0 `p = 1.75e-5`**), and a 200x within-page line-order shuffle collapses both Currier-A `qo-` (`perm p = 0.000`) and Currier-B `-edy` (`perm p = 0.015`) Verso-minus-Recto differences to zero.
2. **Currier-B Closed-Class Function-Word Left vs Right JSD Asymmetry Atlas (`exp594`)**:
   - Evaluates all top-20 high-frequency Currier-B function words plus 4 key 2-word particle pairs (`n = 24` targets, `22` powered) on exact `JSD_left` vs `JSD_right` (2-char endings + `LINE_START`/`LINE_END`) against the Currier-B background.
   - **Striking Typological Discovery**: **`15 / 22` powered targets are significantly `LEFT_TRIGGERED`** (`JSD_L >> JSD_R, boot p < 0.05`) — led by `aiin` (`L/R = 7.35x, +0.371b, 0.0%` line-start), `al` (`4.27x, +0.250b, 0.0%` line-start), `saiin` (`2.64x, 56.5%` line-start), `ar` (`2.60x`), `chedy` (`2.83x`), `qokeey` (`2.59x`), `daiin` (`2.07x`), and **even `ol` (`n = 422, L/R = 2.36x, boot p = 0.000`)** — while **`0 / 22` (ZERO!) are `RIGHT_GOVERNING`**.
   - **Blind Odd→Even Folio Replication**: Across all `22` powered targets, the `Asym = JSD_L - JSD_R` vector replicates at **`Pearson r = +0.8922 (p = 2.43e-8)` / `Spearman rho = +0.7866 (p = 1.42e-5)`**, and real mean `|Asym|` (`0.0770b`) exceeds the within-line shuffled negative control (`0.0117b`) by **`6.57x`**.
3. **External Decipherment Confrontation (`exp595` — MS 408 vs Authentic Latin Wackernagel 2nd-Position Micro-Syntax)**:
   - Confronts MS 408's `daiin` vs `[P+aiin]` head-to-head against Latin clause-initial `et` vs 2nd-position Wackernagel particles (`autem, enim, vero, igitur, quidem, quoque, tamen`) across *Celsus*, *Macer Floridus*, and *Apicius*, plus Latin/Italian prepositions, Latin right-allomorphs, and a shuffled negative control on 5 fine micro-syntactic axes (`asym_l_minus_r`, `cos_r_minus_l`, `slot1_diff`, `h_drop_b`, `gap_cv_b`).
   - **`Latin_Macer_Wackernagel` ranks `#1` closest to MS 408 (`z_dist = 2.513`, `asym = +0.1624b`, `cos_R - cos_L = +0.1884`, `slot2 = 16.22%`, `gap_cv = 1.230`)**, and **`3/3` Latin Wackernagel groups** share MS 408's `Left > Right` + `cos_R > cos_L` sign (vs `0/5` Latin/Italian prepositions & right-allomorphs).
   - **Honest Micro-Syntax Gap**: Unlike chunked Latin prose (`slot1_diff = +0.41pp`), MS 408's `daiin` (`27.04%` at Slot #1) vs `[P+aiin]` (`5.80%` at Slot #1, jumping to `16.67%` at Slot #2; `diff = -21.24pp`) is hard-locked to **physical line boundaries** (`0` historical plaintext words claimed).

![Figure 184 — Verso Root Cause, 15/22 Left-Triggered Atlas & Latin Wackernagel Micro-Syntax Showdown](../figures/fig184_exp593_595_verso_root_cause_left_triggered_atlas_and_wackernagel_showdown.svg)


---

## 182. Currier-A Top-20 Left/Right Atlas, Verso Page-Scale Trigger OLS & 6-Corpora External Top-20 Asymmetry Showdown (`exp596`–`exp598`, `Fig. 185`, `v15.65.0`)

1. **Currier-A Top-20 High-Frequency Function-Word Left vs Right JSD Asymmetry Atlas (`exp596`)**:
   - Evaluates the Top-20 most frequent Currier-A prose words on exact `JSD_left` vs `JSD_right` (2-char endings + `LINE_START`/`LINE_END`, 400x bootstrap): **`5` `LEFT_TRIGGERED`** (`aiin +0.340b, L/R = 3.22x`, `cheol +0.162b`, `chey +0.104b`), **`13` `SYMMETRIC`**, and **`2` genuinely `RIGHT_GOVERNING`** words (**`sho`: `-0.0885b, L/R = 0.559x, boot p = 0.0025`, `28.2%` line-start, `0.0%` line-end, `pos = 0.313`**; **`o`: `-0.0769b, p = 0.0275`**).
   - **Blind Odd→Even Folio Replication**: **`Pearson r = +0.8138 (p = 1.27e-5)` / `Spearman rho = +0.6205 (p = 0.00351)`**, `3.17x` above within-line shuffled null.
   - **Cross-Dialect Currier-A vs Currier-B Replication (`14` shared closed-class words)**: **`Pearson r = +0.7766 (p = 0.00109)`** (`aiin +0.340 vs +0.371`, `ar +0.129 vs +0.140`, `ol +0.027 vs +0.055`).
2. **Multivariate Physical-Trigger Dissection of the Verso-Only Gradient (`exp597`)**:
   - Jointly regresses body-line `qo_rate` (Currier-A) and `edy_rate`/`ey_rate` (Currier-B Q20/Balneo) on `rel_page_y` (whole-page vertical position), `rel_para_y` (within-paragraph position), and `line_len` (cutout line width) separately on Recto vs Verso:
     - **Currier-B Q20/Balneo `-ey` (`n = 894` Verso vs `957` Recto)**: On **Verso**, `rel_page_y` is overwhelming (**`std_beta = +0.2246, t = +6.814, p = 1.75e-11`**) while **`line_len` is NULL (`p = 0.643`)**; on **Recto**, `rel_page_y` is completely **NULL (`std_beta = +0.0165, p = 0.617`)**. Restricting strictly to **uniform-width full lines** (excluding narrowed cutouts, `21` leaves) preserves the Verso-only `-ey` surge (`+0.1183 vs +0.0043, paired Wilcoxon p = 0.00328`, Verso vs 0 `p = 8.39e-5`, Recto vs 0 `p = 0.973`), while physical `line_len` slope does not differ Recto vs Verso (`p = 0.633`).
     - **Currier-A `qo-` (`n = 634` Verso vs `665` Recto)**: On **Verso**, `rel_page_y` is the ONLY significant predictor (**`std_beta = -0.1542, t = -3.367, p = 8.07e-4`**; `line_len p = 0.349` NULL), whereas Recto is **NULL (`p = 0.299`)**.
   - Proves the Verso-only gradient is a **pure page-scale vertical Verso writing drift**, NOT an illustration-cutout width artifact.
3. **External Decipherment Confrontation (`exp598` — Top-20 Function-Word Left vs Right Atlas Across 6 Authentic Historical Corpora)**:
   - Applies the exact same Top-20 `JSD_L - JSD_R` atlas to MS 408 (`Currier-B`, `Currier-A`, `Shuffled NegCtrl`) vs 6 historical corpora across 3 languages:
     - **`MS408_CurrierB_Top20`**: **`16 Left / 0 Right` (`100.0% Left, mean = +0.0881b, median = +0.0631b`)** (vs Shuffled NegCtrl `1L/0R, 19 Sym, mean = 0.0000b, 15.8x` collapse).
     - **`MS408_CurrierA_Top20`**: **`6 Left / 1 Right` (`85.7% Left, mean = +0.0264b`)**.
     - **ALL 4 European Prepositional Corpora are NEGATIVE (`RIGHT_GOVERNING` dominant)**: `Latin_Apicius` (`1L/7R, 12.5% Left, -0.0726b`), `Old_Italian` (`4L/13R, 23.5% Left, -0.0579b`), `Latin_Macer` (`3L/6R, 33.3% Left, -0.0090b`), `Latin_Celsus` (`6L/8R, 42.9% Left, -0.0158b`).
     - **Classical Chinese Herbal Corpora are BALANCED**: `Shennong` (`7L/6R, 53.8% Left, +0.0059b`), `Bencao` (`9L/4R, 69.2% Left, +0.0009b`).
   - Proves MS 408 Currier-B's extreme `16L / 0R` Left→Right word-selection asymmetry is unmatched by European prepositional prose/verse AND Classical Chinese (`0` historical plaintext words claimed).

![Figure 185 — Currier-A Top-20 Atlas, Verso Trigger OLS & 6-Corpora External Top-20 Showdown](../figures/fig185_exp596_598_curA_atlas_verso_trigger_ols_and_6corpora_showdown.svg)


---

## 183. 600-Experiment Grand Milestone: Currier-A `sho -> GALLOWS`, Seam-Controlled `16L/0R` Self-Correction & Symmetric Mirror-Corpora Showdown (`exp599`–`exp601`, `Fig. 186`, `v15.66.0`)

1. **Anatomy of Currier-A's Right-Governing `sho` & `o` and Their Currier-B Fate (`exp599`)**:
   - In Currier-A, `sho` (`n = 103`, `28.2%` line-start) strongly governs **GALLOWS-initial words (`k/t/p/f`) immediately to its right (`25.24% vs 6.83% bg, Fisher OR = 4.608, p = 6.14e-9`)** while strongly avoiding `da-` (`1.94% vs 9.79%, OR = 0.182, p = 0.00380`). Across the other 10 prefix categories, `sho` is near-flat (`Odd->Even r = +0.203, p = 0.527`).
   - Across dialects, `sho` drops **`15.17x`** in Currier-B (`9.23 -> 0.61 / 1k, p = 1.26e-35`), alongside `shol` (`-4.23x`), `shor` (`-5.47x`), and `shy` (`-4.33x`), while **`shedy` surges `100x` (`2 -> 420, p = 2.95e-69`)** and `shey` rises (`59 -> 201, p = 5.29e-4`).
2. **600-Experiment Grand Milestone — Seam-Controlled Decomposition of Currier-B's `16L / 0R` Asymmetry (`exp600` — Crucial Scientific Self-Correction)**:
   - Testing 5 seam-controlled ablations on the exact same Top-20 Currier-B words resolves a subtle measurement confound in `Exp594`/`Exp598`:
     - `1_Ending_vs_Ending` (`w_{i-1}[-2:]` vs `w_{i+1}[-2:]` — `Exp594`/`Exp598` ref): `16L / 0R` (`0.1634b vs 0.0753b, +0.0881b`) — because `w_{i-1}[-2:]` sits at the adjacent `Exp13` domino seam while `w_{i+1}[-2:]` sits on the far side!
     - `2_Onset_vs_Onset` (`w_{i-1}[:2]` vs `w_{i+1}[:2]` — seam flipped to Right): **immediately flips to `1L / 10R` (`0.1343b vs 0.1760b, -0.0418b`)**!
     - `3_NearSeam_Symmetric` (`w_{i-1}[-2:]` vs `w_{i+1}[:2]`): `5L / 10R` (`0.1634b vs 0.1760b, -0.0127b`).
     - `5_WholeWord_Symmetric` (100% symmetric Top-60 full words on Left vs Right): **`4L / 2R / 14 SYMMETRIC` (`0.1314b vs 0.1222b, +0.0092b`)** — isolating **genuine Left-Triggered postpositives (`aiin +0.183b`, `al +0.086b`, `daiin +0.044b`, surviving 5/5 ablations)** AND **genuine Right-Governing heads (`or -0.104b`, `ol -0.045b`)**!
3. **External Decipherment Confrontation (`exp601` — 100%-Symmetric Whole-Word & Near-Seam Showdown vs Forward & Mirror-Reversed Corpora)**:
   - Under `WholeWord_Symmetric`, `MS408_CurrierB_Shuffled_NegCtrl` collapses cleanly to **`0L / 0R / 20 Sym (-0.0030b)`**, and mirror-reversing prepositional European prose flips direction cleanly (`Old_Italian 7L/12R -0.0186b -> Mirror 12L/7R +0.0185b`; `Latin_Apicius 1L/6R -> Mirror 6L/1R`).
   - Free of seam bias, **MS 408 Currier-B (`3L / 2R / 15 Sym, +0.0092b`)** and **Currier-A (`2L / 7R / 11 Sym, +0.0017b`)** sit squarely inside **mixed bidirectional natural-language syntax** (comparable to *Macer* `5L/3R`, *Apicius* `1L/6R`, and *Bencao* `8L/4R`), cleanly refining `Exp594`/`Exp598` (`0` historical plaintext words claimed).

![Figure 186 — 600-Exp Grand Milestone: sho->GALLOWS, Seam-Controlled Audit & Symmetric Mirror Showdown](../figures/fig186_exp599_601_600exp_grand_milestone_sho_seam_audit_and_symmetric_mirror_showdown.svg)


---

## 184. Top-50 Symmetric Constituent Network, Gregory's Rule Hair/Flesh Falsification & Hardened Top-15 Function-Word QAP Showdown (`exp602`–`exp604`, `Fig. 187`, `v15.67.0`)

1. **Currier-B Top-50 100%-Symmetric Whole-Word Directional Atlas & Constituent Network (`exp602`)**:
   - Extends `Exp600`'s bias-free Whole-Word JSD (Top-100 full words + `OTHER`) to all Top-50 Currier-B words: **`4` `RIGHT_GOVERNING` heads** (`s -0.196b`, `or -0.137b`, `ol -0.055b`, `chol -0.044b`), **`8` `LEFT_TRIGGERED` postpositives** (`ain +0.217b`, `aiin +0.190b`, `al +0.105b`, `chckhy +0.073b`, `chdy +0.058b`, `daiin +0.043b`, `qokeey +0.041b`, `lchedy +0.040b`), and `38` `SYMMETRIC`.
   - **Blind Odd→Even Replication (`n = 50`)**: **`Pearson r = +0.6763 (p = 7.04e-8)`** (`Spearman rho = +0.3947, p = 0.00456`), and cross-section **Q20 vs Balneo `r = +0.3144 (p = 0.0314)`**.
   - **Immediate `R -> L` Constituent Coupling**: `RIGHT_GOVERNING` heads precede `LEFT_TRIGGERED` postpositives **`16.50%` vs `6.68%` baseline (`Fisher OR = 2.763, p = 5.94e-21`)**, led by `or aiin (44)`, `s aiin (35)`, `or ain (11)`, `ol aiin (11)`, `or al (5)`, while the within-line shuffled negative control collapses to NULL (`OR = 1.291, p = 0.0557`).
2. **Gregory's Rule Hair-vs-Flesh Falsification & Per-Scribe Dissection of Verso-Only Page Drift (`exp603`)**:
   - Under Gregory's Rule, parchment Hair vs Flesh sides alternate between Recto and Verso on Odd vs Even leaves. Yet the Verso-only drift holds **identically on BOTH Odd AND Even leaves** (never flipping to Recto!): `Currier-A qo-` Odd Verso **`-0.0943 (p = 4.30e-4)`** / Even Verso **`-0.0742 (p = 0.00309)`** (Recto flat `p = 0.396 / 0.367`); `Currier-B -ey` Odd Verso **`+0.1139 (p = 9.77e-4)`** / Even Verso **`+0.1012 (p = 0.0371)`** (Recto flat `p = 0.638 / 0.557`).
   - Moreover, it holds independently across **ALL 3/3 Davis scribes**: **Scribe 1** (`Herbal-A`, `n = 45`, `qo- p = 3.33e-5`, paired `p = 0.00979`), **Scribe 2** (`Balneo`, `n = 9`, `-ey p = 0.0273`, `-edy p = 0.0273`), and **Scribe 3** (`Q20`, `n = 12`, `-ey p = 0.00244`, paired `p = 0.0122`, `-edy p = 0.0269`) — **falsifying Hair-vs-Flesh parchment physics** and proving a universal Left-Hand-Page (`Verso`) editorial/scribal pacing convention.
3. **External Decipherment Confrontation (`exp604` — `Exp568A`-Hardened Top-15 Function-Word Directed Transition QAP Showdown)**:
   - Using strict `15x15` (`210` off-diagonal cells) zero-diagonal, iteratively double-centered log-PMI matrices with blind Odd→Even QAP freezing (`1,000x` permutation test):
     - **Positive Control (`Encrypted_Celsus` vs `Celsus`)**: **PASSES (`Even r = +0.4439, z = +5.90, p = 0.001`)**.
     - **Negative Control 2 (`Shuffled_MS408` vs `Celsus`)**: **CLEAN NULL (`r = -0.0104, z = -0.17, p = 0.5824`)**; `NegCtrl1 (MS408 vs Shuffled_OldItalian)` shows weak residual (`z = +1.90, p = 0.036`).
     - **MS 408 Currier-B Top-15** aligns significantly above both shuffled controls with **11c Latin *Macer* (`#1: r = +0.3430, z = +4.61, p = 0.001`)**, ***Old Italian* (`+0.2984, z = +3.97, p = 0.001`)**, and ***Celsus* (`+0.2676, z = +3.78, p = 0.001`)** (*Apicius* NULL `z = +1.28, p = 0.107`), demonstrating shared European closed-class syntax topology without unique single-language lexical identification (`0` historical plaintext words claimed).

![Figure 187 — Top-50 Constituent Network, Gregory's Rule Hair/Flesh Falsification & Top-15 Function-Word QAP Showdown](../figures/fig187_exp602_604_top50_constituents_gregory_rule_and_top15_qap_showdown.svg)


---

## 185. 4-Word Constituent Frame (`qo-` Blocker), Verso 5-Quintile Linear Ramp & Top-15 QAP Specificity Showdown (`exp605`–`exp607`, `Fig. 188`, `v15.68.0`)

1. **Outer 4-Word Constituent Frame Around Currier-B `R-Head -> L-Postpos` Bigrams (`exp605`)**:
   - Around all `n = 136` `[R-Head + L-Postpos]` constituent bigrams (`s/or/ol/chol + ain/aiin/al/...`, neutral mid-line position `0.514 vs 0.500, p = 0.623`):
     - **Left Outer Slot (`W_{-1}`)**: Replicates blind Odd→Even at **`Spearman r = +0.7000 (p = 0.0358)`**, enriched in `S:ol/al` (`15.4% vs 9.6%, OR = 1.72, p = 0.028`) and avoiding `LINE_START` (`5.2% vs 11.9%, OR = 0.402, p = 0.011`).
     - **Right Outer Slot (`W_{+2}`)**: Imposes a **hard `8.7x` block on `P:qo` (`2.21% vs 16.39% bg, Fisher OR = 0.115, p = 1.51e-7`)**, proving `[R + L]` phrases terminate or block `qo-` clauses immediately to their right.
2. **5-Quintile Vertical Curve Shape of Universal Verso-Only Page Drift (`exp606`)**:
   - Binning body lines into 5 equal vertical quintiles (`Q1 Top .. Q5 Bottom`) yields a **3/3 unanimous AIC victory for `M1_Linear_Ramp`** over `M2_Bottom_Step_Q5` and `M3_Top_Step_Q1`:
     - **Currier-B Q20/Balneo Verso `-ey` (`n = 894`)**: monotonic staircase **`8.95% -> 10.66% -> 12.63% -> 13.45% -> 18.20%`** (`r = +0.2276, p = 5.69e-12`; `ΔAIC = +12.10` vs `Bottom_Step`; Recto flat `p = 0.774`). Crucially, **strictly interior `Q1..Q4` (100% excluding bottom 20%) STILL rises strongly (`r = +0.1645, p = 1.14e-5`)**!
     - **Currier-B Verso `-edy`**: monotonic drop **`22.85% -> 19.71% -> 17.29% -> 18.34% -> 12.49%`** (`p = 9.59e-8`, `ΔAIC = +7.95`, interior `Q1..Q4` `p = 0.0145`).
     - **Currier-A Verso `qo-`**: monotonic drop **`11.96% -> 10.39% -> 10.56% -> 9.30% -> 5.02%`** (`p = 1.74e-7`, `ΔAIC = +4.29`, Recto NS `p = 0.063`).
   - Falsifies bottom-of-page crowding and confirms a continuous full-page Verso pacing ramp across all 3/3 scribes.
3. **External Decipherment Confrontation (`exp607` — Language-Typology Specificity of Top-15 Function-Word QAP)**:
   - Confronting MS 408 Currier-B Top-15 against Forward European, Mirror-Reversed European, and Non-European Classical Chinese under `Exp604`'s exact hardened `15x15` QAP:
     - **`Forward_European_mean_z = +3.87`** (`Celsus +4.32`, `Old Italian +3.75`, `Macer +3.53`) — **3/3 beat their own Mirror-Reversed counterparts (`mean z = +2.92`, `-0.95 SD` drop on every corpus)**!
     - **`NonEuropean_ClassicalChinese_mean_z = +2.23`** (*Bencao* NULL `z = +1.18, p = 0.129`; *Shennong* `+3.28, p = 0.002`), while `NegCtrl_Shuffled_MS408_vs_Macer` stays NULL (`z = +1.40, p = 0.079`).
   - Confirms both a genuine **Forward-European directional preference (`+0.95 SD` over Mirror, `+1.64 SD` over Chinese)** and a universal natural-language hub baseline (`0` historical plaintext words claimed).

![Figure 188 — 4-Word Constituent Frame (qo- Blocker), Verso 5-Quintile Linear Ramp & Top-15 QAP Specificity](../figures/fig188_exp605_607_4word_frame_verso_quintile_ramp_and_qap_specificity.svg)


---

## 186. Unified Currier-B `qo-` Blocker/Launcher Audit, Paired-Leaf Seesaw Redistribution & Pure Antisymmetric Directed-Flow QAP Showdown (`exp608`–`exp610`, `Fig. 189`)

- **`exp608` (`src/exp608_unified_qo_blocker_audit_inline_vs_crossline.py`) — Unified Currier-B `qo-` Blocker/Launcher Audit**: Across `20,567` inline bigrams (`18.28%` `qo-` baseline) and `2,357` cross-line breaks (`12.94%` baseline), the full `26`-trigger `qo-` log2-OR profile replicates blindly from Odd to Even folios at **`r = +0.9221` (`p = 2.22e-11`)**, while within-line shuffling collapses both `[R+L]` (`p = 0.186`) and standalone `L_POST` (`p = 0.198`) to NULL. Direct head-vs-standalone ablation proves `[R+L]` phrases suppress `qo-` **6.5x harder than standalone `L_POST`** (`2.42%` vs `13.86%`, `OR = 0.154, p = 5.85e-5`). Currier-B cleanly bifurcates into **inline `qo-` blockers** (`WORD_aiin 2.31%`, `INLINE_R_HEAD 2.55%`, `INLINE_RL_PHRASE 2.42%`, `WORD_al 3.70%`, `SUF:-or/ar 5.33%`, `SUF:-in 6.97%`), **inline `qo-` launchers** (`SUF:-edy 38.74%, OR = 3.98, p = 2.23e-243`; `WORD_lchedy 37.76%`; `SUF:-ey 30.68%`), and a **unique cross-line blocker**: **ONLY line-final `-m` blocks `qo-` across line breaks (`6.96% vs 12.94%, OR = 0.449, p = 1.67e-5`)** while cross-line `L_POST` (`12.90%, p = 1.00`) and `-in` (`10.29%, p = 0.180`) do not.
- **`exp609` (`src/exp609_verso_vs_recto_q1_top_and_q5_bottom_seesaw_redistribution_test.py`) — Paired-Leaf Recto-vs-Verso Zero-Sum Seesaw Redistribution Test**: On exact paired physical leaves `(fNr, fNv)`, whole-page body means are **100% conserved** across all 4 target sets (`Cur-B -ey 35 leaves: 9.85% vs 10.45%, p = 0.555`; `Balneo -ey 9 leaves: 12.10% vs 12.14%, p = 1.000`; `Cur-B -edy: 18.50% vs 17.29%, p = 0.342`; `Cur-A qo- 51 leaves: 9.77% vs 8.92%, p = 0.339`). Paired seesaw amplitude `(V_Q5 - V_Q1) - (R_Q5 - R_Q1)` is significant on `Cur-B -ey` (`+5.47 pp, p = 0.0356`) and `Cur-A qo-` (`-5.49 pp, p = 0.0197`, identically `-5.49 pp` on Odd and Even leaves), driven overwhelmingly by a **bottom-weighted `Q5` divergence** (`Cur-B -ey V-R = +4.59 pp, p = 0.0096`; `Cur-A qo- V-R = -4.28 pp, p = 0.0039`, significant on BOTH Odd `p = 0.031` and Even `p = 0.044` leaves) rather than `Q1` (`p = 0.32–0.64`).
- **`exp610` (`src/exp610_external_pure_antisymmetric_directed_flow_qap_showdown.py`) — Orthogonal Symmetric (`S`) vs Pure Antisymmetric (`A`) Top-15 QAP Showdown (External Confrontation)**: Decomposing every `15x15` double-centered zero-diagonal log-PMI matrix `M` into `S = (M + M^T)/2` and pure directed flow `A = (M - M^T)/2` passes both controls (`PosCtrl Encrypted_Macer` on `A`: `z = +3.19, p = 0.003`; `NegCtrl Shuffled_MS408`: `A z = +0.09, p = 0.472`, `S z = +0.82, p = 0.213`), **falsifies Forward-European exclusivity** (`Pure A`: `MirrorReversed +3.03` > `ClassicalChinese +2.34` > `ForwardEuro +2.07`; `Pure S`: `ClassicalChinese +3.64` > `MirrorReversed +3.58` > `ForwardEuro +2.99`), and uncovers a **striking antisymmetric-energy gap**: **MS 408 Currier-B has only `36.19%` antisymmetric variance vs `50.69%–61.95%` in ALL 5 authentic natural languages** (`Old Italian 50.69%`, `Shennong 54.66%`, `Latin Macer 57.47%`, `Latin Celsus 61.26%`, `Bencao 61.95%`). Zero historical plaintext words are claimed.

![Figure 189 — Unified Currier-B qo- Blocker Audit, Paired-Leaf Seesaw & Pure Antisymmetric QAP Showdown](../figures/fig189_exp608_610_unified_qo_blockers_verso_seesaw_and_antisym_qap.svg)


---

## 187. 190-Figure Milestone: Low-Antisymmetry Root-Cause Dissection, Post-`qo-`/`-m` Clause Boundaries & 12-Corpus Cross-Genre/Cipher Showdown (`exp611`–`exp613`, `Fig. 190`)

- **`exp611` (`src/exp611_ms408_low_antisymmetry_36pct_root_cause_dissection.py`) — Low-Antisymmetry (`36.2%`) Root-Cause Dissection**: Token-count-matched `200x` bootstraps prove MS 408 Currier-B's `36.19%` Top-15 antisymmetric variance is **`-7.26 SD` below Latin Celsus (`60.48% ± 3.34%, p = 0.005`)** and **`-6.68 SD` below Old Italian (`51.60% ± 2.31%, p = 0.005`)**. The deficit is NOT a vocabulary-scale artifact (`Top-10: 39.0%`, `Top-15: 36.2%`, `Top-25: 40.0%`, `Top-40: 40.5%` vs `47.3%–54.8%` in Latin/Italian) and persists inside single-scribe single-section streams (`Q20 S3 = 40.7%`, `Balneo S2 = 45.3%`, `Herbal-B = 45.0%`). Crucially, in every Currier-B stream and scale, blind Odd→Even replication of **`S` beats `A`** (`Top-15: r_S = +0.7357, p = 3.92e-19` vs `r_A = +0.5951, p = 2.15e-11`), driven by ultra-symmetric bidirectional clusters (`ar <-> al S = +1.953, A = +0.114`; `qokeedy <-> qokedy S = +1.727, A = +0.019`; `qokeedy <-> qokeey S = +1.399`).
- **`exp612` (`src/exp612_qo_post_context_and_line_final_m_clause_boundary_anatomy.py`) — Post-`qo-` Right Context & Line-Final `-m` Clause-Boundary Anatomy**: Right context `W_{qo+1}` replicates blindly Odd→Even at **`r = +1.0000` (`9/9` exact rank order)**, enriched in `S:edy` (`15.47% vs 11.07%, p = 2.16e-14`) and `P:qo` (`19.83% vs 15.59%, p = 8.93e-11`) while avoiding `LINE_END` (`6.54% vs 11.47%, OR = 0.54, p = 2.22e-22`). Line-final `-m` lines (`n = 442`) are significantly longer (`10.32` vs `9.24` words, `p = 2.29e-17`) and **reshape BOTH the first AND second word of the immediately following line**: at `W_0`, `P:qo` drops by half (`6.96% vs 14.28%, p = 1.67e-5`) and is replaced by `S:in` (`23.90% vs 18.02%, OR = 1.43, p = 0.0066`); at `W_1`, **`S:edy` ALSO drops nearly in half (`8.82% vs 15.68%, OR = 0.520, p = 1.44e-4`)**!
- **`exp613` (`src/exp613_external_12corpora_genre_and_cipher_antisymmetry_showdown.py`) — 12-Corpus Cross-Genre & Cipher/Generator Antisymmetry Showdown (External Confrontation)**: Matched to exact token budgets (`<= 2,200` lines, `9` words/line), family mean antisymmetry cleanly orders `Prose (54.59%) > Verse (53.11%) > Recipe_Catalog (50.31%) > Cipher_Gen (42.39%) > MS408_Currier_B (38.21%)`. **`#1 Latin Apicius Recipes` (`dist = 0.704`, `A = 43.76%`, `r_S = +0.6065 > r_A = +0.4717`, `signal_A_share = 37.7%` vs MS 408 `41.9%`)** is the **ONLY natural-language corpus out of 10 where `r_S > r_A`**, while `Greshko Naibbe` matches the low antisymmetry (`39.48%`, `signal_A_share = 43.6%`), and **`Timm-Schinner 2020` FAILS completely on directed `A`-flow (`r_A = +0.111, p = 0.260` NULL)** just like `Shuffled_MS408` (`r_A = -0.111, p = 0.259` NULL). Zero historical plaintext words are claimed.

![Figure 190 — Low-Antisymmetry Dissection, Post-qo/-m Clause Boundaries & 12-Corpus Showdown](../figures/fig190_exp611_613_low_antisym_dissection_post_m_boundary_and_12corpora_showdown.svg)


---

## 188. Allomorph-Collapse Antisymmetry Test, Strictly Within-Paragraph Continuing `-m` `W_0/W_1` Switch & 3D Apicius/Celsus Homophonic-Split Showdown (`exp614`–`exp616`, `Fig. 191`)

- **`exp614` (`src/exp614_allomorph_collapse_antisymmetry_recovery_test.py`) — Progressive Allomorph-Collapse Antisymmetry Recovery Test**: Collapsing MS 408 Currier-B near-twins across 4 progressive levels (`L1 ee->e: 33.98%`, `L2 ee+ii+ch/sh: 36.09%`, `L3 +ar/al+or/ol: 33.93%`, `L4 Dual-Peeled Core Stems: 34.99%`) **NEVER restores natural-language `50%–60%` antisymmetry** (`L3` sits below the 50x random-6-pair-merge null `39.05% ± 2.92%, z = -1.75, p = 0.961`), and `Odd->Even r_S` (`+0.60..+0.79`) beats `r_A` (`+0.40..+0.64`) at every level. Low antisymmetry (`~35%`) is intrinsic to MS 408's core word-order syntax, not an orthographic/allomorph artifact.
- **`exp615` (`src/exp615_continuing_vs_parafinal_m_nextline_w0_w1_separation.py`) — Strict Separation of Within-Paragraph Continuing `-m` vs Cross-Paragraph `-m`**: Restricting strictly to **within-paragraph continuing line pairs (`n = 1,959`, zero paragraph starts)** proves continuing `-m` drives the entire 2-word cross-line switch: next-line `W_0 P:qo` drops **`7.54% vs 16.40%` (`OR = 0.416, p = 3.32e-6`)**, `W_0 S:in` rises **`25.38% vs 19.15%` (`OR = 1.435, p = 0.0080`)**, and `W_1 S:edy` drops **`9.30% vs 15.82%` (`OR = 0.545, p = 7.74e-4`)** (while `W_1 P:qo` is NULL `p = 0.765`). All three survive **exact length-matching (`8..12` words, `n = 1,528`)**: `W_0 P:qo p = 1.24e-4`, `W_0 S:in p = 0.0208`, `W_1 S:edy p = 0.00237`, while cross-paragraph Line-0 boundaries (`n = 398`) are NULL (`p = 0.387`).
- **`exp616` (`src/exp616_external_apicius_celsus_homophonic_split_3d_convergence_showdown.py`) — 3D `(Antisym %, r_S, r_A)` Convergence Showdown (External Confrontation)**: Testing both `Random_Homophonic_50_50` and `Sticky_Register_Allomorph_085` `1->2` splitting (`k = 5, 10, 15`) on authentic `Latin Apicius` and `Latin Celsus` confirms **unmodified `Latin Apicius` (`#1, d_3D = 0.916`) beats ALL split models** (splitting Apicius degrades `r_S/r_A`, pushing `d_3D` to `1.71–2.90`). On `Latin Celsus`, `Sticky k=5` improves `1.596 -> 1.061` (beating Random `1.129` at every `k`) yet stalls at `A = 47.9%` vs MS 408 `38.2%`. Together with `Exp614`, MS 408's low-`A` + high-`S` signature reflects **order-flexible recipe/list syntax**, not homophonic ciphering. Zero historical plaintext words are claimed.

![Figure 191 — Allomorph-Collapse Test, Continuing -m W0/W1 Switch & 3D Split Convergence Showdown](../figures/fig191_exp614_616_allomorph_collapse_continuing_m_and_3d_split_showdown.svg)


---

## 189. Symmetric `S` 2-Register Line-Level Communities, Continuing `-m` 3-Word Decay Horizon & Local Parallel-Swap Falsification (`exp617`–`exp619`, `Fig. 192`)

- **`exp617` (`src/exp617_symmetric_pmi_community_cross_section_invariance.py`) — Symmetric `S` 2-Register Community Structure & Cross-Section Invariance**: MS 408 Currier-B's symmetric PMI matrix `S` is **100% cross-section universal**: `Balneo (S2) vs Q20 (S3)` correlates at **`r_S = +0.6398` (`p = 2.02e-13`)** (`r_A = +0.4848, p = 1.60e-7`), `Q20 vs Herbal-B` at `r_S = +0.5118` (`p = 2.41e-8`), and `Balneo vs Herbal-B` at `r_S = +0.3871` (`p = 4.52e-5`). Odd-trained spectral bisection (`λ_1 = 6.666`) partitions Top-15 into **`Community A (+)` (`chedy, shedy, qokeedy, qokain, qokedy, qokeey`)** vs **`Community B (-)` (`ol, aiin, daiin, ar, or, chey, qokaiin, shey, al`)**, replicating blindly on Even (`z = +4.33, p = 0.002`), Balneo (`z = +4.05, p = 0.002`), Q20 (`z = +4.27, p = 0.002`), and Herbal-B (`z = +2.42, p = 0.013`). Decisively, **`NegCtrl_Shuffled_Even` STILL shows `z = +3.34` (`p = 0.002`)** — proving that **line-level 2-register segregation** (not bigram order!) injects the massive symmetric block-diagonal `S = 64%`!
- **`exp618` (`src/exp618_continuing_m_spatial_decay_w0_to_body_and_scribe_universality.py`) — Continuing `-m` Spatial Decay (`W_0..W_4+`) & Cross-Scribe Universality**: Across `1,959` strictly within-paragraph continuing line pairs, `-m`'s cross-line switch forms a **sharp 3-word oscillating decay horizon**: `W_0 P:qo` (`OR = 0.416, p = 3.32e-6`) & `W_0 S:in` (`OR = 1.435, p = 0.0080`) -> `W_1 S:edy` (`OR = 0.545, p = 7.74e-4`) -> `W_2 P:qo` (`16.58% vs 23.96%, OR = 0.631, p = 0.00154`) -> **`W_3` completely NULL** (`P:qo p = 0.243`, `S:in p = 0.355`, `S:edy p = 0.624`) and `W_4+` NULL (`P:qo p = 0.169`, `S:in p = 0.945`). Both Scribe 2 (Balneo) and Scribe 3 (Q20) match the exact direction on all three markers (`W_0 P:qo OR = 0.67 / 0.59`, `W_0 S:in OR = 1.20 / 1.20`, `W_1 S:edy OR = 0.43 / 0.81`).
- **`exp619` (`src/exp619_external_local_parallel_window_swap_3d_convergence_showdown.py`) — Local Parallel-Window Swap (`p_swap = 0..0.5`) 3D Showdown (External Confrontation)**: Sweeping local adjacent-word swapping on `Latin Apicius`, `Latin Celsus`, and `Old Italian` falsifies random local order freedom: even `p_swap = 0.10` drops `A%` into the `38%–41%` zone **only by destroying directed `r_A`** (`Apicius: 0.47 -> 0.25`, `d_3D: 0.916 -> 1.949`; `Celsus: 0.63 -> 0.31`), leaving unmodified `Apicius` `#1` (`d_3D = 0.916`). Together with `Exp617`, MS 408's rare `(A = 38%, r_S = +0.69, r_A = +0.59)` coordinate points directly to **2-register line-level mixture**. Zero historical plaintext words are claimed.

![Figure 192 — Symmetric S 2-Register Communities, Continuing -m 3-Word Decay & Local Swap Showdown](../figures/fig192_exp617_619_symmetric_S_communities_m_decay_and_local_swap_showdown.svg)


---

## 190. 620-Experiment Milestone: Within-Line Shuffle Subtraction Pure Word-Order PMI (`59.5%`), 2-Register Block Clustering & Latin Mixture Showdown (`exp620`–`exp622`, `Fig. 193`)

- **`exp620` (`src/exp620_620exp_milestone_within_line_shuffle_subtraction_pure_wordorder_pmi.py`) — 620-Experiment Milestone: Pure Word-Order PMI (`M_pure = M_obs - M_shuf`)**: Subtracting the 40x within-line shuffled expected PMI matrix (`M_shuf`) from `M_obs` removes 100% of line-level 2-register clustering and **lifts MS 408 Currier-B antisymmetry by `+23.28 pp` straight from `36.19%` to `59.47%`** — sitting dead-center inside authentic natural languages (`Apicius 52.36%`, `Bencao 56.84%`, `Old Italian 61.16%`, `Celsus 63.00%`)! Simultaneously, MS 408 flips to **`Odd->Even r_A (+0.5701, p = 2.18e-10) > r_S (+0.4472, p = 1.73e-6)`** (with Balneo `54.37%` and Q20 `52.80%` also flipping to `r_A > r_S`), while `NegCtrl_Shuffled_MS408` collapses to `r_A = +0.068` (`p = 0.490` NULL).
- **`exp621` (`src/exp621_two_register_line_score_autocorrelation_and_continuing_m_flip.py`) — 2-Register Line Autocorrelation & Continuing `-m` Flip**: Scoring each Currier-B line on `Comm A (-edy/qo-)` vs `Comm B (ol/ar/al/aiin/-ey)` reveals **multi-line register block clustering inside paragraphs** (`Lag-1 r = +0.3108` vs within-paragraph line-shuffle null `+0.2407`, `z = +5.12, p = 0.005`; `Lag-2 p = 0.020`; `Lag-3 p = 0.035`). Meanwhile, strictly within-paragraph continuing `-m` lines (length-matched `8..12`) flip the next line's `W_0..W_2` opening strongly toward `Comm B` (**`Δ = -0.1724, p = 1.82e-4`**) as well as the full next line (**`Δ = -0.1127, p = 7.30e-4`**; replicating in BOTH Odd `p = 0.0279` and Even `p = 0.00264` folios).
- **`exp622` (`src/exp622_external_2register_latin_line_mixture_3d_convergence_showdown.py`) — Authentic 2-Register Latin & Romance Line-Mixture 3D Showdown (External Confrontation)**: Pair-block interleaving of two authentic historical texts (`Celsus + Old Italian`, `Celsus + Macer`, `Apicius + Celsus`, `Pliny + Apicius`, `Macer + Apicius`, `Within-Celsus 2-Register`) yields only **`+4.04..+12.64 pp`** line-level symmetric inflation vs MS 408's **`+23.28 pp`** (nearly 2x sharper line-level segregation than even mixing Latin and Old Italian!), leaving `Single_Latin_Apicius_Baseline` `#1` (`d_3D = 0.916`). Zero historical plaintext words are claimed.

![Figure 193 — 620-Exp Milestone: Pure Word-Order PMI, 2-Register Flip & Latin Mixture Showdown](../figures/fig193_exp620_622_620exp_milestone_pure_wordorder_pmi_register_flip_and_latin_mix.svg)


---

## 191. 4-Level Register Variance Decomposition, Universal Both-Sides `Comm A -> Comm B` Page Drift & Deconfounded `M_pure` Top-15 QAP Showdown (`exp623`–`exp625`, `Fig. 194`)

- **`exp623` (`src/exp623_four_level_hierarchical_variance_decomposition_2register_score.py`) — 4-Level Hierarchical Variance Decomposition of 2-Register Score**: Nested ANOVA across `2,439` Currier-B lines (`5` sections, `82` folios, `480` paragraphs) decomposes total 2-register variance into **`8.58%` between sections**, **`9.72%` between folios in section**, **`20.47%` between paragraphs in folio** (vs `13.36%` within-folio shuffle null, **`z = +7.95, p = 0.005`**; replicating Odd `18.59%` / Even `22.73%`), and **`61.22%` within-paragraph lines**. Splitting Currier-B into pure `Comm A` lines (`R > 0`, `n = 763`) and pure `Comm B` lines (`R < 0`, `n = 1,399`) immediately raises raw antisymmetry from `36.19%` to **`43.02%` / `44.26%`**.
- **`exp624` (`src/exp624_verso_drift_and_2register_commA_to_commB_grand_unification.py`) — Grand Unification Double Dissociation (`Comm A -> Comm B` vs Verso-Only `-ey`)**: Testing the composite `Comm A -> Comm B` score `R_morph` across `Q1..Q5` reveals a **universal BOTH-sides page-progress ramp**: **Recto `r = -0.1503` (`p = 3.14e-7`, interior `Q1..Q4 p = 0.0017`, `M1_Linear_Ramp` wins AIC by `+10.9`)** AND **Verso `r = -0.1825` (`p = 5.01e-9`, `Q1..Q4 p = 0.013`)**, holding in Balneo S2 on BOTH Recto (`p = 4.84e-5`) and Verso (`p = 1.84e-8`), while paired-leaf `V - R` seesaw on `R_morph` is NULL (`p = 0.716`). This cleanly separates a **universal both-sides `Comm A -> Comm B` page-progress gradient** from the **Verso-specific `-ey` seesaw (`Exp606`/`Exp609`)**!
- **`exp625` (`src/exp625_external_deconfounded_pure_wordorder_M_pure_top15_qap_showdown.py`) — Deconfounded Pure Word-Order `M_pure` Top-15 QAP Showdown (External Confrontation)**: Re-running the blind Odd→Even `15x15` QAP on `M_pure = M_obs - M_shuf` (100% free of line-level 2-register clustering) passes both controls cleanly (`PosCtrl Encrypted_Macer z = +3.81, p = 0.002`; `NegCtrl Shuffled_MS408 z = -0.34, p = 0.633`) and yields **`Forward_European = +1.98`**, **`MirrorReversed = +2.41`**, and **`ClassicalChinese = +2.47`** — cleanly closing the `Exp604`–`Exp625` Top-15 QAP arc by confirming **universal natural-language pure word-order topology without single-family exclusivity**. Zero historical plaintext words are claimed.

![Figure 194 — 4-Level Register Variance Split, Both-Sides Comm A->B Page Drift & Deconfounded M_pure QAP](../figures/fig194_exp623_625_4level_variance_bothsides_drift_and_Mpure_qap.svg)


---

## 192. 6-Class Recto/Verso Page Dissection, Within-Folio Line-0 Register Preview & Physical Diagram Labels Mapped Onto the 2-Register Axis (`exp626`–`exp628`, `Fig. 195`)

- **`exp626` (`src/exp626_six_class_bothsides_vs_verso_only_page_progress_dissection.py`) — 6-Class Both-Sides vs Verso-Only Page-Progress Dissection**: Testing all 6 Currier-B morphological classes separately on Recto vs Verso yields a crisp 3-way partition: **`P:qo`** (`Recto -5.50 pp, p = 2.16e-5`; `Verso -5.77 pp, p = 1.48e-5`; paired V-R `p = 0.692`) and **`S:edy`** (`Recto -4.90 pp, p = 5.70e-5`; `Verso -9.62 pp, p = 1.09e-8`) drop universally on **BOTH sides**, whereas **ONLY `S:ey`** is strictly **Verso-specific** (`Recto r = -0.0027, p = 0.929` flat vs `Verso r = +0.2015, p = 9.96e-11, +7.87 pp`; paired V-R seesaw `+5.47 pp, p = 0.0356`).
- **`exp627` (`src/exp627_line0_header_predicts_within_folio_paragraph_2register_body.py`) — Within-Folio Line-0 Header Register Preview**: Across `401` multi-line Currier-B paragraphs on multi-paragraph folios, Line-0 register score predicts its own paragraph body's 2-register score **strictly demeaned within the same folio** (`r = +0.1977, p = 6.72e-5`; `200x` within-folio shuffle null `+0.0013, perm p = 0.005`; Odd Pearson `p = 0.0264`, Even Spearman `r = +0.2750, p = 1.46e-4`), while decorative `p/f` rate (`p = 0.535`), `w0_p` vs `non_pf` (`p = 0.783`), `l0_len` (`p = 0.231`), and `n_lines` (`p = 0.256`) are all NULL.
- **`exp628` (`src/exp628_physical_diagram_labels_mapped_onto_currier_b_2register_axis.py`) — All 6 Physical Diagram Label Classes Mapped Onto Currier-B's 2-Register Axis (Physical-Anchor Confrontation)**: Pooling all 6 physical diagram label classes (`n = 789` tokens: `Lc`, `Lf`, `Lz`, `Ln`, `Lt`, `Ls`) anchors physical objects/entities overwhelmingly to **`Comm B` (`90.61%` vs `58.46%` in Currier-B prose; `Comm A = 9.39%, OR = 0.146, p = 6.03e-38`)**, with `Lc` Pharma Jars and `Lf` Pharma Plants hitting **`100.0%` `Comm B` (`0%` `qo-`, `0%` `-edy`, `Lf p = 2.20e-18`)**. Crucially, on the **EXACT same Scribe-2 Currier-B Balneo pages** (zero dialect or scribe confound!), Balneo Labels (`Ln + Lt`) still shift massively to **`75.76%` `Comm B` vs Balneo Prose `47.25%` (`OR = 0.287, p = 4.61e-6`)**, with `P:qo` plunging 10x (`24.31% -> 2.50%`) and **`Lt` Balneo Tubes surging to `33.93%` `S:ol/al`** (`p = 2.24e-5`). Physically anchors `Comm B` = Nominal/Entity register and `Comm A` = Prose Action/Predicate register (`0` plaintext words claimed).

![Figure 195 — 6-Class Recto/Verso Split, Line-0 Register Preview & Physical Diagram Labels on 2-Register Axis](../figures/fig195_exp626_628_6class_recto_verso_line0_preview_and_physical_label_2register.svg)


---

## 193. 630-Experiment Milestone: 100%-Closed Zero-Sum Page Budget, Line-0 `W_1..end` 2-Register Preview & Same-Page Balneo `Lt` Tubes `-al` `3.74x` Physical Anchor (`exp629`–`exp631`, `Fig. 196`)

- **`exp629` (`src/exp629_exhaustive_mutually_exclusive_recto_vs_verso_page_budget.py`) — 100%-Closed Zero-Sum Recto vs Verso Page Budget**: Partitioning `100%` of Currier-B body tokens into `8` mutually exclusive classes (`zero_sum_check_pp == 0.00` on both sides) proves both Recto and Verso drop `P:qo + S:edy` (`-8.17 pp` Recto, `-10.82 pp` Verso) and raise `S:in` (`+3.17 pp, p = 6.3e-4` Recto; `+2.65 pp, p = 0.0076` Verso), while the **secondary compensating receiver cleanly bifurcates**: **`S:ol/al` on Recto (`+3.91 pp, p = 0.022`) vs `S:ey` on Verso (`+6.67 pp, p = 3.58e-11`, Odd `+0.244` & Even `+0.167`)**!
- **`exp630` (`src/exp630_630exp_milestone_line0_w0_vs_w1end_paragraph_2register_preview.py`) — 630-Experiment Milestone: `W_0` vs `W_1..end` Within-Folio Paragraph 2-Register Preview**: Across `401` multi-line Currier-B paragraphs, **`W_0` alone is completely NULL (`r = +0.0175, p = 0.726, perm p = 0.403`)**, whereas **`W_1..end` carries 100% of the within-folio preview (`r = +0.1908, p = 1.21e-4, perm p = 0.010`; `Non-p/f W_1..end r = +0.1677, p = 7.47e-4, perm p = 0.005`)**, holding independently for BOTH `Comm A` (`r = +0.2063, p = 3.14e-5`) AND `Comm B` (`r = +0.1483, p = 0.0029`)!
- **`exp631` (`src/exp631_balneo_tubes_Lt_vs_nymphs_Ln_same_page_olal_and_stem_switch_audit.py`) — Same-Page Scribe-2 Balneo `Lt` Tubes vs `Ln` Nymphs Physical-Anchor Audit**: Accounting for `Exp305`'s 5-slot LOFO null (`p = 0.311`), exact suffix dissection on the same Scribe-2 Balneo pages isolates **`-al` ONLY (`19.64%` vs `6.14%` Balneo prose, `OR = 3.738, p = 5.77e-4`)** on `Lt` Water-Tubes (while `-ol` is neutral `p = 0.521` and `Ln` Nymphs vs prose is neutral `p = 0.741`), with concrete same-stem switches (`olkal/olkol <-> olkedy 19x`, `otal/otol <-> otedy 45x`). Meanwhile, **`Ln` Nymph words sit significantly LATE in prose lines** in BOTH Balneo (`0.5385 vs 0.4965, p = 0.00486`) AND blind cross-section Q20 Recipes (`0.5584 vs 0.4971, p = 2.57e-5`), whereas `Lt` Tube words sit mid-line (`0.505–0.513, p > 0.29`). Zero historical plaintext words are claimed.

![Figure 196 — 630-Exp Milestone: Zero-Sum Page Budget, Line-0 W1..end Preview & Balneo Lt -al 3.74x Anchor](../figures/fig196_exp629_631_630exp_milestone_zerosum_budget_line0_w1end_and_balneo_Lt_al.svg)

## 194. Same-Stem Recto `ol/al` vs Verso `ey` Switch, Currier-A Line-0 Preview Null & Full-Manuscript `6 Labels × 4 Liquids` Matrix (`exp632`–`exp634`, `Fig. 197`)

- **`exp632` (`src/exp632_recto_olal_vs_verso_ey_same_stem_tradeoff_audit.py`) — Same-Stem Suffix Tradeoff (`X+ol/al` Recto vs `X+ey` Verso)**: Just `26` shared stems (`ch, sh, che, she, oke, ok, ot...`) account for `61.19%` of all `S:ey` tokens and `46.03%` of all `S:ol/al` tokens. On Verso, **`71.1%`** (`+4.82 / +6.78 pp`) of the `S:ey` bottom surge (`OR = 2.396, p = 1.98e-10`) and **`74.1%`** (`-3.83 / -5.17 pp`) of the `S:edy` drop (`p = 2.79e-5`) occur inside those exact `26` shared stems, shifting the within-shared-stem `ey/(ey+ol/al)` ratio **`+12.51 pp` on Verso (`53.1% -> 65.6%, OR = 1.685, p = 0.0186`; Odd `+16.57 pp`, Even `+8.00 pp`)** vs **`-5.31 pp` on Recto (`63.1% -> 57.8%`)** (paired Wilcoxon across the 26 shared stems `p = 0.0102`), while Recto also adds exclusive `d/s/p`-stem `S:ol/al` (`+1.09 pp`).
- **`exp633` (`src/exp633_currier_a_line0_w0_vs_w1end_paragraph_register_preview.py`) — Currier-A Multi-Paragraph Line-0 `W_0` vs `W_1..end` Audit (Honest Null)**: Across `n = 81` Currier-A multi-paragraph folios (`197` strict `>=3`-line paragraphs; `201` broad `>=2`-line paragraphs), **none** of the `6` morphological register axes (`A_composite`, `P:ch/sh`, `P:qo`, `S:liq_nas`, `S:y`, `Exp630_B_reg_score`) replicates `Exp630`'s Currier-B `W_1..end` positive within-folio preview (`A_composite r = -0.0755, p = 0.292, perm p = 0.816`; `B_reg_score r = +0.0751, p = 0.291, perm p = 0.224`; `P:qo` fails both `perm p = 0.0896` and Odd/Even sign replication `-0.131` vs `+0.451`), proving Line-0 `W_1..end` 2-register preview is **strictly Currier-B-specific**.
- **`exp634` (`src/exp634_full_manuscript_6label_by_4liquid_suffix_matrix.py`) — Full-Manuscript `6 Physical Label Classes × 4 Liquid Nominal Suffixes (-al, -ol, -ar, -or)` Matrix**: Extending `Exp631` across all `n = 789` physical diagram labels (`n = 210` liquid-ending) uncovers a massive global `6 × 4` contingency (`chi2 = 60.144, dof = 15, p = 2.38e-7, Cramér's V = 0.309, 1000x perm p = 0.001`; `6 × 5` all labels `chi2 = 84.181, p = 7.57e-10`) organized along a **2D physical classifier split (`V:a` vs `V:o` × `-l` vs `-r`)**: **`Lz` Zodiac (`84.9% V:a`: `-al 42.5% + -ar 42.5%`; bans `-or` `q = 4.3e-4` & `-ol` `q = 5.1e-4`)**, **`Lf` Pharma Plants (`63.9% V:o`: `-ol 34.4% + -or 29.5%`, `-or OR = 3.65, q = 0.0030`)**, **`Lt` Balneo Tubes (`86.4% -l`: `-al 50.0% + -ol 36.4%`, `-al OR = 4.61 vs B-prose, p = 9.9e-5`; bans `-ar` `q = 0.015`)**, **`Ls` Astro Stars (`62.5% -r`: `-ar 37.5% + -or 25.0%`; same-domain `Astro Lz vs Ls chi2 = 18.27, p = 3.86e-4`, `-or` 11x higher on Stars)**, and **`Lc` Pharma Jars (`91.7%` non-liquid, `0% -ol/-ar/-or`)**, plus **`19` cross-class minimal-pair stems** (`ot-`: `otal/otar` `9/9` on `Lz`, `otal/otol` `3/3` on `Lt`, `otor` on `Lf`/`Ls`). Zero historical plaintext words are claimed.

![Figure 197 — Same-Stem Recto/Verso Switch, Currier-A Line-0 Null & 6x4 Physical-Label Matrix](../figures/fig197_exp632_634_same_stem_switch_curA_line0_null_and_6x4_label_matrix.svg)

## 195. Cross-Scribe 26-Stem Verso Switch, Prose 2D 4-Liquid Factorial Anatomy & Single-Scribe Hand-4 Celestial Double Dissociation (`exp635`–`exp637`, `Fig. 198`)

- **`exp635` (`src/exp635_shared_stems_recto_verso_switch_by_scribe_and_lineslot.py`) — Cross-Scribe & Line-Slot Dissection of the 26 Shared Stems**: The 26 shared stems' Verso `Q1 -> Q5` `S:ey` surge replicates independently in **Scribe-2 Balneo (`+4.01 pp, OR = 2.367, p = 0.00141`, with `S:edy -6.78 pp, p = 6.06e-4`)** AND **Scribe-3 Q20 Recipes (`+6.19 pp, OR = 2.572, p = 8.95e-8`, driving `within_shared ey_share +20.59 pp, p = 0.00164`)**, with a significant cross-scribe 26-stem delta correlation (`r = +0.4695, p = 0.0155`), localized cleanly to **line interior (`+5.32 pp, p = 4.86e-9`)** (and `W_0` `+4.07 pp, p = 0.033`, vs `W_last` NS `p = 0.142`). On Recto, `Herbal-B` shows the sharpest shared-stem `S:ol/al` surge (`+4.80 pp, p = 0.00489`, flipping shared `ey` share `-41.25 pp, p = 0.0140`).
- **`exp636` (`src/exp636_prose_2d_factorial_anatomy_4liquid_suffixes.py`) — Prose 2D Factorial Anatomy (`V:a/V:o` × `-l/-r`) of `-al, -ol, -ar, -or`**: Bridging `Exp634`'s physical-label 2D classifier straight into body prose proves: (1) **`V:a` (`-al/-ar`) sits dramatically LATER than `V:o` (`-ol/-or`)** in both Currier-B (`0.512 vs 0.429, p = 8.71e-18`) and Currier-A (`0.548 vs 0.407, p = 5.89e-27`; same-stem **`13/13 ar > or, p = 2.44e-4`** and `9/11 al > ol, p = 0.032`); (2) **`-l` vs `-r`** separates Currier-A line slot (`26/31 ol > or, p = 3.57e-5`) and Currier-B `next qo-` launching (`X+ol` launches `+7.30 pp` more `qo-` than `X+or`, `p = 0.00567`); (3) section distribution (`chi2 = 1254.9, p = 2.56e-261`; within Currier-B `chi2 = 157.4, p = 2.08e-31`) matches the physical labels (`Balneo-B 65.1% -l`, `Herbal-A/Pharma-A 78–80% V:o`); and (4) blind Odd→Even 20-cell profile replication hits **`r = +0.9263 (p = 4.64e-9)` in Currier-B** and **`r = +0.6271 (p = 0.00309)` in Currier-A**!
- **`exp637` (`src/exp637_hand4_celestial_stars_Ls_vs_zodiac_Lz_vs_rings_4liquid_audit.py`) — Single-Scribe (Hand 4) Celestial Domain Double Dissociation (`Ls` Stars vs `Lz` Zodiac vs `@RC` Rings)**: Strictly within Hand 4, **Astro Rings vs Zodiac Rings are NULL (`chi2 = 5.775, p = 0.123`; `-or p = 0.374`)**, ruling out folio/section dialect confounds! Yet on those exact same Hand-4 folios, **`Ls` Stars diverge sharply from their OWN same-folio rings (`f68r1–r3`: `-r/-l OR = 7.875, p = 0.00509`; `-or OR = 12.833, p = 0.00484`; 4-liquid `chi2 = 10.01, p = 0.0185`)**, while **`Lz` Zodiac Nymphs diverge in the OPPOSITE direction from Zodiac rings (`V:o` suppressed `3.3x`, `OR = 0.303, p = 4.36e-4`; `84.9% V:a`, holding year-round in both Pre-Solstice `92.7%` and Post-Solstice `75.0%` with a seasonal `-r -> -l` shift `p = 0.0328`)**! Zero historical plaintext words are claimed.

![Figure 198 — Cross-Scribe 26-Stem Switch, Prose 2D 4-Liquid Grammar & Hand-4 Celestial Double Dissociation](../figures/fig198_exp635_637_cross_scribe_switch_prose_4liquid_and_hand4_celestial.svg)

## 196. 640-Experiment Milestone: Zodiac 12-Month Liquid Divergence, 2D Left/Right Neighbor Grammar Split & External 4-Ending Showdown (`exp638`–`exp640`, `Fig. 199`)

- **`exp638` (`src/exp638_zodiac_12month_liquid_suffix_trajectory_vs_solstice_anchors.py`) — Zodiac 12-Month Liquid-Suffix Trajectory (`Lz` Labels vs `@RC` Rings)**: Across all `12/12` Hand-4 Zodiac folios, `-l` liquid share (`al+ol`) moves in **exact opposite directions** between **Zodiac Nymph Labels (`Lz`: `r = +0.5905, p = 0.0432`; Pre `41.5% ->` Post `68.8%, OR = 3.106, p = 0.0328`)** and **Zodiac Circular Rings (`@RC`: `r = -0.6760, p = 0.0158`; Pre `61.2% ->` Post `47.5%, OR = 0.575, p = 0.0438`)**, cancelling when pooled (`p = 0.559`), while Ring `V:a` share anti-correlates sharply with the Ring `V:e` anchor (`r = -0.7133, p = 0.00920`).
- **`exp639` (`src/exp639_prose_4liquid_10class_left_right_neighbor_grammar_atlas.py`) — Full 10-Class Left & Right Neighbor Context Atlas of `-al, -ol, -ar, -or`**: In Currier-B prose, the two axes execute a **clean Left-vs-Right grammatical division of labor**: **`V:a vs V:o` dominates LEFT neighbors by `2.22x` (`JSD 10.5 vs 4.7 mb`, `chi2 = 116.86, p = 3.77e-13`, O→E `r = +0.579`; `V:o` sits at `BOUNDARY` while `V:a` follows `S:in`)**, whereas **`-l vs -r` dominates RIGHT neighbors by `1.90x` (`JSD 15.6 vs 8.2 mb`, `chi2 = 174.11, p = 1.88e-23`, O→E `r = +0.810, p = 2.37e-10`; `-l` launches `S:edy +6.67 pp` & `P:qo +3.94 pp`)**! In Currier-A, RIGHT neighbors (`chi2 = 267.27, p = 2.22e-41`, O→E `r = +0.774`) split `V:a -> LINE_END (+12.8 pp)` vs `V:o -> S:in/ol`, plus `-l -> ol/al` and `-r -> or/ar` self-chaining.
- **`exp640` (`src/exp640_640exp_milestone_external_4ending_latin_italian_showdown.py`) — 640-Experiment Milestone: Direct External 4-Ending Showdown vs Latin & Old Italian**: Confronting MS 408's `-al/-ol/-ar/-or` against Latin (`Celsus/Macer/Apicius`: `-us/-a/-um/-is`) and Old Italian (`Prose/Dante Verse`: `-a/-o/-e/-i`) + Shuffled MS 408 proves: (1) all `4` wrapped Latin/Italian corpora have **zero line-position spread (`0.004–0.047`, Kruskal `p = 0.56–0.98` NULL, O→E NULL)**; (2) **Dante real verse** reproduces all-token slot spread (`0.152`) via poetic meter/rhyme yet has **`0/6` significant same-stem pairs** and **`3.8x` LEFT-heavy lexical JSD (`107.4 vs 28.4 mb`)**; and (3) **MS 408 alone occupies the unique quadrant combining autonomous 1-line slot-locking (`pos_spread = 0.102–0.187`, `4/6` same-stem pairs in CurA, O→E `r = +0.89..+0.95`) with `2.0–2.5x` RIGHT-heavy lexical JSD (`39.8/38.8 vs 19.5/15.4 mb`; Shuffled NegCtrl collapses Right-JSD `3.2x` to `12.3 mb`)**. Zero historical plaintext words are claimed.

![Figure 199 — 640-Exp Milestone: Zodiac 12-Month Liquids, 2D Left/Right Grammar & External 4-Ending Showdown](../figures/fig199_exp638_640_640exp_milestone_zodiac_12m_2d_lr_and_external_4ending.svg)

## 197. 200-Figure Grand Milestone: True Stemmed (`len >= 4`) 4-Liquid Nominal Grammar, Zodiac Concentric Layers & 15-Corpus 3D Quadrant Showdown (`exp641`–`exp643`, `Fig. 200`)

- **`exp641` (`src/exp641_standalone_vs_stemmed_4liquid_left_right_grammar_dissection.py`) — Standalone Particles vs True Stemmed Nouns (`len >= 4`)**: Partitioning all liquid-ending tokens into `Standalone_2char` (`ol, al, or, ar`), `Short_3char`, and `Stemmed_ge4char` (`n = 3,514` CurB, `2,867` CurA) proves the 2D Left/Right grammar holds productively on **true multi-character stemmed nouns**: Currier-B `Stemmed_ge4char` preserves `V:a > V:o` line position (`+0.0759, p = 1.15e-12`), Left `V:a/V:o 2.27x > L/R` (`chi2 = 80.4, p = 3.29e-7`), and Right `-l/-r` dominance (`chi2 = 139.2, p = 4.58e-17`, O→E `r = +0.629, p = 1.38e-5`; `-l` launches BOTH `S:edy` `OR = 1.434, p = 1.51e-4` AND `P:qo` `OR = 1.723, p = 4.50e-6`), while Currier-A `Stemmed_ge4char` replicates Left O→E `r = +0.788 (p = 1.65e-9)` and Right O→E `r = +0.643 (p = 7.67e-6)`!
- **`exp642` (`src/exp642_zodiac_12month_label_vs_ring_opposite_L_dissection.py`) — Zodiac 12-Month Same-Folio `Lz` vs `@RC` Opposite `-l` Dissection**: Localizes `Exp638`'s opposite 12-month `-l` trends to **Outer `Lz` (`31.3% -> 83.3%, OR = 11.0, p = 0.00932`)** vs **Inner `@RC` Rings (`r = -0.6025, p = 0.0382`, Outer `-0.358` same sign)**, reveals **`9/14` (`64%`) same-folio shared liquid stems flipping to the opposite `-l/-r` coda** (`otalar` vs `otalal`, `char` vs `chal`, `otal` vs `otar`), and rules out word-length (`p = 0.71–0.72`) and token-count (`p = 0.17–0.53`) confounds.
- **`exp643` (`src/exp643_200fig_milestone_mirror_chinese_cipher_4ending_showdown.py`) — 200-Figure Grand Milestone: 15-Corpus 3D Quadrant Showdown**: Mapping MS 408 against `13` external benchmarks on `(pos_spread, log2(Right_JSD / Left_JSD), blind_O->E_pos12_r)` ranks **`#1 Mirror_Dante_Real_Verse` (`d3D = 0.5068`, `3.2x` closer than `#2 Chinese_Bencao` `1.6286`)**, proving that reversing real line-structured verse reproduces both slot-locking (`0.152`) and Right-heavy lexical JSD (`3.79x`). Meanwhile, official **`Cipher_Greshko_Naibbe` (`d = 3.427, #11/13`, Kruskal `p = 0.376`)** and **`Gen_Timm_Schinner` (`d = 2.654, #7/13`, Kruskal `p = 0.622`)** both fail slot-locking, and even `#1 Mirror_Dante` lacks MS 408 Currier-A's `4/6` significant same-stem positional pairs (`0/6`). Zero historical plaintext words are claimed.

![Figure 200 — 200-Figure Grand Milestone: Stemmed 4-Liquid Grammar, Zodiac Concentric Layers & 15-Corpus 3D Quadrant Showdown](../figures/fig200_exp641_643_200fig_grand_milestone_stemmed_4liquid_zodiac_and_15corpora.svg)

## 198. Cross-Dialect `A↔B` Shared-Stem Unity, Full 100% `6×10` Physical Label Matrix & Zero-Shot Rosettes/Cosmo Projection (`exp644`–`exp646`, `Fig. 201`)

- **`exp644` (`src/exp644_currier_ab_shared_stem_4liquid_conversion_and_slot_attenuation.py`) — Cross-Dialect (`Currier-A <-> Currier-B`) Shared-Stem 4-Liquid Conversion & Line-Interior Unity**: Tracking `40` identical liquid stems attested `>= 5x` in both dialects (`2,113` CurA / `4,576` CurB tokens) proves that `V:a` (`-al/-ar`) surges **`4.92x` from Currier-A to Currier-B (`18.1% -> 52.1%, Fisher p = 9.48e-95`)** as `-ol/-or` partially migrate into `-edy` (`0.5% -> 40.1%`). Crucially, on the `13` dual-dialect stems with both `V:a` and `V:o` in A and B, the **`V:a > V:o` line-position shift is IDENTICAL in Currier-A (`+0.0970, Wilcoxon p = 7.32e-4`) and Currier-B (`+0.0994, p = 0.00610`; A vs B `p = 0.542`; `12/13` positive in both)**, and **Currier-B retains `90.0%` of its `V:a > V:o` shift strictly inside line interior (`+0.0706, p = 8.45e-11`)** while Currier-A drops to `40.4%` (`+0.0569, p = 5.42e-7`) — proving both dialects obey one unified `V:a`-late grammar modulated by `W_last` density (`A` `32.4%` vs `B` `19.6%`).
- **`exp645` (`src/exp645_full_100pct_6label_by_10suffix_physical_classification_matrix.py`) — Complete 100%-Coverage `6 Physical Label Classes × 10 Exhaustive Suffix Classes` Matrix (`n = 789`)**: Extending `Exp634`'s `6 × 4` liquid matrix to **100% of all `789` physical diagram labels** yields **`chi2 = 141.56, dof = 45, p = 6.46e-12, Cramér's V = 0.1894`**, and strictly within the **`579` non-liquid labels (`6 × 6`)** yields **`chi2 = 60.62, dof = 25, p = 8.58e-5, 1000x perm p = 0.003`**! `7/60` cells survive global BH-FDR < 0.05: **`Ln` Balneo Nymphs uniquely enrich `-edy` (`12.5%, OR = 5.31, q = 0.0094`)**, **`Lf` Pharma Plants completely ban `-edy` (`0/205, q = 0.0068`)**, and **`Lc` Pharma Jars (`n = 36`) concentrate in `-y_bare` (`36.1%`) + `OTHER_cons` (`30.6%`) with `0%` `-ol/-ar/-or/-edy/-ey`** (and `47.2%` `G:k`, `100%` `P:o/NONE`).
- **`exp646` (`src/exp646_zeroshot_physical_classifier_projection_rosettes_and_cosmo.py`) — Zero-Shot Physical-Classifier Projection Onto Rosettes (`<fRos>`) & `10` Cosmological Folios (`section == C`)**: Applying `Exp645`'s frozen classifier zero-shot across `11` unseen Cosmological/Rosettes units uncovers massive heterogeneity (**`chi2 = 123.34, dof = 30, p = 2.80e-13`**): **`<fRos>` (`n = 482`, `122` liquid)** projects **`#1 Lz Zodiac` (`cos = 0.931`; `73.8% V:a`, `65.6% -r`; `<fRos>` Labels `L0` vs Rings `@Cc/@Ro` are identical `p = 0.995`)**; all **`3` Hand-2 Quire-14 Cosmo panels (`f85r2, f86v3, f86v4`)** project **`#1 Ls Stars` (`cos = 0.908–0.989`, `65–78% -r`)** — flipping diametrically from Hand-2's own Balneo prose (`65% -l`); and late Hand-4 Cosmo (**`f70r1, f70r2`**) flips sharply to **`64–74% -l` (`#1 Ln/Lt, cos = 0.980–0.986`)** right before Zodiac `f70v2`! Zero historical plaintext words are claimed.

![Figure 201 — Currier A/B Shared-Stem Unity, 100% 6x10 Label Matrix & Zero-Shot Rosettes/Cosmo Projection](../figures/fig201_exp644_646_ab_shared_stems_6x10_labels_and_zeroshot_rosettes_cosmo.svg)

## 199. Rosettes 9-Disc Spatial Homogeneity Null, Single-Scribe Hand-2/Hand-4 Cosmo Reversals & `Lc` Pharma Jars Container Code (`exp647`–`exp649`, `Fig. 202`)

- **`exp647` (`src/exp647_rosettes_9discs_individual_4liquid_and_10suffix_physical_map.py`) — Individual 9-Disc Spatial & Physical-Classifier Map of `<fRos>` (Honest Homogeneity Null)**: Dissecting `<fRos>` into its exact `9` individual Rosette discs (`1 4 7 / 2 5 8 / 3 6 9`, combining Petersen `<!C:L>` loci and each disc's `@Cc` circular ring) proves **complete internal homogeneity across all 9 discs**: `9×4` liquid `chi2 = 26.12, dof = 24, p = 0.347 (perm p = 0.343)`, `9×10` suffix `chi2 = 75.74, dof = 72, p = 0.359`, `3×3` spatial Mantel `4-liq r = +0.102 (p = 0.260)` / `10-suf r = -0.049 (p = 0.608)`, Cross vs Corners `p = 0.187–0.253`, Top vs Bottom `p = 0.111–0.554`, Left vs Right `p = 0.685–0.834`, and paired within-disc Ring vs Label `p = 0.375`. Instead, **`8 / 9` discs project to Celestial/Astronomical classes (`5 Ls Stars + 3 Lz Zodiac`; only Disc 4 leans `Ln` at `61.9% -l`)**, proving the 9-Rosette foldout is written in **one unified celestial morphological register**.
- **`exp648` (`src/exp648_hand2_cosmo_vs_balneo_LR_flip_and_hand4_f70r_zodiac_bridge.py`) — 100% Single-Scribe Cosmo Reversals (Hand-2 Balneo↔Q14 & Hand-4 `f70r1/r2→Zodiac`)**:
  - **Part A (100% Hand-2 Control)**: Scribe 2 flips diametrically from **Quire-13 Balneo Prose (`67.0% -l / 33.0% -r`)** to **Quire-14 Cosmo (`f85r2, f86v3, f86v4`: `71.2% -r`, `OR = 5.024, p = 4.38e-20`)** — holding strictly inside `@P` prose (`64.1% -r, OR = 3.618, p = 7.22e-10`), peaking even higher on Q14 diagrams (`86.0% -r`, vs `@P p = 0.00457`), replicating on the **exact same `8` shared stems (`40.5% -> 58.3% -r, pooled OR = 2.707, p = 0.0103`)**, and matching Hand-2's **Herbal-B prose (`67.1% -r, p = 0.378` NULL)** — proving **Balneo (`67% -l`) is the unique `-l` outlier inside Hand-2's repertoire**!
  - **Part B (100% Hand-4 Control)**: **`f70r1/f70r2` (`67.7% -l, 76.6% V:a`)** surges in `-l` over Early Hand-4 Cosmo `f67–f69` (`50.4% -l, OR = 2.065, p = 0.00110`), matches **Pre-Solstice Zodiac Rings (`f70v2..f72r3`, `58.4% -l, p = 0.120` NULL)**, and beats **Post-Solstice Zodiac Rings (`44.3% -l, OR = 2.638, p = 7.37e-4`)**, proving `f70r1/f70r2` is the direct opening hinge into Zodiac `f70v2`!
- **`exp649` (`src/exp649_lc_pharma_jars_container_grammar_and_lf_prose_contrast.py`) — `Lc` Pharmaceutical Jars (`n = 36`) Container Code vs Same-Folio `Lf` Plants (`n = 205`)**: Strictly on the exact same Pharma folios, `Lc` Jars (`mean len = 6.94` vs `Lf 5.67, MW p = 1.29e-5`) yield **`3/19` BH-FDR < 0.05 markers**: complete ban on **`-ol/-ar/-or` (`0.0% vs 26.3%, OR = 0.000, p = 5.88e-5, q = 0.00112`)**, **`len >= 7` (`61.1% vs 27.8%, OR = 4.080, q = 0.00173`)**, and **`any_liquid` (`8.3% vs 29.8%, OR = 0.215, q = 0.0443`)** (plus `G:k` `47.2% vs 26.3%, p = 0.0166`). Naive compound extension `[Lf+ext]` is **REFUTED (`75.0%` vs length-matched Herbal-A null `69.9%, perm p = 0.333`)**, **`91.7%` (`33/36`) of `Lc` words are completely absent from ALL manuscript prose (`8.3%` vs `Lf 53.1%, OR = 0.080, p = 2.56e-7`)**, and a strict unseen-folio **LOFO 6-feature Container-vs-Plant classifier achieves `AUROC = 0.7226 (2000x perm p = 0.0005)`**! Zero historical plaintext words are claimed.

![Figure 202 — Rosettes 9-Disc Homogeneity, Single-Scribe Cosmo Reversals & Lc Pharma Jars Container Code](../figures/fig202_exp647_649_rosettes_9discs_cosmo_reversals_and_lc_jars.svg)

## 200. 650-Experiment Milestone: Unified 15-Domain Atlas, `5×7` Scribe/Section Orthogonal ANOVA & `Lc` Jars vs `@P0_w0` Headers (`exp650`–`exp652`, `Fig. 203`)

- **`exp650` (`src/exp650_650exp_milestone_unified_2d_10suffix_physical_and_prose_atlas.py`) — 650-Experiment Milestone: Unified 15-Domain 2D & 10-Suffix Physical-Label + Prose Atlas**: Integrates all `15` physical-label (`Lc/Lf/Lz/Ln/Lt/Ls`), diagram (`<fRos>/Cosmo/Zodiac Rings`), and prose (`H_A/P/H_B/B/S/C`) domains (`15×10 chi2 = 6,800.7, p < 1e-300, V = 0.146`; `15×4 chi2 = 1,726.6, V = 0.243`). Blind Odd→Even folio replication across the `6` prose sections hits **`60-cell 10-suffix r = +0.9466 (p = 3.42e-30)`** and **`24-cell 4-liquid r = +0.8998 (p = 2.21e-9)`**. Using ONLY the 10-suffix vector (zero stems or prefixes!), strict unseen-folio **LOFO 5-section classification (`n = 187` folios)** reaches **`Top-1 = 80.21% (150/187, perm p = 0.0010)`** and **`Top-2 = 95.72%`** (`Balneo 94.7%`, `Pharma 81.2%`, `Herbal-A 80.0%`, `Herbal-B 78.1%`, `Q20 72.0%`), while zero-shot physical-label links map `Lf -> Herbal-A` (`cos = 0.963`), `Lt -> Balneo` (`0.867`), and `Lz -> Zodiac Rings` (`0.960`)!
- **`exp651` (`src/exp651_5scribes_by_7sections_orthogonal_variance_decomposition_4liquids.py`) — Orthogonal Variance Decomposition of `-l%` & `V:a%` Across All `5` Davis Scribes × `7` Sections (`n = 208` folios)**: Nested OLS ANOVA cleanly separates physical domain from scribal habit:
  - **`-l%` (`-al/-ol` vs `-ar/-or`)**: `R^2(Scribe) = 3.84%`, `R^2(Section) = 23.76%`, `R^2(Both) = 33.34%` — **Unique Section|Scribe (`+29.50%, F = 12.39, p = 4.22e-13, perm p = 0.001`)** is **`3.08×` larger** than Unique Scribe|Section (`+9.58%, F = 7.04, p = 2.57e-5`)!
  - **`V:a%` (`-al/-ar` vs `-ol/-or`)**: `R^2(Section) = 71.62%`, `R^2(Both) = 72.40%` — **Unique Section|Scribe = `+8.66% (F = 8.78, p = 2.20e-9, perm p = 0.001)`**, whereas **Unique Scribe|Section is COMPLETE NULL (`+0.77%, F = 1.37, p = 0.245, perm p = 0.312`)**!
  - Direct controls confirm **Herbal-B Scribe 2 == Scribe 3 (`-l p = 0.199`, `V:a p = 0.562` NULL)** while **within Scribe 3 alone, Q20 Recipes (`51.7% -l`) > Herbal-B (`38.5% -l, OR = 1.711, p = 0.00256`)**!
- **`exp652` (`src/exp652_lc_pharma_jars_vs_special_nonprose_headers_p0_f66r_f57v.py`) — `Lc` Pharma Jars vs `@P0_w0` Paragraph Headers, `f66r` Margin Key & `f57v` Rings**: Proves `Lc` Jars (`n = 36`) are sharply dissociated from BOTH `@P0_w0` headers (`All_P0_w0 n = 745`: `starts_o 52.8% vs 5.0%, OR = 21.39, p = 2.70e-14`; `p/f 13.9% vs 52.8%, OR = 0.144, p = 3.45e-6`; same-page `Pharma_P0_w0`: `starts_o 52.8% vs 2.3%, p = 1.09e-7`) AND short key glyphs (`f66r/f57v`, `d6D = 5.02–5.71`). Yet **`24 / 31` (`77.4%`) of `Lc`'s 4-char core stems appear in Herbal-A body prose**, proving `Lc` jars are ordinary Currier-A stems wrapped in a dedicated `o- + G:k + non-liquid` container frame! Zero historical plaintext words are claimed.

![Figure 203 — 650-Exp Milestone: Unified 15-Domain Atlas, 5x7 Scribe/Section ANOVA & Lc Jars vs P0 Headers](../figures/fig203_exp650_652_650exp_milestone_unified_atlas_5x7_anova_and_lc_headers.svg)

## 201. Complete 10-Suffix Orthogonal ANOVA, `Lc` Container Frame in Prose & External 5-Genre Latin LOFO Showdown (`exp653`–`exp655`, `Fig. 204`)

- **`exp653` (`src/exp653_all_10suffixes_5scribes_by_7sections_orthogonal_anova.py`) — All 10 Exhaustive Suffixes × (`5` Scribes × `9` Sections) Orthogonal ANOVA**: Extending `Exp651` to all 10 suffix classes proves **Section (Physical Domain) dominates Scribe by `2.92×` across the Full Manuscript (`n = 217` folios: mean `Sec|Scr = +13.48%` vs `Scr|Sec = +4.62%`; `8/10` suffixes Domain-dominant or Pure-Domain)** and by **`3.25×` strictly within Currier-B (`n = 76` folios, Scribes `H2/H3/H5`, Sections `B/C/H_B/S`: mean `Sec|Scr = +29.62%` vs `Scr|Sec = +9.11%`)**! Within Currier-B, **`5/10` suffixes are `PURE_DOMAIN`** (`-dy_other +47.4% p = 3.8e-13`, `-ol +45.4% p = 3.2e-10`, `-edy +32.1% p = 6.3e-7`, `-ey +31.4% p = 3.9e-6`, `-y_bare +18.0% p = 1.6e-3`; all 5 have NULL `Scribe|Section`), whereas **`-in_n` is the SOLE `PURE_SCRIBE` marker in the entire language (`Scribe|Section = +22.72%, p = 1.99e-5` vs `Section|Scribe = +5.07%, p = 0.139` NULL)**!
- **`exp654` (`src/exp654_lc_container_frame_o_gk_nonliquid_prose_reverse_search.py`) — Reverse-Searching `Lc`'s Container Frame (`o- + G:k + Non-Liquid`, `n = 532`) in Prose**: Tracking `o- + G:k + (-y_bare/OTHER_cons)` words (`oky, okam, okchy, olky, okair...`) across all prose reveals a sharp **late-slot / line-final anchor (`mean rel_pos = 0.5905`, Odd `0.5666` / Even `0.6124`)** significantly later than BOTH matched controls (`Ctrl1_o_Gk_Liquid 0.5219, MW p = 7.74e-5`; `Ctrl2_NonO_Gk_NonLiq 0.5089, p = 2.46e-7`), with **`W_last = 24.44%`** (**`3.75×` higher** than `Ctrl1 7.94%, p = 1.10e-14`; **`1.92×`** vs `Ctrl2 14.42%, p = 9.63e-8`), strong suppression of right-neighbor `S:edy` (`OR = 0.346, p = 2.31e-5`), and section peak in Herbal-B (`2.92%`) & Pharma (`1.60%`) vs Balneo (`0.95%, chi2 = 59.54, p = 3.62e-12`).
- **`exp655` (`src/exp655_external_5genre_latin_italian_10suffix_lofo_domain_showdown.py`) — External 5-Genre Latin & Old Italian Zero-Stem 10-Suffix LOFO Showdown (`187` Exact-Length-Matched Folios)**: Confronting MS 408's 10-suffix LOFO (`Top-1 = 80.2%, Top-2 = 95.7%, Macro-F1 = 76.8%, Cramér's V = 0.2094`) against exact-length-matched pseudo-manuscripts proves MS 408 **beats 5 completely different Classical/Medieval Latin authors & genres (*Macer / Apicius / Pliny / Celsus / Vitruvius*) by `+24.1 pp` (`56.1%, V = 0.0924`, `2.27×` smaller V)** and **`+34.2 pp` on Canonical 10 Latin Case Endings (`46.0%, V = 0.0840`)**, and crushes single-author *Celsus* (`36.4%`) and Old Italian (`19.8%`). Strictly within Currier-B (3 sections, `n = 76`), MS 408 (`81.6%, V = 0.1919`) matches 3 sharply distinct medical Latin genres (*Macer* Verse / *Celsus* Prose / *Apicius* Recipes: `86.8%, V = 0.2022`). Zero historical plaintext words are claimed.

![Figure 204 — All 10 Suffixes Domain vs Scribe ANOVA, Lc Container Frame in Prose & External 5-Genre Latin LOFO Showdown](../figures/fig204_exp653_655_10suffix_anova_lc_frame_and_external_5genre_lofo.svg)

## 202. `-in_n` Pure-Scribe Sub-Variant Dissection, Zero-`-m` Pure `-y_bare` `W_last` & Unseen-Scribe LOSO Double Dissociation (`exp656`–`exp658`, `Fig. 205`)

- **`exp656` (`src/exp656_in_n_sole_pure_scribe_marker_subvariants_and_same_stem_audit.py`) — Dissecting `-in_n` (Sole Pure-Scribe Marker) by Sub-Variant (`-aiin / -ain / -in / -n`)**: Strictly within **same-section Herbal-B**, total `-in_n` separates the `3` scribes by **`3.0×` (`H3 23.1% > H2 14.8% > H5 7.8%, chi2 p = 5.95e-12`)**, confirming total `-in_n` rate as a clean scribal volume dial. Remarkably, however, the internal vowel-doubling ratio **`aiin / (aiin + ain)` flips back to `PURE_DOMAIN` (`Sec|Scr = +32.68%, p = 4.45e-6` vs `Scr|Sec = +2.19%, p = 0.297` NULL)**, and across `24` shared stems `H2` and `H3` show identical `aiin%` (`64.0% vs 62.0%, Wilcoxon p = 0.944` NULL)!
- **`exp657` (`src/exp657_ok_vs_ot_2x3_factorial_wlast_m_vs_ybare_dissection.py`) — `2 × 4` Factorial Dissection (`ok-` vs `ot-` × `-m / -y_bare / OTHER_non_m / Liquid`)**: Removing **100% of `-m/-g` tokens**, **pure `-y_bare` (`oky, oty, okchy, otchy...`) STILL surges `3.6–3.8×` at Line-Final `W_last`** on **BOTH `ok-` (`24.1% vs 7.7% Liquid, OR = 3.822, p = 1.92e-10`; Odd `25.7%` / Even `23.0%`)** AND **`ot-` (`19.7% vs 6.5% Liquid, OR = 3.554, p = 1.88e-7`; Odd `23.2%` / Even `16.9%`)**, with `ok- == ot-` on `-y_bare` (`p = 0.271`), proving pure `-y_bare` is an independent line-closing suffix beyond `-m`!
- **`exp658` (`src/exp658_loso_unseen_scribe_pure_domain_5suffixes_cross_scribe_generalization.py`) — Unseen-Scribe LOSO Domain Transfer & Textbook Double Dissociation**: Using ONLY `PureDomain_5Suf` (`-dy_other, -ol, -edy, -ey, -y_bare`; zero stems, zero prefixes, `-in_n` removed):
  - **Train on Scribe 2 ONLY → Test BLIND on Unseen Scribe 3**: **`AUROC = 0.9861 (MW p = 6.74e-6)`** (`5/6` unseen Scribe 5 Herbal-B folios also match `H2_HB`!).
  - **Reverse (Train on Scribe 3 ONLY → Test BLIND on Unseen Scribe 2)**: **`AUROC = 0.9368 (MW p = 1.66e-6)`**!
  - **Complete Double Dissociation**: `PureDomain_5Suf` scores **`80.3%` CurB 3-Section LOFO (`76.5%` 5-Section)** while testing **NULL on same-section Herbal-B Scribe `H2 vs H3` (`0.692, p = 0.176`)**; conversely, `PureScribe_in_n` **collapses on Section LOFO (`10.2%` 5-Sec, `25.0%` CurB 3-Sec)** while **separating same-section Herbal-B Scribe `H2 vs H3` (`AUROC = 0.7917, p = 0.0331`)**! Zero historical plaintext words are claimed.

![Figure 205 — -in_n Scribe Sub-Variants, Zero-m Pure -y_bare W_last & Unseen-Scribe LOSO Double Dissociation](../figures/fig205_exp656_658_in_n_subvariants_ok_ot_factorial_and_loso_double_dissociation.svg)
