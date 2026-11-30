# Prior Art Attribution, Scope Boundaries, and Original Contributions

This document provides an explicit scholarly separation between **(A) established findings in prior Voynich Manuscript research**, **(B) confound-controlled quantifications and negative/boundary falsifications**, and **(C) original methodological and constructive contributions introduced in this repository**.

---

## 0. Explicit Scope Boundaries and Non-Claims

1. **No Decipherment of MS 408**: This repository **does not decipher** Yale Beinecke MS 408, recovers **zero** historical plaintext words from MS 408, and makes **no claim** regarding historical language identity or authorship.
2. **Meaning of "Partial Keyless Recovery of the Naibbe Cipher"**: The subtitle phrase refers strictly to **`exp1`**, which recovers `24.6%` (`Pliny Naturalis Historia`) and `23.7%` (`Dante Divina Commedia`) of plaintext tokens without the key on **Greshko's (2025) unmodified official Naibbe reference ciphertexts** (`data/greshko_naibbe/`). On Real MS 408, the identical keyless solver yields `1.3%` (`noise floor`), serving as a controlled falsification of unmodified Naibbe encryption on MS 408 rather than a decipherment of the manuscript.
3. **Statistical Compatibility vs. Historical Proof**: Passing `17 / 17` or `18 / 18` structural gates establishes **statistical compatibility** under explicit quantitative tests, not historical proof of how the 15th-century manuscript was produced. Indeed, a central result of `exp49`, `exp54`, and `exp63` is that **both** a Voynich-free *de novo* slot-morpheme procedure **and** a `100.00%`-lossless, key-decodable compact 5-slot apothecary ledger clear all `18 / 18` gates simultaneously.

---

## 1. Category A — Replications and Quantitative Baselines Built on Prior Art

The structural diagnostics in this repository build directly upon foundational paleographic, codicological, and statistical discoveries in Voynich scholarship:

| Prior Scholarship | Core Discovery in Prior Literature | Where Replicated / Standardized Here |
| :--- | :--- | :--- |
| **Currier (1976)** | Two statistical dialects ("Language A" and "Language B"), strong word-ending / word-initial regularities, and the physical line functioning as a self-contained unit. | Re-quantified via unsupervised bimodality (`Ashman's D = 4.92`, `exp14C`), `LOQO` cross-quire classification (`exp7B`), and within-folio line-wrap reset (`exp13A`). |
| **Zandbergen & Landini (1998–2023)** | Standardized IVTFF transcription (`ZL3b-n`), locus taxonomy (`@P, @L*, @R, @C`), `[x:y]` paleographic doubt markup, and `,` uncertain narrow-space encoding. | Parsed via [`src/ivtff_parser.py`](src/ivtff_parser.py); cross-checked against Takahashi (`IT`), Friedman (`FG`), and Currier (`CD`) in `exp5`, `exp42`, `exp47`, and `exp52`. |
| **Rugg (2004)** | 16th-century Cardan grille over a prefix/middle/suffix syllable table as a *de novo* mechanical text generator. | Implemented as an explicit benchmark stream in `exp16`, `exp21`, and `BENCHMARK.md` (`7 / 14` gates). |
| **Stolfi (1997–2005); Reddy & Knight (2011)** | Rigid word-internal character slot templates (crust-mantle-core), anomalously low conditional character entropy ($H_2$), page-level thematic word clustering, and morphological divergence between labels and prose. | Standardized in `exp4`, `exp8`, `exp15B`, `exp16`, `exp22B`, and `exp32`. |
| **Davis (2020)** | Paleographic attribution of five scribal hands (`S1`–`S5`), quire/bifolio codicology, and mixed-scribe Herbal-B collaboration. | Used via IVTFF `$H, $Q, $B` metadata to stratify scribe-invariant vs. scribe-specific habits (`exp11`, `exp14B`, `exp27`, `exp31`). |
| **Timm & Schinner (2020); Bowern & Lindemann (2021)** | Elevated 1-edit (`d = 1`) word similarity / self-citation dynamics and comprehensive review of Voynich linguistic vs. non-linguistic regularities. | Tested across adjacent lines (`exp17`), vertical columns (`exp33`), global PPMI co-occurrence graphs (`exp28`–`exp29`), and paleographic confusion matrices (`exp52B`). |
| **Greshko (2025)** | The Naibbe cipher: a historically plausible 15th-century Italian playing-card/dice verbose homophonic bigram cipher matching character entropy and Zipf slope. | Evaluated directly on Greshko's official tables and reference ciphertexts (`exp1`, `exp24`). |

---

## 2. Category B — Confound-Controlled Refinements and Empirical Falsifications

Several apparent regularities in MS 408 can arise as artifacts of dialect mixing, scribal hand shifts, codex binding order, or colorist batches. The following experiments isolate or falsify specific confounds:

1. **Line-Wrap Reset vs. Circular Rings and Cutout Split Lines (`exp13A`, `exp26A`, `exp48B`)**:
   - Within homogeneous folios, `Ending -> Onset` domino mutual information drops to `~0%` across physical line wraps (`p >= 0.44`), whereas continuous circular `@R/@C` rings retain coupling around the circumference (`+0.1618` bits, `p = 0.0005`) and prose lines split horizontally across botanical cutouts carry significant 5-slot continuity (`dLL = +0.01206` b/tok, `p = 0.0250`).
2. **Dialect- and Scribe-Controlled Conjoint Bifolio Similarity (`exp14B`, `exp20A`, `exp57A`)**:
   - Restricting strictly to pairs sharing the **same Quire, same Currier Dialect, and same Davis Scribe**, non-adjacent conjoint halves of the same folded parchment sheet (`bifolio`) remain more similar (`0.4981`) than reading-adjacent pages on different sheets (`0.3550`, leaf-block permutation `p = 0.0002`), and held-in opposite conjoint halves improve unseen-folio stem prediction (`p = 4.40e-7`).
3. **Multimodal Primary-Scan Falsification of Whole-Page Captioning & Localized `DINOv2` Botanical Anatomy (`exp25B`, `exp58`–`exp61`, `exp68`)**:
   - Across `112` single-plant Herbal scans (`6,216` pairs) extracted from the Yale Beinecke facsimile PDF, naive visual-to-stem Mantel correlation (`z = +5.70, p = 0.0004`) is driven by a physical `+51%` red/crimson pigment increase in Currier-B Herbals (`p = 0.0059`, `exp59A`) plus quire batching, collapsing to null cross-quire on whole-leaf descriptors (`p = 0.0848` in `exp58A`; `z = +0.10, p = 0.453` on paint-stripped `24D` pen-ink silhouettes in `exp60A`; and `p = 0.240` on whole-leaf `DINOv2-ViT-S/14` embeddings in `exp68A`). By contrast, localized `DINOv2-ViT-S/14` botanical part crops (`exp68A`) detect a modest (`r = +0.063..+0.076`, explaining `< 1%` of pairwise variance) cross-quire covariance in subterranean `root/rhizome` (`p = 0.0016`) and `foliage` (`p = 0.0072`) zones even after partialing out page text length and illustration area, while exact `120`-permutation (`5`-folio) page-clustered permutations on `15` Pharmaceutical plant tiers confirm zero cross-folio `@Lf` label-to-plant-row matching (`p = 0.733`, `exp68B`).
   - Across `19` single-scribe Quire-13 Balneological pages (`exp59C`), green pool coverage (`0.00%–6.86%`) does not correlate with stem similarity (`p = 0.778`).
   - Across `16` Pharmaceutical folios (`exp61A`), `@Lf` plant-part labels share the section-level `$I=P` lexical register (`59.8%` in `@P` prose vs. `16.7%` for `@Lc` container labels, `exp56B`), but show zero excess recurrence on the **same** folio (`17.73%` vs. `17.69%` cross-folio null, `p = 0.549`) or paired row tier (`p = 0.376`).
4. **Separation of `d = 1` Morphological Priming, Copying Forensics & Line-Margin Slack (`exp52`, `exp60B`, `exp64`, `exp65`)**:
   - Cross-transcriber `ZL ↔ IT` disagreements consist `83.5%` of equal-length substitutions (`o ↔ a`, `s ↔ r`), whereas cross-line `d = 1` priming consists `56.7%` of length-changing `e/i` insertions/deletions (`p = 2.4e-140`, `exp52B`).
   - Direct pixel photometry across `123` scans (`exp60B`) shows flat local Weber ink contrast both horizontally at `L-1` (`+0.32%, p = 0.339`) and vertically down the page (`-0.11%, p = 0.868`), while `[x:y]` doubts spike identically at `L-1` on Rectos (`3.47%, 2.25x`, fore-edge) and Versos (`3.46%, 2.21x`, gutter; `p = 1.000`). Furthermore, zero-width-leakage 1-to-1 line synchronization across `521` validated prose lines (`Spearman r = +0.538, p = 2.2e-40`, `exp65`) shows that mid-paragraph `-m` lines and non-`-m` lines leave indistinguishable right-margin parchment slack (`16.31%` vs. `15.57%`, paired Wilcoxon `p = 0.898`), `-m` words remain `-1.02` chars shorter even when `>= 35%` of the right parchment is blank (`p = 0.022`), and narrow `,` lines show no physical right-margin squeeze (`p = 0.319`); meanwhile scribal copying forensics (`exp64`) find null vertical homoeoteleuton eyeskip (`p = 0.312`) and `4.5x` fewer `[x:y]` doubts on exact word repeats (`0.85%` vs. `3.82%, p = 0.0097`).

---

## 3. Category C — Original Methodological and Constructive Contributions

1. **Keyless Cryptanalysis of Unmodified Naibbe & Necessary Armor Characterization (`exp1`, `exp24`)**:
   - Demonstrates anchored frequency-homomorphic keyless recovery on Greshko's (2025) official Naibbe ciphertexts and proves constructively why defeating two-stage stem peeling (`exp23`–`exp24`) requires prefix-free positional/domino affixation combined with Zipf-calibrated root spaces.
2. **Unsupervised Commutation Peeling, 4-Transcriber `LOQO` 5-Slot Line Grammar & Quire-Grouped Prediction (`exp23`, `exp35`, `exp39`, `exp42`, `exp50`, `exp57`, `exp62B`)**:
   - Derives boundary-excluded interior 5-slot positional syntax (`z = +15.7` to `+16.4`) that transfers across `ZL, IT, FG, CD` under Leave-One-Quire-Out (`LOQO`) blind evaluation (`mean r = +0.708..+0.756`, `exp42`), exhibits short-span `Lag-2` skip-1 coupling (`z = +3.02`) without `Early ↔ Late` clause leakage (`z = +1.31`, `exp50`), and improves out-of-sample full-word cross-entropy across **`16 / 16` held-out quires** (`+0.247` bits/word, quire-level Wilcoxon `p = 1.53e-5`, `exp62B`).
3. **Realistic Historical Genre & Orthographic Controls on the `17`-Gate Benchmark (`exp62A`)**:
   - Evaluates corpus-derived **1-line-per-entry Medieval Latin Pharmacopoeia (`11 / 17` gates)**, **Consonant-Skeleton Medical Abjad (`7 / 17`)**, and **Cappelli-Style Heavily Abbreviated Pharmacopoeia (`9 / 17`)**, pinpointing the exact structural gates (`C1` low $H_2$, `C4` self-valence reduplication, `C6` cross-line `d = 1` priming, `C8` `Line 1` header hapax, `C14` arrow symmetry, `C17` `Lag-2` locality) that unarmored abbreviated/formulaic natural-language recipes still fail.
4. **The Open `17 / 18`-Gate, Mahalanobis-14D & Split-Codex Adversarial Benchmark (`voynich_bench.py`, `exp41`–`exp54`, `exp63`, `exp66A`)**:
   - Provides a zero-extra-dependency CLI (`voynich_bench.py`) evaluating `C1`–`C17` plus model-set-invariant `Maha_14D` (`exp51A`).
   - Formalizes `Gate C18` (`-m` suffix-truncation line-end shortening) and demonstrates under **strict Odd-Quire -> Blind Even-Quire evaluation (`exp63`, `exp66A`)** that **both** an AST-verified Voynich-free *de novo* workshop model (`Gen_DeNovo_Gate18_15c_Workshop`; uncherry-picked consecutive seeds `6601..6605` averaging `17.0 / 18` with `seed=6604` hitting `18 / 18` independently, and `Gen_CompactLen18` reaching `Blind Max |d| = 1.72`) **and** a `100.00%`-lossless, key-decodable compact 5-slot apothecary ledger (`Cipher_Gate18_Lossless_15c_Ledger`) clear **`18 / 18` gates** simultaneously.
5. **Cross-Section Relational Tie-Breaking, Unsupervised Inverse Latent-Slot HMM & Blind Functional Root Roles (`exp66B`, `exp67`)**:
   - Breaks the tie against a **global cross-section relational codebook**: while a positive-control global recipe ledger exhibits `4.34x` (`z = +15.49, p = 0.0020`) cross-section non-adjacent stem-pair transfer onto unseen Even-Quire sections, Real MS 408 shows `1.06x` (`z = +1.10, p = 0.148` null), matching section-partitioned *Vorlagen* (`exp66B.1`).
   - Recovers MS 408's forward-vs-reverse directional line likelihood (`+0.339` bits/line, `58.4%` lines, Viterbi slot monotonicity `r = +0.149`) via an unsupervised `K = 6` Baum-Welch HMM with zero positional labels (`exp66B.2`), and predicts unseen Even-Quire stem slot positions from Odd-Quire functional root roles at **`Spearman r = +0.642` (`p = 8.7e-28`, `80.6%` non-decreasing transitions, `exp67A`)**, replicated independently across all four transcriptions `ZL, IT, FG, CD` (`mean folio role r = +0.762`, `mean exact-token role r = +0.594`, `exp67B`).
