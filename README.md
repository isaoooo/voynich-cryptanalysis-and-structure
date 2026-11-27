# Keyless Cryptanalysis of the Naibbe Cipher and Within-Folio Structural Constraints in the Voynich Manuscript (MS 408)

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24582518.svg)](https://doi.org/10.5281/zenodo.24582518)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Reproducible](https://img.shields.io/badge/Reproducible-1%20Command-brightgreen.svg)](reproduce_all.py)

This repository provides a self-contained, single-command reproducible verification suite (`python3 reproduce_all.py`) addressing two active questions in quantitative Voynich Manuscript (Yale Beinecke MS 408) research:

1. **Keyless Cryptanalysis of Verbose & Non-Alphabetic Encodings**: Can verbose homophonic bigram/unigram substitution ciphers—specifically **Michael A. Greshko's (2025, *Cryptologia*) official Naibbe cipher**—as well as **monosyllabic tonal 3-slot syllable scripts** and **Cappelli-style 15th-century Latin contractions** be recovered *keyless* without access to cipher tables, and what happens when those validated solvers are applied to MS 408?
2. **Generative & Diagrammatic Constraints in MS 408**: Building upon foundational positional and inter-word observations by Tiltman (1967), Currier (1976), Smith & Ponzi (2020), and Bowern & Lindemann (2021), what drives Voynich's exact adjacent word reduplication (`qokeedy qokeedy` vs. zero `aiin aiin`), minimal-pair coda contrasts (`-r` vs. `-l`), sub-glyph stroke shifts, and local diagram-register shifts?

---

## Quick Start (One-Command Full Reproduction)

Only Python 3.9+ with `numpy` and `scipy` is required. All compact reference files (`2.6 MB` total) are included in `data/`, with zero hardcoded paths or external network calls needed:

```bash
pip install -r requirements.txt
python3 reproduce_all.py
```

Running `python3 reproduce_all.py` (~3 minutes on a laptop CPU) executes all four experiments from scratch and writes machine-readable JSON outputs to `results/`:
- `results/exp1_official_naibbe.json` — Blind unsupervised cryptanalysis of Greshko's official published Naibbe ciphertexts vs. MS 408.
- `results/exp2_syllable_and_contraction.json` — Positive-control keyless recovery of 3-slot Mandarin *Shennong Bencao Jing* & Cappelli-contracted Celsus *De Medicina* vs. MS 408.
- `results/exp3_domino_and_strokes.json` — Within-folio permutation proof of word self-repetition, `-r` vs. `-l` domino coupling, opposing single-stroke polarity toggles, and `c..h` bench closure.
- `results/exp4_diagram_and_negatives.json` — Same-folio `@Lc` vs. `@Lf` container constraints, vertical/radial gradients, full 10-panel `f67–f68` disclosure (including exceptions), and negative semantic controls.

---

## Summary of Main Findings

### 1. Blind Unsupervised Cryptanalysis of Greshko's (2025) Official Naibbe Cipher (`src/exp1_official_naibbe_cryptanalysis.py`)

Greshko (2025) demonstrated that encrypting spaceless Latin or Italian via a 6-table card-drawn unigram/bigram substitution system (*Naibbe cipher*, with `3%` random space deletion) replicates many statistical properties of Voynichese. A central open question was whether official Naibbe ciphertexts admit **ciphertext-only (keyless) recovery** when `naibbe_tables.csv` is unknown.

We introduce a two-stage blind solver:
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

Prior studies established line-boundary glyph preferences (`p/f` on paragraph-initial lines, Tiltman 1967; line-final `-m` and line-as-a-functional-unit, Currier 1976; Bowern & Lindemann 2021) and inter-word character dependencies (`-y` followed by `qo-`, Currier 1976; Smith & Ponzi 2020). Building on those foundations, we report four blind-validated findings (trained on 216 folios, validated on 10 locked held-out folios `f19r, f33r, f39r, f50v, f77v, f82r, f88r, f99v, f107r, f111r`):

1. **Resolution of Exact Adjacent Word Reduplication (`w_i == w_{i+1}`) Under Within-Folio Permutation**:
   - Computing non-circular cross-word `Ending(u) -> Onset(v)` valence strictly on **non-identical** pairs (`u != v`) and benchmarking observed repeats against a **500-iteration Within-Folio Shuffled Null** (eliminating Currier A/B dialect-clustering / Simpson's paradox) shows that immediate word repetition is strongly governed by **self-valence compatibility** (**Spearman $r = +0.562, p = 3.21\times 10^{-8}$**).
   - Self-compatible tokens repeat well above within-folio chance (`qokeedy`: `18` obs vs. `6.84` null = **`2.63x`**; `chol`: `24` vs. `7.96` = **`3.01x`**), whereas self-incompatible high-frequency tokens are strongly suppressed (`aiin`, freq `459`: **`0` obs vs. `7.89` null = `0.00x`**; `daiin`, freq `816`: `11` obs vs. `29.92` null = **`0.37x`**).
2. **Exhaustive Minimal-Pair `-r` vs. `-l` Domino Contrast (Zero Handpicking + 280-Way Familywise Bonferroni)**:
   - Extracting **all `342` `(X+'r', X+'l')` minimal pairs** attested in the corpus (zero manual pair selection), `-r` triggers next-word `a-` (`aiin/ar/al`) at **`18.0%` vs. `3.0%`** on train (**`OR = 7.17x`**, $p = 5.4\times 10^{-113}$) and **`22.9%` vs. `2.1%`** on blind held-out (**`OR = 13.65x`**, $p = 2.8\times 10^{-15}$).
   - Treating **each folio as a single cluster** (`n = 201` paired folios) to eliminate within-folio/within-line non-independence, `-r > -l` holds on **`115` folios vs. `7` folios** (mean diff **`+9.65%`**, 5,000x folio-block bootstrap 95% CI `[+7.99%, +11.37%]`, paired Wilcoxon **$p = 6.05\times 10^{-20}$**). Scanning all $\binom{8}{2}\times 10 = 280$ coda-pair $\times$ onset-initial combinations under strict familywise Bonferroni correction confirms `(-r vs -l) -> d-` ($p_{\text{Bonf}} = 1.3\times 10^{-17}$) and `(-r vs -l) -> a-` (**$p_{\text{Bonf}} = 1.7\times 10^{-17}$**) as the two strongest coda minimal-pair contrasts in MS 408.
3. **Opposing Single-Stroke Polarity Toggles (`k -> t` vs. Exhaustive `ch -> sh`) Under Folio Clustering**:
   - Adding the right loop stroke (`k -> t`) shifts line-interior tokens **rightward** ($\Delta x = +0.052$ train / $+0.049$ blind; **folio-clustered paired Wilcoxon across `193` folios: mean $\Delta x = +0.0626$, 95% block-bootstrap CI `[+0.0476, +0.0786]`, $p = 9.28\times 10^{-13}$**).
   - Conversely, extracting **all `288` attested `('ch'+Y, 'sh'+Y)` minimal pairs** (zero handpicking), adding the top plume stroke (`ch -> sh`) shifts line-interior tokens **leftward** ($\Delta x = -0.055$ train / $-0.068$ blind, $p = 0.0046$; **folio-clustered paired Wilcoxon across `188` folios: mean $\Delta x = -0.0567$, 95% block-bootstrap CI `[-0.0725, -0.0412]`, $p = 7.62\times 10^{-11}$**).
4. **Bench Wrapper `c..h` Immediate `-y/-ey` Closure**:
   - Wrapping `k/t` in a `c..h` bench (`ckh/cth`) increases direct `-y/-ey` termination from `10.5%` to `56.8%` on train (**`OR = 11.17x`**) and `7.4%` to `64.2%` on blind held-out (**`OR = 22.48x`**, $p = 5.4\times 10^{-38}$; **folio-clustered paired Wilcoxon across `190` folios: `+42.86%`, 95% CI `[+39.03%, +46.60%]`, $p = 6.77\times 10^{-31}$**).

---

### 4. Diagram-Mode Couplings, Leave-One-Folio-Out Blind Prediction, and Negative Controls (`src/exp4_diagram_modes_and_negative_controls.py`)

- **Same-Folio Pharmaceutical Container (`@Lc`) vs. Cut-Herb (`@Lf`) Contrast**: Across all 12 Pharmaceutical folios containing `@Lc` apothecary jar labels (`n = 36`), word-final `-or/-ar` is **`0.0%` (`0/36`)** vs. **`14.9%` (`23/154`)** on `@Lf` labels on those exact same 12 folios (same-folio Fisher $p = 0.0090$; **folio-level sign test: `9` folios `@Lf > @Lc` vs. `0` folios `@Lc > @Lf`, 3 zero ties, two-sided $p = 0.0039$**), while compound length $\ge 6$ rises to `86.1%` vs. `48.7%` (**`OR = 6.53x`**, $p = 3.0\times 10^{-5}$).
- **Out-of-Sample Leave-One-Folio-Out (LOFO) Blind Register & Diagram Prediction**: Learning classifier weights strictly on $N-1$ folios and predicting unlabeled text groups on the held-out folio achieves:
  - **Diagram Object Labels (`@L`) vs. Running Paragraphs (`@P`)**: **`33 / 34` folios correct (`97.1%`**, exact binomial $p = 2.0\times 10^{-9}$).
  - **Pharmaceutical Container (`@Lc`) vs. Cut-Herb (`@Lf`) Labels**: **`10 / 12` folios correct (`83.3%`**, exact binomial $p = 0.019$).
  - **Balneological Upper Inflow Half vs. Lower Pool Half** (excluding paragraph-initial lines): **`15 / 19` folios correct (`78.9%`**, exact binomial $p = 0.0096$).
- **Spatial Gradients**: Excluding paragraph-initial lines (`Line 1`), Balneological (`B`) pages show a top-half to bottom-half drop in `qo-` (`27.1% -> 21.7%`, $p = 4.7\times 10^{-6}$) and `-edy` (`28.2% -> 23.2%`, $p = 2.4\times 10^{-5}$) absent in Currier-B Recipes (`qo-` $p = 0.31$). In Astronomical/Cosmological diagrams, `-y` termination steps down radially from inner spokes (`@Ri`: `52.9%`) $\to$ outer spokes (`@Ro`: `44.4%`) $\to$ outer rings (`@Cc`: `34.0%`, $p = 3.1\times 10^{-6}$).
- **Full 10-Panel Quire-9 (`f67–f68`) Disclosure (Including `f68r3` Exception)**: While `f67v1` (Sun, `39.7%` `ee/eo`) vs. `f67r2` (12 Moons, `7.8%` diagram `ee/eo`) and `f68r2` (upper Moon ring `0%` `ee` vs. lower Sun ring `oeeeo/okeeol`) exhibit strong local solar/lunar contrast, `f68r3` (central Moon face surrounded by 8 star segments/Pleiades) exhibits `34.6%` `ee/eo` on its outer `@Cc` ring; all 10 panels are reported in full in `results/exp4_diagram_and_negatives.json`.
- **Negative Lexical/Botanical Controls**: Zero multi-character Herbal page-initial header words (`0/127`) match any Pharmaceutical cut-herb label (`@Lf/@Lp`), `55.5%` (`71/128`) are global hapax legomena, and Petersen/Stolfi's documented cross-section identical-plant pairs show no vocabulary overlap above unrelated pairs (median Jaccard `5.07%` vs. `4.79%`, Mann-Whitney $p = 0.94$).

---

## References & Attribution

1. **Greshko, M. A.** (2025). The Naibbe cipher: a substitution cipher that encrypts Latin and Italian as Voynich Manuscript-like ciphertext. *Cryptologia*. https://doi.org/10.1080/01611194.2025.2566408 (Official benchmark files in `data/greshko_naibbe/` used under Modified MIT License; see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)).
2. **Zandbergen, R., & Landini, G.** (2025). Voynich MS IVTFF Transliteration `ZL3b-n.txt`. https://www.voynich.nu/transcr.html
3. **Currier, P.** (1976). New research on the Voynich manuscript: Proceedings of a seminar.
4. **Tiltman, J. H.** (1967). The Voynich Manuscript: "The Most Mysterious Manuscript in the World". *NSA Technical Journal*.
5. **Smith, E. M., & Ponzi, M.** (2020). Glyph combinations across word breaks in the Voynich manuscript. *Cryptologia*.
6. **Bowern, C., & Lindemann, L.** (2021). The Linguistics of the Voynich Manuscript. *Annual Review of Linguistics*, 7, 285–308.

---

## Citation

```bibtex
@software{isaoooo_2026_24582518,
  author       = {isaoooo},
  title        = {{Keyless Cryptanalysis of the Naibbe Cipher and Within-Folio Structural Constraints in the Voynich Manuscript (MS 408)}},
  year         = 2026,
  publisher    = {Zenodo},
  version      = {v1.0.0},
  doi          = {10.5281/zenodo.24582518},
  url          = {https://doi.org/10.5281/zenodo.24582518}
}
```

