# Voynich Manuscript (MS 408) — 5-Minute Executive Summary & 59-Experiment Text + Multimodal Roadmap (`v3.0.0`)

> **Scope Note**: This document provides a concise, plain-language entry point to the **59 reproducible experiments** ([`reproduce_all.py`](reproduce_all.py) — `exp1`–`exp57` text/codicology suite + `exp58`–`exp59` primary scan computer-vision suite), **16 vector figures** (`figures/`), and **17-Gate / 14D / Mahalanobis Benchmark** ([`BENCHMARK.md`](BENCHMARK.md), [`voynich_bench.py`](voynich_bench.py)). A plain Japanese overview (`日本語 5分ガイド`) follows immediately after the English summary. **No claim of plaintext decipherment is made.**

---

## 1. One-Paragraph Takeaway

Across **59 reproducible experiments** (`90` primary statistical tests; **`63 / 63` positive claims surviving Benjamini–Hochberg FDR < 0.05** and **`38 / 63` surviving Holm–Bonferroni < 0.05**), **4 independent paleographic transcriptions (`ZL`, `IT`, `FG`, `CD`)**, **blind Leave-One-Quire-Out (`LOQO`) & 206-folio out-of-sample cross-validation (`exp42`, `exp57`)**, and **132 primary RGB page scans from Yale Beinecke MS 408 (`exp58`–`exp59`)**, the manuscript is **inconsistent with** naive character/syllabic ciphers (`exp1`–`exp2`, `exp24`), memoryless Rugg grilles / FSTs (`exp16`), continuous sentence-order prose ciphers across line wraps (`exp49A`: fails at `11 / 14`), *and* literal picture-by-picture botanical captioning (`exp58`–`exp59`: apparent `z = +5.70` Herbal pixel-to-stem correlation collapses to null `p = 0.085` once a real `+51%` Currier-B red-crimson pigment shift and scribe/quire batches are controlled!). Instead, MS 408 behaves consistently across prose, circular rings, cutouts, `@L` diagram labels (`exp56`), and the 9-circle Rosettes foldout (`<fRos>`, `exp53`) as a **15th-century workshop system of self-contained 1-line, 5-slot morphological records** copied from section-level *Vorlagen* onto unbound bifolia. Even after expanding the benchmark to **17 Gates (`C1–C17`)** to enforce compact `~5`-character word length (`C15`), prefix-over-suffix 2-char entropy asymmetry (`C16`), and short-span `Lag-2` phrase coupling (`C17`), a **`100.00%`-lossless, key-decodable 15th-century 5-slot apothecary ledger cipher (`Cipher_Compact_Lossless_15c_Ledger`, `exp54`, `6.56` bits/token semantic entropy inside `5.58`-char words)** clears **all `17 / 17` empirical gates simultaneously** while slashing worst-feature adversarial `|Cohen's d|` by **`> 83%` (`16.66 -> 2.83`)**, alongside **`16 / 17`** for zero-vocabulary `Gen_DeNovo_Compact_15c_Workshop` (`5.26` chars).

---

## 2. What Is Empirically Ruled Out vs. What Survives (`v3.0.0`)

| Hypothesis Family | Key Experiments | Benchmark Score | Empirical Verdict |
| :--- | :--- | :---: | :--- |
| **1-Stage & 2-Stage Stateful Naibbe / Homophonic Substitution, Syllabaries, Cappelli Contractions** | `exp1`, `exp2`, `exp24` | Keyless solvers recover `19%–34%` on positive controls vs. **`0.5%–2.5%` (noise)** on MS 408 | **Falsified** (for tested character/syllable cipher families) |
| **Uncoupled Rugg-Style Cardan Grille (`exp16`)** | `exp16`, `exp32`, `exp45` | `7 / 14` (`Maha_14D = 42.87`) | **Falsified** (`6.37x` cliques, zero cross-line `d=1`, collapses to `~200` roots vs. `2,668`) |
| **Memoryless Line-Resetting Domino FST (`exp16`, `exp55`)** | `exp16`, `exp35`, `exp55` | `8 / 14` (`Maha_14D = 14.18`, `LZMA = 1.53` bpc) | **Falsified** (misses cross-line `d=1`, burstiness, 5-slot syntax, idioms, and LZMA density) |
| **3-Scale Dirichlet Topic Automaton (`exp21A`)** | `exp21`, `exp28` | `11 / 14` (`Maha_14D = 33.78`) | **Falsified** by our own `exp28` PPMI topology audit (`5.10x` clique over-clustering vs. `1.00x`) |
| **Continuous Sentence-Order Prose Ciphers (`exp21B`, `exp49A`)** | `exp21B`, `exp28`, `exp49A` | `8 / 14` to `11 / 14` (`Maha_14D = 10.01–12.16`) | **Falsified** — preserving sentence order across line breaks destroys 1-line 5-slot framing (`C12 z = -1.20`) |
| **Page-Specific Picture-to-Word Herbal / Pool Captioning (`exp25B`, `exp58`, `exp59`)** | `exp25B`, `exp58`, `exp59` | `6,216` Herbal scan pairs `p = 0.085` (controlled); `0 / 684` BH-FDR traits; Quire-13 pools `p = 0.778` | **Falsified at individual-page level** — macro-sections govern *Vorlagen*, while page drawings decouple from prose stems |
| **Compact *De Novo* 15c Slot-Morpheme Workshop (`exp46` -> `exp54`)** | `exp43`, `exp46`, `exp54`, `exp55` | `14 / 14` (`exp46`, `Maha = 2.74`) $\to$ **`16 / 17` (`exp54`, `5.26`c, `LZMA = 2.28` bpc)** | **Survives `16 / 17`** (zero MS 408 words; feels mild Rényi-2 arrow tension `z = +6.46` at `5.26`c compression) |
| **Compact 100%-Lossless 15c 5-Slot Apothecary Ledger (`exp49B` -> `exp54`)** | `exp49B`, `exp54`, `exp55` | `14 / 14` (`exp49B`, `Maha = 3.36`) $\to$ **`17 / 17` (`exp54`, `5.58`c, `100.00%` recovery, `6.56` b/tok)** | **Clears ALL `17 / 17` Gates** (`Max |d|` cut `16.66 -> 2.83`; residual `Gate 18` candidate: `L-1` `-m` stem truncation) |

---

## 3. Six Established Empirical Pillars

1. **The Physical Line Is a Self-Contained 5-Slot Record (`exp13`, `exp26`, `exp30B`, `exp35`, `exp39`, `exp42`, `exp48`, `exp55`)**:
   - Cross-word `Ending -> Onset` coupling (`+0.186`b) resets to `~0%` at mid-paragraph line wraps (`exp13A`) and ring start-spokes (`exp26A`), spans continuously across `<->` cutouts (`exp48B`), closes with discrete `-m` on `L-1` & short paragraph-final lines (`exp48A`), predicts unseen quires blindly across all 4 transcriptions (`exp42`), and concentrates `95%` of supra-lexical LZMA algorithmic redundancy strictly inside individual lines (`WordOrd = +0.0863` bpc vs. `LineOrd = +0.0047` bpc, `exp55`).
2. **Deep Root×Suffix Paradigms, Short-Span `Lag-2` Phrases & Null Long-Range Joins (`exp23`, `exp32`, `exp36`, `exp40`, `exp47`, `exp50`)**:
   - `4,876` peeled core stems and `2,668` selective roots (`U = 0.526`), line-bound 2-word (`or.aiin`) & 3-word idioms surviving 100% `,`-fusion (`exp47B`), and significant **`Lag-2` skip-1 root coupling (`z = +3.02, p = 0.0020`)** with null `Lag-3` (`z = +0.25`), `Early↔Late` (`z = +1.31`), and `w_0↔w_last` (`z = -0.15`).
3. **Five-Scribe Workshop, *Vorlage* Primacy, Rosettes (`<fRos>`) & Out-of-Sample Page Prediction (`exp14`, `exp27`, `exp31`, `exp38`, `exp53`, `exp57`)**:
   - Across all `206` held-out `@P` folios (`exp57`), Section *Vorlage* ($p = 3.0\times 10^{-15}$), **strictly opposite-leaf conjoint bifolio partners ($p = 4.4\times 10^{-7}$)**, and the full generative stack (`+0.313` bits/word, $p = 7.3\times 10^{-35}$) significantly predict unseen pages; on the **9-circle Rosettes foldout (`<fRos>`, `Scribe 4`, `exp53`)**, rare stems bridge most strongly to **`Herbal-B` ($p = 0.00067$)** rather than Astronomical folios.
4. **Physical Vellum Ergonomics, Paleographic Doubt Disentanglement & Specialized `@L` Labels (`exp30`, `exp44`, `exp47`, `exp52`, `exp56`)**:
   - Narrow `,` gaps fuse `70.0x` more often as single words in Takahashi `IT` (`exp47A`); `[o:a]`/`?` glyph doubts spike at `L-1` without rising down the page (`p = 0.204`), while `exp17` `d=1` priming is `56.7%` INDELs vs. `16.5%` in `ZL↔IT` misreadings ($p = 2.4\times 10^{-140}$, `exp52B`). In `@L` diagram labels (`exp56`), **Zodiac `@Lz` nymphs (`n = 294`)** show clockwise adjacent `d<=1` priming (`z = +3.59, p = 0.0020`), while **Pharmaceutical `@Lc` apothecary jars (`6.94`c, `8.3%` `-r/-l`, only `16.7%` in `@P` prose)** diverge sharply from **`@Lf` plant-part labels (`5.79`c, `31.2%` `-r/-l`, `59.8%` in `@P` prose; $p = 4.2\times 10^{-5}$)**.
5. **Adversarial Self-Critique & Compact `17 / 17` Rematch (`exp51`, `exp54`)**:
   - After `exp51B` exposed word-length inflation (`9.1–9.8`c vs. `4.91`c) and inverted prefix/suffix entropy in `v2.5` models, `exp54` proves that a prefix-free mixed 1/2-char onset + compact `2–3`c digraph-core ledger (`Cipher_Compact_Lossless_15c_Ledger`) achieves **`17 / 17` gates AND `100.00%` lossless keyed recovery inside `5.58`-char words**, while transparently identifying **Candidate `Gate 18` (`line_final_len_drop_chars`: `-m` shortens `L-1` by `-0.24`c via suffix replacement rather than `+m` appendage)**.
6. **Multimodal Primary Scan Pixels × Peeled Stems (`exp58`–`exp59`)**:
   - Extracting parchment-normalized colorimetry & 32D spatial-opponent embeddings from `132` primary Beinecke RGB scans (`data/ms408_folio_visual_descriptors.json`) reveals a **real physical palette difference between Currier-A and Currier-B Herbal sheets (`+51%` red/crimson paint in Currier B: `4.06%` vs. `2.69%`, $p = 0.00588$, `exp59A`)**. This batch shift creates a **spurious naive visual-to-stem Mantel spike (`z = +5.70, p = 0.0004` across `6,216` pairs)** that collapses to null (`p = 0.085` cross-quire; `0 / 684` stratified BH-FDR trait×stem hits; `p = 0.778` in single-scribe `Quire 13` Balneo pools) once dialect, scribe, and quire are controlled.

---

## 4. Quick Navigation Map (`exp1`–`exp59` & `Fig. 1`–`Fig. 16`)

| Research Phase | Experiments | Vector Figures | Key Focus |
| :--- | :--- | :--- | :--- |
| **I. Keyless Cipher Falsification** | `exp1`–`exp2`, `exp24` | `Fig. 6` | Official Naibbe, 3-slot syllabaries, Cappelli contractions, 2-stage state-armor solver |
| **II. Local Domino, Multi-Transcriber & Line Reset** | `exp3`–`exp6`, `exp13` | `Fig. 1` | `-r/-l` minimal pairs across `ZL/IT/FG/CD`, self-reduplication, `~0%` line-wrap reset |
| **III. Scribes, Bifolia, Markov Order & Outliers** | `exp7`–`exp12`, `exp14`–`exp16`, `exp20` | `Fig. 2`, `Fig. 3` | Davis `S1–S5`, conjoint bifolia, Markov-1 CPT, `f57v` rings, 6-axis fingerprint |
| **IV. Supra-Line Memory, Peeling & Rings** | `exp17`–`exp19`, `exp21`–`exp23`, `exp25`–`exp26` | `Fig. 4`, `Fig. 5`, `Fig. 6` | Cross-line `d=1`, Fano burstiness, hapaxes, `94.5%` lexical freedom, stem peeling, Zodiac rings |
| **V. Topology, Ergonomics, Roots & A↔B Transfer** | `exp27`–`exp38` | `Fig. 7`–`Fig. 10` | PPMI clique/spectral-rank audit, `L-1` `-m` step, `2,668` selective roots, 5-slot syntax, idioms, A↔B bijection |
| **VI. 14-Gate Benchmark, LOQO, *De Novo* & Ledger** | `exp39`–`exp49` | `Fig. 11`–`Fig. 13` | Fixed-slot records, 4-transcriber LOQO, `,` seams, cutouts, calibrated *de novo* (`exp46`) vs. lossless ledger (`exp49B`) |
| **VII. Relational Tie-Breaker, Critic, Doubts & Rosettes** | `exp50`–`exp53` | `Fig. 14` | `Lag-2` vs. `Early↔Late` tie-breaker, Mahalanobis + `Gate 15/16` critic, `[o:a]` doubt map, `<fRos>` Rosettes diagnosis |
| **VIII. Compact 17-Gate Rematch, LZMA, `@L` Labels & OOS** | `exp54`–`exp57` | `Fig. 15` | `17/17` compact lossless ledger vs. `16/17` compact *de novo*, LZMA shuffle audit, `@Lz`/`@Lc`/`@Lf` labels, `206`-folio OOS stack |
| **IX. Multimodal v3.0: Primary Scan Pixels × Stems** | `exp58`–`exp59` | `Fig. 16` | `6,216`-pair Herbal Mantel confound dissection, Currier A/B red-paint shift, `684`-test FDR grid, Quire-13 Balneo pools |

---

# 日本語 5分ガイド（全59実験：テキスト完結編＋マルチモーダル `v3.0.0`）

### 1. ひとことで言うと何がわかったのか？

全 **59 実験**（主要統計検定 `90` 件のうち **肯定的主張 `63 / 63` 件すべてが多重検定補正 BH-FDR < 0.05 を通過**）・**4種類の独立転写（`ZL`, `IT`, `FG`, `CD`）**・**全 `206` ページの未知ページ予測（`exp57`）**・**バイネッケ図書館公開スキャン実画像 `132` ページのコンピュータビジョン解析（`exp58`–`exp59`）** により、次の全体像が確立されました。

1. **棄却された仮説**：単純な換字・音節暗号・中世略記（`exp1`–`exp2`, `exp24`）、記憶のないカード枠や状態機械（`exp16`）、**連続した散文を行またぎで暗号化したモデル（`exp49A`: `11 / 14` 不合格）**、さらに **「各ページの植物イラストの色や形を1ページずつ直接描写している」という単純な絵解き仮説（`exp58`–`exp59`: 書記・方言・折丁を統制すると相関ゼロ）** はすべてデータによって退けられました。
2. **`17 / 17` 全関門を突破した「コンパクト5スロット台帳モデル」**：`v2.6` の敵対的AI検証で見つかった3つの弱点（①単語の短さ `4.3〜5.6` 文字、②語頭2文字＞語末2文字の情報量差、③1語飛ばし `Lag-2` フレーズ結合）を **`Gate 15〜17`** として追加しモデルを全面再設計した結果、**平均 `5.58` 文字という短い単語の中に `6.56` bits/語の意味情報を詰め込み鍵で `100.00%` 完全復元できる15世紀の薬種・処方5スロット台帳暗号（`Cipher_Compact_Lossless_15c_Ledger`, `exp54`）が全 `17 / 17` ゲートを完全制覇** しました（語彙ゼロの手続き生成モデル `Gen_DeNovo_Compact` も `5.26` 文字で **`16 / 17`** に到達し、最大効果量ズレ `|Cohen's d|` を `16.66 → 2.83` へ **83%以上圧縮**）。さらにその上でも残る微差として、**次世代 `Gate 18`（「実手稿の行末 `-m` は語尾に足されるのではなく、語尾を置き換えて単語が `-0.24` 文字短くなる」現象）** まで自動特定しました。

### 2. `v3.0.0`（`exp54`〜`exp59`）の6大成果

- **`exp54`（`17ゲート` 最終決戦 ＆ コンパクト可逆台帳の `17 / 17` 制覇）**：1文字と2文字の接頭辞が絶対に衝突しない「接頭辞フリーコード」と短い2〜3文字語根により、約5文字の極小サイズでも100%可逆な意味台帳と17個の構造規則が完全に両立することを実証しました。
- **`exp55`（汎用データ圧縮 `zlib / bz2 / lzma` による非線形構造監査）**：実手稿（`LZMA = 2.392` bits/char）には行をまたぐ隠れた長距離暗号パターンはほぼ無く（行順シャッフル差 `+0.0047` bpc＝ラテン語の半分）、**圧縮効率の95%以上が「1行内の語順（`+0.0863` bpc）」と「単語内部の形態（`+1.366` bpc）」に集中** しており、コンパクト両モデルと一致しました。
- **`exp56`（非本文 `@L` ラベル総解剖：黄道十二宮ニンフ ＆ 薬学「壺 vs 植物」ラベル）**：黄道十二宮のニンフ・星ラベル（`294` 語）は時計回りに隣り合うラベル同士で **1文字違いの語形変化（`z = +3.59, p = 0.0020`）** を起こしていました。さらに同じ薬学ページ内でも、**「薬壺ラベル `@Lc`」（平均 `6.94` 文字・本文との語幹一致わずか `16.7%`）と「植物パーツラベル `@Lf`」（平均 `5.79` 文字・本文一致 `59.8%`、$p = 4.2\times 10^{-5}$）が明確に別種の語形クラス** に分かれていることを発見しました。
- **`exp57`（全 `206` ページの未知ページ統合予測ベンチマーク）**：学習に使っていない未知ページの語幹分布と単語列を予測させた結果、**セクション種本（$p = 3.0\times 10^{-15}$）**・**物理的に繋がった反対側の二つ折り紙面（同一葉の裏表を除いても $p = 4.4\times 10^{-7}$！）**・**行内ドミノ＋2行参照キャッシュ（合計 `+0.313` bits/語改善、$p = 7.3\times 10^{-35}$）** のすべてが未知ページの予測精度を有意に引き上げました。
- **`exp58`–`exp59`（マルチモーダル新章：実スキャン画像ピクセル × コア語幹の網羅検証と「赤色顔料の交絡」発見）**：
  - 草本単一植物ページ `112` 枚（全 `6,216` ペア）と浴場ページ `20` 枚の高解像度RGB画像から、羊皮紙の色味を補正した16次元植物・顔料特徴と32次元空間色特徴を抽出しました。
  - 何も統制せずに絵と語幹の相関（Mantel検定）を測ると一見 **`z = +5.70 (p = 0.0004)`** の強い相関が出ますが、画像を精査した結果 **「Currier B（書記2）の薬草画は Currier A（書記1）より赤色・朱色顔料が `+51%` 多い（`4.06%` vs `2.69%`, $p = 0.0059$）」という物理的な画材バッチ差** があることを発見しました。
  - 方言・書記・折丁を厳密に統制すると、6,216ペアの絵と語幹の相関は消失し（折丁間 `p = 0.085`、視覚特徴×語幹の684検定で BH-FDR 生存 **`0 / 684` 件**、書記2単独の浴場セクション緑・青プール比較も `p = 0.778`）、**「大分類（セクション）は種本を決めるが、個別ページの絵と本文語幹は1対1の絵解き対応をしていない（あらかじめ絵が描かれた紙面に種本からテキストを書き写した中世工房の制作手順と整合する）」** という決定的な結論が得られました。
