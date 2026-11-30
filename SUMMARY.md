# Voynich Manuscript (MS 408) — 5-Minute Executive Summary & 72-Experiment Text + Multimodal Roadmap (`v4.1.0`)

> **Scope & Novelty Note**: This document provides a concise entry point to the **72 reproducible experiments** ([`reproduce_all.py`](reproduce_all.py) — `exp1`–`exp57`, `exp61`–`exp67`, `exp70`–`exp72` text/codicology/forensics/role/HMM suite + `exp58`–`exp60`, `exp65`, `exp68`, `exp69` primary scan computer-vision & `DINOv2` multimodal suite), **19 vector figures** (`figures/`), **17/18-Gate & Mahalanobis-14D Benchmark** ([`BENCHMARK.md`](BENCHMARK.md), [`voynich_bench.py`](voynich_bench.py)), and **Prior Art & Novelty Attribution Guide** ([`PRIOR_ART_AND_NOVELTY.md`](PRIOR_ART_AND_NOVELTY.md)). A plain Japanese overview (`日本語 5分ガイド`) follows immediately after the English summary. **No claim of plaintext decipherment or historical proof is made.**

---

## 1. One-Paragraph Takeaway

Across **72 reproducible experiments** (`125` primary statistical tests; **`85 / 85` positive claims surviving Benjamini–Hochberg FDR < 0.05** and **`52 / 85` surviving Holm–Bonferroni < 0.05**), **4 independent paleographic transcriptions (`ZL`, `IT`, `FG`, `CD`)**, **Leave-One-Scribe-Out (`LOSO`) transfer across all `5 / 5` Davis scribal hands (`mean r = +0.528`, `exp70A`)**, **strict Leave-One-Quire-Out (`LOQO`) group cross-validation across `16 / 16` held-out quires (`p = 1.53e-5`, `exp62B`)**, and **163 primary RGB page scans from Yale Beinecke MS 408 (`137` single-leaf illustrated pages + `26` prose pages in `exp58`–`exp61`, `exp65`, `exp68`, `exp69`, `exp71`)**, MS 408 is **inconsistent with** naive character/syllabic ciphers (`exp1`–`exp2`, `exp24`), memoryless Rugg grilles / FSTs (`exp16`: `7 / 14`), continuous sentence-order prose ciphers across line wraps (`exp49A`: `11 / 14`), unarmored medieval Latin / abjad / Cappelli-abbreviated recipes (`exp62A`: `7 / 17` to `11 / 17`), **a global cross-section relational codebook (`exp66B`: `+Ctrl 4.34x, z = +15.49` vs. MS 408 `1.06x, p = 0.148` null)**, **physical right-margin parchment-squeeze explanations for `-m` shortening, `,` gaps, or `[x:y]` reading doubts (`exp65`, `exp71`: all three decouple from remaining right-margin vellum slack, while `L-1` `[x:y]` doubts concentrate `1.91x` on cursive `-m/-g` closing flourishes, `p = 0.00052`)**, and **folio-specific visual-to-lexical captioning (`exp58`–`exp61`, `exp68`, `exp69`: bridging `exp67 × exp68` shows `DINOv2` root/foliage correlation is `0` on `R3–R4` nominal/`@L` stems [`r = -0.020, p = 0.856`], halves from `+0.081 -> +0.041` when flanking `@P` handwriting is erased, and yields null blind `LOQO` stem retrieval [`p = 0.161`])**. Positively, individual peeled Voynich stems carry **scribe-invariant, quire-invariant positional roles** that predict unseen-quire positions at **`Spearman r = +0.642` (`K = 5` roles, `p = 8.7e-28`) and `r = +0.756` (`p = 3.6e-43`) without any 5-slot or K-means assumption**, survive deleting the Top-50 frequent stems (`r = +0.643`), transfer across all **5 human scribes (`LOSO r = +0.494..+0.560`)** and all **4 transcriptions (`r = +0.762`)**, place `82.5%` of `@L` labels into late/closing nominal roles (`R3+R4`, `0` in `R0` openers, `exp67A`), and align with **MDL/BIC-optimal state count $K^* = 6$** (`Hungarian emission cosine = 0.794–0.799` across random EM seeds, `exp72`).

---

## 2. What Is Empirically Ruled Out vs. What Remains Statistically Compatible (`v4.1.0`)

| Hypothesis Family | Key Experiments | Benchmark Score | Empirical Verdict |
| :--- | :--- | :---: | :--- |
| **1-Stage & 2-Stage Stateful Naibbe / Homophonic Substitution, Syllabaries, Cappelli Contractions** | `exp1`, `exp2`, `exp24` | Keyless solvers recover `19%–34%` on official controls vs. **`0.5%–2.5%` (noise)** on MS 408 | **Falsified** (for tested character/syllable cipher families) |
| **Uncoupled Rugg-Style Cardan Grille & Memoryless Domino FST** | `exp16`, `exp35`, `exp55` | `7 / 14` & `8 / 17` (`Maha_14D = 14.35–42.87`) | **Falsified** (miss cross-line `d=1`, burstiness, 5-slot syntax, idioms, and `C15–C17`) |
| **3-Scale Dirichlet Topic Automaton (`exp21A`) & Continuous Sentence-Order Ciphers (`exp49A`)** | `exp21`, `exp28`, `exp49A` | `11 / 14` (`Maha_14D = 10.01–33.78`) | **Falsified** (`5.10x` clique artifacts in `21A`; `C12 z = -1.20` slot loss in continuous prose) |
| **Unencrypted 1-Line Medieval Latin Pharmacopoeia, Medical Abjad & Cappelli Abbrev. (`exp62A`)** | `exp62A`, `exp72A` | `11 / 17` (Latin 1-Line, `MDL K* = 10`), `9 / 17` (Cappelli), `7 / 17` (Abjad) | **Separated** — 1-line formatting raises Latin from `3/14` to `11/17`, yet `C1` ($H_2 = 3.06–3.22$b), `C4`, `C6`, `C8`, `C14`, `C17` fail |
| **Global Cross-Section Relational Codebook (`exp66B.1`)** | `exp66B` | Cross-section blind stem-pair transfer: `+Ctrl = 4.34x (z = +15.49, p = 0.002)` vs. **`MS 408 = 1.06x (z = +1.10, p = 0.148)`** | **Separated** — MS 408 resets non-adjacent stem-pair couplings across thematic sections |
| **Physical Right-Margin Vellum Exhaustion for `-m`, `,`, or `[x:y]` & Accidental Dittography (`exp64`, `exp65`, `exp71`)** | `exp64`, `exp65`, `exp71` | Slack null on `-m` (`p = 0.898`), `,` (`p = 0.319`), and `[x:y]` (`p = 0.500`); **`L-1` `-m/-g` flourishes `1.91x` `[x:y]` (`p = 0.00052`)** | **Falsified** — line-closing markers and `-m/-g` flourish doubts arise from record-closing morphology, not page-edge collision |
| **Page- or Part-Specific Botanical Captioning (`exp58`–`exp61`, `exp68`, `exp69`)** | `exp58`–`exp61`, `exp68`, `exp69` | Whole-leaf `DINOv2` `p = 0.240`; **`R3–R4` nominal stems vs. root `r = -0.020 (p = 0.856)`**; `LOQO` stem retrieval `p = 0.161` | **Resolved** — half of rectangular `root` `r = +0.081` is flanking `@P` handwriting bleed (`+0.041` after prose erasure); zero nominal/page indexing |
| **Section-Partitioned *De Novo* Workshop vs. Section-Local Lossless 5-Slot Ledger (`exp63`, `exp66`, `exp70`, `exp72`)** | `exp43`–`exp72` | **`18 / 18` (`Compact18 Max |d| = 1.72`; `MDL K* = 6`; `5`-scribe `LOSO r = +0.528`; `K`-free `r = +0.756`)** | **Statistically compatible (`18 / 18`)** — scribe-invariant, `K* = 6` slot-role grammar shared across the entire codex |

---

## 3. Six Established Empirical Pillars

1. **The Physical Line Is an Autonomous Record Independent of Physical Margin Slack (`exp13`, `exp26`, `exp30B`, `exp48`, `exp55`, `exp62B`, `exp65`, `exp71`)**:
   - `Ending -> Onset` coupling resets to `~0%` at line wraps (`exp13A`), spans across `<->` cutouts (`exp48B`), concentrates `95%` of supra-lexical LZMA redundancy inside lines (`exp55`), improves prediction on **`16 / 16` held-out quires (`p = 1.53e-5`, `exp62B`)**, executes `-m` shortening even with `>= 35%` blank right parchment (`p = 0.022`, `exp65A`), and concentrates `L-1` `[x:y]` doubts on cursive `-m/-g` closing flourishes (`6.49%` vs. `3.50%, p = 0.00052`, `exp71C`) rather than tight physical margins (`p = 0.500`).
2. **Scribe-Invariant (`LOSO`), `K`-Free & Multi-Transcriber Functional Stem Roles (`exp23`, `exp32`, `exp50`, `exp67`, `exp70`)**:
   - Individual peeled stems possess intrinsic positional roles that transfer blind from Odd to Even Quires at **`Spearman r = +0.756` (`p = 3.6e-43`) without K-means or 5-slot assumptions**, hold after deleting Top-50 frequent stems (`r = +0.643, p = 6.1e-22`), transfer across **all `5 / 5` Davis scribes under Leave-One-Scribe-Out (`r = +0.494..+0.560`, all `p <= 0.00067`, `exp70A`)**, replicate across `ZL, IT, FG, CD` (`r = +0.762`, `exp67B`), and map `82.5%` of unseen `@L` labels to late/closing nominal roles (`R3+R4`, `0` in `R0` openers).
3. **Five-Scribe Workshop, Copying Forensics, *Vorlage* Primacy & Rosettes (`<fRos>`) (`exp14`, `exp27`, `exp31`, `exp52`, `exp53`, `exp57`, `exp64`)**:
   - Section *Vorlage* ($p = 3.0\times 10^{-15}$) and conjoint bifolia ($p = 4.4\times 10^{-7}$) govern stem inventories; vertical homoeoteleuton eyeskip is null (`p = 0.312`, `exp64A`) and exact adjacent repeats carry **`4.5x` fewer** `[x:y]` doubts (`0.85%` vs. `3.82%, p = 0.0097`, `exp64B`).
4. **Physical Vellum Photometry, Narrow `,` Seams & `@Lc/@Lf` Role Classification (`exp30`, `exp44`, `exp47`, `exp60B`, `exp61C`, `exp65B`)**:
   - Narrow `,` gaps fuse `70.0x` more often in Takahashi `IT` (`exp47A`) with no physical margin squeeze (`p = 0.319`, `exp65B`); Weber ink contrast is flat (`exp60B`); unseen-folio `@Lc` jars vs. `@Lf` plants classify at `LOFO AUROC = 0.676 (p = 0.0004, exp61C)`.
5. **Historical Genre Controls, Cross-Section Tie-Breaking & MDL-Selected `K* = 6` Inverse HMM (`exp62A`, `exp63`, `exp66`, `exp72`)**:
   - Formulaic 1-line Latin (`11 / 17`), Cappelli contractions (`9 / 17`), and medical abjads (`7 / 17`) fail `C1/C4/C6/C8/C14/C17`; MS 408 rejects global cross-section stem pairs (`1.06x, p = 0.148`, `exp66B`); and unsupervised Baum-Welch EM selects **MDL/BIC optimal $K^* = 6$** on MS 408 with reproducible Hungarian-aligned states (`cos = 0.794–0.799`, `Fwd-Rev = +0.560 ± 0.110` b/line across `5` random seeds, `exp72`).
6. **Complete Multimodal Computer-Vision Dissection (`Pixels + Ink Contours + RGB/Grayscale/Prose-Erased DINOv2`, `exp58`–`exp60`, `exp68`, `exp69`)**:
   - Whole-leaf RGB (`exp58`), `24D` pen-ink silhouettes (`exp60A`), and whole-leaf `DINOv2` (`exp68A`) are all null cross-quire (`p = 0.085..0.453`). Furthermore, `exp69` resolves `exp68A`'s `r = +0.076` rectangular root signal: `100%` grayscale keeps `r = +0.081` (`zero pigment leak`), role splitting shows `0` correlation on `R3–R4` nominal/`@L` stems (`r = -0.020, p = 0.856`) vs. `r = +0.080` on `R0–R2` frequent stems, and erasing flanking `@P` handwriting halves `r` to `+0.041` with null blind `LOQO` stem retrieval (`p = 0.161`).

---

## 4. Quick Navigation Map (`exp1`–`exp72` & `Fig. 1`–`Fig. 19`)

| Research Phase | Experiments | Vector Figures | Key Focus |
| :--- | :--- | :--- | :--- |
| **I. Keyless Cipher Falsification** | `exp1`–`exp2`, `exp24` | `Fig. 6` | Official Naibbe controls, 3-slot syllabaries, Cappelli contractions, 2-stage state-armor solver |
| **II. Local Domino, Multi-Transcriber & Line Reset** | `exp3`–`exp6`, `exp13` | `Fig. 1` | `-r/-l` minimal pairs across `ZL/IT/FG/CD`, self-reduplication, `~0%` line-wrap reset |
| **III. Scribes, Bifolia, Markov Order & Outliers** | `exp7`–`exp12`, `exp14`–`exp16`, `exp20` | `Fig. 2`, `Fig. 3` | Davis `S1–S5`, conjoint bifolia, Markov-1 CPT, `f57v` rings, 6-axis fingerprint |
| **IV. Supra-Line Memory, Peeling & Rings** | `exp17`–`exp19`, `exp21`–`exp23`, `exp25`–`exp26` | `Fig. 4`–`Fig. 6` | Cross-line `d=1`, Fano burstiness, hapaxes, `94.5%` lexical freedom, stem peeling, Zodiac rings |
| **V. Topology, Ergonomics, Roots & A↔B Transfer** | `exp27`–`exp38` | `Fig. 7`–`Fig. 10` | PPMI clique/spectral-rank audit, `L-1` `-m` step, `2,668` selective roots, 5-slot syntax, idioms, A↔B bijection |
| **VI. 14-Gate Benchmark, LOQO, *De Novo* & Ledger** | `exp39`–`exp49` | `Fig. 11`–`Fig. 13` | Fixed-slot records, 4-transcriber LOQO, `,` seams, cutouts, calibrated *de novo* (`exp46`) vs. lossless ledger (`exp49B`) |
| **VII. Relational Tie-Breaker, Critic, Doubts & Rosettes** | `exp50`–`exp53` | `Fig. 14` | `Lag-2` vs. `Early↔Late` tie-breaker, Mahalanobis + `Gate 15/16` critic, `[o:a]` doubt map, `<fRos>` Rosettes diagnosis |
| **VIII. Compact 17-Gate Rematch, LZMA, `@L` Labels & OOS** | `exp54`–`exp57` | `Fig. 15` | `17/17` compact lossless ledger, LZMA shuffle audit, `@Lz`/`@Lc`/`@Lf` labels, `206`-folio OOS stack |
| **IX. Multimodal v3.0: Primary Scan Pixels × Stems** | `exp58`–`exp59` | `Fig. 16` | `6,216`-pair Herbal Mantel confound dissection, Currier A/B red-paint shift, `684`-test FDR grid, Quire-13 Balneo pools |
| **X. Ink-Only Shapes, Pharma Multimodal, Genre Controls & Gate 18** | `exp60`–`exp63` | `Fig. 17` | Paint-stripped `24D` ink Mantel & Weber contrast, Pharma `@Lc/@Lf` scans/LOFO, medieval genre/abjad controls & `16/16` quire LOQO, `18/18` split-codex rematch |
| **XI. Forensics, Line-Margin Sync, Tie-Breakers/HMM, Root Roles & `DINOv2`** | `exp64`–`exp68` | `Fig. 18` | Eyeskip/dittography forensics, 1-to-1 scan line-margin sync, multi-seed & cross-section tie-breaker + inverse HMM, blind functional stem roles, `DINOv2-ViT-S/14` part crops |
| **XII. Grayscale/Prose-Erased `DINOv2` × Roles, 5-Scribe `LOSO`, Flourish Doubts & HMM `MDL`** | `exp69`–`exp72` | `Fig. 19` | Hue- & prose-erased `DINOv2` role dissection + `LOQO`, `5/5` scribe `LOSO` & `K`-free (`r=+0.756`) role transfer, `-m/-g` flourish `[x:y]` resolution, `K=2..12` HMM MDL & Hungarian stability |

---

# 日本語 5分ガイド（全72実験：書記横断役割移植・`DINOv2` 精密解剖・HMM最適状態選択版 `v4.1.0`）

### 1. ひとことで言うと何がわかったのか？

全 **72 実験**（主要統計検定 `125` 件のうち **肯定的主張 `85 / 85` 件すべてが多重検定補正 BH-FDR < 0.05 を通過**、`52 / 85` 件が Holm–Bonferroni < 0.05 を通過）・**4種類の独立転写（`ZL`, `IT`, `FG`, `CD`）**・**全 `5 / 5` 名の書記にまたがる未知書記への役割移植（`LOSO 平均 r = +0.528`, `exp70A`）**・**全 `16 / 16` 折丁での未知予測改善（`p = 1.53e-5`, `exp62B`）**・**バイネッケ原画像 `163` ページのコンピュータビジョン＆`DINOv2` 解析** により、`v4.0.0` で開いたすべての問いに明確な決着がつきました（**※自然言語の解読や歴史的断定を主張するものではありません**）。

1. **`Exp69`（`Exp67 × Exp68` 接続：`DINOv2` 根・葉シグナルの正体を完全解明）**：
   - **色味リークの完全否定（`69A`）**：根・葉クロップを **100%白黒（グレースケール）** にして色の違いを完全に消去しても、折丁間偏相関は消えずむしろ強まりました（根：`r = +0.0807, p = 0.0004`、葉：`r = +0.0618, p = 0.0104`）。つまり赤・青絵具のバッチ差ではありません。
   - **役割別分解と「隣接本文テクスチャ写り込み」の発見（`69B`–`69C`）**：ところが本文語幹を `Exp67` の役割クラスに分けて検定すると、**`@L` 植物ラベルが集中する後半名詞役割（`R3–R4`）との相関は完全にゼロ（`r = -0.0195, p = 0.856`）** で、シグナルの100%が前半・中間の高頻度演算子層（`R0–R2`, `r = +0.0795, p = 0.0004`）にありました。そこで矩形クロップ内の植物の横に入り込んでいた **本文 `@P` の手書き文字ピクセルを羊皮紙色で塗りつぶして消去** した結果、相関は **`+0.0807 → +0.0410` と半減** し、未知折丁内での個別ページの語幹予測（`LOQO`）も **`+0.0038 (p = 0.161)` と有意差なし** になりました。すなわち `Exp68A` の微小シグナルの約半分は「細い根の横に写り込んだ本文の微細な筆跡テクスチャを `DINOv2` が読み取っていた効果」であり、植物部位の1対1語彙対応ではないことまでクリーンに切り分けられました。
2. **`Exp70`（全5名の未知書記への役割移植 `LOSO` ＆ 5スロット前提なしの `r = +0.756` 予測）**：
   - **書記を越える共通文法（`70A`）**：Davis（2020）の **5人の筆記者（Scribe 1〜5）を1人ずつ丸ごと学習から除外** しても、残りの書記から学んだ語幹役割が未知の書記の語幹出現位置を **5人全員で有意に予測（`S1: r=+0.533`, `S2: r=+0.560`, `S3: r=+0.533`, `S4: r=+0.521`, `S5: r=+0.494`、平均 `r = +0.528`、すべて `p <= 0.00067`）** しました。
   - **5スロット前提・頻出語依存の完全排除（`70B`）**：クラスタリングや「5スロット」という仮定を一切置かず、奇数折丁の連続平均位置から未知偶数折丁を直接予測すると **`Spearman r = +0.7564 (p = 3.58e-43, Pearson r = +0.7974)`** まで上昇し、**上位50個の頻出語幹をすべて削除しても `r = +0.6433 (p = 6.12e-22)`**、クラスタ数 `K = 3〜8` のすべてで頑健に成立しました。
3. **`Exp71`（行末 `[x:y]` 判読迷いの真の原因：右余白切れではなく `-m / -g` 終止装飾ストローク）**：
   - 同期済み `521` 行で `[x:y]` 判読迷いのある行の物理的な右余白を測ったところ、予想に反して **`[x:y]` 行（右余白 `15.92%`）も通常行（`15.73%`）と右余白の空き具合に差がなく（`p = 0.500`）**、物理的な紙切れ仮説は `[x:y]` についても棄却されました。
   - 全 `4,093` 行を精査すると、行末 `L-1` の `[x:y]` 判読迷いは **語末が `-m / -g` で終わる行末閉鎖語で通常の約2倍（`6.49%` vs `3.50%`, オッズ比 `1.91倍, p = 0.00052`）に跳ね上がり**、しかも右側に広い白紙がある短い段落最終行（2〜5語）でも行中（`1.55%`）より高い（`2.62%`）ことから、行末の判読難は「紙の右端にぶつかったせい」ではなく **1行レコードを閉じる際の `-m / -g` 筆記体ストローク（ペン抜き・字詰め装飾）** に由来することが判明しました。
4. **`Exp72`（教師なし HMM `K = 2〜12` 競争・MDL最適次元 `K* = 6`・初期値再現性）**：
   - 位置ラベルなしの Baum-Welch HMM を `K = 2, 3, 4, 5, 6, 8, 10, 12` で競わせた結果、実手稿 MS 408 では **最小記述長（MDL / BIC）が自動的に `最適状態数 K* = 6` を選択** し（定型ラテン語薬局方では `K* = 10`）、人間の仮定なしに「5スロット＋行頭／行末境界」の次元がデータ自身から逆算されました。また異なる5つのランダム初期値から学習しても、ハンガリアン法で整列した状態出力分布のコサイン類似度は **`0.794〜0.799`**、未知偶数折丁での順方向優位性も **`+0.560 ± 0.110` bits/行（全シードで一貫して正）** と高い再現性を確認しました。
