# Voynich Manuscript (MS 408) — 5-Minute Executive Summary & 68-Experiment Text + Multimodal Roadmap (`v4.0.0`)

> **Scope & Novelty Note**: This document provides a concise entry point to the **68 reproducible experiments** ([`reproduce_all.py`](reproduce_all.py) — `exp1`–`exp57`, `exp61`–`exp67` text/codicology/forensics/role suite + `exp58`–`exp60`, `exp65`, `exp68` primary scan computer-vision & `DINOv2` multimodal suite), **18 vector figures** (`figures/`), **17/18-Gate & Mahalanobis-14D Benchmark** ([`BENCHMARK.md`](BENCHMARK.md), [`voynich_bench.py`](voynich_bench.py)), and **Prior Art & Novelty Attribution Guide** ([`PRIOR_ART_AND_NOVELTY.md`](PRIOR_ART_AND_NOVELTY.md)). A plain Japanese overview (`日本語 5分ガイド`) follows immediately after the English summary. **No claim of plaintext decipherment or historical proof is made.**

---

## 1. One-Paragraph Takeaway

Across **68 reproducible experiments** (`114` primary statistical tests; **`77 / 77` positive claims surviving Benjamini–Hochberg FDR < 0.05** and **`45 / 77` surviving Holm–Bonferroni < 0.05**), **4 independent paleographic transcriptions (`ZL`, `IT`, `FG`, `CD`)**, **strict Leave-One-Quire-Out (`LOQO`) group cross-validation across `16 / 16` held-out quires (`p = 1.53e-5`, `exp62B`)**, and **163 primary RGB page scans from Yale Beinecke MS 408 (`137` single-leaf illustrated pages + `26` prose pages in `exp58`–`exp61`, `exp65`, `exp68`)**, the manuscript is **inconsistent with** naive character/syllabic ciphers (`exp1`–`exp2`, `exp24`), memoryless Rugg grilles / FSTs (`exp16`: `7 / 14`), continuous sentence-order prose ciphers across line wraps (`exp49A`: `11 / 14`), unarmored medieval Latin / abjad / Cappelli-abbreviated recipes (`exp62A`: `7 / 17` to `11 / 17`), **a global cross-section relational codebook (`exp66B`: positive control `4.34x, z = +15.49, p = 0.002` vs. MS 408 `1.06x, z = +1.10, p = 0.148` null)**, **right-margin parchment-squeeze explanations of `-m` shortening or narrow `,` gaps (`exp65`: mid-paragraph `-m` slack `16.31%` vs. `15.57%, p = 0.898`; wide-slack `-m` words still `-1.02`c shorter, `p = 0.022`)**, and **whole-page picture-to-word captioning (`exp58`–`exp61`, `exp68A`: whole-leaf `DINOv2` cross-quire `p = 0.240`; Pharma `120`-perm page-clustered `@Lf` `p = 0.733`)**. At the same time, localized self-supervised **`DINOv2-ViT-S/14` botanical part crops (`exp68A`)** uncover a modest (`r = +0.063..+0.076`, `< 1%` pairwise variance) cross-quire covariance in subterranean `root/rhizome` (`p = 0.0016`) and `foliage` (`p = 0.0072`) zones surviving `(Dialect, Scribe, Quire)` stratification and text-length/area partialing; **blind Odd-Quire $\to$ Even-Quire functional root roles (`exp67`)** predict unseen-quire stem slot positions at **`Spearman r = +0.642` (`p = 8.7e-28`, `80.6%` non-decreasing transitions; `82.5%` of `@L` labels in late/closing nominal roles `R3+R4`)** across all 4 transcriptions (`mean folio role r = +0.762`); and **unsupervised `K = 6` Baum-Welch inverse HMM (`exp66B`)** recovers MS 408's forward-vs-reverse line likelihood (`+0.339` bits/line, `58.4%` lines) without positional labels, while both Voynich-free *de novo* synthesis and a `100.00%`-lossless section-local 5-slot ledger satisfy `18 / 18` gates (`exp63`, `exp66A`).

---

## 2. What Is Empirically Ruled Out vs. What Remains Statistically Compatible (`v4.0.0`)

| Hypothesis Family | Key Experiments | Benchmark Score | Empirical Verdict |
| :--- | :--- | :---: | :--- |
| **1-Stage & 2-Stage Stateful Naibbe / Homophonic Substitution, Syllabaries, Cappelli Contractions** | `exp1`, `exp2`, `exp24` | Keyless solvers recover `19%–34%` on official controls vs. **`0.5%–2.5%` (noise)** on MS 408 | **Falsified** (for tested character/syllable cipher families) |
| **Uncoupled Rugg-Style Cardan Grille & Memoryless Domino FST** | `exp16`, `exp35`, `exp55` | `7 / 14` & `8 / 17` (`Maha_14D = 14.35–42.87`) | **Falsified** (miss cross-line `d=1`, burstiness, 5-slot syntax, idioms, and `C15–C17`) |
| **3-Scale Dirichlet Topic Automaton (`exp21A`) & Continuous Sentence-Order Ciphers (`exp49A`)** | `exp21`, `exp28`, `exp49A` | `11 / 14` (`Maha_14D = 10.01–33.78`) | **Falsified** (`5.10x` clique artifacts in `21A`; `C12 z = -1.20` slot loss in continuous prose) |
| **Unencrypted 1-Line Medieval Latin Pharmacopoeia, Medical Abjad & Cappelli Abbrev. (`exp62A`)** | `exp62A` | `11 / 17` (Latin 1-Line), `9 / 17` (Cappelli), `7 / 17` (Abjad) | **Separated** — 1-line formatting raises Latin from `3/14` to `11/17`, yet `C1` ($H_2 = 3.06–3.22$b), `C4`, `C6`, `C8`, `C14`, `C17` fail |
| **Global Cross-Section Relational Codebook (`exp66B.1`)** | `exp66B` | Cross-section blind stem-pair transfer: `+Ctrl = 4.34x (z = +15.49, p = 0.002)` vs. **`MS 408 = 1.06x (z = +1.10, p = 0.148)`** | **Separated** — MS 408 resets non-adjacent stem-pair couplings across thematic sections |
| **Physical Right-Margin Squeeze for `-m` Shortening / `,` Gaps & Messy Dittography (`exp64`, `exp65`)** | `exp64`, `exp65` | Mid-para `-m` slack `16.31%` vs. `15.57%` (`p = 0.898`); exact repeats `4.5x` fewer `[x:y]` doubts (`p = 0.0097`) | **Falsified** — `-m`, `,`, and reduplication behave as autonomous grammatical/procedural rules |
| **Whole-Page Captioning vs. Localized Botanical Anatomy (`exp58`–`exp61`, `exp68`)** | `exp58`–`exp61`, `exp68` | Whole-leaf `DINOv2` cross-quire `p = 0.240`; **`DINOv2` `root` crop `r = +0.076 (p = 0.0016)` & `foliage` `r = +0.063 (p = 0.0072)`** | **Refined** — whole-page captioning fails, but localized root/foliage morphology retains weak (`< 1%` var.) cross-quire covariance |
| **Section-Partitioned *De Novo* Workshop vs. Section-Local Lossless 5-Slot Ledger (`exp63`, `exp66`)** | `exp43`–`exp66` | **`18 / 18` (`exp63`; `5`-seed mean `17.0/18`, max `18/18`; `Compact18 Max |d| = 1.72`)** | **Statistically compatible (`18 / 18`)**; unsupervised `K=6` inverse HMM recovers `+0.339` b/line forward-vs-reverse geometry |

---

## 3. Six Established Empirical Pillars

1. **The Physical Line Is an Autonomous 5-Slot Record Independent of Physical Margin Slack (`exp13`, `exp26`, `exp30B`, `exp35`, `exp39`, `exp42`, `exp48`, `exp55`, `exp62B`, `exp65`)**:
   - Cross-word `Ending -> Onset` coupling (`+0.186`b) resets to `~0%` at mid-paragraph line wraps (`exp13A`), spans continuously across `<->` cutouts (`exp48B`), concentrates `95%` of supra-lexical LZMA redundancy inside lines (`exp55`), improves unseen-quire prediction across **`16 / 16` held-out quires (`p = 1.53e-5`, `exp62B`)**, and executes `-m` closing shortening even when `>= 35%` of the right parchment margin is blank (`4.77`c vs. `5.79`c, `p = 0.022`, `exp65A`).
2. **Blind Out-of-Quire Functional Root Roles, Late-Nominal `@L` Labels & `Lag-2` Locality (`exp23`, `exp32`, `exp50`, `exp56`, `exp61`, `exp67`)**:
   - Unsupervised Odd-Quire stem roles predict Blind Even-Quire stem slot positions at **`Spearman r = +0.642` (`p = 8.7e-28`, `80.6%` non-decreasing transitions, `exp67A`)** and replicate across `ZL, IT, FG, CD` (`mean folio role r = +0.762`, `mean token r = +0.594`, `exp67B`), while `82.5%` (`47 / 57`) of unseen-quire `@L` labels map to late/closing nominal roles (`R3 + R4`, `0` in `R0` paragraph openers), refuting the line-heading hypothesis for `@L` labels.
3. **Five-Scribe Workshop, Copying Forensics, *Vorlage* Primacy & Rosettes (`<fRos>`) (`exp14`, `exp27`, `exp31`, `exp52`, `exp53`, `exp57`, `exp64`)**:
   - Section *Vorlage* ($p = 3.0\times 10^{-15}$) and conjoint bifolio partners ($p = 4.4\times 10^{-7}$, `exp57A`) govern stem inventories; vertical homoeoteleuton eyeskip is null (`6.58%` vs. `5.77%` distant, `p = 0.312`, `exp64A`) while exact adjacent repeats carry **`4.5x` fewer** paleographic `[x:y]` doubts (`0.85%` vs. `3.82%, p = 0.0097`, `exp64B`), confirming deliberate rule-governed emission rather than messy copying errors.
4. **Physical Vellum Photometry, Narrow `,` Morpheme Seams & `@Lc/@Lf` Role Classification (`exp30`, `exp44`, `exp47`, `exp60B`, `exp61C`, `exp65B`)**:
   - Narrow `,` gaps fuse `70.0x` more often in Takahashi `IT` (`exp47A`) and show zero physical right-margin squeeze on synced scans (`15.43%` vs. `15.94%` slack, `p = 0.319`, `exp65B`); pixel Weber ink contrast is flat horizontally and vertically (`exp60B`), and pure morphology classifies unseen-folio `@Lc` jars vs. `@Lf` plants at `LOFO AUROC = 0.676 (p = 0.0004, exp61C)`.
5. **Historical Genre Controls, Cross-Section Tie-Breaking & Unsupervised Inverse HMM (`exp62A`, `exp63`, `exp66`)**:
   - Formulaic 1-line Latin (`11 / 17`), Cappelli contractions (`9 / 17`), and medical abjads (`7 / 17`) fail `C1/C4/C6/C8/C14/C17` (`exp62A`); MS 408 rejects global cross-section stem-pair carry-over (`1.06x, p = 0.148` vs. `+Ctrl 4.34x, p = 0.002`, `exp66B.1`); and an unsupervised `K = 6` Baum-Welch HMM recovers MS 408's forward-vs-reverse line likelihood (`+0.339` b/line, `exp66B.2`).
6. **Second-Generation Multimodal Computer Vision (`Classical Pixels + Ink Contours + DINOv2-ViT-S/14`, `exp58`–`exp60`, `exp68`)**:
   - Whole-leaf color (`exp58`), paint-stripped `24D` pen-ink contours (`exp60A`), and whole-leaf `DINOv2-ViT-S/14` embeddings (`exp68A`) all drop to null across quires (`p = 0.085..0.453`), whereas localized `DINOv2` `root/rhizome` (`r = +0.076, p = 0.0016`) and `foliage` (`r = +0.063, p = 0.0072`) crops plus Top-20 `canopy/blossom` twins (`p = 0.0040`) reveal weak, localized cross-quire botanical-anatomy covariance without 1-to-1 page or tier naming (`Pharma LOFO root AUROC = 0.860`, cross-folio `@Lf` page-clustered `p = 0.733`, `exp68B`).

---

## 4. Quick Navigation Map (`exp1`–`exp68` & `Fig. 1`–`Fig. 18`)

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

---

# 日本語 5分ガイド（全68実験：物理余白同期・機能役割予測・`DINOv2` 部分クロップ版 `v4.0.0`）

### 1. ひとことで言うと何がわかったのか？

全 **68 実験**（主要統計検定 `114` 件のうち **肯定的主張 `77 / 77` 件すべてが多重検定補正 BH-FDR < 0.05 を通過**、`45 / 77` 件が Holm–Bonferroni < 0.05 を通過）・**4種類の独立転写（`ZL`, `IT`, `FG`, `CD`）**・**全 `16 / 16` 折丁での完全未知予測改善（`p = 1.53e-5`, `exp62B`）**・**イェール大学バイネッケ図書館の原画像 `163` ページ（図版 `137` ページ＋散文 `26` ページ）のコンピュータビジョン＆自己教師あり基盤モデル `DINOv2-ViT-S/14` 解析（`exp58`–`exp61`, `exp65`, `exp68`）** により、次の知見が得られました（**※自然言語の解読や歴史的断定を主張するものではありません**）。

1. **物理余白と筆写エラーの直接検証（ルートA：`exp64`–`exp65`）**：
   - **筆写エラー鑑識（`exp64`）**：上下の行で似た語の直後に起きる「目移り（縦方向ホモエオテレウトン）」は横方向の遠い位置と有意差がなく（`6.58%` vs `5.77%, p = 0.312`）、隣接する完全同一語の反復（例：`chol.chol`）では書き損じや判読迷い `[x:y]` が通常の **4.5分の1（`0.85%` vs `3.82%, p = 0.0097`）** に減っており、語反復がうっかりミス（重複誤写）ではなく意図的・規則的な出力であることが示されました。
   - **原画像1行ごとの右余白同期（`exp65`）**：横幅情報を一切使わずに原画像の行位置と転写を同期し（検証済み `521` 行で文字数と実測ピクセル行幅の相関 `r = +0.538, p = 2.2e-40`）、段落途中の行で比較すると、**行末 `-m` 行と非 `-m` 行の物理的な右余白の空き具合はまったく同じ（`16.31%` vs `15.57%`, フォリオ内対比較 `p = 0.898`）** であり、右側に `35%` 以上の広い白紙が残る短い行でも **`-m` 語は依然として非 `-m` 語より `1.02` 文字短い（`4.77` vs `5.79` 文字, `p = 0.022`）** ことが判明しました。また狭い隙間 `,` のある行も右余白の詰まりとは無関係（`p = 0.319`）であり、`-m` 短縮と `,` 接合が「紙の右端が足りなくなって詰めた結果」ではなく **自律的な行末文法・形態素接合** であることを画像実測で実証しました。
2. **`18 / 18` 同点の切り分け・逆問題HMM・未知折丁での機能役割予測（ルートB：`exp66`–`exp67`）**：
   - **セクション横断ペアによる台帳仮説の切り分けと教師なし逆問題HMM（`exp66`）**：全セクション共通の材料・処方ペアを持つ「全巻共通コードブック対照モデル」では未知折丁の別セクションでも語幹ペア共起が `4.34倍 (z = +15.49, p = 0.002)` に跳ね上がるのに対し、**実手稿 MS 408 は `1.06倍 (z = +1.10, p = 0.148)` で有意差がなく、セクションごとに独立した参照表（*Vorlage*）を持つ構造** と一致しました。また位置ラベルを一切与えずに奇数折丁だけで学習した `K = 6` 隠れマルコフモデル（Baum-Welch逆推定）は、未知の偶数折丁で順方向と逆方向の対数尤度差（`+0.339` bits/行、順方向優位 `58.4%`）とスロット進行（`r = +0.149`）を自動復元しました（連続5シード `6601..6605` の無作為評価でも平均 `17.0 / 18`、`seed=6604` で独立に `18 / 18` を通過し、語長調整版では `Max |d| = 1.72` まで縮小）。
   - **語幹の機能役割クラスタリングとラベルの正体（`exp67`）**：奇数折丁の本文 `@P` 分布だけから抽出した5つの機能役割クラスは、**未知の偶数折丁の語幹出現位置を `Spearman r = +0.642 (p = 8.7e-28)`（行内の非減少遷移率 `80.6%`）で予測** し、4種類の独立転写（`ZL, IT, FG, CD`）すべてで高い一致（フォリオ役割相関 `r = +0.762`、同一トークン順位相関 `r = +0.594`）を示しました。さらに未知折丁の図版ラベル `@L` の **`82.5%`（`47 / 57`）が後半・行末の名詞的役割（`R3 + R4`）に属し、段落冒頭ヘッダー役割（`R0`）は `0` 件** だったことから、「ラベル＝段落冒頭の見出し」仮説は棄却され、後半スロットの名詞的語彙クラスと対応することがわかりました。
3. **`DINOv2-ViT-S/14` による全体画像 vs 植物部位クロップの検証（ルートC：`exp68`）**：
   - 自己教師あり視覚基盤モデル `DINOv2-ViT-S/14` でも、**ページ全体の画像類似度** は折丁・文字量・図版面積を統制すると **`r = +0.043 (p = 0.240)` と完全にゼロ** になり、従来の全体画像での絵解き棄却（`exp58`, `exp60`）を再確認しました。
   - 一方で植物の **「根・地下茎クロップ（下部）」と「葉の配列クロップ（中部）」に局所化して `DINOv2` 特徴を抽出すると、同一方言・同一書記の別折丁間（`3,380` ペア）で文字量や図版面積を偏相関で除いた後でも、微小ながら統計的に有意な共変動（根：`r = +0.0756, p = 0.0016`、葉：`r = +0.0627, p = 0.0072`；また花冠クロップ上位20類似ペアの希少語幹一致 `p = 0.0040`）が検出** されました（ただし決定係数は `1%` 未満であり1対1の植物名対応ではなく、薬学 `15` 段の植物列でも根優位段の未知ページ識別は `LOFO AUROC = 0.860` と高精度ながら、ページ単位ブロック置換での別ページ `@Lf` ラベル一致は `p = 0.733` とゼロでした）。
