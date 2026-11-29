# Voynich Manuscript (MS 408) — 5-Minute Executive Summary & 53-Experiment Roadmap (`v2.6.0`)

> **Scope Note**: This document provides a concise, plain-language entry point to the 53 reproducible experiments ([`reproduce_all.py`](reproduce_all.py)), 14 vector figures (`figures/`), and 14-Gate / 14D Benchmark ([`BENCHMARK.md`](BENCHMARK.md), [`voynich_bench.py`](voynich_bench.py)) archived in this repository. A plain Japanese overview (`日本語 5分ガイド`) follows immediately after the English summary. **No claim of plaintext decipherment is made.**

---

## 1. One-Paragraph Takeaway

Across **53 reproducible experiments** (`78` primary statistical tests; **`56 / 56` positive claims surviving Benjamini–Hochberg FDR < 0.05** and **`44 / 56` surviving Holm–Bonferroni < 0.05**), **4 independent paleographic transcriptions (`ZL`, `IT`, `FG`, `CD`)**, and **blind Leave-One-Quire-Out (`LOQO`) cross-validation (`14 / 14` quires)**, Yale Beinecke MS 408 is **inconsistent with** both naive character-level substitution/syllabic ciphers *and* continuous sentence-order prose encrypted across line breaks (`exp49A`: fails at `11 / 14` gates). Instead, MS 408 behaves consistently across prose, circular rings, cutouts, and the 9-circle Rosettes foldout (`<fRos>`, `exp53`) as a **15th-century workshop system of self-contained 1-line, 5-slot morphological records** written on unbound bifolia from section-specific master exemplars (*Vorlagen*). Constructive testing proves that **two distinct 15th-century mechanisms pass all `14 / 14` empirical gates and sit inside MS 408's finite-codex 14D bootstrap neighborhood (`exp46`, `exp49B`, `exp51A`)**:
1. **Procedural Non-Semantic Workshop Protocol (`Gen_DeNovo_Calibrated_15c_Workshop`, `exp46`)**: Zero borrowed MS 408 words, `14 / 14` gates, `Dist_14D = 1.22`, Mahalanobis `Maha_14D = 2.74`.
2. **Meaningful Lossless 5-Slot Apothecary/Herbal Ledger (`Cipher_Lossless_15c_5Slot_Apothecary_Ledger`, `exp49B`)**: `100.00%` exact key-decodable 1-line structured medical/herbal entries carrying `8.54` bits/token of semantic entropy, `14 / 14` gates, `Dist_14D = 1.30`, `Maha_14D = 3.36`.

---

## 2. What Is Empirically Ruled Out vs. What Survives

| Hypothesis Family | Key Experiments | Gate Score & `Maha_14D` | Empirical Verdict |
| :--- | :--- | :---: | :--- |
| **1-Stage & 2-Stage Stateful Naibbe / Homophonic Substitution, Syllabaries, Cappelli Contractions** | `exp1`, `exp2`, `exp24` | Keyless solvers recover `19%–34%` on positive controls vs. **`0.5%–2.5%` (noise)** on MS 408 | **Falsified** (for tested character/syllable cipher families) |
| **Uncoupled Rugg-Style Cardan Grille (`exp16`)** | `exp16`, `exp32`, `exp45` | `7 / 14` (`Maha_14D = 42.87`) | **Falsified** (clique artifacts `6.37x`, zero cross-line `d=1`, collapses to `~200` roots vs. MS 408 `2,668`) |
| **Memoryless Line-Resetting Domino FST (`exp16`)** | `exp16`, `exp35`, `exp36`, `exp45` | `8 / 14` (`Maha_14D = 14.18`) | **Falsified** (cannot produce cross-line `d=1` priming, burstiness, 5-slot syntax, or supra-domino idioms) |
| **3-Scale Dirichlet Topic Automaton (`exp21A`)** | `exp21`, `exp28`, `exp45` | `11 / 14` (`Maha_14D = 33.78`) | **Falsified** by our own `exp28` PPMI topology audit (`5.10x` clique over-clustering vs. MS 408 `1.00x`) |
| **Continuous Sentence-Order Prose Ciphers (`exp21B`, `exp49A`)** | `exp21B`, `exp28`, `exp49A` | `8 / 14` to `11 / 14` (`Maha_14D = 10.01–12.16`) | **Falsified** — preserving continuous sentence order across line breaks destroys 1-line 5-slot framing (`C12 z = -1.20`) |
| **Calibrated *De Novo* 15c Slot-Morpheme Workshop (`exp46`)** | `exp43`, `exp46`, `exp51` | **`14 / 14`** (`Dist_14D = 1.22`, `Maha_14D = 2.74`) | **Survives `C1`–`C14`** (zero Voynich words; misses short-span `Lag-2` coupling `exp50` & word compactness `exp51B`) |
| **100%-Lossless 15c 5-Slot Apothecary Ledger Cipher (`exp49B`)** | `exp49B`, `exp50`, `exp51` | **`14 / 14`** (`Dist_14D = 1.30`, `Maha_14D = 3.36`) | **Survives `C1`–`C14`** (`8.54` b/tok semantic payload; `Lag-2` sub-phrases rather than line-wide `Slot 1↔3` joins match MS 408 in `exp50`) |

---

## 3. Five Established Empirical Pillars (and Remaining Blind Spots)

1. **The Physical Line Is a Self-Contained 5-Slot Record (`exp13`, `exp26`, `exp30B`, `exp35`, `exp39`, `exp42`, `exp48`)**:
   - Cross-word `Ending -> Onset` ("domino") coupling is strong inside lines (`+0.186` bits) and circular rings (`+0.162` bits), **resets to `~0%` at mid-paragraph line wraps (`-0.0001` bits, `p = 0.489`) and ring start-spokes (`exp26A`)**, spans **continuously across central `<->` plant/nymph cutouts (`exp48B`, `p = 0.025`)**, closes with a **discrete `-m` marker on `L-1` (`16.98%` vs. `1.73%`) and short paragraph-final lines (`8.84%` vs. `0.68%`, `exp48A`)**, and predicts unseen quires blindly across all 4 transcriptions (`exp42`, `ZL` `14 / 14` quires, `r = +0.743`).
2. **Deep Root×Suffix Morphology, Short-Span Phrase Idioms & Null Long-Range Joins (`exp23`, `exp32`, `exp36`, `exp40`, `exp47`, `exp50`)**:
   - Unsupervised peeling isolates `4,876` core stems and **`2,668` selective roots (`U = 0.526`)**, time-symmetric Rényi-2 root transitions (`z = +0.11`, resolved mechanistically by detachable domino prefixes in `exp43`), line-bound 2-word & 3-word collocations (`or.aiin`, surviving 100% `,`-fusion at `z = +7.22` in `exp47B`), and **short-span `Lag-2` skip-1 root coupling (`z = +3.02, p = 0.0020`)**—while **`Lag-3` (`z = +0.25`), `Early <-> Late Slot` (`z = +1.31`), and `w_0 <-> w_last` (`z = -0.15`) are all null (`exp40A`, `exp50`)**.
3. **Five-Scribe Workshop, *Vorlage* Primacy & The 9-Circle Rosettes Foldout (`exp14`, `exp27`, `exp31`, `exp34`, `exp38`, `exp53`)**:
   - All `5` Davis hands follow the same line/domino protocol (`exp27`), unbound **conjoint bifolia** cluster significantly (`exp14B`, `p = 0.0014`), Currier A and B align without domino or spelling cues (`exp38A` `z = +7.86`; OOS bijective transfer `z = +2.96`), and **section *Vorlage* overrides scribe identity**—including on the **9-circle Rosettes foldout (`Quire N`, `exp53`)**, where both `<fRos>` (`Scribe 4`, `155` clean loci) and `f85r1–f86v6` (`Scribe 2`, blind 5-slot `r = +0.678`) bridge most strongly to **`Herbal-B` (`p = 0.0007` & `p = 0.0020`)** rather than `Scribe 4`'s Astronomical folios.
4. **Physical Vellum Ergonomics & Paleographic Disentanglement (`exp30`, `exp44`, `exp47`, `exp52`)**:
   - Narrow `,` gaps fuse into attested clear words at `11.5x` (`exp44`) and are read as **single unbroken words `70.0x` more often by Takahashi (`IT`: `29.11%` vs. `0.42%`, `exp47A`)**, confirmed across `FG` and `CD`. Paleographic `[x:y]` / `?` glyph doubts (`exp52A`) spike `2.2x` at line-final `L-1` (`p = 2.3e-16`) **without** rising from folio top to bottom (`1.97%` vs. `2.07%`, `p = 0.204`), and `exp17`'s cross-line `d = 1` variants are **`56.7%` length-changing INDELs (`+e, +d, +q, +i`) vs. `16.5%` in `ZL ↔ IT` human misreadings (`p = 2.4e-140`, `exp52B`)**.
5. **Next-Generation Open Blind Spots (`Gate 15` & `Gate 16` Candidates, `exp50` & `exp51B`)**:
   - Our own 5-fold CV adversarial critic (`exp51B`) shows that even `14/14` models (`exp46` & `exp49B`) remain separable from MS 408 (`AUROC = 1.0000`) on unmodeled micro-features: **compact word length (`4.91` chars in MS 408 vs. `9.1–9.8` chars)**, **prefix-over-suffix 2-char entropy asymmetry (`+0.59` bits vs. `-0.87` bits)**, lower medial-gallows density (`41.0%`), and short-span `Lag-2` phrase coupling (`exp50`).

---

## 4. Quick Navigation Map (`exp1`–`exp53` & `Fig. 1`–`Fig. 14`)

| Research Phase | Experiments | Vector Figures | Key Focus |
| :--- | :--- | :--- | :--- |
| **I. Keyless Cipher Falsification** | `exp1`–`exp2`, `exp24` | `Fig. 6` | Official Naibbe, 3-slot syllabaries, Cappelli contractions, 2-stage state-armor solver |
| **II. Local Domino, Multi-Transcriber & Line Reset** | `exp3`–`exp6`, `exp13` | `Fig. 1` | `-r/-l` minimal pairs across `ZL/IT/FG/CD`, self-reduplication, `~0%` line-wrap reset |
| **III. Scribes, Bifolia, Markov Order & Outliers** | `exp7`–`exp12`, `exp14`–`exp16`, `exp20` | `Fig. 2`, `Fig. 3` | Davis `S1–S5`, conjoint bifolia, Markov-1 CPT, `f57v` rings, 6-axis fingerprint |
| **IV. Supra-Line Memory, Peeling & Rings** | `exp17`–`exp19`, `exp21`–`exp23`, `exp25`–`exp26` | `Fig. 4`, `Fig. 5`, `Fig. 6` | Cross-line `d=1`, Fano burstiness, hapaxes, `94.5%` lexical freedom, stem peeling, Zodiac rings |
| **V. Topology, Ergonomics, Roots & A↔B Transfer** | `exp27`–`exp38` | `Fig. 7`–`Fig. 10` | PPMI clique/spectral-rank audit, `L-1` `-m` step, `2,668` selective roots, 5-slot syntax, idioms, A↔B bijection |
| **VI. 14-Gate Benchmark, LOQO, *De Novo* & Ledger** | `exp39`–`exp49` | `Fig. 11`–`Fig. 13` | Fixed-slot records, 4-transcriber LOQO, `,` seams, cutouts, calibrated *de novo* (`exp46`) vs. lossless ledger (`exp49B`) |
| **VII. Relational Tie-Breaker, Critic, Doubts & Rosettes** | `exp50`–`exp53` | `Fig. 14` | `Lag-2` vs. `Early↔Late` tie-breaker, Mahalanobis + `Gate 15/16` critic, `[o:a]` doubt map, `<fRos>` Rosettes diagnosis |

---

# 日本語 5分ガイド（全53実験の全体像と現在地）

### 1. ひとことで言うと何がわかったのか？

全 **53 実験**（主要統計検定 `78` 件のうち、**肯定的主張 `56 / 56` 件すべてが多重検定補正 BH-FDR < 0.05 を通過**）・**4種類の独立した転写データ（`ZL`, `IT`, `FG`, `CD`）**・**未知の折丁に対する予測テスト（`exp42`, `14 / 14` 折丁で成功）** を通じて、ヴォイニッチ手稿（MS 408）について次の2点が実証されました。

1. **棄却された仮説**：単純な文字換字・音節暗号・中世ラテン語略記（`exp1`–`exp2`, `exp24`）、記憶を持たないカード枠（Rugg グリル、`exp16`）、単純な状態遷移機械（`exp16`）、そして **「普通の連続した文章（ラテン語散文など）を行をまたいで語順のまま暗号化したもの」（`exp49A`: `11 / 14` で不合格）** は、いずれも手稿の物理・統計構造と矛盾します。
2. **生き残った「15世紀の1行5スロット型・工房モデル」**：MS 408 は本文・円環図・挿絵またぎ行・有名な9円ロゼッタ折り込み図（`<fRos>`, `exp53`）に至るまで一貫して、**「二つ折り羊皮紙（ビフォリオ）の上で、セクション別の種本（Vorlage）を参照しながら、1行＝5スロットの完結した定型レコードを1行ずつ埋めていく15世紀の書記プロトコル」** として振る舞います。現在、全 **`14 / 14` ゲート** と **14次元マハラノビス距離（`exp51A`）** を同時にクリアする候補は次の **2つ** に絞り込まれています。
   - **候補A（意味を持たない手続き型生成、`exp46`）**：ヴォイニッチ語彙ゼロから合成した15世紀の定型スロット・形態素工房モデル（`14 / 14` 合格、`Dist_14D = 1.22`、`Maha_14D = 2.74`）。
   - **候補B（意味を持つ100%可逆な薬種・処方台帳暗号、`exp49B`）**：`[ 見出し | 薬種 | 調製法 | 性質 | 効能部位 | 終止符 ]` のような **1行完結の5スロット台帳** を接頭辞非重複の同音コードで記したモデル（1単語あたり `8.54` ビットの意味情報を保持し、鍵で `34,560 / 34,560` 語＝`100.00%` 完全復元可能、`14 / 14` 合格、`Dist_14D = 1.30`、`Maha_14D = 3.36`）。

### 2. v2.6.0（`exp50`〜`exp53`）で新たに判明した4つの決め手

- **`exp50`（1行内の離れた単語同士の結びつき検証）**：ドミノ規則・ページ・スロット位置を100%固定した帰無モデルに対し、実際の MS 408 には **「1語飛ばし（`Lag-2`）の短いフレーズ結合（`z = +3.02, p = 0.0020`）」** が有意に存在する一方、**`Lag-3`（`z = +0.25`）や「行前半スロット ↔ 行後半スロット」の長距離結合（`z = +1.31, p = 0.104`）はゼロ** でした。つまり、もし意味のある台帳だとしても、1行の端から端まで文法的呼応が飛ぶ構造ではなく、**2〜3語の局所フレーズ＋ページ単位の主題語彙** で構成されています。
- **`exp51`（モデル集合に依存しないマハラノビス距離と、次世代 `Gate 15 / 16` の自動発見）**：MS 408 自身の折丁ブートストラップ共分散に基づく固定基準距離でも `exp46`（`2.74`）と `exp49B`（`3.36`）は MS 408 の標本誤差圏内に収まりました。一方で、14ゲート外の微細特徴を使った **敵対的機械学習検証（`51B`）** により、現行の両モデルには **①単語の短さ（実手稿 `4.91` 文字 vs モデル `9.1〜9.8` 文字）** と **②語頭2文字＞語末2文字の情報量非対称（`+0.59` bits vs `-0.87` bits）** という明確な未解決課題（次世代の `Gate 15 / 16`）が残っていることも透明に特定しました。
- **`exp52`（古文書学的な判読迷い `[o:a]`・`?` の解剖と、転写ミス説の棄却）**：判読迷いは行末 `L-1` で `2.2倍`（`4.03%`, $p = 2.3\times 10^{-16}$）に増える一方、ページ上部と下部では差がなく（`1.97%` vs `2.07%`, $p = 0.204$）、`exp30A` のページ後半の語彙縮小が「文字の崩れ」ではないことを裏付けました。さらに人間同士の読み違い（`ZL ↔ IT`）の `83.5%` が同長文字の置換（`a↔o`, `r↔s`）なのに対し、実手稿の行またぎ1文字変異（`exp17`）は **`56.7%` が文字数の増減（`+e, +d, +q, +i`、$p = 2.4\times 10^{-140}$）** であり、転写ノイズではなく書記自身の形態変化であることが証明されました。
- **`exp53`（最大の謎「9円ロゼッタ折り込み図 `Quire N` / `<fRos>`」のピンポイント診断）**：数値ページ番号を持たないため従来の散文スキャンで未検証だった地図面 **`<fRos>`（書記4・`155` ロカス・`528` 語）** と周辺パネル（書記2）を解析した結果、どちらも通常のドミノ規則・改行リセット・5スロット予測（`r = +0.678`）に綺麗に従うだけでなく、**書記4（普段は天文担当）が書いた `<fRos>` の希少語幹までもが天文セクションではなく `薬草B（Herbal-B）`（次点 `浴場 Balneo-B`、$p = 0.00067$）に最も強く結びつく** という「種本（Vorlage）優先の法則」が確認されました。
