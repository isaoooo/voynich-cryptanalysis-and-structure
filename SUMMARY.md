# Voynich Manuscript (MS 408) — 5-Minute Executive Summary & 63-Experiment Text + Multimodal Roadmap (`v3.1.0`)

> **Scope & Novelty Note**: This document provides a concise entry point to the **63 reproducible experiments** ([`reproduce_all.py`](reproduce_all.py) — `exp1`–`exp57`, `exp61`–`exp63` text/codicology/multimodal suite + `exp58`–`exp60` primary scan computer-vision suite), **17 vector figures** (`figures/`), **17/18-Gate & Mahalanobis-14D Benchmark** ([`BENCHMARK.md`](BENCHMARK.md), [`voynich_bench.py`](voynich_bench.py)), and **Prior Art & Novelty Attribution Guide** ([`PRIOR_ART_AND_NOVELTY.md`](PRIOR_ART_AND_NOVELTY.md)). A plain Japanese overview (`日本語 5分ガイド`) follows immediately after the English summary. **No claim of plaintext decipherment or historical proof is made.**

---

## 1. One-Paragraph Takeaway

Across **63 reproducible experiments** (`97` primary statistical tests; **`66 / 66` positive claims surviving Benjamini–Hochberg FDR < 0.05** and **`41 / 66` surviving Holm–Bonferroni < 0.05**), **4 independent paleographic transcriptions (`ZL`, `IT`, `FG`, `CD`)**, **strict Leave-One-Quire-Out (`LOQO`) group cross-validation across `16 / 16` held-out quires (`p = 1.53e-5`, `exp62B`)**, and **137 single-leaf primary RGB page scans from Yale Beinecke MS 408 (`exp58`–`exp61`)**, the manuscript is **inconsistent with** naive character/syllabic ciphers (`exp1`–`exp2`, `exp24`), memoryless Rugg grilles / FSTs (`exp16`), continuous sentence-order prose ciphers across line wraps (`exp49A`: fails at `11 / 14`), unarmored medieval Latin / abjad / Cappelli-abbreviated recipes (`exp62A`: `7 / 17` to `11 / 17`, failing `C1` low $H_2$, `C4` reduplication, `C6` `d = 1` priming, `C8` header hapaxes, `C14` arrow symmetry, and `C17` `Lag-2` locality), and page-by-page botanical or recipe captioning (`exp58`–`exp61`: naive `z = +5.70` Herbal pixel-to-stem correlation collapses once a `+51%` Currier-B red-pigment shift and quire batches are controlled, dropping to `z = +0.10, p = 0.453` cross-quire on `24D` paint-stripped pen-ink shapes in `exp60A` and `z = +0.02, p = 0.549` for same-folio Pharmaceutical `@Lf -> @P` matching in `exp61A`). Instead, MS 408 behaves consistently across prose, circular rings, cutouts, `@L` diagram labels (`exp56`, `exp61C` `LOFO AUROC = 0.676`), and the 9-circle Rosettes foldout (`<fRos>`, `exp53`) as a **15th-century workshop system of self-contained 1-line, 5-slot morphological records** copied from section-level *Vorlagen* onto unbound bifolia. When `Gate C18` (`-m` suffix-truncation line-end shortening) is added under strict **Odd-Quire (`train`) $\to$ Blind Even-Quire (`test`)** evaluation (`exp63`), **both** a Voynich-free *de novo* workshop procedure (`Gen_DeNovo_Gate18_15c_Workshop`) **and** a `100.00%`-lossless, key-decodable compact 5-slot apothecary ledger (`Cipher_Gate18_Lossless_15c_Ledger`, `6.56` bits/token inside `5.45`-char words) clear **all `18 / 18` empirical gates simultaneously** while reducing blind held-out-quire `Max |Cohen's d|` by **`86.3%` (`13.02 -> 3.48 -> 1.79`)**—defining the empirical compatibility boundary of statistical text metrics alone.

---

## 2. What Is Empirically Ruled Out vs. What Remains Statistically Compatible (`v3.1.0`)

| Hypothesis Family | Key Experiments | Benchmark Score | Empirical Verdict |
| :--- | :--- | :---: | :--- |
| **1-Stage & 2-Stage Stateful Naibbe / Homophonic Substitution, Syllabaries, Cappelli Contractions** | `exp1`, `exp2`, `exp24` | Keyless solvers recover `19%–34%` on official controls vs. **`0.5%–2.5%` (noise)** on MS 408 | **Falsified** (for tested character/syllable cipher families) |
| **Uncoupled Rugg-Style Cardan Grille & Memoryless Domino FST** | `exp16`, `exp35`, `exp55` | `7 / 14` & `8 / 17` (`Maha_14D = 14.35–42.87`) | **Falsified** (miss cross-line `d=1`, burstiness, 5-slot syntax, idioms, and `C15–C17`) |
| **3-Scale Dirichlet Topic Automaton (`exp21A`) & Continuous Sentence-Order Ciphers (`exp49A`)** | `exp21`, `exp28`, `exp49A` | `11 / 14` (`Maha_14D = 10.01–33.78`) | **Falsified** (`5.10x` clique artifacts in `21A`; `C12 z = -1.20` slot loss in continuous prose) |
| **Unencrypted 1-Line Medieval Latin Pharmacopoeia, Medical Abjad & Cappelli Abbrev. (`exp62A`)** | `exp62A` | `11 / 17` (Latin 1-Line), `9 / 17` (Cappelli), `7 / 17` (Abjad) | **Separated** — 1-line formatting raises Latin from `3/14` to `11/17`, yet `C1` ($H_2 = 3.06–3.22$b), `C4`, `C6`, `C8`, `C14`, `C17` fail |
| **Page-Specific Picture-to-Word Herbal / Pool / Pharma Row Indexing (`exp25B`, `exp58`–`exp61`)** | `exp25B`, `exp58`–`exp61` | `24D` Ink-Shape cross-quire `z = +0.10 (p = 0.453)`; `0 / 684` FDR; Pharma same-folio `z = +0.02` | **Falsified at individual-page/row level** — macro-sections govern *Vorlagen*, while page drawings decouple from prose stems |
| **Compact *De Novo* 15c Slot-Morpheme Workshop (`exp46` -> `exp54` -> `exp63`)** | `exp43`, `exp46`, `exp54`, `exp63` | **`18 / 18` (`exp63`, `5.45`c, `ΔL-1 = -0.125`c, `|Arr| = 0.94`, `0` MS408 words)** | **Statistically compatible (`18 / 18`)**; blind held-out-quire `Max |d|` cut `13.02 -> 1.79` (`AUROC = 0.9995` via `word_len_std`) |
| **Compact 100%-Lossless 15c 5-Slot Apothecary Ledger (`exp49B` -> `exp54` -> `exp63`)** | `exp49B`, `exp54`, `exp63` | **`18 / 18` (`exp63`, `5.45`c, `ΔL-1 = -0.125`c, `100.00%` recovery, `6.56` b/tok)** | **Statistically compatible (`18 / 18`)**; demonstrates undecidability between *de novo* slot generation and compact 1-line encoding |

---

## 3. Six Established Empirical Pillars

1. **The Physical Line Is a Self-Contained 5-Slot Record (`exp13`, `exp26`, `exp30B`, `exp35`, `exp39`, `exp42`, `exp48`, `exp55`, `exp62B`)**:
   - Cross-word `Ending -> Onset` coupling (`+0.186`b) resets to `~0%` at mid-paragraph line wraps (`exp13A`) and ring start-spokes (`exp26A`), spans continuously across `<->` cutouts (`exp48B`), closes with discrete `-m` shortening on `L-1` (`exp30B`, `exp48A`, `exp63`), concentrates `95%` of supra-lexical LZMA redundancy inside lines (`WordOrd = +0.0863` bpc vs. `LineOrd = +0.0047` bpc, `exp55`), and improves unseen-quire prediction across **`16 / 16` held-out quires (`p = 1.53e-5`, `exp62B`)**.
2. **Deep Root×Suffix Paradigms, Short-Span `Lag-2` Phrases & Null Long-Range Joins (`exp23`, `exp32`, `exp36`, `exp40`, `exp47`, `exp50`)**:
   - `4,876` peeled core stems and `2,668` selective roots (`U = 0.526`), line-bound 2-word (`or.aiin`) & 3-word idioms surviving 100% `,`-fusion (`exp47B`), and significant **`Lag-2` skip-1 root coupling (`z = +3.02, p = 0.0020`)** with null `Lag-3` (`z = +0.25`), `Early↔Late` (`z = +1.31`), and `w_0↔w_last` (`z = -0.15`).
3. **Five-Scribe Workshop, *Vorlage* Primacy, Rosettes (`<fRos>`) & Quire-Grouped Generalization (`exp14`, `exp27`, `exp31`, `exp38`, `exp53`, `exp57`, `exp62B`)**:
   - Section *Vorlage* ($p = 3.0\times 10^{-15}$), opposite-leaf conjoint bifolio partners ($p = 4.4\times 10^{-7}$, `exp57A`), and strict Leave-One-Quire-Out (`LOQO`) group cross-validation (`+0.247` bits/word across `16 / 16` quires, `exp62B`) confirm codex-wide structural generalization; on `<fRos>` (`Scribe 4`, `exp53`), rare stems bridge most strongly to `Herbal-B` ($p = 0.00067$).
4. **Physical Vellum Photometry, Paleographic Doubt Symmetry & Specialized `@L` Labels (`exp30`, `exp44`, `exp47`, `exp52`, `exp56`, `exp60B`, `exp61`)**:
   - Narrow `,` gaps fuse `70.0x` more often in Takahashi `IT` (`exp47A`); `exp17` `d = 1` priming is `56.7%` INDELs vs. `16.5%` in `ZL↔IT` misreadings ($p = 2.4\times 10^{-140}$, `exp52B`); pixel Weber ink contrast (`exp60B`) is flat horizontally (`+0.32%, p = 0.339`) and vertically (`-0.11%, p = 0.868`) while `L-1` `[x:y]` doubts match identically on Rectos (`3.47%, 2.25x`) and Versos (`3.46%, 2.21x, p = 1.000`). In `@L` labels (`exp56`, `exp61`), `@Lc` container labels (`6.94`c) vs. `@Lf` plant labels (`5.79`c) are predicted cross-folio at `LOFO AUROC = 0.676 (p = 0.0004)` without same-folio `@Lf -> @P` indexing (`z = +0.02`).
5. **Historical Genre Controls & Split-Codex `18 / 18` Rematch (`exp51`, `exp54`, `exp62A`, `exp63`)**:
   - Unencrypted 1-line Latin pharmacopoeia (`11 / 17`), Cappelli contractions (`9 / 17`), and medical abjads (`7 / 17`) test realistic medieval baselines (`exp62A`), while `exp63` shows under strict Odd-Quire $\to$ Blind Even-Quire testing that `-m` suffix truncation clears **`18 / 18` gates** for both *de novo* synthesis and a `100.00%`-lossless compact 5-slot ledger (`Blind Max |d| = 1.79`).
6. **Multimodal Primary Scan Pixels & Paint-Stripped Ink Contours (`exp58`–`exp60`)**:
   - Across `137` single-leaf Beinecke RGB scans (`data/ms408_folio_visual_descriptors.json`), Currier-B Herbals carry `+51%` more red/crimson paint (`4.06%` vs. `2.69%, p = 0.0059`, `exp59A`), explaining the naive Mantel spike (`z = +5.70`). Stripping `100%` of RGB hue channels (`24D` pen-ink silhouette/contour `HOG`, `exp60A`) reduces `(Dialect, Scribe)` Mantel to `z = +1.13 (p = 0.134)` and cross-quire Mantel to `z = +0.10 (p = 0.453)`.

---

## 4. Quick Navigation Map (`exp1`–`exp63` & `Fig. 1`–`Fig. 17`)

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

---

# 日本語 5分ガイド（全63実験：査読防衛・マルチモーダル深化版 `v3.1.0`）

### 1. ひとことで言うと何がわかったのか？

全 **63 実験**（主要統計検定 `97` 件のうち **肯定的主張 `66 / 66` 件すべてが多重検定補正 BH-FDR < 0.05 を通過**、`41 / 66` 件が Holm–Bonferroni < 0.05 を通過）・**4種類の独立転写（`ZL`, `IT`, `FG`, `CD`）**・**折丁単位の完全未知予測（全 `16 / 16` 折丁で改善、`p = 1.53e-5`, `exp62B`）**・**バイネッケ図書館公開スキャン実画像 `137` ページの画像解析（`exp58`–`exp61`）** により、先行研究の知見と本研究独自の成果（[`PRIOR_ART_AND_NOVELTY.md`](PRIOR_ART_AND_NOVELTY.md) 参照）を明確に切り分けたうえで次の結論が得られました（**※手稿の自然言語解読や歴史的断定を主張するものではありません**）。

1. **棄却・分離された仮説**：単純な換字・音節暗号（`exp1`–`exp2`, `exp24`）、記憶のないカード枠や状態機械（`exp16`）、連続散文を行またぎで暗号化したモデル（`exp49A`: `11 / 14`）、**暗号化していない中世ラテン語の1行1処方レシピ（`11 / 17`）・カッペッリ式重度略記（`9 / 17`）・子音骨格アブジャド（`7 / 17`）（`exp62A`: いずれも文字条件付きエントロピー `C1 = 3.06〜3.22` bits や自己反復 `C4` 等で分離）**、および **個別ページ・個別段ごとの直接的な絵解き仮説（`exp58`–`exp61`）** はすべて退けられました。
2. **`Gate C18`（行末 `-m` 短縮）と折丁分割テストでの `18 / 18` 同時達成（`exp63`）**：手稿を奇数折丁（調整・分類器学習）と未知の偶数折丁（完全ブラインド検証）に厳密分割したうえで、行末 `L-1` で `+m` を足すのではなく語尾を短い `-m` 異形態へ置換する仕組みを導入した結果、**ヴォイニッチ語彙ゼロの手続き生成モデル（`Gen_DeNovo_Gate18`）と鍵で `100.00%` 完全復元できる15世紀5スロット薬種台帳暗号（`Cipher_Gate18_Lossless`, 平均 `5.45` 文字・意味情報量 `6.56` bits/語）の双方が全 `18 / 18` ゲートを同時通過** し、未知折丁での最大特徴量差 `Max |Cohen's d|` は `13.02 (v2.5) → 3.48 (v3.0) → 1.79 (v3.1)` へ **86.3% 縮小** しました（なお残差 `AUROC = 0.9995` の主因は単語長のばらつき `word_len_std` であり、統計ゲート単独では無意味生成と可逆1行台帳暗号の双方が両立することも明確に示しています）。

### 2. `v3.1.0`（`exp60`〜`exp63` ＋ 基盤強化）の主な追加成果

- **`exp60`（彩色除去ペン線シルエットの Mantel 検証 ＆ 本文インク濃度の物理測光）**：後塗りの赤・青・緑の顔料情報を完全に消去し、純粋な植物の輪郭・方向勾配（`24D`）だけで草本 `112` ページ（`6,216` ペア）を検証した結果、方言・書記統制で `z = +1.13 (p = 0.134)`、折丁間では **`z = +0.10 (p = 0.453)` と完全にゼロ** になりました。また `123` ページの本文領域で局所インクコントラストを実測したところ、行末 `L-1`（`+0.32%, p = 0.339`）もページ下部（`-0.11%, p = 0.868`）もインクかすれは皆無で、`[x:y]` 判読迷いは表面（右端＝小口、`3.47%`）と裏面（右端＝綴じ目、`3.46%`、`p = 1.000`）で完全に一致し、行末の判読難が「インク切れや綴じ目の影」ではなく **右端での字詰め圧縮** に由来することを物理的に裏付けました。
- **`exp61`（薬学セクション `@Lc` 薬壺 vs `@Lf` 植物パーツのマルチモーダル・共起監査）**：`@Lf` 植物ラベル語幹は薬学セクション全体の語彙レジスターとは強く共有される一方、**「同じページ／同じ段のレシピ本文 `@P` に特別多く出るか」を検定すると `17.73%` vs シャッフル期待値 `17.69%`（`z = +0.02, p = 0.549`）で差がなく**、ここでも個別図版と本文の分業コピー構造が確認されました。一方、純粋な語形特徴だけを用いた未知ページ交差検証（`LOFO`）では、`@Lc` 容器ラベルと `@Lf` 植物ラベルを **`AUROC = 0.6756 (p = 0.0004)`** で有意に識別できました。
- **`exp62`（中世定型処方・アブジャド・重度略記の `17ゲート` 実測 ＆ 厳密な折丁単位 `LOQO` 検証）**：実在の医学ラテン語（『医学論』）を1行1処方の定型スロットに並べ替えると通過ゲート数は散文の `3/14` から **`11 / 17`** まで上昇しますが、文字エントロピー `C1` 等6項目で明確に棄却されます。また `exp57` の予測モデルを「同じ折丁・同じ二つ折り紙面を一切学習に入れない厳密な折丁抜き交差検証（`LOQO`）」で再評価し、**全 `16 / 16` 折丁すべてで予測改善（`+0.247` bits/語、折丁単位 Wilcoxon `p = 1.53e-5`）** を確認しました。
- **`voynich_bench.py` の `17ゲート`＋`Maha_14D` 対応と [`PRIOR_ART_AND_NOVELTY.md`](PRIOR_ART_AND_NOVELTY.md) の新設**：外部研究者が任意の候補テキストをコマンド1行で全17ゲートとモデル集合不変なマハラノビス距離 `Maha_14D` で採点できるようにし、先行研究（Currier, Davis, Reddy & Knight, Timm & Schinner, Rugg, Greshko）と本研究の独自貢献の境界を明文化しました。
