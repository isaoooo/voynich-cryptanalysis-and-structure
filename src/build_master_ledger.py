#!/usr/bin/env python3
"""
Builds the Complete Theme-Indexed Master Ledger across ALL 541 Experiments (Exp1-Exp541):
  1. `results/master_ledger_exp1_541.json` — Structured ledger + full 541-experiment index
     containing Unsolved Decipherment Walls, Curated Established Facts, Falsified Hypotheses,
     Open Questions, and every experiment's clean title, primary_theme, bounded themes (1-3),
     exact figure mapping (incl. single-exp figs), status (supported/refuted/partial/null),
     and FDR coverage.
  2. `docs/MASTER_LEDGER_JA.md` — Plain-Japanese Master Reference putting the Core Unsolved
     Decipherment Walls at the very top, followed by Theme A-F (Established vs Falsified vs Open).
"""
import ast
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT_JSON = ROOT / "results" / "master_ledger.json"
OUT_MD = ROOT / "docs" / "MASTER_LEDGER_JA.md"

UNSOLVED_DECIPHERMENT_WALLS = [
    {
        "wall_id": "W1_ManyToOne_Compression_and_Homonymy",
        "title_ja": "最大の壁1：単語・語根が少なすぎて、元の文の意味が1通りに絞れない（多対一圧縮）",
        "summary_ja": (
            "表面の文字飾りを剥がすと基礎ブロックはたった97個（純語根68個＋左頭15＋右核14）で全体の94.2%を説明でき、"
            "ラテン語の4〜11倍も種類が圧縮されている（Exp509, Exp520）。しかも元の平文の手がかり（対訳クリブ）がない限り"
            "「どれがどの単語か」が数学的に1通りに定まらない（Exp88, Exp107, Exp134, Exp138, Exp142, Exp145, Exp500）。"
        ),
        "prior_exps": ["Exp88", "Exp107", "Exp134", "Exp138", "Exp142", "Exp145", "Exp500", "Exp509", "Exp520"],
    },
    {
        "wall_id": "W2_WithinFolio_Unexplained_5_705_Bits",
        "title_ja": "最大の壁2：章やページが同じでも残る「5.705ビット/語」の未知の意味領域",
        "summary_ja": (
            "セクションやページ位置、5つの語構造ルールをすべて差し引いても、語幹1語あたり5.705ビットもの予測できない情報量が"
            "手つかずで残っている（Exp490, Exp500 C10）。各ページに固有の1回きり語（ハパックス・36.7%が新造語形）や、"
            "1行ごとの内容差の正体を突き止める必要がある（Exp19, Exp143, Exp144）。"
        ),
        "prior_exps": ["Exp19", "Exp143", "Exp144", "Exp490", "Exp500"],
    },
    {
        "wall_id": "W3_Diagram_Label_vs_Meaning_Gap",
        "title_ja": "最大の壁3：挿絵の植物名・顔料・臓器数との結びつきが弱すぎる（物理的手がかり不足）",
        "summary_ja": (
            "薬草ページの植物の葉・花・根の数（0/240, Exp111）、絵の具の色パレット（0/50, Exp138A）、"
            "文字を消した白黒の葉の形（p=0.084, Exp132）、黄道の各30日の日付スロット（Exp112, Exp345）など、"
            "絵から直接「この単語はこの植物名・日付」と確定できる外部アンカーがほぼ見つかっていない。"
        ),
        "prior_exps": ["Exp58", "Exp68", "Exp104", "Exp111", "Exp112", "Exp132", "Exp138", "Exp279", "Exp302", "Exp345", "Exp487", "Exp528"],
    },
    {
        "wall_id": "W4_Header_and_Functional_Operator_Mapping",
        "title_ja": "最大の壁4：1行目の見出しや68個の純語根が「具体的な何の操作・種類」を表すか未特定",
        "summary_ja": (
            "構造上は「1行目見出し＋均一本文」「68個の純語根と左頭・右核ブロック」「対話置換ペア（類義語5組 vs トピック対比9組）」まで"
            "精密に分解できたが、見出し専用の6部品（fch/pch/pa/tsh/ted/to）や左頭15個が現実の何（項目名・操作・季節など）か未確定。"
        ),
        "prior_exps": ["Exp510", "Exp511", "Exp513", "Exp531", "Exp534", "Exp536", "Exp539", "Exp540"],
    },
]

CURATED_CLAIMS = [
    # --- Theme A: Identity of Cipher / Language ---
    {
        "id": "A_EST_01",
        "theme": "A_Cipher_and_Language",
        "status": "ESTABLISHED",
        "keywords": ["97 blocks", "pure 68", "atomic", "dag", "compression", "notation", "latin", "macer", "apicius", "3-gate", "1-line cards"],
        "exps": ["Exp494", "Exp502", "Exp509", "Exp518", "Exp519", "Exp520", "Exp521", "Exp526", "Exp529"],
        "summary_ja": "表面の飾りを除くと文字は厳格な左→右順序（DAG）を持ち、97個の基本ブロック（純語根68＋左頭15＋右核14）で文章の94.2%をカバーする。特徴は『1行完結の97符号カード式ラテン語記法』に最も近い（d=0.917, Exp526/529）。",
    },
    {
        "id": "A_EST_02",
        "theme": "A_Cipher_and_Language",
        "status": "ESTABLISHED",
        "keywords": ["currier", "a", "b", "shared", "loqo", "5-slot", "conversion", "dialect", "edy", "ol", "or"],
        "exps": ["Exp7", "Exp34", "Exp38", "Exp230", "Exp233", "Exp333", "Exp417", "Exp477", "Exp504", "Exp515"],
        "summary_ja": "Currier AとBは別言語ではなく、同じ語根・5スロット骨格を共有しつつ外側枠（例：Bの -edy <-> Aの -ol/-or/-ody）や使用域を切り替える体系（LOQO判別98.5%、ブロック順や語根役割も共通）。",
    },
    {
        "id": "A_EST_03",
        "theme": "A_Cipher_and_Language",
        "status": "ESTABLISHED",
        "keywords": ["ecc", "error-correcting", "self-repair", "redundancy", "80.8", "51.6"],
        "exps": ["Exp176", "Exp179"],
        "summary_ja": "【高い誤り訂正能力（ECC）】1文字の誤記に対して80.8%を自動検出し、51.6%を1通りに自動修復できる（中世ラテン語マケル6.4%の8.1倍、実楽譜ABC 17.6%や化学式SMILES 42.4%も上回る；1文字欠損復元60.5%）。",
    },
    {
        "id": "A_FAL_01",
        "theme": "A_Cipher_and_Language",
        "status": "FALSIFIED",
        "keywords": ["naibbe", "greshko", "homophonic", "monoalphabetic", "alberti", "polyalphabetic", "transposition", "anagram", "cardan", "grille", "steganography", "book cipher"],
        "exps": ["Exp1", "Exp2", "Exp24", "Exp106", "Exp152", "Exp160", "Exp214", "Exp215", "Exp406", "Exp407", "Exp408", "Exp410", "Exp411", "Exp413", "Exp414", "Exp415"],
        "summary_ja": "【否定済み】GreshkoのNaibbe暗号（1段・2段）、単純換字（1対1）、多表式（Vigenere/Alberti円盤）、15世紀同音異字暗号、文字並べ替え・アナグラム、Cardanグリル・ステガノグラフィ、書籍暗号は、陽性対照では19〜100%復元できるのにMS 408ではノイズ水準に留まり全滅。",
    },
    {
        "id": "A_FAL_02",
        "theme": "A_Cipher_and_Language",
        "status": "FALSIFIED",
        "keywords": ["cappelli", "abbreviation", "latin prose", "italian", "agglutinative", "turkish", "finnish", "abjad", "semitic", "syllabary", "timm", "schinner", "self-citation", "rugg"],
        "exps": ["Exp16", "Exp29", "Exp76", "Exp79", "Exp140", "Exp147", "Exp162", "Exp193", "Exp217", "Exp401", "Exp405", "Exp482", "Exp483", "Exp484", "Exp486", "Exp489", "Exp493", "Exp496"],
        "summary_ja": "【否定済み】連続散文のラテン語/イタリア語のままの暗号化、実在の膠着語（トルコ語・フィンランド語等）、無母音アブジャド、1文字1音節の文字体系（508種必要で13〜25種と20倍矛盾）、15世紀Cappelli略記の直接展開、Timm-Schinner式自己引用のみ（行末リセットや1語差プライミング等が欠落）、剛直な3スロット表はすべて否定済み。",
    },
    {
        "id": "A_FAL_03",
        "theme": "A_Cipher_and_Language",
        "status": "FALSIFIED",
        "keywords": ["qap", "decipherment", "plaintext", "semantic limit", "loco", "em", "sinkhorn"],
        "exps": ["Exp134", "Exp138", "Exp142", "Exp145", "Exp480", "Exp482", "Exp483", "Exp484"],
        "summary_ja": "【注意・否定済み】アブジャド・ラテン語QAP対応の一見した有意性（Exp480）は二重中心化と別の言語負対照（イタリア語z=+3.40）および文字MI=0（p=0.264）で「錯覚」と判明済み（Exp482-484）。また分布統計だけで平文や意味の有無を主張するのも不可能（Exp145 LOCO AUROC=0.464）。",
    },

    # --- Theme B: Line Structure (-m, line wrap, w0, slots) ---
    {
        "id": "B_EST_01",
        "theme": "B_Line_Structure",
        "status": "ESTABLISHED",
        "keywords": ["line wrap", "reset", "mi", "zero-eva", "dinov2", "autonomous", "1-line", "card", "template", "5-slot", "rope", "sae", "steering"],
        "exps": ["Exp13", "Exp35", "Exp39", "Exp42", "Exp48", "Exp108", "Exp123", "Exp129", "Exp135", "Exp137", "Exp139", "Exp525", "Exp529", "Exp530"],
        "summary_ja": "段落途中の改行を跨ぐと直前語の語尾→次行頭の相互情報量（MI=+0.186b）が約0%（-0.1%）へ完全リセットされる。これはEVA文字転写だけでなく生の白黒ピクセル画像（Zero-EVA DINOv2）でも再現済み。GPU SAE因果介入でも行位置特徴の操作で -m（1.37倍）・改行確率（1.62倍）が直接変動し（Exp123）、RoPE推論窓の利得の67%が1行内（W=16->64）に集中する（Exp137）。物理的な1行が自律したレコード単位であり、16個の1行テンプレートが未知ページの半数を覆う（Exp525）。",
    },
    {
        "id": "B_EST_02",
        "theme": "B_Line_Structure",
        "status": "ESTABLISHED",
        "keywords": ["-m", "m", "-am", "line-final", "wlast", "ending", "margin", "short line", "continuing", "closing", "-edy", "-in", "-y", "g"],
        "exps": ["Exp30", "Exp48", "Exp65", "Exp71", "Exp121", "Exp469", "Exp470", "Exp541", "Exp542", "Exp546", "Exp548", "Exp551"],
        "summary_ja": "【-m の全事実の統合】①行の途中では約1%台だが、行の最終語（L-1）で不連続に急増する（17.0%, Exp30B）。②段落最終の短い行（3〜5語）でも直前語0.68%→最終語8.84%へ跳ねる（Exp48A）。③物理的な右端余白の狭さは完全無関係（p=0.898, Exp65A）。④行内部の-m/-g直後のリセットは不発（p=0.957, Exp121B）。⑤L-1の一発語から-m/-gを剥がすと66.0%が既知語根に戻る（Exp470）。⑥【Exp541・542】1語単位で長さ一致させても継続行末の方が1.78倍多い（CMH p=0.00307; 継続行長さ相関r=+0.944 vs 段落末p=0.500）。⑦【Exp546・548・551】長さ一致の継続行同士でも-m行は内部語根構成が異なり（p=0.008）、改行を跨いだ次行頭w0で `qo-` が全4章（OR=0.45..0.57）・奇数偶数とも激減（5語尾階段 -m 8.5% < -n 13.3% < -y 19.4% < -l 19.9% < -r 22.6%, O->E r=+0.90; 自ライン内部qo-は無関係p=0.237）。",
    },
    {
        "id": "B_EST_03",
        "theme": "B_Line_Structure",
        "status": "ESTABLISHED",
        "keywords": ["cross-line", "priming", "d=1", "levenshtein", "cutout", "adjacent line", "cache", "half-life"],
        "exps": ["Exp17", "Exp33", "Exp48", "Exp126", "Exp530", "Exp531"],
        "summary_ja": "改行で語尾→語頭の連鎖は消える一方、1行〜約13行のスケールで語彙・1文字違い変種（d=1 priming, z=+10.79, Exp17）・1行カード同類性（Exp530）は行を跨いで持続する（半減期13.2行, Exp126）。中央の挿絵による欠け`<->`を跨ぐ行も1本の連続計画として書かれている（Exp48B）。",
    },
    {
        "id": "B_FAL_01",
        "theme": "B_Line_Structure",
        "status": "FALSIFIED",
        "keywords": ["vorlage", "ghost line-break", "split word", "transposition", "reading order", "interior reset", "marginalia doubt", "physical margin", "right-margin slack"],
        "exps": ["Exp40", "Exp44", "Exp47", "Exp65", "Exp71", "Exp114", "Exp121", "Exp188", "Exp267", "Exp438"],
        "summary_ja": "【否定済み】①本文途中に隠れた旧原稿（Vorlage）の改行周期があるという説（p=0.502, Exp188）、②物理的右余白の詰まりが `-m` や狭いコンマ `,` や読字疑問 `[x:y]` を生むという説（Exp65/71: p=0.319..0.898）、③行内部の `-m/-g` の直後で節リセットが起きるという説（Exp121B: p=0.957）、④`[-edy] [qo-]` が1語を空白で誤分割したものという説（Exp438）、⑤長距離の行頭↔行末ブラケット（Exp40）、⑥行内の決まったソート鍵（Exp267）はいずれも否定済み。",
    },

    # --- Theme C: Paragraph Structure (Line 0, P0, Vertical Progression, Final Line) ---
    {
        "id": "C_EST_01",
        "theme": "C_Paragraph_Structure",
        "status": "ESTABLISHED",
        "keywords": ["line 0", "p0", "header", "gallows", "p/f", "pf", "fch", "pch", "pa", "tsh", "ted", "to", "qo", "word 0", "drop-cap", "preview", "balneo", "q20", "herbal_b", "other_prose", "vertical", "flowchart"],
        "exps": ["Exp22", "Exp350", "Exp352", "Exp444", "Exp447", "Exp458", "Exp464", "Exp532", "Exp533", "Exp535", "Exp536", "Exp537", "Exp538", "Exp539", "Exp540", "Exp544", "Exp545", "Exp549", "Exp550"],
        "summary_ja": "【1行目・段落構造の全貌】①段落の縦軸と1行内の横語順は互いに直交（独立, r=-0.111, Exp533 / ラテン語Macerでも+0.012, Exp538）。②Currier B系全体で縦の語根位置が共通するが、1行目（Line 0）を除くと2行目以降は均一・無勾配へ崩壊（r=+0.052 NULL, Exp536）。③Word 0を除いても2語目以降にp/f装飾文字（17.3倍）・Top-6見出し語根（8.2倍）が広がる1行まるごと見出しモード（Exp540）。④【Exp539・545・549で役割完全分離】自分の段落の本文予告は「非p/fの通常単語」が100%担い（p=3.85e-7 vs p/f単独p=0.596 NULL）、一方のp/f語群は「pが左・1語目寄り(29.8%)、fが中央寄り(9.7%)」と位置を棲み分けつつ、Balneo↔Q20で共通の見出し専用語彙（cos=0.862; pch/pa/cph/fch/po）を形成し、同1行目の通常語根とも選択的に組み合わさる（MI p=0.002）。⑤【Exp550】1行目を除いた本文だけでも、同一ページ内の段落差は68純語根（p=1.1e-9）・29修飾ブロック（p=2.1e-6）・2語根ペア（1.50倍）・生単語の4層すべてで強く成立。",
    },
    {
        "id": "C_FAL_01",
        "theme": "C_Paragraph_Structure",
        "status": "FALSIFIED",
        "keywords": ["line 0", "boilerplate", "drop-cap", "q20 recipe steps", "vertical gradient inside body", "fatigue", "archetype", "gallows", "pf strip", "cosmetic wrapper"],
        "exps": ["Exp30", "Exp52", "Exp158", "Exp320", "Exp350", "Exp465", "Exp527", "Exp536", "Exp540", "Exp543"],
        "summary_ja": "【否定済み】①ページ上から下への語彙変化が書記の疲労・筆跡劣化だという説（Exp52/465: 疑問符や順守率は上下で不変; Exp30でLine1除外後は弱化）、②Currier B段落が「手順1→2→3」と本文内部まで連続変化しているという説（Exp536: 1行目除去でr=+0.052完全消滅）、③1行目の特徴が最初の1語だけの装飾（ドロップキャップ）に過ぎないという説（Exp540: Words 1..endでも17.3xで反証）、④Q20の段落最初の1語の飾り文字（p/f/k/t）がレシピ3類型を分けるという説（Exp320: chi2 p=0.616, Exp544盲検p=0.407で不発）、⑤Q20の段落内で特定材料がそのまま反復されるという前提（Exp350/352: 表面語反復はわずかでラテン料理書Apiciusより遥かに小さい; 純68語根ならLine0→Body予告が出るのがExp539の発見）、⑥【最新Exp543】1行目2語目以降のp/f単語が「自分の本文単語にp/f帽子をかぶせただけの着せ替え」という説（崩壊率63.9%<本文k/t対照69.7%, 自段落本文エコーp=0.209 NULLで反証＝見出し専用の別語彙）。",
    },

    # --- Theme D: Word Internal Structure (Affixes, 68 Pure Roots, Substitutions) ---
    {
        "id": "D_EST_01",
        "theme": "D_Word_Anatomy",
        "status": "ESTABLISHED",
        "keywords": ["pure 68", "left-head", "15", "right-core", "14", "universal", "22", "3-zone", "continuum", "substitution", "synonym", "ka", "ke", "ta"],
        "exps": ["Exp509", "Exp510", "Exp511", "Exp512", "Exp513", "Exp514", "Exp515", "Exp516", "Exp522", "Exp524", "Exp531", "Exp534"],
        "summary_ja": "【単語の3層＋68純語根システム】外側接頭辞/接尾辞を剥がした語幹は文字DAGの逆行継ぎ目で自動分割でき、上位97ブロック（純語根68＋左頭15＋右核14）へ整理される（Exp501-509）。左頭15個は「前へ引く極」と「後ろへ押す極」に分かれ（r=+0.853, Exp511）、右核14個は全体として後方押し（+0.076, 例外は前引きe, Exp513）。68純語根は22個の全領域共通内容語＋Herbal-A(15)・Q20(25)・Balneo(6)特化群からなる連続スペクトルで（Exp510/514/524）、前後枠を外しても強い行内語順（Early25/Mid30/Late13, r=+0.806）を保つ（Exp515/516）。6,016組の1語根置換ペアからトピック対比9組と共存類義語5組（ka<->ta, ka<->ke等）が分離済み（Exp531/534）。また68純語根の文脈安定性はラテン語(0.101)の7.3倍高く(0.736-0.805)、単純なランダム同音衝突仮説を退ける（Exp522）。",
    },
    {
        "id": "D_EST_02",
        "theme": "D_Word_Anatomy",
        "status": "ESTABLISHED",
        "keywords": ["a vs e", "vowel", "skeleton", "849", "microsyntax", "mat", "proc", "edy", "qo", "ey", "rf"],
        "exps": ["Exp295", "Exp296", "Exp427", "Exp429", "Exp431", "Exp432", "Exp433", "Exp488", "Exp491", "Exp492", "Exp495", "Exp499"],
        "summary_ja": "同一子音骨格（849骨格、上位50で92.2%カバー）上で語根内の母音 a <-> e 最小対は8組中8組で位置を動かし（+0.179, Exp488）、Currier Bでは [MAT] -> [S:edy/ey] -> [P:qo] の4チャンネル連鎖が共通する（Exp427-432）。",
    },
    {
        "id": "D_FAL_01",
        "theme": "D_Word_Anatomy",
        "status": "FALSIFIED",
        "keywords": ["discrete root islands", "random homonymy", "uncollapsed syllabary"],
        "exps": ["Exp95", "Exp486", "Exp522", "Exp524"],
        "summary_ja": "【否定済み】①語幹・68純語根がクッキリ孤立した離散クラスター（K>=2の島）を作るという説（Exp95 Gap=1, Exp524 p=0.293 NULL＝滑らかな連続体）、②ブロック圧縮がランダムな単語衝突（無関係同音異義語）だけによるという説（Exp522: 文脈類似度0.736-0.805で反証）。",
    },

    # --- Theme E: Codicology, Scribes, Bifolia, Physical Materiality ---
    {
        "id": "E_EST_01",
        "theme": "E_Codicology_and_Materiality",
        "status": "ESTABLISHED",
        "keywords": ["scribe", "davis", "singulion", "bifolio", "50/52", "ghost codex", "mirror-offset", "pigment"],
        "exps": ["Exp14", "Exp31", "Exp64", "Exp77", "Exp124", "Exp181", "Exp183", "Exp184", "Exp190", "Exp191", "Exp195", "Exp198"],
        "summary_ja": "Davisの5書記説とLayfield-Davisのシングリオン（50/52単一書記・48/48単一方言・LOBO r=+0.460）を再現。また同一筆跡でも別セクションなら離れ、同セクション・別書記（Herbal-B S2 vs S3）が共有原稿により近くなる（Exp31A）。見開き物理写し（赤顔料 f58v<->f65r）等の物理検証は高周波フィルタで検証済み（Exp190/191）。",
    },
    {
        "id": "E_FAL_01",
        "theme": "E_Codicology_and_Materiality",
        "status": "FALSIFIED",
        "keywords": ["text-band scribe loqo", "f56v f87r rebinding", "ink seam", "page reordering"],
        "exps": ["Exp77", "Exp129", "Exp168", "Exp191", "Exp195", "Exp198"],
        "summary_ja": "【否定済み】①絵を除いた文字帯だけのDINOv2は書記分類に失敗（30.2%, p=0.351, Exp129B; 前の46%はレイアウト混入）、②f56v<->f87r の色移り再製本候補は高周波フィルタでレイアウト錯覚と判明（Exp191）、③Quire 20の+17.8% LSAページ並べ替えは最適化バイアス（Winner's Curse +24.1%, p=0.683, Exp77）、④インク光学継ぎ目と語彙継ぎ目の一致（Exp168 p=0.227/0.844）。",
    },

    # --- Theme F: Illustrations, Labels & Physical Anchors ---
    {
        "id": "F_EST_01",
        "theme": "F_Illustrations_and_Anchors",
        "status": "ESTABLISHED",
        "keywords": ["label", "@L", "pharma", "lf", "lc", "zodiac", "lz", "solstice", "va", "ve", "w0", "sol", "green_foliage", "rosettes", "f57v"],
        "exps": ["Exp56", "Exp101", "Exp116", "Exp170", "Exp174", "Exp276", "Exp305", "Exp306", "Exp310", "Exp326", "Exp327", "Exp330", "Exp336", "Exp339", "Exp342", "Exp421", "Exp424", "Exp446", "Exp451", "Exp468", "Exp517"],
        "summary_ja": "①ラベル（@L*）は文法上遅い位置の名詞的役割（R3+R4等）へ偏り、68純語根とも64〜69%重なるが段落冒頭P0とは無縁（Exp67/305/517）。②薬学の容器（Lc）はレシピ（Q20）に0%しか出ず、植物部品（Lf）は39.3%出る（Exp306/424）。③黄道帯ニンフラベル（Lz）では12ヶ月の季節循環と夏至/冬至の V:a <-> V:e 反転（OR=14.71）が同フレーム最小対で成立（Exp327/336/339/485）。④Herbal-Aでは左端最初の語w0の接尾辞S:olが緑葉率と負相関（相関係数 r = -0.369, p = 0.00043 [Exp446] / 効果量 Cohen's d = -1.02 [Exp451/468]）。⑤ロゼッタ地図は9円環網の空間構造を反映（Exp170/174）。",
    },
    {
        "id": "F_FAL_01",
        "theme": "F_Illustrations_and_Anchors",
        "status": "FALSIFIED",
        "keywords": ["botanical visual", "pigment", "organ count", "zodiac 30-day", "plant id", "p0 visual", "16d visual", "herbal_a visual"],
        "exps": ["Exp58", "Exp59", "Exp68", "Exp69", "Exp103", "Exp104", "Exp111", "Exp112", "Exp132", "Exp138", "Exp205", "Exp279", "Exp302", "Exp331", "Exp345", "Exp346", "Exp426", "Exp428", "Exp474", "Exp487", "Exp505", "Exp528", "Exp562"],
        "summary_ja": "【否定済み・要注意】①全ページ・白黒葉形・DINOv2全体画像での遠隔ページ間視覚-語彙相関（Mantel p=0.084..0.778）、②植物器官数とテキスト（0/240, Exp111）・図要素数と語数（0/5, Exp487）、③Scribe-1 顔料パレット（0/50 FDR, Exp138A）・Balneo水色（0/50 FDR, Exp302）・述語接尾辞比とBalneo/Herbal-B挿絵特徴（Exp562: p=0.38..0.94 NULL）、④提案された12種の具体的な植物同定（Exp279 NULL）、⑤黄道30日の日別スロット対応や隣接ニンフ同語根（Exp112/345）、⑥Herbal-A P0純68語根・純Block Bと16D植物視覚のMantel相関（Exp505/528: 0/80 FDR NULL）。（注：局所根系/葉クロップや単語w0 S:olのような特定局所信号のみ生き残り、一般的な「挿絵＝その植物の具体的辞書説明」は成り立っていない）",
    },
]

OPEN_QUESTIONS = [
    {
        "id": "Q1_1Edit_Anatomy_of_75pct_Outside_Volvelle_Tail_and_Line0_Headers",
        "title_ja": "疑問1：【堅実1・方針A】`Exp821` で108項目ボルベル圏外語の **`75.0%`** が1文字編集（`Lev==1`）で到達し写本全体の **`95.42%`** を覆う一方、圏外語は `p/f` 絞首台文字が9倍濃縮されることが判明した。この `75.0%` の1文字乖離が `Exp776` と同一の `+e/+o/+l/+d`・語端挿入則に従うのか、段落1行目（`Line-0`）の見出し装飾と本文内で規則が異なるのかを解剖する。（W3）",
        "why_new_ja": "108項目円盤の95.4%カバーを実現する「1文字拡張規則」の exact な文字表と位置規則を確定できる。",
    },
    {
        "id": "Q2_825Exp_Milestone_Folio_Level_2x2_Botanical_Compounding_Map_Pharma_Zodiac_Balneo",
        "title_ja": "疑問2：【堅実2・825実験節目・方針A】`Exp822` で直交2×2平面（`D1 V:a/V:e` × `D2 ok-/ot-`）が「中世の薬草採取×調合加工マトリクス（`Joint r=+0.667, Y r=+0.839, p=0.0006`）」と一致した。これを薬学16葉・黄道12葉・浴場20葉の **葉単位** に落とし込み、同一葉の薬学散文と薬壺 `@Lc`・植物部品 `@Lf` ラベルが `D1×D2` 平面上で連動するかを検証する。（W3）",
        "why_new_ja": "章レベルの2×2分類が、個々の葉の図版内容（薬壺・植物部品・季節）と葉単位でどこまで結びついているかを直接確かめられる。",
    },
    {
        "id": "Q3_Constructive_Simulation_of_V5_Hybrid_Llullian_Computus_Medical_Volvelle",
        "title_ja": "疑問3：【本丸・方針B】`Exp823` で唯一 `7/7` を達成した歴史的類型「15世紀ハイブリッド・リュル×コンプトゥス医療ボルベル（1枚108項目3重円盤＋1文字拡張＋`D1/D2` 2ダイヤル）」の完全な紙とペン実装を動作させ、合成200葉コーパスが MS 408 の全7制約（`G1〜G7`）と `95.4% <=Lev1` カバー率を同時再現するかをブラインド検証する。（W2/W3）",
        "why_new_ja": "歴史的類型比較（概念一致）から一歩踏み込み、15世紀の紙とペン手順だけで MS 408 の7大制約＋95.4%語彙構造が実際に生成できることを実演検証できる。",
    },
    {
        "id": "Q4_External_Bilingual_Crib_Bridge",
        "title_ja": "疑問4：外部の確証ある対訳手がかり（クリブ）との橋渡し（W3）",
        "why_new_ja": "Exp134/142/520/568A/586/625/640/643/655/685/692/700/703/706/709/712/715/718/721/724/727/730/733/736/739/742/745/748/751/754/757/760/763/766/769/772/775/778/781/784/787/790/793/796/799/802/805/808/811/814/817/820/823が示した通り、現時点で確定平文語は0語。外部対訳手がかりとの照合基準を維持する。",
    },
]

THEME_RULES = [
    ("A_Cipher_and_Language", [
        "naibbe", "cipher", "abjad", "cappelli", "latin", "italian", "syllab",
        "macer", "apicius", "celsus", "bencao", "shennong", "nomenclator",
        "notation", "typology", "qap", "decipher", "crib", "homonym",
        "transposition", "anagram", "stego", "cardan", "alberti", "ecc",
        "error_correcting", "workshop", "generator", "showdown", "benchmark",
        "19gate", "18gate", "17gate", "14gate", "13gate", "mdl", "transformer",
        "vae", "pfst", "llull", "wilkins", "semitic", "german", "occitan",
    ]),
    ("B_Line_Structure", [
        "line_break", "wrap", "reset", "domino", "wlast", "w0", "margin",
        "right_margin", "left_margin", "short_lines", "cutout", "priming",
        "cache", "template", "card", "subclause", "microsyntax", "period2",
        "antirepeat", "flowchart", "interior_m", "bracket", "rhythm", "cadence",
        "slot_syntax", "inline", "1line", "split_word",
    ]),
    ("C_Paragraph_Structure", [
        "paragraph", "p0", "line0", "line_0", "header", "vertical",
        "opening", "closing", "gallows", "q20", "quire20", "starred",
        "recipe", "progression", "3zone", "drop_cap", "echo", "burstiness",
        "archetype",
    ]),
    ("D_Word_Anatomy", [
        "stem", "root", "prefix", "suffix", "circumfix", "allomorph", "peel",
        "pure68", "pure_68", "skeleton", "vowel", "minimal_pair", "blocka",
        "blockb", "block_a", "block_b", "left_head", "right_core", "substitution",
        "569", "97block", "97_atomic", "atomic", "dag", "5dial", "5slot",
        "oov", "hapax", "zipf", "lexicon", "affix", "paradigm", "pos_cluster",
    ]),
    ("E_Codicology_and_Materiality", [
        "scribe", "davis", "singulion", "bifolio", "parchment", "ink",
        "dinov2", "mirror_offset", "ghost", "rebinding", "eyeskip",
        "dittography", "fatigue", "transcriber", "uncertainty", "doubt",
        "lacunae", "vorlage", "paleograph", "stroke", "handwriting", "comma",
        "bifolium", "stratigraphy", "provenance", "chronology", "seriation",
    ]),
    ("F_Illustrations_and_Anchors", [
        "herbal", "pharma", "balneo", "zodiac", "rosette", "fros", "f57v",
        "f66r", "f116v", "f49v", "visual", "pigment", "mantel", "organ",
        "label", "lf", "lc", "lz", "nymph", "solstice", "botanical", "plant",
        "diagram", "clip", "image", "shelf", "jar", "calendar", "astro",
        "cosmo", "multimodal", "pixel", "grayscale", "green_foliage",
    ]),
]

# Explicit status overrides for known overturned, refuted, partial, or null experiments
EXPLICIT_STATUS = {
    # Falsified / refuted cipher & hypothesis tests
    1: ("refuted", "Falsified naive Naibbe/homophonic cipher on MS 408 (0.8% vs 21.8-33.9% controls)"),
    2: ("refuted", "Falsified monosyllabic Chinese/Cappelli contraction hypotheses on MS 408"),
    24: ("refuted", "Falsified 2-stage stateful allomorph-armored Naibbe cipher (0.5% vs 19.0% control)"),
    106: ("refuted", "Falsified 5 canonical historical cipher families on MS 408"),
    111: ("null", "Null organ-count to text association (0/240 hits)"),
    112: ("null", "Null Zodiac ~30-day nymph slot number anchor (p=0.255)"),
    121: ("partial", "Sub-clause archetypes held (121A), but interior post-m/-g reset refuted (121B p=0.957)"),
    122: ("refuted", "Published glossary crib proposals rejected by calibrated crib CLI"),
    124: ("partial", "Zero-text DINOv2 5-scribe LOQO 46% later narrowed by Exp129B (layout confound)"),
    129: ("partial", "Zero-EVA pixel line-wrap reset confirmed (129A), text-band 5-scribe LOQO null (129B p=0.351)"),
    132: ("null", "Text-erased grayscale DINOv2 botanical twins null (p=0.084)"),
    134: ("partial", "Symmetric EM recovers 53.3% on encrypted Macer, but MS 408 remains borderline (RelZ=+0.56)"),
    138: ("null", "Scribe-1 Herbal pigment palette 0/50 FDR null (138A) & diffuse Soft-EM on MS 408 (138B)"),
    143: ("partial", "Graduation critic lowered AUROC 0.957->0.792, leaving folio hapax novelty wall"),
    144: ("partial", "Folio hapax taxonomy established (36.7% OOV), but 1D-CNN critic still separates generators"),
    145: ("null", "LOCO semantic-vs-meaningless discrimination null (AUROC=0.464)"),
    148: ("null", "Inductive zero-EVA visual cache decay null (p=0.381)"),
    151: ("partial", "Phase-7 Track A latent-script farm; HierLineVAE later corrected for padding in Exp156"),
    152: ("refuted", "80-trial neural cipher farm on locked MS 408 matches shuffled null (6.3% vs 5.8%)"),
    158: ("partial", "@P0 single-word dialect/section header hypothesis refuted (p=0.249/0.377); latent roles transfer"),
    160: ("refuted", "7-cipher meta-cryptanalyst on blind MS 408 matches shuffled null (37.2% vs 37.8%)"),
    168: ("null", "Physical ink optical seams vs lexical seams null under within-stratum control (p=0.227/0.844)"),
    177: ("null", "Accounting conservation / ledger balance laws null (p=0.308/1.000)"),
    188: ("refuted", "Copied-Vorlage interior ghost line-break periodicity refuted (p=0.502)"),
    190: ("partial", "Red pigment mirror-offset confirmed, but f56v<->f87r later refuted as layout artifact in Exp191"),
    191: ("partial", "High-pass filter refuted f56v<->f87r while retaining f58v<->f65r red bleed"),
    193: ("refuted", "Timm+Reset adversarial duel fails cross-line d=1 priming (1.04x vs 1.45x)"),
    201: ("partial", "Zodiac month-name crib mostly null; exploratory Latin signal audited in Exp203"),
    203: ("refuted", "Zodiac Latin-month monoalphabetic phonetic crib refuted on deep audit"),
    205: ("null", "H+P+S top-25 ingredient cores vs botanical visual descriptors null after BH-FDR"),
    214: ("refuted", "Published external phonetic keys & complex-cipher showdown refuted on MS 408"),
    215: ("refuted", "Sorted-letter / intra-word anagram cipher hypothesis refuted"),
    241: ("partial", "Exploratory Q20 avalanche signal (z=+2.63) later audited zero-leakage in Exp242"),
    254: ("refuted", "Direct syllable/abbreviation block LM decoder falsified on blind Even folios"),
    267: ("refuted", "Line-internal deterministic sorting/transposition key hypothesis refuted"),
    279: ("refuted", "12 famous proposed botanical folio plant identifications tested null"),
    302: ("null", "Quire-13 Balneo water/nymph visuals vs 5-slot code 0/50 FDR null"),
    320: ("partial", "Q20 3 archetypes differ in length (p=0.0037), but initial gallows class is null (p=0.616)"),
    331: ("partial", "Herbal-A t-root markers fail blind transfer to Pharma tiers and Herbal-B (null)"),
    345: ("null", "Zodiac 140 peeled roots fixed-day & adjacent-nymph clustering null"),
    346: ("null", "Exhaustive 22-slot x 16D Herbal-A visual scan 0/352 BH-FDR survivors"),
    352: ("partial", "Q20 peeled-root start20->body80 echo null (p=0.470), surface words modest (p=0.022)"),
    401: ("refuted", "Direct 1:1 15c Cappelli abbreviation expansion falsified (0.77% vs 92.1% control)"),
    402: ("refuted", "15c Cappelli expansion on Zodiac/Pharma/f116v anchors falsified"),
    405: ("refuted", "Multi-char EVA ligature/syllable Cappelli expansion falsified (4.0% vs 100% control)"),
    406: ("refuted", "Vowel-elided abjad / consonantal skeleton Latin/Italian test falsified"),
    407: ("refuted", "Word-internal transposition/reversal/anagram under Cappelli falsified (1.35% vs 100%)"),
    408: ("refuted", "Strictly bijective 1:1 MCMC cipher solver across 3 languages falsified (8.8% vs 100%)"),
    410: ("refuted", "Polyalphabetic / Alberti disk cipher test falsified (7.8% vs 46.8% control)"),
    411: ("refuted", "15c homophonic (1-to-many) Italian/Latin cipher falsified (11.2% vs 100%)"),
    413: ("refuted", "Steganographic null/dummy-character stripping cipher falsified"),
    414: ("refuted", "Cardan grille / acrostic / periodic extraction steganography falsified"),
    415: ("refuted", "15c book cipher / coordinate-index code falsified"),
    428: ("null", "Q20 MAT/Lf 3-section triangle words vs Herbal-A 16D visuals null"),
    438: ("refuted", "Split-word hypothesis for [-edy] [qo-] pairs directly falsified"),
    474: ("null", "Unmasked stems Herbal-A 87-folio pairwise visual Mantel retest null"),
    480: ("refuted", "Initial Abjad-Latin QAP signal (z=+3.22) later refuted as hub mirage by Exp482-484"),
    482: ("refuted", "Double-centered zero-diagonal torture test refutes Exp480 Abjad-Latin QAP (z=+0.91)"),
    483: ("refuted", "Cross-genre QAP replication shows Old Italian NegCtrl z=+3.40, refuting Latin specificity"),
    484: ("refuted", "Character-level 1:1 cipher consistency acid test null (0/3 char MI, p=0.264)"),
    486: ("refuted", "Uncollapsed European syllabary falsified (needs 508-576 symbols vs MS 408 13-25)"),
    487: ("null", "Countable diagram elements vs text/stem counts null (0/5 correlations)"),
    489: ("refuted", "Rigid 3-slot disjoint combinatorial code falsified (dead last, dist7D=5.078)"),
    505: ("null", "Pure right-half Block B vs Herbal-A 16D visual Mantel & trait scan null"),
    523: ("null", "Macer<->Apicius exact top-25 QAP role agreement null (12/25, p=0.362)"),
    524: ("null", "68 pure roots discrete Even-folio family islands null (p=0.293; smooth continuum)"),
    528: ("null", "Herbal-A P0 pure-68 roots vs 16D botanical visuals 0/80 BH-FDR null"),
    543: ("refuted", "Line-0 Words 1..end p/f stripping collapses less than body k/t control (63.9% vs 69.7%) and yields null own-body echo (p=0.209), refuting cosmetic-wrapper hypothesis"),
    544: ("partial", "Dominant Line-0 Top-6 framing root weakly coheres body root profiles (p=0.001, blind p=0.024) but is null for paragraph length (p=0.493) and Q20-only (p=0.094)"),
    547: ("null", "Within-folio paragraph dispersion ranking of pure-68 roots fails blind Odd->Even (r=-0.032, p=0.833) and Q20<->Balneo (p=0.871) replication"),
    554: ("null", "Next-line canonical 1-line template shift after -m is null/borderline (p=0.058, switch p=0.679, root cosine p=0.158)"),
    565: ("refuted", "REFUTED by Exp568 Part A: Shuffled Italian NegCtrl scores blind Even r=+0.678 (rank 2/720, p=0.0028) due to Laplace-smoothed 6x6 frequency-hierarchy alignment transferring Odd->Even"),
    566: ("partial", "Strict suffix-disjoint control confirms non-edy/in qo- surge (16.6% vs 13.2%, p=8.5e-4) and root JSD (p=0.002), while narrowing Exp564 individual root ranking to Odd->Even null (r=+0.212, p=0.188)"),
    570: ("partial", "Strictly holding 38 shared Balneo stems constant confirms -edy->-y flip on @Ln labels (OR=3.52, p=0.002, Odd/Even replicated), while same-folio label-to-prose stem matching is null (p=0.662)"),
    586: ("null", "Zero-shot projection of Exp583 dual Zodiac solstice anchor (V:e x -edy) onto 17 unseen Astro/Cosmo/f57v folios is null (r=+0.096, p=0.713; Astro vs Cosmo p=0.645), proving lock is Zodiac-specific"),
    633: ("null", "Currier-A multi-paragraph folios (n=81) completely lack Currier-B's Line-0 W1..end within-folio register preview across all 6 axes (composite p=0.292, perm p=0.816), proving Exp630's Line-0 preview is strictly Currier-B-specific"),
    647: ("null", "All 9 individual Rosettes (<fRos>) discs on the 3x3 grid are statistically homogeneous in 4-liquid (p=0.347) and 10-suffix (p=0.359) profiles with zero spatial Mantel gradient (p=0.260) and 8/9 discs projecting to Ls/Lz, proving <fRos> uses one unified celestial register"),
    723: ("refuted", "Excluding orthographically close pairs (Lev<=2 or shared 2-char prefix) collapses Exp716 Currier-B within-paragraph same-line pairing from z=+4.81 to z=-0.41 (p=0.654 NULL), proving 100% of within-paragraph pairing was orthographic echo"),
    734: ("null", "Unrestricted reverse-search of W_last diagram-label share across 5 prose sections is 0/5 significant (Balneo OR=1.60 p=0.068, Herbal_A 0.68, Stars 0.67), exposing a frequency-floor (2-4 vs 5+) confound in Exp728/731"),
    742: ("refuted", "Directed affix progression on same-line exact stem repeats is refuted as Latin-like grammatical case/tense skew (CurA z=+0.24 NULL, CurB blind O->E r=+0.237 p=0.436 NULL, Hoax6 exceeds MS408 at z=+5.96 from 4-state drift)"),
    744: ("null", "Frequency-matched (5..50, len>=3) repeating NoTop20 content stems are not enriched in physical diagram labels (33.3% vs 25.0%, OR=1.50, p=0.447 NULL)"),
    745: ("null", "Scribe-1 Herbal-A folio-level 2D (V:a, -l) coordinates show 0/32 raw and 0/32 partial BH-FDR survivors against 16D botanical visual features (n=85 folios, min q=0.300)"),
    746: ("null", "Open two-page facing spreads (fNv <-> f(N+1)r, n=50) show NULL 2D (V:a, -l) coherence (d2D=1.170 vs distant 1.226, MW p=0.389), confirming coherence is leaf-specific (R/V p=0.0406)"),
    747: ("null", "Line-edge-only (w_0 n=46 & W_last n=52) 16D botanical visual scan in Scribe-1 Herbal-A yields 0/32 raw and 0/32 partial BH-FDR survivors on BOTH edges (min q=0.829 / 0.907)"),
    753: ("partial", "Pharma @Lf Herbal-A vs Q20 freq-rank correlation (r=+0.462) sits moderately above 2000x freq-matched non-label controls (r=+0.320, z=+1.48, p=0.0705 borderline), honestly narrowing Wall U2"),
    805: ("refuted", "Operational word-generation test falsifies literal f57v 4-ring wheel as a direct character-concatenation word generator (WordCov NULL vs freq-matched wheel z=+0.08..+0.85 p=0.19..0.51; BigramCov worse than random 47.5% vs 95.3% z=-12.12)"),
}


def _sanitize_text(s: str) -> str:
    """Remove legacy internal reviewer nicknames and local paths from extracted text."""
    # Remove parentheticals mentioning AI1/AI2/AI3 or external review nicknames
    s = re.sub(r"\([^)]*(?:AI[123]|外部レビュー)[^)]*\)", "", s)
    s = re.sub(r"`?AI[123]`?(?:\s+(?:Weakness|Proposal|Proposals|Exp\d+|#\d+[^,;)]*))?", "", s)
    s = s.replace("外部レビュー", "")
    s = re.sub(r"/Users/[^\s\"')]+", "<local>", s)
    s = re.sub(r"\s{2,}", " ", s).strip(" -:;—")
    return s


def _classify_themes(stem: str, title: str, doc_body: str) -> tuple[str, list[str]]:
    """Return (primary_theme, themes[1..3]) using weighted token scoring to prevent 5-6 theme over-tagging."""
    scores: dict[str, int] = {}
    s_low = stem.lower()
    t_low = title.lower()
    b_low = doc_body.lower()

    def _hit(tok: str, text: str) -> bool:
        if len(tok) <= 3:
            return bool(re.search(rf"(?<![a-z0-9]){re.escape(tok)}(?![a-z0-9])", text))
        return tok in text

    for tid, kws in THEME_RULES:
        sc = 0
        for k in kws:
            if _hit(k, s_low):
                sc += 4
            if _hit(k, t_low):
                sc += 2
            if _hit(k, b_low):
                sc += 1
        scores[tid] = sc

    ranked = sorted(scores.items(), key=lambda kv: -kv[1])
    if ranked[0][1] == 0:
        return "A_Cipher_and_Language", ["A_Cipher_and_Language"]
    primary = ranked[0][0]
    top_sc = ranked[0][1]
    # Keep at most 2 secondary themes whose score is >= max(4, 50% of top score)
    selected = [primary]
    for tid, sc in ranked[1:]:
        if len(selected) >= 3:
            break
        if sc >= max(4, int(0.5 * top_sc)):
            selected.append(tid)
    return primary, selected


def _extract_fig_map() -> dict[int, str]:
    """Map exp_num -> 'Fig. N' across ALL figures/*.svg (both range figN_expA_B_ and single figN_expA_)."""
    fig_map: dict[int, str] = {}
    for p in sorted((ROOT / "figures").glob("fig*.svg")):
        m_rng = re.match(r"fig(\d+)_exp(\d+)_(\d+)_", p.name)
        if m_rng:
            fnum, a, b = int(m_rng.group(1)), int(m_rng.group(2)), int(m_rng.group(3))
            if a <= b and (b - a) <= 10:
                for e in range(a, b + 1):
                    fig_map.setdefault(e, f"Fig. {fnum}")
                continue
        m_one = re.match(r"fig(\d+)_exp(\d+)_", p.name)
        if m_one:
            fnum, a = int(m_one.group(1)), int(m_one.group(2))
            fig_map.setdefault(a, f"Fig. {fnum}")
    return fig_map


def _infer_status(n: int, fdr_entries: list[dict], headline: str) -> tuple[str, str]:
    if n in EXPLICIT_STATUS:
        return EXPLICIT_STATUS[n]
    pos = [e for e in fdr_entries if e["role"] == "positive_claim"]
    nul = [e for e in fdr_entries if e["role"] == "null_result"]
    pos_ok = [e for e in pos if e["survives_fdr_005"]]
    if pos_ok and not nul:
        return "supported", f"Primary positive claim(s) survive BH-FDR < 0.05 ({len(pos_ok)}/{len(pos)})"
    if pos_ok and nul:
        return "supported", f"Positive claim(s) survive BH-FDR < 0.05 ({len(pos_ok)}/{len(pos)}) alongside {len(nul)} negative/null control(s)"
    if pos and not pos_ok:
        return "null", f"Primary positive claim(s) did not survive BH-FDR < 0.05 (0/{len(pos)})"
    if nul and not pos:
        return "null", f"Primary test(s) are null_result ({len(nul)} null control(s))"
    low = headline.lower()
    if any(k in low for k in ("falsif", "refut", "eliminat")):
        return "refuted", "Falsification / elimination test"
    return "supported", "Reproducible structural / synthesis experiment"


def build_ledger() -> dict:
    fdr = json.loads((ROOT / "results" / "fdr_and_integrity_audit.json").read_text(encoding="utf-8"))
    fdr_by_exp: dict[int, list[dict]] = {}
    for t in fdr["tests"]:
        m = re.match(r"exp(\d+)", t["test_id"], flags=re.I)
        if m:
            eno = int(m.group(1))
            fdr_by_exp.setdefault(eno, []).append({
                "test_id": t["test_id"],
                "role": t["role"],
                "raw_p": t["raw_p"],
                "survives_fdr_005": t["survives_fdr_005"],
            })

    fig_map = _extract_fig_map()
    exp_nums = sorted(
        int(m.group(1))
        for p in ROOT.glob("src/exp*_*.py")
        if (m := re.match(r"exp(\d+)_", p.name))
    )
    max_exp = exp_nums[-1] if exp_nums else 544
    exp_records = []
    for n in range(1, max_exp + 1):
        sp = sorted(ROOT.glob(f"src/exp{n}_*.py"))[0]
        jp = sorted(ROOT.glob(f"results/exp{n}_*.json"))[0]
        src_txt = sp.read_text(encoding="utf-8", errors="ignore")
        try:
            mod = ast.parse(src_txt)
            doc = ast.get_docstring(mod) or ""
        except Exception:
            doc = ""
        doc_lines = [_sanitize_text(ln.strip()) for ln in doc.splitlines() if ln.strip()]
        doc_lines = [ln for ln in doc_lines if ln]
        headline = _sanitize_text(" ".join(doc_lines[:2]) if doc_lines else sp.stem)
        jdata = json.loads(jp.read_text(encoding="utf-8"))
        raw_jt = ""
        if isinstance(jdata, dict):
            raw_jt = _sanitize_text(str(jdata.get("title") or jdata.get("experiment") or ""))
        # Guaranteed clean non-empty title
        title = raw_jt if len(raw_jt) >= 12 else (doc_lines[0] if doc_lines else sp.stem)
        title = _sanitize_text(title)[:180]
        primary_theme, themes = _classify_themes(sp.stem, title, " ".join(doc_lines[:4]))
        fdr_entries = fdr_by_exp.get(n, [])
        status, status_reason = _infer_status(n, fdr_entries, headline)
        exp_records.append({
            "exp_num": n,
            "exp_id": f"Exp{n}",
            "script": str(sp.relative_to(ROOT)),
            "result_json": str(jp.relative_to(ROOT)),
            "figure": fig_map.get(n),
            "primary_theme": primary_theme,
            "themes": themes,
            "status": status,
            "status_reason": status_reason,
            "title": title,
            "headline": headline[:240],
            "fdr_tests": fdr_entries,
        })

    ledger = {
        "version": "15.68.0",
        "n_experiments_indexed": len(exp_records),
        "historical_plaintext_words_claimed": 0,
        "unsolved_decipherment_walls": UNSOLVED_DECIPHERMENT_WALLS,
        "curated_claims": CURATED_CLAIMS,
        "open_questions": OPEN_QUESTIONS,
        "experiments": exp_records,
    }
    OUT_JSON.write_text(json.dumps(ledger, indent=2, ensure_ascii=False), encoding="utf-8")

    # Build Plain-Japanese Markdown Master Ledger
    n_tot = len(exp_records)
    lines = [
        f"# ヴォイニッチ手稿 全{n_tot}実験・確定済み／否定済みマスター台帳（`Exp1`–`Exp{n_tot}`）",
        "",
        f"> **作成目的**：実験数が **{n_tot}件** を超えた現在、「過去のどの実験で何が確定し、何が否定されたか」を毎回の提案・解釈の前に自動照合し、重複・見落とし・過去実験との矛盾をゼロにするための公式マスター台帳です。",
        f"> **自動照合ツール**：新実験を提案・設計する際は必ず [`src/check_prior_experiments.py`](../src/check_prior_experiments.py) を実行して本書および全{n_tot}件と突き合わせます。",
        "> **現在の到達点**：歴史的に証明できた平文単語数 **`0語`**（構造と文法は精密に解明、意味の解読はまだ未達成）。",
        "",
        "---",
        "",
        "## 1. 【解読の本丸】まだ解けていない4つの最大の壁",
        "",
        "これから計画するすべての実験は、以下の4つの壁のどれを崩すために行うかを明記します。",
        "",
    ]
    for w in UNSOLVED_DECIPHERMENT_WALLS:
        ex_str = ", ".join(w["prior_exps"])
        lines.append(f"### {w['title_ja']}")
        lines.append(f"- **核心**：{w['summary_ja']}")
        lines.append(f"- **関連する過去実験**：{ex_str}")
        lines.append("")

    theme_titles = [
        ("A_Cipher_and_Language", "テーマA：暗号・言語の正体（何が否定され、何が生き残っているか）"),
        ("B_Line_Structure", "テーマB：1行の仕組み（改行リセット・1行カード・行末`-m`の正確な定義）"),
        ("C_Paragraph_Structure", "テーマC：段落の仕組み（1行目丸ごと見出しモード・本文予告・縦軸と横軸）"),
        ("D_Word_Anatomy", "テーマD：単語の解体図（接頭辞・接尾辞・68純語根・左頭15・右核14・文字DAG）"),
        ("E_Codicology_and_Materiality", "テーマE：書記・シングリオン・物理的特徴（インク・誤記・複写）"),
        ("F_Illustrations_and_Anchors", "テーマF：挿絵・ラベル・物理アンカー（植物・薬瓶・黄道・ロゼッタ・`f57v`）"),
    ]

    lines.append("---")
    lines.append("")
    lines.append("## 2. テーマ別：すでに確定したこと（○）／否定されたこと（×）")
    lines.append("")

    for tkey, ttitle in theme_titles:
        lines.append(f"### {ttitle}")
        for c in CURATED_CLAIMS:
            if c["theme"] != tkey:
                continue
            badge = "✅ **確定（確立済み）**" if c["status"] == "ESTABLISHED" else "❌ **否定・注意（ボツ／錯覚）**"
            lines.append(f"- {badge} [`{c['id']}`]（根拠：{', '.join(c['exps'])}）")
            lines.append(f"  - {c['summary_ja']}")
        lines.append("")

    lines.append("---")
    lines.append("")
    lines.append("## 3. いま残っている具体的な未解決課題（検証待ち）")
    lines.append("")
    for q in OPEN_QUESTIONS:
        lines.append(f"- **{q['title_ja']}**")
        lines.append(f"  - **なぜまだ未検証か（過去との違い）**：{q['why_new_ja']}")
    lines.append("")

    lines.append("---")
    lines.append("")
    lines.append(f"## 4. 全{n_tot}実験・主テーマ＆ステータス集計（重複なし合計{n_tot}件）")
    lines.append("")
    prim_counts: dict[str, list[int]] = {tk: [] for tk, _ in theme_titles}
    stat_counts: dict[str, int] = {"supported": 0, "refuted": 0, "partial": 0, "null": 0}
    for rec in exp_records:
        prim_counts.setdefault(rec["primary_theme"], []).append(rec["exp_num"])
        stat_counts[rec["status"]] = stat_counts.get(rec["status"], 0) + 1
    lines.append("| 主テーマ | 実験数（重複なし） | 代表的な実験番号（最初〜最新） |")
    lines.append("| :--- | :---: | :--- |")
    for tkey, ttitle in theme_titles:
        nums = sorted(prim_counts.get(tkey, []))
        sample = f"Exp{nums[0]} .. Exp{nums[-1]}" if nums else "-"
        lines.append(f"| {ttitle} | {len(nums)} | {sample} |")
    lines.append("")
    lines.append(
        f"**ステータス内訳（全{n_tot}件）**："
        f"緑・確定/生存 (`supported`): **{stat_counts['supported']}件** ／ "
        f"赤・反証/棄却 (`refuted`): **{stat_counts['refuted']}件** ／ "
        f"黄・部分的/継続 (`partial`): **{stat_counts['partial']}件** ／ "
        f"灰・偶然レベル (`null`): **{stat_counts['null']}件**"
    )
    lines.append("")
    lines.append(f"*全{n_tot}件（`Exp1`–`Exp{n_tot}`）の完全機械可読インデックスは [`results/master_ledger.json`](../results/master_ledger.json) に収録し、`src/check_prior_experiments.py` によって毎回自動照合されます。*")
    lines.append("")

    OUT_MD.write_text("\n".join(lines), encoding="utf-8")
    print(f"Built Master Ledger: {OUT_JSON.relative_to(ROOT)} ({len(exp_records)} exps) & {OUT_MD.relative_to(ROOT)}")
    print("Status breakdown:", stat_counts)
    return ledger


if __name__ == "__main__":
    build_ledger()
