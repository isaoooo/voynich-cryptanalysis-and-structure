#!/usr/bin/env python3
"""
Builds the Complete Theme-Indexed Master Ledger across ALL 541 Experiments (Exp1-Exp541):
  1. `results/master_ledger_exp1_541.json` — Structured ledger + full 541-experiment index
     containing Unsolved Decipherment Walls, Curated Established Facts, Falsified Hypotheses,
     Open Questions, and every experiment's metadata, theme tags, and FDR coverage.
  2. `docs/MASTER_LEDGER_JA.md` — Plain-Japanese Master Reference putting the Core Unsolved
     Decipherment Walls at the very top, followed by Theme A-F (Established vs Falsified vs Open).
"""
import ast
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT_JSON = ROOT / "results" / "master_ledger_exp1_541.json"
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
        "exps": ["Exp134", "Exp138", "Exp142", "Exp145", "Exp482", "Exp483", "Exp484"],
        "summary_ja": "【注意・否定済み】アブジャド・ラテン語QAP対応の一見した有意性（Exp480）は二重中心化と別の言語負対照（イタリア語z=+3.40）および文字MI=0（p=0.264）で「錯覚」と判明済み（Exp482-484）。また分布統計だけで平文や意味の有無を主張するのも不可能（Exp145 LOCO AUROC=0.464）。",
    },

    # --- Theme B: Line Structure (-m, line wrap, w0, slots) ---
    {
        "id": "B_EST_01",
        "theme": "B_Line_Structure",
        "status": "ESTABLISHED",
        "keywords": ["line wrap", "reset", "mi", "zero-eva", "dinov2", "autonomous", "1-line", "card", "template", "5-slot"],
        "exps": ["Exp13", "Exp35", "Exp39", "Exp42", "Exp48", "Exp108", "Exp129", "Exp135", "Exp137", "Exp139", "Exp525", "Exp529", "Exp530"],
        "summary_ja": "段落途中の改行を跨ぐと直前語の語尾→次行頭の相互情報量（MI=+0.186b）が約0%（-0.1%）へ完全リセットされる。これはEVA文字転写だけでなく生の白黒ピクセル画像（Zero-EVA DINOv2）でも再現済み。物理的な1行が自律したレコード単位であり、16個の1行テンプレートが未知ページの半数を覆う（Exp525）。",
    },
    {
        "id": "B_EST_02",
        "theme": "B_Line_Structure",
        "status": "ESTABLISHED",
        "keywords": ["-m", "m", "-am", "line-final", "wlast", "ending", "margin", "short line", "continuing", "closing", "-edy", "-in", "-y", "g"],
        "exps": ["Exp30", "Exp48", "Exp65", "Exp71", "Exp121", "Exp469", "Exp470", "Exp541"],
        "summary_ja": "【-m の全事実の統合】①行の途中では約1%台だが、行の最終語（L-1）で不連続に急増する（17.0%, Exp30B）。②段落最終の短い行（3〜5語）でも直前語0.68%→最終語8.84%へ跳ねる（Exp48A）。③ただしスキャン画像測定で「物理的な右端余白の狭さ・文字詰め」は完全無関係と証明済み（p=0.898, 余白>=35%でも13.1%出現, Exp65A）。④行内部の-m/-gの直後で位置リセットは起きない（p=0.957, Exp121B）。⑤L-1の一発語から-m/-gを剥がすと66.0%が本文の既知語根に戻る（Exp470）。⑥【最新Exp541】次の行へ続く本文行末（20.4%）と段落終わりの最終語（8.7%）を直接比べると段落終わりで2.4倍激減し、代わりに-edy(1.86x)・-in(1.71x)・-yが増える＝-mは物理余白でも段落末でもなく「次の行へ続く行末（継続行末）」に強く偏る記号。",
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
        "keywords": ["line 0", "p0", "header", "gallows", "p/f", "pf", "fch", "pch", "pa", "tsh", "ted", "to", "qo", "word 0", "drop-cap", "preview", "balneo", "q20", "herbal_b", "other_prose", "vertical"],
        "exps": ["Exp22", "Exp350", "Exp352", "Exp444", "Exp447", "Exp532", "Exp533", "Exp535", "Exp536", "Exp537", "Exp538", "Exp539", "Exp540"],
        "summary_ja": "【1行目・段落構造の全貌】①段落の縦軸と1行内の横語順は互いに直交（独立, r=-0.111, Exp533 / ラテン語Macerでも+0.012, Exp538）。②Currier B系全体（Balneo↔Q20 r=+0.551, 他散文ゼロショット +0.584, Herbal-B +0.339）で縦の語根位置が共通するが、1行目（Line 0）を除くと2行目以降は完全に均一・無勾配へ崩壊する（r=+0.052 NULL, Exp536）。③【重要！】Word 0（最初の1語）だけを消しても相関（r=+0.514, p=0.0007）と2語目以降のp/f装飾文字（17.3倍）・Top-6見出し語根（8.2倍）がそのまま残る＝『最初の1語だけの飾り文字』ではなく1行まるごと見出し専用モード（Exp540）。④その1行目は同じページの他段落より「自分の段落の本文」を予告し（p=3.7e-8; Q20 p=1.1e-8）、見出し枠6語（本文再登場13.1%）と主題予告62語（再登場57.3%）が混在する（Exp539）。⑤注意：Herbal-Aにはこの共通縦構造がなく（r=+0.033〜+0.211 NULL, Exp535/537/539）、Herbal-AではP0_w0のp/f剥がしで35.4%〜44.7%が既知語幹に戻り（Exp22/447）、左余白w0の周期ループ（o->qo->ch->o, Exp458/464）が目立つ。",
    },
    {
        "id": "C_FAL_01",
        "theme": "C_Paragraph_Structure",
        "status": "FALSIFIED",
        "keywords": ["line 0", "boilerplate", "drop-cap", "q20 recipe steps", "vertical gradient inside body", "fatigue"],
        "exps": ["Exp30", "Exp52", "Exp158", "Exp350", "Exp465", "Exp527", "Exp536", "Exp540"],
        "summary_ja": "【否定済み】①ページ上から下への語彙変化が書記の疲労・筆跡劣化だという説（Exp52/465: 疑問符や順守率は上下で不変; Exp30でLine1除外後は弱化）、②Currier B段落が「手順1→2→3」と本文内部まで連続変化しているという説（Exp536: 1行目除去でr=+0.052完全消滅）、③1行目の特徴が最初の1語だけの装飾（ドロップキャップ）に過ぎないという説（Exp540: Words 1..endでも17.3xで反証）、④Q20の段落内で特定材料がそのまま反復されるという前提（Exp350/352: 表面語反復はわずかでラテン料理書Apiciusより遥かに小さい; 純68語根ならLine0→Body予告が出るのがExp539の発見）。",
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
        "exps": ["Exp56", "Exp101", "Exp116", "Exp170", "Exp174", "Exp276", "Exp305", "Exp306", "Exp310", "Exp326", "Exp327", "Exp330", "Exp336", "Exp339", "Exp342", "Exp421", "Exp424", "Exp446", "Exp451", "Exp517"],
        "summary_ja": "①ラベル（@L*）は文法上遅い位置の名詞的役割（R3+R4等）へ偏り、68純語根とも64〜69%重なるが段落冒頭P0とは無縁（Exp67/305/517）。②薬学の容器（Lc）はレシピ（Q20）に0%しか出ず、植物部品（Lf）は39.3%出る（Exp306/424）。③黄道帯ニンフラベル（Lz）では12ヶ月の季節循環と夏至/冬至の V:a <-> V:e 反転（OR=14.71）が同フレーム最小対で成立（Exp327/336/339/485）。④Herbal-Aでは左端最初の語w0の接尾辞S:olが低緑葉率と負相関（r/d=-1.02, Exp446/451）。⑤ロゼッタ地図は9円環網の空間構造を反映（Exp170/174）。",
    },
    {
        "id": "F_FAL_01",
        "theme": "F_Illustrations_and_Anchors",
        "status": "FALSIFIED",
        "keywords": ["botanical visual", "pigment", "organ count", "zodiac 30-day", "plant id", "p0 visual", "16d visual", "herbal_a visual"],
        "exps": ["Exp58", "Exp59", "Exp68", "Exp69", "Exp103", "Exp104", "Exp111", "Exp112", "Exp132", "Exp138", "Exp205", "Exp279", "Exp302", "Exp331", "Exp345", "Exp346", "Exp426", "Exp428", "Exp474", "Exp487", "Exp505", "Exp528"],
        "summary_ja": "【否定済み・要注意】①全ページ・白黒葉形・DINOv2全体画像での遠隔ページ間視覚-語彙相関（Mantel p=0.084..0.778）、②植物器官数とテキスト（0/240, Exp111）・図要素数と語数（0/5, Exp487）、③Scribe-1 顔料パレット（0/50 FDR, Exp138A）・Balneo水色（0/50 FDR, Exp302）、④提案された12種の具体的な植物同定（Exp279 NULL）、⑤黄道30日の日別スロット対応や隣接ニンフ同語根（Exp112/345）、⑥Herbal-A P0純68語根・純Block Bと16D植物視覚のMantel相関（Exp505/528: 0/80 FDR NULL）。（注：局所根系/葉クロップや単語w0 S:olのような特定局所信号のみ生き残り、一般的な「挿絵＝その植物の具体的辞書説明」は成り立っていない）",
    },
]

OPEN_QUESTIONS = [
    {
        "id": "Q1_Exact_Line0_Header_Content_vs_Gallery",
        "title_ja": "疑問1：Line 0（1行目見出しモード）に含まれる p/f 付き単語は、装飾を外すと本文の普通単語に一致するのか？",
        "why_new_ja": "Exp22とExp447は段落最初の1語（Word 0）だけ・主にHerbal-Aで調べたが、Exp540でCurrier B系ではLine 0の「2語目以降（Words 1..end）」にもp/f（17.3倍）とTop-6見出し語根（8.2倍）が満遍なく広がっていると判明した。2語目以降のp/f単語の正体は未検証。",
    },
    {
        "id": "Q2_Continuing_LineEnd_m_vs_Length",
        "title_ja": "疑問2：-m/-am は「行の語数（長い行）」のせいで増えるのか、「まだ次の行へ続く（非段落末）」こと自体が原因か？",
        "why_new_ja": "Exp30B・Exp48A・Exp65A・Exp541をすべて踏まえた厳密統制として、「同じ短い語数・中程度の語数の行」どうしで『継続行末』と『段落末』を比較した検定がまだない。これを行えば -m の機能定義が完全確定する。",
    },
    {
        "id": "Q3_Top6_Framing_Roots_Typology",
        "title_ja": "疑問3：Line 0 見出し専用6大語根（fch/pch/pa/tsh/ted/to）と左頭15ブロックは、各段落の「ジャンル・対象」を分類しているのか？",
        "why_new_ja": "Exp539はこれら6語根が本文に13.1%しか出ない「枠組み語」だと示したが、これらの種類によってその段落の長さ・本文語彙・星印の色/種類などが実際に分かれるかは未検証（W4に直結）。",
    },
    {
        "id": "Q4_Within_Folio_Card_Diversity_5_705_Bits",
        "title_ja": "疑問4：同一ページ内に残る5.705ビット/語の正体（1行カード同士が何を伝え分けており、どう68純語根が組み合わさるか）",
        "why_new_ja": "W1/W2の本丸。同じページ・同じセクション内で1行カード間や段落間で何が入れ替わっているのか（Exp531/534の類義語vsトピック対比の一般化）が未解明。",
    },
]


def _classify_themes(text: str) -> list[str]:
    low = text.lower()
    themes = []
    rules = [
        ("A_Cipher_and_Language", ["naibbe", "cipher", "abjad", "cappelli", "latin", "italian", "syllab", "macer", "apicius", "celsus", "bencao", "shennong", "nomenclator", "notation", "typology", "currier", "qap", "decipher", "crib", "dag", "97", "homonym"]),
        ("B_Line_Structure", ["line", "wrap", "reset", "domino", "5-slot", "slot", "wlast", "w0", "margin", " -m", "s:m", "ending", "cutout", "priming", "cache", "template", "card", "subclause", "microsyntax"]),
        ("C_Paragraph_Structure", ["paragraph", "p0", "line 0", "header", "vertical", "opening", "closing", "gallows", "p/f", "quire20", "q20", "flow", "progression", "drop-cap"]),
        ("D_Word_Anatomy", ["stem", "root", "prefix", "suffix", "circumfix", "allomorph", "peel", "pure68", "pure 68", "skeleton", "vowel", "minimal", "block a", "block b", "left-head", "right-core", "substitution", "569"]),
        ("E_Codicology_and_Materiality", ["scribe", "davis", "singulion", "bifolio", "parchment", "ink", "dinov2", "mirror-offset", "ghost", "rebinding", "eyeskip", "dittography", "fatigue", "transcriber", "zl", "uncertainty"]),
        ("F_Illustrations_and_Anchors", ["herbal", "pharma", "balneo", "zodiac", "rosette", "fros", "f57v", "f66r", "f116v", "visual", "pigment", "mantel", "organ", "label", "@l", "lf", "lc", "lz", "nymph", "solstice"]),
    ]
    for tid, kws in rules:
        if any(k in low for k in kws):
            themes.append(tid)
    if not themes:
        themes.append("A_Cipher_and_Language")
    return themes


def _extract_fig_map() -> dict[int, int]:
    gen_path = ROOT / "src" / "generate_figures.py"
    txt = gen_path.read_text(encoding="utf-8", errors="ignore")
    fig_map: dict[int, int] = {}
    for m in re.finditer(r"fig(\d+)_exp(\d+)_(\d+)_", txt):
        fnum = int(m.group(1))
        a, b = int(m.group(2)), int(m.group(3))
        if a <= b and (b - a) <= 10:
            for e in range(a, b + 1):
                fig_map.setdefault(e, fnum)
    return fig_map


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
    exp_records = []
    for n in range(1, 542):
        sp = sorted(ROOT.glob(f"src/exp{n}_*.py"))[0]
        jp = sorted(ROOT.glob(f"results/exp{n}_*.json"))[0]
        src_txt = sp.read_text(encoding="utf-8", errors="ignore")
        try:
            mod = ast.parse(src_txt)
            doc = ast.get_docstring(mod) or ""
        except Exception:
            doc = ""
        doc_lines = [ln.strip() for ln in doc.splitlines() if ln.strip()]
        headline = " ".join(doc_lines[:2]) if doc_lines else sp.stem
        jdata = json.loads(jp.read_text(encoding="utf-8"))
        json_title = ""
        if isinstance(jdata, dict):
            json_title = str(jdata.get("title") or jdata.get("experiment") or "")
        combined_text = f"{sp.stem} {json_title} {' '.join(doc_lines[:4])}"
        themes = _classify_themes(combined_text)
        fdr_entries = fdr_by_exp.get(n, [])
        exp_records.append({
            "exp_num": n,
            "exp_id": f"Exp{n}",
            "script": str(sp.relative_to(ROOT)),
            "result_json": str(jp.relative_to(ROOT)),
            "figure": f"Fig. {fig_map[n]}" if n in fig_map else None,
            "themes": themes,
            "headline": headline[:240],
            "json_title": json_title[:160],
            "fdr_tests": fdr_entries,
        })

    ledger = {
        "version": "15.46.0",
        "n_experiments_indexed": len(exp_records),
        "historical_plaintext_words_claimed": 0,
        "unsolved_decipherment_walls": UNSOLVED_DECIPHERMENT_WALLS,
        "curated_claims": CURATED_CLAIMS,
        "open_questions": OPEN_QUESTIONS,
        "experiments": exp_records,
    }
    OUT_JSON.write_text(json.dumps(ledger, indent=2, ensure_ascii=False), encoding="utf-8")

    # Build Plain-Japanese Markdown Master Ledger
    lines = [
        "# ヴォイニッチ手稿 全541実験・確定済み／否定済みマスター台帳（`Exp1`–`Exp541`）",
        "",
        f"> **作成目的**：実験数が **{len(exp_records)}件** を超えた現在、「過去のどの実験で何が確定し、何が否定されたか」を毎回の提案・解釈の前に自動照合し、重複・見落とし・過去実験との矛盾をゼロにするための公式マスター台帳です。",
        "> **自動照合ツール**：新実験を提案・設計する際は必ず [`src/check_prior_experiments.py`](../src/check_prior_experiments.py) を実行して本書および全541件と突き合わせます。",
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
    lines.append("## 4. 全541実験テーマ別カバー集計（自動検証用）")
    lines.append("")
    theme_counts: dict[str, list[int]] = {tk: [] for tk, _ in theme_titles}
    for rec in exp_records:
        for th in rec["themes"]:
            theme_counts.setdefault(th, []).append(rec["exp_num"])
    lines.append("| テーマ | 含まれる実験数 | 代表的な実験番号（最初〜最新） |")
    lines.append("| :--- | :---: | :--- |")
    for tkey, ttitle in theme_titles:
        nums = sorted(theme_counts.get(tkey, []))
        sample = f"Exp{nums[0]} .. Exp{nums[-1]}" if nums else "-"
        lines.append(f"| {ttitle} | {len(nums)} | {sample} |")
    lines.append("")
    lines.append(f"*全{len(exp_records)}件（`Exp1`–`Exp{len(exp_records)}`）の完全機械可読インデックスは [`results/master_ledger_exp1_541.json`](../results/master_ledger_exp1_541.json) に収録し、`src/check_prior_experiments.py` によって毎回自動照合されます。*")
    lines.append("")

    OUT_MD.write_text("\n".join(lines), encoding="utf-8")
    print(f"Built Master Ledger: {OUT_JSON.relative_to(ROOT)} ({len(exp_records)} exps) & {OUT_MD.relative_to(ROOT)}")
    return ledger


if __name__ == "__main__":
    build_ledger()
