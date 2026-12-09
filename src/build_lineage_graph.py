#!/usr/bin/env python3
"""
Builds the Directed Acyclic Lineage Graph (DAG) across ALL 541 Experiments (`Exp1`-`Exp541`):
  1. `results/experiment_lineage_graph.json` — Machine-readable DAG for AI & `check_prior_experiments.py`
  2. `docs/experiment_lineage.html` — Single-file interactive human viewer (vis-network CDN)
     with 6-theme filter, status filter (Active-only vs Include Refuted/Null), search,
     and right-hand detail panel (title, 1-line conclusion, parents, children, edge types).

Graph rules:
  - Strict DAG (every edge u -> v satisfies u < v; verified acyclic via Kahn topological sort).
  - Node statuses (colors):
      * supported (green #16a34a): Supported / Active
      * refuted   (red   #dc2626): Refuted / Falsified
      * partial   (amber #d97706): Partial / Open / Narrowed
      * null      (gray  #64748b): Null / Inconclusive
  - Edge types:
      * derived_from (solid gray-slate): Derivation / Follow-up
      * refutes      (red dashed):       Direct refutation of a hypothesis
      * narrows      (red dashed):       Confounds / narrows scope while parent core survives
      * synthesizes  (thick blue):       Multi-experiment synthesis / integration
"""
import ast
import json
import re
from collections import defaultdict, deque
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LEDGER_PATH = ROOT / "results" / "master_ledger.json"
EXP_MD_PATH = ROOT / "docs" / "EXPERIMENTS.md"
OUT_JSON = ROOT / "results" / "experiment_lineage_graph.json"
OUT_HTML = ROOT / "docs" / "experiment_lineage.html"

THEME_LABELS_JA = {
    "A_Cipher_and_Language": "テーマA：暗号・言語の正体",
    "B_Line_Structure": "テーマB：1行の仕組み",
    "C_Paragraph_Structure": "テーマC：段落の仕組み",
    "D_Word_Anatomy": "テーマD：単語の解体図",
    "E_Codicology_and_Materiality": "テーマE：書記・物理特徴",
    "F_Illustrations_and_Anchors": "テーマF：挿絵・ラベル・アンカー",
}

# Explicit high-precision curated edges (u, v, relation, note)
# Guarantees multi-parent syntheses (blue thick) and refutes/narrows (red dashed) are exact.
CURATED_EDGES: list[tuple[int, int, str, str]] = [
    # -m & Line-End lineage (explicitly requested multi-parent synthesis)
    (30, 48, "derived_from", "Tests L-1 -m step on short paragraph-final lines"),
    (30, 65, "narrows", "Rules out physical right-margin crowding while keeping L-1 -m step"),
    (48, 65, "narrows", "Confirms short-line -m is independent of physical parchment slack"),
    (65, 71, "derived_from", "Double dissociation: -m grammar vs paleographic doubt"),
    (30, 121, "narrows", "Refutes interior post-m/-g clause reset (121B null p=0.957)"),
    (30, 470, "derived_from", "Unmasks -m/-g wLast hapaxes (66% collapse to body stems)"),
    (30, 541, "synthesizes", "Integrates L-1 -m step into para-final vs body line-final test"),
    (48, 541, "synthesizes", "Integrates short closing-line -m (8.84%) vs continuing line-end (20.4%)"),
    (65, 541, "synthesizes", "Integrates physical margin-slack null into continuing line-end interpretation"),
    (470, 541, "synthesizes", "Integrates wLast -m unmasking with paragraph-final -m drop"),
    (541, 542, "synthesizes", "Removes line-length confound via exact 3..14-word MH stratification (OR=1.78, p=0.0031)"),
    (65, 542, "synthesizes", "Combines physical margin-slack null with exact word-count control for -m"),
    (48, 542, "synthesizes", "Reconciles short-line -m rate with length-matched continuing vs para-final contrast"),
    (540, 543, "narrows", "Tests whether Line-0 Words 1..end p/f tokens are cosmetic wrappers over own-body words (REFUTED, p=0.209)"),
    (539, 543, "narrows", "Separates non-p/f own-body topic preview from distinct Line-0 p/f header lexicon"),
    (447, 543, "derived_from", "Extends Word-0 p/f gallows stripping to Currier-B Line-0 Words 1..end"),
    (539, 544, "derived_from", "Tests whether Line-0 Top-6 framing roots classify paragraph body root profiles"),
    (540, 544, "derived_from", "Uses Words 1..end Top-6 framing roots instead of Word-0 drop-cap"),
    (320, 544, "derived_from", "Retains Exp320 Word-0 gallows null as internal negative control (blind p=0.407)"),
    (539, 545, "derived_from", "Isolates non-p/f Line-0 tokens as 100% driver of own-body preview (p=3.85e-7)"),
    (543, 545, "synthesizes", "Confirms p/f-only Line-0 tokens are null for own-body preview (p=0.596)"),
    (517, 545, "derived_from", "Tests whether high-preview roots enrich Pharma Lf diagram labels (null p=0.117)"),
    (542, 546, "derived_from", "Tests length-matched -m vs non-m interior root anatomy (p=0.008) & next-line w0 prefix (p=0.004)"),
    (13, 546, "narrows", "Shows next-line w0 prefix shifts after -m (p=0.004) despite char-level wrap domino reset"),
    (514, 547, "derived_from", "Tests within-folio paragraph-switching dispersion across pure-68 roots (blind Odd->Even null p=0.833)"),
    (524, 547, "derived_from", "Confirms smooth continuum: 40/56 roots switch mildly with no fixed topic-only hierarchy"),
    (546, 548, "derived_from", "Isolates next-line shift as sharp 2.5x avoidance of [-m] -> [newline] -> [qo-] (p=2.3e-5)"),
    (464, 548, "derived_from", "Tests whether -m interacts with left-margin clockwise flowchart (p=0.117 null)"),
    (543, 549, "derived_from", "Dissects Line-0 distinct p/f header lexicon: p earlier than f (p=5e-5), Balneo<->Q20 cos=0.862, MI p=0.002"),
    (545, 549, "derived_from", "Maps standardized p/f header lexicon separated from non-p/f topic preview"),
    (547, 550, "synthesizes", "550-exp milestone: all 4 channels (68 roots, 29 modifiers, bigrams, raw) distinguish same-folio paragraphs"),
    (511, 550, "synthesizes", "Shows 15 Left-Head + 14 Right-Core modifiers match 68 roots in paragraph differentiation (p=2.1e-6)"),
    (548, 551, "derived_from", "Confirms [-m]->[newline]->[qo-] avoidance in 4/4 sections & Odd/Even with 5-ending ladder (r=+0.90)"),
    (549, 552, "derived_from", "Reveals 2.2x higher Line-0 f-share in Herbal_B (p=3.1e-7) while P_ONLY vs F_ONLY body is null (p=0.525)"),
    (550, 553, "derived_from", "Proves 68 roots & 29 modifiers are largely non-redundant (r=+0.144) and combine to 32.05% Top-1 retrieval"),
    (551, 554, "narrows", "Shows -m forward effect is localized to next w0 qo-, NOT whole 1-line template switching (p=0.058/0.679)"),
    (552, 555, "derived_from", "2x2 Davis Scribe x Genre control proves Herbal-B f-header surge is 100% genre-driven across S2 & S3"),
    (31, 555, "synthesizes", "Applies Exp31 same-section Scribe 2 vs Scribe 3 framework to Line-0 p/f headers"),
    (553, 556, "derived_from", "4-layer ablation reveals Outer Affixes ALONE win #1 (32.69%, p=8.6e-17); Body 3-layer stack hits 33.55%"),
    (556, 557, "derived_from", "Isolates #1 channel to Suffixes ONLY (32.69%) & discovers first blind O->E switching rank (r=+0.651, p=0.001)"),
    (555, 558, "derived_from", "Maps Herbal-B genre f-header vocabulary (54.2% exclusive + 44.1% shared Currier-B)"),
    (557, 559, "synthesizes", "External probe: contrasts MS408 Affix>Stem (1.33x) vs Latin Macer (0.46x)/Apicius (0.25x) & shows -edy=0% on @Lf/@Lc"),
    (538, 559, "synthesizes", "Reuses authentic Macer/Apicius Latin chapters for external affix-vs-stem paragraph showdown"),
    (557, 560, "derived_from", "560-exp milestone: folio-centered 15-pair suffix trade-off matrix replicates O->E (r=+0.589), -edy vs -ey negative in Q20 & Balneo"),
    (557, 561, "derived_from", "Shows Line-0 non-p/f suffixes preview own-body suffix register (p=5.98e-7) while p/f stems are null (p=0.299)"),
    (539, 561, "synthesizes", "Extends Line-0 own-body preview from pure-68 roots to body outer suffix registers"),
    (559, 562, "derived_from", "External probe: MS408 -edy/-ey vs -or/-ol (-0.205) mirrors Apicius Verb/Noun (-0.646), while Balneo/Herbal-B visuals are null"),
    # Line-wrap reset & Zero-EVA lineage
    (13, 17, "derived_from", "Cross-line d=1 priming alongside line-wrap reset"),
    (13, 129, "derived_from", "Reproduces line-wrap reset on raw Zero-EVA DINOv2 pixels"),
    (129, 135, "derived_from", "Strictly binarized height-normalized Zero-EVA pixel grammar"),
    (135, 139, "synthesizes", "Strictly inductive Odd-only Zero-EVA replication"),
    (13, 139, "synthesizes", "Confirms line-wrap reset independently of EVA transcription"),
    # Scribe DINOv2 / Ghost Codex / Padding / Abjad QAP refutations & narrowings
    (124, 129, "narrows", "Text-band-only DINOv2 drops 5-scribe LOQO to null (layout confound)"),
    (151, 156, "narrows", "Fixes padding dilution in HierLineVAE"),
    (140, 147, "refutes", "Real 9-language benchmark refutes natural agglutinative match"),
    (150, 157, "narrows", "Replaces synthetic notation probes with 100% real ABC/SMILES"),
    (157, 162, "synthesizes", "Unified 128/240 real notation vs natural language map"),
    (189, 192, "narrows", "Degree-preserving PMI check on Herbal-A vs Latin"),
    (190, 191, "narrows", "High-pass filter refutes f56v<->f87r while retaining f58v<->f65r"),
    (201, 203, "refutes", "Deep audit refutes Zodiac Latin-month monoalphabetic phonetic crib"),
    (241, 242, "narrows", "Zero-leakage Odd->Even holdout narrows exploratory Q20 avalanche"),
    (104, 132, "refutes", "Grayscale DINOv2 refutes botanical twin lexical sharing (p=0.084)"),
    (58, 68, "narrows", "Whole-leaf DINOv2 null; localized root/foliage crops modest"),
    (68, 69, "narrows", "100% grayscale hue-stripped control on botanical crops"),
    (318, 320, "narrows", "Q20 3 archetypes differ in length, but initial gallows is null (p=0.616)"),
    (328, 331, "narrows", "Herbal-A t-root markers fail blind transfer to Pharma & Herbal-B"),
    (365, 368, "narrows", "Line-medial-only confound control on 7-section solstice polarity"),
    (423, 425, "narrows", "Frequency-matched control on 3-section triangle words"),
    (443, 446, "narrows", "Confound control & Odd->Even replication on w0 S:ol vs green foliage"),
    (446, 451, "derived_from", "Anatomical & lexical dissection of w0 S:ol vs green foliage"),
    (451, 468, "derived_from", "Prefix-by-prefix invariance of w0 S:ol visual anchor (d=-1.02)"),
    (480, 482, "refutes", "Double-centered zero-diagonal torture test refutes Exp480 QAP (z=+0.91)"),
    (480, 483, "refutes", "Old Italian NegCtrl z=+3.40 refutes Exp480 Latin specificity"),
    (480, 484, "refutes", "Character-level 1:1 MI null (p=0.264) refutes Exp480 mapping"),
    # Cipher elimination synthesis
    (401, 412, "synthesizes", "Cappelli 1:1 falsification integrated into 410-exp scorecard"),
    (405, 412, "synthesizes", "Ligature shorthand falsification integrated"),
    (406, 412, "synthesizes", "Abjad falsification integrated"),
    (407, 412, "synthesizes", "Transposition/anagram falsification integrated"),
    (408, 412, "synthesizes", "Bijective 1:1 MCMC falsification integrated"),
    (410, 412, "synthesizes", "Polyalphabetic Alberti falsification integrated"),
    (411, 412, "synthesizes", "Homophonic 15c cipher falsification integrated"),
    # 500-exp milestone & 97-block / 68-root / 1-line card / Line-0 architecture
    (494, 500, "synthesizes", "Word-internal strict DAG into 10 mandatory constraints"),
    (496, 500, "synthesizes", "4-gate mechanism showdown into 500-exp milestone"),
    (497, 500, "synthesizes", "Shennong Pinyin 1-line benchmark into 500-exp milestone"),
    (494, 501, "derived_from", "Automatic 2-block segmentation at backward DAG seams"),
    (498, 501, "derived_from", "Uses 20% DAG violation seam anatomy for segmentation"),
    (501, 502, "derived_from", "Recursive DAG-seam splitting yields atomic block vocabulary"),
    (502, 509, "synthesizes", "Classifies 97 core atomic blocks (68 roots + 15 left + 14 right)"),
    (509, 510, "derived_from", "Domain map of 68 standalone roots"),
    (509, 511, "derived_from", "Line-position shift atlas of 15 left-head blocks"),
    (509, 513, "derived_from", "Line-position shift atlas of 14 right-core blocks"),
    (510, 514, "derived_from", "Function-word vs content audit of 22 universal roots"),
    (509, 515, "derived_from", "Wrapper-stripped pure 68-root inline order"),
    (515, 516, "derived_from", "3-zone line partition of pure 68 roots"),
    (515, 517, "derived_from", "Pure 68 roots vs physical diagram labels"),
    (515, 518, "derived_from", "Pure 68-root inline grammar vs Latin/Italian/Chinese"),
    (518, 519, "derived_from", "Blind QAP of top-25 pure roots vs Macer/Apicius"),
    (519, 523, "narrows", "Macer<->Apicius exact role agreement null (p=0.362)"),
    (509, 520, "synthesizes", "3-layer atomic grammar vs Latin morphology wall"),
    (518, 520, "synthesizes", "Integrates 1-line Latin match into 520-exp scorecard"),
    (519, 520, "synthesizes", "Integrates blind QAP match into 520-exp scorecard"),
    (520, 521, "derived_from", "3 Latin compression mechanisms showdown"),
    (520, 522, "derived_from", "Cross-section context stability refutes random homonymy"),
    (521, 526, "synthesizes", "6-system 3-gate notation showdown (C3 97-code wins)"),
    (522, 526, "synthesizes", "Integrates context stability into 3-gate showdown"),
    (525, 527, "derived_from", "1-line templates by section & P0 vs body"),
    (525, 529, "synthesizes", "Independent 1-line card C3 Latin closure test"),
    (526, 529, "synthesizes", "Closes line-wrap reset gap via 1-line card format"),
    (529, 530, "derived_from", "1-line card similarity & adjacent chaining"),
    (530, 531, "derived_from", "1-slot substitution minimal-pair extractor"),
    (531, 534, "derived_from", "Top-15 substitutions: 9 topic contrasts vs 5 synonyms"),
    (530, 532, "derived_from", "Q20 starred paragraph vertical progression"),
    (532, 533, "derived_from", "Vertical vs horizontal orthogonality (r=-0.111)"),
    (532, 535, "derived_from", "Cross-section Balneo<->Q20 shared vertical grammar (r=+0.551)"),
    (535, 536, "narrows", "Line-0 removal drops Balneo<->Q20 r=+0.551->+0.052 (2-stage rule)"),
    (536, 537, "derived_from", "Zero-shot transfer to Unseen Other Prose (+0.584) & Herbal-B (+0.339)"),
    (532, 538, "synthesizes", "165-fig milestone 2D benchmark vs Latin Macer (76 chapters)"),
    (536, 538, "synthesizes", "Contrasts Macer full-chapter gradient vs MS 408 Line-0 focus"),
    (536, 539, "derived_from", "Tests whether Line 0 previews its own paragraph body (+0.037, p=3.7e-8)"),
    (537, 539, "derived_from", "Tests own-body preview across all Currier-B/Other sections"),
    (536, 540, "derived_from", "Word-0 removal control proves full-line Header Mode (17.3x p/f)"),
    (539, 540, "derived_from", "Dissects slot locations of Top-6 framing roots across Line 0"),
    (560, 563, "derived_from", "Same-stem minimal-pair anatomy of -edy vs -ey (20/24 later, +8.5pp next qo-)"),
    (560, 564, "derived_from", "Within-folio dissection of EDY_HIGH vs IN_HIGH paragraphs (pure-68 root r=+0.443)"),
    (562, 565, "derived_from", "Torture-tested 6!=720 bijection of 6 suffixes to Latin inflection classes"),
    (482, 565, "synthesizes", "Applies double-centered zero-diagonal + NegCtrl safeguard (Vitruvius matches Apicius)"),
    (564, 566, "narrows", "Strict suffix-disjoint control keeps qo- surge (p=8.5e-4) but narrows root O->E to null (p=0.188)"),
    (563, 567, "derived_from", "Left-context self-chains (23/24 prev -edy/+9.7pp, prev -ey/-12.7pp) & section breakdown"),
    (565, 568, "refutes", "Shuffled Italian NegCtrl (r=+0.678, rank 2/720) refutes Exp565 6!=720 bijection as frequency mirage"),
    (388, 568, "derived_from", "Dialect-controlled physical diagram label anchor (-edy collapse OR=0.165, within-Balneo -y OR=4.30)"),
    (567, 569, "derived_from", "-edy/-ey self-chains cross mid-paragraph line wraps (OR=2.49, p=1.6e-20) via paragraph register"),
    (568, 570, "derived_from", "570-Exp Milestone: 38 shared Balneo stems flip -edy->-y on @Ln labels (OR=3.52, p=0.002); same-folio null"),
    (568, 571, "derived_from", "Zodiac Pre-Solstice 0% -edy vs Post 12.6% (OR=3.71) & Pharma @Lf -y vs -ol/-or Q20 pos split (p=2e-9)"),
    (485, 571, "synthesizes", "Extends Zodiac solstice anchor from V:a/V:e vowels to 6-suffix register"),
    (569, 572, "derived_from", "Decomposes -edy/-ey register into Folio + Line-0 + Top->Bottom page drift (OOS R^2 0.139->0.271)"),
    (571, 573, "derived_from", "14/14 unanimous same-stem X+y > X+ol/or (bare stem null p=0.705) proves pure suffix operator"),
    (571, 574, "derived_from", "Zodiac Post-Solstice -edy confirmed in 5/6 vs 0/6 folios AND circular rings (OR=2.80, p=0.0066)"),
    (336, 574, "synthesizes", "Contrasts Zodiac ring -edy surge (p=0.0066) vs Exp336 ring V:a/V:e null (p=0.282)"),
    (572, 575, "derived_from", "Sawtooth Top->Bot -edy->-ey drift in Q20 (-0.320) & Balneo (-0.242), Verso-concentrated & resets Recto->Verso"),
    (573, 576, "synthesizes", "Complete 6-suffix same-stem minimal-pair grammar table (9/10 transitive, Odd->Even Pos r=+0.830, qo r=+0.818)"),
    (563, 576, "synthesizes", "Integrates -edy/-ey minimal pairs into unified 6-suffix table"),
    (574, 577, "derived_from", "Single-Scribe-4 Zodiac 12-month -edy progression (Labels r=+0.871, p=2.2e-4; f72 foldout p=0.047; qo-/-in flat)"),
    (575, 578, "derived_from", "Both Q20 Verso (-0.460) & Balneo Verso (-0.439) show sawtooth drift + facing-opening reset (p=0.036)"),
    (576, 579, "derived_from", "-in is an isolated closed-class function-word family (cos 0.002 vs 0.662, 91.7% in 5 stems, next qo- 2.3%)"),
    (577, 580, "synthesizes", "580-Exp Milestone: -y mirrors -edy drop (r=-0.817); Sharp Solstice Step wins Pooled LOO (R^2=+0.571, delta AICc=-4.4)"),
    (579, 581, "derived_from", "Closed-class -in top-5 split sharply (saiin 52% init, daiin 27%, aiin 0% & 8.1x post-or/ol; O->E r=+1.000)"),
    (578, 582, "derived_from", "Verso sawtooth is a 4-feature shift (+ey, -edy, -word_len, -qo) shared across Q20 & Balneo (r=+0.706)"),
    (580, 583, "synthesizes", "180-Fig Milestone: Dual Zodiac Solstice anchors (V:e + -edy) lock r=+0.888, LOFO 11/12 (91.7%, d~+2.8 vs Latin)"),
    (485, 583, "synthesizes", "Integrates V:a/V:e Zodiac solstice anchor with -y/-edy step into dual-anchor model"),
    (581, 584, "derived_from", "[P+aiin] matches daiin position & right context (cos=0.945) while differing on left trigger (p=0.002)"),
    (582, 585, "derived_from", "Verso sawtooth survives 7/7 controls including strictly interior paragraphs (r=-0.274, p=0.0054)"),
    (583, 586, "narrows", "Honest Null on 17 unseen Astro/Cosmo/f57v folios (r=+0.096, p=0.713) proves V:e x -edy lock is Zodiac-specific"),
    (584, 587, "derived_from", "Maps exact left triggers of [P+aiin] vs daiin (blind Odd->Even r=+0.929, p=8.6e-4)"),
    (585, 588, "derived_from", "Same-leaf paired Recto vs Verso proves 3.2x steeper Verso slope (16/21, p=0.013) despite identical layout"),
    (583, 589, "derived_from", "All 4 concentric Zodiac wheel layers (Outer/Inner Nymphs & Outer/Inner Rings) flip uniformly at Summer Solstice"),
    (587, 590, "derived_from", "590-Exp Milestone: Currier-A [P+aiin] is 14.5x rarer (n=34 vs 495) yet non-edy left triggers correlate with Currier-B (r=+0.786, p=0.036)"),
    (588, 591, "derived_from", "50 same-leaf Currier-A pairs reveal manuscript-wide Verso-only Top->Bottom qo- drop (p=3.8e-6, paired p=0.0067) & ch/sh- rise (p=0.039)"),
    (587, 592, "synthesizes", "External Medieval Corpora Confrontation: MS 408 Left>>Right JSD asymmetry (2.27x, p=0.000) refutes 4/4 Latin/Italian prep contrasts and matches ONLY Latin 2nd-pos particles (autem/enim/vero, 1.69x)"),
    (588, 593, "derived_from", "Verso-only gradient root cause: persists within individual paragraphs (p=1.75e-5, paired p=0.036) and across physical facing spreads (fNv vs fN+1r -ey p=0.034); line-shuffle p=0.000"),
    (591, 593, "derived_from", "Extends Currier-A Verso qo- gradient to within-paragraph, facing-opening, Herbal-B, and 200x line-shuffle controls"),
    (592, 594, "derived_from", "Closed-class Left vs Right JSD atlas across top-24 Currier-B function words: 15/22 LEFT_TRIGGERED (even ol 2.36x, p=0.000), 0/22 RIGHT_GOVERNING; Odd->Even r=+0.892 (p=2.4e-8)"),
    (592, 595, "synthesizes", "External micro-syntax showdown: Latin Macer Wackernagel ranks #1 (z=2.51) and 3/3 Wackernagel groups match Left>Right vs 0/5 preps, while exposing MS 408's unique physical line-start lock (-21.2pp)"),
    (594, 596, "derived_from", "Currier-A Top-20 Left/Right JSD atlas: 5L / 2R (sho p=0.0025, o p=0.028), Odd->Even r=+0.814 (p=1.3e-5), cross-dialect A<->B r=+0.777 (p=0.00109)"),
    (593, 597, "derived_from", "Multivariate OLS & uniform-width control prove Verso-only gradient is pure page-scale vertical drift (Cur-B -ey rel_page_y p=1.75e-11, line_len p=0.643 NULL; Cur-A qo- p=8.1e-4)"),
    (594, 598, "synthesizes", "External 6-corpora Top-20 Left/Right showdown: MS 408 Cur-B 16L/0R (+0.088b) unmatched by 4/4 European corpora (all negative, 6-13R) and 2/2 Classical Chinese corpora (balanced 7-9L/4-6R)"),
    (596, 598, "synthesizes", "Integrates Currier-A (6L/1R, 85.7% Left) alongside Currier-B (16L/0R) against 6 external historical corpora"),
    (596, 599, "derived_from", "Currier-A right-governing sho governs right GALLOWS (OR=4.61, p=6.1e-9), avoids da- (p=0.0038), drops 15.2x in Currier-B where shedy surges 100x"),
    (594, 600, "narrows", "600-Exp Milestone self-correction: 5 seam ablations prove Exp594's 16L/0R was inflated by Ending_vs_Ending domino seam; symmetric Whole-Word yields 4L(aiin/al/daiin) + 2R(or/ol)"),
    (598, 600, "narrows", "Resolves Ending_vs_Ending seam bias in Exp598 by flipping to Onset_vs_Onset (1L/10R) and 100%-symmetric WholeWord_Top60 (4L/2R)"),
    (600, 601, "synthesizes", "Symmetric Whole-Word external showdown vs Forward & Mirror-Reversed Latin/Italian & Chinese: Shuffled=0L/0R, Mirror flips Italian 7L/12R->12L/7R, MS 408 matches mixed bidirectional syntax"),
    (600, 602, "derived_from", "Top-50 symmetric Whole-Word atlas (Odd->Even r=+0.676, p=7.0e-8): 4 R-heads (s,or,ol,chol) lock onto 8 L-postpositives (ain,aiin,al,...) at OR=2.76 (p=5.9e-21, shuf NS)"),
    (597, 603, "derived_from", "Gregory's Rule Hair-vs-Flesh falsification: Verso-only drift holds identically on BOTH Odd & Even leaves and across 3/3 independent Davis scribes (S1/S2/S3)"),
    (601, 604, "synthesizes", "Exp568A-hardened Top-15 function-word QAP showdown: PosCtrl Encrypted-Celsus PASS (z=+5.90), Shuf-MS408 NULL (-0.17), MS 408 aligns with Macer (#1 z=+4.61), Old Italian (+3.97), Celsus (+3.78)"),
    (602, 605, "derived_from", "Outer 4-word frame around [R+L] constituents: W-1 replicates Odd->Even (r=+0.700, p=0.036); W+2 blocks P:qo 8.7x (OR=0.115, p=1.51e-7)"),
    (603, 606, "derived_from", "5-quintile curve modeling proves 3/3 AIC victory for full-page Linear Ramp over Bottom-Step (Cur-B -ey Q1..Q5 8.95%->18.20%, interior Q1..Q4 p=1.14e-5)"),
    (604, 607, "synthesizes", "Top-15 QAP specificity showdown: Forward European (mean z=+3.87) beats Mirror-Reversed (+2.92, 3/3 drop) and Classical Chinese (+2.23, Bencao NULL p=0.129)"),
    (605, 608, "derived_from", "Unified Currier-B qo- blocker/launcher audit (Odd->Even r=+0.922, p=2.2e-11): inline [R+L]/aiin/-in/-or block qo- (2.3-7.8%, [R+L] vs L-only OR=0.154, p=5.9e-5), -edy/-ey launch qo- (31-39%), cross-line ONLY -m blocks qo- (6.96% vs 12.94%, p=1.7e-5)"),
    (606, 609, "derived_from", "Paired-leaf Recto-vs-Verso seesaw test: whole-page mean is 100% conserved (p=0.34-1.00), while Verso diverges significantly at Q5 (Cur-B -ey +4.59pp p=0.0096; Cur-A qo- -4.28pp p=0.0039 on both Odd & Even leaves)"),
    (607, 610, "narrows", "Orthogonal S vs A Top-15 QAP showdown falsifies Forward-European exclusivity (pure A: Mirror +3.03 > Chinese +2.34 > Fwd +2.07; PosCtrl +3.19, Shuf +0.09) and uncovers a sharp antisymmetric-energy gap: MS 408 36.2% vs 50.7-62.0% in all 5 natural languages"),
    (610, 611, "derived_from", "Root-cause dissection of MS 408's 36.2% antisymmetry: -7.26 SD below token-matched Celsus (p=0.005) and -6.68 SD below Old Italian (p=0.005) across Top-10..40 and single sections; driven by ultra-symmetric bidirectional clusters (ar<->al S=+1.95, qokeedy<->qokedy S=+1.73, A=+0.02)"),
    (608, 612, "derived_from", "Completes Currier-B clause-boundary anatomy: W_{qo+1} replicates Odd->Even r=+1.000 (avoids LINE_END OR=0.54, p=2.2e-22), and line-final -m reshapes BOTH next-line W0 (-qo/+in) AND W1 (-edy 8.8% vs 15.7%, p=1.4e-4)"),
    (610, 613, "synthesizes", "12-corpus cross-genre & cipher antisymmetry showdown: Latin Apicius Recipes ranks #1 closest to MS 408 (dist=0.704, A=43.8%, only natural corpus with r_S>r_A), Greshko Naibbe hits A=39.5%, while Timm-Schinner fails A-flow (r_A=+0.11, p=0.26 NULL)"),
    (611, 614, "narrows", "Progressive allomorph collapse (ee->e, ii->i, ch/sh, ar/al, or/ol, peeled stems) NEVER restores 50-60% antisymmetry (stays 33.9-36.2%, vs random merge 39.1%, p=0.96), proving low antisymmetry is intrinsic to core syntax"),
    (612, 615, "derived_from", "Strictly within-paragraph continuing -m (incl. length-matched 8..12) drives the entire next-line 2-word switch: W0 P:qo OR=0.44 (p=1.2e-4), W0 S:in OR=1.41 (p=0.021), W1 S:edy OR=0.53 (p=0.0024); cross-para Line0 is NULL (p=0.39)"),
    (613, 616, "synthesizes", "3D convergence showdown on Latin Apicius & Celsus under Random Homophonic vs Sticky Allomorph splitting: Raw Apicius (#1, d=0.916) beats all split models; Celsus Sticky k=5 improves (1.60->1.06) yet stalls at A=47.9%"),
    (614, 617, "derived_from", "Symmetric S network is 100% cross-section universal (Balneo vs Q20 r_S=+0.640, p=2.0e-13) and splits into 2 registers ([-edy/qo-] vs [ol/ar/aiin/-ey], Even z=+4.33, Balneo +4.05, Q20 +4.27) that survive within-line shuffling (z=+3.34), revealing line-level register segregation as the root cause of S=64%"),
    (615, 618, "derived_from", "Continuing -m's cross-line switch forms a sharp 3-word oscillating decay horizon (W0 P:qo p=3.3e-6, W1 S:edy p=7.7e-4, W2 P:qo p=0.0015, W3+ NULL) with matching direction in both Scribe 2 Balneo and Scribe 3 Q20"),
    (616, 619, "narrows", "Local parallel-window swapping (p_swap=0.1..0.5) on Apicius/Celsus/Old Italian falsifies random local order freedom: swapping drops A% to 38-41% but destroys directed r_A (0.47->0.25), leaving Raw Apicius #1 (d=0.916)"),
    (617, 620, "synthesizes", "620-Exp Milestone: subtracting within-line shuffled PMI (M_pure = M_obs - M_shuf) lifts MS 408 Currier-B antisymmetry by +23.28 pp straight from 36.19% to 59.47% (natural-language band 52-63%) and flips to r_A (+0.570) > r_S (+0.447), solving the Exp610-619 mystery"),
    (618, 621, "derived_from", "2-register line score clusters in multi-line blocks inside paragraphs (Lag-1 z=+5.12, p=0.005) while continuing -m flips next-line W0..W2 (-0.172, p=1.8e-4) and full-line (-0.113, p=7.3e-4; Odd & Even p<0.028) toward Comm B"),
    (619, 622, "synthesizes", "Authentic 2-register Latin/Romance line-mixture showdown: 2-text mixes yield +6.7..+12.6 pp line-level inflation vs MS 408's +23.3 pp (2x sharper segregation), leaving Raw Apicius #1 (d=0.916)"),
    (620, 623, "derived_from", "4-level nested ANOVA of Currier-B 2-register score localizes 20.47% of variance to between-paragraphs-in-folio (vs 13.36% null, z=+7.95, p=0.005); pure Comm A & Comm B subcorpora jump to 43.0%/44.3% antisymmetry"),
    (621, 624, "synthesizes", "Grand unification double dissociation: Comm A->B page-progress drift occurs on BOTH Recto (p=3.1e-7) and Verso (p=5.0e-9; paired seesaw NULL p=0.716), cleanly separating universal both-sides page progress from Verso-only -ey surge"),
    (620, 625, "narrows", "Deconfounded pure word-order M_pure Top-15 QAP showdown cleanly closes the QAP arc: PosCtrl +3.81 (p=0.002), NegCtrl -0.34 (p=0.63), while Fwd Euro (+1.98), Mirror (+2.41), and Chinese (+2.47) confirm universal natural-language topology without single-family exclusivity"),
    (624, 626, "derived_from", "6-class Recto vs Verso dissection proves P:qo (-5.5/-5.8pp) and S:edy (-4.9/-9.6pp) drop universally on BOTH sides (p<6e-5), whereas ONLY S:ey is Verso-specific (Verso +7.9pp p=1.0e-10 vs Recto p=0.929)"),
    (623, 627, "derived_from", "Line-0 register score predicts its own paragraph body's 2-register mode strictly within the same folio (demeaned r=+0.198, p=6.7e-5; 200x shuffle p=0.005; Even r=+0.275, p=1.5e-4), while decorative p/f headers are orthogonal (p=0.535)"),
    (625, 628, "synthesizes", "Physical diagram labels (all 6 classes, n=789) anchor overwhelmingly to Comm B (90.6%, OR=0.146, p=6.0e-38; Lf/Lc=100% Comm B), confirmed on exact same-page Scribe-2 Balneo control (Labels 75.8% vs Prose 47.3%, p=4.6e-6; Lt Tubes S:ol/al 33.9%)"),
    (626, 629, "derived_from", "100%-closed zero-sum page budget (exact 0.00 pp): P:qo+S:edy drop on both sides (-8.2/-10.8 pp) and S:in rises universally (+3.2/+2.7 pp), while secondary receiver bifurcates into S:ol/al on Recto (+3.91 pp, p=0.022) vs S:ey on Verso (+6.67 pp, p=3.6e-11)"),
    (627, 630, "derived_from", "630-Exp Milestone: Line-0 W0 alone is NULL (p=0.726); W1..end carries 100% of within-folio 2-register preview (Comm A r=+0.206 p=3.1e-5; Comm B r=+0.148 p=0.0029; non-p/f perm p=0.005)"),
    (628, 631, "derived_from", "Same-page Scribe-2 Balneo physical anchor: Lt Tubes enrich -al ONLY by 3.74x vs Balneo prose (19.6% vs 6.1%, p=5.8e-4; -ol NS p=0.52), switch olkal/otal <-> olkedy(19x)/otedy(45x), while Ln Nymph words sit LATE in both Balneo (p=0.0049) & Q20 prose (p=2.6e-5)"),
    (629, 632, "derived_from", "Same-stem Recto ol/al vs Verso ey tradeoff: 26 shared stems (ch/sh/che/she/ok/ot) carry 71.1% of Verso -ey surge (p=2.0e-10) & 74.1% of -edy drop (p=2.8e-5), flipping shared ey/(ey+ol/al) +12.5pp on Verso (p=0.019, Wilcoxon p=0.010) vs -5.3pp on Recto"),
    (630, 633, "narrows", "Honest Null in Currier-A (n=81 multi-para folios, all 6 axes p=0.28..0.29, perm p=0.22..0.82) proves Exp630's Line-0 W1..end 2-register preview is strictly Currier-B-specific"),
    (631, 634, "synthesizes", "Full-manuscript 6 Physical Label Classes x 4 Liquid Suffixes (-al/-ol/-ar/-or) matrix: chi2=60.14 (p=2.4e-7, V=0.309, perm p=0.001) reveals 2D classifier split (Lz 85% V:a vs Lf 64% V:o; Lt 86% -l vs Ls 63% -r; Astro Lz vs Ls p=3.9e-4; 19 cross-class minimal-pair stems)"),
    (632, 635, "derived_from", "26-shared-stem Verso -ey surge replicates independently in Scribe-2 Balneo (+4.01pp, p=0.0014) and Scribe-3 Q20 (+6.19pp, p=8.9e-8; cross-scribe 26-stem r=+0.470, p=0.016), localized to line interior (p=4.9e-9), while Herbal-B Recto flips shared ey share -41.3pp (p=0.014)"),
    (634, 636, "derived_from", "Prose 2D factorial anatomy of -al/-ol/-ar/-or bridges physical labels into prose: V:a>V:o pos in CurB (p=8.7e-18) & CurA (p=5.9e-27; 13/13 ar>or p=2.4e-4), l>r in CurA (26/31 ol>or p=3.6e-5) & CurB next qo- (+7.3pp p=0.0057); blind O->E 20-cell r=+0.926 (p=4.6e-9)"),
    (634, 637, "derived_from", "100% single-scribe Hand-4 celestial double dissociation: Astro vs Zodiac Rings NULL (p=0.123), while same-folio (f68r1-r3) Ls Stars enrich -or 12.8x (p=0.0048) & -r/-l 7.88x (p=0.0051) vs own rings, and Lz Zodiac suppresses V:o 3.3x vs Zodiac rings (p=4.4e-4)"),
    (637, 638, "derived_from", "Zodiac 12-month liquid trajectory reveals opposite -l trends in Lz Labels (r=+0.591, p=0.043; Pre 41.5%->Post 68.8%) vs Circular Rings @RC (r=-0.676, p=0.016; Pre 61.2%->Post 47.5%; Ring V:a vs V:e r=-0.713, p=0.0092)"),
    (636, 639, "derived_from", "10-class Left & Right neighbor atlas of -al/-ol/-ar/-or establishes a clean Currier-B division of labor: V:a/V:o governs LEFT (2.22x, p=3.8e-13), while -l/-r governs RIGHT (1.90x, p=1.9e-23, O->E r=+0.810; -l launches -edy +6.7pp & qo- +3.9pp)"),
    (639, 640, "synthesizes", "640-Exp Milestone external 4-ending showdown vs Latin (Celsus/Macer/Apicius) & Old Italian (Prose/Dante Verse): wrapped Latin/Italian has zero slot spread (p=0.56-0.98 NULL), Dante Verse has 0/6 same-stem pairs & 3.8x Left-JSD, while MS 408 alone combines slot-locking (4/6 same-stem in CurA, O->E r=+0.89..+0.95) with 2.0-2.5x Right-JSD"),
    (639, 641, "derived_from", "Standalone 2-char particles vs true stemmed nouns (len>=4) proves 2D Left/Right 4-liquid grammar holds productively on stemmed nouns (CurB Right chi2=139.2 p=4.6e-17, -l->qo OR=1.72 p=4.5e-6; CurA Left O->E r=+0.788)"),
    (638, 642, "derived_from", "Zodiac opposite 12-month -l shifts peak in Outer Lz (31%->83%, OR=11.0, p=0.0093) vs Inner Rings (r=-0.603, p=0.038), with 9/14 shared same-folio stems flipping -l<->-r and zero length/count confounds"),
    (640, 643, "synthesizes", "200-Figure Grand Milestone 15-corpus 3D quadrant showdown: #1 Mirror Dante Real Verse (d3D=0.507, 3.2x closer than #2 Chinese Bencao) matches Slot+Right-JSD, while Greshko Naibbe (d=3.43) & Timm-Schinner (d=2.65) both fail slot-locking, and even Mirror Dante lacks CurA's 4/6 same-stem positional pairs"),
    (641, 644, "derived_from", "Cross-dialect A<->B tracking of 40 shared liquid stems proves V:a surges 4.92x A->B (p=9.5e-95), while the 13 dual-dialect stems keep an IDENTICAL V:a>V:o line-position shift in CurA (+0.097, p=7.3e-4) & CurB (+0.099, p=0.0061; A vs B p=0.542; 12/13 positive in both) and CurB retains 90.0% strictly inside line interior (p=8.5e-11)"),
    (634, 645, "derived_from", "Full 100%-coverage 6 Physical Label Classes x 10 Exhaustive Suffix Classes matrix (n=789): global chi2=141.56 (p=6.5e-12, V=0.189), strictly non-liquid 6x6 (n=579) chi2=60.62 (p=8.6e-5, perm p=0.003), 7/60 cells BH-FDR<0.05 (Ln -edy OR=5.31, Lf -edy 0%, Lc Jars 36% -y_bare + 31% OTHER_cons)"),
    (645, 646, "derived_from", "Zero-shot physical-classifier projection onto Rosettes (<fRos>) & 10 Cosmo folios reveals massive heterogeneity (chi2=123.34, p=2.8e-13): <fRos> maps #1 Lz Zodiac (cos=0.931; L0==Rings p=0.995), Hand-2 Quire-14 panels map #1 Ls Stars (65-78% -r, cos=0.908-0.989), and late Hand-4 f70r1/r2 flip to 64-74% -l (#1 Ln/Lt) right before Zodiac f70v2"),
    (646, 647, "narrows", "Individual 9-disc dissection of <fRos> proves full internal homogeneity (9x4 p=0.347, 9x10 p=0.359, 3x3 Mantel p=0.260, Ring==Label p=0.375; 8/9 discs project Ls/Lz), showing the 9-Rosette map uses one unified celestial register rather than 9 distinct physical codes"),
    (646, 648, "derived_from", "100% single-scribe Cosmo reversals: Hand-2 flips diametrically from Balneo (67% -l) to Q14 Cosmo (71.2% -r, OR=5.02 p=4.4e-20; prose-only OR=3.62 p=7.2e-10; diagrams 86% -r; same-stem OR=2.71 p=0.010; matches Herbal-B p=0.38), while Hand-4 f70r1/r2 surges to 67.7% -l (OR=2.07 p=0.0011) as the direct hinge into Pre-Solstice Zodiac f70v2"),
    (645, 649, "derived_from", "Complete morphological anatomy of Lc Pharma Jars (n=36) vs same-folio Lf Plants (n=205): 0% -ol/-ar/-or (q=0.0011), len>=7 (OR=4.08 q=0.0017), 91.7% banned from ALL prose (OR=0.080 p=2.6e-7), [Lf+ext] compound refuted (p=0.333), and strict unseen-folio LOFO AUROC=0.7226 (perm p=0.0005)"),
    (645, 650, "synthesizes", "650-Experiment Milestone: Unified 15-domain 2D & 10-suffix atlas across 6 physical labels + <fRos> + Cosmo + 7 prose sections (15x10 chi2=6800.7, O->E 60-cell r=+0.9466 p=3.4e-30, strict unseen-folio LOFO 5-section Top-1=80.21% / Top-2=95.72% p=0.001)"),
    (648, 651, "derived_from", "5 Scribes x 7 Sections orthogonal nested OLS ANOVA (n=208 folios) proves Section dominates BOTH 4-liquid axes: -l% Section|Scribe +29.5% (F=12.39 p=4.2e-13, 3.08x Scribe); V:a% Section|Scribe +8.66% (p=2.2e-9) while Scribe|Section is NULL (+0.77%, p=0.245)"),
    (649, 652, "derived_from", "Lc Pharma Jars vs P0_w0 headers, f66r & f57v proves Lc != P0_w0 (starts_o 21.4x p=2.7e-14, p/f 0.14x p=3.4e-6; same-page Pharma_P0 o- 52.8% vs 2.3% p=1.1e-7), yet 24/31 (77.4%) of Lc 4-char cores appear in Herbal-A prose"),
    (651, 653, "derived_from", "All 10 exhaustive suffixes orthogonal ANOVA (5 Scribes x 9 Sections, n=217; CurB-only n=76): Full MS Sec|Scr +13.5% vs Scr|Sec +4.6% (2.92x); CurB Sec|Scr +29.6% vs +9.1% (3.25x), with 5/10 PURE_DOMAIN and -in_n the SOLE PURE_SCRIBE marker (+22.7% p=2.0e-5 vs Sec p=0.139 NULL)"),
    (652, 654, "derived_from", "Reverse-searching Lc container frame (o- + G:k + NonLiq, n=532 prose) reveals a sharp late/line-final anchor (pos=0.591, W_last 24.4% = 3.75x liquid control p=1.1e-14 & 1.92x non-o control p=9.6e-8; suppresses right S:edy OR=0.35 p=2.3e-5)"),
    (650, 655, "synthesizes", "External 5-genre Latin & Old Italian zero-stem 10-suffix LOFO showdown (187 matched folios): MS408 5-sec (80.2%, V=0.209) beats 5 Latin Authors (56.1%, V=0.092) by +24.1pp (2.27x V), Celsus 5-blk (36.4%) & Old Italian (19.8%), while CurB 3-sec (81.6%) matches 3 distinct medical Latin genres (86.8%)"),
    (653, 656, "derived_from", "Sub-variant dissection of -in_n (sole pure-scribe marker): same-section Herbal-B separates H3 23.1% > H2 14.8% > H5 7.8% (p=5.95e-12), while its internal aiin/(aiin+ain) ratio flips to PURE_DOMAIN (Sec|Scr +32.7% p=4.5e-6 vs Scr p=0.30 NULL; 24 shared stems H2==H3 p=0.944)"),
    (654, 657, "derived_from", "2x4 factorial dissection of ok- vs ot- x (-m / -y_bare / OTHER_non_m / Liquid): removing 100% of -m tokens, pure -y_bare alone surges 3.82x at W_last on ok- (p=1.9e-10) and 3.55x on ot- (p=1.9e-7, Odd/Even replicated), with ok-==ot- on -y_bare (p=0.27)"),
    (653, 658, "derived_from", "Unseen-Scribe LOSO transfer using ONLY PureDomain_5Suf (-dy/-ol/-edy/-ey/-y): H2->H3 AUROC=0.9861 (p=6.7e-6, 5/6 unseen H5) and H3->H2 AUROC=0.9368 (p=1.7e-6), completing a textbook double dissociation vs PureScribe_in_n (10.2% 5-sec, 0.792 Herbal-B scribe p=0.033)"),
    (656, 659, "derived_from", "Pure-domain aiin/(aiin+ain) ratio across 8 sections (chi2=452.2 p=1.5e-93, O->E r=+0.81): Balneo is the unique -ain outlier (46.4% aiin vs Zodiac 93.8%, Herbal-B 76.8% OR=3.82 p=1.1e-27), with zero same-stem line-position shift across 22 minimal pairs (p=0.775 NULL)"),
    (658, 660, "synthesizes", "660-Experiment Milestone: Word-wide 25-feature orthogonal ANOVA (10 prefixes + 5 internal + 10 suffixes) proves CurB Prefix+Int Sec|Scr 5.61x Scr|Sec (qo- +60.2% p=2.1e-15; 0/15 pure-scribe), making -in_n the SOLE pure-scribe feature word-wide (PureDomain_5Suf H2->H3=1.0000, Combined 5-Sec LOFO=81.7%)"),
    (657, 661, "derived_from", "Pure -y_bare (100% -m/-g excluded) is a 7/7 unanimous universal second line-closer across all prefix families (18.5% vs 8.8%, OR=2.37, p=4.0e-74), cleanly dissociated from -m: equal on Continuing vs ParaFinal lines (p=0.20 NULL) and neutral on next-line W_0 P:qo (15.7% vs -m 8.1%, p=9.6e-4)"),
    (661, 662, "derived_from", "Peeling line-final pure -y_bare collapses 67.9% into attested interior words (OR=1.51 vs interior p=2.2e-6; OR=1.96 vs -dy/-ey p=5.7e-10), driven by a 6.03x surge of enclitic -y appended onto complete -l/-r/-n words (37.7% vs 9.1% p=6.5e-70; 24/27 paired stems OR=5.19 p=2.3e-57; ar->ary 88.9% OR=102, ol->oly 69.6% OR=27.4)"),
    (659, 663, "derived_from", "100% single-scribe Hand-2 control proves Balneo's -ain surge flips 12/12 shared stems (Wilcoxon p=4.9e-4; Balneo 46.4% vs Herbal-B 80.8% p=1.4e-27 & Q14 Cosmo 81.1% p=1.00; holds after dropping Top-8 stems p=1.2e-5; Hand-3 Stars vs Herbal-B control p=0.55 NULL)"),
    (660, 664, "derived_from", "Zero-shot projection of de-scribalized 12D Pure-Domain 5-section classifier (82.4% LOFO, O->E r=+0.939) onto 39 boundary/diagram/text-only folios shows strong group coherence (+0.204, perm p=0.0005, 71.8% O/E agreement): <fRos>->H_B (+0.61), Hand-2 starred f86v6->S (+0.61), f76r->B (+0.90), f66r/v->H_B (+0.64/+0.87), Astro 5/8->P"),
    (662, 665, "derived_from", "Near-100% phonological complementary distribution between MS 408's two universal line-closers: 99.27% of W_last -m follow a VOWEL (a/o/i/e) vs 98.87% of W_last pure -y_bare follow a CONSONANT (h/l/k/r/t/s) (chi2=1207.9, p=1.4e-261, V=0.9807, OR=11914; CurA 68.1% == CurB 66.8% p=0.74 NULL; next qo- OR=2.30 p=0.0065)"),
    (663, 666, "derived_from", "Inside Hand-2 Balneo (20 folios, n=881), aiin/(aiin+ain) swings sharply by folio (8.3%..81.4%, chi2=152.6 p=7.1e-23; text-only f76r 34.2% p=0.036; prefix chi2=43.4 p=3.0e-8) while ALL local controls (Recto/Verso p=0.63, front-to-back p=0.18, line pos p=0.61, left/right neighbors p=0.42/0.31) are NULL"),
    (664, 667, "narrows", "4-layer independent audit of Quire 14 narrows Exp664: ALL of Quire 14 (<fRos>, f85r1, f86v3, f86v5, AND f86v6) shares ONE unified H_B substrate across Vocab (perm p=0.78 NULL), aiin% (83.9-86.5% p=0.85), and 4-Liquid (-l 34-37%, V:a 63-64% p=0.92..1.00); f86v6 projected to S ONLY due to its 6.63x W_0 qo- (p=0.0021) and 4.44x Line-0 p/f (p=1.1e-4) surge"),
    (666, 668, "derived_from", "Hand-2 Balneo's 8.3%..81.4% folio-to-folio aiin% swing tracks 2-register -edy% (r=+0.678 p=0.0010) vs -ar% (r=-0.644 p=0.0022), holding identically after removing 100% of qo- stems (r=+0.627/-0.608, p=0.0031/0.0045), plus Bifolio R^2=45.6% (p=0.042) and lag-1 r=+0.542 (p=0.017), while qo-% & -in_n% are NULL (p>0.91)"),
    (665, 669, "derived_from", "External cross-linguistic benchmark of phonotactics (V) vs line-final locking (W_last OR): natural languages match phonotactic V (Latin 0.85, Old Italian 0.92, Pinyin 1.00), but MS 408's W_last lock (OR=20.02) beats ALL external corpora (max 1.25) by 16.0x (Joint OR*V 8.28 vs 1.03 = 8.1x)"),
    (667, 670, "synthesizes", "670-Experiment Milestone: Full-MS 206-folio 2-axis scan (7D Odd->Even centroid r=+0.901 p=1.7e-13) places 9/10 Substrate neighbors of f86v6 in H_B/Q14 (f94r, f34r, f33r, f86v5) while marking f86v6 as an extreme +5.51 SD Line-0 p/f outlier from S — confirming f86v6 is a header-dense H_B page"),
    (668, 671, "derived_from", "Cross-section Currier-B test proves Balneo's aiin%<->-edy/-ar coupling (r=+0.68/-0.64) is Balneo-specific: Stars H3 Comm A is NULL (r=-0.04, p=0.86), Herbal-B is weak/NS (p=0.11..0.35), while pooled section-demeaned Currier-B Comm A remains positive (r=+0.322, p=0.0054)"),
    (668, 672, "derived_from", "Multi-scale spatial turn-on audit proves Balneo's aiin<->edy/ar coupling vanishes completely at Line scale (para-demeaned p=0.93 NULL) and Paragraph scale (folio-demeaned p=0.55 NULL), operating strictly at the Whole-Folio scale"),
    (670, 673, "derived_from", "210-Figure Milestone: Codex-wide audit of 739 prose paragraphs proves folio-demeaned paragraph length does NOT raise Line-0 p/f (p=0.24 NULL; Stars W_0 qo- r=+0.26 p=6.8e-6; H_A L0_len r=-0.45 p=3.3e-10), and f86v6 remains a 5.22x Line-0 p/f outlier (p=2.4e-6) even against 99 length-matched long paragraphs"),
    (673, 674, "derived_from", "Universal L1->L2 step-jump in W_0 P:qo across all 3 Currier-B sections: Stars L2+ 10.17% vs L1 2.40% (OR=4.61, p=1.7e-5), Balneo 18.2%->37.6%, Herbal-B 6.1%->14.3%; at L2 alone Long==Short (p=0.43 NULL), explaining Exp673's length correlation"),
    (673, 675, "derived_from", "f86v6's p/f surge is strictly Line-0-only (66.7% vs 4.0% own body, OR=48.1, p=9.7e-21) using standard MS 408 Line-0 vocabulary (62.5% attested on other folios' Line 0; hapax 37.5% < H_B 55.2%), sustained across W_1..end (62.5% vs H_B 25.3% p=1.9e-5 & S 16.3% p=7.2e-9)"),
    (672, 676, "derived_from", "Balneo's two whole-folio modes have identical layout and @L label counts (0/9 significant, p=0.08..0.73), yet zero-circularity blind LOFO with 100% of -in/-n removed predicts folio mode at 17/20=85.0% (AUROC=0.840, MW p=0.0057; continuous r=+0.657, p=0.0016)"),
    (674, 677, "derived_from", "Line-0 -m confound refuted (Line-0==Body -m, p=0.64 NULL); with 100% of prev -m removed, Line 1 exhibits a dedicated post-header onset grammar (chi2=99.2, p=3.7e-19): W_0 o- explodes 3.68x (24.9% vs 8.3%, p=1.7e-14) while W_0 qo- drops 0.28x (6.4% vs 19.8%, p=4.1e-10; Odd & Even replicated)"),
    (676, 678, "derived_from", "Balneo LOFO ablation shows just 2 features (-edy d=+1.89 p=0.0017 & -ar d=-0.83) achieve 16/20=80.0% (AUROC=0.800, p=0.013), while diagram @L labels stay 100% invariant across the two prose modes (0/5 significant, p=0.22..0.84)"),
    (675, 679, "derived_from", "Full-MS 150-folio scan of Line-0 W_1..end p/f density ranks f86v6 #1/150 codex-wide (62.5%), with Q14 (30.9%) > H_B (23.0%) > H_A (18.9%) > P (17.2%) > S (16.3%) > B (14.4%) (chi2=46.9, p=6.0e-9) and Quire boundary (p=1.00) & Recto/Verso (p=0.21) NULL"),
    (677, 680, "derived_from", "680-Experiment Milestone: Line-1 o- surge is strictly W_0-only (CurB OR=3.63 p=3.4e-15 across H_B/B/S, Odd & Even replicated; Pharma OR=3.13 p=0.038; interior W_1..end NULL p=0.67/0.26; 0/6 o- subclass shift)"),
    (677, 681, "derived_from", "Line-0 W_0 p/f vertical loop confound refuted: Line-1 W_0 o- surges 4.08x (p=2.9e-10) even after non-p/f Line 0 (p/f==non-p/f p=0.50 NULL), and Line-1 W_0 qo- suppression holds across BOTH Currier B AND Currier A (OR=0.16, p=7.9e-6)"),
    (680, 682, "synthesizes", "External cross-linguistic benchmark of MS 408's 3-stage paragraph opening (L0 != L1 != L2+ at W_0): MS 408 beats Celsus & Old Italian by 103.2x on Stage-1 L0 JSD and 15.8x on Stage-2 L1 JSD (CurB p=3.2e-21, CurA p=6.1e-11; Celsus p=0.99 NULL)"),
    (13, 683, "derived_from", "Breakthrough 1: Syllable-Split Latin/Italian falsified across 6 fingerprints — although SylSplit mimics h2 (1.69 vs 1.61) & wrap reset (8.3% vs 6.0%), it has OPPOSITE-SIGN adjacent word-length r (-0.056/-0.120 vs MS 408 +0.1556 p=3.45e-135) and 10.3x weaker W_last lock (2.65 vs 27.35)"),
    (683, 684, "derived_from", "Breakthrough 2: Reverse de-spacing greedy PMI merge (K=1000) proves MS 408 spaces are TRUE word boundaries (merge 4.44%, dH2 +0.030b, repeat5 8.50%, TTR 0.201) matching Normal Latin (4.41%, +0.036b) and 6.7x-13.7x away from SylSplit Latin (29.56%, +0.412b)"),
    (583, 685, "derived_from", "Breakthrough 3: 6-language 10-month/sign blind Zodiac alignment — positive control (Latin<->Italian Months) fires at Mantel r=+0.824 (p=0.0002) & Length r=+0.661 (p=0.023), while MS 408 vs ALL 12 European candidates scores 0/12 surviving Bonferroni (p=0.092..0.953)"),
    (683, 686, "derived_from", "Breakthrough 1: Causal decomposition of MS 408's positive adj_len_r=+0.1703 (p=2.0e-198) proves it is 100% strictly local lag-1 within-line (excess over 200x within-line shuffle z=+19.97; lag-2 z=-1.50 NULL; across line-wrap p=0.52 NULL), universal across 5/5 scribes (+0.11..+0.19), and driven 2.65x more by stripped affix length (+0.189) than peeled stems (+0.071)"),
    (686, 687, "synthesizes", "Breakthrough 2: 9-mechanism 7-fingerprint showdown proves 0/8 external mechanisms reach adj_len_r >= +0.05 (Timm-Schinner +0.012, 18-gate De-Novo SlotWorkshop +0.033, Greshko Naibbe -0.025, Latin/Italian/Abjad/SylSplit -0.014..-0.134), establishing a new Gate-20 structural fingerprint"),
    (684, 688, "derived_from", "Breakthrough 3: EVA multi-stroke glyph & BPE collapse proves BPE-35 lifts MS 408 h2 from 1.606 to 2.373 (matching Normal Latin 2.421 & Italian 2.309), showing low h2 is largely multi-stroke EVA decomposition — yet positive adj_len_r persists at EVERY collapse scale (+0.086..+0.198 vs Latin -0.045 & Italian -0.155)"),
    (686, 689, "derived_from", "Breakthrough 1: 4-channel morphological decomposition isolates Seam (Suf_i -> Pref_{i+1}) as #1 driver of Gate-20 (excess=+0.1459, z=+27.61; CurB +28.39, CurA +7.93; Outer p=0.51 NULL; Stem z=+2.29), with BARE->BARE carrying 55.2% of covariance and surviving qo-/-edy removal (z=+10.59)"),
    (688, 690, "derived_from", "690-Exp Milestone Breakthrough 2: Re-diagnosing BPE-35 collapsed MS 408 proves 3 classic 'alien' anomalies normalize TOGETHER (h2 1.61->2.37b, Skew +0.03->+0.84, CV 0.36->0.44, ECC 88%->73%), placing MS 408 #1 next to Abjad Latin (d5D=1.678), while ONLY adj_len_r (+0.092) refuses to vanish"),
    (689, 691, "synthesizes", "Breakthrough 3: Cross-typology & constructive Seam-Only Toy showdown proves 0/7 diverse real corpora (Dante, Macer, Apicius, Pliny, Isidore, Vitruvius, Pinyin) match MS 408's lag-1 excess (z=+21.23), while a 1-parameter Seam-Only Toy reproduces L1 z=+12.22, L2 z=-3.51, Wrap p=0.74"),
    (690, 692, "derived_from", "Breakthrough 1: Direct blind Odd->Even Top-18 symbol-transition QAP on BPE-35 & Paleo-L2 collapsed MS 408 falsifies 1:1 Abjad Latin cipher (MS408 BPE-35 r=+0.516 barely above within-word Shuffled NegCtrl +0.479 vs Cross-Author PosCtrls +0.797 77.8% & +0.951 94.4%)"),
    (689, 693, "derived_from", "Breakthrough 2: Anatomy of BARE->BARE pairs (55.2% of Gate-20 covariance, n=3572) uncovers a 28.35x narrow/uncertain comma `,` gap enrichment (31.99% vs Aff->Aff 1.63%, p<1e-300; top bigrams s aiin/or aiin/ar aiin/o l), plus 1.30x-1.78x unaffixed run clustering (z=+9.72)"),
    (691, 694, "synthesizes", "Breakthrough 3: Gate-20 constructive closure shows adding ONE Seam rule (Suf_i->Pref_{i+1}) to a zero-MS408-word slot generator lifts lag-1 adj_len z from +3.3 (Exp63) to +15.5 (Sm_z=+28.4, Wrap 1.5%)"),
    (693, 695, "derived_from", "100% comma-fusion survival test across ZL3b-n, IT2a-n & FG2a-n: 20-29% of adj_len_r is comma over-splitting noise, yet 71.4% of lag-1 excess (z=+14.34) and 77.5% of Seam coupling (z=+17.85) survive on clear '.' spaces"),
    (695, 696, "synthesizes", "Dual-debiased MS 408 (100% CommaFused + BPE-35) normalizes CV=0.470, h2=2.484b, Skew=+1.405, and k1000=4.55%, isolating ONLY line-break reset (8.5%) and positive adj_len_r (+0.0890) as surviving non-Latin phenomena"),
    (693, 697, "derived_from", "Scribe vs character-seam anatomy of narrow comma gaps: cross-scribe seam propensity H1 vs H2 r=+0.9079 (p=1.3e-13) and 47.02% of ZL BARE,BARE pairs fused as single words in IT2a-n (OR=47.66 vs '.')"),
    (695, 698, "derived_from", "Non-comma Seam coupling ablation after 100% fusion: survives dropping Top-200 bigrams (z=+19.25), qo-/-edy (z=+14.38), ALL BARE->BARE (z=+18.18), rare <=5 (z=+6.32) & hapax=1 pairs (z=+2.94); blind Odd->Even Seam PMI r=+0.8423"),
    (695, 699, "derived_from", "Comma-fused vocabulary validation: 39.73% of ZL ',' fusions attested in clear '.' ZL (OR=11.38) & 51.86% in IT2a-n (OR=18.30); Currier A/B cosine 0.4845->0.4367 & 5-Sec LOFO 87.70%->88.24%"),
    (696, 700, "synthesizes", "700-Exp Milestone Core Mechanism Showdown on dual-debiased MS 408 (6/6): falsifies Polygraphia column-tables (1/6, slot-demeaned lag-1 flips -19/-36) & Latin sandhi (sdL1=-6.0/-9.8); Stateful 2-Table Latin Cipher reproduces wrap+sdL1+sdL2 triad but exposes CV/h2/Fano wall (3/6)"),
    (698, 701, "derived_from", "Cross-scribe and cross-dialect post-fusion Seam grammar: CurA z=+5.11, CurB z=+18.73, CurA vs CurB PMI r=+0.566 (p=6.1e-12), H2 vs H3 r=+0.804, 4/5 scribes z>=2"),
    (699, 702, "derived_from", "Selective attested-only comma fusion: fusing only the 795 ZL-attested `,` lowers V (6372->6352) & hapax (69.0%->67.0%) while preserving Seam z=+20.34 and 5-Sec LOFO=87.70%"),
    (700, 703, "derived_from", "Stem-invariant stateful-affix cipher restores Fano (1.46) but 1-char affix is too weak for sdL1 (+1.48 vs +7.96); inverse peeled MS408 stems show only 5.0% antisymmetry vs Latin/Italian 32-42% and noise-floor QAP (vs PosCtrl r=+1.000 z=+17.5)"),
    (703, 704, "derived_from", "Matched-N=2,000 5-section peeled-stem antisymmetry: all 5 MS408 sections average +0.87% above shuffle vs Latin +10.28% (11.8x gap)"),
    (701, 705, "derived_from", "Currier A vs B seam PMI difference anatomy: 74.4% sign agreement (r=+0.586), with blind Odd->Even ΔPMI (B-A) replication r=+0.5472 (p=3.8e-9)"),
    (703, 706, "synthesizes", "Blind Odd->Even stem-vs-affix order-bit decomposition: MS408 is the sole corpus where Affix order (+0.246b) beats Stem order (+0.160b, StemShare 39.4% vs natural languages 75.5-98.8% & Encrypted Latin +0.661b), while beating pure unordered bag (+0.038b)"),
    (706, 707, "derived_from", "Edge vs strictly interior stem order: removing w_0/w_{L-1} collapses MS408 interior stem order to -0.035b (0% vs Euro4 +0.62..+0.95b), while interior Affix order survives (+0.100b, CurB +0.167b)"),
    (705, 708, "derived_from", "Shared-stem Currier A/B seam shift control: 104 shared stems reproduce full ΔPMI (B-A) at r=+0.8987 (p=4.0e-45, 87.0% same direction)"),
    (706, 709, "synthesizes", "12-system offline showdown on 4D (StemOrder, AffixOrder, StemShare, Antisym) plane: Timm-Schinner (0.379) & Greshko Naibbe (0.775) sit closest on stem-order collapse while all 5 natural languages sit at d4D=2.02-3.56"),
    (707, 710, "derived_from", "Currier A negative interior stem order diagnosis: rare-stem sparsity, NOT anti-repetition (adjRep 1.02-1.03x NULL; Top-50 interior stem order +0.013..+0.028b ~0)"),
    (707, 711, "derived_from", "Line-edge w_0 vs w_Last stem inventory: dropping w_0 removes 42% of stem order; blind O->E w_0 r=+0.742 (cheo/tsh/she) & w_Last r=+0.490 (lo/an/ld)"),
    (709, 712, "synthesizes", "710-Exp Milestone 6-gate paradox showdown: falsifies Homophonic Rechunk Latin (2/6) & Ordered Latin+Stateful (3/6); Self-Citation fails Wrap (382%) & Fano (7.13); TopicBag+StatefulSeam hits 5/6 matching StInt/Wrap/sdL1/sdL2/Fano"),
    (711, 713, "derived_from", "Cross-section universality of line-edge stems: 10-pair mean w_0 r=+0.528, w_Last r=+0.436 (Balneo vs Stars w_0 r=+0.580 p=1.2e-5)"),
    (710, 714, "derived_from", "Unordered same-line interior stem co-occurrence above folio shuffle: real (exc=+0.066, z=+3.51, p=0.012) yet 5-13x weaker than Latin Apicius (+0.327) & Macer (+0.857)"),
    (712, 715, "synthesizes", "Folio-bag network geometry showdown: MS408 matches Latin 5-Works on kNN_C (0.308 vs 0.301) & EffV (0.909), yet high NN_cos (0.452) & Bridge (97.4%) place it closer to Flat Zipf (1.074) & Self-Citation (1.467) than Latin (2.011)"),
    (714, 716, "derived_from", "Within-paragraph control of unordered same-line stem pairing: survives strictly within paragraphs in Currier B (z=+4.81, p=0.012; All z=+3.91) while Currier A is null (p=0.086)"),
    (715, 717, "derived_from", "Top-30 function-stem stripped content-bag network: pulls Real Latin 5-Works to #2 (1.785 ahead of Self-Citation 1.873), while MS408 Br=98.8% stays closest to FlatZipf (1.356)"),
    (717, 718, "synthesizes", "225-Fig Milestone pure content-stem physical anchor test: Pharma @Lf pure content stems bridge Herbal-A & Q20 (OR=4.51, p=2.6e-5), while 1:1 Pharma->Herbal folio match (p=0.55) & Zodiac @Lz calendar/solstice (p=0.77-0.78) are null"),
    (716, 719, "derived_from", "Currier B within-paragraph same-line stem pairs replicate blind Odd->Even across 727 pairs (r=+0.273, p=6.9e-14; top pch+p, pch+fch, o+kch)"),
    (718, 720, "derived_from", "Anatomy of the 24 Pharma @Lf pure-content bridge stems: span 5.33 vs 1.33 Herbal-A folios (MW p=7.3e-10; freq-matched p=0.0032), acting as broad shared hubs (ls/ld/an/tc/pc/ock) rather than 1:1 plant species"),
    (712, 721, "synthesizes", "720-Exp Milestone 7-gate adversarial hoax showdown: MS408_Real_CurB 7/7, FlatZipf/TopicBag 5/7, PairSeed/RegimePair hoaxes reach 6/7, proving statistical gates are nearly saturated and cross-section physical anchors are needed"),
    (720, 722, "derived_from", "24 Pharma @Lf bridge hubs occupy a dedicated late/W_last nominal slot (pos 0.591 vs 0.457 p=5.6e-14, W_last OR=3.00 p=4.4e-18) and repel -edy/-ey (OR=0.14 p=1.5e-27) across Herbal-A and Q20"),
    (719, 723, "refutes", "Excluding orthographically close pairs (Lev<=2 or shared 2-char prefix) collapses Exp716 Currier-B within-paragraph same-line pairing from z=+4.81 to z=-0.41 (p=0.654 NULL), proving 100% of within-paragraph pairing was orthographic echo"),
    (720, 724, "synthesizes", "24 Pharma bridge hubs vs authentic Medieval Latin Macer-Apicius materia medica: MS408 matches Herbal-A lift (4.01x vs 4.18x, beating Zipf 1.50x) yet trails Latin recipe lift (2.18x vs 8.53x) and cross-sec r (+0.17 vs +0.41), sitting closer to NegCtrl Macer-Vitruvius (2.09 vs 3.26)"),
    (723, 725, "derived_from", "Within-line orthographic stem echo is line-wide in BOTH Currier B (Lag-2+ z=+9.96, Lag-1 z=+5.61, ExactRep z=+6.03) and Currier A (Lag-2+ z=+5.13, ExactRep z=+7.59), opposite to Latin Apicius/Macer (Lag-2+ NULL, ExactRep z=-3.27..-6.25)"),
    (722, 726, "derived_from", "Strict stem-length-matched control proves 24 Pharma bridge W_last lock strengthens on longer stems (len==3 OR=4.26 p=7.2e-11, edy/ey OR=0.00 p=3.6e-16; len>=4 OR=5.72 p=2.4e-6; MH OR=2.30), refuting short-stem artifact"),
    (721, 727, "synthesizes", "725-Exp Milestone 8-gate decider: zero-meaning Hoax5_Regime_SelfEcho (5 regimes + 4-state seam + 1-char self-echo) passes ALL 8/8 text-only statistical gates alongside MS408_Real_CurB, establishing that only physical/diagram cross-section anchors or external cribs can falsify procedural generators"),
    (726, 728, "derived_from", "5/6 physical diagram label classes (6/6 MH>1.40) obey length-matched W_last nominal lock in prose: Lf OR=5.10 (p=2.3e-20), Lc 5.17, Lt 4.48, Lz 2.32, Ln 2.18"),
    (725, 729, "derived_from", "Double dissociation at physical line breaks: unlike 100% affix reset, stem orthographic echo retains 34.2% CurB / 49.0% CurA and exact stem repeat retains 90.5% CurB / 57.6% CurA into Line i+1 (z=+4.0..+7.5, p=0.012)"),
    (727, 730, "synthesizes", "730-Exp Milestone unified audit of 5 physical-diagram locks: combined -log10(p)=41.02 with 4/4 high-resistance single-scribe/same-page physical locks p<0.01, separating MS408 from diagram-blind procedural generators"),
    (728, 731, "derived_from", "Strict suffix-controlled audit proves 5/5 non-m suffix strata retain the diagram-label W_last lock (MH Zero-m OR=2.737, p=1.14e-13), confirming it is 100% stem-intrinsic"),
    (729, 732, "derived_from", "Multi-line decay curves isolate 3 distinct memory timescales: affix reset (0.00L), 1-line orthographic stem echo (0.37-0.64L, d2 NULL), and multi-line exact stem repeat (1.30-2.49L, CurB d1-d3 z=+8.2/+5.2/+2.5)"),
    (730, 733, "synthesizes", "230-Fig Milestone zero-shot transfer: frozen Pharma/Balneo/Zodiac label model predicts UNSEEN Astro Stars vs Rings (AUROC=0.680, p=1.6e-8), Cosmo Labels (0.703, p=6.2e-8) & Q20 W_last (0.672, p=5.9e-81), dissociated from Q20 P0_w0 headers (0.512 NULL)"),
    (731, 734, "narrows", "Unrestricted reverse-search of W_last diagram-label share across 5 prose sections is 0/5 significant (Balneo OR=1.60, Herbal_A 0.68, Stars 0.67), catching a frequency-floor (2-4 vs 5+) confound in Exp728/731"),
    (732, 735, "derived_from", "3-timescale decay curve benchmark proves MS408 (d1 Rep z=+7.7, Close z=+3.7) cleanly separates from both Latin (Apicius/Macer d0 negative anti-repeat) and Timm-Schinner (flat folio NULL z=-0.2/+0.1)"),
    (727, 736, "synthesizes", "10-gate grand showdown: MS408 9/10, Latin 1-Line SOV falsified 3/10 (StInt=+0.58, d1Rep=-0.23), Hoax5 Blind 6/10, Hoax6 Diagram-Aware 8/10 (missing positive d0 exact repeat -0.86 vs +0.49 & WParaZ +1.79)"),
    (734, 737, "derived_from", "Strict frequency-matched re-audit (identical 5..50 BOTH sides) vindicates diagram-label W_last lock (OR=2.63, p=1.0e-12; strengthens with freq: f5_10 2.07 -> f11_20 3.04 -> f21_50 3.58; MH 5+ OR=2.754)"),
    (735, 738, "derived_from", "Anatomy of MS408 positive same-line exact stem repetition: both Lag-1 & Lag-2+ strongly positive across CurB (z=+5.31/+3.84), CurA (+3.97/+5.82) & H1-H3, with 80-89% carrying DIFFERENT affixes (paradigm variation)"),
    (730, 739, "synthesizes", "Unified 2x2 (V:a/V:e x -l/-r) orthogonal classifier plane across 11 physical/prose domains: 4/4 quadrants populated, orthogonal (r=-0.36, p=0.27), blind O->E strong on Axis 1 V:a (r=+0.770, p=0.0056) & moderate on Axis 2 -l (+0.436 ns)"),
    (738, 740, "derived_from", "Pure content-stem same-line exact repetition survives removing Top-10 & Top-20 stems in both CurB (z=+5.95/+6.64) and CurA (+4.03/+4.16), opposite to Latin Apicius (+0.24 NULL) and Macer (-5.48)"),
    (739, 741, "derived_from", "Folio-level Odd-vs-Even line reliability across 173 folios confirms BOTH Axis 1 V:a (r=+0.769, p=4.1e-35) and Axis 2 -l (r=+0.671, p=5.9e-24), holding strictly within Herbal_A, Stars, Herbal_B & Balneo"),
    (738, 742, "refutes", "740-Exp Milestone directed affix progression audit refutes Latin-like grammatical case/tense skew on same-line stem repeats (CurA z=+0.24 NULL, CurB O->E r=+0.237 p=0.44 NULL, Hoax6 exceeds MS408 at z=+5.96)"),
    (741, 743, "derived_from", "Conjoint bifolio vs same-leaf R/V 2D coherence: folio 2D (V:a, -l) coordinate is leaf-specific (same-leaf R/V p=0.0384) and NOT a conjoint parchment-sheet artifact (p=0.754 NULL)"),
    (740, 744, "derived_from", "Frequency-matched (5..50, len>=3) same-line repeating NoTop20 content stems are not preferentially diagram labels (33.3% vs 25.0%, OR=1.50, p=0.447 NULL)"),
    (741, 745, "narrows", "745-Exp Milestone Herbal-A 2D vs 16D botanical visuals: 0/32 raw and 0/32 partial BH-FDR survivors across 85 Scribe-1 Herbal-A folios (min q=0.300; V:a q=0.627), keeping visual-text coupling localized to specific physical locks"),
    (743, 746, "derived_from", "Facing spread (fNv <-> f(N+1)r) vs same-leaf R/V 2D coherence: open spreads do NOT cohere (d2D=1.170 vs distant 1.226, p=0.389 NULL), confirming leaf-specific R/V coherence (p=0.0406)"),
    (745, 747, "derived_from", "Line-edge-only (w_0 & W_last) 16D botanical visual scan in Scribe-1 Herbal-A: 0/32 raw and 0/32 partial BH-FDR survivors on BOTH edges (min q=0.829 / 0.907)"),
    (730, 748, "synthesizes", "235-Fig Milestone Final 6-Wall 2-Family Origin Scorecard: Family A (Diagram-Anchored Structured Code) 3/6 vs Family B (Procedural Self-Echo) 2/6 vs Hybrid 1/6 -> HYBRID_SEMI_PROCEDURAL_DIAGRAM_REFERENCED"),
    (742, 748, "synthesizes", "Feeds Wall 5 (NoTop20 repeat + null O->E affix skew) into 235-Fig Milestone 6-Wall Origin Scorecard"),
    (745, 748, "synthesizes", "Feeds Wall 6 (leaf 2D reliability vs 0/32 Herbal-A 16D visual null) into 235-Fig Milestone 6-Wall Origin Scorecard"),
    (746, 749, "derived_from", "Section-stratified same-leaf R/V 2D coherence holds inside single-plant Herbal_A (n=42, p=0.0139) and Stars (p=0.0497) / Continuous B+S (p=0.0455)"),
    (737, 750, "derived_from", "750-Exp Milestone strict 5..50 freq-matched W_last lock broken down by 6 individual diagram classes: 5/6 classes sig p<0.05 (Lf 5.35, Lc 5.56, Lt 5.71, Ln 2.07, Lz 2.56; NonPharma 4-Class OR=2.32, p=1.1e-8)"),
    (748, 751, "synthesizes", "750-Exp Grand Milestone Hoax7 Hybrid adversarial stress-test vs MS 408: Hoax7 reaches 8/10 text/memory gates (MS408 9/10) yet collapses 0/3 vs MS408 3/3 on untuned physical-anchor walls (Zodiac R2=0.778, Pharma r=+0.462, Unseen Cosmo 0.703)"),
    (736, 751, "derived_from", "Extends Exp736 10-gate Hoax6 showdown with same-line exact stem repeat (Hoax7) plus 3 untuned physical-anchor walls"),
    (749, 752, "derived_from", "Decomposes Herbal-A same-leaf R/V coherence (n=42) into Axis 2 (-l, p=0.0264) + content-stem Jaccard (p=0.0254), while Axis 1 (V:a) is NULL (p=0.206)"),
    (751, 753, "narrows", "Freq-matched non-label control (2000x r=+0.320 vs Pharma @Lf +0.462, z=+1.48 p=0.0705) honestly narrows Wall U2"),
    (751, 754, "derived_from", "Strict LOMO harmonic R2=+0.605 (p=0.0015) and 0-param Solar Declination r=+0.800 (p=0.0018, peak ~Gemini) decisively beat Medieval 4-Element ANOVA (p=0.896 NULL) and Binary Solstice Step (R2=0.315)"),
    (754, 755, "derived_from", "12-fold leave-one-month-out jackknife passes 12/12 (max p=0.0038), while same-page Hand-4 @Cc circular rings are NULL vs Solar Declination (r=+0.246, p=0.442), ruling out global page fatigue"),
    (752, 756, "derived_from", "4-level Herbal-A content-stem Jaccard comparison confirms coherence is specific to Same-Leaf R/V (n=45, p=0.0115), while Facing Spread (p=0.158) and Conjoint Bifolio (p=0.061) are non-significant"),
    (754, 757, "derived_from", "Model showdown + partial correlation: Daylight 45N (R2=0.771, AICc=68.58) and Solar Declination (R2=0.770) beat Linear Drift (R2=0.756, dAICc=+0.73), with Partial r(V:a, SolarDecl | LinearOrder)=+0.650 (p=0.022) vs Linear|SolarDecl NULL (p=0.245)"),
    (755, 758, "derived_from", "Vowel-neutral base audit proves exact same bases (77.4% shared with @Cc) flip V:a +21.5pp Summer vs Winter (6/6 nz, OR=12.0, p=1.3e-7) and +28.0pp @Lz vs @Cc in Summer (OR=8.79, p=4.2e-8) while Winter @Lz==@Cc (OR=1.03, p=1.00 NULL)"),
    (756, 759, "derived_from", "Herbal-A same-leaf R/V sharing is concentrated 5.85x in HerbalA-Exclusive local stems (p=1.1e-5, OR=4.27 p=0.0065, mean df 32.6 vs 37.2 p=0.014), whereas Pharma @Lf bridges are NULL (p=0.208)"),
    (758, 760, "synthesizes", "760-Exp Milestone cross-section V:a dial audit: Zodiac->Prose base r=+0.757 (p=0.011), CurA same-base V:a shifts W_last (+10.5pp, p=4.1e-5), CurB suppresses right qo- (-18.5pp, p=4.0e-5, pos NULL), @L vs Prose OR=2.13 (p=4.9e-9), and folio topic | order is modest (+0.09..+0.18 in 3/4 sections, Balneo NULL)"),
    (759, 761, "narrows", "Removing stems within Lev<=2 of Top-100 common stems collapses Herbal-A R/V HerbalA-Exclusive sharing from 5.37x to 0.00x (0/45 pairs, p=0.643 NULL), proving R/V exclusive sharing consists of local ortho-variants of common stems"),
    (758, 762, "derived_from", "Spatial resolution of Zodiac @Lz: BOTH Outer (r=+0.917, p=2.7e-5) and Inner (r=+0.769, p=0.0034) concentric nymph rings track Solar Declination in lockstep (r=+0.853, diff -1.5pp NULL), while within-month decan slope is NULL (r=-0.396, p=0.203)"),
    (760, 763, "synthesizes", "240-Figure Milestone 6-Dial x 4-Physical-Domain BH-FDR census: ONLY 2/24 cells pass BH-FDR < 0.05 and BOTH are Zodiac @Lz Solar Declination (D1 V:a/V:e r=+0.837 q=0.017; D6 -edy/-ey r=-0.925 q=0.034), while Pharma Lf/Lc (0/6), Balneo Lt/Ln (0/6) & Herbal-A Green (0/6) are ALL NULL"),
    (763, 764, "derived_from", "Zero-edy control proves Zodiac @Lz V:a/(V:a+ey/ee) survives 100% -edy removal (r=+0.832, p=0.0008, 12/12 JK, Same-Base OR=8.36 p=2.6e-5), with all 3 components (V:a +0.875, -ey/-ee -0.839, -edy -0.896) moving independently"),
    (761, 765, "derived_from", "Full Herbal-A content-stem R/V closure: Ranks 31..100 (1.22x, p=0.024) + NonTop100 Lev<=2 (1.84x, p=0.031) account for 100% of R/V sharing while NonTop100 Lev>2 collapses to 0.00x (p=0.643 NULL)"),
    (763, 766, "synthesizes", "17-model Zodiac 12-month showdown: Astronomical 2/2 BH-FDR (Solar Decl +0.837, Daylight +0.795), Medieval Astrology 0/3 NULL, and catches n=12 seasonal collinearity where inverted Latin Signs (r=-0.890) & Hebrew Months (+0.761) also fire"),
    (766, 767, "narrows", "Decouples Exp766 n=12 collinearity: Hebrew|Decl collapses (p=0.202) while Decl|Hebrew survives (p=0.034), and 4/4 non-a/e lexical controls (len & l/r for Latin/Hebrew) are NULL (p=0.41..0.81)"),
    (764, 768, "derived_from", "Strictly non-A/E residual @Lz tokens (31.1%) show 2/6 BH-FDR survivors: Winter also boosts -y_bare (r=-0.782, q=0.016) and non-A/E share (r=-0.685, q=0.042)"),
    (765, 769, "synthesizes", "Whole-MS 3-stratum lexicon audit vs 3-genre Medieval Latin: 90.9% of MS 408 content stems sit inside Top-100 + Lev<=2, leaving S3 (Lev>2) at 9.1% share, 11.7% LOFO (<20% chance) & 0.28% repeat vs Latin S3 63.5% (7.0x), 100.0% LOFO & 6.90% repeat (24.6x)"),
    (769, 770, "derived_from", "770-Exp Milestone length-matched Abjad & Trunc-5 Latin control refutes length confound: at matched 4.2c Lev<=1, MS 408 S3 repeat is 9.9x below Abjad Latin (0.81% vs 8.02%, LOFO 38.8% vs 100.0%)"),
    (768, 771, "refutes", "Unifying all -y endings into AnyY halves Zodiac LOMO R^2 (0.696->0.346) and leaks into @Cc rings (p=0.031), confirming V:a vs V:e is the sharp dial"),
    (770, 772, "synthesizes", "S2 (Lev==1) Top-100 parent co-occurrence audit: MS 408 S2 tokens co-occur with their exact Top-100 1-edit parent on the SAME FOLIO at 4.1x Abjad Latin (+7.20pp, z=+7.19, p=0.0050) and SAME LINE (z=+2.09, p=0.035 vs Latin NULL p=0.139)"),
    (772, 773, "derived_from", "Cross-section & cross-scribe stratification: 5/5 sections positive led by CurA Herbal_A (z=+5.16, p=0.005) & CurB Stars (z=+5.53, p=0.005), and both Hand-1 (z=+5.44) & Hand-3 (z=+5.43) independently"),
    (772, 774, "derived_from", "Frequency-controlled temporal causality: MS 408 Top-100 parent appears BEFORE its S2 (Lev==1) child (+4.01pp above 200x folio shuffle, z=+1.91, p=0.035; 39.7% 1-char insertions) vs Abjad Latin NULL (-0.30pp, p=0.597)"),
    (772, 775, "synthesizes", "775-Exp Milestone zero-leakage reverse-collapse double dissociation: independently collapsing Odd & Even S2->active parent BOOSTS MS 408 blind Odd->Even cosine (+31.2%, p=0.0033) & Top-1 retrieval (2.66%->4.26%, 1.60x) while CRUSHING Abjad Latin Top-1 (32.74%->22.12%, -10.62pp)"),
    (774, 776, "derived_from", "1-char mutation alphabet: +e/+o/+l/+d carry 60.0% of insertions (1.52-1.81x bg) shared across Hand-1 & Hand-3 (r=+0.683, p=0.0025), with top swaps c->s and k->t/f/p"),
    (775, 777, "derived_from", "Zero-leakage radius sweep r=0->1->2 monotonically DOUBLES MS 408 blind Odd->Even Top-1 (2.66%->4.26%->5.32%, 2.00x; cosine +53%, r2>r1 p=0.0011) while CRUSHING Abjad Latin -62.2% (32.74%->12.39%)"),
    (775, 778, "synthesizes", "245-Fig Milestone de-mutated core lexicon audit: de-mutation lifts Currier A<->B r (+0.680->+0.725) & Jacc (0.460->0.471), YET blind within-line interior stem order remains -0.655b vs Abjad Latin +0.861b (1.52-bit chasm)"),
    (776, 779, "derived_from", "S2 1-char mutations target stem edges (78.0% Start/End vs 53.0% uniform) and strongly obey MS 408 L->R char-DAG (73.15% vs 67.04%, z=+8.76, p=0.0050; Bigram z=+20.09), refuting accidental copying slips"),
    (772, 780, "derived_from", "780-Exp Milestone diagram labels L-class audit: Label S2 -> Same-Folio Prose is NULL (p=0.259), whereas Label S2 -> Same-Folio Labels hits +10.34pp (z=+4.66, p=0.0010) with 0/77 S3 repeats; @Lc jars stand out at 51.7% S3"),
    (778, 781, "synthesizes", "Zero-meaning Parent-Mutation Generator Hoax8 passes 5/5 directional Layer-3/4 walls vs MS 408 (Abjad Latin fails 4/5), while its ~4x overshoot on W2/W3 (+31pp vs +7pp) shows MS 408 mixes ~25% local mutations with global/fixed S2"),
    (781, 782, "derived_from", "Hoax8(alpha) sweep calibrates MS 408 local-mutation share to alpha*=0.15-0.25 (Stars 31.5%, Herbal_A 22.0%, Balneo 4.9%; Hand_3 32.0%, Hand_1 22.3%)"),
    (780, 783, "derived_from", "@Lc Pharma jar labels 51.7% S3 survives exact length-matching (vs Prose 24.6% p=0.0010, @Lf 32.5% p=0.0040) yet has 0/15 repeats anywhere in MS 408 (unique elaborated coinages on Herbal_A 4-char cores)"),
    (782, 784, "synthesizes", "Unified 10-wall Layer 1-4 stress-test (MS 408 9/10 vs Calibrated Hoax8 3/10) pinpoints two failure walls: W6 vocabulary explosion (5898 vs 2441, 2.42x) and W9/W10 physical continuity (Herbal_A R/V & Zodiac Solar NULL)"),
    (784, 785, "derived_from", "785-Exp Milestone mutational branching factor: MS 408 spawns 11.11 Lev==1 children/parent (Top-3=61.2%) vs unconstrained Hoax8 19.11 (MW p=1.09e-8), yet retains 27.2% Odd->Even hapax novelty"),
    (782, 786, "narrows", "Resolves Balneo low implied alpha (0.049) as parent-pool saturation (Null 25.9%, PJacc 0.127): on saturation-immune within-folio metrics Balneo ranks #2 behind Stars (LineZ=+2.42, r0->r2 Cos +16.9%, PF +5.17pp)"),
    (785, 787, "synthesizes", "Closed-repertoire Hoax9 vs MS 408 on 10 Layer 1-4 walls (MS 408 10/10 vs Hoax9 5/10): Hoax9 closes W2/W3/W5/W7/W8 and caps V=1886, yet fixed-pool cycling crashes Hapax% (0.5% vs 69.9%) while W9/W10 stay 0/2 unbroken"),
    (785, 788, "derived_from", "MS 408 1,706 stem hapaxes (69.9% of V) sit +4.21pp (z=+6.00, p=0.0050) at Lev==1 from a same-folio active stem, anchoring 2.0x more to Top-100 cores (58.4%) than Abjad Latin (29.6%)"),
    (786, 789, "derived_from", "Folio-length-controlled Currier A vs B comparison: W4 r0->r2 cosine gain is a folio-length effect (+17.8% in 4-folio Herbal_A), whereas W3 Parent-First order is genuinely Currier-B-specific (+5.78pp even in 83-tok chunks vs Herbal_A -1.54pp/-1.09pp)"),
    (787, 790, "synthesizes", "790-Exp Milestone Pitman-Yor Hoax10 hits 6/10 closing W6 (V=2827, Hap=75.8% matching MS 408 2441/69.9%), while W1 exposes Lev==1-only recurrence in MS 408 and physical W9/W10 remain 0/2 unbroken"),
    (789, 791, "derived_from", "Herbal_A front-loads S2 variants on Paragraph Line-0 (23.2% vs Parent 16.8%, OR=1.50, Fisher p=0.0142) while Currier B Line-0 is neutral (p=0.139); removing Line-0 flips Herbal_A Parent-First -1.54pp->+2.29pp"),
    (790, 792, "derived_from", "4-tier recurrence cliff: MS 408 drops 3.42x from S2_L1 (4.10%) to S2_L2 (1.20%, OR=3.52, p=1.16e-6) and hits 0/560 (0.00%) within-folio S3 repeats vs length-matched Abjad Latin 1.23x drop & 6.36% (153/2404) S3 repeats"),
    (790, 793, "synthesizes", "250-Figure Grand Milestone Hoax11 vs MS 408 (5/10 vs 10/10): isolates W4 unique folio-core signatures (2.00x vs 1.02x) and physical W9 Herbal_A R/V (p=0.418) & W10 Zodiac Solar (r=-0.125) as the irreducible core"),
    (793, 794, "derived_from", "Dissects W4 folio-signature core parents: within-section Odd->Even Top-3 TF-IDF signatures persist at 22.0% vs 13.6% (+8.4pp, z=+3.26, p=0.0020), led by Stars (+26.3pp) & Herbal_A (+6.8pp)"),
    (792, 795, "derived_from", "Exhaustive audit of 15 cross-folio S3 & 14 repeated S2_L2 stems: 0/15 Same-Leaf R/V, 0/15 Diagram Labels; mostly long Line-0 p-/t- headers (pchdair, psheol), not hidden botanical cribs"),
    (745, 796, "synthesizes", "Even after r=2 de-mutation, Scribe-1 Herbal_A (n=87) shows 0/240 BH-FDR links to 16D visuals (Mantel perm p=0.915, R/V vis-vs-text p=0.399 NULL), proving Herbal_A R/V sharing is codicological/session continuity"),
    (764, 797, "derived_from", "Both independent Zodiac @Lz dials peak at 84.3 deg & 84.8 deg (0.5 deg agreement, ~5.5 deg pre-Solstice); Solar Declination/Daylight 45N-50N (LOO R^2=+0.698) decisively beat Galenic Heat (+0.436), Ambient Weather (+0.323) & Julian Days (NULL)"),
    (794, 798, "derived_from", "Stars Q20 (n=25 fols, 292 paras) locks BOTH Zodiac dials at folio level (V:a O->E r=+0.832, Para ANOVA F=7.08 p=9.6e-18, eta2=0.389), coupling directly to #1 W4 signature 'ched' (-edy r=+0.583, p=0.0022) & 'ksh' (V:a r=+0.448)"),
    (793, 799, "synthesizes", "15th-century pen-and-paper instrument showdown (MS 408 6/6): #1 Concentric 3-Ring Volvelle (f57v/Llull, 108 entries, 1 sheet) wins 5/6 PASS over Notarial Shorthand (3/6, S3=24.7%) & Polygraphic Column Table (1/6 FALSIFIED, Ord=+2.42b)"),
    (799, 800, "derived_from", "800-Exp Grand Milestone f57v physical 4-ring volvelle audit: Ring 2 (4x13) hits 92.3% lag-13 periodicity (z=+25.09) yet lacks 'e' (p=0.34), whereas Ring 4 tracks Exp776 +e/+o/+l/+d insertions (r=+0.609, p=0.0012)"),
    (798, 801, "derived_from", "Solstice plane projection (z(D1)-z(D6), r=+0.849): Stars 25 folios split BIMODALLY (Ashman D=6.87, dBIC=+7.48) and all 6 label classes align cleanly from Dry Pharma @Lc/@Lf (+1.38/+1.36) to Celestial @Lz/@Ls (-0.64/-0.69) to Wet Balneo @Lt/@Ln (-4.13/-5.86)"),
    (797, 802, "synthesizes", "5,000x token-bootstrap phase CI of Zodiac @Lz: Joint Solstice peak=84.5 deg, 95% CI [72.8, 96.9] deg (SE=6.2 deg) — consistent with Tropical Zodiac Solstice (90 deg, p=0.37), rejecting Galenic Heat (p=0.0002), Weather (p=0.0002) & 1420 Julian June 12 (p=0.043)"),
    (801, 803, "derived_from", "Dissects Exp801 bimodal Stars split (D=6.87): cleanly separates Quire-8 f58r/f58v (S_sol=+0.89/+0.44, right beside f57v) from ALL 23 Quire-20 Stars folios (mean -3.43) within the SAME Hand 3 (24/25); Recto/Verso NULL (p=0.221); Winter stems ched/eed/chd (r=-0.54..-0.44)"),
    (801, 804, "derived_from", "Strict within-scribe control proves D1(V:a) Dry/Summer vs Wet/Winter polarity passes 4/5 contrasts across ALL 4 hands (H1 p=4.8e-6, H2 p=7.5e-36, H3 p=2.1e-9, H4 p=1.6e-10) — NOT a scribe artifact"),
    (800, 805, "refutes", "805-Exp Milestone operational word-generation test falsifies literal f57v 4-ring wheel as a direct char-concatenation word generator (WordCov NULL vs freq-matched null z=+0.08..+0.85, p=0.19..0.51; BigramCov worse than random 47.5% vs 95.3%, z=-12.12)"),
    (803, 806, "derived_from", "Forensic bridge audit of Quire-8 f58r/f58v (Hand 3, Currier A, D1 V:a=85.2%, D6 -edy=7.5%) proves direct word/stem bridging to physical neighbor f57v (WordHit 14.80% vs Q20 8.52%, OR=1.87, p=6.2e-8; StemHit 46.27% vs 37.26%, OR=1.45, p=1.3e-6)"),
    (804, 807, "derived_from", "Same-base within-scribe D1(V:a) flip audit: holding BOTH scribe and vowel-neutral base constant, H1 (15/16, CMH OR=59.46, p=3.9e-4) and H3 (55/67, OR=5.87, p=7.7e-9; HB vs Q20 OR=2.75, p=1.2e-5) flip exact same bases, whereas H2 Balneo is NULL (OR=1.10, p=0.458 — vocab turnover)"),
    (805, 808, "synthesizes", "255-Fig Milestone: f57v R2 (4x13) has 11/13 4/4-invariant slots + clean 2-hemicycle [f,f,p,p] split at Slot #9 beside R3=30; meanwhile a zero-leakage 1-sheet 108-entry Morpheme-Slot 3-Ring Volvelle (18Pre x 72Stem x 18Suf) covers 82.02% of blind Even prose (z=+32.44) & 99.35% of bigrams"),
    (806, 809, "derived_from", "Ring-by-ring f57v bridge & full Quire-8 scan: Outer Ring 1 (54 tokens) drives the f58r/f58v bridge (OR=2.06, p=2.4e-8; stems OR=1.49, p=5.3e-7), beating other Quire-8 folios (14.80% vs 10.00%, p=0.011) and peaking on f58v (16.35% words / 51.21% stems)"),
    (807, 810, "derived_from", "Cross-scribe same-base flippers atlas: Hand 1 (@Lf/@Lc vs Herbal_A) and Hand 3 (f58r/v vs Q20) flip exact same bases in lockstep (Spearman r=+0.7171, p=0.0008), led by universal 4/4 flippers #1 otV (720t, Zod +42.9pp) & #2 okV (711t, Zod +40.0pp) with -ar always up & -edy/-ey down"),
    (808, 811, "synthesizes", "810-Exp Milestone unsupervised 108-entry volvelle showdown: MS408 (81.88% / CurB 84.33% at 4.8-5.0c) crushes ALL 4 full European languages (Macer 39.69%, Celsus 47.41%, Apicius 52.63%, Old Italian 66.91%), while shorter 3.58c Abjad Latin also reaches 81.10% at K108 (MS408 leads K54 64.29% vs 53.15%)"),
    (809, 812, "derived_from", "Exact f57v Ring-1 word inventory in f58r/v: 13/33 Ring-1 types cross into f58r/v led by ar (OR=2.67), okal (OR=5.12, p=2.8e-6), dal (OR=6.44, p=1.0e-5) with 91.5% D1(V:a) purity; f58r/v ranks #1 codex-wide (11.87%)"),
    (810, 813, "derived_from", "Direct astronomical & section test of otV/okV: ot-/ok- ALONE tracks 12-month Solar Declination (r=+0.592, p=0.0424) while prose ot- vs ok- dissociates massively (chi2=101.0, p=6.2e-21, Pharma 78.6% ok- vs Hand-1 Herbal_A 52.4% ot-)"),
    (811, 814, "synthesizes", "Strict len==5 exact-length-matched 108-entry volvelle & zero-shot OOV recall showdown: collapses Abjad Latin K108 to 56.0-58.7% while MS408 hits 93.3% CurB / 91.0% All, and MS408 OOV combinatorial recall hits 63.32% vs Abjad Celsus 29.95% (OR=4.04, p=3.68e-21) & Full Latin 16-18%"),
    (813, 815, "derived_from", "Within-Hand-1 same-stem control: 27/31 (87.1%) shared stems flip ot-X (Herbal_A) -> ok-X (Pharma) (+28.0pp, CMH OR=4.09, p=5.31e-10, Wilc p=7.83e-5; 13/16 Pharma folios >50%, MW p=9.57e-5), isolating a 2nd productive same-stem prefix dial"),
    (813, 816, "derived_from", "Complete 5-prefix (ot/ok/ch/sh/qo) x Zodiac 12m x 6-label x 5-prose map: ot- internal V:a alone tracks 12m Solar Declination (r=+0.698, p=0.0366); labels are 70-93% ot-/ok- (chi2=40.65, p=4.1e-3); prose chi2=1089.1 (p=9.0e-222)"),
    (814, 817, "synthesizes", "815-Exp Milestone full-spectrum L=3..8 exact-length-matched 108-entry volvelle showdown & 1-sheet blueprint: MS408 CurB wins ALL 5 non-trivial lengths (L=4..8) on OOV recall (L6 30.9% vs Abjad 15.3%, p=2.78e-7; 8.4x-17.4x Latin at L=6..8) with 81.03% all-length blind Even coverage"),
    (815, 818, "derived_from", "Cross-scribe same-stem ok-X <-> ot-X audit proves ALL 3 major prose scribes independently operate this 2nd productive prefix dial: H1 (87.1%, p=5.3e-10), H2 (Herbal_B vs Balneo 26/29=89.7%, CMH OR=2.38, p=1.8e-6) & H3 (f58r/v vs Q20 71.4%, p=0.012)"),
    (817, 819, "derived_from", "Anatomy of unsupervised Odd-prose 108-entry volvelle rings: Ring 1 automatically recovers 5/5 canonical thematic prefixes (ot/ok/ch/sh/qo) and achieves zero-shot diagram coverage of 74.4% f58r/v, 73.4% @Ln, 71.4% Zodiac @Cc & 67.6% f57v Ring 1, vs ONLY 8.3% @Lc Jars"),
    (817, 820, "synthesizes", "820-Exp Grand Milestone 7-pillar mechanistic synthesis: 15c 1-Sheet 108-Entry Morpheme Volvelle + 2 Diagram Dials (D1 V:a/V:e + D2 ok-/ot-) scores 7/7 PASS matching MS 408 (7/7), while Abjad Latin, Full Latin/Italian, Polygraphic Table & Literal f57v Char-Wheel all fail 1/7"),
    (819, 821, "derived_from", "Outside-108-volvelle tail & @Lc jar dissection: 75.0% of blind Even outside tail is within Lev==1 of the 108-entry wheel (95.42% total <=Lev1, 9x p/f gallows enrichment), whereas @Lc Pharma Jars stay 91.67% outside even under exact length-matched controls (+45.92pp p=0.0005 vs Even, +15.97pp p=0.0050 vs @Lf)"),
    (818, 822, "derived_from", "Orthogonal 2x2 (D1 V:a/V:e x D2 ok-/ot-) plane across 13 domains & 122 folios: genuinely orthogonal (r=-0.313 p=0.297; folios r=-0.133 p=0.145), matching T1 Medieval Botanical-Compounding Matrix (Joint r=+0.667, Y r=+0.839, perm p=0.0006) while rejecting T2 Galenic Hot/Cold (p=0.234) & T3 1D Currier-A/B Null (p=0.068)"),
    (820, 823, "synthesizes", "260-Fig Grand Milestone 14th-15th c. European Volvelle Archetype Showdown: confronting 4 historical archetypes on MS 408's 7 empirical constraints crowns Hybrid Llullian-Computus Medical Volvelle (7/7 PASS) over pure Llull (4/7), pure Computus (3/7), 72-Decan (1/7) & Alberti 1467 Cipher Disk (0/7)"),
    (821, 824, "derived_from", "1-edit extension grammar of the 75.0% outside-volvelle tail: 68.9% INS led by +o/+e/+l/+d matching Exp776 (r=+0.759, p=2.6e-4), shared across all 3 scribes (H1-H3 r=+0.75..+0.87, p<=3.2e-4), while Line-0 adds p/f headers (31.3% vs 10.9%, OR=3.75, p=5.0e-16)"),
    (822, 825, "derived_from", "825-Exp Milestone folio-level 2x2 Botanical-Compounding map: BOTH Hand-1 (Pharma vs Herbal_A: D1 p=3.5e-5, D2 p=3.0e-5) and Hand-2 (Herbal_B vs Balneo: D1 p=2.9e-4, D2 p=2.8e-3) separate cleanly on BOTH axes at individual folio level, while Zodiac D1 tracks Declination (r=+0.796, p=0.0034) and Balneo D1/D2 stay orthogonal (p=0.37)"),
    (823, 826, "synthesizes", "Constructive pen-and-paper simulation of V5 Hybrid Llullian-Computus Medical Volvelle (1 sheet: 18x72x18 + 1-edit extension + D1/D2 dials generating 174 synthetic folios) passes ALL 8/8 blind quantitative gates (L5 OOV 71.6%, L6 OOV 58.1%, <=L1 100%, Zod r=+0.882, 2x2 Joint r=+0.941, CMH OR=5.43, Wrap 0%, S3 0%)"),
    (824, 827, "derived_from", "Final 4.58% Lev>=2 residual & @Lc compound dissection: 66.0% (498/755) are 2-part wheel compounds from the exact same 108-entry wheel (vs 5.7% char-null, z=+75.97, p=0.0050), lifting blind Even coverage to 98.44% and @Lc Jars to 72.2% (94.0% codex hapax, 0.27% wf repeat, Line-0 OR=2.68)"),
    (825, 828, "derived_from", "72 core Ring-2 stem operational catalog on orthogonal 2x2 plane: blind Odd->Even D1(V:a%) r=+0.9362 (p=3.5e-26) and (Pharma+HB)% r=+0.6616 (p=6.1e-10) with 100% stem-level D1/D2 orthogonality (r=+0.075, p=0.78)"),
    (823, 829, "synthesizes", "Direct physical astronomical diagram count confrontation vs 15th-century European Folding Medical Almanacs: 18/19 (94.7%) counts across f57v (52/30), Astro f67-f70 (12/12/23/28) & Zodiac 12/12 (100% {15,28-30}) hit canonical 15c integers {12,15,24,28-30,52} within +/-1 (vs 36.5% null, p=0.0001)"),
    (827, 830, "derived_from", "830-Exp Milestone final 1.56% (257-token) residual dissection: 88.7% (228/257) sit at Lev==1 from a 2-part wheel compound (vs 35.1% char-null, z=+22.47, p=0.0164), lifting 1-sheet 108-entry wheel reach to 99.82% (only 29 unexplained types) and @Lc Jars to 91.7% (96.9% hapax, 0/257 wf rep, p/f OR=14.87 p=6.5e-70)"),
    (829, 831, "derived_from", "Astro f67-f70, f57v & Rosettes (<fRos>, n=509) on orthogonal 2x2 plane: Astro Labels (D1=78.6%), f57v (76.0%) & <fRos> (74.7%) share the Dry/Celestial pole & 81.6-92.8% <=L1 wheel reach, while Astro Rings flip to 49.0% D1 (Astro vs Cosmo+fRos D1 OR=0.66, p=1.85e-4)"),
    (829, 832, "synthesizes", "8-feature quantitative confrontation vs 5 documented 14th-15th c. European manuscript traditions: York Barber-Surgeons Vademecum (5/8), Ramon Llull Ars Brevis (4/8), Nicholas of Lynn / John Somer (3/8), Macer Herbals (2/8), and ONLY their early-15c Hybrid Vademecum x Llullian Volvelle satisfies all 8/8"),
    (830, 833, "derived_from", "Exhaustive audit of final 29 unexplained blind Even types (0.18%): 29/29 (100%) codex hapaxes (mean len 8.52c, 48.3% p/f), 7/29 are 3-part wheel compounds lifting 1-sheet wheel reach to 99.87%, and 0/29 exact matches against 26,743 Latin/Italian words"),
    (831, 834, "derived_from", "Same-base audit of Astro f67-f70 Labels (78.6% D1) vs Rings (49.0% D1, OR=3.82, p=3.68e-6): 4/4 (100%) non-zero shared bases flip positive (CMH p=0.00232), led by the exact same universal flippers okV (100% vs 22.2%), otVy (100% vs 12.5%) & otV (100% vs 33.3%)"),
    (832, 835, "synthesizes", "835-Exp Milestone 15th-century workshop physical & cognitive economy audit (~37,000 words, 4-5 hands): 1-Sheet Hybrid Vademecum x 108-Entry Volvelle (1 sheet ~20cm, ~41h) scores 6/6 PASS vs Artificial Language (2/6, 40 sheets), Latin Nomenclator (2/6, 20 sheets) & Freehand Gibberish (1/6)"),
    (834, 836, "derived_from", "Cross-codex 5-stratum meta-audit of universal otV & okV switch (H1, H3 f58, H3 HB, H4 Zodiac, Astro f67-70): 10/10 positive, ot- CMH OR=4.38 (p=3.45e-8), ok- CMH OR=5.11 (p=8.21e-12), Combined OR=4.79 & 10-suffix conversion lockstep r=+0.9758 (p=1.4e-6)"),
    (829, 837, "derived_from", "Forensic decomposition of f67r2 (sole Exp829 outlier = 39): splits cleanly into 12 @Ls sector/moon-face labels + 27 @L0 lunar sidereal labels (28-1), lifting MS 408's 15c Medical Almanac astronomical count match to 19/19 (100.0%)"),
    (835, 838, "synthesizes", "265-Fig Milestone 1-sheet volvelle Pareto knee sweep (K=36..144): pinpoints exact Pareto optimal knee at K*=108 (18x72x18, 95.68% <=L1, diminishing returns <1.0pp/+18 beyond) while beating Abjad Celsus Latin by +27.2pp..+45.2pp at EVERY K"),
    (837, 839, "derived_from", "f67r2 12-sector clockwise harmonic D1 wave test: azimuthally uniform (R^2=0.424, perm p=0.077 NULL; L:Ls 100% D1, L:L0 100% D2 ok-), confirming the strong tropical solstice sine wave is Zodiac-specific"),
    (838, 840, "derived_from", "840-Exp Grand Milestone Leave-One-Scribe-Out (LOSO) single K*=108 volvelle transfer across all 5 Davis scribes: 5/5 unseen scribes hit 90.73-96.35% <=L1 (mean 93.84%) & 95.92-98.75% +2-Part (mean 97.49%), and 1-scribe H1 (CurA) covers unseen H2 (CurB) at 94.66% <=L1 / 97.87% +2-Part"),
    (840, 841, "synthesizes", "840-Exp Grand Milestone 10-pillar Track A+B synthesis: 10/10 empirical pillars verified across 841 experiments (19/19 almanac counts, 84.5 deg solstice, 2x2 botanical-compounding, K*=108 knee, 99.87% reach, 5/5 LOSO sharing, 8/8 live V5 sim), with 0 historical plaintext words claimed"),
    (840, 842, "derived_from", "Ring-by-ring H1/H2/H3 K*=108 overlap: H2∩H3 share 17/18 prefixes (p=2.0e-33) & 17/18 suffixes (p=2.9e-33), while 3-way invariant core (14x41x13=68 slots) covers 60.8-67.8% exact, isolating CurA-only [chy,hol,hor,o,or] vs CurB-only [ain,al,edy,eey]"),
    (834, 843, "derived_from", "Astro lunar/solar f68-f69 folio & layer audit: Labels sit at the Dry Label Pole (D1=72.3%) vs Circular Rings (40.4%, OR=3.86, p=1.23e-4) and Non-Labels (44.9%, p=5.52e-4), replicating the Astro/f57v/fRos Dry Label Pole"),
    (838, 844, "synthesizes", "18x72x18 ring cardinality & entropy vs 15c Vademecum & Celsus Latin (N=38,190): MS 408 R2=6.83b (2^H=113.5, top-72=78.8%) is 6.0x tighter (-2.58b/+30.37pp) than Celsus Latin (9.40b, 2^H=676.5, top-72=48.4%), with concentric volvelle signature I(R1;R3)=0.38b << I(R1;R2)=1.73b, I(R2;R3)=2.09b"),
    (842, 845, "derived_from", "845-Exp Milestone 68-slot invariant core preservation: stripping 100% of scribe-specific peripheral slots preserves folio D1 (r=+0.9467, p=8.2e-102), D2 (r=+0.9358, p=9.8e-66), H1 Pharma vs HA (p=3.2e-5) & Zodiac 12m Solar Declination (r=+0.636, p=0.026)"),
    (843, 846, "synthesizes", "Unified all-circular-diagrams Dry Label Pole meta-audit (Astro f67/f70, Lunar f68-69, Zodiac Summer/Winter, f57v, <fRos>): pooled 4-stratum CMH OR=2.502 (p=7.31e-11; Labels 77.4% vs Rings 57.3%), with Zodiac Winter flipping NULL (p=0.399) and f57v/fRos at 75-76%"),
    (844, 847, "synthesizes", "845-Exp Milestone V5 concentric 108-entry volvelle 7D entropy & MI showdown: R1<-R2->R3 (ZERO direct R1<->R3 link) reproduces MS 408 I(R1;R3)=0.38b vs 0.38b EXACTLY (d7D=0.361), beating Celsus Latin (1.004, 2.78x), Uncoupled Product (1.540, 4.27x) & Random Bag (1.812, 5.02x)"),
    (847, 848, "derived_from", "41 invariant Ring-2 stems hub-conditioning entropy audit: cross-scribe replication of stem hub flexibility across H1/H2/H3 (H2 vs H3 r=+0.9094, p=2.78e-15; H1 vs H3 r=+0.7326; H1 vs H2 r=+0.7135), cleanly separating 5 Locked Dials (<3b) from 16 Free Hubs (>=4.5b)"),
    (846, 849, "derived_from", "Complete 12-stratum codex-wide physical diagram D1 x D2 atlas (circular + non-circular): D1 & D2 orthogonal (r=+0.203, p=0.527); Pharma @Lf (90.6%) > Balneo (77.9%, p=0.027); codex-wide ALL Physical Labels lock Dry (80.6%) vs Prose (56.4%, OR=3.21, p=8.76e-32)"),
    (848, 850, "synthesizes", "850-Exp Grand Milestone complete machine-readable 108-slot (18x72x18) physical volvelle blueprint & 12/12 Track A+B grand scorecard (Core=67, CurB=16, CurA=5, Ext=20; 0 historical plaintext words claimed across all 850 experiments)"),
    (850, 851, "derived_from", "108-slot blueprint left-to-right line-position mapping: ALL 3 rings carry blind Odd->Even-replicated line-position gradients (R1 r=+0.884 p=1.1e-6, R2 r=+0.626 p=4.2e-9 eta2=5.18%, R3 r=+0.905 p=2.5e-7)"),
    (849, 852, "derived_from", "Bound codex Q1..Q20 D1 x D2 dial reset trajectory: BOTH D1 (1.47x, p=0.0138) & D2 (1.51x, p=0.00485) jump sharply at section boundaries while staying smooth across same-section quire boundaries (p=0.14-0.18 NS)"),
    (851, 853, "synthesizes", "270-Fig Grand Milestone physical 15c concentric 108-slot (18x72x18) volvelle operating specification & visual concentric wheel diagram (Fig. 270; 4-step pen-and-paper manual; 0 plaintext words claimed)"),
    (851, 854, "derived_from", "3x3 adjacent-word ring-transition domino & line-wrap reset audit: #1 R3(t)->R1(t+1) seam dominates (+0.1540b, z=+275.34, 1.87x R2->R2) and collapses to 8.7% retention at line wraps"),
    (852, 855, "derived_from", "160-folio 4-quadrant D1 x D2 extreme outlier codicology audit: D1 & D2 orthogonal (r=-0.089, p=0.264), 6-Sec x 4-Quad chi2=80.80 (p=4.99e-11, V=0.410), surfacing same-leaf pairs f40r/v (Q1) and f102r2/v2 (Q3)"),
    (850, 856, "synthesizes", "855-Exp Milestone Layer-3->Layer-4 bilingual crib power curve on 41 invariant stems (2000x MC): k=3 has 16.3% false p<1e-4, whereas k*=10 clean cribs hit 81.8% power (p<0.01, AUROC 0.991) and k*=20 hit 91.3% decisive power (p<1e-4, AUROC 1.000; 0 plaintext words claimed)"),
    (855, 857, "derived_from", "Same-leaf R<->V vs facing-spread dial audit: D1 is strongly leaf/quire-coherent (within-sec r=+0.674, p=2.1e-12), whereas D2 varies page-by-page within each section (r=+0.183, p=0.207 NULL)"),
    (854, 858, "derived_from", "Cross-scribe 18x18 R3(t)->R1(t+1) seam domino matrix: H2 vs H3 r=+0.8141 (p=1.43e-58), H1 vs H2 r=+0.6132 (p=2.6e-24), H1 vs H3 r=+0.5873 (p=2.0e-21); 122/203 (60.1%) shared cells 100% unanimous across H1/H2/H3"),
    (855, 859, "synthesizes", "Zero-shot 108-slot volvelle parse of 6 extreme quadrant exemplar folios (f40r/v, f22v, f102r2/v2, f85r2): Mean <=L1=95.37%, Mean +2-Part=97.95% (f40r 100.0%, 0/102 unexp!) & 6/6 positive R3->R1 seam compliance (z=+3.13..+5.80)"),
    (858, 860, "synthesizes", "860-Exp Milestone unified V5 Concentric + 18x18 Seam simulation: passes 5/5 joint Within+Between gates (H2=5.81b, MI(1;3)=0.35b, Within-Line R3->R1=+0.1426b z=+291.5 vs MS408 +0.1539b z=+289.8, Wrap 5.1% p=0.082 NULL)"),
    (857, 861, "derived_from", "Within-section page-by-page D2 (ok-/ot-) layout/header driver audit across Herbal_A (38f), Balneo (17f) & Stars (24f): 0/18 covariates survive BH-FDR < 0.05 (min q=0.160), proving page-level D2 is an independent dial"),
    (860, 862, "synthesizes", "1,500-Test Grand Milestone cross-family FDR & epistemic audit: 1,502 primary tests (1,067 positive + 435 honest nulls) with 96.8-100.0% Global BH-FDR survival across ALL 5 families (97.84% overall, 98.13% family, 20/20 Frozen Core; 0 plaintext words claimed)"),
    (860, 863, "derived_from", "Blind Even-quire MDL compression audit: 108-slot volvelle (3.67x fewer params) saves +12,567.1 net MDL bits vs Flat Lexicon; M2+Seam beats M1 raw CE on 7/7 Even quires (Wilcoxon p=0.0078)"),
    (858, 864, "derived_from", "Zero-shot transfer of prose-only 108-slot wheel & R3->R1 seam to ALL 65 Circular Rings (1,812 tokens): <=L1=92.2%, +2P=96.9%, Within-Ring Seam z=+11.71 (p=0.0020 across 4/4 groups; f57v 98.8%; closure NULL z=-0.13)"),
    (860, 865, "synthesizes", "865-Exp Milestone 4-transcriber 3-alphabet replication (ZL, IT, FG-FSG, CD-Currier): non-EVA FSG (97.28% <=L1, top-72=84.3%, z=+235.8) & Currier (96.12%, top-72=83.9%, z=+84.7) BEAT EVA, refuting EVA artifacts"),
    (865, 866, "derived_from", "Cross-alphabet Pareto knee sweep (K=36..144): ALL 4/4 transliterations (ZL3b, IT2a, non-EVA FG2a-FSG, non-EVA CD2a-Currier) hit the EXACT same Pareto optimal knee K*=108"),
    (865, 867, "derived_from", "Cross-transcriber & non-EVA FSG Track-A replication: IT2a Zodiac r=+0.643 (p=0.024) & Circular OR=2.48 (p=2.0e-10); FSG Herbal vs Balneo OR=3.33 (p=5.1e-144) & FSG vs ZL folio concordance D1 r=+0.954 (200f) / D2 r=+0.775 (133f)"),
    (866, 868, "synthesizes", "275-Fig Milestone 8/8 Alphabet-Invariant Track A+B convergence matrix across 4 historical transliterations & 3 distinct alphabets (ZL, IT, FSG, Currier; 0 plaintext words claimed)"),
    (865, 869, "derived_from", "1-sheet K*=108 volvelle vs 3 classic 15c-16c historical ciphers (Alberti 1467, Vigenere, 15c Homophonic) on Celsus Latin: MS 408 passes 5/5 5D gates vs 0/4 controls/ciphers (max 2/5)"),
    (849, 870, "derived_from", "870-Exp Milestone 108-slot volvelle sector specialization audit (Class L Labels vs Class P Prose): 45/108 BH-FDR significant slots, cleanly separating 15 Label-Specialized (ot/ok/eos/ol/al) vs 27 Prose-Specialized (qok/qo/ka/ta/in/edy) sectors"),
    (869, 871, "synthesizes", "870-Exp Milestone standalone 8-gate core Track A+B verification checkpoint (8/8 PASS) with explicit Layer-4 epistemic boundary (0 plaintext words claimed, k*=10..20 cribs required)"),
    (870, 872, "derived_from", "6 Physical Label Classes x 15 Label-Specialized volvelle slots (chi2=119.24, p=2.2e-4): 14/15 slots are shared across Circular & Non-Circular diagrams (R1:s is the sole Non-Circular marker OR=0.08)"),
    (869, 873, "derived_from", "15c syllabic/morphemic instrument 5D ablation: Open-Class Celsus Latin mapped onto MS 408's exact 18x72x18 glyphs still fails 0/5 gates (74.99% <=L1) whereas Closed-72 + 1-Line Reset + Seam passes 5/5 (99.83%)"),
    (870, 874, "derived_from", "Physical circular ordering audit of R1 (18) & R3 (18): blind Odd->Even seam circle is strongly reproducible (R1 r=+0.781, R3 r=+0.560, p=0.001) yet strictly orthogonal to Label-vs-Prose specialization (p=0.56/0.39 NULL)"),
    (872, 875, "derived_from", "875-Exp Milestone codex-wide anatomy of R1:s: universal Line-Initial (W_0 OR=6.84, p=2.1e-144) & Same-Stem Dry-Pole (86.4% vs 51.8%, OR=5.92, p=2.0e-56) opener while prose Bot==Baln+St (p=0.89 NULL)"),
    (873, 876, "derived_from", "Closed-72 Ring-2 stem functional cluster sweep (K=2..12): peaks sharply at K*=4 (Silhouette=0.2685 = 2.18x Celsus Latin 0.1232, blind Odd->Even ARI=+0.2594, p=0.0020)"),
    (874, 877, "synthesizes", "875-Exp Milestone blind rotational-cost audit on reconstructed 108-slot concentric volvelle: Odd-trained wheel saves -11.08 deg on 15,983 blind Even transitions (78.85 vs 89.93 deg null, z=-2.73, p=0.0005, 0/2000 beat; 60.0% <=90 deg)"),
    (876, 878, "derived_from", "Functional & 2x2-plane anatomy of K*=4 closed-72 stem clusters (Sec p<1e-300, D1 p=8.1e-175, Lab/Prs p=3.5e-29): C1 Closer (WL=70.2%), C2 Core (39 stems), C3 Opener (W0=27.5% Herbal_A), C4 LabelHub (Lab=4.34% = 3x Core)"),
    (877, 879, "derived_from", "5/5 LOSO Davis scribe & non-EVA FG2a-FSG replication of blind wheel rotation saving: ALL 5/5 scribes pass (H1 -8.2 deg p=0.026 .. H2 -15.7 deg p=0.001) & non-EVA FSG beats EVA (-15.37 deg, z=-4.00, p=0.0010, <=90d=62.5%)"),
    (879, 880, "synthesizes", "880-Exp Grand Milestone 10/10 master falsification & confirmation audit (4/4 alternatives refuted + 6/6 Track A+B core pillars confirmed; 0 plaintext words claimed)"),
    (849, 881, "narrows", "[Hole L2-1] Pharma f88r-f102v Same-Block Label->Prose 1-to-1 test: exact-word (1.85% vs 4.09%, p=0.985) & L->R order (r=+0.099) are NULL; weak peeled-stem overlap (+3.83pp, p=0.018)"),
    (854, 882, "refutes", "[Hole L3-2] Mid-line illustration collision (<->, n=596) refutes passive continuous Vorlage copying: seam resets to 0.5% (p=0.471), pre-gap shrinks (4.359c vs 4.963c p=1.1e-16) with -y_bare 23.15% (OR=2.39), post-gap W0 surges 3.89x (p=4.6e-16)"),
    (869, 883, "refutes", "[Hole L3-1] 4-mechanism discriminative elimination: M1 Memoryless Table fails D2 (1.87 vs 0.24), M2 Self-Citation fails D1 (+16.1pp vs +2.5pp), M3 Cardan Grille fails D3 (0.22 vs 0.88); M4 Latin matches D2/D3 (0.26/0.91) but misses D1 (+0.15pp)"),
    (881, 884, "derived_from", "[Hole L2-1 Resolution] Pharma label->prose stem overlap survives dropping Top-20 (1.61x, p=0.036; folio 1.45x p=0.007) & Top-50 rare stems (1.97x, p=0.048; CurA-only folio 1.65x p=0.016)"),
    (882, 885, "derived_from", "[Hole L3-2 Deepening] Mid-line drawing gaps (<->) cut Left-vs-Right stem continuity in half vs unbroken lines (49.6% retention, p=0.0383; boundary same-stem 4.18% vs 6.44%)"),
    (883, 886, "derived_from", "[Hole L3-1 Resolution] MS 408 adjacent-line Lev=1 echo is 64.9% 1-char stem mutation (+1.81pp z=+6.35) + 35.1% same-stem inflection (+0.98pp z=+4.88), BOTH dropping to zero at paragraph breaks (z=-0.75/-0.51)"),
    (884, 887, "derived_from", "[Hole L2-1 Deepening] 11/12 (91.7%) Pharma rare matched stems also appear in Herbal-A (OR=27.66, p=2.5e-5), spanning mean 5.55 folios (general botanical terms, not 1:1 species)"),
    (882, 888, "derived_from", "[Hole L2-2] Herbal-A P0_w0 paragraph openers carry 64.89% folio-specific (<=3f) stems (OR=18.20, p=2.2e-38; Unique 1f OR=20.38); drawing-touching PreGap len>=5 OR=2.58 (p=9.1e-8)"),
    (797, 889, "narrows", "[Hole L2-3 Honest Self-Correction] Zodiac page 1 (Pisces f70v2=96.0%) does NOT wrap back down to Winter (41.2%); Linear Order (R2=0.734) ties SolarDecl (0.726) while same-page @Cc rings show zero drift (r=+0.084)"),
    (888, 890, "derived_from", "[Hole L2-2 Resolution] After stripping ALL p/f/t/k gallows, 25.53% of Herbal-A P0_w0 still carry folio-specific cores (OR=6.54, p=5.4e-11) without echoing in own-page body (p=0.37 NULL)"),
    (884, 891, "derived_from", "[Hole L2-3 Balneo] Clean NULL: Balneo label->prose bridge (p=0.26-0.35) and figure-count x prose (0/15 BH-FDR, min q=0.565) show zero local correspondence"),
    (886, 892, "derived_from", "[Hole L3-1 Deepening] Line 0 is a separate header register (zero/negative Lev=1 echo into Body L1..L5+, z=-0.66..-7.24), whereas Body Lines (L1->L2..L5+) roll a local 1-line echo (+2.97..+5.17pp)"),
    (890, 893, "derived_from", "[Hole L4-1] Herbal-A 24 gallows-free folio-specific P0_w0 headings (7.62c) break MS 408 standard 3-part grammar (<=L1=8.3% vs 83.8%, BPC +1.216 b/ch), whereas Pharma rare bridge words are standard (92.9%)"),
    (892, 894, "synthesizes", "[Hole L3-1 Resolution] Two-Stage M5 process (independent Line-0 header + topic-scoped body with mild 1-line echo) simultaneously matches D2=0.250 vs 0.243, D3=0.888 vs 0.878, L0->Body=-3.18 vs -2.79pp & CrossPara=-1.76 vs -2.64pp"),
    (893, 895, "derived_from", "[Hole L4-2] f116v inline 'sheey' is an everyday MS 408 word (148x across 79 folios) & 'oror' occurs 6x line-finally; Top-25 alien recurring words are NOT enriched in Labels (p=1.00)"),
    (893, 896, "derived_from", "[Hole L4-1] All 24 rare Herbal-A P0_w0 words are 100% Voynich glyphs stretched into ornate openers (29.2% attested 2-word split vs 71.4% long interior, OR=0.16)"),
    (893, 897, "refutes", "[Hole L4-1 Cross-Section Control] Refutes plant-only title hypothesis for P0_w0: non-plant Stars (+0.780b, OR=6.07) & Balneo (+0.595b, OR=4.98) show the exact same P0_w0 grammar break as Herbal-A (+0.769b, OR=6.54)"),
    (895, 898, "derived_from", "[Hole L4-2] MS 408 Top-12 high-frequency words show 3.39x sharper line-position dispersion than Latin (0.050 vs 0.015) and strong Left/Right entropy asymmetry (s +1.75b, or +1.03b vs aiin -1.33b)"),
    (894, 899, "derived_from", "[Hole L4-1] Within-folio cross-paragraph rare-stem cohesion: Stars (n=1709) hits 1.34x (Drop Top-20, p=1.3e-9) and 1.53x (Drop Top-50, p=0.0020) matching Celsus Latin (1.43x-1.71x), whereas Balneo is NULL (1.04x, p=0.53)"),
    (898, 900, "derived_from", "[Hole L4-2 900-Exp Milestone] Fusing all narrow ',' commas reduces Top-12 Mean|H_L-H_R| (0.399b -> 0.232b) yet clear-'.' s/or -> aiin asymmetry survives (+1.24b / +0.71b / -0.69b, aiin W_0=0.0%)"),
    (899, 901, "synthesizes", "[900-Exp Milestone] Zero-inflation 4 vs 4 evidence balance ledger (for meaning/topic vs against natural continuous prose) -> UNRESOLVED_CONSTRAINED_HYBRID_ZONE, 0 plaintext words claimed"),
    (900, 901, "synthesizes", "Feeds comma-fusion clear-'.' asymmetry survival into Exp901 zero-inflation evidence balance ledger"),
    (899, 902, "derived_from", "[Hole L4-1] Stars rare-stem cohesion shows zero within-page decay (Drop Top-50 D1 1.45x == D3+ 1.47x, p=0.254), persists across same-leaf R/V (1.29x, p=8.1e-16), and cliffs to 0.95x/0.88x across leaves (FacingSpread)"),
    (900, 903, "derived_from", "[Hole L4-2] Clear-dot s/or -> aiin concentrates 3-5x harder onto aiin (16.8%/11.4%) & -in (27.5%-29.5%) than Latin prepositions in/et/ad (2.8%-6.0%), behaving like a split particle"),
    (899, 904, "derived_from", "[Hole L3-2/L4-1] Rules out sample power (Stars n=174 = 1.331x, 74% sig) and drawing gaps (Low-Gap Balneo 1.005x p=0.712), tracing Balneo's 1.04x NULL to its closed vocabulary pool (88.7 rare/1k, Top-20=36.2%)"),
    (902, 905, "derived_from", "[Hole L4-1] Stars cross-paragraph cohesion escalates sharply on orthographically distant rare stems: Lev=1 1.33x -> Lev>=2 Dist3+ 2.60x (p=6.3e-6, beating Celsus 1.89x) -> Lev>=3 SameAll 4.59x (p=1.6e-5) / Dist3+ 4.37x vs Spread 0.40x"),
    (902, 906, "derived_from", "[Hole L4-1/L3-2] Acid test on Herbal-A (different plants on r/v): Herbal-A R/V is NULL on Drop Top-50 & Lev>=2 (p=0.31-0.61) while Stars R/V is sig (1.48x, p=0.017), ruling out generic 1-leaf session artifacts"),
    (903, 907, "derived_from", "[Hole L4-2] Clear-dot s.aiin (pos 0.584, W0 0.0% vs saiin 0.380, W0 39.9%, p=0.0079), or.aiin (p=0.037) & ar.aiin (p=0.011) occupy distinct line-position slots from fused forms"),
    (905, 908, "derived_from", "[Hole L4-1] 29/33 (87.9%) of Stars same-folio shared Lev>=2 rare stems (22/25 folios) appear in other sections (HB 51.5%, HA 33.3%, B 30.3% vs ctrl 65.4%, p=0.0112; only 3.0% trapped)"),
    (905, 909, "derived_from", "[Hole L4-1] Stars 25 folios are 3.7x more modular than Celsus Latin (cross-leaf dist r=-0.176 vs -0.651; adj/dist leaf 1.15x p=0.154), acting as self-contained recipe sheets"),
    (907, 910, "derived_from", "[Hole L4-2 · 910-Exp Milestone] Complete 17-form clear-dot -aiin family role atlas: saiin/daiin W0=23.8% vs bare aiin 0.0% (0/284, p=4.9e-29) & s.aiin 0.0% (p=1.5e-5)"),
    (908, 911, "narrows", "[Hole L4-1] Honest NULL for multi-stem 1-to-1 Stars x Herbal-B folio concentration (Top-10 0.0568 vs 0.0524, p=0.133; Max p=0.312), even though 15/17 stems hit <=2 Herbal-B folios"),
    (908, 912, "derived_from", "[Hole L4-1] 49/58 (84.5%) of Stars shared rare-stem folio instances inflect into >=2 surface forms across paragraphs (59.4% Body, W0 37.6% vs Top-50 7.1%)"),
    (910, 913, "derived_from", "[Hole L4-2 · 290-Fig Milestone] Out-of-sample codex-wide onset sandhi law (excl. aiin): s- (7/7, p=6.2e-69) & d- (13/14, p=1.2e-60) strip after -r and attach at W0/after -y, while control o- (42 pairs) flips strictly opposite"),
    (913, 914, "derived_from", "[Hole L4-2] Complete 15-prefix taxonomy: W0+Y buffers (p/s/t/d), Y-only medial buffers (r +55.1pp / l +43.8pp / k / qo), pure W0-only (y +24.5pp, p=6.2e-51), and anti-W0 (o/ch)"),
    (914, 915, "derived_from", "[Hole L4-2] Collapsing 3,964 attested s-/d-/y- buffer tokens (12.5% of corpus, -6.1% V) preserves and slightly lifts within-line word-order antisymmetry (+13.76 -> +14.18pp, z=+10.5)"),
    (914, 916, "derived_from", "[Hole L4-2/L3-1] MS 408 onset sandhi (9/9 at f>=10, 11/13 PrevEnd p=1.3e-59 & 7/13 W0 at f>=3) is 50+ orders of magnitude sharper than Celsus Latin (0/11 W0) & Old Italian (0/16 W0)"),
    (914, 917, "derived_from", "[Hole L4-2/L3-1] Stripping all 7 onset buffers (s/d/y/t/p/r/l, -18.9% tokens) explains 39.2% of within-line Seam MI while 60.8% (0.114b, z=+248) & line-wrap reset (4.0%, z=+1.6) survive"),
    (914, 918, "derived_from", "[Hole L4-1] 7-buffer stripping preserves/lifts Stars cross-paragraph rare-word cohesion (1.480x -> 1.491x, p=1.8e-17) while Pharma exact-word bridge remains NULL (p=0.334, requiring suffix peeling)"),
    (914, 919, "derived_from", "[Hole L4-2] Direct causal-direction contrast proves L->R (prev_end -> onset, mean 33.7pp) is 2.23x stronger than R->L (next_onset -> suffix, mean 15.1pp, -r/-l/-s/-d weak/null)"),
    (917, 920, "derived_from", "[920-Exp Milestone] Decomposes remaining 60.8% Seam MI: -y->q- drives 77.0% of 7buf residual; full 18x18 pure core retains 29.6% (-e->e- 34.0%) and raises wrap retention from 2.1% to +21.6%"),
    (918, 921, "derived_from", "[Hole L4-1/L4-2] Pure 18x18 MS 408 core stems vs stem-stripped Celsus Latin at N=34,826: MS 408 collapses to V=2,709 (0.586x Latin 4,624), Top-50=76.44% (Latin 35.03%), Zipf a=1.374 (0.906), yet retains 66.7% hapax & lifts Stars cohesion to 1.531x (p=0.0033)"),
    (920, 922, "derived_from", "[920-Exp Milestone] Synthesizes all 41 post-reset experiments (Exp881-Exp921) into a 6 vs 6 zero-inflation balance ledger defining the exact Layer-4 wall (0 plaintext words claimed)"),
    (920, 923, "derived_from", "[Hole L4-2/L3-1] Within-folio demeaning restores pure-core line-wrap reset to NULL (p=0.157, -e->e- wrap 0.902x), while a true 25.1% (z=+46.2) local core seam survives inside single folios"),
    (921, 924, "derived_from", "[Hole L4-1/L4-2] Dissects bimodal core: Rare Lev>=2 (10.3%, 4.77c vs Top-50 1.28c) packs W_0 (26.5%, OR=3.51), W_last (21.0%, OR=2.44), Line-0 (37.1%, OR=3.06) & clusters Rare->Rare (OR=1.41)"),
    (921, 925, "derived_from", "[Hole L3-1/L4-1] 5-model encoding showdown on bimodal core: Cappelli 3-char abbrev (d4D=5.74), Nomenclator (4.20) & 75% Template (9.31) fail; Lossy 50-Class + Noise is #1 (d4D=2.37) yet still trails MS 408"),
    (924, 926, "derived_from", "[Hole L4-1/L4-2] 45.9% of MS 408 Rare Lev>=2 core types (54.3% toks) are Top-100 2-part compounds (35x Latin 1.3%), yet the strictly indivisible atomic half surges to 3.933x (p=0.0033) in Stars"),
    (924, 927, "derived_from", "[Hole L4-1] Deleting 100% of Line 0, W_0 & W_last still leaves 1.541x (p=0.0033) Stars topic cohesion strictly in interior body words, plus cross-slot Edge(Pi)<->Interior(Pj) bridging (1.310x, p=0.0066)"),
    (923, 928, "derived_from", "[Hole L4-2/L3-1] Exp923 within-folio 25% core seam is NOT residual rare affixes: Top50->Top50 pairs alone hit 29.1% (z=+36.6, -r/-s->i- 2.6-3.1x) and recursive 36x36 stripping still retains 20.7%"),
    (926, 929, "derived_from", "[Hole L4-1] Inventories Stars 9 folio-shared strictly atomic rare stems (iin, pol, polch, pola, lot, iir, lkeec...): 77.8% (7/9) exist in other sections (OR=14.28, p=3.5e-4) & 88.9% inflect"),
    (926, 930, "derived_from", "[930-Exp Milestone] All 4 physical diagram label domains surge 2.5-5.8x in Rare_Atomic stems (Pharma 27.4%, Herbal-A P0_w0 40.2% OR=11.72), while Pharma local bridge (1.71x) is strictly Rare_Lev1 (Atomic=0.0% NULL)"),
    (928, 931, "derived_from", "[Hole L4-2/L3-1] Top-50 bare-core transition graph is genuinely directed L->R (+10.42pp, z=+21.5; r->i 77%, s->i 82%, i->m 100%) with wrap NULL (p=0.098), yet 4.7x weaker than Latin Top-50 (+48.63pp)"),
    (930, 932, "derived_from", "[Hole L4-1/L2-1] Pharma (20.3%), Zodiac (22.2%) & Herbal-A P0_w0 (20.0%) Rare_Atomic stems are 74-80% pocket-exclusive (vs Stars Shared 77.8%, OR=13.73), though 37.5-40.7% sit Lev=1 from Herbal-A"),
    (929, 933, "derived_from", "[Hole L4-1/L4-2] MS 408 Rare_Atomic stems (n=1,145, 5.14c) have 1.98x higher Lev=1 degree (2.463 vs 1.247, OR=1.50, p=2.0e-6) than length-matched Celsus Latin, collapsing 623 stems (54.4%) into 1 giant web"),
    (931, 934, "derived_from", "[Hole L4-2/L3-1] 100% of Top-50 directedness (z=+23.3) sits in 14 single-char particles: multi-char (len>=2) Top-50 stems collapse to NULL (+3.58pp, z=+1.0) vs Latin len>=2 (+48.75pp, z=+39.1)"),
    (933, 935, "narrows", "[Hole L4-1/L4-2] Paleographic 1-glyph collapse (4.48g) normalizes MS 408 Rare_Atomic Lev=1 density to match glyph-length-matched Celsus Latin identically (65.7% vs 65.6%, OR=1.00, p=1.00), showing Exp933 2.0x gap was EVA multi-stroke encoding"),
    (932, 936, "derived_from", "[Hole L2-1/L4-1] Even allowing Lev<=1 spelling tolerance, Pharma @Lf/@Lc Rare_Atomic labels (n=66) remain completely NULL for same-folio prose bridging (9.09% vs 13.96%, 0.65x, p=0.353)"),
    (934, 937, "derived_from", "[Hole L4-2/L3-1] All 14 single-char Top-50 pivot particles (59.0% of prose tokens) follow a 1D L->R line-slot gradient ('o' 0.411 -> 'm' 0.880) that predicts pairwise bigram direction at Spearman r=+0.573 (p=2.8e-8)"),
    (937, 938, "derived_from", "[Hole L4-1/L4-2] Non-destructive min-2-char stripping confirms bimodal compression is 100% real (Top-50=65.1%, Zipf a=1.395 vs Latin 35.0%/0.906), Top-50 antisymmetry=+13.26pp (3.7x < Latin) & Stars cohesion=1.390x"),
    (937, 939, "derived_from", "[Hole L4-2/L3-1] Slot-locked shuffle null proves 1D line-slot preferences explain 12.4-22.8% of MS 408 word order (vs Latin 0.5%/-0.1%), while pure local syntax (+8.1..+15.0pp) trails Latin 4-6x"),
    (938, 940, "synthesizes", "[940-Exp Milestone] Synthesizes all 60 post-reset experiments (Exp881-Exp940) into the 3-layer blueprint & 6 honest self-corrections (0 plaintext words claimed)"),
    (938, 941, "derived_from", "[Hole L4-1] Stars same-folio rare-stem inflection rate (NonDest 70.5%, Core18 83.7%) vastly exceeds Celsus Latin (38.4%, OR=3.83, p=1.0e-27) & Old Italian (26.6%, OR=6.57, p=4.0e-45), confirming online re-wrapping"),
    (940, 942, "derived_from", "[Hole L3-1/L4-2] Zero-memorization 3-Layer constructive probe reproduces all 6/6 post-reset fingerprints simultaneously (Top-50 61.9%, Zipf a=1.39, Hapax 73.0%, Topic p=0.005, 1D-Slot 82.7%, Wrap -0.2%)"),
    (942, 943, "synthesizes", "[300-Figure Grand Milestone] Audits 943 experiments / 300 figures / 63 post-reset hole-attack experiments (0 historical plaintext words claimed)"),
    (941, 944, "derived_from", "[Hole L4-1/L4-2] Dual-sided over-inflection: MS 408 varies BOTH Left Prefix (NonDest 17.9% OR=7.01; Core18 62.5% = 20.8x Latin 3.0%) & Right Suffix (63.0% vs Latin 37.3%, OR=2.85)"),
    (942, 945, "derived_from", "[Hole L3-1/L4-2] Adding 1 weak local carrier transition (p=0.13) to the 3-Layer probe hits all 7/7 tight quantitative targets (Top-50 65.08%, Zipf 1.40, Topic 1.37x, Pure Local +10.51pp, Wrap -0.16%)"),
    (929, 946, "derived_from", "[Hole L4-1/L4-2] Profiles all 21 highest-confidence anchor stems (9 Stars Atomic + 12 Pharma Bridges): 15/21 (71.4%) are universal cross-codex hubs (>=4 sections; 0 plaintext words claimed)"),
    (945, 947, "derived_from", "[Hole L3-1/L4-2] Untuned out-of-sample generalization of Exp945 3-Layer probe predicts Left-Prefix over-inflection 63.7% (vs MS 408 62.5%, 1.2pp gap) & Total 75.6% (vs 83.7%)"),
    (946, 948, "derived_from", "[Hole L4-1/L4-2] MS 408 15 universal cross-codex hubs (Median Fano=1.310, Gini=0.911) are significantly burstier than Latin discourse operators (1.035, p=0.0028) & match Latin base medical ingredients (1.516, p=0.117)"),
    (944, 949, "derived_from", "[Hole L4-1/L4-2] Dual-sided circumfix over-inflection is codex-wide and dialect-invariant across Currier A==B (LeftPre 62.0% vs 66.6%, p=0.494; RightSuf 54.9% vs 56.5%, p=0.896; 5/5 sections 77-100%)"),
    (948, 950, "derived_from", "[950-Exp Grand Milestone] Blind 13x13 QAP passes PosCtrl (Latin Odd<->Even r=0.729, z=+4.26, p=0.0244) yet MS 408 13 Hubs <-> Latin 13 Ingredients is honest NULL (r=0.623 vs null 0.611, p=0.3171)"),
    (945, 951, "narrows", "[Hole L3-1] Adversarial vertical stress test of Exp945 7/7 probe exposes missing 4th component: independent Line-0 header (MS 408 -6.47pp vs Probe -0.46pp) + 2.2x stronger body Lev<=1 echo (+2.89pp vs +1.33pp)"),
    (950, 952, "synthesizes", "[950-Exp Grand Milestone] Consolidates all 72 post-reset hole-attack experiments (Exp881-Exp952) into the 4-component architecture & exact Layer-4 wall (0 historical plaintext words claimed)"),
    (951, 953, "derived_from", "[Hole L3-1] Adds minimal Vertical M5 (p_l0_header=0.16, p_body_echo=0.055) to Exp945 3-Layer probe -> Unified 4-Component Model hits 9/9 tight H+V targets (BodyEcho +2.47pp z=+9.47, L0-Body -7.48pp) + untuned OOS LeftPre 66.5%"),
    (953, 954, "derived_from", "[Hole L3-1/L4-2] 8D Horizontal+Vertical Showdown: Unified 4-Comp (d8D=0.539, 8/8) is 10x closer to MS 408 than Apicius (5.42), Pliny/Celsus/Macer/Italian (6.78-7.68), Greshko Naibbe (7.23, 2/8) & Timm-Schinner (7.28, 3/8)"),
    (950, 955, "narrows", "[Hole L4-2] Seeded 13x13 Crib-Power Curve on Celsus PosCtrl: blind k=0 has 0% power@p<.01; k=5 gives 33.5% free recovery (z=+2.11) and k=7 gives 47.3% (100% power), while MS 408 false seeds stay <= null (0 plaintext words claimed)"),
    (953, 956, "derived_from", "[Hole L3-1] Untuned OOS Dual Stress Test of Exp953 4-Comp Model: passes both Rare->Rare clumping (OR=1.218 p=9.7e-16 vs MS408 1.362) and cross-paragraph vertical reset (-17.21pp vs MS408 -12.66pp) with zero retuning"),
    (955, 957, "narrows", "[Hole L4-2] Quantitative Crib-Utility Ranking of 4 physical anchor channels: #1 Pharma @Lf/@Lc Bridges (Util 100.0, 22.6 fols, 100% >=3 secs) & #2 Zodiac @Lz Labels (73.1) are the only high-yield k>=5-7 propagation channels"),
    (954, 958, "synthesizes", "[Hole L3-1/L4-2] Falsifiable 4-Hypothesis x 4-Component Origin Scorecard (78 post-reset exps): H1 Prose (1.0/4), H2 Cipher (1.5/4), H3 Asemic (1.5/4) vs H4 4-Component Class (4.0/4, d8D=0.539; 0 plaintext words claimed)"),
    (957, 959, "derived_from", "[Hole L2-1/L4-2] Pharma @Lf (Plant-Part) vs @Lc (Jar) 4/4 double dissociation in codex prose: Lf->W_last 25.2% (OR=3.29 p=0.0005) & CurA 40.7% (p=0.0035) vs Lc->W_0 27.9% (p=0.0012) & early slot 0.431 (p=0.0010)"),
    (957, 960, "derived_from", "[960-Exp Milestone] Zodiac @Lz Early/Warm vs Late/Cool replicates exact same prose dissociation: Early/Warm->W_last 21.1% (OR=2.82 p<1e-5) & CurA 41.2% (p=0.0119) vs Late/Cool->early slot 0.448 (Balneo NULL p=0.727)"),
    (959, 961, "synthesizes", "[960-Exp Milestone] Freezes Open 33-Anchor Layer-4 External Crib Benchmark (Pharma12 U Zodiac26, 5 dual-channel overlap stems: ees/eod/eol/eos/kee; 0 historical plaintext words claimed)"),
    (960, 962, "narrows", "[Hole L2-1/L2-3] Honest CMH Vowel x Ending confound audit: Zodiac Early/Late prose split collapses to NULL (CMH OR=1.33 p=0.436; CurA p=0.148), while Pharma @Lf->W_last survives (CMH OR=2.49, p=0.0405 across 10 strata)"),
    (961, 963, "derived_from", "[Hole L4-2] Precision contextual & morphological dossiers of the 5 dual-channel physical anchors (ees, eod, eol, eos, kee: 10-36 folios, 6-15 surface forms each)"),
    (961, 964, "derived_from", "[Hole L4-1/L4-2] 33-Anchor (29 prose-attested) cross-channel folio co-occurrence test: Within (0.1243) vs Cross (0.1113) is NULL (z=+0.71, p=0.2349), proving Pharma & Zodiac anchors share one integrated codex vocabulary"),
    (962, 965, "narrows", "[Hole L2-1] Final joint confound check on Pharma @Lf->W_last: survives Multivariate Logistic (Len+LogFreq+Vowel+End Adj OR=2.80, z=+2.53, p=0.0115), while Stem-Level MW (n=57 vs 7) is underpowered (32.1% vs 12.5%, p=0.185)"),
    (964, 966, "derived_from", "[Hole L4-2] Scaling Seeded QAP from 13x13 to 29x29 on Celsus PosCtrl boosts crib power dramatically: blind k=0 stays NULL (z=-0.37), while k=5 hits 100% power@p<.05 (32.3% = 7.75x chance) and k=7 hits 41.7% (9.17x, z=+3.78)"),
    (953, 967, "derived_from", "[Hole L3-1/L4-1] Physical Leaf-Cliff Spatial Closure of Unified 4-Comp Model on Stars: reproduces all 4 zones (d1 1.54x vs 1.43x, d>=3 1.26x vs 1.62x, Same-Leaf R/V 1.16x vs 1.35x, Facing-Spread Cliff 0.98x vs 0.96x)"),
    (966, 968, "narrows", "[Hole L4-2] Real MS 408 29x29 Blind QAP vs Celsus 29 Stems: apparent global perm p=0.0385 collapses to honest NULL under Section-Stratified Folio-Perm control (r=0.6461 vs 0.6259, z=+1.24, p=0.1154); random k=5 seeds stay low (0.522)"),
    (961, 969, "narrows", "[Hole L4-2] Marginalia Audit (all 3 @Lx lines f17r/f66r/f116v + f66r key column): honest NULL for Anchor33 enrichment (0/9 @Lx p=0.622; 3/27 combined 11.1% vs bg 14.2%, OR=0.75, p=1.00; 0/27 Dual5)"),
    (967, 970, "synthesizes", "[970-Exp Milestone] 90-Experiment Post-Reset Synthesis (Exp881-Exp970): freezes 3-axis structural closure (H+V 9/9, 8D 10.05x, Spatial 4/4), 7-item self-correction ledger & Road to Exp1000 (0 plaintext words claimed)"),
    (968, 970, "synthesizes", "Feeds real MS 408 29x29 section-controlled QAP NULL & marginalia NULL into Exp970 970-Experiment Milestone synthesis"),
    (961, 971, "narrows", "[Hole L2-1/L4-2] Pharma-12 & Dual-5 Shelf-Tier + Herbal-A 16D Visual Audit: honest NULL on both Pharma shelf height (MW p=0.543, KW p=0.563) & 192 Herbal-A 16D visual tests (0/192 BH-FDR, min q=1.00)"),
    (962, 972, "narrows", "[Hole L2-3/L4-2] Zodiac-26 12-Month & Concentric Ring Profile: Dual-5 trend broader across months (3.40 vs 2.14, p=0.064) with 50/50 Outer/Inner split (p=1.00), while calendar month does NOT predict Herbal-A/Balneo/Stars prose shares (all p>0.52 NULL)"),
    (966, 973, "derived_from", "[Hole L4-2] 29x29 Network Centrality & Optimal k=5 Seeding: MS 408 Top-5 hubs are ar/kee/ol/pche/pa, while Celsus 29x29 PosCtrl reveals pinning 5 specialist peripheral nodes hits 40.1% (9.62x chance) beating Random (28.5%) & Top-5 Hubs (34.4%)"),
    (973, 974, "derived_from", "[Hole L4-2] Precision Anatomy of MS 408 Bottom-8 Peripheral Anchors (or, eeoda, eeol, ral, ala, ald, oldam, eal): higher mean section HHI (0.504 vs 0.316, MW p=0.227 NS) and DomSec% (56.6% vs 45.2%)"),
    (964, 975, "derived_from", "[Hole L4-1/L4-2] 29x29 Graph Topology 5D Showdown vs 4 Latin Genres: Apicius Recipe Latin (#1 d5D=0.462, nz=79.6%, L1/L2=2.61) sits 3.1x-4.9x closer to MS 408 (nz=68.0%, L1/L2=2.65) than Pliny (1.425), Celsus (1.907) & Macer (2.250)"),
    (966, 976, "narrows", "[Hole L4-2 Fundamental Limit] Cross-Author 29x29 Seeded QAP collapses 0/4 across real Latin medical pairs (Celsus<->Pliny/Macer/Apicius, Pliny<->Macer: true_r=-0.13..-0.38, k=5..10 Acc 0.5%-9.9%, z<=+0.14), proving folio-QAP requires a same-tradition parallel text"),
    (921, 977, "derived_from", "[Hole L4-1/L4-2] Matched-N Information Capacity & Invertibility Bound: MS 408 raw surface mimics Latin (10.11b vs Celsus 10.40b), yet Core18 collapses to 6.67b (EffV=102.0 = 11.4% of Celsus stems 9.80b, -3.13b deficit), ruling out 1:1 lossless Latin word cipher"),
    (944, 978, "derived_from", "[Hole L4-1/L4-2] Exact 3-Part Word Entropy Split H(W)=H(Stem)+H(Wrap|Stem): MS 408 puts 32.3% (3.12b) into H(Wrap|Stem) = 5.05x Euro prose mean (6.4% = 0.61b across Apicius/Celsus/Italian), with 1.94x higher contextual wrapper MI (0.568b)"),
    (967, 979, "derived_from", "[Hole L4-1] 25-Leaf Topic Mutual Information I_excess(Stem;Leaf): MS 408 Stars carries 0.1479b/tok (z=+37.7; Rare 0.1069b, z=+13.7), EXCEEDING authentic 11c Macer Floridus (0.0950b) & Old Italian (0.0672b) and reaching 51.3% of Celsus (0.2881b)"),
    (977, 980, "derived_from", "[980-Exp Milestone] 4D Info-Capacity Showdown: Lossy 100-Class Taxonomic Code + Wrapper (#1 d4D=0.515, BiGain=-0.326b) beats Lossless 2-Word Expansion (1.586-2.118, falsified by +1.27..+2.09b BiGain) by 3.1x-4.1x"),
    (978, 981, "derived_from", "[Hole L4-1/L4-2] Complete Wrapper Entropy Budget (H(Wrap|Stem)=3.533b = 62.3% Pref + 37.7% Suf): Stars 25-Leaf Wrapper carries I_excess(Wrap;Leaf)=0.1982b (z=+35.6; Pref 0.097b, Suf 0.089b) — MORE leaf MI than stems!"),
    (979, 982, "derived_from", "[Hole L4-1 Decisive Inversion] Source Decomposition of 25-Leaf Topic MI: Latin puts 58-70% in Pure Atomic Rare stems (Macer 70.4%, Celsus 58.1%), whereas MS 408 Stars puts 73.5% in Top-50 Carriers & only 0.5% in Atomic Rare!"),
    (981, 983, "derived_from", "[Hole L4-1/L4-2] Stars 25-Leaf Multi-Channel Lock: Wrapper<->Top50 Mantel r=+0.618 (z=+10.1, p=0.0005), Wrapper<->Rare r=+0.493 (z=+8.0), folio-order NULL (p=0.70), Same-Leaf R/V lock p<1e-4 -> 1 unified leaf mode"),
    (982, 984, "derived_from", "[Hole L4-1 5/5 Codex Law] All 5 MS 408 prose sections (HA/HB/P/B/S) show 73.4%-93.6% Top-50 & <=0.6% Pure Atomic Rare (4/5 literally 0% NULL), diametric opposite of 3/3 Euro prose (Italian 38.0%, Celsus 58.1%, Macer 70.4%)"),
    (984, 985, "derived_from", "[Hole L4-1/L4-2] 60-Leaf SVD Effective Dimensionality: MS 408 All (PR=15.84, Top3=34.6%) & Currier B alone (PR=16.82, Top3=33.1%) are 1.5x-1.8x lower-dimensional than Celsus (25.47), Macer (27.75) & Old Italian (29.88)"),
    (985, 986, "derived_from", "[Hole L4-1/L4-2] Currier B PC1-PC3 Anatomy: PC1 (16.8%) tracks Section R2=70.9% (p=2.7e-14) + Same-Leaf R/V r=+0.905; PC2 (9.1%) tracks Section 62.0% + Scribe 32.9%; PC3 (7.1%) is a pure within-Stars register dial (Section p=0.186 NULL)"),
    (985, 987, "derived_from", "[Hole L3-1/L4-1] 3D Parametric-Code Showdown (Top50%, Atomic%, PR60): Timm-Schinner (#1 d3D=0.672) mimics closed-vocab PR (while failing 8D wrap reset), whereas Greshko Naibbe wipes out leaf Topic MI (0.0024b, d3D=2.335)"),
    (983, 988, "derived_from", "[Hole L4-1/L4-2 Breakthrough] Stars 25-Leaf Discrete Bimodality: K=2 Silhouette=0.191 vs 0.053 (z=+15.3, p=0.005), PC1 Ashman's D=4.479, and 12/12 (100.0%) Same-Leaf R/V pairs lock to the exact same mode (OR=inf, p=0.0004)"),
    (988, 989, "derived_from", "[Hole L4-1/L4-2] Stars 16-vs-9 Mode Anatomy: Mode 1=V:e/-edy (18.0% vs 10.8% p=0.0036) vs Mode 2=V:a/-a (64.9% vs 49.2% p=0.0011, 14/80 BH-FDR<0.05); layout NULL; Q20 conjoint bifolia 5/6 (83.3% vs 2.82/6, exact p=0.152)"),
    (988, 990, "derived_from", "[990-Exp Milestone] Codex-Wide K=2 Same-Leaf R/V Lock Census: Stars 12/12 (100%, p=3.2e-4), Herbal-A 40/42 (95.2%, p=4.5e-7 even across different plants!) & Herbal-B 12/15 (80.0%, p=0.012) lock R/V, while Balneo (5/9, p=0.718) & Macer (7/12, p=0.331) are NULL"),
    (987, 991, "derived_from", "[Hole L3-1/L4-1] Leaf-Mode-Coupled 4-Component Model achieves joint 11D closure: beats Timm-Schinner on 3D plane (d3D=0.547 vs 0.672, TopicMI=0.1484b==MS408) AND preserves 8D wrap-reset (d8D=1.591, wrap=3.7% vs Ext 7.12-7.68) -> #1 d11D=1.387 (4.4x-4.8x closer)"),
    (954, 991, "synthesizes", "Combines Exp954 8D horizontal+vertical benchmark with Exp987 3D parametric plane into Exp991 joint 11D closure"),
    (990, 992, "derived_from", "[Hole L4-1/L2-2 Breakthrough] Herbal-A 95.2% R/V Mode Lock Anatomy: all 90 folios are Scribe 1, 0/16 botanical visual features (min q=0.41 NULL), while 8/8 (100.0%) intact conjoint bifolia lock to the same mode (vs 50.0% non-bif, OR=inf, p=0.0074; Quire p=3.0e-5)"),
    (990, 993, "derived_from", "[Hole L4-1] Within-Leaf R-vs-V Residual Page-Specific Topic MI: Herbal-B is 97.4% sheet-level (Side|Leaf z=+1.1 NULL, RareSide 0.000b!), Stars 93.7% (0.021b), Herbal-A 88.5% (RareSide 0.011b vs Macer 0.030b & Celsus 0.053b)"),
    (989, 994, "derived_from", "[Hole L4-1/L4-2] 33 Physical Anchors segregate into Stars Mode 2 (V:a/-a): All-33 2.25% vs 1.33% (OR=0.59, p=3.5e-4), Zodiac-26 p=0.0086, Pharma-12 p=0.0226; top anchor 'pa' 14 vs 0 (BH-FDR q=0.031)"),
    (961, 994, "derived_from", "Maps Exp961 frozen 33-anchor benchmark onto Stars Mode 1 vs Mode 2"),
    (992, 995, "derived_from", "[Hole L4-1/L4-2] Herbal-A Mode 2 (23 folios, Scribe 1) is significantly closer to Currier B (cos 0.655 vs 0.584, p=1.4e-4) and enriched 2.8x in Pharma-12 (p=3.9e-5) & 3.8x in Dual-5 anchors (p=6.9e-4)"),
    (992, 996, "derived_from", "[Hole L4-1/L3-2 Codicological Law] Pooled 3-tier hierarchy across 4 sections: Conjoint Bifolium (113/128 = 88.3%, OR=5.40, p=1.93e-13) == Same-Leaf R/V (69/78 = 88.5%, p=7.07e-9), while Facing Spreads are NULL (28/43 = 65.1%, p=0.228)"),
    (993, 997, "narrows", "[Hole L4-1 Ablation] Within-paragraph rare-stem deduplication collapses Herbal-A (0.0000b z=-1.5), Stars (0.0042b z=+0.6) & Balneo (0.0000b) within-leaf RareSide MI to NULL (Celsus survives z=+3.9; Macer also NULL)"),
    (996, 998, "derived_from", "[Hole L3-1/L4-1] Conjoint-Bifolium-Locked 4-Component Model reproduces Bifolium 100% (p=2.0e-19) == R/V 100% vs Facing NULL (37.0%, p=0.94), 3D parametric plane (d3D=0.752) & 8D reset (Joint d11D=1.619 vs Ext 6.15-6.62)"),
    (991, 998, "derived_from", "Upgrades Exp991 LeafMode_4Comp_Model to 4-page conjoint bifolium locking inside nested 8-leaf quires"),
    (998, 999, "synthesizes", "[Machine Audit] Programmatically audits all 118 post-reset JSONs (Exp881-Exp998), 118 zero-plaintext assertions (max=0), 13 honest NULLs/self-corrections & 5 hard empirical pillars"),
    (999, 1000, "synthesizes", "[1,000-EXPERIMENT GRAND MILESTONE] Final epistemic synthesis of 1,000 experiments: 6 falsified classes, 5 hard structural laws, exact Layer-4 encoding class & minimal external condition for >0 plaintext words (0 claimed)"),
    (996, 1001, "derived_from", "[Hole L4-1/L3-2] Completes 7/7 codex sections: Astro/Zodiac shows sharp K=2 Same-Leaf lock (27/31=87.1%, p=0.0047), Cosmo/Rosettes is bimodal (Sil z=+4.81, p=0.005), while Pharma is unimodal NULL (Sil z=-0.45, p=0.682)"),
    (987, 1002, "derived_from", "[Hole L4-1/L4-2] Extends 3D parametric plane to 7 authentic historical corpora (adding Pliny, Apicius, Vitruvius, Isidore): 7/7 have Atomic Rare 38.0%-70.4% & PR60 22.6-29.9 (0/7 match MS 408 <=0.6% / 16.82; Apicius #1 at d3D=1.418)"),
    (961, 1003, "derived_from", "[Hole L4-2] Screens 33 physical anchors against 4 authentic medieval Latin functional classes (Celsus+Macer+Apicius): Anchor-33 MedFano=1.227 is flatter than all 4 Latin classes (1.72-3.82, p<0.005), while Top-50 Core (2.435) carries burstiness"),
    (1001, 1004, "derived_from", "[Hole L4-1/L2-3] Dissects Astro/Zodiac (16 vs 4, all Scribe 4: C2 is 4/4 Astro f67/f68v1, Fisher p=0.0145) & Cosmo/Rosettes (7 vs 3: 100% Scribe 4/1 vs Scribe 2 Currier-B Q14 split)"),
    (1002, 1005, "derived_from", "[Hole L4-1/L4-2] Even Classical Chinese Bencao (2-char herbal) puts 34.1% Topic MI in Atomic Rare (0/8 natural corpora match MS 408 <=0.6%), while Closed Apothecary Ledger Probe wins #1 (d3D=0.633, At=0.0%) beating Timm-Schinner"),
    (1000, 1006, "synthesizes", "[Archive Integrity] Post-1,000 complete repository verification: 63/63 SHA-256 data files, 1005/1005 script+JSON parity, 20/20 Frozen Core, DAG=True, 0 path leaks & HTML viewers synced"),
    (984, 1007, "derived_from", "[Layer-4 Pivot] Extracts K*=6 distributional paradigm classes (Sil z=+7.02, Ctx Cos p=1.2e-99) from Top-50 Core + Top-25 Wrappers; honest exclusivity finding: only C6 (m/am, -0.39) & C5 (Dry, -0.04) repel adjacently"),
    (1007, 1008, "derived_from", "[Layer-4 Pivot] Stars 292-paragraph 4-zone template (Chi2=1699.5, V=0.221: C3 Header -> C1 W0 -> C4/C5 Interior -> C6 Wlast) + Pharma @Lc Jars -> Z2 Body W0 (OR=3.45, p=1.2e-5) vs @Lf Plants -> Z3 Interior (OR=1.64, p=0.023)"),
    (1005, 1009, "derived_from", "[Layer-4 Pivot] 5D closed-code historical systems showdown: #1 Llullian Combinatorial (d5D=0.499, Excl=-0.35, Asym=25.0%) & #2 Formulaic Ledger (0.811) crush Cappelli Latin (0.975), Celsus Prose (1.472) & rigid Galenic 4x4 (1.807)"),
    (1007, 1010, "derived_from", "[1,010-Exp Milestone] C4+C5 30x25 Stem x Wrapper combinatorial matrix: Fill=23.5% (3.3x Celsus 7.1%), EffW/S=4.70 (3.7x Celsus 1.26), 151 forbidden cells, and Stars Mode 1<->2 shift is 100% factorized (Joint/Indep=0.99x)"),
    (1008, 1011, "derived_from", "[Layer-4 Pivot] All 6 diagram labels map onto C1-C6 (Chi2=59.4, p=1.09e-3) & 4 prose zones (Chi2=73.2, p=1.21e-9: @Lc 21.2% & @Ls 18.9% -> Z2 W0 vs @Ln/@Lz/@Lf -> Z3 Interior), while Zodiac 12m C4/C5 is NULL (p=0.77 -> Solstice lives 100% in wrappers)"),
    (1008, 1012, "derived_from", "[Layer-4 Pivot] Stars body lines show NULL whole-line class repeat (p=0.23) yet strong class-trigram run clustering (z=-10.3, p=0.005: C4-C4-C4 #1), C4<->C5 (a<->e) #1 minimal swap, and 86.3% wrapper switching inside identical 3-stem frames"),
    (1012, 1013, "derived_from", "[Layer-4 Pivot] Dissects wrapper switching inside 813 identical Currier B 3-stem frames (81.5% switch, H=2.037b vs Celsus 8.8%, 0.095b = 21x): Mode/Sec (z=+8.4) & Seam (z=+3.7) explain only 1-3%, leaving 2.018b (99.0%) as an independent free channel"),
    (1010, 1014, "derived_from", "[Layer-4 Pivot] Waterfall of 151 forbidden C4/C5 cells (exp>=5): 15.2% strip ambiguity + 24.5% phonotactic (rare bigrams p=1.4e-9), leaving 60.3% (91/151) phonotactically legal yet forbidden — enriched in Moist/Dry polarity mismatch (OR=2.28, p=0.010)"),
    (1010, 1015, "derived_from", "[Layer-4 Pivot] Codex-wide 2-dial factorization holds across ALL 5/5 bimodal MS 408 sections (mean Wrap/Stem=1.13x, Joint/Indep=1.13x; Herbal-A 0.99x) vs 3/3 Euro prose (Wrap/Stem=0.49x = 2.3x lower, 3-10x less Joint JSD)"),
    (1013, 1016, "derived_from", "[Layer-4 Pivot Decider] 2.02-bit free wrapper channel shows real 4-tier spatial coherence strictly within same mode (SamePara 20.4% OR=1.37 p=2.0e-5 > SameLeaf 17.6% OR=1.14 p=9.2e-6 > SameMode 15.8% > DiffMode 13.2%), yet ~80% still varies freely"),
    (1013, 1017, "derived_from", "[Layer-4 Pivot] Prefix & Suffix are 91.9%-96.2% independent sub-dials (NMI=0.081|Stem, 0.038|Frame) with sharp role split: Prefix owns Seam (5.1x), Slot (2.9x) & Leaf MI (1.4x), while Suffix owns Mode 1<->2 (1.5x) & Zodiac Solstice"),
    (1015, 1018, "synthesizes", "[325-Figure Milestone] Two-Dial Factorized Combinatorial Code wins #1 on 8D (d8D=0.586, PR60=15.9, FrameH=1.73b, Asym=20.1%) beating Llull (0.822), Ledger (1.098), Cappelli (1.188), Celsus (1.477) & Galenic 4x4 (1.751)"),
    (1017, 1019, "derived_from", "[Layer-4 Pivot] Left-18 Prefix Dial within-folio paragraph burstiness across 292 Stars paras: 11/18 prefixes bursty p<0.05 (ch 1.46x, ot 1.44x, a 1.36x, che 1.35x; O->E corr r=+0.156 p=0.055)"),
    (1017, 1020, "derived_from", "[1,020-Exp Milestone] Right-18 Suffix Dial across 5 domains (Zodiac 12m, Stars/HA/HB Modes, Labels): PC1=38.7%/PC2=24.4%, Zodiac<->Stars NULL (r=+0.228 p=0.36) & HA<->HB inverted (r=-0.505 p=0.033) -> multi-axis dial"),
    (1020, 1021, "synthesizes", "[Layer-4 Pivot Synthesis] Exports open machine-readable 86-slot 3-Independent-Dial Code Specification CSV (data/ms408_3dial_code_specification.csv) & verifies 14/14 zero-plaintext assertions (Exp1007-1020)"),
    (1019, 1022, "derived_from", "[Layer-4 Pivot] Stars 292 paragraphs 42D clustering (Left-18 + Center-6 + Right-18): Between-Folio R2=21.6%-33.6%, within-folio demeaned paras vary continuously (weak K=4 Sil=0.031, z=+2.90, p=0.012 vs Folio Mode 0.191)"),
    (1021, 1023, "derived_from", "[Layer-4 Pivot] Same-folio controlled Line-0 -> Own-Body preview across 272 Stars paras: Left-18 Prefix (+0.0442, p=8.0e-7) & Right-18 Suffix (+0.0298, p=3.2e-5) preview strongly, while Para-Length & C3 presence are 100% NULL"),
    (1020, 1024, "narrows", "[Polarity Resolution & 226-Folio Map] Re-orienting Herbal-A & Herbal-B on Global 226f Right-18 PC1 flips Exp1020 r=-0.505 to r=+0.505 (p=0.033, 65.4 deg: D1 V:a pointed toward CurB in HA!), while BOTH remain orthogonal to Stars (r=-0.24/+0.07 NULL)"),
    (1022, 1025, "derived_from", "[Layer-4 Pivot] Stars 292 paragraphs chain sequentially on Left-18 (z=+5.11, p=2.0e-4) & Right-18 (demeaned z=+4.70, p=2.0e-4) — plus top->bottom drift (6/42 BH-FDR<0.05) & recto->verso turn continuity (p=9.3e-3) — while Center-6 is 100% independent NULL"),
    (1023, 1026, "narrows", "[Critical Header Control] Falsifies special Line-0 preview: Line-0 equals Line-1 & Last-Line on all 3 dials (L0-L1 p=0.54..0.80, raw & token-matched) and W0 (gallows opener) is 100% NULL (p=0.37..0.76) -> Exp1023 is uniform whole-paragraph coherence"),
    (1024, 1027, "derived_from", "[Layer-4 Pivot] Dissects Pole-B suffix drivers (shared -edy/-ey, HA/HB-only -al, HA/HB-vs-Stars inverted -ol, Stars-specific -or) & exports complete 3-Dial Paragraph Cards for f103r (Mode 1, 18 paras) & f113r (Mode 2, 16 paras)"),
    (1025, 1028, "derived_from", "[Layer-4 Pivot] Cross-section & Latin recipe chaining benchmark: Stars chains on ALL 3 fine dials (Left-18 z=+4.04, Top-50 z=+4.20, Right-18 z=+4.47) matching Apicius recipes (+4.84/+4.38/+4.56), Balneo chains on Left/Top50 (+2.39/+2.70), while Herbal-A/B are NULL"),
    (1025, 1029, "narrows", "[Detrending & Boundary Decider] Stars Lag-1 chaining survives Global Poly2 detrending (Right-18 z=+4.11, p=2.0e-4) yet vanishes under Per-Folio OLS linear detrending -> each leaf carries its own gradual trajectory across Same-Leaf R->V turn (p=0.014) and resets on Open Facing Spread (p=0.70 NULL)"),
    (1026, 1030, "synthesizes", "[1,030-Exp Milestone] Stars W0 gallows tag tracks Folio Mode 1/2 (Chi2=23.81, p=8.7e-5: Mode 1 4.0x non-gallows, Mode 2 2.2x t-gallows) while Para-Len/Prev-m/Adj-Repeat are NULL; audits 24/24 Layer-4 Pivot exps (Exp1007-1030, 0 plaintext words claimed)"),
    (1029, 1031, "narrows", "[Smooth vs Step LOPO] On 11 full Recto+Verso Stars leaves, NEITHER smooth linear drift (LOPO R2=-1.6%..+1.1%) NOR 2/3-block step changepoints (-2.3%..+1.4%, M2vM1 p=0.32..0.83) beat constant leaf mean, pointing to local AR(1) random walk rather than fixed drift or rigid blocks"),
    (1028, 1032, "derived_from", "[Layer-4 Pivot] Ranks all 50 individual stems on Stars Lag-1 chaining: only 1/50 survives BH-FDR (stem e z=+3.45, q=0.025) & 7/50 raw p<0.05 (e, ch, sh, i, lch, ed, t; mean z=+0.18), showing Top-50 chaining is driven by a handful of core carrier stems"),
    (1031, 1033, "synthesizes", "[330-Figure Milestone] 10D generative showdown vs Real MS 408 Stars: AR(1) local random walk wins #1 (d10D=1.172, Lz=+4.45/Rz=+5.88 matching MS408 +4.27/+4.34) beating straight-line leaf drift (1.475), Apicius (1.587), Universal Fatigue (1.636) & Indep Paras (1.666)"),
    (1033, 1034, "derived_from", "[Layer-4 Pivot] Direct Stars full-leaf Lag-1..4 exponential decay (86D: z=+9.4/+4.5/+3.0/+2.3 -> phi=0.639, half-life=1.55 paras; R18 phi=0.770) & M5_LeafReset_AR1_3Dial wins #1 on 10D (d=1.074, matching RV=+0.069, Spread=+0.015 & NMI=0.114)"),
    (1029, 1035, "derived_from", "[Layer-4 Pivot] Within same Mode 1/2, Same-Leaf R/V 86D cos (0.941) exceeds Conjoint Bifolia (0.914, p=0.045) while Conjoint==Non-Conjoint (0.906, p=0.58 NULL) & conjoint para boundaries are NULL -> discrete Mode=Bifolium, continuous AR(1)=Single Leaf"),
    (1032, 1036, "derived_from", "[Qualitative Separation] Identical Top-50 BH-FDR & Lag-1..4 showdown vs Latin recipes: Celsus/Apicius chain 3-4.6x broader across stems (meanZ=+0.51..+0.78, Apicius 5/50 BH-FDR & ingredients like cucurbitas; stem phi > affix phi), whereas MS 408 Stars has meanZ=+0.17 & longest memory in Right-18 Suffixes (phi=0.81)"),
    (1034, 1037, "derived_from", "[Layer-4 Pivot] Individual affix AR(1) persistence ranking: Left-18 has 8/18 BH-FDR<0.05 (meanZ=+1.77 = 10x Top-50: NULL/cho/qok/sh/ok/ch/ot/she) & Right-18 has 4/18 (meanZ=+1.58 = 9x Top-50: r/ey/edy/in), proving AR(1) memory lives overwhelmingly in affixes"),
    (1037, 1038, "derived_from", "[3-Way Coupling & Entry Clock] All 3 dial pairs sync partially within leaves (R18<->T50 z=+16.8, L18<->T50 z=+9.3, L18<->R18 z=+4.7) while keeping ~80-90% dial-specific variance; Lag-2 decay is 100% invariant to intervening paragraph length (4/4 MW p=0.57..0.90, partial p=0.41..0.83) -> discrete paragraph-entry clock"),
    (1034, 1039, "synthesizes", "[Layer-4 Pivot Closure] Calibrated 5-seed M5b_Calibrated_AR1_3Dial breaks d_10D<1.00 (#1 at 0.996, matching RV=+0.062, Spread=0.000, RVconc=76%, NMI=0.113), pointing to coupled 3-way latent AR(1) as the final micro-residual"),
    (1037, 1040, "derived_from", "[Update Rule Anatomy] Persistent 12-affix transitions are 100% time-reversible (AsymFrac vs LeafFlip p=0.85, Ramsey Skew3 z=-0.03) and continuous Gaussian random walk (ExKurtosis p=0.35, StepCV p=0.33, Top10% Energy p=0.33 vs matched AR(1))"),
    (1038, 1041, "derived_from", "[Stars vs Balneo Double Dissociation] Inside Stars paras, R18/T50 are flat (p=0.60/0.96) while L18 decays line-by-line (p=3.1e-4) & drops at para boundary (p=4.5e-5); crucially, Balneo runs on a WORD-COUNT CLOCK (4/4 partial rho=-0.31..-0.44, p=0.001..0.023) opposite to Stars' ENTRY CLOCK"),
    (1037, 1042, "derived_from", "[Cross-Section Audit] No per-para star-mark metadata in data/; Stars Persistent-12 chaining (z=+5.91) is weak in Balneo (z=+1.76) & NULL in Pharma/Herbal-A/Herbal-B (p=0.24..0.35), with 36-affix z-profile uncorrelated across all 4 sections (p=0.07..0.63)"),
    (1041, 1043, "derived_from", "[Balneo & Latin Word-Clock Control] Balneo decays line-by-line (p=4.6e-4) with ZERO drop at paragraph boundaries (p=0.67 NULL), and authentic Latin Celsus (p=0.001) & Apicius (p=0.002) BOTH follow the same word-count clock even on Stars lengths -> ONLY Stars uses an entry clock"),
    (1041, 1044, "derived_from", "[Left-18 Ablation] Genuine 1-line Left-18 inertia inside Stars paras survives BOTH line-position fixed-effect removal AND vertical Lev<=1 echo deletion (joint diff=+0.0359, p=0.021), while the Cross_L1 boundary drop vanishes (p=0.40 NULL)"),
    (1040, 1045, "derived_from", "[Latin Topic-Jump Showdown] Authentic Latin Celsus (Skew3 z=+2.97, StepCV +3.10, Top10E +2.86 p=0.013) & Apicius (Skew3 +5.79, ExKurt +2.94 p=0.010, StepCV +2.26) exhibit massive time-irreversibility & discrete topic jumps, whereas MS 408 Stars is pure symmetric Gaussian walk (Skew3 -0.19, StepCV -1.42)"),
    (1045, 1046, "derived_from", "[Stem Frequency-Band Jump Null] Across ALL 5 MS 408 stem bands (Top12, Top50, MidFreq 16-100, Rare 51-200, 33 Anchors) in BOTH Stars & Balneo, discrete topic jumps & time-irreversibility are 100% NULL, whereas authentic Latin Celsus & Apicius explode in Mid/Rare content bands (Skew3 z=+3.30..+6.90, StepCV +4.87)"),
    (1044, 1047, "derived_from", "[Left-18 R3 Anatomy] Under joint line-pos & vertical-echo ablation (R3), Stars Left-18 Cross_L1 STILL exceeds diff-para background (diff=+0.0907, p=2.47e-6 — does NOT reset at para breaks), driven by qok-/ot-/qo- (q_BH=0.019..0.042; LOO qok collapses p=0.46) and Diag L(i)->R(i+1) (p=9.7e-4)"),
    (1043, 1048, "derived_from", "[5-Section Clock Map] Currier B (Stars/Balneo/Herbal-B) ALL show cross-para line flow (R1 C86 XP1>BG p=9.5e-5..0.030) while Currier A (Herbal-A/Pharma) have ZERO cross-para flow (p=0.54..0.84); Balneo (rho=-0.415 p=0.0018) & Herbal-A (rho=-0.687 p=0.0008) run on word-count clocks, whereas ONLY Stars (N=242 rho=-0.015 p=0.81 NULL) runs on a discrete entry clock"),
    (1046, 1049, "derived_from", "[External Cipher/Closed-Code Jump Showdown] Timm-Schinner self-citation produces MASSIVE heavy-tailed jumps (Rare StepCV z=+4.70 p=3.3e-3, ExKurt +4.34), Macer verse & 3:1 Homophonic Celsus keep Skew3 (+2.97..+4.00), whereas 40-class many-to-one compression (RandHash Celsus/Apicius & Semantic Celsus) erases all jumps & asymmetry 100% identically to MS 408"),
    (1047, 1050, "derived_from", "[3x3 Zone R0 vs R3 Diagnostic] NOT an ablation bias: in raw R0 (0% deletion) the ENTIRE right column ->R of line i+1 carries Left-18 inertia (L->R p=5.5e-3, M->R p=0.042, R->R p=0.012) while the left column ->L is masked by W0 margin rules (p=0.23..0.44 NULL), persisting cleanly in R3"),
    (1048, 1051, "narrows", "[Illustration Control & Small-K Demeaning Self-Correction] Currier B Herbal-B clean unbroken boundaries flow strongly (p=3.8e-5; Scribe-2 p=1.5e-4) while illustration-interrupted reset (p=0.77), whereas Currier A clean boundaries are NULL (p=0.17..0.76); critically, 2000x order-permutation proves Herbal-A's rho=-0.687 (16/18 K=3, permNull=-0.482, perm_p=0.076) & Balneo's Exp1041 folio-demeaned rho=-0.415 (permNull=-0.259, perm_p=0.119) suffer small-K demeaning bias"),
    (1051, 1052, "derived_from", "[Bias-Free Word-Clock Re-Audit] Under 2000x order-permutation calibration, authentic Latin Celsus (StarsLen SecExc=-0.171 p=3.5e-3) & Apicius (FolExc=-0.323 p=9.99e-4) confirm genuine word-count clocks, whereas MS 408 Stars is clean NULL (SecExc=-0.029 p=0.301) and Balneo shows matching negative trend (SecExc=-0.185 p=0.082, underpowered at N=54)"),
    (1049, 1053, "derived_from", "[40-Class + State-Affix Triple-Signature Falsification] RandHash40 shrinks Latin StemZ (+0.66->+0.19) and hides stem jumps, YET Latin grammatical affixes are too weak (BH=0 vs MS408 13/36), while routing Latin topic state onto the Affix dial EXPLODES affix jumps (StepCV +5.97..+11.95, Skew3 +3.59..+6.49 vs MS408 -0.21/-1.51)"),
    (1051, 1054, "derived_from", "[Herbal-B vs Balneo <-> Gap Anatomy] All 11 Herbal-B interrupted para breaks are <-> plant-drawing wraps that reset flow (-0.111 p=0.771; Herbal-A inline <-> drops p=0.012), whereas Balneo flows right through pipe/nymph <-> wraps (para +0.151 p=4.96e-3; inline p=0.764 flat)"),
    (1053, 1055, "derived_from", "[Shared Leaf Subspace & Aperiodic FFT] All 11 Stars leaves share the SAME 1-2D affix subspace (36-affix 2D overlap 0.508 z=+22.39 p=9.99e-4; Pers-13 LOLO Var12=33.6%, HeldOut phi=+0.222), while pooled FFT matches aperiodic AR(1) (MaxPeak z=+0.67 p=0.495, Turns z=-1.41 p=0.166)"),
    (1055, 1056, "derived_from", "[Right-18 3-Scale Axis Unification vs Left-18 Orthogonality] In Right-18 suffixes, Stars within-leaf AR(1) PC1 aligns directly with BOTH Bifolium Mode 1<->2 (|cos|=0.693 p=1.80e-3, phi OnMode=+0.160 = 2.9x Orth +0.056) AND Zodiac 12-Month Solar Declination (|cos|=0.660 p=2.00e-3), whereas Left-18 prefixes walk on an orthogonal axis (p=0.189/0.831 NULL)"),
    (1052, 1057, "narrows", "[Stars 1-Line Clock Ablation] Dropping L_last & L0 collapses Exp1052's apparent Stars 1-line word-count clock to 100% NULL across all 4 dials (PureBody N=216: L18 p=0.357, T50 p=0.749, R18 p=0.139, C86 p=0.263), proving Stars has ZERO word-count clock at both paragraph and pure-body line scales"),
    (1056, 1058, "derived_from", "[Left-18 Independent Axis Anatomy] Stars Left-18 AR(1) PC1 is <NULL> (+0.80) vs qok (-0.40)/qo (-0.20)/ot (-0.18) (Z: ch/she vs ot/o/ok), orthogonal to Currier A<->B (p=0.985), length (p=0.20) & W0 gallows (p=0.10), mildly aligned with Scribe2-vs-Scribe3 (|cos|=0.481 p=0.040), and beats multinomial null (p=0.030)"),
    (1056, 1059, "narrows", "[Right-18 LOO/Z-Score/Cross-Section Audit] Right-18 3-scale axis survives ALL 6 LOO drops (drop -edy AR1vMode |cos|=0.670 p=4.2e-3, AR1vZod 0.504 p=0.030) & unit-variance Z-score (phi OnMode +0.217 = 4.8x Orth +0.045 p=9.99e-4; OnZodiac +0.153 = 3.0x Orth p=9.99e-4), and transfers to Balneo (OnZodiac p=7.0e-3) & Herbal-B (OnMode p=0.018); catches that Exp1055 raw single-leaf PC1 (0.576) ~ multinom null (0.557)"),
    (1056, 1060, "derived_from", "[Explicit Zodiac Polarity & 277-Para Overlap] Mode2(V:a) == Zodiac Summer (+23deg Gemini: -in/-r/-ar/-iin) & Mode1(V:e/-edy) == Zodiac Winter (-23deg Sagitt: -edy/-ey/-dy/-y) (signed cos=-0.575 p=0.0126); 277 paras separate cleanly (AUROC=0.876/0.763) with 41.3%-57.6% overlap & symmetric linear mean reversion around shifted leaf anchors (slope -0.92/-0.77, p<3e-12)"),
    (1060, 1061, "derived_from", "[Frozen Zodiac Axis Currier-B Scope] Frozen @Lz Zodiac Summer/Winter axis cleanly separates Herbal-B K=2 modes (AUROC=0.969, d=2.46, p=6.7e-6; PC1 |r|=0.897 p=3.5e-12) & Stars (AUROC=0.807, p=0.012; PC1 |r|=0.792) while Herbal-A is 100% orthogonal NULL (AUROC=0.541 p=0.50); Q20/Q13 physical nesting order is NULL (p=0.15..0.97)"),
    (1038, 1062, "narrows", "[Top-50 Stem Cross-Word Decoupling] Removing within-word orthographic co-occurrence collapses Stars Top-50 stem linkage to Right-18 ZodiacSummer from 13/50 -> 0/50 BH-FDR (stem 'e': r=-0.500 -> -0.149 q=0.154 NULL) and Left-18 from 6/50 -> 1/50 ('l' q=0.038), proving affix AR(1) walks run nearly independently of the Top-50 stem layer"),
    (1059, 1063, "derived_from", "[Hurwicz Bias Calibration & Balneo 18-Suffix Split] Balneo's orth phi (-0.165) was 100% Hurwicz small-K bias (OrthExc=-0.005 NULL), while Balneo OnZodiac is genuine positive AR(1) (FolExc=+0.243 p=5.0e-3, SecExc=+0.206 p=4.5e-3) driven by -ar (+0.239 p=0.017), -al, -hy & -iin (heavy Zodiac weight vs weak StarsMode weight); Herbal-B OnMode FolExc=+0.262 (p=0.017), Currier A 100% zero"),
    (1061, 1064, "derived_from", "[Herbal-B Single-Scribe Zodiac Mode, 16D Visuals & AR(1)] Scribe explains R^2=0.320 (p=0.013), YET strictly inside Hand 2 alone (n=20, 10 Summer/10 Winter), within-scribe PC1 vs frozen ZodiacSummer hits r=+0.913 (p=1.9e-8; Hand 5 r=+0.833 p=0.039); 16D visuals 0/16 BH-FDR raw & scribe-controlled; single-scribe Hurwicz AR(1) survives (Scribe2 Mode FolExc=+0.377 p=0.032, Scribe3 Zodiac +0.329 p=0.025)"),
    (1062, 1065, "derived_from", "[Rare/33-Anchor Cross-Word Decoupling & Pure Drop-e 49-Stem AR(1)] Strictly within leaves, Rare Rank51+ (cross r=-0.005 p=0.937) & 33 physical anchors (+0.021 p=0.722) are 100% decoupled from Right-18 & Left-18; meanwhile pure stem-space Hurwicz AR(1) (zero affixes) survives strongly even after dropping stem 'e' (Drop_e_49: Lag1Cos exc=+0.0688 z=+4.45 p=5.0e-4, LOLO PC1 phi=+0.115) & Top-5 stems (Drop_Top5_45: exc=+0.0411 z=+2.81 p=1.5e-3) — a genuine 3rd independent channel"),
    (1061, 1066, "derived_from", "[Herbal-A Orthogonal Right-18 Mode, Pharma Transfer & Visual/Quire Audit] Scribe-1 Herbal-A (n=95) K=2 mode is 99.1% Right-18 (AUROC=0.991, |r|=0.962 p=2.3e-16: <NULL> vs -in/-iin/-hy/-y), EXACTLY ORTHOGONAL (83-88.5 deg, p=0.55..0.92) to all Currier B axes; Pharma transfer NULL (|r|=0.011, AR1 p=0.222); 16D botanical visuals 0/16 BH-FDR NULL (min q=0.136), while Quire structure is significant (KW p=9.4e-3)"),
    (1065, 1067, "refutes", "[Drop-e 49-Stem Affix-Residual Collapse, Jumps & Transfer] Drop_e_49 LOLO PC1 correlates strongly within leaves with R18_Mode (r=+0.497 p=1.1e-18), R18_Zodiac (+0.376 p=1.0e-10) & L18_AR1 (-0.133, Joint R^2=0.274); after linear within-leaf residualization against R18/L18, BOTH 1D LOLO PC1 (exc=-0.045 z=-0.76 p=0.781) AND full 49D Drop_e AR(1) (Lag1Cos exc=-0.0036 z=-0.23 p=0.599) COLLAPSE TO NULL — honest self-correction that Drop_e_49 AR(1) is a projection of affix dynamics rather than an independent 3rd stem channel; raw 1D steps show symmetric heavy tails (ExKurt z=+5.52, TimeRev z=-0.01), cross-section transfer 0/4 NULL"),
    (1066, 1068, "derived_from", "[Herbal-A Orthogonal R18 Scale, Variance Decomposition & Confound Audit] Herbal-A own Right-18 axis has ZERO within-folio AR(1) (K>=3 FolExc=-0.064 p=0.728, SecExc=-0.054 p=0.808); nested SS decomposition: Quire 11.7%, Bifolium-in-Quire 30.0% (perm p=0.161), Leaf-in-Bif 27.4%, R/V 31.0% (same-leaf R/V r=+0.404); 5 surface confounds explain R^2=47.4% (mean_word_len r=+0.393 p=8.2e-5, folio_hapax -0.327 p=1.2e-3, rare_stem -0.236 p=0.021), reducing Ashman D 1.431->0.990 (post-confound Bifolium-in-Quire 20.3%, perm p=0.0365)"),
    (1064, 1069, "derived_from", "[Herbal-B Hand-2 Bimodality, Quire vs Bifolium Variance & 3-Scribe Map] Hand-2 (n=20) 1D bimodality Ashman D=3.27 / dBIC=-3.68 is NS under 1000x Gaussian bootstrap (p=0.245/0.270); nested SS decomposition reveals Quire=63.9% vs Bifolium-in-Quire=2.4% (perm p=0.272 NULL), Leaf-in-Bif=23.4%, R/V=10.3% (conjoint raw r=+0.855 collapses to q-dm -0.545; same-leaf R/V r=+0.804 p=5.1e-3); 3-scribe map shows Hand-2 Summer/Winter split is Quire-block driven (Quires E/G Summer vs D/F Winter)"),
    (1067, 1070, "derived_from", "[Stars Post-Affix Stem Info Budget vs Latin & Heavy-Tail Ablation] 11-leaf/277-para matched template: 91.9% of Stars 50D stem leaf variance (raw 0.1584) is shared with 36 affix dims, leaving absolute post-36affix Leaf R^2 excess 0.0128 (8.1%, p=5.99e-3) comparable to Celsus 0.0161 (47.1% of raw 0.0342, p=9.99e-4), while Rare LeafMI is 2.5x lower (0.0987b vs 0.2428b); 4-stage heavy-tail ablation collapses Drop_e_49 StepCV z +3.07->+0.61 (p=0.55 NS) & Top10E z +3.59->+1.15 (p=0.25 NS), halving ExKurt z +5.52->+2.79"),
    (1069, 1071, "derived_from", "[Currier-B 3-Section Within-Quire 3-Tier Variance & Shared-Quire Tendency] Unified within-quire 3-tier variance shows NULL Bifolium-in-Quire across all 4 groups on Right-18 (p=0.106-0.524) & Left-18 (p>0.66); Herbal-B WithinQ-DiffScribe (0.0503, n=16 pairs in Quire F) < CrossQ-SameScribe (0.0697, n=152) yields leaf-block quire-label perm p=0.0474 (folio-level perm p=8.00e-4; Quire T H@ is n=1, H5 is all-Winter), suggesting quire-block clustering consistent with Vorlage, session, or assignment"),
    (1068, 1072, "derived_from", "[Herbal-A Physical Lock Unit: 4p Conjoint Bifolium == 2p Same-Leaf R/V > BG] Across all 4 spaces raw & post-5-confound, 4p conjoint diff-leaf cosine matches 2p same-leaf R/V and exceeds non-conjoint BG in 4/4 spaces (post-5-confound Left-18 Conj=+0.0513 vs R/V=+0.0512 vs BG=-0.1387, both p=5.0e-4, PC1 Bif-in-Q=53.7% p=9.99e-4; All-86D PC1 Bif-in-Q=27.2% p=2.0e-3; intact 8-leaf quires A,B,C,D,G Conj +0.0500 & R/V +0.0197 both > BG -0.1076)"),
    (1072, 1073, "derived_from", "[Herbal-A Left-18 4p Lock Prefix Anatomy, Pharma Transfer & 16D Visuals] Post-5-confound Left-18 PC1 (Bif-in-Q=54.5% p=0.0010, cos=0.907 vs raw) is driven by cho- (+0.606, Bif=40.6% q=0.0090) & <NULL> (+0.241, Bif=40.3% q=0.0450) vs y- (-0.432) & da- (-0.351) (2/18 BH-FDR<0.05); ZERO transfer to Currier-A Pharma (n=16, |cos|=0.033 perm p=0.897, |r|=0.073 p=0.787); 0/16 16D visuals BH-FDR<0.05 post-5-confound (Raw 2/16, Mantel r=-0.028 Q-strat p=0.648 NS)"),
    (1071, 1074, "derived_from", "[Stars Q20 4p Bifolium vs 2p R/V Reconciliation & B=6 Power] Exp1071 NULL (30.0% p=0.531) was specific to unweighted ZodiacDeclCorr; ZodiacPC1 (69.0% p=0.029), StarsMode PC1 (73.7% p=0.030) & All-86D PC1 (83.5% p=0.0096, Conj_r=+0.846 p=0.034) all confirm significant 4p bifolium lock (5/6 sheets ZodiacPC1 sign-concordant, B5 f107/112 splits); All-86D multivariate cosine proves strict 2p R/V (+0.4735 p=2e-4) > 4p Conj (+0.2109 p=0.0082) > BG (-0.0944) with direct within-bif perm R/V-Conj=+0.2626 (p=0.0010); B=6 power is 27.1% at 40% true var and 81.2% at 80%"),
    (1070, 1075, "derived_from", "[Stars Post-36-Affix Residual Stem Localization vs Celsus & Rare c=2 Contrast] Per-stem post-36affix Leaf R^2 yields 0/50 BH-FDR<0.05 in Stars (3/50 raw p<0.05: a/ek/y, q>=0.275, peaking on f111, grad |r|=0.232) vs 3/50 BH-FDR<0.05 in matched Celsus (9/50 raw); subsampling Celsus Rare (N=6350->2533) equalizes AllMI (0.0971b vs Stars 0.1080b), showing the raw 2.5x Rare MI gap was Zipf-tail size, YET c=2 single-leaf exclusivity diverges sharply: Stars 11/143 (7.7%, 0.82x null) vs Celsus Matched-N 36/189 (19.1%, 2.06x null, Fisher p=2.21e-3; Full 89/312=28.5%, p=1.05e-7)"),
    (1075, 1076, "derived_from", "[Codex-Wide Raw vs Stem c=2 & c=3..5 Rare Burstiness (100x CI & Controls)] Refines Exp1075: on zero-stripping Raw surface words, MS 408 Stars c=2 single-leaf exclusivity is 16.5% (1.80x null; sameP=2.44x, diffP=1.76x), NOT 0.82x (which was specific to peeled stems); all 5 MS 408 sections sit in a moderate 1.25x-2.60x band (Balneo 1.25x, Herbal-B 1.58x, Pharma-A 1.64x, Stars 1.80x, Herbal-A 2.60x), cleanly above Greshko Naibbe (0.90x), matching Old Italian (1.41x, Fisher p=0.926), and far below Celsus (3.29x, 100x match 3.26x [3.12,3.41], Fisher p=1.36e-6), Ancient Greek (3.73x), Classical Chinese (4.09x) & Timm-Schinner Self-Citation (6.65x, sameP 73.92x)"),
    (1074, 1077, "derived_from", "[Stars Q20 B5 Audit & 2p R/V Mechanism: Boundary AR(1) vs Leaf Anchor] On the 11 complete Q20 R/V leaves, exact 2^11 sign-flip permutation proves boundary-adjacent r_last<->v_first similarity strictly exceeds distant same-leaf r_first<->v_last in 3/3 spaces (All-86D 1p +0.324 vs +0.098 p=0.0020, 2p +0.383 vs -0.014 p=0.0015; Left-18 2p +0.482 vs -0.053 p=0.0015; Right-18 2p +0.282 vs +0.049 p=0.0156), while distant same-leaf vs diff-bifolium BG is NULL (All-86D p=0.085) — proving Q20's extra 2p R/V lock is boundary-crossing AR(1) continuity, not a static leaf anchor; sheet B5 (f107/f112) keeps normal R/V (+0.562) while ONLY conjoint cosine drops (-0.110)"),
    (1073, 1078, "derived_from", "[Herbal-A cho-/<NULL> vs y-/da- Pure Interior & Shared-Stem 4p Lock] Excluding ALL P0 & W0 tokens (6,742 interior tokens) preserves Herbal-A's Left-18 4p bifolium lock intact (PC1 Bif-in-Q=51.7% p=0.0005; strict no-Wlast 53.5% p=0.0005; cho- 36.7% p=0.0005, <NULL> 39.1% p=0.0050, y- 35.2% p=0.0125, da- 31.8% p=0.0140); despite strong slot preferences (cho- 80.3% Int, y- 35.5% W0, da- 30.8% W_last), restricting strictly to 73 identical shared interior stems (2,225 toks) still locks at Bif-in-Q=44.3% (p=0.0005, Conj_r=+0.678)"),
    (1077, 1079, "derived_from", "[Stars Q20 Marginal Star Raw-Image Detection & Text-Mode Audit] 1D vertical peak detection on 23 Q20 150dpi scans (p184..p206) matches 273/285 (95.8%) IVTFF paragraphs (RED=57, YELLOW=57, UNFILLED=159); 0/22 star-feature x text-mode pairs survive within-leaf 5,000x permutation BH-FDR<0.05 (R18 Summer-Winter KW H=1.75 p=0.417 NS; B5 sheet RED 27.5% vs 19.4% p=0.251 NS)"),
    (1061, 1080, "narrows", "[Zodiac Summer/Winter Stem & Raw Vocab Transfer to Currier B & Pharma] Zodiac Summer vs Winter @L labels transfer strongly into Currier B Summer vs Winter body prose at Raw Word (OR=1.49 p=1.17e-6) and Content Stem (-Top20: OR=1.92 p=2.24e-9, folio perm r=+0.592 p=0.0002; Stars OR=2.02), yet COLLAPSE COMPLETELY TO NULL once stem-internal a/e vowels are stripped (No-a/e Consonant Skeleton: Pooled OR=1.17 p=0.108 NS, r=+0.019 p=0.442 NS; Stars/Herbal-B/Balneo all NS), proving the Zodiac<->Currier B link is 100% word-wide a/e+suffix mode, not shared seasonal roots"),
    (1078, 1081, "derived_from", "[Herbal-A Scribe-1 Raw-Image Physical Production Audit] Extracting 12 ink/pigment/layout/parchment features from 87/95 Scribe-1 Herbal-A 150dpi scans proves iron-gall writing ink darkness itself locks at 4p bifolium level (Bif-in-Q=84.8%, Conj_r=+0.679, p=0.0015, q_BH=0.018), and ALL 3 ink features correlate within-quire with Left-18 PC1 (warmth r_wq=+0.432 q=0.0004, hue r_wq=+0.359 q=0.0038, darkness r_wq=-0.320 q=0.0101) while 0/9 pigment/layout/parchment features survive; Ink_3D explains R^2=20.1% of L18 PC1, and post-Ink3D residual still locks at 81.6% (p=0.0005)"),
    (1081, 1082, "derived_from", "[Currier B 3-Section Text-Masked Raw Ink Audit] Across 68 OCR-verified Currier B folios (Q20=23, Q13=19, Herbal-B=26) using strict text-line masking (14px paint exclusion + horizontal stroke-crossing rows), 0/36 Ink x {R18 Summer-Winter, L18} tests survive BH-FDR<0.05 (Pooled R18 x ink r=+0.158 p=0.188 NS), proving Currier B Summer-Winter a/e mode is NOT an ink-batch artifact; Q20 11-leaf R/V ink continuity is strong across all 3 channels (r=+0.693..+0.713, p<=0.018) and discordant sheet B5 (f107/f112) shows the largest conjoint ink L2 jump of all 6 sheets (14.28 vs mean 6.35)"),
    (1080, 1083, "derived_from", "[Zodiac 12-Medallion Annular Ink & Pigment Audit] Masking out central medallions (r<0.30, excluding later month glosses & animals) across all 12 Zodiac folios (p128..p135) shows raw ink warmth vs declination (r=-0.738) is a foldout-scale + binding-order confound; controlling order & foldout collapses ALL 8 features to 0/8 BH-FDR (ink_warmth part r=-0.149 p=0.642 NS; full-res 6 single pages r=+0.026 p=0.958 NS)"),
    (1080, 1084, "refutes", "[Herbal-A 1-Page=1-Plant Headword Re-Mention & Recipe Citation Showdown vs Real Herbals] Real 1-entry-per-herb pharmacopoeias re-mention their headword plant name in the 2nd half at 58.8% (Shennong Bencao, 11.31x rand, p=3.5e-70) and 58.4% (Bencao Gangmu, 5.41x, p=3.4e-49) and cite titles in Shanghan Lun at 1.36x rand (p<=0.017), while Celsus V Top-3 TF-IDF re-mentions at 27.0% (1.77x); by contrast MS 408 Herbal-A (n=95) falls BELOW random body words on EVERY headword definition (Raw P0=1.1% [0.08x], Gallows-Stripped P0=8.4% [0.86x], No-a/e P0=11.6% [0.85x], Top-3 TF-IDF=4.2–7.4% [0.31–0.55x]) and shows ZERO excess citation in Pharma @L or Stars Q20 (p>=0.42 NS)"),
    (1084, 1085, "derived_from", "[Stars Q20 1-Para=1-Recipe Audit: Freq-Matched Re-Mention & Pure-Interior 1st->2nd Shift] With corpus-frequency-matched non-hapax baselines, Stars Q20 (n=285) shows ZERO topical re-mention (Raw Top3_NH 3.5% vs 4.1% [0.87x p=0.796]; No-a/e 2.2% vs 4.0% [0.56x p=0.989]) vs Shanghan Lun (1.55x) & Celsus VI (1.36x); however, strictly excluding Line-1 & Final-Line, Q20 exhibits a REAL pure-interior 1st-half->2nd-half directional shift (Raw JSD z=+3.37 p=0.0030 CV5=57.9%; No-a/e z=+2.56 p=0.0130 CV5=55.0%, intermediate between Shanghan Lun z=+11.35 and Celsus VI z=+0.01)"),
    (1081, 1086, "derived_from", "[Pharma f88-f102 Raw Image Audit (16 Folios, 8 Single + 8 Foldout)] Controlling foldout scale across all 16 OCR-verified Pharma panels yields 0/28 BH-FDR<0.05 between jar/plant pigments or text-masked ink and @Lc/@Lf or Herbal-A frozen Left-18 (full-res 8: 0/28 p>=0.128), while replicating the strong @Lc vs @Lf lexical contrast (-r/-l 8.33% vs 30.73%, p=4.23e-3; len 6.94 vs 5.67, p=1.29e-5)"),
    (1084, 1087, "narrows", "[Herbal-A Frequency-Matched Non-Hapax Audit & Pure-Interior 1st->2nd Shift] Controlling corpus frequency & removing hapaxes resolves Exp1084's <1x deficit completely: Herbal-A Top3_NH snaps from 0.30x->1.53x Raw (5.3% vs 3.4%, p2s=0.169 NS) and 0.12x->1.02x No-a/e (6.0% vs 5.9%, p2s=0.890 NS), ruling out anti-repetition while confirming Herbal-A lacks real herbal re-mention (Shennong 27.7% [2.65x], Bencao 39.3% [1.96x]) and lacks pure-interior 1st->2nd shift (Raw z=+1.43 p=0.089 NS, No-a/e z=+0.34 p=0.336 NS vs Shennong z=+70.75, Bencao z=+5.18)"),
    (1085, 1088, "narrows", "[Stars Q20 Pure-Interior 1st->2nd Shift Dissection] 100% of Q20's interior shift (Raw z=+3.23) is driven by Left-18 prefixes (z=+8.05, 6/18 BH-FDR: d/she/y -> NULL/a/ot) plus line-final stem m (q=0.0044); linearly residualizing all 36 affixes collapses pure stem & skeleton residuals to complete NULL (Stem50 z=-0.71 p=0.761 CV5=45.8%; NoAE Skel z=+0.05 p=0.445) vs real Shanghan Lun content residual (z=+3.74 p=0.0010); Deep[2:-2] (n=22) is NULL (z=-0.37) and Balneo Q13 (n=78) is complete NULL (Raw z=-1.03, L18 z=-0.13)"),
    (1086, 1089, "derived_from", "[5 Object-Linked Label Vocabularies Independence & Body-Slot Mapping] Controlling Currier A/B & word length, 5-way separation survives through NoAE_Stripped_Stem (z=+1.91 p=0.0265; Affix_Stem z=+4.28 p=0.0005), driven heavily by deep @Lz vs @Ls separation (NoAE_Stem z=+7.43 p=0.0005), whereas within-Currier-A @Lc vs @Lf collapses on stripped stems (z=+0.38 p=0.331 NS). Frequency-matched body-slot mapping yields 0/15 BH-FDR on Stars Q20 1st-vs-2nd half, while confirming @Lf->HerbalA (1.49x) & Wlast (1.67x) and @Lz avoiding W0 (0.53x)"),
    (1086, 1090, "synthesizes", "[Final Untapped Raw-Image Pigment Audit: Balneo Q13 (20pp) + Astro/Cosmo (20 Panels + Rosettes)] Across all 20 OCR-verified Balneo Q13 pages (0/20 BH-FDR) and 20 OCR-verified Astro/Cosmo panels controlling foldout scale (0/32 BH-FDR, 0 OCR mismatches), visual pigments and layout features show ZERO BH-FDR links to text, completing the all-7-section raw-image audit of MS 408"),
    (1089, 1091, "derived_from", "[@Lz vs @Ls Consonant-Stem Separation with Strict Currier A/B Control] Both @Lz (333) and @Ls (80) are 100% Scribe 4; although @Ls is Currier-A-shifted (+0.551 vs +0.151, p=0.016), stratifying strictly by Length x Currier_logOR_AB preserves strong separation across all 4 levels (Raw z=+12.31, Affix_Stem z=+11.59, NoAE_Stripped_Stem z=+5.33 p=0.0002, AUROC 0.551->0.681), driven by distributed consonant bigrams (0 individual stems BH-FDR)"),
    (1089, 1092, "derived_from", "[Raw-Image Right-Margin Crowding vs Wlast & <-> Physical Barrier] Across 21/23 OCR-verified Q20 pages (r=+0.7069 width vs chars, 704 normal lines), Wide-margin Wlast (-m=24.68%) == Tight-margin Wlast (-m=27.54%, p=0.529 NS; partial r=-0.027 p=0.479) while Wide vs Interior (0.56%) is p=1.12e-63, and Full-IVTFF Pre-<-> physical barriers show ONLY -m=2.42% vs Normal Wlast 15.55% (p=8.74e-29) while shortening words (4.25c vs 4.89c, p=6.36e-23) and enriching @Lf_raw (18.98%)"),
    (1088, 1093, "synthesizes", "[5-Fingerprint Hard Scorecard on Exact Q20 11-Leaf / 277-Para Template] Only MS408_StarsQ20_Real (5/5) and Model_ManyTo1_Stem50_ContAR1 (5/5) pass all 5 hard fingerprints simultaneously; all plain languages (Latin 0/5, Shanghan Lun 2/5, Old Italian 4/5 failing h2/len), 15c encodings (Homophonic 3/5, Syllabary 3/5, Abjad+Affix 2/5, Abbrev 3/5, Cardan 3/5), Naibbe (3/5), and Timm-Schinner (1/5) FAIL"),
    (1091, 1094, "derived_from", "[@Lz vs @Ls Tag-Type & Folio-Block/LOFO Audit] Isolated-only @Lz (34) vs @Ls (60) survives Length x Currier_logOR_AB (Affix_Stem z=+4.63 p=0.0002; NoAE_Stem z=+2.21 p=0.0244) while within-Zodiac @ vs & is NULL (z=+0.47); Folio-block perm passes (NoAE_Stem z=+4.37 p=0.0008), LOFO AUROC jumps 0.503->0.636 (Raw 0.754); 5/42 consonant bigrams pass BH-FDR (ch 4.71x q=0.0002, m$ 0% vs 2.72% q=0.0119), correlating with Zodiac solar decl (rho=-0.709 p=0.010)"),
    (1093, 1095, "derived_from", "[7-Fingerprint Hard Scorecard & 15c Human-Executable Encoders] Tightening FP5 to h2<=1.85 and adding FP6 (Bifolium/R-V) & FP7 (Wlast -m & Line-Break Reset): MS408_StarsQ20_Real scores 7/7 while NO tested 15c human-executable encoder hits 7/7 (best HumanEnc5_Ital_FullSlotAR1 = 5/7, failing FP3 c2=1.09x & FP7 seam MI strength; Plain OldItalian = 4/7 failing FP5/6/7; Plain Latin & Timm-Schinner = 1/7)"),
    (1092, 1096, "derived_from", "[Herbal-A Pre-<-> Truncation vs Complete Regular Short-Word Selection & Raw-Image Contour Distance] Pre-<-> words retain normal Voynich endings (Herbal-A 96.61% vs LenMatch 96.50% p=1.00; Full 97.40% vs 96.62% p=0.383) with zero excess truncation prefixes in Herbal-A (1.13% vs 0.62% p=0.295 NS) and 78.25% regular interior attestation; across 15 OCR-verified Herbal-A pages (n=115 <-> lines), physical left_span_px before plant contour positively correlates with Pre-<-> word length (r=+0.2474 p=0.0064), refuting mid-word chopping while remaining consistent with both simple word-wrap and on-the-fly short-word selection (disentangled in Exp1099)"),
    (1095, 1097, "derived_from", "[7-FP Minimal Sufficient Spec & Plaintext Information Survival Frontier] Adding strong left->right seam reset & leaf rare-stem sheet lifts Old Italian encoder to 6/7 (clearing FP2-FP7: c2=1.81x, h2=1.85, ret=3%), yet excess plaintext MI survival is only 17.8% (Latin 11.4%), collision=12.8x (15.5x), Bayes content-word decoding ceiling=22.0% (20.3%); raising capacity to preserve 56-65% content recovery immediately collapses structural fidelity to 3/7"),
    (1094, 1098, "derived_from", "[@Lz vs @Ls ch/sh Exclusion & &Lz Ring-Final -m Audit] Stripping ch/sh or dropping ALL ch/sh tokens (Lz=295, Ls=52) preserves @Lz vs @Ls separation (FolioBlock z=+4.29 p=0.0016, Iso z=+3.64 p=0.0012) and STRENGTHENS Zodiac solar declination correlation (rho=-0.765 p=0.004); @Lz -m (8.15% vs @Ls 0.0%) peaks in isolated @Lz (17.14%, 6/35) rather than multi-word &Lz final vs non-final (p=0.321 NS)"),
    (1096, 1099, "refutes", "[Simple Greedy Word-Wrap Refutation at <-> Barriers] Pure greedy word-wrap on the exact Herbal-A gap template (MS408, Latin, Old Italian) predicts massive Post-<-> overflow lengthening (+0.532c to +1.043c, p<=5.88e-25), near-zero Pre-<-> shortening (-0.036c NS), zero cap-length correlation (r=-0.001), and zero RegAtt deficit (-0.68pp); Real MS408 shows the opposite on 4/4 predictions (Full Pre -0.583c p=3.46e-16, Post -0.087c p=0.111 NS; Herbal-A Pre -0.278c p=1.66e-3, Post +0.188c p=0.091 NS), refuting simple verbatim word-wrap"),
    (1099, 1100, "derived_from", "[Post-WordWrap 3-Hypothesis Showdown & Normal Wlast->NextW0 Audit] Refutes Hyp A (mid-word split: Post-<-> StdInit=99.84%, Left-18=95.11% vs Int 84.67% p=1.13e-15, Pre+Post in vocab 5.05% vs Adj 9.80% p=2.86e-5) and Hyp B (local swap: rho(Pre,Post)=+0.1243 positive, gap lines shorter overall 4.737 vs 5.039); on normal line breaks, ParaStart_W0 (no prior line!) is even longer (6.009c +1.061c p=2.65e-17) than NextW0 (5.383c) while Wlast shortens (-0.268c p=2.65e-21 vs SimWrap +0.058c NS), confirming line-initial rule + on-the-fly line-end shortening"),
    (1098, 1101, "derived_from", "[Pure Consonant Skeleton NoAEOY/NoAEOYI Dissection of @Lz vs @Ls & Cross-Sectional -m Unit-Final Audit] All 4 BH-FDR residual chars after Drop_CHSH_NoAE are pure consonants (@Ls c,h vs @Lz l,m; o,y NS). Stripping a/e/o/y (and i) preserves @Lz vs @Ls separation (NoAEOYI FBlk z=+4.29 p=0.0008, ZodDecl rho=-0.744 p=0.006), while removing -m collapses ZodDecl to NS (rho=-0.460 p=0.133) leaving pure consonant l/r vs c/h/t (FBlk z=+3.26). Cross-sectionally, -m marks unit-final slots in labels (1-word 5.31% vs interior 0.94% p=4.74e-17; multi-final 11.02% vs non-final 2.41% p=2.85e-3) with strong section dependence (Q20 23.18%, @Lz/@Lf ~8.7% vs @Ls 0/67=0.0%)"),
    (1097, 1102, "derived_from", "[Reversible & Quasi-Reversible 80-100% Plaintext Encoders vs 7 Hard Fingerprints] 0/8 reversible/quasi-reversible encoders (SyllableSlot 100%, Polyalphabetic Volvelle 100%, Lexical 1-to-1 Homophonic Affix 85-93%, Quasi-Rev Top1500 81-88% on Old Italian & Latin) clear 7/7 (max 6/7 Ital_Rev4); ALL 8/8 structurally fail FP5 (h2<=1.85 & len 4.5-6.2 & std<=2.2) because preserving >=80% plaintext lexicon forces h2>=2.47 (vs MS408 1.76) or bloats word length to 7.35-9.03c"),
    (1100, 1103, "derived_from", "[Pure-Interior Word-Length Gradient vs Two-Boundary Steps & 39-Page Raw-Image Width/Indent Audit] Normal-line pure interior (W1..W-2) is flat in Herbal-A (n=813, rho=-0.010 p=0.490 NS, W1->W-2 d=-0.007c NS) and near-flat in Stars Q20 (n=798, W1->W-2 d=-0.013c p=0.587 NS, tiny rho=-0.046 vs massive boundary steps ParaStart_W0 +1.349c p=1.82e-34 and Wlast -0.508c p=2.68e-17); on 39 OCR-verified raw pages (0 mismatches: Q20 19/23 r=+0.7054, Herbal-A 13/16 r=+0.4367), physical left indent & line width show zero adaptation to W0 length/gallows or raw mean word length (Q20 Indent x W0_len r=-0.048 p=0.244 NS, Width x W0_len r=+0.025 p=0.528 NS, ParaStart vs NextLine Indent p=0.698 NS)"),
    (1101, 1104, "derived_from", "[@Lz vs @Ls Pure Consonant Skeleton Final Closure: Bench-Gallows, -m, and -l Suffix Leakage] Bench-gallows (cth/ckh/cph/cfh) are enriched in @Ls (15.38% vs 1.36%, p=4.74e-5) while raw final -l is NOT higher in @Lz (12.20% vs 15.38%, p=0.502 NS; internal l is higher 29.15% vs 15.38%, p=0.043). Removing ch/sh, bench-gallows, -m, and final -l (C4, Lz=291, Ls=44) completely collapses Zodiac 12-month solar declination to NULL (rho=-0.291 p=0.358 NS; C6 NoAllL rho=-0.179 p=0.578 NS) and isolated @-only tags (Iso z=+1.50 NS), leaving only a weak folio consonant tilt (@Ls d 37.9% vs @Lz 12.2% q=0.010; FBlk z=+4.13 p=0.0008, LOFO AUROC 0.454->0.586, 0 BH-FDR bigrams)"),
    (1102, 1105, "derived_from", "[Zero-Loophole Proof: Optimal Reversible Codebooks Across 4 Languages vs 7 Hard Fingerprints & Shannon Capacity] 0/12 optimal codebooks across Shanghan Lun ZH, Shennong Bencao ZH, Old Italian, and Latin Celsus clear 7/7: Opt1 (1-to-1 frequency-rank bijection onto attested MS408 vocab) forces FP5 pass (h2=1.54-1.83) yet ALWAYS breaks FP1 & FP7 (ret=100%, max 4/7); Opt2 (affix-separated optimal stem + AR1 + seam reset + -m) clears FP6/FP7 yet ALWAYS breaks FP5 (h2=2.37-2.56, max 5/7); even Opt2b (K=100 capacity-bounded, 41-60% collision loss) fails FP5 (h2=2.21-2.24). Dual wall: MS408 H(Stem)=6.579 bits < H(Plain) 8.48-10.17 bits, AND independent MS408 affix+stem yields h2=2.44-2.68 even at K=50"),
    (1103, 1106, "derived_from", "[3-Layer Mid-Paragraph Line-Break Audit: Autonomous Unit vs Running Prose] Across 4 MS408 sections vs 5 external controls, mid-paragraph line breaks completely reset Layer-1 boundary MI (Q20 Char 1.7%, Affix -1.1%; Q13 1.9%/1.3%; Herbal-B -7.4%/-30.7% vs Celsus 105.1%, OldItal 101.7%, Shennong 97.2%) and show ZERO Layer-3 rare c=2 adjacent-line carry-over (Q20 0.82x p=0.964, Q13 0.90x, Herbal-A 0.90x; SameLine elevated 1.29x-1.54x matching Dante Inferno verse 1.69x/0.81x, opposite to Celsus 1.30x p=0.002, Shanghan 1.74x p=0.002, Shennong 1.24x p=0.002), while retaining only weak Layer-2 adjacent-line affix AR(1) (Q20 Right +0.049 z=+2.27; Q13 Right +0.070, Left +0.064)"),
    (1105, 1107, "derived_from", "[Conditional Stem Capacity H(Stem|L18,R18,Slot), Coupled-Table Encoders & Low-Entropy Structured Records] In MS408 Q20 (N=10,291), conditioning on (L18,R18,Slot) cuts stem entropy from 6.579 bits to H_plugin=2.306 / H_MM=2.443 bits (5-fold OOS CE 4.774; Full @P 2.630 / MM 2.761 / OOS 4.635), leaving <=4.8 bits/word residual payload. Coupled-table attested-word encoders (Opt3a FrameFirst & Opt3b StemFirst) across 4 languages still score 0/8 on 7/7 (Opt3a max 5/7 with 43-52% collision & h2~2.10; Opt3b max 4/7 with h2=2.07-2.23). Among low-entropy records, Tangtou Gejue real corpus fails (2/7, h2=2.06) while H<=5.4b structured benchmarks (Apothecary Dosage 4/7 h2=1.82 FP5 PASS; Ephemeris 4/7 h2=1.79; Computus 3/7 h2=1.79) enter MS408's h2<=1.85 zone"),
    (1090, 1108, "derived_from", "[Q13 Balneological All 20 Pages Raw-Image @Ln Spatial Bands & Local Prose Echo] Across all 20 OCR-verified Q13 raw pages (f75r-f84v, p136-p155, 0/20 mismatches; 63 @Ln tokens on 8 folios, 25/63 blob-matched), @Ln word length differs across Upper/Middle/Lower bands (5.03c vs 4.40c vs 5.69c, Kruskal p=0.011) but -m (0/63) and R18_SW (p=0.218) do not, Green Hi vs Lo is 0/3 NULL, and within-folio 3,000x permutation JSD is 0/6 NULL (Upper vs Lower Raw p=0.261, NoAE p=0.164, NoAEOYI p=0.173; Green p>=0.267). Local reappearance in the nearest same-page @P paragraph is 0/4 NULL (Raw 1/63=1.59% vs FreqMatch 0.85 p=0.596; NoAE 3/63=4.76% vs 1.18 p=0.110 NS)"),
    (1081, 1109, "derived_from", "[Contradiction #1 Closure: Herbal-A Visual Hits vs Exp1081 Ink 3D + Left-18 PC1 + 4p Bifolium FE] Across n=87 Scribe-1 Herbal-A folios (8 quires, 23 bifolia, 100% OCR-verified raw 150dpi images), vert_centroid & root_to_canopy correlate with ink_luminance_drop (r=+0.367/+0.355) and Left18_PC1 (r=-0.335/-0.286) while green_foliage is orthogonal (p>=0.52). Under full T3b control (Bifolium FE + Ink3D + L18 + Layout, 2,000x within-bifolium perm): Arch1 vs vert_centroid (+0.287 p=0.0225) & root_to_canopy (+0.312 p=0.0100) and w0 S:ol vs green_foliage (-0.254 p=0.0345 vs medial NULL -0.094 p=0.458) survive; Arch2 attenuates to NULL (p=0.082/0.168); Exp328 44-pair BH-FDR perm yields 0/44 across all tiers (P:ch collapses under Ink3D+L18, RF:t/G:t collapse under Bifolium FE, only RF:h survives T3b asym q=0.0205)"),
    (926, 1110, "derived_from", "[Contradiction #2 Closure: 5-Dial (P|G|V|RF|S) Swap vs Stars Q20 Pure Atomic Rare Stems] Reconciling Exp362/363 vs Exp905/926/929 on Q20 (25 folios, 292 paras, 11,586 tokens): under 200x within-5-dial random swap, All-Tokens shows excess above 5-dial (Rare_Lev2+ 2.36x vs 1.60x z=+4.49 p=0.005; Rare_Lev3+ 4.51x vs 1.93x z=+4.73 p=0.005; Pure_Atomic_Rare 4.08x vs 2.35x z=+3.49 p=0.010), BUT restricting strictly to multi-word swappable 5-dial cells (cell_size>=2) collapses Pure_Atomic_Rare to NULL (1.91x vs 1.68x, 75.1% retained by 5-dial, z=+0.41 p=0.343) and Rare_Lev2+ to NULL (z=+1.81 p=0.055), while ONLY Rare_Lev3+ (n=8 events, 7 stems) survives (4.32x vs 1.89x z=+3.83 p=0.010). Anatomy: 72.7% (8/11) of Pure_Atomic_Rare leaf-shared events span >=2 distinct 5-dial cells"),
    (1107, 1111, "derived_from", "[Internal-Statistics Phase Capstone: Reversible H_max Phase Transition & 8th Fingerprint (FP8)] Under Opt3b_StemFirst_Coupled (Dec=100%) on Q20 11-leaf template, sweeping H_in=1.90..7.48 bits pins the exact reversible h2<=1.85 phase transition at H_max~4.80b (h2=1.84 at 4.80b -> 1.89 at 5.68b, 0/7 sweep points reach 7/7). In Part 2, BOTH low-entropy structured records (Computus 6/7 [PPPPPPF] h2=1.83) AND zero-plaintext non-linguistic generators (NonLing_Hier_Leaf_Attested_Volvelle 6/7 [PPPPFPP] h2=1.93) hit 6/7. Candidate FP8 decisively separates MS 408 (Heaps beta=0.797, Hapax=68.6%, Atomic=2.565x) from ALL 6/7 survivors: low-entropy benchmarks collapse to beta=0.487-0.571 / Hapax=19.2-24.8% (-44 to -49 pp), and non-linguistic generators fall short at beta=0.686-0.698 / Hapax=41.4-45.0% (-24 to -27 pp) / Atomic=1.21-1.24x"),
    (1111, 1112, "derived_from", "[corpora_full/ Complete Inventory & 18-Corpus Multilingual FP8 Double-Paradox Map] Full audit of 24 files in local_data/corpora_full/ (13 non-empty UD CoNLL-U, 3 Celsus XML combined N=313,026, 4 Classical Chinese medical texts, 2 lookup tables, plus 2 empty/stub files old_french.conllu 0 toks and celsus_de_medicina.xml 2 toks). Across all 18 real historical corpora on W1 (N=5,000) and W2 (N=10,291), FP8 Double-Paradox passers (h2<=1.85 AND Hapax>=60% AND Heaps beta>=0.75) are 0/18 Raw_Surface (h2=2.30-4.52), 0/13 UD_Lemma (h2=2.04-3.93), and 0/18 Opt3b_Encoded (h2=2.05-2.30, 7FP=2/7-4/7, Dec=71-100%) vs MS 408 (h2=1.76, Heaps=0.797, Hapax=68.6%)"),
    (1112, 1113, "derived_from", "[Real-Corpus Closed-Frame + Open-Noun/PROPN Hybrid FP8 Test] Across 6 real historical corpora (UD_latin_medieval, UD_italian_old, UD_greek_ancient, UD_german, ZH_bencao_gangmu, ZH_shanghan_lun) under Det_Bijective and Scribal_d1_Var modes, open-class nouns/PROPN survive with OpenRec=96.5-100.0% (d<=1: 100.0%) and OpenMI=98.3-100.0%, and Det Old Italian / Var German hit 6/7 [PPPPFPP], YET 0/12 pass FP8 or 8/8 because open-class vocabulary systematically lifts h2 to 1.92-2.13 bits (above 1.85 threshold; only Var German reaches Hapax=61.2% at h2=2.04)"),
    (1113, 1114, "synthesizes", "[FP8 Final Showdown: Meaningful Real-Corpus Hybrids vs Zero-Plaintext Productive Generators + Hapax Anatomy] Direct head-to-head on MS408_StarsQ20_Real (7/7, h2=1.76, beta=0.797, Hapax=68.6%, d1=39.0%, Cmp=28.1%, Lev3_MC=2.07x, At=2.56x) vs 4 Meaningful Hybrids vs 4 Zero-Plaintext Productive 5-dial+2-stem+d1+LeafCache generators. NonLing_Prod5Dial_Comp_d1_LeafCache reproduces Heaps beta=0.822, Hapax=64.6%, and Exp1110 multi-cell Rare_Lev3+=2.00x WITHOUT any plaintext, proving those three alone do NOT force meaningful open-class vocabulary; YET 0/8 contenders pass FP8 (h2=1.88-2.14 vs MS408 1.76), pinpointing the core unsolved paradox: how MS 408 maintains 68.6% hapax types while keeping h2=1.76"),
    (1114, 1115, "derived_from", "[3-Factor Anatomy of MS 408 Q20 h2=1.76 Pinning] Dissecting MS408 Q20 vs all 8 Exp1114 contenders reveals a sharp reversal: MS408's Hapax tail is NOT unusually low-entropy (Hapax h2=2.19, length-matched 2.02, Core 3-gram closure=81.0%, 100%-Core-3gram words=28.1%, 837 novel 3-grams vs contenders' Hapax h2=2.12-2.24, C3=81.0-87.6%); instead, h2=1.76 is pinned by MS408's ultra-tight Core (f>=5) carrier backbone (Core h2=1.39, length-matched 0.92 vs EVERY contender's Core h2=1.66-1.78, LM 1.11-1.36) and compression across all 3 within-word slots (Start 2.34 vs 2.50-2.81, Medial 1.80 vs 1.79-2.17, End 1.11 vs 1.16-1.57)"),
    (1115, 1116, "derived_from", "[Core-Pinned & Core-3-Gram-Closed Showdown on All 8 Fingerprints + Hapax Anatomy + Open-Noun MI] Implementing Exp1115's Core pinning breaks the h2<=1.85 barrier across 9/9 contenders (Zero-Plaintext WFSA h2=1.61-1.62; Real-Corpus Hybrids h2=1.24-1.41). Crucially, 1-to-1 Core3Gram Real-Corpus Hybrids retain OpenRec=88.0-89.1% (d<=1: 100.0%), Coll=1.18-1.26, and OpenMI=96.2-96.7% inside h2=1.38-1.41 (whereas Cap150 collapses to OpenRec=42-56%, MI=75-82%, Hapax=13-18%), yet 0/9 reach 8/8 or FP8: Hybrids fall short on Heaps beta (0.575-0.632), Hapax (41.9-57.7%), and Atomic (0.83-1.18x), while Zero-Plaintext WFSA_Free reaches h2=1.61, Hapax=65.8%, beta=0.748 (0.002 shy of 0.75), d1=37.8%, Lev3=5.04x, At=5.19x but fails FP1/FP3 (4/7)"),
    (1115, 1117, "derived_from", "[Cross-Manuscript 7-Section & Currier A/B Window-Matched FP8 + Hapax h2 Map (W=2,500 & W=5,000)] Across all 7 major sections at W=2,500, Exp1115's Core-pinning law is codex-universal: EVERY section shows ultra-low Core h2=1.11-1.41 (LM 0.55-0.69) vs normal Hapax h2=1.96-2.14 (Hapax=67.7-78.6%). 5 prose/main regimes pass FP8 at W=2,500 (Herbal_A 1.82/0.815/73.1%, Herbal_B 1.79/0.839/71.0%, Stars_Q20 1.77/0.812/74.4%, Pharma_P 1.75/0.804/71.8%, Pharma_All 1.83/0.819/74.5%), with 3 clean branch regimes: Balneo_Q13 hyper-repetitive Core (h2=1.52, Core=1.11, End=0.81, beta=0.724) and label-heavy Astro_Zodiac (1.94/0.907/78.6%) & Cosmo (1.96/0.946/73.3%). Non-overlapping W=2,500 blocks pass FP8 in BOTH Currier A (3/4, h2=1.824+/-0.024) and Currier B (8/9, h2=1.680+/-0.090)"),
    (1116, 1118, "derived_from", "[Two-Tier (Core Low h2 x Hapax High h2) 8/8 Final Boundary Test: Calibrated Zero-Plaintext WFSA vs High-Hapax Real-Corpus Hybrids] Explicitly logs Exp1116 WFSA_Free failures (FP1 afZ=0.78<=0.85, FP3 c2=0.11<1.25, FP5 std=2.41>2.20) and tests 3 calibrated zero-plaintext WFSA + 8 high-hapax real-language surface-form hybrids (Finnish, Turkish, Ancient Greek, Old Slavonic). 0/11 pass FP8, 0/11 pass 8/8, and 0/11 pass 8/8+TwoTier (Core<=1.45, Hapax>=2.00, Gap>=+0.60); 3/11 pass Two-Tier (WFSA_OpenTail 1.42/2.31, WFSA_TightCore 1.41/2.30, Hybrid_AncGreek_TwoTier 1.45/2.33 with OpenRec=99.6%/MI=99.9%), and Hybrid_OldSlav_TwoTier reaches 6/7 [FPPPPPP] (h2=1.84, C3=81.0%, OpenRec=99.5%, MI=99.9%)"),
    (1115, 1119, "derived_from", "[Minimal DFA (DAWG) Lattice & MDL of MS 408 Core (f>=5, n=332) vs Exact Length-Histogram-Matched Natural Languages] At exact n=332 types and exact word-length histogram (1,662 chars), MS 408 Q20 Core folds into |Q|=119 Minimal DFA states (|E|=332, Comp=5.64x, MDL=12.9 b/type, 2.59 b/ch) — 2.79x smaller than the 11-language mean (331.9 states, 30.0 b/type; alphabetic/abjad natural languages 309-403 states, 26.7-36.5 b/type) and 1.29x smaller than Romanized Chinese Bencao Pinyin (154 states, 16.7 b/type), sitting right next to Synth_Core3Gram_WFSA_Core (105 states, 11.6 b/type). Replicated cross-section in Herbal-A (|Q|=103, 2.26-2.50x smaller than Latin/Italian/German) and Balneo Q13 (|Q|=72, 2.93-3.25x smaller)"),
    (1115, 1120, "derived_from", "[Multilingual Core vs Hapax h2 Cliff (W=10,291) & Origin Anatomy of MS 408 Q20's 837 Novel 3-Grams] Part 1 proves the Core-vs-Hapax h2 cliff itself is UNIVERSAL across all 12 natural languages (raw gap +0.50 to +0.96 vs MS408 +0.80; LM gap +0.71 to +1.58 vs MS408 +1.10; zero-bias global surprisal gap +0.48 to +1.12 vs MS408 +0.87) — MS 408's unique signature is a -0.5 to -0.8 bit downward shift of the absolute floor in EVERY band (Core 1.39 vs 1.79-2.20, Hapax 2.19 vs 2.47-3.00). Part 2 traces all 837 novel Q20 3-grams: boundaries (P0/W0/Wlast) drive 68.3% of occurrences (boundary_only 58.6% + boundary_and_ambig 9.7%) vs ambiguous_only 4.8% and pure_clean_midline 26.9% (364/837 types); removing boundaries+ambiguity drops h2 from 1.76 to 1.55 while preserving the two-tier cliff (Core 1.21 vs Hapax 1.97, LM 0.81->1.72, C3=79.8%)"),
    (1119, 1121, "derived_from", "[Paleographic 1-Glyph Collapse & Non-EVA (FG/Currier) Minimal DFA Confound Elimination + Lattice Topology] Refutes the EVA digraph confound: under exact post-collapse length-histogram matching, MS 408 Core remains 2.22x smaller than alphabetic natural languages in Paleo 1-Glyph (|Q|=104 vs 221-249, Pinyin 130), 2.15x in FG Non-EVA (|Q|=91 vs 187-210, Pinyin 121), and 1.87x in Currier CD (|Q|=88 vs 155-179, Pinyin 108). Topology shows sharp bottleneck concentration (Top3 share 62-70% vs 30-37%), suffix>prefix confluence (1.22 vs 0.89-0.99), and higher in-degree (3.19-3.37 vs 1.98-2.25)"),
    (1119, 1122, "derived_from", "[Non-Linguistic Notation Corpora & External Voynich Generators under Minimal DFA & Core-vs-Hapax h2 Cliff] Audits disk provenance honestly (ABC Music and SMILES raw texts absent on disk, not fabricated). Real non-linguistic code/notation explodes in Minimal DFA (Python |Q|=404, Unihan 398, LaTeX 426 vs MS408 119); official external Voynich generators come closer (Timm-Schinner |Q|=158/Paleo 131, Naibbe Pliny |Q|=156/Paleo 123) yet remain +18% to +33% above MS408 (119/104) and miss Hapax (54.3% / 61.2% vs 68.6%)"),
    (1120, 1123, "derived_from", "[Pure Clean Mid-Line FP8 & Two-Layer Boundary Architecture 8/8 Final Showdown] Part 1 proves Pure Clean Mid-Line (N=4,919) passes FP8 on its own (h2=1.55, beta=0.774, Hapax=62.8%, Core=1.21/Hapax=1.97) while boundaries add +0.211b h2, +0.0226 beta, and +8.86 pp Hapax at matched W=4,919. Part 2 tests Two-Layer Boundary Architecture equally on zero-plaintext WFSA vs meaningful hybrids: WFSA_Std becomes the FIRST non-MS408 model to pass FP8+TwoTier simultaneously (5/7, h2=1.79, beta=0.793, Hapax=86.2%), and Hybrid_OldSlav becomes the FIRST 7/7 meaningful hybrid (OpenRec=99.6%, MI=99.9%), yet 0/6 pass all 8/8+TwoTier simultaneously"),
    (1121, 1124, "derived_from", "[Phase 4 Batch 1: CREMMA-Medieval-LAT Diplomatic Unexpanded Latin vs MS 408 Minimal DFA & FP8] Tests real 15c unexpanded medieval Latin abbreviations (121 deduplicated chocomufin Alto-XML folios, 58,755 tokens, 40,102 non-ASCII abbreviation marks) against MS 408 under exact length-histogram matching: diplomatic abbreviation INCREASES Minimal DFA states (EVA-hist 396/Atomic1G 391 vs Expanded UD Latin 316 vs MS 408 119; Paleo-hist 271/Atomic1G 279 vs UD Latin 233 vs MS 408 104, 2.61-2.68x larger) and raises h2 (3.00/3.08 vs UD Latin 2.31 vs MS 408 1.76; FP8=False)"),
    (1122, 1125, "derived_from", "[Phase 4 Batch 1: Medieval Alphita Medical/Botanical Glossary & Real Nottingham ABC Raw Notation DFA & FP8] Audits real Mowat 1887 Alphita glossary (49,162 cleaned Latin tokens) and real Nottingham ABC_cleaned (1,034 unique tunes) while honestly excluding image-scan-only 1498 Ricettario Fiorentino PDF (/Page=349, /Font=0, BT_Tj=0). Alphita (|Q|=366/Paleo 266, h2=2.97, beta=0.865, Hapax=74.2%) and ABC BarTokens (|Q|=344/Paleo 245, h2=2.87, beta=0.898) remain 2.36-3.08x larger than MS 408 and fail FP8, while ABC NoteTokens collapse to a closed vocabulary (|Q|=29, h2=2.00, beta=0.348, Hapax=18.8%)"),
    (1124, 1126, "derived_from", "[Phase 4 Batch 1: Blind Odd->Even Positional/Bigram QAP on CREMMA Diplomatic Abbreviations & Real 15c Two-Layer Hybrids] Part 1 shows blind QAP between MS 408 Paleo1G and CREMMA Atomic1G (BlindBG r=+0.4873, z=+7.16) barely differs from expanded UD Latin (+0.4582, z=+6.84) and remains far below positive control CREMMA vs UD Latin (+0.8073, z=+7.36). Part 2 proves real 15c CREMMA & UD Latin Two-Layer Boundary Hybrids are the FIRST meaningful real-corpus hybrids to pass FP8 (CREMMA h2=1.82, beta=0.830, Hapax=73.4%, OpenRec=91.5%, MI=97.6%, DFA|Q|=139), yet fail 7FP (3/7) and TwoTier (0/3 pass 8/8+TT)"),
    (1124, 1127, "derived_from", "[Phase 4 Batch 2 Track A: CREMMA Single-MS Control & 4 External Primary Families DFA/FP8] Isolates CREMMA top-3 single manuscripts (BIS_00_00615, MSS000915, UBL_Ms758): single-MS Atomic1G Paleo DFA (|Q|=291-325, 2.80-3.12x MS408, h2=2.79-2.87) is even larger than pooled 121-folio CREMMA (279), refuting multi-MS mixing confound. Audits 4 newly placed real primary datasets: 17c Borg Cipher (|Q|=265, h2=2.98), 18c Copiale Cipher (|Q|=224, h2=3.67), Isidore medieval glosses (|Q|=250, h2=2.67), ESOL SMILES substructures (|Q|=151, h2=1.94), and 15c DISHAS Alfonsine table at strict N=611 cells (|Q|=6, beta=0.246, Hpx=16.7%): 0 external FP8 passers"),
    (1107, 1128, "derived_from", "[Phase 4 Batch 2 Track B Breakthrough 1: Direct Cryptanalysis Attack on 15c Trithemius 1-Word=1-Char Steganography] Calibrates unsupervised context-clustering + QAP+SA blind Odd->Even decoder on Trithemius-encoded Latin (CharAcc=40.4%, BG r=+0.541, 3gLL=-3.80 bpc, Dict46=2.28% [+1.44pp]) and Old Italian (CharAcc=31.6%, BG r=+0.518, 3gLL=-4.18 bpc). Across 30 MS 408 attacks (Q20 & Herbal A x 5 reductions x 3 languages), 3gLL stays in noise (-5.01..-6.60 bpc), Dict46=0.21-0.47%, and structurally Trithemius shows no line-break reset (Ret=309.7% vs Q20 67.3%) and tiny Core DFA |Q|=72"),
    (1121, 1129, "derived_from", "[Phase 4 Batch 2 Track B Breakthroughs 2 & 3: European Syllable-Split Showdown & Complete Decompilation of Q20 Paleo Minimal DFA |Q|=104] 1-syllable Latin/Italian shrink DFA near MS 408 (|Q|=111-113) only by collapsing into closed vocabularies (beta=0.404-0.458, Hpx=24-29%, FP8=0/8), whereas 1-2-syllable chunks re-explode DFA to 221-256 (2.12-2.46x). Decompiles Q20 Paleo DFA-104 (78.93% forbidden glyph bigrams; #1 bottleneck S1 [d,e,k,T,K]->[y] 22.9%; #2 S76 [o]->[t,k,l,d,p] 22.0%; #3/#4 S91->S90 [q->o]->[k,t,p,d,E] 17.5%; #5 S24 [ch]->[e,o,E,d,a] 17.2%; Q20 covers 91.11% of Balneo Q13 and 78.50% of Herbal A core bigrams)"),
    (1129, 1130, "derived_from", "[Phase 4 Batch 3 Route 1: Positional/Additive Numerals & 15c Apothecary Weight Codes vs MS 408 DFA & FP8] Tests 11 non-linguistic numeral/measurement systems (Roman 1..3999, 15c apothecary libra/uncia/drachma/scrupulus/granum, Base-60/Base-12 slot-distinct, Hybrid Upper-Positional+Lower-Free-Digit) under Zipf, Uniform, and real DISHAS 15c Alfonsine distributions: all 11 achieve MS 408-scale compact Minimal DFA (|Q|=60-119, 0.58-1.14x; Base-60/12 Forb%=85.3-86.2%), yet 0/11 pass Two-Tier and 0/11 pass joint DFA+FP8"),
    (339, 1131, "derived_from", "[Phase 4 Batch 3 Route 2: f116v (oror/sheey) Distributional Substitution Paradigm & Zodiac @Lz 4-Slot Minimal-Pair Crib Dossier] Extracts exact substitution paradigms for oror (f=5, 1.44/10k, H=0.346, 80% L_final; full-cos 0.828 with am/ary/okam/oly/dam; matches Rare Noun/Closing Tag, co-occurs with sheey in f112v.10) and sheey (f=144, 41.35/10k, H=0.879, 95% L_mid; lex-cos 0.475 with chedy/shedy/shey/cheey/chey; matches High-Freq Verb/Operator). Exports complete 11-frame Zodiac @Lz 4-slot V:a<->V:e crib dossier (8/11 canonical, 7/11 pure disjoint, pooled OR=31.52; Currier B prose 50-57% Winter-e vs Herbal A 0.0%)"),
    (1129, 1132, "derived_from", "[Phase 4 Batch 3 Route 3: 15c Pen-and-Paper Reverse-Engineering of DFA-104 on Full 10-Gate Scorecard] Distills DFA-104 into a 2-sheet human-executable zero-plaintext procedure (158 chart entries, 44 states, 961.9 spec bits, 8.0 working-memory bits): V4 achieves 6-8/10 across 5 seeds (best 8/10: 6/7 7FP, Two-Tier 5/5, exact DFA-104 |Q|=100-112 & forb=80.0-82.4% & top3=57.8-61.7% 5/5) while pinpointing 2 remaining walls blocking 10/10: finite-chart Heaps saturation (beta=0.716-0.745 < 0.75) and affix-only AR(1) drift (FP1 afZ=-0.04 vs 1.74)"),
    # Earlier core syntheses
    (14, 77, "derived_from", "Conjoint bifolio similarity extended to 50/52 singulion audit"),
    (18, 352, "derived_from", "Paragraph burstiness & ingredient echo vs Latin positive controls"),
    (22, 447, "derived_from", "Herbal-A P0_w0 p/f gallows stripping & same-folio echo"),
    (22, 539, "synthesizes", "Re-examines paragraph header->body echo on Pure-68 roots"),
    (352, 539, "synthesizes", "Reconciles Q20 peeled-root echo null with Pure-68 Line-0 preview"),
    (458, 464, "derived_from", "Extends Herbal-A vertical prefix loop to 5/5 prose sections"),
    (176, 179, "derived_from", "ECC mechanism decomposition & inter-transcriber self-repair"),
]


def _extract_docstring_refs(script_path: Path, exp_num: int) -> list[int]:
    """Extract earlier experiment IDs explicitly cited in the module docstring."""
    txt = script_path.read_text(encoding="utf-8", errors="ignore")
    try:
        mod = ast.parse(txt)
        doc = ast.get_docstring(mod) or ""
    except Exception:
        doc = ""
    refs = []
    seen = set()
    for m in re.finditer(r"\bexp\s*(\d{1,4})\b", doc, flags=re.I):
        ref = int(m.group(1))
        if 1 <= ref < exp_num and ref not in seen:
            refs.append(ref)
            seen.add(ref)
    # Also detect ranges like Exp401-Exp411 or exp1-exp50 only if small span (<=4)
    for m in re.finditer(r"\bexp(\d{1,4})\s*[-–]\s*(?:exp)?(\d{1,4})\b", doc, flags=re.I):
        a, b = int(m.group(1)), int(m.group(2))
        if 1 <= a < b < exp_num and (b - a) <= 4:
            for r in range(a, b + 1):
                if r not in seen:
                    refs.append(r)
                    seen.add(r)
    return refs


def _verify_dag(node_ids: list[int], edges: list[dict]) -> bool:
    """Verify strict acyclicity using Kahn's algorithm."""
    indeg = {n: 0 for n in node_ids}
    adj = defaultdict(list)
    for e in edges:
        u, v = e["source_num"], e["target_num"]
        if u not in indeg or v not in indeg or u == v:
            return False
        adj[u].append(v)
        indeg[v] += 1
    q = deque([n for n, d in indeg.items() if d == 0])
    visited = 0
    while q:
        u = q.popleft()
        visited += 1
        for v in adj[u]:
            indeg[v] -= 1
            if indeg[v] == 0:
                q.append(v)
    return visited == len(node_ids)


def build_lineage_graph(write_html: bool = True) -> dict:
    ledger = json.loads(LEDGER_PATH.read_text(encoding="utf-8"))
    exps = ledger["experiments"]
    by_num = {e["exp_num"]: e for e in exps}

    edge_map: dict[tuple[int, int], dict] = {}

    def _add_edge(u: int, v: int, relation: str, note: str, source: str):
        if u not in by_num or v not in by_num or u >= v:
            return
        key = (u, v)
        priority = {"curated": 3, "docstring": 2, "theme_chain": 1}
        if key in edge_map and priority[edge_map[key]["evidence_source"]] >= priority[source]:
            return
        edge_map[key] = {
            "source": f"Exp{u}",
            "target": f"Exp{v}",
            "source_num": u,
            "target_num": v,
            "relation": relation,
            "note": note,
            "evidence_source": source,
        }

    # 1. Add all curated high-precision edges first
    for u, v, rel, note in CURATED_EDGES:
        _add_edge(u, v, rel, note, "curated")

    # 2. Extract docstring-cited parent experiments for all 541 experiments
    for e in exps:
        n = e["exp_num"]
        refs = _extract_docstring_refs(ROOT / e["script"], n)
        if not refs:
            continue
        # Keep up to 4 most recent direct parent references (or up to 6 for milestone syntheses)
        is_synth = any(k in e["title"].lower() or k in e["script"].lower() for k in ("milestone", "synthesis", "scorecard", "showdown", "unified"))
        max_parents = 6 if is_synth else 4
        picked = sorted(refs, reverse=True)[:max_parents]
        is_refute_child = e["status"] == "refuted" or any(k in e["title"].lower() for k in ("refut", "falsif", "mirage"))
        for u in picked:
            if (u, n) in edge_map:
                continue
            if is_synth and len(picked) >= 3:
                rel = "synthesizes"
            elif is_refute_child and by_num[u]["status"] in ("partial", "refuted"):
                rel = "refutes"
            else:
                rel = "derived_from"
            _add_edge(u, n, rel, f"Cited in Exp{n} docstring", "docstring")

    # 3. For any experiment still having 0 parents (except first in its primary_theme),
    # link lightly to the previous experiment in the same primary_theme so lineage chains connect.
    has_parent = {v for (_, v) in edge_map}
    last_in_theme: dict[str, int] = {}
    for e in exps:
        n = e["exp_num"]
        pt = e["primary_theme"]
        if n not in has_parent and pt in last_in_theme:
            prev_n = last_in_theme[pt]
            _add_edge(prev_n, n, "derived_from", f"Sequential progression in {pt}", "theme_chain")
            has_parent.add(n)
        last_in_theme[pt] = n

    edges = sorted(edge_map.values(), key=lambda x: (x["source_num"], x["target_num"]))
    node_ids = [e["exp_num"] for e in exps]
    assert _verify_dag(node_ids, edges), "Cycle or invalid reference detected in lineage graph!"

    # Build quick adjacency summaries on nodes
    parents_of = defaultdict(list)
    children_of = defaultdict(list)
    for ed in edges:
        parents_of[ed["target_num"]].append({"exp_id": ed["source"], "exp_num": ed["source_num"], "relation": ed["relation"]})
        children_of[ed["source_num"]].append({"exp_id": ed["target"], "exp_num": ed["target_num"], "relation": ed["relation"]})

    nodes = []
    for e in exps:
        n = e["exp_num"]
        nodes.append({
            "id": e["exp_id"],
            "exp_num": n,
            "title": e["title"],
            "headline": e["headline"],
            "primary_theme": e["primary_theme"],
            "primary_theme_ja": THEME_LABELS_JA.get(e["primary_theme"], e["primary_theme"]),
            "themes": e["themes"],
            "status": e["status"],
            "status_reason": e["status_reason"],
            "figure": e["figure"],
            "script": e["script"],
            "parents": parents_of[n],
            "children": children_of[n],
        })

    rel_counts = defaultdict(int)
    for ed in edges:
        rel_counts[ed["relation"]] += 1
    stat_counts = defaultdict(int)
    for nd in nodes:
        stat_counts[nd["status"]] += 1

    graph = {
        "version": ledger["version"],
        "is_dag_verified": True,
        "n_nodes": len(nodes),
        "n_edges": len(edges),
        "status_counts": dict(stat_counts),
        "edge_relation_counts": dict(rel_counts),
        "theme_labels_ja": THEME_LABELS_JA,
        "nodes": nodes,
        "edges": edges,
    }
    OUT_JSON.write_text(json.dumps(graph, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Built Lineage DAG: {OUT_JSON.relative_to(ROOT)} ({len(nodes)} nodes, {len(edges)} edges, DAG=True)")
    if write_html:
        _write_html_viewer(graph)
        print(f"Built HTML Viewer: {OUT_HTML.relative_to(ROOT)}")
    print("Edge counts:", dict(rel_counts))
    return graph


def _write_html_viewer(graph: dict) -> None:
    """Write standalone single-file interactive vis-network browser viewer."""
    # Compact payload embedded in HTML
    compact_nodes = [
        {
            "id": n["exp_num"],
            "exp_id": n["id"],
            "title": n["title"],
            "headline": n["headline"],
            "primary_theme": n["primary_theme"],
            "primary_theme_ja": n["primary_theme_ja"],
            "themes": n["themes"],
            "status": n["status"],
            "status_reason": n["status_reason"],
            "figure": n["figure"] or "-",
            "parents": n["parents"],
            "children": n["children"],
        }
        for n in graph["nodes"]
    ]
    compact_edges = [
        {
            "from": e["source_num"],
            "to": e["target_num"],
            "relation": e["relation"],
            "note": e["note"],
        }
        for e in graph["edges"]
    ]
    data_json = json.dumps(
        {
            "nodes": compact_nodes,
            "edges": compact_edges,
            "themes": THEME_LABELS_JA,
            "stats": {
                "n_nodes": graph["n_nodes"],
                "n_edges": graph["n_edges"],
                "status_counts": graph["status_counts"],
                "edge_relation_counts": graph["edge_relation_counts"],
            },
        },
        ensure_ascii=False,
    ).replace("</", "<\\/")

    html = f"""<!DOCTYPE html>
<html lang="ja">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Voynich MS 408 — 全{graph["n_nodes"]}実験 系譜グラフ (DAG Explorer)</title>
  <script src="https://unpkg.com/vis-network/standalone/umd/vis-network.min.js"></script>
  <style>
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Hiragino Sans", sans-serif;
      background: #0f172a; color: #e2e8f0; display: flex; flex-direction: column; height: 100vh;
    }}
    header {{
      background: #1e293b; border-bottom: 1px solid #334155; padding: 10px 16px;
      display: flex; flex-wrap: wrap; align-items: center; gap: 10px;
    }}
    header h1 {{ font-size: 15px; margin: 0 12px 0 0; color: #f8fafc; white-space: nowrap; }}
    .ctrl {{ display: flex; align-items: center; gap: 6px; font-size: 12px; }}
    select, input[type="text"], button {{
      background: #0f172a; color: #f1f5f9; border: 1px solid #475569; border-radius: 6px;
      padding: 5px 9px; font-size: 12px;
    }}
    button {{ cursor: pointer; background: #2563eb; border-color: #2563eb; }}
    button.sec {{ background: #334155; border-color: #475569; }}
    button:hover {{ opacity: 0.9; }}
    .legend {{
      background: #111827; border-bottom: 1px solid #1f2937; padding: 6px 16px;
      display: flex; flex-wrap: wrap; gap: 14px; font-size: 11px; color: #cbd5e1; align-items: center;
    }}
    .dot {{ display: inline-block; width: 10px; height: 10px; border-radius: 50%; margin-right: 4px; vertical-align: middle; }}
    .line-sample {{ display: inline-block; width: 22px; height: 0; vertical-align: middle; margin-right: 4px; }}
    .main {{ flex: 1; display: flex; min-height: 0; }}
    #network {{ flex: 1; background: #0b1120; }}
    aside {{
      width: 370px; background: #1e293b; border-left: 1px solid #334155;
      padding: 14px 16px; overflow-y: auto; font-size: 13px;
    }}
    .badge {{
      display: inline-block; padding: 2px 8px; border-radius: 999px; font-size: 11px; font-weight: 600;
      margin-right: 6px;
    }}
    .st-supported {{ background: #166534; color: #dcfce7; }}
    .st-refuted   {{ background: #991b1b; color: #fee2e2; }}
    .st-partial   {{ background: #92400e; color: #fef3c7; }}
    .st-null      {{ background: #475569; color: #f1f5f9; }}
    .panel-sec {{ margin-top: 14px; padding-top: 10px; border-top: 1px solid #334155; }}
    .panel-sec h3 {{ font-size: 12px; color: #94a3b8; margin: 0 0 6px 0; text-transform: uppercase; }}
    .rel-link {{
      display: inline-block; margin: 2px 4px 2px 0; padding: 3px 7px; border-radius: 5px;
      background: #0f172a; border: 1px solid #475569; color: #93c5fd; cursor: pointer; font-size: 11px;
    }}
    .rel-link:hover {{ background: #1d4ed8; color: #fff; }}
    .rel-refutes, .rel-narrows {{ border-color: #dc2626; color: #fca5a5; }}
    .rel-synthesizes {{ border-color: #3b82f6; color: #bfdbfe; }}
    .count-pill {{ margin-left: auto; font-size: 11px; color: #94a3b8; }}
  </style>
</head>
<body>
  <header>
    <h1>MS 408 全{graph["n_nodes"]}実験 系譜DAGビューア</h1>
    <div class="ctrl">
      <label for="themeSel">テーマ:</label>
      <select id="themeSel">
        <option value="ALL">全テーマ（{graph["n_nodes"]}件）</option>
        <option value="A_Cipher_and_Language">テーマA：暗号・言語の正体</option>
        <option value="B_Line_Structure">テーマB：1行の仕組み</option>
        <option value="C_Paragraph_Structure">テーマC：段落の仕組み</option>
        <option value="D_Word_Anatomy">テーマD：単語の解体図</option>
        <option value="E_Codicology_and_Materiality">テーマE：書記・物理特徴</option>
        <option value="F_Illustrations_and_Anchors">テーマF：挿絵・ラベル・アンカー</option>
      </select>
    </div>
    <div class="ctrl">
      <label for="statusSel">ステータス:</label>
      <select id="statusSel">
        <option value="ALL">反証・偶然の枝も含める（全て）</option>
        <option value="ACTIVE_ONLY">確定・生存＋部分的のみ</option>
        <option value="SUPPORTED_ONLY">確定・生存（緑）のみ</option>
        <option value="REFUTED_NULL">反証（赤）＆偶然（灰）のみ</option>
      </select>
    </div>
    <div class="ctrl">
      <input id="searchBox" type="text" placeholder="実験番号 (例: 541) またはキーワード..." size="28" />
      <button id="searchBtn">検索</button>
      <button id="resetBtn" class="sec">リセット</button>
    </div>
    <span id="visibleCount" class="count-pill"></span>
  </header>
  <div class="legend">
    <span><i class="dot" style="background:#16a34a"></i>確定・生存 (Supported)</span>
    <span><i class="dot" style="background:#dc2626"></i>反証・棄却 (Refuted)</span>
    <span><i class="dot" style="background:#d97706"></i>部分的・継続 (Partial)</span>
    <span><i class="dot" style="background:#64748b"></i>偶然レベル (Null)</span>
    <span>|</span>
    <span><i class="line-sample" style="border-top:2px solid #94a3b8"></i>派生 (derived_from)</span>
    <span><i class="line-sample" style="border-top:2px dashed #ef4444"></i>反証・限定 (refutes / narrows)</span>
    <span><i class="line-sample" style="border-top:3.5px solid #3b82f6"></i>統合 (synthesizes)</span>
  </div>
  <div class="main">
    <div id="network"></div>
    <aside id="detailPanel">
      <h2 style="margin-top:0;font-size:15px;color:#f8fafc;">ノードをクリックして詳細を表示</h2>
      <p style="color:#94a3b8;line-height:1.6;">
        左のグラフから実験ノードをクリックするか、上部の検索欄に実験番号（例：<code>541</code> や <code>480</code>）を入力すると、
        タイトル・1行結論・親実験（派生元／統合元）・子実験（派生先／反証枝）が表示されます。
      </p>
      <div class="panel-sec">
        <h3>クイック注目ノード</h3>
        <div>
          <span class="rel-link" onclick="focusExp(542)">Exp542 (-m長さ統制)</span>
          <span class="rel-link" onclick="focusExp(543)">Exp543 (p/f反証)</span>
          <span class="rel-link" onclick="focusExp(541)">Exp541 (-m統合)</span>
          <span class="rel-link" onclick="focusExp(536)">Exp536 (Line-0限定)</span>
          <span class="rel-link" onclick="focusExp(480)">Exp480 (反証例)</span>
          <span class="rel-link" onclick="focusExp(500)">Exp500 (10制約)</span>
          <span class="rel-link" onclick="focusExp(509)">Exp509 (97ブロック)</span>
          <span class="rel-link" onclick="focusExp(65)">Exp65 (物理余白否定)</span>
        </div>
      </div>
    </aside>
  </div>

  <script>
    const GRAPH_DATA = {data_json};
    const NODE_MAP = new Map(GRAPH_DATA.nodes.map(n => [n.id, n]));
    const STATUS_COLOR = {{
      supported: {{ background: "#16a34a", border: "#86efac" }},
      refuted:   {{ background: "#dc2626", border: "#fca5a5" }},
      partial:   {{ background: "#d97706", border: "#fcd34d" }},
      null:      {{ background: "#64748b", border: "#cbd5e1" }},
    }};
    const STATUS_JA = {{
      supported: "緑：確定・生存 (Supported)",
      refuted:   "赤：反証・棄却 (Refuted)",
      partial:   "黄：部分的・継続 (Partial)",
      null:      "灰：偶然レベル (Null)",
    }};

    let network = null;
    let visNodes = new vis.DataSet([]);
    let visEdges = new vis.DataSet([]);

    function edgeStyle(e) {{
      if (e.relation === "refutes" || e.relation === "narrows") {{
        return {{ color: {{ color: "#ef4444", highlight: "#f87171" }}, dashes: [6, 4], width: 2.2 }};
      }}
      if (e.relation === "synthesizes") {{
        return {{ color: {{ color: "#3b82f6", highlight: "#60a5fa" }}, dashes: false, width: 3.4 }};
      }}
      return {{ color: {{ color: "#64748b", highlight: "#cbd5e1" }}, dashes: false, width: 1.3 }};
    }}

    function renderGraph() {{
      const themeVal = document.getElementById("themeSel").value;
      const statusVal = document.getElementById("statusSel").value;
      const q = document.getElementById("searchBox").value.trim().toLowerCase();
      const qNumMatch = q.match(/^(?:exp)?(\\d+)$/);
      const qNum = qNumMatch ? parseInt(qNumMatch[1], 10) : null;

      const keptIds = new Set();
      for (const n of GRAPH_DATA.nodes) {{
        if (themeVal !== "ALL" && n.primary_theme !== themeVal && !n.themes.includes(themeVal)) continue;
        if (statusVal === "ACTIVE_ONLY" && !(n.status === "supported" || n.status === "partial")) continue;
        if (statusVal === "SUPPORTED_ONLY" && n.status !== "supported") continue;
        if (statusVal === "REFUTED_NULL" && !(n.status === "refuted" || n.status === "null")) continue;
        if (q) {{
          const hitNum = (qNum !== null && n.id === qNum);
          const blob = (n.exp_id + " " + n.title + " " + n.headline + " " + n.status_reason).toLowerCase();
          if (!hitNum && !blob.includes(q)) continue;
        }}
        keptIds.add(n.id);
      }}

      // If searching a specific experiment, also include immediate parents & children so lineage is visible
      if (q && keptIds.size > 0 && keptIds.size <= 15) {{
        const neighbors = new Set();
        for (const id of keptIds) {{
          const n = NODE_MAP.get(id);
          if (!n) continue;
          n.parents.forEach(p => neighbors.add(p.exp_num));
          n.children.forEach(c => neighbors.add(c.exp_num));
        }}
        neighbors.forEach(id => keptIds.add(id));
      }}

      const vNodes = [];
      for (const id of keptIds) {{
        const n = NODE_MAP.get(id);
        const col = STATUS_COLOR[n.status] || STATUS_COLOR.null;
        vNodes.push({{
          id: n.id,
          label: n.exp_id,
          title: `${{n.exp_id}}: ${{n.title}}`,
          color: {{ background: col.background, border: col.border, highlight: {{ background: col.background, border: "#ffffff" }} }},
          font: {{ color: "#f8fafc", size: 11 }},
          shape: "box",
          margin: 5,
        }});
      }}

      const vEdges = [];
      for (const e of GRAPH_DATA.edges) {{
        if (keptIds.has(e.from) && keptIds.has(e.to)) {{
          const st = edgeStyle(e);
          vEdges.push({{
            from: e.from,
            to: e.to,
            arrows: "to",
            title: `${{e.relation}}: ${{e.note}}`,
            ...st,
          }});
        }}
      }}

      document.getElementById("visibleCount").textContent = `表示中: ${{vNodes.length}} / ${{GRAPH_DATA.stats.n_nodes}} 実験 (${{vEdges.length}} 本の矢印)`;
      visNodes = new vis.DataSet(vNodes);
      visEdges = new vis.DataSet(vEdges);

      const container = document.getElementById("network");
      const options = {{
        layout: {{ improvedLayout: vNodes.length <= 160 }},
        physics: {{
          enabled: true,
          solver: "forceAtlas2Based",
          forceAtlas2Based: {{ gravitationalConstant: -42, centralGravity: 0.012, springLength: 95, springConstant: 0.08 }},
          stabilization: {{ iterations: vNodes.length > 200 ? 80 : 140 }},
        }},
        interaction: {{ hover: true, navigationButtons: true }},
      }};
      if (network) network.destroy();
      network = new vis.Network(container, {{ nodes: visNodes, edges: visEdges }}, options);
      network.on("click", params => {{
        if (params.nodes.length > 0) showDetail(params.nodes[0]);
      }});
      if (qNum !== null && keptIds.has(qNum)) {{
        showDetail(qNum);
      }}
    }}

    function showDetail(expNum) {{
      const n = NODE_MAP.get(expNum);
      if (!n) return;
      const pHtml = n.parents.length
        ? n.parents.map(p => `<span class="rel-link rel-${{p.relation}}" onclick="focusExp(${{p.exp_num}})">${{p.exp_id}} (${{p.relation}})</span>`).join("")
        : '<span style="color:#64748b">なし（起点ノード）</span>';
      const cHtml = n.children.length
        ? n.children.map(c => `<span class="rel-link rel-${{c.relation}}" onclick="focusExp(${{c.exp_num}})">${{c.exp_id}} (${{c.relation}})</span>`).join("")
        : '<span style="color:#64748b">なし（最新末端）</span>';
      document.getElementById("detailPanel").innerHTML = `
        <div style="margin-bottom:8px;">
          <span class="badge st-${{n.status}}">${{STATUS_JA[n.status] || n.status}}</span>
          <span style="font-size:11px;color:#94a3b8;">${{n.figure}}</span>
        </div>
        <h2 style="margin:4px 0 8px 0;font-size:16px;color:#f8fafc;">${{n.exp_id}}</h2>
        <div style="font-weight:600;color:#e2e8f0;margin-bottom:8px;line-height:1.45;">${{n.title}}</div>
        <div style="font-size:12px;color:#cbd5e1;line-height:1.55;">${{n.headline}}</div>
        <div class="panel-sec">
          <h3>主テーマ</h3>
          <div>${{n.primary_theme_ja}}</div>
        </div>
        <div class="panel-sec">
          <h3>ステータス根拠（1行結論）</h3>
          <div style="color:#e2e8f0;line-height:1.5;">${{n.status_reason}}</div>
        </div>
        <div class="panel-sec">
          <h3>親実験（派生元・統合元）</h3>
          <div>${{pHtml}}</div>
        </div>
        <div class="panel-sec">
          <h3>子実験（派生先・反証枝）</h3>
          <div>${{cHtml}}</div>
        </div>
      `;
    }}

    function focusExp(expNum) {{
      if (!visNodes.get(expNum)) {{
        document.getElementById("themeSel").value = "ALL";
        document.getElementById("statusSel").value = "ALL";
        document.getElementById("searchBox").value = String(expNum);
        renderGraph();
      }}
      showDetail(expNum);
      if (network && visNodes.get(expNum)) {{
        network.selectNodes([expNum]);
        network.focus(expNum, {{ scale: 1.1, animation: true }});
      }}
    }}

    document.getElementById("themeSel").addEventListener("change", renderGraph);
    document.getElementById("statusSel").addEventListener("change", renderGraph);
    document.getElementById("searchBtn").addEventListener("click", renderGraph);
    document.getElementById("searchBox").addEventListener("keydown", e => {{ if (e.key === "Enter") renderGraph(); }});
    document.getElementById("resetBtn").addEventListener("click", () => {{
      document.getElementById("themeSel").value = "ALL";
      document.getElementById("statusSel").value = "ALL";
      document.getElementById("searchBox").value = "";
      renderGraph();
    }});

    // Default to Theme C (clean initial view) so 541 nodes don't overwhelm on first paint
    document.getElementById("themeSel").value = "C_Paragraph_Structure";
    renderGraph();
  </script>
</body>
</html>
"""
    OUT_HTML.write_text(html, encoding="utf-8")


if __name__ == "__main__":
    import sys
    build_lineage_graph(write_html="--no-html" not in sys.argv)
