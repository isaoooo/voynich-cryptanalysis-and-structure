#!/usr/bin/env python3
"""
Automated Scientific Integrity, Sequential Markov Calibration & Invariant Test Suite
(`python3 -m unittest discover -s tests -v`).

Verifies:
  1. Blindness guarantee: `exp1` solver functions never read `naibbe_tables.csv`.
  2. Deterministic IVTFF parsing and strict uncertain-token filtering.
  3. Exact row-marginal preservation in `exp6` line-position-stratified within-folio null (2,000 shuffles).
  4. Zero label-leakage & tie-order invariance of `exp7` unlabeled affix bank under paired label swaps.
  5. Strict separation of non-prose symbol/ring pages (`f57v`) from prose strata in `exp8`, `exp10`, `exp12`.
  6. True Sequential Markov-1 vs. Markov-2 Line-Stream Calibration of Conditional Permutation Test:
       - Simulates overlapping triples from a continuous 1st-order Markov sequence S_0 -> S_1 -> ... -> S_L
         and verifies that within-state CPT yields ~0 excess CMI without false rejection.
       - Simulates a 2nd-order skip-chain sequence and verifies positive detection.
  7. Open-word-vocabulary character model normalization (including `<UNK>` handling on unseen characters).
  8. Uniform `@P` token scope in `exp11`, presence of Markov-1 surrogate check in `exp12`, and
     version synchronization (`1.4.1`) across `CITATION.cff`, `.zenodo.json`, `README.md`, and `manifest`.
"""
import ast
import hashlib
import json
import re
import sys
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from ivtff_parser import parse_ivtff
from exp7_nested_cv_and_quire_generalization import build_unlabeled_affix_bank
from exp9_conditional_markov_and_currier_ab_decomposition import cmi_from_3d_counts
from exp12_block_markov_oov_and_stratum_models import fit_open_vocab_char_models


class TestRepositoryIntegrityAndInvariants(unittest.TestCase):
    def test_exp1_and_exp24_solvers_never_read_cipher_tables(self):
        src1 = (ROOT / "src/exp1_official_naibbe_cryptanalysis.py").read_text(encoding="utf-8")
        tree1 = ast.parse(src1)
        for node in ast.walk(tree1):
            if isinstance(node, ast.FunctionDef) and node.name in ("unsupervised_naibbe_segment", "solve_bipartite_naibbe"):
                seg = ast.get_source_segment(src1, node) or ""
                self.assertNotIn("naibbe_tables", seg)

        src24 = (ROOT / "src/exp24_two_stage_deallomorph_keyless_solver.py").read_text(encoding="utf-8")
        tree24 = ast.parse(src24)
        for node in ast.walk(tree24):
            if isinstance(node, ast.FunctionDef) and node.name in ("blind_stage1_strip_state_armor", "blind_one_vs_two_stage_solve"):
                seg = ast.get_source_segment(src24, node) or ""
                self.assertNotIn("naibbe_tables", seg)
                self.assertNotIn("dom_prefs", seg)
                self.assertNotIn("para0_prefs", seg)

        for src_rel, fn_name in (
            ("src/exp43_de_novo_14gate_and_arrow_resolution.py", "synthesize_denovo_15c_workshop_codex"),
            ("src/exp46_calibrated_denovo_and_14d_distance.py", "synthesize_calibrated_denovo_15c_workshop_codex"),
            ("src/exp54_compact_17gate_adversarial_rematch.py", "synthesize_compact_denovo_15c_workshop_codex"),
            ("src/exp63_gate18_m_truncation_and_split_codex_auroc.py", "synthesize_gate18_denovo_15c_workshop_codex"),
            ("src/exp66_breaking_18gate_tie_and_latent_bottleneck.py", "synthesize_compactlen18_denovo_codex"),
        ):
            src_dn = (ROOT / src_rel).read_text(encoding="utf-8")
            tree_dn = ast.parse(src_dn)
            found_denovo = False
            for node in ast.walk(tree_dn):
                if isinstance(node, ast.FunctionDef) and node.name == fn_name:
                    found_denovo = True
                    seg = ast.get_source_segment(src_dn, node) or ""
                    for forbidden in ("ZL3b", "parse_ivtff", "load_ms408_codex", "read_text", "open("):
                        self.assertNotIn(forbidden, seg, f"{fn_name} referenced {forbidden}!")
            self.assertTrue(found_denovo)

    def test_ivtff_parser_determinism_and_uncertainty_filter(self):
        lines1, toks1, meta1 = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
        lines2, toks2, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
        self.assertEqual(len(lines1), len(lines2))
        self.assertEqual(len(toks1), len(toks2))
        self.assertGreater(len(toks1), 35000)
        self.assertTrue(all(not t.uncertain and "?" not in t.word for t in toks1))
        self.assertEqual(meta1["f58r"]["H"], "3")
        self.assertEqual(meta1["f58r"]["L"], "A")

    def test_exp7_affix_bank_invariant_under_label_flips(self):
        paired = [
            (["qokeedy", "chedy", "qokain"], ["otar", "okar", "opal"]),
            (["shedy", "qokedy", "daiin"], ["otal", "or", "ol"]),
        ]
        pres1, sufs1 = build_unlabeled_affix_bank([ws for a, b in paired for ws in (a, b)])
        pres2, sufs2 = build_unlabeled_affix_bank([ws for a, b in paired for ws in (b, a)])
        self.assertEqual(pres1, pres2)
        self.assertEqual(sufs1, sufs2)

    def test_sequential_markov1_vs_markov2_line_stream_calibration(self):
        rng = np.random.default_rng(101)
        K = 5
        # Transition matrix T[u, v] for a true continuous 1st-order Markov sequence across 400 lines of length 10
        T = np.full((K, K), 0.05)
        for s in range(K):
            T[s, (s + 1) % K] = 0.65
            T[s, (s + 2) % K] = 0.20
        T /= T.sum(axis=1, keepdims=True)

        e0_m1, z_m1, o2_m1 = [], [], []
        for _ in range(400):
            seq = [int(rng.integers(0, K))]
            for _step in range(9):
                seq.append(int(rng.choice(K, p=T[seq[-1]])))
            # Extract overlapping sliding-window triples (seq[i], seq[i+1], seq[i+2])!
            for i in range(len(seq) - 2):
                e0_m1.append(seq[i]); z_m1.append(seq[i + 1]); o2_m1.append(seq[i + 2])
        e0_m1, z_m1, o2_m1 = np.array(e0_m1), np.array(z_m1), np.array(o2_m1)
        obs_m1 = cmi_from_3d_counts(np.bincount((e0_m1 * K + o2_m1) * K + z_m1, minlength=K ** 3).reshape(K, K, K))
        strata = [np.where(z_m1 == z)[0] for z in range(K)]
        null_m1 = []
        yp = o2_m1.copy()
        for _ in range(250):
            for ix in strata:
                v = o2_m1[ix].copy(); rng.shuffle(v); yp[ix] = v
            null_m1.append(cmi_from_3d_counts(np.bincount((e0_m1 * K + yp) * K + z_m1, minlength=K ** 3).reshape(K, K, K)))
        p_m1 = (1 + sum(v >= obs_m1 - 1e-12 for v in null_m1)) / 251.0
        self.assertLess(abs(obs_m1 - float(np.mean(null_m1))), 0.01)
        self.assertGreater(p_m1, 0.05)

        # True 2nd-order sequence where S_t depends directly on S_{t-2} as well as S_{t-1}
        e0_m2, z_m2, o2_m2 = [], [], []
        for _ in range(400):
            seq = [int(rng.integers(0, K)), int(rng.integers(0, K))]
            for _step in range(8):
                nxt = seq[-2] if rng.random() < 0.35 else int(rng.choice(K, p=T[seq[-1]]))
                seq.append(nxt)
            for i in range(len(seq) - 2):
                e0_m2.append(seq[i]); z_m2.append(seq[i + 1]); o2_m2.append(seq[i + 2])
        e0_m2, z_m2, o2_m2 = np.array(e0_m2), np.array(z_m2), np.array(o2_m2)
        obs_m2 = cmi_from_3d_counts(np.bincount((e0_m2 * K + o2_m2) * K + z_m2, minlength=K ** 3).reshape(K, K, K))
        strata2 = [np.where(z_m2 == z)[0] for z in range(K)]
        null_m2 = []
        yp2 = o2_m2.copy()
        for _ in range(250):
            for ix in strata2:
                v = o2_m2[ix].copy(); rng.shuffle(v); yp2[ix] = v
            null_m2.append(cmi_from_3d_counts(np.bincount((e0_m2 * K + yp2) * K + z_m2, minlength=K ** 3).reshape(K, K, K)))
        p_m2 = (1 + sum(v >= obs_m2 - 1e-12 for v in null_m2)) / 251.0
        self.assertLess(p_m2, 0.01)

    def test_open_word_vocab_char_model_handles_unseen_char_and_normalizes(self):
        lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
        p_sub = [ln for ln in lines if ln.locus_class == "P" and len(ln.tokens) >= 2][:60]
        scorer = fit_open_vocab_char_models(p_sub)
        # 'z' never appears in the first 60 lines -> exercises `<UNK>` branch cleanly!
        b1, b3, bp, bd = scorer("qokeedyz", "INT_EARLY", "dy")
        self.assertTrue(all(x > 0 for x in (b1, b3, bp, bd)))

    def test_exp11_p_alignment_and_exp12_surrogate_presence(self):
        r11 = json.loads((ROOT / "results/exp11_scribe_confounding_and_ab_robustness.json").read_text(encoding="utf-8"))
        comp = r11["11A_leave_one_hand_out_and_hand3_experiment"]["within_hand3_same_genre_secS_p_only_comparison"]
        self.assertIn("f58r", comp["Hand3_SecS_CurrierA_individual_folios"])
        self.assertIn("f58v", comp["Hand3_SecS_CurrierA_individual_folios"])
        self.assertIn("Hand3_SecS_CurrierB_per_folio_distribution", comp)

        r12 = json.loads((ROOT / "results/exp12_block_markov_oov_and_regime_models.json").read_text(encoding="utf-8"))
        self.assertIn("per_folio_markov1_surrogate_corpus_check", r12["12A_within_folio_and_markov1_lag2_audit"])
        mat = r12["12C_cross_regime_cross_entropy_and_perplexity"]["TestedOn_P"]["TrainedOn_P"]
        self.assertIn("cross_entropy_bits_per_symbol", mat)
        self.assertIn("perplexity_per_symbol", mat)

    def test_metadata_version_sync_and_no_local_paths(self):
        cff = (ROOT / "CITATION.cff").read_text(encoding="utf-8")
        zenodo = json.loads((ROOT / ".zenodo.json").read_text(encoding="utf-8"))
        readme = (ROOT / "README.md").read_text(encoding="utf-8")
        self.assertLessEqual(len(readme.splitlines()), 200, "README.md must stay a concise 1-page overview (<= 200 lines)")
        exp_doc_path = ROOT / "docs/EXPERIMENTS.md"
        self.assertTrue(exp_doc_path.is_file(), "Missing docs/EXPERIMENTS.md")
        exp_doc = exp_doc_path.read_text(encoding="utf-8")
        doc_corpus = readme + "\n" + exp_doc.replace("](../figures/", "](figures/")
        m_cff = re.search(r'^version:\s*"([^"]+)"', cff, flags=re.M)
        m_bib = re.search(r'version\s*=\s*\{v?([^}]+)\}', readme)
        self.assertEqual(m_cff.group(1), zenodo["version"])
        self.assertEqual(m_cff.group(1), m_bib.group(1))
        self.assertNotIn("laws", zenodo["description"].lower())
        self.assertNotIn("proof", zenodo["description"].lower())

        manifest = json.loads((ROOT / "results/summary_manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["version"], zenodo["version"])
        hs = manifest["headline_summary"]
        for i in range(1, 194):
            self.assertTrue(any(k.startswith(f"exp{i}_") for k in hs), f"Missing exp{i}_ in manifest")

        # Guard against key drift between reproduce_all.py and results/summary_manifest.json
        repro_src = (ROOT / "reproduce_all.py").read_text(encoding="utf-8")
        repro_tree = ast.parse(repro_src)
        repro_hs_keys = None
        for node in ast.walk(repro_tree):
            if isinstance(node, ast.Dict):
                for k_node, v_node in zip(node.keys, node.values):
                    if isinstance(k_node, ast.Constant) and k_node.value == "headline_summary" and isinstance(v_node, ast.Dict):
                        repro_hs_keys = [
                            ck.value for ck in v_node.keys if isinstance(ck, ast.Constant) and isinstance(ck.value, str)
                        ]
        self.assertIsNotNone(repro_hs_keys)
        self.assertEqual(set(repro_hs_keys), set(hs.keys()))

        r13 = json.loads((ROOT / "results/exp13_line_break_and_layout.json").read_text(encoding="utf-8"))
        self.assertLess(abs(r13["13A_line_break_reset_test"]["voynich_mid_paragraph_line_wrap_mi"]["excess_mi_bits"]), 0.01)
        self.assertIn("split_vs_unsplit_lines_same_folio", r13["13B_physical_line_width_cutout_test"])
        gap_n = r13["13A_line_break_reset_test"]["voynich_mid_line_illustration_gap_slot_stratified_mi"]["n_pairs"]
        self.assertIn(f"`{gap_n}`", doc_corpus)
        self.assertNotIn("`725`", doc_corpus)

        r14 = json.loads((ROOT / "results/exp14_scribes_bifolios_and_bimodality.json").read_text(encoding="utf-8"))
        self.assertEqual(r14["14B_conjoint_bifolio_analysis"]["conjoint_bifolio_dialect_concordance"]["mixed_dialect_bifolios_count"], 0)
        self.assertIn("within_quire_same_dialect_AND_same_scribe_cosine_similarity", r14["14B_conjoint_bifolio_analysis"])
        p_adj = r14["14B_conjoint_bifolio_analysis"]["within_quire_same_dialect_cosine_similarity"]["mannwhitney_p_reading_adj_vs_conjoint"]
        # Guard against README/EXPERIMENTS JSON p-value transcription drift
        mant_adj = f"{p_adj:.2e}".split("e")[0]
        self.assertIn(mant_adj, doc_corpus)

        # Verify all 21 SVG figures exist, parse cleanly as valid XML, and are embedded in README.md + docs/EXPERIMENTS.md
        expected_svgs = [
            "figures/fig1_exp13_line_break_reset.svg",
            "figures/fig2_exp14_conjoint_bifolio_similarity.svg",
            "figures/fig3_exp16_structural_fingerprint_pca.svg",
            "figures/fig4_exp17_20_high_order_structure.svg",
            "figures/fig5_exp21_22_constructive_and_topics.svg",
            "figures/fig6_exp23_26_canonical_and_bridges.svg",
            "figures/fig7_exp27_28_scribes_and_topology.svg",
            "figures/fig8_exp29_31_ergonomics_and_workshop.svg",
            "figures/fig9_exp32_34_roots_vertical_and_ab.svg",
            "figures/fig10_exp35_38_syntax_idioms_and_ab_transfer.svg",
            "figures/fig11_exp39_41_slot_records_and_13gate_showdown.svg",
            "figures/fig12_exp42_45_loqo_denovo_seams_and_pages.svg",
            "figures/fig13_exp46_49_calibration_reseg_cutouts_and_ledger.svg",
            "figures/fig14_exp50_53_relational_critic_doubt_and_rosettes.svg",
            "figures/fig15_exp54_57_compact_17gate_lzma_labels_and_oos.svg",
            "figures/fig16_exp58_59_multimodal_pixels_and_pigments.svg",
            "figures/fig17_exp60_63_ink_pharma_controls_and_gate18.svg",
            "figures/fig18_exp64_68_forensics_margins_roles_and_dinov2.svg",
            "figures/fig19_exp69_72_grayscale_roles_loso_flourish_and_mdl.svg",
            "figures/fig20_exp73_77_oov_twins_ceiling_and_singulions.svg",
            "figures/fig21_exp78_82_marginalization_perplexity_rules_q20_and_anchors.svg",
            "figures/fig22_exp83_86_pharma_pmi_ledger_scribe_drift_and_dante.svg",
            "figures/fig23_exp87_90_folio_loqo_mi_budget_strata_and_generative.svg",
            "figures/fig24_exp91_95_macer_loco_ary_aly_seriation_interior_and_network.svg",
            "figures/fig25_exp96_100_zodiac_viterbi_rdof_rulecard_and_milestone.svg",
            "figures/fig26_exp101_104_ary_blind_2d_axes_topology_and_rosetta.svg",
            "figures/fig27_exp105_108_process_forensics_cipher_cribs_and_tournament.svg",
            "figures/fig28_exp109_114_primitive_bpe_ink_dip_numbers_patients_and_vorlage.svg",
            "figures/fig29_exp115_118_gpu_residual_subclause_arrow_formats_and_crib_cli.svg",
            "figures/fig30_exp119_122_sae_cache_mask_clause_archetypes_and_glossary_screen.svg",
            "figures/fig31_exp123_128_causal_steering_dinov2_hw_decay_mutation_and_stress.svg",
            "figures/fig32_exp129_134_zero_eva_glyphs_fullpage_lm_twin_steer_cka_and_em.svg",
            "figures/fig33_exp135_138_binarized_zero_eva_gw_rope_window_and_pigment_em.svg",
            "figures/fig34_exp139_143_inductive_zero_eva_typology_norm_gw_anchors_and_graduation.svg",
            "figures/fig35_exp144_148_hapax_reexam_loco_pure_topics_real_typology_and_pixel_cache.svg",
            "figures/fig36_exp149_150_logit_knn_saliency_shorthand_notation_and_currier_a_topics.svg",
            "figures/fig37_exp151_155_phase7_202model_farm_and_bayesian_mdl_tournament.svg",
            "figures/fig38_exp156_160_phase8_causal_vae_real_notation_p0_header_and_5fold_clip.svg",
            "figures/fig39_exp161_162_formal_grammar_temp1_domino_and_unified_medieval_notation.svg",
            "figures/fig40_exp163_165_quire20_msa_domino_pairs_and_ensemble.svg",
            "figures/fig41_exp166_168_torus_tda_and_physical_seams.svg",
            "figures/fig42_exp169_170_minimal_pfst_and_rosettes_topology.svg",
            "figures/fig43_exp171_173_torus_grid_noneq_current_and_modulation.svg",
            "figures/fig44_exp174_175_fold_state_and_phylogenetic_splits.svg",
            "figures/fig45_exp176_178_ecc_conservation_and_manuscript_genesis.svg",
            "figures/fig46_exp179_181_ecc_repair_5workshops_and_parchment.svg",
            "figures/fig47_exp182_184_external_integration_leafblock_and_stratigraphy.svg",
            "figures/fig48_exp185_187_external_arena_ghost_codex_and_boundary_alignment.svg",
            "figures/fig49_exp188_190_ghost_linebreaks_semantic_qap_and_chromatic_ghosts.svg",
            "figures/fig50_exp191_193_highpass_pmi_and_timm_reset_paradox.svg",
            "figures/fig51_exp194_196_adversarial_forgery_highpass_scan_and_3way_paradox.svg",
            "figures/fig52_exp197_199_paradox_solver_sinkhorn_and_decipherment_paradigms.svg",
            "figures/fig53_exp200_202_decipherment_qap_zodiac_cribs_and_hps_dossier.svg",
            "figures/fig54_exp203_205_zodiac_lofo_4cue_solver_and_hps_visual_audit.svg",
            "figures/fig55_exp206_208_syllabic_blocks_humoral_grid_and_crib_frontier.svg",
            "figures/fig56_exp209_211_spectral_axes_golden_hubs_and_block_syllable_qap.svg",
            "figures/fig57_exp212_214_axis2_transfer_hub_roles_and_external_key_showdown.svg",
            "figures/fig58_exp215_217_sorted_anagram_nomenclator_and_12cipher_scorecard.svg",
            "figures/fig59_exp218_220_nomenclator_vs_notation_graphlet_and_crib_dossier.svg",
            "figures/fig60_exp221_223_funcwords_herbal_line1_and_fused_nomenclator.svg",
            "figures/fig61_exp224_226_prefix_align_graduation_and_circumfix_cmi.svg",
            "figures/fig62_exp227_229_circumfix_inventory_nomenclator_v2_and_dissection.svg",
            "figures/fig63_exp230_232_edy_replacement_nomenclator_v3_and_paradigm_export.svg",
            "figures/fig64_exp233_235_ab_norm_nomenclator_v4_and_235exp_synthesis.svg",
            "figures/fig65_exp236_238_nomenclator_v5_cross_dialect_and_q20_templates.svg",
            "figures/fig66_exp239_241_q20_latin_case_paradigm_and_avalanche.svg",
            "figures/fig67_exp242_244_zero_leakage_avalanche_circumfix_anatomy_and_5lang_roots.svg",
            "figures/fig68_exp245_247_root_allomorphs_skeleton_showdown_and_chao1_lexicon.svg",
            "figures/fig69_exp248_250_stage2_validation_triple_attack_and_250exp_milestone.svg",
            "figures/fig70_exp251_253_stage2_phrases_balneo_bridges_and_network_verdict.svg",
            "figures/fig71_exp254_256_syllable_falsification_rosetta_csp_and_pmi_gap.svg",
            "figures/fig72_exp257_259_codebook_inversion_pharma_transfer_and_rank3_collapse.svg",
            "figures/fig73_exp260_262_svd_axes_anatomy_hmm_slot_test_and_pharma_map.svg",
            "figures/fig74_exp263_265_folio_topic_recovery_transposition_and_margin_anchors.svg",
            "figures/fig75_exp266_268_folio_graph_qap_transposition_audit_and_folio_clusters.svg",
            "figures/fig76_exp269_271_herbalA_subtopics_3cue_qap_and_zodiac_seasons.svg",
            "figures/fig77_exp272_274_near_dups_multilingual_qap_and_bridge_folios.svg",
            "figures/fig78_exp275_277_affix_swaps_f57v_wheel_and_2x2_herbal_showdown.svg",
            "figures/fig79_exp278_280_suffix_allomorphs_botanical_cribs_and_3way_verdict.svg",
            "figures/fig80_exp281_283_taxonomic_factorability_grid_and_suffix_classifiers.svg",
            "figures/fig81_exp284_286_suffix_anatomy_minimal_pairs_and_2block_code.svg",
            "figures/fig82_exp287_289_block_grammar_routeA_astro_and_routeB_propagation.svg",
            "figures/fig83_exp290_292_290exp_milestone_f57v_ablation_catalog_and_mdl.svg",
            "figures/fig84_exp293_295_root_internal_classifiers_gallows_and_3layer_tree.svg",
            "figures/fig85_exp296_298_85fig_milestone_vowels_rfinals_and_zerodict_classifier.svg",
            "figures/fig86_exp299_301_300exp_milestone_latin_control_oov_decoder_and_bit_budget.svg",
            "figures/fig87_exp302_304_balneo_visuals_pharma_jars_and_semitic_vs_wilkins.svg",
            "figures/fig88_exp305_307_physical_label_taxonomy_jar_vs_plant_flow_and_5d_showdown.svg",
            "figures/fig89_exp308_310_jar_compounds_shelf_gradient_and_celestial_double_dissociation.svg",
            "figures/fig90_exp311_313_90fig_milestone_o_operator_q20_ingredient_slots_and_rulebook.svg",
            "figures/fig91_exp314_316_residual_wall_anatomy_q20_flow_grammar_and_para_burstiness.svg",
            "figures/fig92_exp317_319_pure_5slot_burstiness_q20_archetypes_and_herbal_bridge.svg",
            "figures/fig93_exp320_322_320exp_milestone_q20_length_herbal_visuals_and_gloss_csv.svg",
            "figures/fig94_exp323_326_root_canopy_meaning_table_llull_and_zodiac_calendar.svg",
            "figures/fig95_exp327_329_95fig_milestone_zodiac_vowel_dial_herbal_t_roots_and_f57v_ring3.svg",
            "figures/fig96_exp330_332_cross_section_warm_cold_pharma_t_roots_and_f57v_4ring.svg",
            "figures/fig97_exp333_335_ab_5slot_conversion_zodiac_solstice_and_f57v_4x13.svg",
            "figures/fig98_exp336_338_zodiac_labels_vs_rings_f57v_singularity_and_ab_latin.svg",
            "figures/fig99_exp339_341_340exp_milestone_zodiac_frames_herbal_bridge_and_5slot_atlas.svg",
            "figures/fig100_exp342_344_100fig_milestone_zodiac_network_medieval_showdown_and_5slot_audit.svg",
            "figures/fig101_exp345_347_zodiac_140roots_herbal330_and_balneo_autonomous.svg",
            "figures/fig102_exp348_350_balneo_bifolium_va_linefinal_and_q20_3zone.svg",
            "figures/fig103_exp351_353_fixed_suffix_va_latin_echo_and_universal_3zone.svg",
            "figures/fig104_exp354_356_5slot_tuple_wins_q20_balneo_echo_and_anchors.svg",
            "figures/fig105_exp357_359_routes1_2_cribs_5slot_lexicon_and_8gate_showdown.svg",
            "figures/fig106_exp360_362_360exp_milestone_5dial_orthogonality_decoder_and_sufficiency.svg",
            "figures/fig107_exp363_365_folio_6th_layer_f57v_wheel_and_7section_map.svg",
            "figures/fig108_exp366_368_balneo_allography_herbalA_quire_and_medial_solstice.svg",
            "figures/fig109_exp369_371_370exp_milestone_schema_f57v_rank1_and_landmarks.svg",
            "figures/fig110_exp372_374_110fig_milestone_f66r_biregister_labels_va_and_f3r.svg",
            "figures/fig111_exp375_377_interior_m_biregister_scan_and_25pair_5dial_matrix.svg",
            "figures/fig112_exp378_380_380exp_milestone_syntax_rules_latin_wrap_and_mdl.svg",
            "figures/fig113_exp381_383_dial_entropy_minimal_pairs_and_syntax_idioms.svg",
            "figures/fig114_exp384_386_idiom_cohesion_prefix_atlas_and_trigram_ceiling.svg",
            "figures/fig115_exp387_389_routesABC_real_5attr_landmarks_and_8system_collision.svg",
            "figures/fig116_exp390_392_390exp_milestone_rf_table_d5d_closure_and_invertibility.svg",
            "figures/fig117_exp393_395_code_matching_mhg_occitan_and_fullpage_decoding.svg",
            "figures/fig118_exp396_398_paleographic_cappelli_strokes_and_antidotarium.svg",
            "figures/fig119_exp399_400_400exp_milestone_full_codex_atlas_and_boundary.svg",
            "figures/fig120_exp401_403_cappelli_expansion_anchors_and_bigram_dissociation.svg",
            "figures/fig121_exp404_406_cappelli_interior_bigrams_ligatures_and_abjad.svg",
            "figures/fig122_exp407_409_transposition_bijective_mcmc_and_5lang_fingerprint.svg",
            "figures/fig123_exp410_412_410exp_milestone_polyalphabetic_homophonic_and_scorecard.svg",
            "figures/fig124_exp413_415_routeA_null_stego_cardan_grille_and_book_cipher.svg",
            "figures/fig125_exp416_418_routeB_q20_apicius_ab_conversion_and_top10_rosetta.svg",
            "figures/fig126_exp419_421_420exp_milestone_rosetta_bridges_margin_keys_and_pharma_q20.svg",
            "figures/fig127_exp422_424_pharma_lf_slot_3section_triangle_and_lc_jars.svg",
            "figures/fig128_exp425_427_freq_triangle_pharma_shelves_and_q20_2channel.svg",
            "figures/fig129_exp428_430_lf_visual_null_q20_microsyntax_and_pharma_coocc.svg",
            "figures/fig130_exp431_433_post_qo_currierb_universality_and_apicius_order.svg",
            "figures/fig131_exp434_436_mat_content_topic_and_period2_cadence.svg",
            "figures/fig132_exp437_439_free_slots_split_word_falsified_and_codex_rhythm.svg",
            "figures/fig133_exp440_442_440exp_milestone_period2_corpora_herbalA_and_predictor.svg",
            "figures/fig134_exp443_445_herbalA_w0_visual_p0_echo_and_prefix_rotation.svg",
            "figures/fig135_exp446_448_135fig_milestone_w0_green_p0_collapse_and_antirepeat.svg",
            "figures/fig136_exp449_451_450exp_milestone_antirepeat_5lang_scribes_and_sol_plants.svg",
            "figures/fig137_exp452_454_left_margin_only_rebound_cycles_and_q20_within_para.svg",
            "figures/fig138_exp455_457_balneo_1line_herbalA_directed_loop_and_w0_decoupling.svg",
            "figures/fig139_exp458_460_460exp_milestone_cross_scribe_loop_5dial_split_and_keys.svg",
            "figures/fig140_exp461_463_140fig_milestone_vert_vs_horiz_dual_w0_and_flowchart.svg",
            "figures/fig141_exp464_466_codex_5of5_flowchart_zero_fatigue_and_mechanism_showdown.svg",
            "figures/fig142_exp467_469_unmasked_w0_stems_compound_sol_anchor_and_wlast_ushape.svg",
            "figures/fig143_exp470_472_470exp_milestone_wlast_unmasking_dual_stems_and_ol_tracking.svg",
            "figures/fig144_exp473_475_vocab_compression_distant_mantel_and_w0_visual_lock.svg",
            "figures/fig145_exp476_478_145fig_milestone_core_typology_ab_syntax_and_4class_pos.svg",
            "figures/fig146_exp479_481_480exp_milestone_4x4_grammar_abjad_qap_and_bracket_lock.svg",
            "figures/fig147_exp482_484_abjad_latin_qap_mirage_falsification_and_char_acid_test.svg",
            "figures/fig148_exp485_487_anchors_syllabary_falsification_and_diagram_counts.svg",
            "figures/fig149_exp488_490_490exp_milestone_core_ae_compact_showdown_and_bit_budget.svg",
            "figures/fig150_exp491_493_150fig_milestone_core_contrasts_skeleton_and_3gate_showdown.svg",
            "figures/fig151_exp494_496_blind_char_dag_top30_skeletons_and_4gate_showdown.svg",
            "figures/fig152_exp497_500_500exp_grand_milestone_shennong_dag_seams_syntax_and_10constraints.svg",
            "figures/fig153_exp501_503_dag_seam_splits_745_atomic_blocks_and_blockA_vs_blockB.svg",
            "figures/fig154_exp504_506_blockB_3sec_bridge_visual_null_and_AB_word_formation.svg",
            "figures/fig155_exp507_509_155fig_milestone_wholeblock_AB_benchmark_and_97block_map.svg",
            "figures/fig156_exp510_512_68roots_domain_map_15left_shifts_and_3block_compounds.svg",
            "figures/fig157_exp513_515_14right_shifts_22universal_roots_and_pure68_order.svg",
            "figures/fig158_exp516_518_pure68_3zones_diagram_labels_and_latin_1line_showdown.svg",
            "figures/fig159_exp519_520_520exp_milestone_blind_qap_and_3matches_vs_3walls.svg",
            "figures/fig160_exp521_523_160fig_milestone_compression_homonymy_and_qap_roles.svg",
            "figures/fig161_exp524_526_68root_continuum_1line_templates_and_6system_showdown.svg",
            "figures/fig162_exp527_529_section_p0_templates_visual_null_and_1line_cards.svg",
            "figures/fig163_exp530_532_530exp_milestone_card_chaining_substitutions_and_q20_progression.svg",
            "figures/fig164_exp533_535_vertical_axis_substitutions_and_balneo_q20_grammar.svg",
            "figures/fig165_exp536_538_165fig_milestone_line0_dissection_zeroshot_and_macer_2d.svg",
            "figures/fig166_exp539_541_line0_preview_word0_removal_and_closing_marker.svg",
            "figures/fig167_exp542_544_length_matched_m_pf_stripping_null_and_top6_typology.svg",
            "figures/fig168_exp545_547_nonpf_preview_m_nextline_and_para_dispersion.svg",
            "figures/fig169_exp548_550_550exp_milestone_m_qo_drop_pf_lexicon_and_4channel_split.svg",
            "figures/fig170_exp551_553_170fig_milestone_m_qo_ladder_pf_section_and_complementary_retrieval.svg",
            "figures/fig171_exp554_556_m_template_null_herbalB_genre_f_and_4layer_ablation.svg",
            "figures/fig172_exp557_559_suffix_switching_herbalB_f_and_external_latin_showdown.svg",
            "figures/fig173_exp560_562_560exp_milestone_suffix_tradeoff_line0_preview_and_apicius_probe.svg",
            "figures/fig174_exp563_565_edy_ey_pairs_edy_in_dissection_and_720perm_latin_bijection.svg",
            "figures/fig175_exp566_568_disjoint_edy_in_self_chains_and_label_anchor.svg",
            "figures/fig176_exp569_571_570exp_milestone_chains_balneo_switch_and_label_anchors.svg",
            "figures/fig177_exp572_574_register_drivers_same_stem_y_olor_and_zodiac_rings.svg",
            "figures/fig178_exp575_577_sawtooth_drift_6suffix_table_and_zodiac_12month_edy.svg",
            "figures/fig179_exp578_580_580exp_milestone_verso_sawtooth_in_class_and_zodiac_step.svg",
            "figures/fig180_exp581_583_180fig_milestone_in_top5_verso_4feat_and_dual_solstice.svg",
            "figures/fig181_exp584_586_pair_aiin_verso_controls_and_astro_cosmo_null.svg",
            "figures/fig182_exp587_589_left_triggers_same_leaf_verso_and_zodiac_concentric.svg",
            "figures/fig183_exp590_592_590exp_milestone_curA_triggers_verso_qo_and_medieval_corpora.svg",
            "figures/fig184_exp593_595_verso_root_cause_left_triggered_atlas_and_wackernagel_showdown.svg",
            "figures/fig185_exp596_598_curA_atlas_verso_trigger_ols_and_6corpora_showdown.svg",
            "figures/fig186_exp599_601_600exp_grand_milestone_sho_seam_audit_and_symmetric_mirror_showdown.svg",
            "figures/fig187_exp602_604_top50_constituents_gregory_rule_and_top15_qap_showdown.svg",
            "figures/fig188_exp605_607_4word_frame_verso_quintile_ramp_and_qap_specificity.svg",
            "figures/fig189_exp608_610_unified_qo_blockers_verso_seesaw_and_antisym_qap.svg",
            "figures/fig190_exp611_613_low_antisym_dissection_post_m_boundary_and_12corpora_showdown.svg",
            "figures/fig191_exp614_616_allomorph_collapse_continuing_m_and_3d_split_showdown.svg",
            "figures/fig192_exp617_619_symmetric_S_communities_m_decay_and_local_swap_showdown.svg",
            "figures/fig193_exp620_622_620exp_milestone_pure_wordorder_pmi_register_flip_and_latin_mix.svg",
            "figures/fig194_exp623_625_4level_variance_bothsides_drift_and_Mpure_qap.svg",
            "figures/fig195_exp626_628_6class_recto_verso_line0_preview_and_physical_label_2register.svg",
            "figures/fig196_exp629_631_630exp_milestone_zerosum_budget_line0_w1end_and_balneo_Lt_al.svg",
            "figures/fig197_exp632_634_same_stem_switch_curA_line0_null_and_6x4_label_matrix.svg",
            "figures/fig198_exp635_637_cross_scribe_switch_prose_4liquid_and_hand4_celestial.svg",
            "figures/fig199_exp638_640_640exp_milestone_zodiac_12m_2d_lr_and_external_4ending.svg",
            "figures/fig200_exp641_643_200fig_grand_milestone_stemmed_4liquid_zodiac_and_15corpora.svg",
            "figures/fig201_exp644_646_ab_shared_stems_6x10_labels_and_zeroshot_rosettes_cosmo.svg",
            "figures/fig202_exp647_649_rosettes_9discs_cosmo_reversals_and_lc_jars.svg",
            "figures/fig203_exp650_652_650exp_milestone_unified_atlas_5x7_anova_and_lc_headers.svg",
            "figures/fig204_exp653_655_10suffix_anova_lc_frame_and_external_5genre_lofo.svg",
            "figures/fig205_exp656_658_in_n_subvariants_ok_ot_factorial_and_loso_double_dissociation.svg",
            "figures/fig206_exp659_661_660exp_milestone_aiin_domain_wordwide_anova_and_ybare_closer.svg",
            "figures/fig207_exp662_664_ybare_enclitic_hand2_ain_and_12d_boundary_map.svg",
            "figures/fig208_exp665_667_m_vs_ybare_99pct_balneo_folios_and_q14_unified_hb.svg",
            "figures/fig209_exp668_670_670exp_milestone_balneo_edy_ar_external_linelock_and_f86v6_scan.svg",
            "figures/fig210_exp671_673_210fig_milestone_balneo_folio_scale_and_paralen_control.svg",
            "figures/fig211_exp674_676_l1_l2_qo_jump_f86v6_pf_lexicon_and_balneo_lofo.svg",
            "figures/fig212_exp677_679_line1_postheader_o_balneo_ablation_and_f86v6_rank1.svg",
            "figures/fig213_exp680_682_680exp_milestone_w0_line1_law_nonpf_control_and_3stage_benchmark.svg",
            "figures/fig214_exp683_685_syllable_split_falsified_despacing_and_6lang_zodiac.svg",
            "figures/fig215_exp686_688_adj_len_lag1_9mech_showdown_and_bpe_collapse.svg",
            "figures/fig216_exp689_691_690exp_milestone_seam_coupling_bpe35_abjad_and_toy_proof.svg",
            "figures/fig217_exp692_694_bpe35_abjad_falsified_bare_comma_28x_and_gate20.svg",
            "figures/fig218_exp695_697_comma_fusion_dual_debiased_and_seam_atlas.svg",
            "figures/fig219_exp698_700_700exp_milestone_seam_vocab_and_mechanisms.svg",
            "figures/fig220_exp701_703_220fig_milestone_scribe_seam_selective_and_peeled_stems.svg",
            "figures/fig221_exp704_706_section_asymmetry_ab_diff_and_stem_affix_bits.svg",
            "figures/fig222_exp707_709_interior_stem_order_shared_ab_and_12sys_map.svg",
            "figures/fig223_exp710_712_710exp_milestone_sparsity_edge_and_paradox.svg",
            "figures/fig224_exp713_715_edge_univ_sameline_and_bag_network.svg",
            "figures/fig225_exp716_718_225fig_milestone_para_notop30_and_anchors.svg",
            "figures/fig226_exp719_721_720exp_milestone_pairs_bridge_and_hoax_7gate.svg",
            "figures/fig227_exp722_724_bridge_slot_echo_collapse_and_latin_mm.svg",
            "figures/fig228_exp725_727_725exp_milestone_echo_lenctrl_and_8of8_hoax.svg",
            "figures/fig229_exp728_730_730exp_milestone_6class_echo_and_5locks.svg",
            "figures/fig230_exp731_733_230fig_milestone_sufctrl_decay_and_zeroshot.svg",
            "figures/fig231_exp734_736_wlast_catch_decay_ext_and_10gate.svg",
            "figures/fig232_exp737_739_freqmatch_wlast_repeat_and_2x2plane.svg",
            "figures/fig233_exp740_742_740exp_milestone_notop20_folio2x2_and_skew.svg",
            "figures/fig234_exp743_745_745exp_milestone_conjoint_repeat_and_16dnull.svg",
            "figures/fig235_exp746_748_235fig_milestone_spread_edge16d_and_2family.svg",
            "figures/fig236_exp749_751_750exp_grand_milestone_rv_6class_and_hoax7.svg",
            "figures/fig237_exp752_754_herbal_rv_decomp_pharma_ctrl_and_solar_decl.svg",
            "figures/fig238_exp755_757_zodiac_jackknife_herbal_leaf_and_linear_ctrl.svg",
            "figures/fig239_exp758_760_760exp_milestone_zodiac_flip_herbal_excl_and_va_dial.svg",
            "figures/fig240_exp761_763_240fig_milestone_herbal_ortho_zodiac_rings_and_6x4_census.svg",
            "figures/fig241_exp764_766_zero_edy_herbal_closure_and_6lang_zodiac.svg",
            "figures/fig242_exp767_769_decouple_nonae_and_whole_ms_lexicon_collapse.svg",
            "figures/fig243_exp770_772_770exp_milestone_lenctrl_zodiac_y_and_s2_parent.svg",
            "figures/fig244_exp773_775_775exp_milestone_scribes_parent_first_and_collapse.svg",
            "figures/fig245_exp776_778_245fig_milestone_mut_alpha_radius_and_demut_order.svg",
            "figures/fig246_exp779_781_780exp_milestone_dag_mut_labels_and_hoax8.svg",
            "figures/fig247_exp782_784_alpha_calib_lc_s3_and_10wall_hoax8.svg",
            "figures/fig248_exp785_787_785exp_milestone_branching_balneo_and_hoax9.svg",
            "figures/fig249_exp788_790_790exp_milestone_hapax_curAB_and_hoax10.svg",
            "figures/fig250_exp791_793_250fig_grand_milestone_line0_cliff_and_hoax11.svg",
            "figures/fig251_exp794_796_w4_signatures_s3_audit_and_demut_visual_null.svg",
            "figures/fig252_exp797_799_zodiac_astron_stars_q20_and_15c_volvelle.svg",
            "figures/fig253_exp800_802_800exp_grand_milestone_f57v_solstice_and_phase_ci.svg",
            "figures/fig254_exp803_805_805exp_milestone_stars_bimodal_scribe_ctrl_and_f57v_gen.svg",
            "figures/fig255_exp806_808_255fig_milestone_f58rv_bridge_samebase_flip_and_morpheme_volvelle.svg",
            "figures/fig256_exp809_811_810exp_milestone_f57v_r1_flippers_and_volvelle_showdown.svg",
            "figures/fig257_exp812_814_f57v_r1_words_otok_pharma_and_len5_volvelle_oov.svg",
            "figures/fig258_exp815_817_815exp_milestone_ok_flip_5prefix_and_l3_8_volvelle_blueprint.svg",
            "figures/fig259_exp818_820_820exp_grand_milestone_ok_dial_rings_and_7pillar_synthesis.svg",
            "figures/fig260_exp821_823_260fig_grand_milestone_tail_2x2_plane_and_volvelle_archetypes.svg",
            "figures/fig261_exp824_826_825exp_milestone_1edit_grammar_folio_2x2_and_v5_sim.svg",
            "figures/fig262_exp827_829_98pct_compound_72stem_catalog_and_15c_almanac_counts.svg",
            "figures/fig263_exp830_832_830exp_milestone_99_8pct_closure_astro_2x2_and_5traditions.svg",
            "figures/fig264_exp833_835_835exp_milestone_final29_astro_cmh_and_workshop_economy.svg",
            "figures/fig265_exp836_838_265fig_milestone_otv_meta_f67r2_12plus27_and_pareto_knee.svg",
            "figures/fig266_exp839_841_840exp_grand_milestone_f67r2_loso_5scribes_and_10pillars.svg",
            "figures/fig267_exp842_844_scribe_ring_overlap_f68_f69_and_vademecum_entropy.svg",
            "figures/fig268_exp845_847_845exp_milestone_core68_circular_meta_and_v5_mi.svg",
            "figures/fig269_exp848_850_850exp_grand_milestone_hub_flexibility_12diag_atlas_and_108blueprint.svg",
            "figures/fig270_exp851_853_270fig_grand_milestone_concentric_volvelle_diagram.svg",
            "figures/fig271_exp854_856_855exp_milestone_3x3_domino_4quad_outliers_and_crib_power.svg",
            "figures/fig272_exp857_859_rv_dial_lock_cross_scribe_18x18_seam_and_6folio_parse.svg",
            "figures/fig273_exp860_862_860exp_1500test_grand_milestone_v5_seam_d2_null_and_fdr_audit.svg",
            "figures/fig274_exp863_865_865exp_milestone_mdl_circular_seam_and_4transcribers.svg",
            "figures/fig275_exp866_868_275fig_milestone_4alphabet_pareto_k108_trackA_and_invariance_matrix.svg",
            "figures/fig276_exp869_871_870exp_milestone_ciphers_5d_label_sectors_and_checkpoint.svg",
            "figures/fig277_exp872_874_6label_15slots_closed72_ablation_and_ring_circle.svg",
            "figures/fig278_exp875_877_875exp_milestone_r1s_closed72_k4_and_wheel_rotation.svg",
            "figures/fig279_exp878_880_880exp_grand_milestone_k4_guilds_5scribe_rotation_and_10audit.svg",
            "figures/fig280_exp881_883_pharma_1to1_gap_collision_and_4mech_elimination.svg",
            "figures/fig281_exp884_886_pharma_rare_stems_gap_continuity_and_lev1_anatomy.svg",
            "figures/fig282_exp887_889_pharma_herbal_bridge_p0w0_unique_and_zodiac_honest_check.svg",
            "figures/fig283_exp890_892_p0w0_gallows_ctrl_balneo_null_and_line0_body_split.svg",
            "figures/fig284_exp893_895_p0w0_alien_break_m5_twostage_and_f116v_audit.svg",
            "figures/fig285_exp896_898_p0w0_compound_5sec_control_and_top12_roles.svg",
            "figures/fig286_exp899_901_900exp_milestone_crosspara_cohesion_comma_ctrl_and_ledger.svg",
            "figures/fig287_exp902_904_stars_leaf_cliff_sor_aiin_frame_and_balneo_pool.svg",
            "figures/fig288_exp905_907_stars_lev3_459x_herbal_rv_null_and_split_vs_fused.svg",
            "figures/fig289_exp908_910_910exp_milestone_stars_bridge_88pct_islands_and_aiin_atlas.svg",
            "figures/fig290_exp911_913_290fig_milestone_stars_hb_null_inflection_and_sd_vs_o_alternation.svg",
            "figures/fig291_exp914_916_15prefix_sandhi_matrix_stripped_order_and_latin_italian_contrast.svg",
            "figures/fig292_exp917_919_buffer_strip_seam_61pct_stars_149x_and_lr_223x_causality.svg",
            "figures/fig293_exp920_922_920exp_milestone_residual_seam_core_zipf_and_layer4_wall.svg",
            "figures/fig294_exp923_925_wf_core_reset_bimodal_slot_split_and_encoding_showdown.svg",
            "figures/fig295_exp926_928_atomic_393x_interior_154x_and_top50_core_seam.svg",
            "figures/fig296_exp929_931_930exp_milestone_atomic_inventory_label_map_and_top50_directed.svg",
            "figures/fig297_exp932_934_atomic_exclusivity_lev1_giant_web_and_lenge2_order_null.svg",
            "figures/fig298_exp935_937_paleo_1glyph_or100_pharma_fuzzy_null_and_14particle_slot.svg",
            "figures/fig299_exp938_940_940exp_milestone_nondest_strip_slot_locked_and_3layer_blueprint.svg",
            "figures/fig300_exp941_943_300fig_grand_milestone_overinflection_6of6_probe_and_audit.svg",
            "figures/fig301_exp944_946_circumfix_overinflection_7of7_calibrated_and_21anchors.svg",
            "figures/fig302_exp947_949_oos_overinflection_bursty_hubs_and_curAB_invariance.svg",
            "figures/fig303_exp950_952_950exp_grand_milestone_qap_null_vertical_stress_and_ledger.svg",
            "figures/fig304_exp953_955_unified_4comp_9of9_8d_genre_showdown_and_crib_power.svg",
            "figures/fig305_exp956_958_oos_dual_stress_crib_ranking_and_4hyp_scorecard.svg",
            "figures/fig306_exp959_961_960exp_milestone_pharma_zodiac_dissociation_and_33anchors.svg",
            "figures/fig307_exp962_964_cmh_confound_audit_dual5_dossiers_and_crosschannel_integration.svg",
            "figures/fig308_exp965_967_pharma_logistic_29x29_qap_scaling_and_leaf_cliff_closure.svg",
            "figures/fig309_exp968_970_29x29_blind_qap_marginalia_audit_and_970exp_milestone.svg",
            "figures/fig310_exp971_973_pharma16d_null_zodiac26_rings_and_optimal_5crib_seeding.svg",
            "figures/fig311_exp974_976_peripheral_anatomy_29x29_topology_and_cross_author_qap_limit.svg",
            "figures/fig312_exp977_979_information_capacity_3part_wrapper_and_25leaf_topic_mi.svg",
            "figures/fig313_exp980_982_980exp_milestone_lossy100_wrapper_budget_and_topic_inversion.svg",
            "figures/fig314_exp983_985_stars_wrapper_stem_lock_5sec_inversion_and_svd_dim.svg",
            "figures/fig315_exp986_988_curB_pc123_3d_parametric_showdown_and_stars_100pct_rv_bimodality.svg",
            "figures/fig316_exp989_991_990exp_milestone_mode_anatomy_rv_census_and_11d_closure.svg",
            "figures/fig317_exp992_994_herbalA_bifolium_lock_within_leaf_mi_and_stars_anchors.svg",
            "figures/fig318_exp995_997_herbalA_mode2_bridge_codex_bifolium_lock_and_paradedup.svg",
            "figures/fig319_exp998_1000_1000exp_grand_milestone_bifolium_closure_and_layer4_verdict.svg",
            "figures/fig320_exp1001_1003_320fig_milestone_frontiers_7corpus_3d_and_anchor_screening.svg",
            "figures/fig321_exp1004_1006_astro_cosmo_anatomy_bencao_structured_3d_and_audit.svg",
            "figures/fig322_exp1007_1009_paradigm_6classes_stars_template_lflc_and_closed_code_5d.svg",
            "figures/fig323_exp1010_1012_1010exp_milestone_c4c5_matrix_6label_atlas_and_minimal_pairs.svg",
            "figures/fig324_exp1013_1015_wrapper_2bit_freedom_forbidden_cells_and_codex_2dial.svg",
            "figures/fig325_exp1016_1018_325fig_milestone_wrapper_coherence_pref_suf_and_8d_closure.svg",
            "figures/fig326_exp1019_1021_1020exp_milestone_left18_right18_and_3dial_86slot_spec.svg",
            "figures/fig327_exp1022_1024_stars_42d_paras_line0_3dial_preview_and_polarity_audit.svg",
            "figures/fig328_exp1025_1027_stars_para_chaining_line0_header_ctrl_and_suffix_drivers.svg",
            "figures/fig329_exp1028_1030_1030exp_milestone_chaining_detrend_spread_and_w0_tag.svg",
            "figures/fig330_exp1031_1033_330fig_milestone_smooth_vs_step_top50_and_10d_ar1.svg",
            "figures/fig331_exp1034_1036_ar1_halflife_bifolium_scope_and_latin_top50_contrast.svg",
            "figures/fig332_exp1037_1039_affix_ar1_3way_coupling_entry_clock_and_m5b.svg",
            "figures/fig333_exp1040_1042_12affix_update_stars_vs_balneo_clock_and_cross_section.svg",
            "figures/fig334_exp1043_1045_balneo_latin_clock_l18_ablation_and_latin_jumps.svg",
            "figures/fig335_exp1046_1048_stem_band_jump_null_l18_r3_anatomy_and_5sec_clock.svg",
            "figures/fig336_exp1049_1051_cipher_closed_code_jumps_3x3_r0_r3_and_smallk_audit.svg",
            "figures/fig337_exp1052_1054_bias_free_clock_state_affix_showdown_and_gap_anatomy.svg",
            "figures/fig338_exp1055_1057_shared_subspace_r18_3way_unification_and_1line_ablation.svg",
            "figures/fig339_exp1058_1060_left18_axis_right18_loo_zscore_audit_and_zodiac_polarity.svg",
            "figures/fig340_exp1061_1063_zodiac_currierB_scope_crossword_decoupling_and_hurwicz.svg",
            "figures/fig341_exp1064_1066_herbalB_single_scribe_pure49_ar1_and_herbalA_ortho_axis.svg",
            "figures/fig342_exp1067_1069_drop_e_residual_collapse_herbalA_confounds_and_hand2_quire_blocks.svg",
            "figures/fig343_exp1070_1072_post_affix_stem_budget_curB_shared_quire_and_herbalA_4p_bifolium.svg",
            "figures/fig344_exp1073_1075_herbalA_left18_anatomy_q20_2p_vs_4p_and_stars_rare_c2.svg",
            "figures/fig345_exp1076_1078_codex_c2_burstiness_q20_boundary_ar1_and_herbalA_interior_lock.svg",
            "figures/fig346_exp1079_1081_q20_stars_zodiac_no_ae_and_herbalA_ink_lock.svg",
            "figures/fig347_exp1082_1084_curB_zodiac_raw_ink_and_herbalA_headword_showdown.svg",
            "figures/fig348_exp1085_1087_q20_recipe_shift_pharma_ink_and_herbalA_freq_matched.svg",
            "figures/fig349_exp1088_1090_q20_shift_dissection_5labels_and_balneo_astro_pigments.svg",
            "figures/fig350_exp1091_1093_lz_ls_currier_ctrl_wlast_margin_and_5fp_scorecard.svg",
            "figures/fig351_exp1094_1096_lz_ls_tag_lofo_7fp_scorecard_and_pre_gap_anatomy.svg",
            "figures/fig352_exp1097_1099_info_survival_frontier_chsh_exclusion_and_wordwrap_refutation.svg",
            "figures/fig353_exp1100_1102_gap_hypotheses_pure_consonant_and_reversible_encoder_wall.svg",
            "figures/fig354_exp1103_1105_layout_gradient_lzls_closure_and_4lang_codebook_proof.svg",
            "figures/fig355_exp1106_1108_linebreak_3layer_coupled_capacity_and_q13_ln_spatial.svg",
            "figures/fig356_exp1109_1111_visual_ink_bifolium_5dial_atomic_and_hmax_fp8.svg",
            "figures/fig357_exp1112_1114_multilingual_fp8_hybrid_and_productive_showdown.svg",
            "figures/fig358_exp1115_1117_hapax_h2_pinning_trigram_showdown_and_7sec_map.svg",
            "figures/fig359_exp1118_1120_twotier_showdown_minimal_dfa_and_multilingual_cliff.svg",
            "figures/fig360_exp1121_1123_paleo_dfa_nonling_and_twolayer_final_showdown.svg",
            "figures/fig361_exp1124_1126_external_15c_cremma_alphita_abc_qap_and_hybrid.svg",
            "figures/fig362_exp1127_1129_external_ciphers_trithemius_syllable_and_dfa104.svg",
            "figures/fig363_exp1130_1132_numerals_f116v_zodiac_and_pen_paper_dfa104.svg",
            "figures/fig364_exp1133_1135_v5_closure_stroke_vogt_and_f116v_f57v.svg",
            "figures/fig365_exp1136_1138_alien_glyphs_zero_trans_dfa_and_rewiring.svg",
            "figures/fig366_exp1139_1141_f57v_f66r_ink_3sec_dfa_and_transducer.svg",
            "figures/fig367_exp1142_1144_circular_ctrl_87herbal_and_2stage_wall.svg",
            "figures/fig368_exp1145_1147_irreducible_stems_alphita_and_botanical_mantel.svg",
            "figures/fig369_exp1148_1150_lev1_superfamilies_labels_and_herbalB.svg",
            "figures/fig370_exp1151_1153_label_compounds_pharma_lc_and_balneo_burst.svg",
            "figures/fig371_exp1154_1156_deep82_lc_lf_decomp_and_lag_burst.svg",
            "figures/fig372_exp1157_1159_clean31_lag1_boundaries_and_cropped_ink.svg",
            "figures/fig373_exp1160_1162_lev1_ring_step_denoised571_and_clean31_closure.svg",
            "figures/fig374_exp1163_1165_lev1_asymmetry_lag1_showdown_and_codex_consensus.svg",
            "figures/fig375_exp1166_1168_hybrid_mixing_ratio_d_drift_and_unanimous_audit.svg",
            "figures/fig376_exp1169_1171_boundary_hybrid_h2_ddrop_ink_and_currier_ab_split.svg",
            "figures/fig377_exp1172_1174_wrap_7of7_closure_dialect_split_and_all_r1_prefixes.svg",
            "figures/fig378_exp1175_1177_h2_outlier_d_drop_context_and_19gate_fp8_holdout.svg",
            "figures/fig379_exp1178_1180_c12_interior_c13_idioms_and_p0_function.svg",
            "figures/fig380_exp1181_1183_r1_gradient_c13_bipolar_and_p0_spatial_ink.svg",
            "figures/fig381_exp1184_1186_r1_r3_orthog_pure98_frames_and_balneo_pitch.svg",
            "figures/fig382_exp1187_1189_3d_additive_pure98_burst_and_balneo_mid_p0.svg",
            "figures/fig383_exp1190_1192_r2_glyph_gradient_currierB_unigram_burst_and_ab_ba_osc.svg",
            "figures/fig384_exp1193_1195_kt_minpairs_aba_osc_and_long_para_burst.svg",
            "figures/fig385_exp1196_1198_kt_order_aba_latin_and_long_para_stationarity.svg",
            "figures/fig386_exp1199_1201_kt_marginal_xink_lagcurve_and_q20_folioy.svg",
            "figures/fig387_exp1202_1204_folioy_qot_aa_catalog_and_kt_simpson.svg",
            "figures/fig388_exp1205_1207_folioy_sawtooth_aa_vs_aba_and_kt_close.svg",
            "figures/fig389_exp1208_1210_aba_markov_folioy_close_and_lev1_lag.svg",
            "figures/fig390_exp1211_1213_abap_eulerian_markov_and_heaps_slots.svg",
        ]
        for rel_svg in expected_svgs:
            self.assertIn(rel_svg, doc_corpus)
            svg_path = ROOT / rel_svg
            self.assertTrue(svg_path.is_file(), f"Missing {rel_svg}")
            root_el = ET.fromstring(svg_path.read_text(encoding="utf-8"))
            vb = root_el.attrib.get("viewBox", "0 0 920 500").split()
            svg_w = float(vb[2])
            has_two_col_gutter = any(
                el.tag.split("}")[-1] == "rect" and el.attrib.get("x") == "24" and el.attrib.get("width") in ("424", "430")
                for el in root_el.iter()
            )
            for el in root_el.iter():
                tag = el.tag.split("}")[-1]
                if tag == "rect" and "x" in el.attrib and "width" in el.attrib:
                    rx = float(el.attrib["x"])
                    rw = float(el.attrib["width"])
                    self.assertLessEqual(rx + rw, svg_w + 0.5, f"SVG rect horizontal overflow in {rel_svg}: x={rx}, w={rw}")
                    if has_two_col_gutter and 100.0 <= rx <= 320.0 and rel_svg in (
                        "figures/fig14_exp50_53_relational_critic_doubt_and_rosettes.svg",
                        "figures/fig15_exp54_57_compact_17gate_lzma_labels_and_oos.svg",
                        "figures/fig16_exp58_59_multimodal_pixels_and_pigments.svg",
                        "figures/fig17_exp60_63_ink_pharma_controls_and_gate18.svg",
                        "figures/fig18_exp64_68_forensics_margins_roles_and_dinov2.svg",
                        "figures/fig19_exp69_72_grayscale_roles_loso_flourish_and_mdl.svg",
                        "figures/fig20_exp73_77_oov_twins_ceiling_and_singulions.svg",
                        "figures/fig21_exp78_82_marginalization_perplexity_rules_q20_and_anchors.svg",
                        "figures/fig22_exp83_86_pharma_pmi_ledger_scribe_drift_and_dante.svg",
                        "figures/fig23_exp87_90_folio_loqo_mi_budget_strata_and_generative.svg",
                        "figures/fig24_exp91_95_macer_loco_ary_aly_seriation_interior_and_network.svg",
                        "figures/fig25_exp96_100_zodiac_viterbi_rdof_rulecard_and_milestone.svg",
                        "figures/fig26_exp101_104_ary_blind_2d_axes_topology_and_rosetta.svg",
                        "figures/fig27_exp105_108_process_forensics_cipher_cribs_and_tournament.svg",
                        "figures/fig28_exp109_114_primitive_bpe_ink_dip_numbers_patients_and_vorlage.svg",
                        "figures/fig29_exp115_118_gpu_residual_subclause_arrow_formats_and_crib_cli.svg",
                        "figures/fig30_exp119_122_sae_cache_mask_clause_archetypes_and_glossary_screen.svg",
                        "figures/fig31_exp123_128_causal_steering_dinov2_hw_decay_mutation_and_stress.svg",
                        "figures/fig32_exp129_134_zero_eva_glyphs_fullpage_lm_twin_steer_cka_and_em.svg",
                        "figures/fig33_exp135_138_binarized_zero_eva_gw_rope_window_and_pigment_em.svg",
                        "figures/fig34_exp139_143_inductive_zero_eva_typology_norm_gw_anchors_and_graduation.svg",
                        "figures/fig35_exp144_148_hapax_reexam_loco_pure_topics_real_typology_and_pixel_cache.svg",
                        "figures/fig36_exp149_150_logit_knn_saliency_shorthand_notation_and_currier_a_topics.svg",
                        "figures/fig37_exp151_155_phase7_202model_farm_and_bayesian_mdl_tournament.svg",
                        "figures/fig38_exp156_160_phase8_causal_vae_real_notation_p0_header_and_5fold_clip.svg",
                        "figures/fig39_exp161_162_formal_grammar_temp1_domino_and_unified_medieval_notation.svg",
                        "figures/fig40_exp163_165_quire20_msa_domino_pairs_and_ensemble.svg",
                        "figures/fig41_exp166_168_torus_tda_and_physical_seams.svg",
                        "figures/fig42_exp169_170_minimal_pfst_and_rosettes_topology.svg",
                        "figures/fig43_exp171_173_torus_grid_noneq_current_and_modulation.svg",
                        "figures/fig44_exp174_175_fold_state_and_phylogenetic_splits.svg",
                        "figures/fig45_exp176_178_ecc_conservation_and_manuscript_genesis.svg",
            "figures/fig46_exp179_181_ecc_repair_5workshops_and_parchment.svg",
            "figures/fig47_exp182_184_external_integration_leafblock_and_stratigraphy.svg",
            "figures/fig48_exp185_187_external_arena_ghost_codex_and_boundary_alignment.svg",
            "figures/fig49_exp188_190_ghost_linebreaks_semantic_qap_and_chromatic_ghosts.svg",
            "figures/fig50_exp191_193_highpass_pmi_and_timm_reset_paradox.svg",
            "figures/fig51_exp194_196_adversarial_forgery_highpass_scan_and_3way_paradox.svg",
            "figures/fig52_exp197_199_paradox_solver_sinkhorn_and_decipherment_paradigms.svg",
            "figures/fig53_exp200_202_decipherment_qap_zodiac_cribs_and_hps_dossier.svg",
            "figures/fig54_exp203_205_zodiac_lofo_4cue_solver_and_hps_visual_audit.svg",
            "figures/fig55_exp206_208_syllabic_blocks_humoral_grid_and_crib_frontier.svg",
            "figures/fig56_exp209_211_spectral_axes_golden_hubs_and_block_syllable_qap.svg",
            "figures/fig57_exp212_214_axis2_transfer_hub_roles_and_external_key_showdown.svg",
            "figures/fig58_exp215_217_sorted_anagram_nomenclator_and_12cipher_scorecard.svg",
            "figures/fig59_exp218_220_nomenclator_vs_notation_graphlet_and_crib_dossier.svg",
            "figures/fig60_exp221_223_funcwords_herbal_line1_and_fused_nomenclator.svg",
            "figures/fig61_exp224_226_prefix_align_graduation_and_circumfix_cmi.svg",
            "figures/fig62_exp227_229_circumfix_inventory_nomenclator_v2_and_dissection.svg",
            "figures/fig63_exp230_232_edy_replacement_nomenclator_v3_and_paradigm_export.svg",
            "figures/fig64_exp233_235_ab_norm_nomenclator_v4_and_235exp_synthesis.svg",
            "figures/fig65_exp236_238_nomenclator_v5_cross_dialect_and_q20_templates.svg",
            "figures/fig66_exp239_241_q20_latin_case_paradigm_and_avalanche.svg",
            "figures/fig67_exp242_244_zero_leakage_avalanche_circumfix_anatomy_and_5lang_roots.svg",
            "figures/fig68_exp245_247_root_allomorphs_skeleton_showdown_and_chao1_lexicon.svg",
            "figures/fig69_exp248_250_stage2_validation_triple_attack_and_250exp_milestone.svg",
            "figures/fig70_exp251_253_stage2_phrases_balneo_bridges_and_network_verdict.svg",
            "figures/fig71_exp254_256_syllable_falsification_rosetta_csp_and_pmi_gap.svg",
            "figures/fig72_exp257_259_codebook_inversion_pharma_transfer_and_rank3_collapse.svg",
            "figures/fig73_exp260_262_svd_axes_anatomy_hmm_slot_test_and_pharma_map.svg",
            "figures/fig74_exp263_265_folio_topic_recovery_transposition_and_margin_anchors.svg",
            "figures/fig75_exp266_268_folio_graph_qap_transposition_audit_and_folio_clusters.svg",
            "figures/fig76_exp269_271_herbalA_subtopics_3cue_qap_and_zodiac_seasons.svg",
            "figures/fig77_exp272_274_near_dups_multilingual_qap_and_bridge_folios.svg",
            "figures/fig78_exp275_277_affix_swaps_f57v_wheel_and_2x2_herbal_showdown.svg",
            "figures/fig79_exp278_280_suffix_allomorphs_botanical_cribs_and_3way_verdict.svg",
            "figures/fig80_exp281_283_taxonomic_factorability_grid_and_suffix_classifiers.svg",
            "figures/fig81_exp284_286_suffix_anatomy_minimal_pairs_and_2block_code.svg",
            "figures/fig82_exp287_289_block_grammar_routeA_astro_and_routeB_propagation.svg",
            "figures/fig83_exp290_292_290exp_milestone_f57v_ablation_catalog_and_mdl.svg",
            "figures/fig84_exp293_295_root_internal_classifiers_gallows_and_3layer_tree.svg",
            "figures/fig85_exp296_298_85fig_milestone_vowels_rfinals_and_zerodict_classifier.svg",
            "figures/fig86_exp299_301_300exp_milestone_latin_control_oov_decoder_and_bit_budget.svg",
            "figures/fig87_exp302_304_balneo_visuals_pharma_jars_and_semitic_vs_wilkins.svg",
                    ):
                        self.assertLessEqual(rx + rw, 360.0, f"Left-panel bar encroaches center gutter in {rel_svg}: x={rx}, w={rw}")
                elif tag == "text" and "x" in el.attrib:
                    tx = float(el.attrib["x"])
                    self.assertLessEqual(tx, svg_w - 8.0, f"SVG text x overflow in {rel_svg}: x={tx}")

        # Verify exp17-exp26 invariants & README exact entropy sync
        r17 = json.loads((ROOT / "results/exp17_cross_line_priming.json").read_text(encoding="utf-8"))
        self.assertGreater(r17["Voynich_MS408_Real"]["within_folio_interior_adjacent_line_test"]["levenshtein_1_variant_d1"]["z_score"], 5.0)
        self.assertLess(abs(r17["Controls"]["Gen_LineReset_Domino_FST"]["levenshtein_1_variant_d1"]["z_score"]), 2.0)

        r18 = json.loads((ROOT / "results/exp18_paragraph_and_burstiness.json").read_text(encoding="utf-8"))
        b18 = r18["18B_fixed_100word_block_burstiness_comparison"]
        self.assertGreater(b18["Voynich_Quire20_SingleScribe3_Only"]["obs_mean_fano_dispersion"], 1.05)
        self.assertLess(b18["Gen_LineReset_Domino_FST"]["obs_mean_fano_dispersion"], 1.02)
        self.assertIn("top8_folio_localized_medium_freq_12_to_80", r18["18C_unsupervised_function_vs_content_separation"]["Currier_A"])

        r19 = json.loads((ROOT / "results/exp19_hapax_anatomy.json").read_text(encoding="utf-8"))
        p_para_hap = r19["19A_positional_and_gap_hapax_enrichment"]["para_initial_line1_w0"]["wilcoxon_p_vs_interior"]
        self.assertGreater(p_para_hap, 0.0)
        self.assertLess(p_para_hap, 1e-15)

        r20 = json.loads((ROOT / "results/exp20_lacunae_and_drift.json").read_text(encoding="utf-8"))
        self.assertIn("within_quire_centered_spearman_r", r20["20A_lacunae_and_leaf_lag_curve"]["non_conjoint_leaf_distance_spearman"])

        r21 = json.loads((ROOT / "results/exp21_multiscale_generator_and_capacity.json").read_text(encoding="utf-8"))
        self.assertEqual(r21["21A_nine_constraint_joint_scorecard"]["Voynich_MS408_Real"]["n_gates_passed"], 9)
        self.assertEqual(r21["21A_nine_constraint_joint_scorecard"]["Gen_Hierarchical_Sheet_Line_Automaton"]["n_gates_passed"], 9)
        self.assertEqual(r21["21B_channel_capacity_and_keyless_opacity"]["stateful_allomorphic_latin_probe"]["with_key_exact_word_recovery_pct"], 100.0)
        cap21 = r21["21B_channel_capacity_and_keyless_opacity"]["ms408_empirical_word_entropy_decomposition"]
        self.assertIn(f"`{cap21['bias_corrected_mi_consumed_by_surface_constraints_bits']:.3f}`", doc_corpus)
        self.assertIn(f"`{cap21['bias_corrected_residual_word_entropy_bits']:.3f}`", doc_corpus)

        r22 = json.loads((ROOT / "results/exp22_header_and_topics.json").read_text(encoding="utf-8"))
        self.assertGreater(r22["22B_unsupervised_lexical_topic_clustering"]["Strictly_Within_Currier_B_4_Sections"]["nmi"], 0.5)

        r23 = json.loads((ROOT / "results/exp23_canonical_peeling.json").read_text(encoding="utf-8"))
        self.assertLess(
            r23["23A_vocabulary_and_zipf_under_peeling"]["Voynich_MS408_Commutation_Peeled_Core_L1_L2_L3"]["n_unique_types"],
            r23["23A_vocabulary_and_zipf_under_peeling"]["Voynich_MS408_Raw_Surface"]["n_unique_types"],
        )

        r24 = json.loads((ROOT / "results/exp24_two_stage_keyless_solver.json").read_text(encoding="utf-8"))
        self.assertGreater(
            r24["PosCtrl_StatefulArmor_Pliny_Naibbe_Latin"]["two_stage_deallomorph_solver"]["lex5_cov_pct"],
            r24["PosCtrl_StatefulArmor_Pliny_Naibbe_Latin"]["one_stage_exp1_solver"]["lex5_cov_pct"] + 5.0,
        )

        r26 = json.loads((ROOT / "results/exp26_rings_and_labels.json").read_text(encoding="utf-8"))
        self.assertGreater(r26["26A_ring_and_zodiac_anatomy"]["within_ring_vs_circle_closure_domino"]["within_ring_adjacent"]["excess_mi_bits"], 0.10)
        self.assertIn("small_sample_uncertainty_and_caveat", r26["26A_ring_and_zodiac_anatomy"]["within_ring_vs_circle_closure_domino"])
        self.assertTrue((ROOT / "voynich_bench.py").is_file())

        r27 = json.loads((ROOT / "results/exp27_scribe_microrules.json").read_text(encoding="utf-8"))
        self.assertEqual(r27["27B_protocol_universality_vs_scribe_heterogeneity"]["n_scribes_with_significant_inline_domino_p_lt_001"], 5)
        self.assertEqual(r27["27A_five_scribe_microrule_decomposition"]["Scribe_4"]["fixed_100w_burstiness"]["block_size_words"], 50)

        r28 = json.loads((ROOT / "results/exp28_codebook_topology.json").read_text(encoding="utf-8"))
        self.assertGreater(
            r28["28A_ppmi_cooccurrence_topology"]["Gen_Hierarchical_Sheet_Line_Automaton"]["clustering_enrichment_ratio"],
            3.0,
        )
        self.assertLess(
            r28["28A_ppmi_cooccurrence_topology"]["Voynich_MS408_Peeled_Core_Stems"]["clustering_enrichment_ratio"],
            1.5,
        )
        self.assertIn("28C_matched_length_16497w_control", r28)

        r29 = json.loads((ROOT / "results/exp29_self_citation_vs_topology.json").read_text(encoding="utf-8"))
        self.assertTrue(r29["29A_manual_self_citation_models"]["Gen_SelfCitation_Plus_LineReset_Allomorphs"]["passes_10th_no_clique_gate_le_150x"])

        r30 = json.loads((ROOT / "results/exp30_scribal_ergonomics.json").read_text(encoding="utf-8"))
        self.assertGreater(r30["30B_right_margin_anticipation"]["slot_profiles"]["L_minus_1_final"]["ends_with_m_pct"], 10.0)
        self.assertLess(r30["30B_right_margin_anticipation"]["slot_profiles"]["L_minus_2"]["ends_with_m_pct"], 3.0)

        r31 = json.loads((ROOT / "results/exp31_workshop_and_ab_boundary.json").read_text(encoding="utf-8"))
        self.assertGreater(r31["31A_herbal_b_scribe2_vs_scribe3"]["top250_vocabulary_cosine"]["HerbalB_Scribe2_vs_HerbalB_Scribe3"], 0.70)

        r32 = json.loads((ROOT / "results/exp32_root_suffix_paradigms.json").read_text(encoding="utf-8"))
        self.assertGreater(r32["Voynich_MS408_Peeled_Core_Stems"]["n_final_unique_roots"], 2000)
        self.assertGreater(r32["Voynich_MS408_Peeled_Matched16497w"]["n_final_unique_roots"], 1400)
        self.assertGreater(r32["Voynich_MS408_Peeled_Core_Stems"]["normalized_paradigm_selectivity_U"], 0.45)

        r33 = json.loads((ROOT / "results/exp33_vertical_visual_priming.json").read_text(encoding="utf-8"))
        self.assertGreater(r33["n_adjacent_interior_line_pairs"], 2000)

        r34 = json.loads((ROOT / "results/exp34_currier_ab_alignment.json").read_text(encoding="utf-8"))
        self.assertGreater(r34["34A_shared_vocab_contextual_invariance"]["z_score"], 10.0)

        r35 = json.loads((ROOT / "results/exp35_root_syntax_and_arrow.json").read_text(encoding="utf-8"))
        self.assertGreater(r35["Voynich_MS408_Peeled_Core_Stems"]["interior_positional_slot_syntax"]["z_score"], 15.0)
        self.assertGreater(r35["Voynich_MS408_Peeled_Core_Stems"]["domino_controlled_class_bigram_syntax"]["z_score"], 3.0)
        self.assertLess(abs(r35["Gen_LineReset_Domino_FST"]["domino_controlled_class_bigram_syntax"]["z_score"]), 2.0)

        r36 = json.loads((ROOT / "results/exp36_supra_domino_idioms.json").read_text(encoding="utf-8"))
        self.assertGreater(r36["36A_supra_domino_collocation_audit"]["Voynich_MS408_Raw_Surface"]["z_score"], 5.0)
        self.assertLess(abs(r36["36A_supra_domino_collocation_audit"]["Gen_LineReset_Domino_FST"]["z_score"]), 2.0)

        r37 = json.loads((ROOT / "results/exp37_formulaic_and_11gate.json").read_text(encoding="utf-8"))
        self.assertGreaterEqual(r37["37A_evaluated_models"]["Gen_SectionRegister_Manual_SelfCitation"]["total_gates_out_of_11"], 10)

        r38 = json.loads((ROOT / "results/exp38_domino_free_ab_transfer.json").read_text(encoding="utf-8"))
        self.assertGreater(r38["38A_domino_free_shared_vocab_alignment"]["z_score"], 6.0)
        self.assertGreater(r38["38A_domino_free_shared_vocab_alignment"]["pure_lag2_skip1_z_score"], 4.0)
        self.assertGreater(r38["38B_out_of_sample_bijective_ab_transfer"]["z_score"], 2.5)

        r39 = json.loads((ROOT / "results/exp39_slot_vs_chain_templates.json").read_text(encoding="utf-8"))
        self.assertGreater(r39["39B_section_five_slot_line_templates"]["mean_cross_section_template_r"], 0.50)

        r40 = json.loads((ROOT / "results/exp40_line_brackets_and_trigrams.json").read_text(encoding="utf-8"))
        self.assertGreater(r40["40A_long_range_line_bracket_coupling"]["onset_w0_to_ending_wlast"]["perm_p"], 0.10)

        r41 = json.loads((ROOT / "results/exp41_thirteen_gate_showdown.json").read_text(encoding="utf-8"))
        self.assertEqual(r41["thirteen_gate_scorecards"]["Voynich_MS408_Real"]["n_gates_passed"], 13)
        self.assertEqual(r41["thirteen_gate_scorecards"]["Gen_SlotTemplate_Manual_Workshop_15c"]["n_gates_passed"], 13)
        self.assertIn("diagnostic_renyi2_arrow_z", r41["thirteen_gate_scorecards"]["Gen_SlotTemplate_Manual_Workshop_15c"]["metrics"])

        r42 = json.loads((ROOT / "results/exp42_loqo_blind_prediction.json").read_text(encoding="utf-8"))
        self.assertEqual(
            r42["42A_and_42D_four_transcriber_loqo_slot_prediction"]["ZL_Zandbergen_EVA"]["n_quires_succeeded"],
            14,
        )
        self.assertGreater(r42["42B_loqo_boundary_marker_prediction"]["initial_pf_gallows_auroc"], 0.70)

        r43 = json.loads((ROOT / "results/exp43_denovo_14gate.json").read_text(encoding="utf-8"))
        self.assertEqual(r43["43C_fourteen_gate_comparison"]["Voynich_MS408_Real"]["n_gates_passed_14"], 14)
        self.assertEqual(r43["43C_fourteen_gate_comparison"]["Gen_DeNovo_15c_SlotMorpheme_Workshop"]["n_gates_passed_14"], 14)
        self.assertLessEqual(abs(r43["43A_arrow_of_time_residual_resolution"]["exp43_PrefixLayerDomino_DeNovo_arrow_z"]), 2.0)
        m43 = r43["43C_fourteen_gate_comparison"]["Gen_DeNovo_15c_SlotMorpheme_Workshop"]["metrics"]
        self.assertIn(f"C5 = {m43['C5_oov_pos_domino_gain_bits']:+.3f}", doc_corpus)
        self.assertIn(f"C8 = {m43['C8_para_start_hapax_diff_pct']:+.1f}%", doc_corpus)
        self.assertIn(f"C9 = {m43['C9_conjoint_bifolio_cos_gap']:+.3f}", doc_corpus)

        r44 = json.loads((ROOT / "results/exp44_narrow_spaces_and_seams.json").read_text(encoding="utf-8"))
        self.assertGreater(r44["44A_morpheme_seam_fusion_test"]["comma_fuses_to_clear_ge5_pct"], 20.0)
        self.assertLess(r44["44A_morpheme_seam_fusion_test"]["dot_fuses_to_clear_ge5_pct"], 5.0)

        r45 = json.loads((ROOT / "results/exp45_page_continuity_and_leaderboard.json").read_text(encoding="utf-8"))
        self.assertGreaterEqual(len(r45["45B_fourteen_gate_leaderboard"]), 8)

        r46 = json.loads((ROOT / "results/exp46_calibrated_denovo_14d.json").read_text(encoding="utf-8"))
        self.assertEqual(r46["46B_calibrated_denovo_workshop"]["scorecard_14gate"]["n_gates_passed_14"], 14)
        self.assertLess(
            r46["46A_continuous_14d_distances"]["Gen_DeNovo_Calibrated_15c_Workshop"]["dist_14d_logz"],
            r46["46A_continuous_14d_distances"]["Gen_DeNovo_15c_SlotMorpheme_Workshop"]["dist_14d_logz"],
        )

        r47 = json.loads((ROOT / "results/exp47_comma_resegmentation.json").read_text(encoding="utf-8"))
        self.assertGreater(
            r47["47A_four_transcriber_narrow_space_verification"]["zl_vs_takahashi_it_exact_eva_fusion"]["enrichment_ratio"],
            20.0,
        )
        self.assertGreater(
            r47["47B_resegmentation_structural_survival"]["Regime_2_Maximal_All_Comma_Fusion"]["supra_domino_collocations"]["z_score"],
            4.0,
        )

        r48 = json.loads((ROOT / "results/exp48_short_lines_cutouts_and_slots.json").read_text(encoding="utf-8"))
        self.assertLess(
            r48["48A_short_para_final_lines_compression_vs_truncation"]["fisher_p_short_final_m_jump"],
            1e-4,
        )
        self.assertEqual(r48["48B_illustration_cutout_split_lines"]["winning_model"], "Continuous_1Line_Span")

        r49 = json.loads((ROOT / "results/exp49_lossless_slot_cipher_14gate.json").read_text(encoding="utf-8"))
        self.assertEqual(
            r49["49B_lossless_15c_5slot_apothecary_ledger_cipher"]["lossless_decodability_verification"]["keyed_exact_token_recovery_pct"],
            100.0,
        )
        self.assertEqual(
            r49["49B_lossless_15c_5slot_apothecary_ledger_cipher"]["scorecard_14gate"]["n_gates_passed_14"],
            14,
        )
        self.assertLess(
            r49["49A_continuous_latin_prose_cipher_with_denovo_armor"]["scorecard_14gate"]["n_gates_passed_14"],
            12,
        )
        self.assertIn("490 base roots", json.dumps(r46["46C_degrees_of_freedom_audit"]))
        self.assertIn("117 / 28,148", doc_corpus)

        r50 = json.loads((ROOT / "results/exp50_relational_slot_tiebreaker.json").read_text(encoding="utf-8"))
        self.assertGreater(r50["Voynich_MS408_Real"]["lag2_skip1_root60_coupling"]["z_score"], 2.5)
        self.assertGreater(r50["Voynich_MS408_Real"]["early_to_late_slot_root60_coupling"]["perm_p"], 0.05)

        r51 = json.loads((ROOT / "results/exp51_adversarial_critic_and_mahalanobis.json").read_text(encoding="utf-8"))
        st51 = r51["51A_fixed_anchor_and_mahalanobis_bootstrap_distances"]["streams"]
        self.assertLess(st51["Gen_DeNovo_Calibrated_15c_Workshop"]["whitened_mahalanobis_14d_dist"], 4.0)
        self.assertLess(st51["Cipher_Lossless_15c_5Slot_Apothecary_Ledger"]["whitened_mahalanobis_14d_dist"], 4.0)
        self.assertGreater(st51["Gen_DeNovo_15c_SlotMorpheme_Workshop"]["whitened_mahalanobis_14d_dist"], 6.0)
        self.assertGreater(r51["51B_adversarial_critic_gate15_discovery"]["non_layout_10_features_vs_exp46_calibrated"]["five_fold_cv_auroc"], 0.90)

        r52 = json.loads((ROOT / "results/exp52_paleographic_doubt_and_confusion.json").read_text(encoding="utf-8"))
        self.assertGreater(r52["52A_paleographic_doubt_anatomy"]["within_folio_top_vs_bottom_doubt"]["wilcoxon_p"], 0.05)
        self.assertGreater(r52["52B_transcriber_confusion_vs_morphological_d1"]["cross_line_morph_indel_pct"], 50.0)
        self.assertLess(r52["52B_transcriber_confusion_vs_morphological_d1"]["zl_it_indel_pct"], 25.0)

        r53 = json.loads((ROOT / "results/exp53_rosettes_foldout_diagnosis.json").read_text(encoding="utf-8"))
        self.assertGreater(r53["53A_quire_n_and_fros_protocol_conformance"]["quire_n_prose_blind_5slot_template_r"], 0.55)
        self.assertLess(r53["53A_quire_n_and_fros_protocol_conformance"]["fRos_map_streams_within_locus_domino"]["perm_p"], 0.01)
        self.assertEqual(r53["53B_rosettes_cross_section_lexical_bridges"]["fRos_9circle_map_face_H4"]["closest_vorlage_section"], "Herbal_B")

        r54 = json.loads((ROOT / "results/exp54_compact_17gate_rematch.json").read_text(encoding="utf-8"))
        self.assertEqual(r54["54A_seventeen_gate_showdown"]["Voynich_MS408_Real"]["n_gates_passed_17"], 17)
        self.assertEqual(
            r54["54A_seventeen_gate_showdown"]["Cipher_Compact_Lossless_15c_Ledger"]["scorecard_17gate"]["n_gates_passed_17"],
            17,
        )
        self.assertEqual(
            r54["54A_seventeen_gate_showdown"]["Cipher_Compact_Lossless_15c_Ledger"]["lossless_decodability_verification"]["keyed_exact_token_recovery_pct"],
            100.0,
        )
        self.assertGreaterEqual(r54["54A_seventeen_gate_showdown"]["Gen_DeNovo_Compact_15c_Workshop"]["n_gates_passed_17"], 16)

        r55 = json.loads((ROOT / "results/exp55_nonlinear_compression_audit.json").read_text(encoding="utf-8"))
        g55 = r55["Voynich_MS408_Real"]["redundancy_gains_lzma_bpc"]
        self.assertGreater(g55["total_within_line_word_order_gain"], 5.0 * g55["within_folio_line_order_gain"])

        r56 = json.loads((ROOT / "results/exp56_zodiac_nymphs_and_jar_labels.json").read_text(encoding="utf-8"))
        self.assertLess(r56["56A_zodiac_nymph_labels_anatomy"]["clockwise_d1_perm_p"], 0.01)
        self.assertLess(r56["56B_pharma_jar_vs_plant_and_label_classes"]["pharma_lc_jars_vs_lf_plants"]["mannwhitney_p_word_len"], 1e-3)

        r57 = json.loads((ROOT / "results/exp57_heldout_folio_prediction.json").read_text(encoding="utf-8"))
        self.assertGreater(r57["57B_heldout_folio_generative_word_stack"]["total_oos_gain_M4_over_M0_bits_per_word"], 0.25)
        self.assertLess(r57["57A_heldout_folio_stem_distribution_prediction"]["conjoint_bifolio_partner_subset"]["wilcoxon_p"], 1e-4)

        r58 = json.loads((ROOT / "results/exp58_multimodal_herbal_mantel.json").read_text(encoding="utf-8"))
        v16_58 = r58["58A_visual_to_lexical_mantel_hierarchy"]["16D_botanical_pigment_vector"]
        self.assertGreater(v16_58["Regime0_Naive_Uncontrolled"]["z_score"], 4.0)
        self.assertGreater(v16_58["Regime2_CrossQuire_Dialect_Scribe_Quire_Stratified"]["perm_p_one_sided_pos"], 0.05)

        r59 = json.loads((ROOT / "results/exp59_multimodal_pigment_and_balneo.json").read_text(encoding="utf-8"))
        self.assertLess(r59["59A_currier_ab_herbal_palette_confound_audit"]["traits"]["red_crimson_pct"]["mannwhitney_p"], 0.02)
        self.assertEqual(r59["59B_stratified_botanical_trait_x_stem_fdr_scan"]["n_surviving_dialect_scribe_stratified_bh_fdr_005"], 0)

        vis_db = json.loads((ROOT / "data/ms408_folio_visual_descriptors.json").read_text(encoding="utf-8"))
        self.assertGreaterEqual(vis_db["n_extracted_folios"], 135)
        self.assertIn("ink_shape_names_24d", vis_db)

        r60 = json.loads((ROOT / "results/exp60_ink_silhouette_and_contrast.json").read_text(encoding="utf-8"))
        self.assertGreater(
            r60["60A_paint_stripped_ink_shape_mantel"]["Regime2_CrossQuire_Dialect_Scribe_Quire_Stratified"]["perm_p_one_sided_pos"],
            0.10,
        )
        self.assertGreater(
            r60["60B_physical_text_ink_weber_contrast_and_gutter_audit"]["vertical_bottom_minus_top_weber_pct"]["wilcoxon_p_two_sided"],
            0.10,
        )

        r61 = json.loads((ROOT / "results/exp61_pharma_labels_and_scans.json").read_text(encoding="utf-8"))
        self.assertGreater(r61["61A_pharma_label_to_prose_cooccurrence"]["same_vs_cross_folio_perm_p"], 0.10)
        self.assertGreater(r61["61C_lofo_cross_folio_lc_vs_lf_role_classifier"]["lofo_out_of_sample_auroc"], 0.60)
        self.assertLess(r61["61C_lofo_cross_folio_lc_vs_lf_role_classifier"]["perm_p_auroc"], 0.01)

        r62 = json.loads((ROOT / "results/exp62_formulaic_controls_and_quire_cv.json").read_text(encoding="utf-8"))
        c62 = r62["62A_historical_medieval_genre_and_abjad_controls_17gate"]
        self.assertLessEqual(c62["Control_Medieval_1Line_Latin_Pharmacopoeia"]["n_gates_passed_17"], 13)
        self.assertGreater(c62["Control_Medieval_1Line_Latin_Pharmacopoeia"]["metrics"]["C1_char_h2_bits"], 2.70)
        self.assertEqual(
            r62["62B_strict_leave_one_quire_out_group_cv"]["n_quires_improved_out_of_total"],
            r62["62B_strict_leave_one_quire_out_group_cv"]["n_quires_held_out"],
        )
        self.assertLess(r62["62B_strict_leave_one_quire_out_group_cv"]["quire_level_wilcoxon_p_M4_over_M0"], 1e-3)

        r63 = json.loads((ROOT / "results/exp63_gate18_and_split_codex_auroc.json").read_text(encoding="utf-8"))
        self.assertEqual(r63["63A_eighteen_gate_showdown"]["Voynich_MS408_Real"]["n_gates_passed_18"], 18)
        self.assertEqual(r63["63A_eighteen_gate_showdown"]["Voynich_MS408_Blind_HeldOut_EvenQuires"]["n_gates_passed_18"], 18)
        self.assertEqual(r63["63A_eighteen_gate_showdown"]["Gen_DeNovo_Gate18_15c_Workshop"]["n_gates_passed_18"], 18)
        self.assertEqual(
            r63["63A_eighteen_gate_showdown"]["Cipher_Gate18_Lossless_15c_Ledger"]["scorecard_18gate"]["n_gates_passed_18"],
            18,
        )
        self.assertEqual(
            r63["63A_eighteen_gate_showdown"]["Cipher_Gate18_Lossless_15c_Ledger"]["lossless_decodability_verification"]["keyed_exact_token_recovery_pct"],
            100.0,
        )

        r64 = json.loads((ROOT / "results/exp64_copying_error_forensics.json").read_text(encoding="utf-8"))
        self.assertGreater(r64["64A_vertical_eyeskip_homoeoteleuton"]["Voynich_MS408_Real"]["fisher_p_vertical_vs_distant"], 0.10)
        self.assertLess(r64["64B_dittography_and_doubt_forensics"]["dittography_adjacent_exact_repeats"]["fisher_p"], 0.02)

        r65 = json.loads((ROOT / "results/exp65_line_margin_sync.json").read_text(encoding="utf-8"))
        self.assertGreater(r65["65_sync_validation"]["validated_lines_spearman_r_charlen_vs_pxwidth"], 0.45)
        self.assertGreater(r65["65A_m_shortening_vs_physical_margin"]["wilcoxon_p_within_folio_slack"], 0.20)
        self.assertGreater(r65["65B_late_narrow_comma_vs_margin_squeeze"]["wilcoxon_p_within_folio_comma_tighter"], 0.15)

        r66 = json.loads((ROOT / "results/exp66_tiebreaker_and_latent_hmm.json").read_text(encoding="utf-8"))
        self.assertEqual(r66["66A_multiseed_stability_and_compactlen18_rematch"]["five_consecutive_independent_seeds_6601_6605"]["max_gates_passed_18"], 18)
        x66 = r66["66B_cross_section_tiebreaker_and_inverse_hmm"]["cross_section_nonadjacent_pair_transfer_blind"]
        self.assertGreater(x66["Voynich_MS408_Real"]["perm_p"], 0.05)
        self.assertLess(x66["Control_Global_CrossSection_Ledger"]["perm_p"], 0.01)

        r67 = json.loads((ROOT / "results/exp67_functional_root_roles.json").read_text(encoding="utf-8"))
        self.assertGreater(r67["67A_blind_odd_to_even_quire_functional_roles"]["blind_stem_position_spearman_r"], 0.55)
        self.assertGreater(r67["67B_four_transcriber_multi_alphabet_role_stability"]["mean_pairwise_folio_role_pearson_r"], 0.65)

        r68 = json.loads((ROOT / "results/exp68_dinov2_multimodal_audit.json").read_text(encoding="utf-8"))
        vw68 = r68["68A_dinov2_herbal_whole_and_part_crop_mantel"]["views"]
        self.assertGreater(vw68["whole_illustration"]["regime2_partial_controlling_textlen_and_illust_area"]["perm_p_one_sided_pos"], 0.10)
        self.assertLess(vw68["root_rhizome_crop"]["regime2_partial_controlling_textlen_and_illust_area"]["perm_p_one_sided_pos"], 0.01)
        self.assertGreater(
            r68["68B_dinov2_visual_twins_and_page_clustered_pharma"]["pharma_15_tiers_page_clustered_audit"]["dinov2_root_vs_leafy_lofo_auroc"],
            0.75,
        )

        r69 = json.loads((ROOT / "results/exp69_dinov2_grayscale_and_roles.json").read_text(encoding="utf-8"))
        self.assertLess(r69["69A_grayscale_hue_stripped_dinov2_mantel"]["root_gray_dinov2"]["layout_partial_cross_quire"]["perm_p_one_sided_pos"], 0.01)
        self.assertGreater(r69["69B_role_separated_multimodal_bridging"]["root_gray_vs_R3_R4_nominals"]["perm_p_one_sided_pos"], 0.15)

        r70 = json.loads((ROOT / "results/exp70_scribe_loso_and_role_anatomy.json").read_text(encoding="utf-8"))
        self.assertGreater(r70["70A_leave_one_scribe_out_role_transfer"]["mean_loso_spearman_r"], 0.45)
        self.assertGreater(r70["70B_zero_5slot_assumption_and_rare_stem_audit"]["unclustered_continuous_odd_to_even"]["spearman_r"], 0.70)

        r71 = json.loads((ROOT / "results/exp71_margin_double_dissociation.json").read_text(encoding="utf-8"))
        self.assertGreater(r71["71_validated_synced_pages_r_ge_040"]["doubt_axis"]["wilcoxon_p_within_folio_late_doubt_tighter"], 0.15)
        self.assertLess(r71["71C_terminal_mg_flourish_vs_margin_resolution"]["fisher_p_mg_vs_other_L1"], 0.005)

        r72 = json.loads((ROOT / "results/exp72_hmm_mdl_and_stability.json").read_text(encoding="utf-8"))
        self.assertIn("Voynich_MS408_Real", r72["72A_state_count_competition_and_mdl"])
        self.assertGreater(r72["72B_multiseed_hungarian_reproducibility_ms408"]["K_5"]["mean_hungarian_emission_cosine"], 0.50)

        r73 = json.loads((ROOT / "results/exp73_zeroshot_oov_slot_prediction.json").read_text(encoding="utf-8"))
        self.assertGreater(r73["Voynich_MS408_Peeled_Stems"]["oov_spearman_r"], 0.40)
        self.assertLess(r73["Voynich_MS408_Peeled_Stems"]["oov_perm_p_5000x"], 0.001)
        self.assertGreater(r73["Cipher_Gate18_Lossless_Ledger_Peeled"]["oov_perm_p_5000x"], 0.10)

        r74 = json.loads((ROOT / "results/exp74_dialect_section_ring_roles.json").read_text(encoding="utf-8"))
        self.assertGreater(r74["74A_cross_dialect_currier_ab_and_lag2_twins"]["pure_lag2_bijective_45pair_twins"]["position_spearman_r"], 0.70)
        self.assertGreater(r74["74B_leave_one_section_out_genre_invariance"]["mean_loseco_spearman_r"], 0.50)
        self.assertLess(r74["74C_circular_rings_without_page_margins"]["mw_p_ring_late_nominal_shift_gt_prose"], 1e-8)

        r75 = json.loads((ROOT / "results/exp75_stem_taxonomy_and_lexicon.json").read_text(encoding="utf-8"))
        self.assertLess(r75["75A_model_free_stem_vector_taxonomy"]["out_of_view_external_validation"]["withheld_label_L_share_kruskal_p"], 1e-4)
        lex_csv = ROOT / "data/ms408_stem_role_lexicon.csv"
        self.assertTrue(lex_csv.is_file())
        self.assertGreaterEqual(len(lex_csv.read_text(encoding="utf-8").splitlines()), 500)

        r76 = json.loads((ROOT / "results/exp76_medieval_and_identifiability_ceiling.json").read_text(encoding="utf-8"))
        self.assertGreater(r76["76B_blind_semantic_identifiability_ceiling"]["tier1_macro_5slot_role_recovery"]["mean_accuracy"], 0.60)
        self.assertLess(r76["76B_blind_semantic_identifiability_ceiling"]["tier3_exact_32species_plaintext_recovery_without_cribs"]["mean_accuracy"], 0.25)

        r77 = json.loads((ROOT / "results/exp77_singulion_bifolium_order_audit.json").read_text(encoding="utf-8"))
        self.assertEqual(r77["77A_codicological_singulion_bifolium_audit"]["single_scribe_bifolia_count"], 50)
        self.assertEqual(r77["77A_codicological_singulion_bifolium_audit"]["n_extant_multipage_bifolia"], 52)
        self.assertIn("Order5_LSA_Greedy_Singulions", r77["77A_codicological_singulion_bifolium_audit"]["scribe_switches_across_5_orderings"])
        self.assertGreater(r77["77B_exhaustive_lsa_singulion_reordering_and_winners_curse"]["Quire20_Starred_6Bifolia_720Perms"]["winners_curse_corrected_perm_p"], 0.20)
        self.assertGreater(r77["77C_conjoint_continuity_and_lobo_role_invariance"]["lobo_all_52_bifolia"]["mean_per_bifolium_stem_spearman_r"], 0.40)
        self.assertLess(r77["77C_conjoint_continuity_and_lobo_role_invariance"]["lobo_all_52_bifolia"]["quire_or_bifolium_signflip_perm_p_5000x"], 0.005)

        r78 = json.loads((ROOT / "results/exp78_segmentation_marginalization.json").read_text(encoding="utf-8"))
        self.assertGreater(r78["cross_regime_stability_span"]["zeroshot_oov_stem_r"]["min_across_all_5_regimes"], 0.45)
        self.assertLess(r78["cross_regime_stability_span"]["wrap_retention_ratio"]["max_across_all_5_regimes"], 0.10)

        r79 = json.loads((ROOT / "results/exp79_holdout_19gate_and_perplexity.json").read_text(encoding="utf-8"))
        sc79 = r79["79A_holdout_19gate_and_parameter_dof_audit"]["scorecards"]
        self.assertEqual(sc79["Voynich_MS408_EvenQuires_BlindTest"]["n_gates_passed_19"], 19)
        self.assertEqual(sc79["Cipher_Gate19_Productive_Slot_Ledger"]["n_gates_passed_19"], 19)
        self.assertEqual(r79["79A_holdout_19gate_and_parameter_dof_audit"]["cipher_gate19_decodability"]["keyed_exact_token_recovery_pct"], 100.0)
        self.assertGreater(r79["79B_gate_free_heldout_perplexity_and_mdl"]["Voynich_MS408_BlindEvenQuires"]["mdl_bic_net_bits_saved_LM2"], 1000.0)
        self.assertEqual(r79["79B_gate_free_heldout_perplexity_and_mdl"]["Voynich_MS408_BlindEvenQuires"]["n_quires_improved_LM2"], 8)

        r80 = json.loads((ROOT / "results/exp80_lexicon_stability_and_minimal_rules.json").read_text(encoding="utf-8"))
        self.assertGreaterEqual(r80["80A_lexicon_stability_polysemy_and_substitutability"]["n_gold_anchor_stems"], 80)
        self.assertGreater(r80["80B_minimal_oov_spelling_rules"]["raw_oov_words"]["integer_8rule_pct_of_full_ridge"], 80.0)
        lex_header = lex_csv.read_text(encoding="utf-8").splitlines()[0].split(",")
        self.assertEqual(len(lex_header), 20)

        r81 = json.loads((ROOT / "results/exp81_quire20_drift_decomposition.json").read_text(encoding="utf-8"))
        self.assertGreater(r81["81A_rare_stem_topic_drift"]["top_vs_bottom_half_720perm_spearman_r"], 0.65)
        self.assertGreater(r81["81B_scribe3_orthographic_habit_drift"]["top_vs_bottom_half_720perm_spearman_r"], 0.55)
        self.assertGreater(r81["81C_topic_vs_orthography_cross_view_alignment"]["landscape_720perm_spearman_r"], 0.40)

        r82 = json.loads((ROOT / "results/exp82_relational_and_one_root_challenge.json").read_text(encoding="utf-8"))
        self.assertLess(r82["82A_celsus_pharmacopoeia_procedural_graph_alignment"]["exact_120perm_p_blind_even"], 0.02)
        self.assertGreater(r82["82B_blind_loqo_botanical_part_to_stem_cluster"]["min_bh_fdr_q_across_9_clusters"], 0.10)
        self.assertLess(r82["82C_preregistered_one_root_and_top5_anchor_challenge"]["top5_pooled_blind_even_L_perm_p"], 0.01)
        self.assertGreater(r82["82C_preregistered_one_root_and_top5_anchor_challenge"]["candidates"][0]["blind_even_visual_one_sided_perm_p"], 0.05)

        r83 = json.loads((ROOT / "results/exp83_cross_corpus_pharmacopoeia_graphs.json").read_text(encoding="utf-8"))
        self.assertGreater(r83["corpora"]["Macer_Floridus_DeViribusHerbarum_11c"]["marginal_controlled_pmi_r"], 0.60)
        self.assertLess(r83["corpora"]["Vitruvius_DeArchitectura_LiberII_NegCtrl"]["marginal_controlled_pmi_r"], 0.10)
        self.assertLess(r83["group_comparison"]["mw_p_latin_pharma_pmi_gt_negctrl"], 0.05)

        r84 = json.loads((ROOT / "results/exp84_ary_discrimination_and_hypothesis_ledger.json").read_text(encoding="utf-8"))
        self.assertEqual(r84["84B_569stem_epistemic_hypothesis_ledger"]["n_stems_scored"], 569)
        hyp_csv = ROOT / "data/ms408_stem_hypothesis_ledger.csv"
        self.assertTrue(hyp_csv.is_file())
        hyp_lines = hyp_csv.read_text(encoding="utf-8").splitlines()
        self.assertEqual(len(hyp_lines), 570)
        self.assertEqual(len(hyp_lines[0].split(",")), 13)
        self.assertIn("verification_status_6state", hyp_lines[0])

        r85 = json.loads((ROOT / "results/exp85_scribe_drift_and_inverse_vision.json").read_text(encoding="utf-8"))
        self.assertGreater(r85["85A_cross_scribe_singulion_drift"]["Scribe2_Quire13_Balneological_5Sing"]["habit_top_vs_bot_spearman_r"], 0.65)
        self.assertGreater(r85["85A_cross_scribe_singulion_drift"]["Scribe1_HerbalA_EarlyQuires_6Sing"]["habit_top_vs_bot_spearman_r"], 0.60)
        self.assertEqual(r85["85B_inverse_visual_archetype_loqo"]["n_stems_surviving_stratified_bh_fdr_005"], 0)

        r86 = json.loads((ROOT / "results/exp86_dante_sparsity_substitutability_and_allomorphy.json").read_text(encoding="utf-8"))
        self.assertGreater(r86["86A_omp_oov_sparsity_vs_dante_verse"]["Voynich_MS408_Real"]["omp_curve"][0]["pct_of_full_ridge"], 75.0)
        self.assertLess(r86["86A_omp_oov_sparsity_vs_dante_verse"]["Dante_Inferno_Authentic_Verse"]["omp_curve"][0]["pct_of_full_ridge"], 15.0)
        self.assertLess(r86["86B_same_slot_bilateral_substitutability"]["mw_p_same_coda_lt_diff_coda"], 1e-6)

        r87 = json.loads((ROOT / "results/exp87_blind_folio_content_prediction.json").read_text(encoding="utf-8"))
        self.assertLess(r87["T1_functional_5role_mix"]["wilcoxon_p_m2_vs_m0"], 1e-4)
        self.assertGreater(r87["T4_rare_medium_content_stems_250d"]["wilcoxon_p_visual_scan_gain"], 0.20)

        r88 = json.loads((ROOT / "results/exp88_decipherability_information_budget.json").read_text(encoding="utf-8"))
        self.assertGreater(r88["budgets"]["Voynich_MS408_K9Clusters"]["mi_substem_spelling_bits"], r88["budgets"]["Voynich_MS408_K9Clusters"]["mi_affix_frame_bits"])
        self.assertGreater(r88["budgets"]["Gate19_Ledger_300ExactConcepts_GroundTruth"]["unrecovered_residual_bits"], 1.0)

        r89 = json.loads((ROOT / "results/exp89_synonymy_vs_polysemy_strata.json").read_text(encoding="utf-8"))
        self.assertGreater(r89["89A_cross_dialect_allomorph_twins"]["mw_p_near_gt_far"], 0.20)
        self.assertLess(r89["89C_within_scribe_vs_pooled_twins"]["SingleHand_Scribe1_HerbalA"]["pct_high_synonym_twins_cos_ge_075"], 20.0)

        r90 = json.loads((ROOT / "results/exp90_semantic_generative_comparison.json").read_text(encoding="utf-8"))
        self.assertEqual(r90["even_quire_comparisons"]["M3_vs_M1_quires_won"], 8)
        self.assertEqual(r90["even_quire_comparisons"]["M3_vs_M2_quires_won"], 8)
        self.assertLess(r90["even_quire_comparisons"]["M3_vs_M1_wilcoxon_p"], 0.01)

        r91 = json.loads((ROOT / "results/exp91_macer_frozen_and_line_controls.json").read_text(encoding="utf-8"))
        c91_mac = r91["91A_three_regime_bijection_and_chapter_bootstrap"]["corpora"]["Macer_Floridus_DeViribusHerbarum_11c"]
        self.assertGreater(c91_mac["tier1_hard_frozen_exp82_pmi_r"], 0.65)
        self.assertGreater(c91_mac["tier2_loco_blind_even_pmi_r"], 0.50)

        r92 = json.loads((ROOT / "results/exp92_label_prose_system_and_ary_aly.json").read_text(encoding="utf-8"))
        self.assertLess(r92["92B_ary_vs_aly_grammatical_separation"]["fisher_p_line_final_ary_vs_aly"], 1e-4)

        r93 = json.loads((ROOT / "results/exp93_scribe1_chronology_and_visual_twins.json").read_text(encoding="utf-8"))
        self.assertGreater(r93["93A_scribe1_21singulion_spectral_seriation"]["top_vs_bottom_perm_p_5000x"], 0.20)

        r94 = json.loads((ROOT / "results/exp94_interior_omp_and_contrastive_pairs.json").read_text(encoding="utf-8"))
        self.assertLess(r94["94A_pure_interior_m_free_omp_sparsity"]["Voynich_MS408_PureInterior_NoMG"]["full_ridge_perm_p_5000x"], 0.025)
        self.assertLess(r94["94B_substem_domain_vs_slot_and_contrastive_pairs"]["oov_substem_to_section_p"], 0.02)

        r95 = json.loads((ROOT / "results/exp95_stem_network_and_continuum_audit.json").read_text(encoding="utf-8"))
        self.assertLess(r95["95A_scribe_controlled_569stem_network"]["blind_even_modularity_perm_p"], 0.01)
        self.assertEqual(r95["95B_continuum_vs_cluster_and_oos_coverage"]["tibshirani_1se_optimal_k"], 1)

        r96 = json.loads((ROOT / "results/exp96_zodiac_anchors_and_ary_5hypotheses.json").read_text(encoding="utf-8"))
        self.assertGreater(r96["96B_astro_5hypothesis_test_ary_aly"]["ary"]["multi_token_mean_rel_pos"], 0.85)

        r97 = json.loads((ROOT / "results/exp97_subclause_viterbi_and_word_order.json").read_text(encoding="utf-8"))
        self.assertGreater(r97["97B_cross_corpus_procedural_sequence_comparison"]["Voynich_MS408_BlindEvenQuires_Viterbi"]["monotone_non_decreasing_pct"], 65.0)

        r98 = json.loads((ROOT / "results/exp98_vault_holdout_and_4model_synthesis.json").read_text(encoding="utf-8"))
        self.assertGreaterEqual(r98["98A_clustered_inference_and_M1000_rdof_audit"]["n_surviving_M1000_bonferroni_005"], 6)

        r99 = json.loads((ROOT / "results/exp99_human_rule_card_challenge.json").read_text(encoding="utf-8"))
        self.assertEqual(r99["printable_1page_rule_card"]["total_memorizable_items"], 31)
        self.assertGreater(r99["blind_even_quire_benchmark"]["Task3_DiagramLabel_vs_ParaHeader_AUROC"]["human_31item_card_auroc"], 0.85)

        r100 = json.loads((ROOT / "results/exp100_exemplar_folio_structural_reading.json").read_text(encoding="utf-8"))
        s6 = r100["100A_six_state_569stem_ledger_summary"]["status_6state_counts"]
        self.assertEqual(sum(s6.values()), 569)
        self.assertEqual(set(s6.keys()), {"REPLICATED", "SUPPORTED", "CANDIDATE", "UNTESTED", "CONTRADICTED", "REJECTED"})
        for fol_k in ("f2r", "f72v3", "f103r"):
            self.assertEqual(r100["100B_out_of_quire_exemplar_folio_structural_readings"][fol_k]["plaintext_words_claimed"], 0)

        r101 = json.loads((ROOT / "results/exp101_ary_aly_blind_terminator_challenge.json").read_text(encoding="utf-8"))
        self.assertLess(r101["101A_blind_even_quire_ary_vs_aly_prediction"]["even_prose_eos_fisher_p"], 0.02)

        r102 = json.loads((ROOT / "results/exp102_substem_2d_axes_and_differential_semantics.json").read_text(encoding="utf-8"))
        self.assertLess(abs(r102["102A_orthogonal_2d_substem_decomposition"]["orthogonality_dot_cosine"]), 1e-10)
        self.assertGreater(
            r102["102A_orthogonal_2d_substem_decomposition"]["intrastem_zone_energy_localization"]["CODA"]["coda_vs_core_tilt"],
            10.0,
        )

        r103 = json.loads((ROOT / "results/exp103_local_diagram_topology.json").read_text(encoding="utf-8"))
        self.assertGreater(r103["103A_pharma_local_horizontal_band_correspondence"]["intrapage_band_specificity_perm_p"], 0.10)

        r104 = json.loads((ROOT / "results/exp104_internal_rosetta_plant_twins.json").read_text(encoding="utf-8"))
        self.assertGreater(r104["104A_petersen_stolfi_botanical_twins_rosetta_test"]["perm_p_rare_jaccard_5000x"], 0.05)
        self.assertGreater(r104["104B_circular_diagram_clock_cardinal_alignment"]["deconfounded_nonstart_rotation_perm_p_2000x"], 0.10)

        r105 = json.loads((ROOT / "results/exp105_process_forensics_and_slips.json").read_text(encoding="utf-8"))
        self.assertLess(r105["105A_surprisal_vs_palaeographic_hesitation"]["mw_p_clean_predecessor_before_alter"], 0.02)
        self.assertLess(r105["105B_scribe_d1_near_duplicate_forensics"]["blind_even_quire_d1_binom_p"], 1e-15)

        r106 = json.loads((ROOT / "results/exp106_cipher_family_fingerprinting.json").read_text(encoding="utf-8"))
        fp106 = r106["cipher_family_fingerprints"]
        self.assertLess(fp106["F5_Position_Indexed_Hybrid_Ledger"]["std_8d_dist"], fp106["F2_Verbose_Homophonic"]["std_8d_dist"])

        r107 = json.loads((ROOT / "results/exp107_crib_propagation_and_botanical_ids.json").read_text(encoding="utf-8"))
        c_ms = r107["107A_anchor_count_phase_transition_curves"]["Voynich_MS408_OddEven_PeeledStems"]["curve"]
        self.assertGreater(c_ms["k=40"]["top5_candidate_recall_pct"], c_ms["k=0"]["top5_candidate_recall_pct"])
        self.assertGreater(r107["107B_published_botanical_id_propagation_test"]["mantel_perm_p_5000x"], 0.20)

        r108 = json.loads((ROOT / "results/exp108_reading_order_and_brier_tournament.json").read_text(encoding="utf-8"))
        sp108 = r108["108B_four_specialist_proper_scoring_tournament"]["specialist_scores"]
        self.assertLess(
            sp108["Specialist_A_Procedural_SubStem_Linguist"]["brier_multiclass"],
            sp108["Specialist_B_Homophonic_Surface_Cipher"]["brier_multiclass"],
        )
        self.assertIn("exact_normalized_no_cache_bpc", r108["108A_reading_order_and_record_hierarchy"])

        r109 = json.loads((ROOT / "results/exp109_mdl_primitive_alphabet_and_neural_lm.json").read_text(encoding="utf-8"))
        self.assertLess(
            r109["109A_colab_gpu_transformer_bpe_sweep"]["ms408_raw_eva_tr_bpc"],
            r109["109A_colab_gpu_transformer_bpe_sweep"]["macer_best_bpe110_tr_bpc"],
        )
        self.assertGreater(r109["109B_primitive_glyph_bpe35_structural_invariance"]["primitive_oov_ridge_r"], 0.45)

        r110 = json.loads((ROOT / "results/exp110_ink_dip_and_surprisal_sync.json").read_text(encoding="utf-8"))
        self.assertGreater(r110["110A_validated_sync_pages_ink_dip_audit"]["fisher_p_dip_at_subclause_reset"], 0.10)

        r111 = json.loads((ROOT / "results/exp111_blind_organ_counts_and_layout.json").read_text(encoding="utf-8"))
        self.assertEqual(r111["111A_blind_herbal_organ_counts"]["n_surviving_bh_fdr_005"], 0)

        r112 = json.loads((ROOT / "results/exp112_number_anchors_zodiac_slots.json").read_text(encoding="utf-8"))
        self.assertGreater(r112["112A_zodiac_30day_nymph_slot_alignment"]["circular_shift_perm_p_3000x"], 0.10)

        r113 = json.loads((ROOT / "results/exp113_end_to_end_encrypted_macer.json").read_text(encoding="utf-8"))
        p113 = r113["end_to_end_known_ground_truth_patients"]
        self.assertGreater(
            p113["Patient2_SlotIndexed_Bijective_Macer"]["tier2_oov_char_to_slot_r"],
            p113["Patient3_Nomenclator_Codebook_Macer"]["tier2_oov_char_to_slot_r"] + 0.5,
        )

        r114 = json.loads((ROOT / "results/exp114_vorlage_periodicity_and_scribe_maps.json").read_text(encoding="utf-8"))
        self.assertLess(
            r114["114B_cross_scribe_key_conversion_audit"]["Scribe1_vs_Scribe2"]["share_explained_by_1char_key_substitution"],
            0.05,
        )

        r115 = json.loads((ROOT / "results/exp115_transformer_vs_m3_residual.json").read_text(encoding="utf-8"))
        self.assertGreater(r115["115A_transformer_vs_m3_residual_anatomy"]["token_surprisal_spearman_r"], 0.70)
        self.assertLess(r115["115A_transformer_vs_m3_residual_anatomy"]["mw_p_transformer_cache_advantage"], 1e-6)

        r116 = json.loads((ROOT / "results/exp116_within_subclause_arrow.json").read_text(encoding="utf-8"))
        self.assertGreater(r116["116A_within_subclause_renyi2_arrow"]["MS408_BlindEven_IntraSubclause"]["z_score_vs_reversal_null"], 5.0)
        self.assertLess(r116["116A_within_subclause_renyi2_arrow"]["MS408_BlindEven_CrossSubclauseBoundary"]["arrow_fwd_minus_rev_bits"], 0.0)

        r117 = json.loads((ROOT / "results/exp117_historical_record_formats_and_asemic.json").read_text(encoding="utf-8"))
        fm117 = r117["format_comparison_matrix"]
        self.assertLess(fm117["Voynich_MS408_BlindEven"]["gpu_tr_intact_bpc"], fm117["Constructed_Asemic_Phonotactic_Book"]["gpu_tr_intact_bpc"])

        r118 = json.loads((ROOT / "results/exp118_crib_screening_calibration.json").read_text(encoding="utf-8"))
        self.assertGreaterEqual(r118["calibration_by_crib_count"]["k=20"]["auroc_true_vs_bogus_ms408"], 0.95)
        self.assertTrue((ROOT / "voynich_crib_test.py").is_file())

        r119 = json.loads((ROOT / "results/exp119_m3_cache_closure_and_sae.json").read_text(encoding="utf-8"))
        self.assertGreater(r119["119B_colab_gpu_sae_mechanistic_audit"]["sae_reconstruction_r2"], 0.95)

        r120 = json.loads((ROOT / "results/exp120_cache_masked_generalization.json").read_text(encoding="utf-8"))
        self.assertGreater(r120["120C_cache_masked_oov_ridge"]["oov_ridge_spearman_r"], 0.45)

        r121 = json.loads((ROOT / "results/exp121_subclause_syntactic_archetypes.json").read_text(encoding="utf-8"))
        self.assertGreater(r121["121B_line_interior_clause_final_terminators"]["non_circular_post_m_reset_mw_p"], 0.10)

        r122 = json.loads((ROOT / "results/exp122_published_glossary_screening.json").read_text(encoding="utf-8"))
        self.assertTrue(r122["screened_glossary_proposals"]["PositiveControl_25_True_Macer_Cribs"]["verdict"].startswith("PASS"))
        self.assertTrue(r122["screened_glossary_proposals"]["ProposalA_LatinRomance_FunctionAndHerbal_Glosses"]["verdict"].startswith("REJECT"))

        r123 = json.loads((ROOT / "results/exp123_sae_causal_steering_and_ablation.json").read_text(encoding="utf-8"))
        self.assertGreater(
            r123["123A_causal_sae_ablation"]["ablate_rel_pos"]["delta_bpc_vs_sae_passthrough"],
            r123["123A_causal_sae_ablation"]["ablate_random_12_ctrl"]["delta_bpc_vs_sae_passthrough"] * 10.0,
        )

        r124 = json.loads((ROOT / "results/exp124_dinov2_handwriting_manifold.json").read_text(encoding="utf-8"))
        self.assertLess(r124["124A_zero_text_loqo_5scribe_classification"]["quire_perm_p_3000x"], 0.01)
        self.assertLess(r124["124B_handwriting_vs_lexical_mantel"]["all_prose_mantel_p_2000x"], 0.01)

        r125 = json.loads((ROOT / "results/exp125_global_first_occurrence_oov.json").read_text(encoding="utf-8"))
        self.assertGreater(r125["strict_global_first_occurrence_peeled_oov"]["global_first_occ_spearman_r"], 0.30)

        r126 = json.loads((ROOT / "results/exp126_lexical_cache_spatial_decay.json").read_text(encoding="utf-8"))
        self.assertLess(r126["126A_within_folio_line_lag_decay"]["decay_spearman_r"], -0.80)

        r127 = json.loads((ROOT / "results/exp127_counterfactual_mutation_and_masking.json").read_text(encoding="utf-8"))
        self.assertLess(r127["127A_counterfactual_oov_mutation"]["wilcoxon_p_coda_gt_core_on_slot"], 1e-10)

        r128 = json.loads((ROOT / "results/exp128_crib_stress_and_top10_forecast.json").read_text(encoding="utf-8"))
        self.assertTrue(r128["128A_crib_cli_stress_calibration"]["4_CrossAuthor_Pliny_vs_Macer"]["verdict"].startswith("PASS"))
        self.assertTrue(r128["128A_crib_cli_stress_calibration"]["3_WordOrder_Reversed_Macer"]["verdict"].startswith("REJECT"))

        r129 = json.loads((ROOT / "results/exp129_zero_eva_dinov2_visual_glyphs.json").read_text(encoding="utf-8"))
        self.assertLess(r129["129A_zero_eva_dinov2_visual_glyphs"]["quantization"]["K=40"]["wrap_retention_pct"], 10.0)
        self.assertGreater(r129["129B_pure_textband_only_loqo_5scribe"]["quire_perm_p_3000x"], 0.10)

        r130 = json.loads((ROOT / "results/exp130_full_page_deep_transformer_horizon.json").read_text(encoding="utf-8"))
        self.assertLess(r130["models"]["ctx_64"]["blind_even_intact_bpc"], 2.05)

        r131 = json.loads((ROOT / "results/exp131_currier_ab_twin_causal_steering.json").read_text(encoding="utf-8"))
        self.assertGreater(r131["131_word_level_currier_ab_twin_steering"]["alpha_0_base"]["twin_minus_nontwin"], 0.50)

        r132 = json.loads((ROOT / "results/exp132_unsupervised_dinov2_botanical_twins.json").read_text(encoding="utf-8"))
        self.assertGreater(r132["132_unsupervised_dinov2_botanical_twins"]["foliage_texterased_gray"]["perm_p_5000x"], 0.05)

        r133 = json.loads((ROOT / "results/exp133_residual_semantic_space_and_cka_geometry.json").read_text(encoding="utf-8"))
        self.assertGreater(r133["133A_position_dialect_controlled_residual_semantic_persistence"]["odd_to_even_residual_spearman_r"], 0.25)

        r134 = json.loads((ROOT / "results/exp134_constrained_em_decipherment_and_prereg_semantic.json").read_text(encoding="utf-8"))
        self.assertTrue(r134["134A_constrained_em_decipherment_attempt"]["PosCtrl_Encrypted_Macer_k30"]["verdict"].startswith("PASS"))
        self.assertGreater(r134["134A_constrained_em_decipherment_attempt"]["Real_MS408_BlindEven_vs_Macer_k30"]["relational_perm_p"], 0.05)

        self.assertTrue((ROOT / "docs/index.html").is_file())
        self.assertIn("<option>R3_LATE</option>", (ROOT / "docs/index.html").read_text(encoding="utf-8"))
        self.assertTrue((ROOT / "paper/main.tex").is_file())
        self.assertTrue((ROOT / "paper/numbers.tex").is_file())
        self.assertTrue((ROOT / "paper/references.bib").is_file())

        r135 = json.loads((ROOT / "results/exp135_binarized_zero_eva_visual_grammar.json").read_text(encoding="utf-8"))
        self.assertLess(r135["135_binarized_zero_eva_visual_grammar"]["within_line_perm_p"], 0.01)
        self.assertGreater(r135["135_binarized_zero_eva_visual_grammar"]["line_wrap_perm_p"], 0.05)

        r137 = json.loads((ROOT / "results/exp137_rope_single_model_window_scaling.json").read_text(encoding="utf-8"))
        self.assertLess(r137["window_bpc"]["W=64"], r137["window_bpc"]["W=16"])
        self.assertLess(r137["window_bpc"]["W=512"], r137["window_bpc"]["W=64"])

        r138 = json.loads((ROOT / "results/exp138_pigment_palette_and_soft_em_audit.json").read_text(encoding="utf-8"))
        self.assertEqual(r138["138A_scribe1_herbal_pigment_palette_audit"]["n_top50_stems_surviving_bh_fdr_005"], 0)
        self.assertGreater(r138["138B_many_to_many_soft_sinkhorn_em"]["PosCtrl_Encrypted_Macer"]["top3_recall_pct"], 45.0)

        r139 = json.loads((ROOT / "results/exp139_strictly_inductive_zero_eva.json").read_text(encoding="utf-8"))
        self.assertLess(r139["139_strictly_inductive_zero_eva"]["inductive_quantization"]["K=40"]["even_inline_perm_p"], 0.01)

        r142 = json.loads((ROOT / "results/exp142_multicipher_blind_soft_em_and_anchor_diversity.json").read_text(encoding="utf-8"))
        self.assertGreater(
            r142["142A_strictly_heldout_multicipher_soft_em"]["bijective"]["heldout_top3_pct"],
            r142["142A_strictly_heldout_multicipher_soft_em"]["random_null"]["heldout_top3_pct"] + 10.0,
        )

        r143 = json.loads((ROOT / "results/exp143_final_graduation_generator_and_adversarial_critic.json").read_text(encoding="utf-8"))
        self.assertLess(
            r143["adversarial_critic_5fold_auroc"]["Final_Graduation_SubClause_Cache13"]["auroc"],
            r143["adversarial_critic_5fold_auroc"]["Memoryless_Unigram_Baseline"]["auroc"],
        )
        r144 = json.loads((ROOT / "results/exp144_folio_hapax_anatomy_and_graduation_reexam.json").read_text(encoding="utf-8"))
        self.assertLess(r144["144A_folio_hapax_taxonomy_and_blind_predictability"]["section_partial_p"], 0.05)

        r146 = json.loads((ROOT / "results/exp146_slot_orthogonalized_pure_topics_and_external_alignment.json").read_text(encoding="utf-8"))
        self.assertLess(abs(r146["axis1_slot_pos_r"]), 0.10)
        self.assertGreater(r146["axis1_even_energy_z"], 10.0)

        r147 = json.loads((ROOT / "results/exp147_authentic_natural_language_typology_and_agglutination.json").read_text(encoding="utf-8"))
        self.assertLess(
            r147["147A_authentic_9corpus_typology_and_grammar"]["MS408_Voynich"]["effective_rank"],
            r147["147A_authentic_9corpus_typology_and_grammar"]["Turkish_Agglutinative_Real"]["effective_rank"] - 8.0,
        )
        r150 = json.loads((ROOT / "results/exp150_shorthand_notation_typology_and_currier_a_topics.json").read_text(encoding="utf-8"))
        self.assertGreater(r150["150B_currier_a_pure_topic_axes"]["currierA_pure_axis_1"]["even_energy_z"], 10.0)

        r155 = json.loads((ROOT / "results/exp155_phase7_capstone_registry.json").read_text(encoding="utf-8"))
        self.assertGreaterEqual(r155["total_phase7_gpu_runs"], 200)

        r156 = json.loads((ROOT / "results/exp156_causal_hierarchical_vae_and_padding_fix.json").read_text(encoding="utf-8"))
        self.assertGreater(r156["noncausal_hier_vae_padding_free_elbo_bpc"], 1.85)

        r157 = json.loads((ROOT / "results/exp157_authentic_real_notation_typology.json").read_text(encoding="utf-8"))
        self.assertEqual(r157["closest_real_system_overall"], "Real_Nottingham_ABC_Music")

        r159 = json.loads((ROOT / "results/exp159_stratified_clip_and_diagram_topology.json").read_text(encoding="utf-8"))
        self.assertGreater(r159["scribe1_gray_clip_perm_p"], 0.05)
        r161 = json.loads((ROOT / "results/exp161_formal_grammar_nesting_and_temp1_domino.json").read_text(encoding="utf-8"))
        self.assertLess(
            r161["161B_temp1_vs_temp09_domino_audit"]["T1.00_lam0.00"]["cross_word_domino_kl_bits"],
            r161["161B_temp1_vs_temp09_domino_audit"]["T0.90_lam0.20"]["cross_word_domino_kl_bits"],
        )
        self.assertGreater(r161["161B_temp1_vs_temp09_domino_audit"]["T1.00_lam0.00"]["cnn_5fold_auroc"], 0.95)
        r162 = json.loads((ROOT / "results/exp162_unified_medieval_nonprose_typology.json").read_text(encoding="utf-8"))
        self.assertEqual(r162["closest_unified_system"], "Deterministic_Alfonsine_Style_Ephemeris_Probe")
        self.assertEqual(r162["closest_100pct_real_corpus"], "Real_Nottingham_ABC_Music_128")
        self.assertLess(r162["closest_unified_dist_4d"], 2.0)
        r163 = json.loads((ROOT / "results/exp163_quire20_msa_boilerplate_vs_slots.json").read_text(encoding="utf-8"))
        self.assertGreater(r163["line_level_msa_contrast"]["z_over_within_line_shuffle"], 2.5)
        self.assertTrue((ROOT / "data/ms408_quire20_msa_templates.csv").is_file())
        r164 = json.loads((ROOT / "results/exp164_domino_mismatch_pairs_and_scaling.json").read_text(encoding="utf-8"))
        self.assertLess(r164["l4_1200_cnn_auroc"], r164["l4_300_cnn_auroc"] - 0.10)
        r165 = json.loads((ROOT / "results/exp165_zodiac_rosettes_and_4transcriber_ensemble.json").read_text(encoding="utf-8"))
        self.assertGreater(r165["zodiac_ring_vs_label_lofo_auroc"], 0.65)
        self.assertGreater(r165["ensemble_slot_r_mean"], 0.50)
        r166 = json.loads((ROOT / "results/exp166_torus_manifold_physical_table.json").read_text(encoding="utf-8"))
        self.assertEqual(r166["lowest_t2_stress_corpus"], "MS408_Voynich")
        r167 = json.loads((ROOT / "results/exp167_tda_persistent_homology.json").read_text(encoding="utf-8"))
        self.assertGreater(r167["abc_h1_to_h0_ratio"], r167["ms408_h1_to_h0_ratio"])
        r168 = json.loads((ROOT / "results/exp168_physical_ink_seams_vs_lexical_seams.json").read_text(encoding="utf-8"))
        self.assertGreater(r168["within_stratum_ink_vs_vocab_p"], 0.05)
        r169 = json.loads((ROOT / "results/exp169_minimal_discrete_pfst_discovery.json").read_text(encoding="utf-8"))
        self.assertLess(r169["s16_even_bpc"], 2.0)
        r170 = json.loads((ROOT / "results/exp170_rosettes_topological_archaeology.json").read_text(encoding="utf-8"))
        self.assertLess(r170["rosettes_centralization_vs_er_p"], 0.01)
        r171 = json.loads((ROOT / "results/exp171_torus_coordinate_grid_and_axes.json").read_text(encoding="utf-8"))
        self.assertLess(r171["ms408_grid_perm_p"], 0.01)
        r172 = json.loads((ROOT / "results/exp172_nonequilibrium_probability_current.json").read_text(encoding="utf-8"))
        self.assertGreater(r172["ms408_n_positive_3cycles"], 50)
        r173 = json.loads((ROOT / "results/exp173_modulation_spectrum_and_hurst.json").read_text(encoding="utf-8"))
        self.assertGreater(r173["ms408_hurst_word_len"], 0.55)
        r174 = json.loads((ROOT / "results/exp174_rosettes_fold_state_archaeology.json").read_text(encoding="utf-8"))
        self.assertLess(r174["p_4panel_2x2_gt_null"], 0.05)
        r175 = json.loads((ROOT / "results/exp175_phylogenetic_splits_network_reticulation.json").read_text(encoding="utf-8"))
        self.assertTrue(r175["ms408_more_tree_like_than_macer"])
        r176 = json.loads((ROOT / "results/exp176_error_correcting_code_audit.json").read_text(encoding="utf-8"))
        self.assertGreater(r176["ms408_blind_sub_correct_pct"], 40.0)
        self.assertGreater(r176["ms408_blind_sub_correct_pct"], 5.0 * r176["macer_blind_sub_correct_pct"])
        r177 = json.loads((ROOT / "results/exp177_conservation_laws_and_ledger_balance.json").read_text(encoding="utf-8"))
        self.assertGreater(r177["facing_opening_min_conservation_p"], 0.10)
        r178 = json.loads((ROOT / "results/exp178_manuscript_genesis_4workshops.json").read_text(encoding="utf-8"))
        self.assertEqual(r178["winning_workshop_locked_test"], "WorkshopC_Evolved_Structured_Notation_Scribe")
        r179 = json.loads((ROOT / "results/exp179_ecc_audit_and_self_repair.json").read_text(encoding="utf-8"))
        self.assertGreater(r179["179A_excess_over_slot_null_pp"], 10.0)
        self.assertLess(r179["headline_metrics"]["inter_transcriber_zl_vs_it_binom_p"], 0.01)
        r180 = json.loads((ROOT / "results/exp180_five_workshop_showdown.json").read_text(encoding="utf-8"))
        self.assertEqual(r180["winner_locked_test"], "WorkshopC_Evolved_Structured_Notation")
        r181 = json.loads((ROOT / "results/exp181_parchment_provenance_archaeology.json").read_text(encoding="utf-8"))
        self.assertLess(r181["headline_metrics"]["recto_verso_perm_p"], 0.01)
        self.assertLess(r181["headline_metrics"]["conjoint_bifolio_within_quire_perm_p"], 0.05)
        r182 = json.loads((ROOT / "results/exp182_external_research_integration_audit.json").read_text(encoding="utf-8"))
        self.assertGreater(r182["headline_metrics"]["timm_official_wrap_retention_pct"], 100.0)
        r183 = json.loads((ROOT / "results/exp183_parchment_block_audit_and_skin_order.json").read_text(encoding="utf-8"))
        self.assertLess(r183["headline_metrics"]["conjoint_leaf_block_p"], 0.01)
        r184 = json.loads((ROOT / "results/exp184_codex_event_stratigraphy.json").read_text(encoding="utf-8"))
        self.assertLess(r184["headline_metrics"]["mirror_offset_block_p"], 0.01)
        self.assertTrue((ROOT / "EXTERNAL_ARENA.md").is_file())
        r185 = json.loads((ROOT / "results/exp185_external_generator_arena.json").read_text(encoding="utf-8"))
        self.assertEqual(r185["headline_metrics"]["workshopC_axes_passed"], 6)
        r186 = json.loads((ROOT / "results/exp186_ghost_codex_contact_network.json").read_text(encoding="utf-8"))
        self.assertGreater(r186["headline_metrics"]["global_block_z"], 4.0)
        r187 = json.loads((ROOT / "results/exp187_physics_text_boundary_alignment.json").read_text(encoding="utf-8"))
        self.assertLess(r187["headline_metrics"]["all_parch_vs_lex_perm_p"], 0.05)
        r188 = json.loads((ROOT / "results/exp188_ghost_line_breaks_vorlage_scan.json").read_text(encoding="utf-8"))
        self.assertGreater(r188["headline_metrics"]["ms408_interior_m_period_p"], 0.10)
        r189 = json.loads((ROOT / "results/exp189_semantic_prior_slot_decoder.json").read_text(encoding="utf-8"))
        self.assertGreater(r189["headline_metrics"]["posctrl_latin_exact_hits"], 0)
        r190 = json.loads((ROOT / "results/exp190_chromatic_ghost_contacts.json").read_text(encoding="utf-8"))
        self.assertLess(r190["headline_metrics"]["red_offset_block_p"], 0.01)
        r191 = json.loads((ROOT / "results/exp191_highpass_rebinding_forensics.json").read_text(encoding="utf-8"))
        self.assertGreater(r191["headline_metrics"]["f58v_f65r_hp_red_pct"], 90.0)
        r192 = json.loads((ROOT / "results/exp192_degree_preserving_pmi_showdown.json").read_text(encoding="utf-8"))
        self.assertLess(r192["headline_metrics"]["posctrl_latin_deg_pres_p"], 0.05)
        r193 = json.loads((ROOT / "results/exp193_timm_plus_reset_adversarial_duel.json").read_text(encoding="utf-8"))
        self.assertGreater(r193["headline_metrics"]["ms408_cross_line_d1_ratio"], r193["headline_metrics"]["timm_reset_cross_line_d1_ratio"] + 0.25)
        r194 = json.loads((ROOT / "results/exp194_adversarial_forgery_audit.json").read_text(encoding="utf-8"))
        self.assertGreater(r194["headline_metrics"]["cnn_critic_auroc"], 0.70)
        self.assertGreater(r194["headline_metrics"]["real_cross_line_d1_ratio"], r194["headline_metrics"]["forged_cross_line_d1_ratio"] + 0.25)
        r195 = json.loads((ROOT / "results/exp195_full_highpass_ghost_scan.json").read_text(encoding="utf-8"))
        self.assertLess(r195["headline_metrics"]["hp_dark_global_p"], 0.01)
        r196 = json.loads((ROOT / "results/exp196_cross_corpus_3way_paradox.json").read_text(encoding="utf-8"))
        self.assertEqual(r196["headline_metrics"]["ms408_gates_passed"], 3)
        self.assertEqual(r196["headline_metrics"]["n_other_corpora_passing_all_3"], 0)
        r197 = json.loads((ROOT / "results/exp197_paradox_anatomy_and_3of3_solver.json").read_text(encoding="utf-8"))
        self.assertEqual(r197["headline_metrics"]["encoder_paradox_gates_of_3"], 3)
        r198 = json.loads((ROOT / "results/exp198_sinkhorn_mnn_ghost_contacts.json").read_text(encoding="utf-8"))
        self.assertEqual(r198["headline_metrics"]["f108v_in_top10_after_sinkhorn"], 0)
        r199 = json.loads((ROOT / "results/exp199_decipherment_paradigm_and_scribe_invariance.json").read_text(encoding="utf-8"))
        self.assertEqual(r199["headline_metrics"]["n_scribe_dialect_subsets_passing_3of3"], 5)
        r200 = json.loads((ROOT / "results/exp200_peeled_core_multilingual_decipherment.json").read_text(encoding="utf-8"))
        self.assertGreater(r200["headline_metrics"]["ms408_best_peeled_rel_z"], 3.0)
        r201 = json.loads((ROOT / "results/exp201_zodiac_month_crib_phonetic_attack.json").read_text(encoding="utf-8"))
        self.assertLess(r201["headline_metrics"]["posctrl_perm_p"], 0.01)
        r202 = json.loads((ROOT / "results/exp202_hps_triad_ingredient_dossier.json").read_text(encoding="utf-8"))
        self.assertGreater(r202["headline_metrics"]["blind_hps_odd_even_spearman_r"], 0.5)
        self.assertEqual(r202["headline_metrics"]["top25_odd_even_replicated_count"], 25)
        r203 = json.loads((ROOT / "results/exp203_zodiac_latin_month_deep_audit.json").read_text(encoding="utf-8"))
        self.assertGreater(r203["headline_metrics"]["posctrl_lofo_acc"], 0.85)
        r204 = json.loads((ROOT / "results/exp204_multicue_anchored_decipherment_solver.json").read_text(encoding="utf-8"))
        self.assertGreater(r204["headline_metrics"]["posctrl_top5_pct"], 10.0)
        self.assertLess(r204["headline_metrics"]["ms408_macer_consistency_p"], 0.01)
        r205 = json.loads((ROOT / "results/exp205_hps_top25_visual_botanical_alignment.json").read_text(encoding="utf-8"))
        self.assertEqual(r205["headline_metrics"]["n_surviving_bh_fdr_005"], 0)
        r206 = json.loads((ROOT / "results/exp206_syllabic_ligature_decipherment_probe.json").read_text(encoding="utf-8"))
        self.assertGreater(r206["headline_metrics"]["ms408_blocks_per_word"], 2.0)
        r207 = json.loads((ROOT / "results/exp207_galenic_humoral_antipmi_grid.json").read_text(encoding="utf-8"))
        self.assertGreater(r207["headline_metrics"]["ms408_anti_cooc_z"], 3.0)
        self.assertGreater(r207["headline_metrics"]["ms408_odd_even_phi_r"], 0.2)
        r208 = json.loads((ROOT / "results/exp208_multicue_crib_phase_transition.json").read_text(encoding="utf-8"))
        self.assertGreater(r208["headline_metrics"]["k15_pmihub_unanchored_top1_pct"], 50.0)
        r209 = json.loads((ROOT / "results/exp209_scribe1_opposition_spectral_dissection.json").read_text(encoding="utf-8"))
        self.assertGreater(r209["headline_metrics"]["axis2_eig_z"], 3.0)
        r210 = json.loads((ROOT / "results/exp210_golden_pmi_hub_top15_dossier.json").read_text(encoding="utf-8"))
        self.assertGreater(r210["headline_metrics"]["blind_hub_odd_even_r"], 0.5)
        r211 = json.loads((ROOT / "results/exp211_full_corpus_block_syllable_qap.json").read_text(encoding="utf-8"))
        self.assertGreater(r211["headline_metrics"]["posctrl_syllable_top1_pct"], 40.0)
        r212 = json.loads((ROOT / "results/exp212_axis2_cross_section_blind_transfer.json").read_text(encoding="utf-8"))
        self.assertLess(r212["headline_metrics"]["herbalA_insample_r"], -0.2)
        r213 = json.loads((ROOT / "results/exp213_golden_hub_role_anatomy.json").read_text(encoding="utf-8"))
        self.assertGreater(r213["headline_metrics"]["os_mean_slot"], 0.3)
        r214 = json.loads((ROOT / "results/exp214_external_keys_and_homophonic_multiscript_showdown.json").read_text(encoding="utf-8"))
        self.assertGreater(r214["headline_metrics"]["posctrl_key_hit_pct"], 90.0)
        self.assertLess(r214["headline_metrics"]["bax_2014_latin_hit_pct"], 5.0)
        r215 = json.loads((ROOT / "results/exp215_sorted_letter_anagram_cipher_audit.json").read_text(encoding="utf-8"))
        self.assertEqual(r215["headline_metrics"]["posctrl_anagram_char_recovery_pct"], 100.0)
        self.assertEqual(r215["headline_metrics"]["sorted_latin_paradox_of_3"], 0)
        self.assertLess(r215["headline_metrics"]["ms408_vs_latin_anagram_z"], 1.5)
        r216 = json.loads((ROOT / "results/exp216_renaissance_nomenclator_cipher_test.json").read_text(encoding="utf-8"))
        self.assertGreaterEqual(r216["headline_metrics"]["nomenclator_paradox_of_3"], 2)
        self.assertLess(r216["headline_metrics"]["nomenclator_block_vs_latin_z"], 1.5)
        r217 = json.loads((ROOT / "results/exp217_12cipher_elimination_scorecard.json").read_text(encoding="utf-8"))
        self.assertEqual(r217["headline_metrics"]["n_hypotheses_audited"], 12)
        self.assertEqual(r217["headline_metrics"]["n_falsified"], 10)
        self.assertEqual(r217["headline_metrics"]["n_surviving_compatible"], 2)
        r218 = json.loads((ROOT / "results/exp218_final_2class_nomenclator_vs_notation_showdown.json").read_text(encoding="utf-8"))
        self.assertEqual(r218["headline_metrics"]["closest_class"], "CLASS11_NOMENCLATOR")
        self.assertLess(r218["headline_metrics"]["class11_nomenclator_dist_4d"], r218["headline_metrics"]["class12_notation_dist_4d"])
        r219 = json.loads((ROOT / "results/exp219_nomenclator_word_graphlet_attack.json").read_text(encoding="utf-8"))
        self.assertGreater(r219["headline_metrics"]["posctrl1_sametext_top5_pct"], 25.0)
        self.assertGreater(r219["headline_metrics"]["ms408_vs_celsus_graphlet_z"], 5.0)
        r220 = json.loads((ROOT / "results/exp220_nomenclator_crib_targets_dossier.json").read_text(encoding="utf-8"))
        self.assertEqual(r220["headline_metrics"]["n_targets_exported"], 100)
        self.assertEqual(r220["headline_metrics"]["plaintext_words_claimed"], 0)
        self.assertGreater(r220["headline_metrics"]["blind_odd_even_top100_hub_r"], 0.65)
        self.assertTrue((ROOT / "data/ms408_nomenclator_crib_targets_top100.csv").is_file())
        r221 = json.loads((ROOT / "results/exp221_function_word_nomenclator_attack.json").read_text(encoding="utf-8"))
        self.assertGreater(r221["headline_metrics"]["posctrl2_italian_top1_pct"], 20.0)
        self.assertGreater(r221["headline_metrics"]["ms408_raw_vs_celsus_z"], 3.0)
        r222 = json.loads((ROOT / "results/exp222_herbal_line1_plant_name_extractor.json").read_text(encoding="utf-8"))
        self.assertGreater(r222["headline_metrics"]["macer_line12_enrichment_z"], 5.0)
        self.assertGreater(r222["headline_metrics"]["ms408_peeled_line12_perm_p"], 0.10)
        r223 = json.loads((ROOT / "results/exp223_preposition_fused_nomenclator_test.json").read_text(encoding="utf-8"))
        self.assertEqual(r223["headline_metrics"]["fused_latin_paradox_of_3"], 3)
        self.assertEqual(r223["headline_metrics"]["fused_italian_paradox_of_3"], 3)
        self.assertGreater(r223["headline_metrics"]["fused_latin_peeled_hapax_pct"], 50.0)
        r224 = json.loads((ROOT / "results/exp224_prefix_preposition_alignment_attack.json").read_text(encoding="utf-8"))
        self.assertGreater(r224["headline_metrics"]["posctrl1_sameauthor_z"], 2.0)
        r225 = json.loads((ROOT / "results/exp225_fused_nomenclator_graduation_audit.json").read_text(encoding="utf-8"))
        self.assertGreater(r225["headline_metrics"]["ms408_ecc_5gram_pct"], r225["headline_metrics"]["fused_latin_ecc_5gram_pct"] + 20.0)
        r226 = json.loads((ROOT / "results/exp226_prepositional_government_prefix_suffix.json").read_text(encoding="utf-8"))
        self.assertGreater(r226["headline_metrics"]["ms408_coreslot_excess_cmi_bits"], 0.12)
        self.assertGreater(r226["headline_metrics"]["ms408_coreslot_z"], 40.0)
        r227 = json.loads((ROOT / "results/exp227_circumfix_inventory_and_replication.json").read_text(encoding="utf-8"))
        self.assertGreater(r227["headline_metrics"]["blind_odd_even_pmi_r"], 0.85)
        self.assertGreater(r227["headline_metrics"]["top40_frames_coverage_pct"], 65.0)
        r228 = json.loads((ROOT / "results/exp228_compact_circumfix_nomenclator_v2.json").read_text(encoding="utf-8"))
        self.assertEqual(r228["headline_metrics"]["v2_paradox_of_3"], 3)
        self.assertLess(r228["headline_metrics"]["v2_max_abs_cohens_d"], r228["headline_metrics"]["v1_max_abs_cohens_d"] * 0.6)
        r229 = json.loads((ROOT / "results/exp229_circumfix_functional_dissection.json").read_text(encoding="utf-8"))
        self.assertEqual(r229["headline_metrics"]["n_universal_grammar_frames"], 10)
        self.assertEqual(r229["headline_metrics"]["n_currier_b_frames"], 5)
        r230 = json.loads((ROOT / "results/exp230_currier_b_edy_replacement_map.json").read_text(encoding="utf-8"))
        self.assertEqual(r230["headline_metrics"]["top1_A_replacement"], "ol")
        self.assertLess(r230["headline_metrics"]["top1_A_wilcoxon_p"], 1e-5)
        r231 = json.loads((ROOT / "results/exp231_rigid_phonotactic_nomenclator_v3.json").read_text(encoding="utf-8"))
        self.assertGreater(r231["headline_metrics"]["v3_ecc_5gram_pct"], 40.0)
        self.assertLess(r231["headline_metrics"]["v3_max_abs_cohens_d"], 3.5)
        r232 = json.loads((ROOT / "results/exp232_circumfix_paradigm_export.json").read_text(encoding="utf-8"))
        self.assertEqual(r232["headline_metrics"]["n_frames_exported"], 40)
        self.assertEqual(r232["headline_metrics"]["plaintext_words_claimed"], 0)
        self.assertTrue((ROOT / "data/ms408_circumfix_paradigm_table.csv").is_file())
        r233 = json.loads((ROOT / "results/exp233_currier_ab_unified_normalization_test.json").read_text(encoding="utf-8"))
        self.assertGreater(r233["headline_metrics"]["norm_ab_top80_jaccard"], r233["headline_metrics"]["raw_ab_top80_jaccard"])
        self.assertGreater(r233["headline_metrics"]["norm_hps_vs_macer_z"], 6.0)
        r234 = json.loads((ROOT / "results/exp234_calibrated_nomenclator_v4_showdown.json").read_text(encoding="utf-8"))
        self.assertLess(r234["headline_metrics"]["v4_max_abs_cohens_d"], 3.0)
        r235 = json.loads((ROOT / "results/exp235_unified_235exp_preprint_audit.json").read_text(encoding="utf-8"))
        self.assertEqual(r235["headline_metrics"]["n_open_csv_ledgers_verified"], 4)
        self.assertEqual(r235["headline_metrics"]["plaintext_words_claimed"], 0)
        r236 = json.loads((ROOT / "results/exp236_pareto_breakthrough_nomenclator_v5.json").read_text(encoding="utf-8"))
        self.assertEqual(r236["headline_metrics"]["v5_paradox_of_3"], 3)
        self.assertLess(r236["headline_metrics"]["v5_max_abs_cohens_d"], 2.5)
        r237 = json.loads((ROOT / "results/exp237_normalized_ab_cross_dialect_crib_attack.json").read_text(encoding="utf-8"))
        self.assertGreater(r237["headline_metrics"]["ed_bridge_slot_r"], 0.40)
        self.assertLess(r237["headline_metrics"]["all_bridge_slot_p"], 1e-5)
        r238 = json.loads((ROOT / "results/exp238_quire20_recipe_template_and_csv.json").read_text(encoding="utf-8"))
        self.assertGreater(r238["headline_metrics"]["q20_odd_even_zone_r"], 0.90)
        self.assertTrue((ROOT / "data/ms408_quire20_recipe_templates.csv").is_file())
        self.assertEqual(r238["headline_metrics"]["claimed_plaintext_words"], 0)
        r239 = json.loads((ROOT / "results/exp239_q20_recipe_zone_latin_alignment.json").read_text(encoding="utf-8"))
        self.assertGreater(r239["headline_metrics"]["ms408_q20_vs_celsus_z"], 5.0)
        r240 = json.loads((ROOT / "results/exp240_circumfix_case_paradigm_inversion.json").read_text(encoding="utf-8"))
        self.assertGreater(r240["headline_metrics"]["posctrl_exact_case_pct"], 35.0)
        self.assertGreater(r240["headline_metrics"]["ms408_vs_latin_bipartite_p"], 0.05)
        r241 = json.loads((ROOT / "results/exp241_anchored_q20_recipe_avalanche_test.json").read_text(encoding="utf-8"))
        self.assertGreater(r241["headline_metrics"]["posctrl1_k12_top5_pct"], 75.0)
        r242 = json.loads((ROOT / "results/exp242_zero_leakage_odd_even_avalanche_audit.json").read_text(encoding="utf-8"))
        self.assertGreater(r242["headline_metrics"]["posctrl1_unseen_top5_pct"], 60.0)
        self.assertGreater(r242["headline_metrics"]["ms408_zero_leakage_avalanche_p"], 0.05)
        r243 = json.loads((ROOT / "results/exp243_circumfix_causal_anatomy_phonotactic_vs_topic.json").read_text(encoding="utf-8"))
        self.assertGreater(r243["headline_metrics"]["s4_retention_pct"], 85.0)
        r244 = json.loads((ROOT / "results/exp244_pure_root_multilingual_network_showdown.json").read_text(encoding="utf-8"))
        self.assertGreater(r244["headline_metrics"]["best_qap_z"], 7.0)
        r245 = json.loads((ROOT / "results/exp245_root_internal_allomorph_homophone_discovery.json").read_text(encoding="utf-8"))
        self.assertGreater(r245["headline_metrics"]["stage2_ab_top80_jaccard"], 0.52)
        r246 = json.loads((ROOT / "results/exp246_skeleton_root_5language_showdown.json").read_text(encoding="utf-8"))
        self.assertGreater(r246["headline_metrics"]["s3_best_qap_z"], 10.0)
        r247 = json.loads((ROOT / "results/exp247_skeleton_lexicon_size_and_top50_dossier.json").read_text(encoding="utf-8"))
        self.assertGreater(r247["headline_metrics"]["s3_top50_cov_pct"], 85.0)
        self.assertTrue((ROOT / "data/ms408_skeleton_roots_top50.csv").is_file())
        self.assertEqual(r247["headline_metrics"]["claimed_plaintext_words"], 0)
        r248 = json.loads((ROOT / "results/exp248_stage2_root_topic_and_ab_validation.json").read_text(encoding="utf-8"))
        self.assertGreater(r248["headline_metrics"]["s2_pmi_hub_r"], 0.60)
        r249 = json.loads((ROOT / "results/exp249_stage2_triple_decipherment_attack.json").read_text(encoding="utf-8"))
        self.assertEqual(r249["headline_metrics"]["attackA_posctrl_char_acc_pct"], 100.0)
        self.assertGreater(r249["headline_metrics"]["attackC_best_z"], 9.0)
        r250 = json.loads((ROOT / "results/exp250_250exp_golden_stage2_crib_dossier.json").read_text(encoding="utf-8"))
        self.assertEqual(r250["headline_metrics"]["n_mechanisms_falsified"], 12)
        self.assertTrue((ROOT / "data/ms408_stage2_golden_roots_top30.csv").is_file())
        self.assertEqual(r250["headline_metrics"]["claimed_plaintext_words"], 0)
        r251 = json.loads((ROOT / "results/exp251_stage2_phrase_collocation_and_dosage_audit.json").read_text(encoding="utf-8"))
        self.assertGreater(r251["headline_metrics"]["blind_odd_even_pmi_r"], 0.50)
        r252 = json.loads((ROOT / "results/exp252_balneo_recipes_liquid_bridge_cribs.json").read_text(encoding="utf-8"))
        self.assertGreater(r252["headline_metrics"]["balneo_vs_herbalB_odd_even_r"], 0.65)
        r253 = json.loads((ROOT / "results/exp253_stage2_network_nomenclator_vs_notation_verdict.json").read_text(encoding="utf-8"))
        self.assertEqual(r253["headline_metrics"]["winning_class"], "CLASS13_NOMENCLATOR")
        r254 = json.loads((ROOT / "results/exp254_syllable_abbreviation_block_lm_decoder.json").read_text(encoding="utf-8"))
        self.assertGreaterEqual(r254["headline_metrics"]["posctrl_macer_secret_block_acc"], 0.90)
        self.assertLess(r254["headline_metrics"]["ms408_latin_blind_dict4_hit"], 0.20)
        r255 = json.loads((ROOT / "results/exp255_rosetta_4domain_csp_recipe_decoder.json").read_text(encoding="utf-8"))
        self.assertGreater(r255["headline_metrics"]["blind_even_liquid_vs_botanical_auroc"], 0.85)
        self.assertTrue((ROOT / "data/ms408_stage2_4domain_crib_matrix.csv").exists())
        r256 = json.loads((ROOT / "results/exp256_pmi_gap_homophone_polysemy_diagnostic.json").read_text(encoding="utf-8"))
        self.assertGreater(r256["headline_metrics"]["ms408_stage2_nn_cosine"], 0.70)
        r257 = json.loads((ROOT / "results/exp257_rosetta_codebook_inversion_vs_latin.json").read_text(encoding="utf-8"))
        self.assertGreater(r257["headline_metrics"]["posctrl_blind_even_bigram_z"], 4.0)
        r258 = json.loads((ROOT / "results/exp258_pharma_jar_to_herbal_folio_1to1_cribs.json").read_text(encoding="utf-8"))
        self.assertGreater(r258["headline_metrics"]["pharma_label_recipes_s_presence_rate"], 0.95)
        self.assertTrue((ROOT / "data/ms408_pharma_label_to_herbal_folio_cribs.csv").exists())
        r259 = json.loads((ROOT / "results/exp259_nn_cosine_symmetry_language_vs_lookup_table.json").read_text(encoding="utf-8"))
        self.assertLess(r259["headline_metrics"]["ms408_stage2_eff_rank"], 5.0)
        r260 = json.loads((ROOT / "results/exp260_rank3_svd_axes_complete_anatomy.json").read_text(encoding="utf-8"))
        self.assertGreater(r260["headline_metrics"]["axis1_blind_rep_r"], 0.90)
        r261 = json.loads((ROOT / "results/exp261_3to4_slot_record_grammar_and_line_decoder.json").read_text(encoding="utf-8"))
        self.assertGreater(r261["headline_metrics"]["ms408_blind_positional_slot_r2"], 0.015)
        r262 = json.loads((ROOT / "results/exp262_pharma_labels_on_3axes_and_4slots.json").read_text(encoding="utf-8"))
        self.assertLess(r262["headline_metrics"]["axis2_pharma_vs_non_mwu_p"], 0.005)
        r263 = json.loads((ROOT / "results/exp263_folio_level_topic_cooccurrence_vs_macer.json").read_text(encoding="utf-8"))
        self.assertGreater(r263["headline_metrics"]["ms408_odd_even_80x80_doc_corr_r"], 0.70)
        r265 = json.loads((ROOT / "results/exp265_margin_anchor_closed_set_vs_latin_frames.json").read_text(encoding="utf-8"))
        self.assertGreater(r265["headline_metrics"]["odd_even_line_start_r"], 0.70)
        self.assertTrue((ROOT / "data/ms408_margin_anchor_roots.csv").exists())
        r266 = json.loads((ROOT / "results/exp266_folio_topic_graph_qap_vs_macer.json").read_text(encoding="utf-8"))
        self.assertGreater(r266["headline_metrics"]["posctrl_ms408_self_top1"], 0.80)
        self.assertGreater(r266["headline_metrics"]["ms408_vs_celsus_blind_even_z"], 5.0)
        r267 = json.loads((ROOT / "results/exp267_line_internal_transposition_key_audit.json").read_text(encoding="utf-8"))
        self.assertLess(r267["headline_metrics"]["max_interior_sort_abs_r"], 0.05)
        r268 = json.loads((ROOT / "results/exp268_folio_topic_clustering_and_herbal_subtopics.json").read_text(encoding="utf-8"))
        self.assertGreater(r268["headline_metrics"]["unsup_k6_vs_section_nmi"], 0.55)
        self.assertTrue((ROOT / "data/ms408_folio_topic_clusters.csv").exists())
        r269 = json.loads((ROOT / "results/exp269_herbalA_3subtopics_vs_visual_and_quire_features.json").read_text(encoding="utf-8"))
        self.assertLess(r269["headline_metrics"]["kw_word_len_p"], 0.005)
        r270 = json.loads((ROOT / "results/exp270_3cue_anchored_folio_graph_qap.json").read_text(encoding="utf-8"))
        self.assertGreater(r270["headline_metrics"]["ms408_vs_celsus_3cue_doc_z"], 3.0)
        r271 = json.loads((ROOT / "results/exp271_zodiac_4seasons_vs_body_stage2_roots.json").read_text(encoding="utf-8"))
        self.assertLess(r271["headline_metrics"]["same_season_perm_p"], 0.05)
        r272 = json.loads((ROOT / "results/exp272_near_duplicate_lines_and_recipe_variants.json").read_text(encoding="utf-8"))
        self.assertGreater(r272["headline_metrics"]["z_pairs_jacc_ge50"], 5.0)
        self.assertTrue((ROOT / "data/ms408_near_duplicate_line_pairs.csv").exists())
        r273 = json.loads((ROOT / "results/exp273_multilingual_folio_graph_qap_showdown.json").read_text(encoding="utf-8"))
        self.assertEqual(r273["headline_metrics"]["rank1_corpus"], "Classical_Chinese_Bencao")
        r274 = json.loads((ROOT / "results/exp274_external_script_and_key_folios_audit.json").read_text(encoding="utf-8"))
        self.assertEqual(r274["headline_metrics"]["f116v_exact_body_hit_rate"], 1.0)
        self.assertGreater(r274["headline_metrics"]["f57v_n_ring_tokens"], 150)
        r275 = json.loads((ROOT / "results/exp275_parallel_lines_affix_swap_grammar.json").read_text(encoding="utf-8"))
        self.assertGreater(r275["headline_metrics"]["suffix_8x8_contingency_chi2"], 1000.0)
        r276 = json.loads((ROOT / "results/exp276_f57v_4ring_cipher_wheel_audit.json").read_text(encoding="utf-8"))
        self.assertGreater(r276["headline_metrics"]["volvelle_coverage_z"], 4.0)
        r277 = json.loads((ROOT / "results/exp277_bencao_vs_shennong_macer_celsus_genre_control.json").read_text(encoding="utf-8"))
        self.assertGreater(r277["headline_metrics"]["shennong_z"], 8.0)
        r278 = json.loads((ROOT / "results/exp278_f57v_13glyph_key_and_suffix_allomorph_verdict.json").read_text(encoding="utf-8"))
        self.assertGreaterEqual(r278["headline_metrics"]["n_suffix_pairs_sec_distinct_v_ge010"], 4)
        r279 = json.loads((ROOT / "results/exp279_concrete_botanical_folio_crib_attack.json").read_text(encoding="utf-8"))
        self.assertEqual(r279["headline_metrics"]["n_famous_botanical_folios"], 12)
        r280 = json.loads((ROOT / "results/exp280_plaintext_existence_3way_verdict.json").read_text(encoding="utf-8"))
        self.assertEqual(r280["headline_metrics"]["winner_class"], "Class2_APriori_Taxonomic_Code")
        r282 = json.loads((ROOT / "results/exp282_prefix_x_suffix_taxonomic_table_atlas.json").read_text(encoding="utf-8"))
        self.assertGreater(r282["headline_metrics"]["suffix_70cell_odd_even_spearman_r"], 0.90)
        self.assertTrue((ROOT / "data/ms408_taxonomic_prefix_suffix_grid.csv").exists())
        r283 = json.loads((ROOT / "results/exp283_taxonomic_prefix_semantic_coherence_test.json").read_text(encoding="utf-8"))
        self.assertGreater(r283["headline_metrics"]["currierB_suffix_diff_root_z"], 10.0)
        self.assertGreater(r283["headline_metrics"]["currierA_suffix_diff_root_z"], 8.0)
        r284 = json.loads((ROOT / "results/exp284_suffix_classifier_topic_and_label_anatomy.json").read_text(encoding="utf-8"))
        self.assertGreater(r284["headline_metrics"]["suffix_x_locus_60cell_odd_even_r"], 0.65)
        r285 = json.loads((ROOT / "results/exp285_same_root_minimal_pair_classifier_grammar.json").read_text(encoding="utf-8"))
        self.assertGreater(r285["headline_metrics"]["same_root_label_vs_prose_chi2"], 100.0)
        r286 = json.loads((ROOT / "results/exp286_prefix_x_suffix_taxonomic_hierarchy_and_block_code.json").read_text(encoding="utf-8"))
        self.assertGreater(r286["headline_metrics"]["ms408_block_purity_2cluster"], 0.90)
        r287 = json.loads((ROOT / "results/exp287_block1_operator_and_block0_object_process_grammar.json").read_text(encoding="utf-8"))
        self.assertGreater(r287["headline_metrics"]["obj_proc_bipartite_odd_even_pmi_r"], 0.60)
        r288 = json.loads((ROOT / "results/exp288_routeA_astronomical_zodiac_f57v_f116v_anchor_hunt.json").read_text(encoding="utf-8"))
        self.assertGreater(r288["A2_f57v_ring3_glyph_coverage"]["chi2"], 50.0)
        r289 = json.loads((ROOT / "results/exp289_routeB_historical_taxonomic_and_multilingual_crib_propagation.json").read_text(encoding="utf-8"))
        self.assertGreater(r289["headline_metrics"]["posctrl_ms408_z"], 7.0)
        r290 = json.loads((ROOT / "results/exp290_f57v_ring3_vs_zodiac_12signs_dissection.json").read_text(encoding="utf-8"))
        self.assertGreater(r290["headline_metrics"]["without_o_p"], 0.10)
        r291 = json.loads((ROOT / "results/exp291_shennong_catalog_propagation_anatomy_and_latin_catalog_control.json").read_text(encoding="utf-8"))
        self.assertGreater(r291["headline_metrics"]["macer_stem4_76herb_z"], 4.0)
        r292 = json.loads((ROOT / "results/exp292_block0_block1_syntax_mdl_compression_and_290_milestone.json").read_text(encoding="utf-8"))
        self.assertGreater(r292["headline_metrics"]["M1_bits_saved_total"], 4000.0)
        r293 = json.loads((ROOT / "results/exp293_stage2_root_internal_semantic_classifier_test.json").read_text(encoding="utf-8"))
        self.assertGreater(r293["headline_metrics"]["currierA_root_final_z"], 7.0)
        r294 = json.loads((ROOT / "results/exp294_gallows_4letters_ktpf_functional_dissection.json").read_text(encoding="utf-8"))
        self.assertGreater(r294["headline_metrics"]["gallows_28cell_odd_even_r"], 0.80)
        r295 = json.loads((ROOT / "results/exp295_3layer_hierarchy_prefix_root_suffix_information_tree.json").read_text(encoding="utf-8"))
        self.assertGreater(r295["headline_metrics"]["ms408_PS_retention_after_R0_pct"], 100.0)
        r296 = json.loads((ROOT / "results/exp296_vowel_eoa_minimal_pair_semantic_coordinates.json").read_text(encoding="utf-8"))
        self.assertGreater(r296["headline_metrics"]["vowel_18cell_odd_even_r"], 0.75)
        r297 = json.loads((ROOT / "results/exp297_root_final_classifier_atlas_and_5slot_codebook.json").read_text(encoding="utf-8"))
        self.assertGreater(r297["headline_metrics"]["rfinal_70cell_odd_even_r"], 0.85)
        r298 = json.loads((ROOT / "results/exp298_zero_dictionary_5slot_code_folio_classifier.json").read_text(encoding="utf-8"))
        self.assertGreater(r298["headline_metrics"]["task2_curB_5slot_blind_acc_pct"], 85.0)
        r299 = json.loads((ROOT / "results/exp299_zero_dict_28slot_vs_natural_latin_3genre_control.json").read_text(encoding="utf-8"))
        self.assertGreater(r299["headline_metrics"]["ms408_minus_same_author_latin_pp"], 30.0)
        r300 = json.loads((ROOT / "results/exp300_300exp_milestone_5slot_code_decoder_and_structural_translation.json").read_text(encoding="utf-8"))
        self.assertGreater(r300["headline_metrics"]["oov_zeroshot_start_vs_end_auroc"], 0.85)
        r301 = json.loads((ROOT / "results/exp301_5slot_code_vs_residual_root_id_information_budget.json").read_text(encoding="utf-8"))
        self.assertGreater(r301["headline_metrics"]["ms408_code_share_of_folio_mi_pct"], 75.0)
        r302 = json.loads((ROOT / "results/exp302_balneo_visual_water_nymphs_vs_5slot_code.json").read_text(encoding="utf-8"))
        self.assertEqual(r302["headline_metrics"]["n_fdr_survivors_of_50"], 0)
        r303 = json.loads((ROOT / "results/exp303_pharma_jar_plant_counts_vs_5slot_code.json").read_text(encoding="utf-8"))
        self.assertGreater(r303["headline_metrics"]["lofo_5slot_jar_vs_plant_auroc"], 0.62)
        r304 = json.loads((ROOT / "results/exp304_semitic_templatic_vs_apriori_taxonomic_5slot_showdown.json").read_text(encoding="utf-8"))
        self.assertEqual(r304["headline_metrics"]["winner"], "A_Priori_Wilkins_5Slot_Code")
        self.assertTrue((ROOT / "docs/PLAIN_GUIDE_JA.md").is_file())
        self.assertTrue((ROOT / "docs/MASTER_LEDGER_JA.md").is_file())
        ml_txt = (ROOT / "results/master_ledger.json").read_text(encoding="utf-8")
        ml_md = (ROOT / "docs/MASTER_LEDGER_JA.md").read_text(encoding="utf-8")
        for nickname in ("外部レビュー", "AI1", "AI2", "AI3"):
            self.assertNotIn(nickname, ml_txt)
            self.assertNotIn(nickname, ml_md)
        ml = json.loads(ml_txt)
        self.assertEqual(ml["n_experiments_indexed"], 1213)
        self.assertEqual([e["exp_num"] for e in ml["experiments"]], list(range(1, 1214)))
        self.assertGreaterEqual(len(ml["unsolved_decipherment_walls"]), 4)
        by_num = {e["exp_num"]: e for e in ml["experiments"]}
        self.assertEqual(by_num[13]["figure"], "Fig. 1")
        self.assertEqual(by_num[14]["figure"], "Fig. 2")
        self.assertEqual(by_num[16]["figure"], "Fig. 3")
        for e in ml["experiments"]:
            self.assertTrue(e["title"].strip(), f"Empty title in Exp{e['exp_num']}")
            self.assertIn(e["status"], {"supported", "refuted", "partial", "null"})
            self.assertIn(e["primary_theme"], e["themes"])
            self.assertLessEqual(len(e["themes"]), 3)
        from check_prior_experiments import check_prior, trace_lineage
        m_chk = check_prior("-m continuing margin slack", wall="W4")
        self.assertTrue(any(f["id"] == "B_FAL_01" for f in m_chk["warnings_falsified_hypotheses"]))
        self.assertTrue(any(e["exp_id"] == "Exp65" for e in m_chk["top_matching_experiments"]))

        # Verify Lineage DAG JSON (referential integrity, strict acyclicity, valid statuses/edges) & HTML viewer
        lg_path = ROOT / "results/experiment_lineage_graph.json"
        lh_path = ROOT / "docs/experiment_lineage.html"
        self.assertTrue(lg_path.is_file())
        self.assertTrue(lh_path.is_file())
        lg_txt = lg_path.read_text(encoding="utf-8")
        for nickname in ("外部レビュー", "AI1", "AI2", "AI3"):
            self.assertNotIn(nickname, lg_txt)
        lg = json.loads(lg_txt)
        self.assertEqual(lg["n_nodes"], 1213)
        self.assertTrue(lg["is_dag_verified"])
        node_nums = {n["exp_num"] for n in lg["nodes"]}
        self.assertEqual(node_nums, set(range(1, 1214)))
        indeg = {n: 0 for n in node_nums}
        adj = {n: [] for n in node_nums}
        for ed in lg["edges"]:
            u, v = ed["source_num"], ed["target_num"]
            self.assertIn(u, node_nums)
            self.assertIn(v, node_nums)
            self.assertNotEqual(u, v)
            self.assertIn(ed["relation"], {"derived_from", "refutes", "narrows", "synthesizes"})
            adj[u].append(v)
            indeg[v] += 1
        # Kahn topological sort verifies zero cycles
        q = [n for n, d in indeg.items() if d == 0]
        visited = 0
        while q:
            u = q.pop()
            visited += 1
            for v in adj[u]:
                indeg[v] -= 1
                if indeg[v] == 0:
                    q.append(v)
        self.assertEqual(visited, 1213, "Cycle detected in experiment_lineage_graph.json!")
        # Verify lineage tracer extracts multi-parent synthesis (Exp541, Exp542) and refuted branches (Exp480, Exp540->543)
        tr541 = trace_lineage(541)
        anc541 = {a["exp_num"] for a in tr541["ancestors"]}
        self.assertTrue({30, 48, 65}.issubset(anc541))
        self.assertTrue(len(tr541["siblings"]) >= 1)
        tr542 = trace_lineage(542)
        anc542 = {a["exp_num"] for a in tr542["ancestors"]}
        self.assertTrue({48, 65, 541}.issubset(anc542))
        tr540 = trace_lineage(540)
        warn540 = {w["exp_num"] for w in tr540["refuted_or_null_descendant_warnings"]}
        self.assertIn(543, warn540)
        tr480 = trace_lineage(480)
        warn480 = {w["exp_num"] for w in tr480["refuted_or_null_descendant_warnings"]}
        self.assertTrue({482, 483, 484}.issubset(warn480))
        lh_txt = lh_path.read_text(encoding="utf-8")
        self.assertIn("vis-network", lh_txt)
        self.assertIn("themeSel", lh_txt)
        self.assertIn("statusSel", lh_txt)

        # Verify standalone clean-room script imports ZERO modules from src/ and reproduces core invariants
        cr_path = ROOT / "src/verify_core_claims_cleanroom.py"
        cr_tree = ast.parse(cr_path.read_text(encoding="utf-8"))
        src_mod_names = {p.stem for p in (ROOT / "src").glob("*.py") if p.name != "verify_core_claims_cleanroom.py"}
        for node in ast.walk(cr_tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    self.assertNotIn(alias.name.split(".")[0], src_mod_names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                self.assertNotIn(node.module.split(".")[0], src_mod_names)
        from verify_core_claims_cleanroom import run_cleanroom_verification
        cr_res = run_cleanroom_verification()
        self.assertEqual(cr_res["singulion_single_scribe"], "50/52")
        self.assertLess(cr_res["wrap_retention_ratio"], 0.05)
        self.assertGreater(cr_res["loso_mean_spearman_r"], 0.45)

        prior_md = ROOT / "PRIOR_ART_AND_NOVELTY.md"
        self.assertTrue(prior_md.is_file())
        self.assertIn("PRIOR_ART_AND_NOVELTY.md", readme)

        summary_md = ROOT / "SUMMARY.md"
        self.assertTrue(summary_md.is_file())
        self.assertIn("SUMMARY.md", readme)
        sum_txt = summary_md.read_text(encoding="utf-8")
        for nickname in ("外部レビュー", "AI1", "AI2", "AI3"):
            self.assertNotIn(nickname, sum_txt)
            self.assertNotIn(nickname, readme)
            self.assertNotIn(nickname, exp_doc)

        bench_md = ROOT / "BENCHMARK.md"
        self.assertTrue(bench_md.is_file())
        btxt = bench_md.read_text(encoding="utf-8")
        self.assertIn("14 / 14", btxt)
        self.assertIn("17 / 17", btxt)
        self.assertIn("18 / 18", btxt)
        self.assertIn("19 / 19", btxt)
        self.assertIn("Dist_14D", btxt)
        self.assertIn("Maha_14D", btxt)
        self.assertIn("`1.22`", btxt)

        fdr = json.loads((ROOT / "results/fdr_and_integrity_audit.json").read_text(encoding="utf-8"))
        self.assertGreaterEqual(
            fdr["multiple_testing_summary"]["n_positive_claims_surviving_bh_fdr_005"],
            int(0.95 * fdr["multiple_testing_summary"]["n_positive_claims"]),
        )
        self.assertEqual(
            fdr["frozen_core_claim_registry"]["n_surviving_core_bh_fdr_005"],
            fdr["frozen_core_claim_registry"]["n_frozen_core_claims"],
        )
        fdr_by_id = {t["test_id"]: t for t in fdr["tests"]}
        self.assertIn(f"Holm `p = {fdr_by_id['exp26A_zodiac_calendar_sequence_perm']['holm_bonferroni_p']:.3f}`", doc_corpus)
        self.assertIn(f"Holm `p = {fdr_by_id['exp30A_within_folio_fatigue_entropy_wilcoxon']['holm_bonferroni_p']:.3f}`", doc_corpus)
        sha_manifest = ROOT / "data/SHA256SUMS.txt"
        self.assertTrue(sha_manifest.is_file())
        sha_lines = [ln.strip() for ln in sha_manifest.read_text(encoding="utf-8").splitlines() if ln.strip()]
        self.assertGreaterEqual(len(sha_lines), 10)
        for ln in sha_lines:
            digest, rel = ln.split(None, 1)
            self.assertEqual(hashlib.sha256((ROOT / rel).read_bytes()).hexdigest(), digest, f"SHA-256 mismatch for {rel}")

        for sub in ("src", "results", "tests", "figures", "docs"):
            for p in (ROOT / sub).glob("*"):
                if p.is_file() and p.suffix in {".py", ".json", ".md", ".cff", ".svg"}:
                    txt = p.read_text(encoding="utf-8", errors="ignore")
                    self.assertNotIn("/Users/" + "isaotakahashi", txt, f"Leaked local path in {p.name}")
        for p in ROOT.glob("*"):
            if p.is_file() and p.suffix in {".py", ".json", ".md", ".cff"}:
                txt = p.read_text(encoding="utf-8", errors="ignore")
                self.assertNotIn("/Users/" + "isaotakahashi", txt, f"Leaked local path in {p.name}")


if __name__ == "__main__":
    unittest.main()
