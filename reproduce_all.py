#!/usr/bin/env python3
"""
Master Reproducibility Runner (v8.8.0)
Executes all 214 verification experiments + open 569-stem role & 6-state hypothesis ledger CSVs + Quire 20 MSA templates CSV + hierarchical FDR/SHA-256 audit + 19-gate `BENCHMARK.md` + `EXTERNAL_ARENA.md` + `docs/index.html` + `paper/numbers.tex` from scratch
using only relative paths, writes machine-readable JSON outputs to `results/`, and regenerates all 45 vector SVGs in `figures/`.

Usage:
    python3 reproduce_all.py
    python3 reproduce_all.py --fast-structural-only   # Runs structural + multimodal suite (~25–34 min) and reuses cached cryptanalytic solver JSONs (exp1, exp2, exp24)
    python3 reproduce_all.py --ci-fast                # Fast CI verification (~2–3 min): runs core + exp119–exp214, FDR/SHA-256 audit, 57 figures, viewer & paper sync from scratch
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from exp3_domino_reduplication_and_strokes import run_exp3
from exp4_diagram_modes_and_negative_controls import run_exp4
from exp5_transcriber_robustness import run_exp5
from exp6_transition_matrix_memory_and_dialects import run_exp6
from exp7_nested_cv_and_quire_generalization import run_exp7
from exp8_generative_model_and_anomaly_ranking import run_exp8
from exp9_conditional_markov_and_currier_ab_decomposition import run_exp9
from exp10_model_baselines_and_stratum_anomalies import run_exp10
from exp11_scribe_hand_confounding_and_ab_robustness import run_exp11
from exp12_block_markov_oov_and_stratum_models import run_exp12
from exp13_line_break_reset_and_layout_constraints import run_exp13
from exp14_davis_scribes_bifolios_and_ab_continuity import run_exp14
from exp15_key_table_and_label_asymmetry_tests import run_exp15
from exp16_structural_fingerprint_and_cipher_generators import run_exp16
from exp17_cross_line_stem_and_lexical_priming import run_exp17
from exp18_paragraph_coherence_and_burstiness import run_exp18
from exp19_hapax_legomena_anatomy import run_exp19
from exp20_lacunae_jumps_and_sequential_drift import run_exp20
from exp21_minimal_multiscale_generator_and_capacity import run_exp21
from exp22_header_anatomy_and_topic_networks import run_exp22
from exp23_canonical_stem_peeling_and_reanalysis import run_exp23
from exp24_two_stage_deallomorph_keyless_solver import run_exp24
from exp25_cross_section_lexical_bridges import run_exp25
from exp26_diagram_labels_and_zodiac_rings import run_exp26
from exp27_scribe_level_microrule_decomposition import run_exp27
from exp28_codebook_cooccurrence_topology_attack import run_exp28
from exp29_self_citation_vs_topology_benchmark import run_exp29
from exp30_scribal_ergonomics_fatigue_margin_and_rhythm import run_exp30
from exp31_workshop_and_ab_boundary_anatomy import run_exp31
from exp32_root_suffix_paradigm_and_productivity import run_exp32
from exp33_vertical_visual_priming import run_exp33
from exp34_unsupervised_currier_ab_context_alignment import run_exp34
from exp35_root_classes_syntax_and_directional_arrow import run_exp35
from exp36_supra_domino_collocations_and_idioms import run_exp36
from exp37_formulaic_registers_and_spectral_rank import run_exp37
from exp38_domino_free_ab_equivalence_and_transfer import run_exp38
from exp39_slot_record_vs_chain_and_line_templates import run_exp39
from exp40_line_bracket_coupling_and_trigram_idioms import run_exp40
from exp41_thirteen_gate_manual_model_showdown import run_exp41
from exp42_blind_leave_quire_out_slot_prediction import run_exp42
from exp43_de_novo_14gate_and_arrow_resolution import run_exp43
from exp44_uncertain_spaces_and_morpheme_seams import run_exp44
from exp45_cross_page_continuity_and_leaderboard import run_exp45
from exp46_calibrated_denovo_and_14d_distance import run_exp46
from exp47_comma_fusion_resegmentation_and_transcribers import run_exp47
from exp48_short_lines_cutouts_and_illustration_slots import run_exp48
from exp49_lossless_slot_cipher_14gate_sufficiency import run_exp49
from exp50_relational_slot_coupling_tiebreaker import run_exp50
from exp51_adversarial_gate15_critic_and_bootstrap_dist import run_exp51, sync_benchmark
from exp52_paleographic_glyph_doubt_and_confusion_map import run_exp52
from exp53_rosettes_foldout_structural_diagnosis import run_exp53
from exp54_compact_17gate_adversarial_rematch import run_exp54
from exp55_nonlinear_compression_and_shuffle_audit import run_exp55
from exp56_zodiac_nymphs_and_pharma_jar_labels import run_exp56
from exp57_heldout_folio_joint_prediction import run_exp57
from exp58_multimodal_herbal_visual_mantel import run_exp58
from exp59_multimodal_pigment_root_and_balneo_grounding import run_exp59
from exp60_ink_only_silhouette_and_optical_contrast import run_exp60
from exp61_pharma_jar_plant_cooccurrence_and_scans import run_exp61
from exp62_medieval_formulaic_abjad_controls_and_quire_cv import run_exp62
from exp63_gate18_m_truncation_and_split_codex_auroc import run_exp63
from exp64_copying_error_forensics_eyeskip_and_dittography import run_exp64
from exp65_line_by_line_margin_slack_and_truncation import run_exp65
from exp66_breaking_18gate_tie_and_latent_bottleneck import run_exp66
from exp67_functional_root_roles_and_transcriber_stability import run_exp67
from exp68_dinov2_foundation_and_part_crops_audit import run_exp68
from exp69_dinov2_grayscale_and_role_bridging import run_exp69
from exp70_cross_scribe_loso_and_open_closed_roles import run_exp70
from exp71_margin_double_dissociation_m_vs_doubt import run_exp71
from exp72_hmm_state_competition_and_mdl_elbow import run_exp72
from exp73_zeroshot_oov_morphology_slot_prediction import run_exp73
from exp74_cross_dialect_section_and_ring_role_invariance import run_exp74
from exp75_unsupervised_stem_taxonomy_and_lexicon_export import run_exp75
from exp76_authentic_medieval_corpora_and_identifiability_ceiling import run_exp76
from exp77_singulion_bifolium_codicology_and_order_cv import run_exp77
from exp78_probabilistic_segmentation_marginalization import run_exp78
from exp79_holdout_19gate_perplexity_and_productive_cipher import run_exp79
from exp80_lexicon_stability_substitutability_and_minimal_oov_rules import run_exp80
from exp81_quire20_singulion_drift_decomposition import run_exp81
from exp82_preregistered_relational_and_one_root_challenge import run_exp82
from exp83_cross_corpus_pharmacopoeia_graph_generalization import run_exp83
from exp84_ary_hypothesis_discrimination_and_569stem_ledger import run_exp84
from exp85_cross_scribe_orthographic_drift_and_inverse_vision import run_exp85
from exp86_dante_omp_sparsity_substitutability_and_allomorphy import run_exp86
from exp87_blind_folio_structural_content_prediction import run_exp87
from exp88_information_theoretic_decipherability_budget import run_exp88
from exp89_synonymy_homophony_vs_polysemy_across_strata import run_exp89
from exp90_semantic_pharmacopoeia_generative_comparison import run_exp90
from exp91_macer_frozen_loco_and_authentic_verse_recipe_controls import run_exp91
from exp92_label_vs_prose_system_and_ary_aly_separation import run_exp92
from exp93_scribe1_herbal_chronology_and_visual_twins import run_exp93
from exp94_interior_m_free_omp_and_contrastive_pairs import run_exp94
from exp95_confound_controlled_569stem_network_and_continuum_audit import run_exp95
from exp96_zodiac_astro_anchor_and_ary_5hypothesis_test import run_exp96
from exp97_viterbi_subclause_parsing_and_word_order_grammar import run_exp97
from exp98_unseen_vault_holdout_and_4model_mdl_synthesis import run_exp98
from exp99_human_rule_card_blind_decodability_challenge import run_exp99
from exp100_exemplar_folio_structural_reading_and_6state_ledger import run_exp100
from exp101_preregistered_ary_aly_blind_terminator_challenge import run_exp101
from exp102_substem_2d_axes_and_differential_semantics import run_exp102
from exp103_local_diagram_topology_and_spatial_correspondence import run_exp103
from exp104_internal_rosetta_cross_folio_plant_twins import run_exp104
from exp105_process_forensics_cognitive_load_and_slips import run_exp105
from exp106_cipher_family_fingerprinting_and_cross_scribe_invariants import run_exp106
from exp107_crib_propagation_curve_and_botanical_id_falsification import run_exp107
from exp108_reading_order_columnar_arrow_and_brier_tournament import run_exp108
from exp109_mdl_optimal_primitive_alphabet_and_neural_lm import run_exp109
from exp110_ink_dip_cycle_and_surprisal_sync import run_exp110
from exp111_blind_organ_counts_and_page_layout_geometry import run_exp111
from exp112_number_anchors_zodiac_day_slots import run_exp112
from exp113_end_to_end_encrypted_macer_benchmark import run_exp113
from exp114_vorlage_line_width_periodicity_and_scribe_maps import run_exp114
from exp115_transformer_vs_m3_residual_and_attention_anatomy import run_exp115
from exp116_within_subclause_arrow_of_time_and_predictability import run_exp116
from exp117_historical_record_formats_and_asemic_comparison import run_exp117
from exp118_blind_crib_screening_and_glossary_benchmark import run_exp118
from exp119_m3_cache_closure_and_sae_mechanistic import run_exp119
from exp120_cache_masked_novel_token_generalization import run_exp120
from exp121_subclause_syntactic_archetypes_vs_medieval_recipes import run_exp121
from exp122_published_decipherment_proposals_screening import run_exp122
from exp123_sae_causal_steering_and_ablation import run_exp123
from exp124_dinov2_handwriting_manifold import run_exp124
from exp125_global_first_occurrence_oov import run_exp125
from exp126_lexical_cache_spatial_decay import run_exp126
from exp127_counterfactual_mutation_and_masking import run_exp127
from exp128_crib_stress_and_top10_forecast import run_exp128
from exp129_zero_eva_dinov2_visual_glyphs import run_exp129
from exp130_full_page_deep_transformer_horizon import run_exp130
from exp131_currier_ab_twin_causal_steering import run_exp131
from exp132_unsupervised_dinov2_botanical_twins import run_exp132
from exp133_residual_semantic_space_and_cka_geometry import run_exp133
from exp134_constrained_em_decipherment_and_prereg_semantic import run_exp134
from exp135_binarized_zero_eva_visual_grammar import run_exp135
from exp136_gromov_wasserstein_graph_geometry import run_exp136
from exp137_rope_single_model_window_scaling import run_exp137
from exp138_pigment_palette_and_soft_em_audit import run_exp138
from exp139_strictly_inductive_zero_eva import run_exp139
from exp140_cross_typological_writing_system_map import run_exp140
from exp141_rank_normalized_gw_and_residual_topics import run_exp141
from exp142_multicipher_blind_soft_em_and_anchor_diversity import run_exp142
from exp143_final_graduation_generator_and_adversarial_critic import run_exp143
from exp144_folio_hapax_anatomy_and_graduation_reexam import run_exp144
from exp145_semantic_vs_meaningless_loco_benchmark import run_exp145
from exp146_slot_orthogonalized_pure_topics_and_external_alignment import run_exp146
from exp147_authentic_natural_language_typology_and_agglutination import run_exp147
from exp148_inductive_zero_eva_cache_and_visual_hapax import run_exp148
from exp149_logit_knn_lm_saliency_and_hapax_cooccurrence import run_exp149
from exp150_shorthand_notation_typology_and_currier_a_topics import run_exp150
from exp151_phase7_trackA_latent_script_farm import run_exp151
from exp152_phase7_trackB_neural_cipher_farm import run_exp152
from exp153_phase7_trackC_clip_image_text_farm import run_exp153
from exp154_phase7_bayesian_mdl_tournament import run_exp154
from exp155_phase7_capstone_registry import run_exp155
from exp156_causal_hierarchical_vae_and_padding_fix import run_exp156
from exp157_authentic_real_notation_typology import run_exp157
from exp158_p0_header_and_latent_role_discovery import run_exp158
from exp159_stratified_clip_and_diagram_topology import run_exp159
from exp160_meta_cryptanalyst_7cipher_transfer import run_exp160
from exp161_formal_grammar_nesting_and_temp1_domino import run_exp161
from exp162_unified_medieval_nonprose_typology import run_exp162
from exp163_quire20_msa_boilerplate_vs_slots import run_exp163
from exp164_domino_mismatch_pairs_and_scaling import run_exp164
from exp165_zodiac_rosettes_and_4transcriber_ensemble import run_exp165
from exp166_torus_manifold_physical_table import run_exp166
from exp167_tda_persistent_homology import run_exp167
from exp168_physical_ink_seams_vs_lexical_seams import run_exp168
from exp169_minimal_discrete_pfst_discovery import run_exp169
from exp170_rosettes_topological_archaeology import run_exp170
from exp171_torus_coordinate_grid_and_axes import run_exp171
from exp172_nonequilibrium_probability_current import run_exp172
from exp173_modulation_spectrum_and_hurst import run_exp173
from exp174_rosettes_fold_state_archaeology import run_exp174
from exp175_phylogenetic_splits_network_reticulation import run_exp175
from exp176_error_correcting_code_audit import run_exp176
from exp177_conservation_laws_and_ledger_balance import run_exp177
from exp178_manuscript_genesis_4workshops import run_exp178
from exp179_ecc_audit_and_self_repair import run_exp179
from exp180_five_workshop_showdown import run_exp180
from exp181_parchment_provenance_archaeology import run_exp181
from exp182_external_research_integration_audit import run_exp182
from exp183_parchment_block_audit_and_skin_order import run_exp183
from exp184_codex_event_stratigraphy import run_exp184
from exp185_external_generator_arena import run_exp185
from exp186_ghost_codex_contact_network import run_exp186
from exp187_physics_text_boundary_alignment import run_exp187
from exp188_ghost_line_breaks_vorlage_scan import run_exp188
from exp189_semantic_prior_slot_decoder import run_exp189
from exp190_chromatic_ghost_contacts import run_exp190
from exp191_highpass_rebinding_forensics import run_exp191
from exp192_degree_preserving_pmi_showdown import run_exp192
from exp193_timm_plus_reset_adversarial_duel import run_exp193
from exp194_adversarial_forgery_audit import run_exp194
from exp195_full_highpass_ghost_scan import run_exp195
from exp196_cross_corpus_3way_paradox import run_exp196
from exp197_paradox_anatomy_and_3of3_solver import run_exp197
from exp198_sinkhorn_mnn_ghost_contacts import run_exp198
from exp199_decipherment_paradigm_and_scribe_invariance import run_exp199
from exp200_peeled_core_multilingual_decipherment import run_exp200
from exp201_zodiac_month_crib_phonetic_attack import run_exp201
from exp202_hps_triad_ingredient_dossier import run_exp202
from exp203_zodiac_latin_month_deep_audit import run_exp203
from exp204_multicue_anchored_decipherment_solver import run_exp204
from exp205_hps_top25_visual_botanical_alignment import run_exp205
from exp206_syllabic_ligature_decipherment_probe import run_exp206
from exp207_galenic_humoral_antipmi_grid import run_exp207
from exp208_multicue_crib_phase_transition import run_exp208
from exp209_scribe1_opposition_spectral_dissection import run_exp209
from exp210_golden_pmi_hub_top15_dossier import run_exp210
from exp211_full_corpus_block_syllable_qap import run_exp211
from exp212_axis2_cross_section_blind_transfer import run_exp212
from exp213_golden_hub_role_anatomy import run_exp213
from exp214_external_keys_and_homophonic_multiscript_showdown import run_exp214
from exp215_sorted_letter_anagram_cipher_audit import run_exp215
from exp216_renaissance_nomenclator_cipher_test import run_exp216
from exp217_12cipher_elimination_scorecard import run_exp217
from exp218_final_2class_nomenclator_vs_notation_showdown import run_exp218
from exp219_nomenclator_word_graphlet_attack import run_exp219
from exp220_nomenclator_crib_targets_dossier import run_exp220
from exp221_function_word_nomenclator_attack import run_exp221
from exp222_herbal_line1_plant_name_extractor import run_exp222
from exp223_preposition_fused_nomenclator_test import run_exp223
from exp224_prefix_preposition_alignment_attack import run_exp224
from exp225_fused_nomenclator_graduation_audit import run_exp225
from exp226_prepositional_government_prefix_suffix import run_exp226
from exp227_circumfix_inventory_and_replication import run_exp227
from exp228_compact_circumfix_nomenclator_v2 import run_exp228
from exp229_circumfix_functional_dissection import run_exp229
from exp230_currier_b_edy_replacement_map import run_exp230
from exp231_rigid_phonotactic_nomenclator_v3 import run_exp231
from exp232_circumfix_paradigm_export import run_exp232
from exp233_currier_ab_unified_normalization_test import run_exp233
from exp234_calibrated_nomenclator_v4_showdown import run_exp234
from exp235_unified_235exp_preprint_audit import run_exp235
from exp236_pareto_breakthrough_nomenclator_v5 import run_exp236
from exp237_normalized_ab_cross_dialect_crib_attack import run_exp237
from exp238_quire20_recipe_template_and_csv import run_exp238
from exp239_q20_recipe_zone_latin_alignment import run_exp239
from exp240_circumfix_case_paradigm_inversion import run_exp240
from exp241_anchored_q20_recipe_avalanche_test import run_exp241
from exp242_zero_leakage_odd_even_avalanche_audit import run_exp242
from exp243_circumfix_causal_anatomy_phonotactic_vs_topic import run_exp243
from exp244_pure_root_multilingual_network_showdown import run_exp244
from exp245_root_internal_allomorph_homophone_discovery import run_exp245
from exp246_skeleton_root_5language_showdown import run_exp246
from exp247_skeleton_lexicon_size_and_top50_dossier import run_exp247
from exp248_stage2_root_topic_and_ab_validation import run_exp248
from exp249_stage2_triple_decipherment_attack import run_exp249
from exp250_250exp_golden_stage2_crib_dossier import run_exp250
from exp251_stage2_phrase_collocation_and_dosage_audit import run_exp251
from exp252_balneo_recipes_liquid_bridge_cribs import run_exp252
from exp253_stage2_network_nomenclator_vs_notation_verdict import run_exp253
from exp254_syllable_abbreviation_block_lm_decoder import run_exp254
from exp255_rosetta_4domain_csp_recipe_decoder import run_exp255
from exp256_pmi_gap_homophone_polysemy_diagnostic import run_exp256
from exp257_rosetta_codebook_inversion_vs_latin import run_exp257
from exp258_pharma_jar_to_herbal_folio_1to1_cribs import run_exp258
from exp259_nn_cosine_symmetry_language_vs_lookup_table import run_exp259
from exp260_rank3_svd_axes_complete_anatomy import run_exp260
from exp261_3to4_slot_record_grammar_and_line_decoder import run_exp261
from exp262_pharma_labels_on_3axes_and_4slots import run_exp262
from exp263_folio_level_topic_cooccurrence_vs_macer import run_exp263
from exp264_line_transposition_vs_bulleted_list_verdict import run_exp264
from exp265_margin_anchor_closed_set_vs_latin_frames import run_exp265
from exp266_folio_topic_graph_qap_vs_macer import run_exp266
from exp267_line_internal_transposition_key_audit import run_exp267
from exp268_folio_topic_clustering_and_herbal_subtopics import run_exp268
from exp269_herbalA_3subtopics_vs_visual_and_quire_features import run_exp269
from exp270_3cue_anchored_folio_graph_qap import run_exp270
from exp271_zodiac_4seasons_vs_body_stage2_roots import run_exp271
from exp272_near_duplicate_lines_and_recipe_variants import run_exp272
from exp273_multilingual_folio_graph_qap_showdown import run_exp273
from exp274_external_script_and_key_folios_audit import run_exp274
from exp275_parallel_lines_affix_swap_grammar import run_exp275
from exp276_f57v_4ring_cipher_wheel_audit import run_exp276
from exp277_bencao_vs_shennong_macer_celsus_genre_control import run_exp277
from exp278_f57v_13glyph_key_and_suffix_allomorph_verdict import run_exp278
from exp279_concrete_botanical_folio_crib_attack import run_exp279
from exp280_plaintext_existence_3way_verdict import run_exp280
from exp281_taxonomic_code_factorability_decomposition import run_exp281
from exp282_prefix_x_suffix_taxonomic_table_atlas import run_exp282
from exp283_taxonomic_prefix_semantic_coherence_test import run_exp283
from exp284_suffix_classifier_topic_and_label_anatomy import run_exp284
from exp285_same_root_minimal_pair_classifier_grammar import run_exp285
from exp286_prefix_x_suffix_taxonomic_hierarchy_and_block_code import run_exp286
from exp287_block1_operator_and_block0_object_process_grammar import run_exp287
from exp288_routeA_astronomical_zodiac_f57v_f116v_anchor_hunt import run_exp288
from exp289_routeB_historical_taxonomic_and_multilingual_crib_propagation import run_exp289
from exp290_f57v_ring3_vs_zodiac_12signs_dissection import run_exp290
from exp291_shennong_catalog_propagation_anatomy_and_latin_catalog_control import run_exp291
from exp292_block0_block1_syntax_mdl_compression_and_290_milestone import run_exp292
from exp293_stage2_root_internal_semantic_classifier_test import run_exp293
from exp294_gallows_4letters_ktpf_functional_dissection import run_exp294
from exp295_3layer_hierarchy_prefix_root_suffix_information_tree import run_exp295
from exp296_vowel_eoa_minimal_pair_semantic_coordinates import run_exp296
from exp297_root_final_classifier_atlas_and_5slot_codebook import run_exp297
from exp298_zero_dictionary_5slot_code_folio_classifier import run_exp298
from exp299_zero_dict_28slot_vs_natural_latin_3genre_control import run_exp299
from exp300_300exp_milestone_5slot_code_decoder_and_structural_translation import run_exp300
from exp301_5slot_code_vs_residual_root_id_information_budget import run_exp301
from exp302_balneo_visual_water_nymphs_vs_5slot_code import run_exp302
from exp303_pharma_jar_plant_counts_vs_5slot_code import run_exp303
from exp304_semitic_templatic_vs_apriori_taxonomic_5slot_showdown import run_exp304
from exp305_all_label_types_5slot_physical_taxonomy import run_exp305
from exp306_physical_label_to_prose_and_recipe_tracking import run_exp306
from exp307_historical_wilkins_and_pharmacopoeia_code_showdown import run_exp307
from exp308_pharma_jar_lc_compound_decomposition_test import run_exp308
from exp309_pharma_lf_shelf_row_position_and_jar_proximity import run_exp309
from exp310_celestial_stars_ls_vs_zodiac_lz_confound_controlled_audit import run_exp310
from exp311_po_stripped_label_root_to_ring_and_prose_matching import run_exp311
from exp312_pharma_top_shelf_ingredients_in_quire20_recipes import run_exp312
from exp313_90fig_milestone_unified_5slot_physical_functional_rulebook import run_exp313
from exp314_within_5slot_residual_0657bits_anatomy import run_exp314
from exp315_quire20_starred_recipe_4element_flow_grammar import run_exp315
from exp316_residual_id_burstiness_and_local_topic_vs_latin import run_exp316
from exp317_5slot_sequence_phrase_burstiness_within_recipes import run_exp317
from exp318_quire20_239_recipes_unsupervised_5slot_clustering import run_exp318
from exp319_herbal_128folios_to_quire20_recipe_archetypes_matching import run_exp319
from exp320_320exp_milestone_q20_archetypes_structure_and_gallows import run_exp320
from exp321_herbal_archetypes_vs_16d_botanical_visual_features import run_exp321
from exp322_q20_3archetypes_structural_translation_catalog_csv import run_exp322
from exp323_scribe1_herbal_root_canopy_quire_controlled_verdict import run_exp323
from exp324_5slot_hypothetical_meaning_table_blind_consistency_test import run_exp324
from exp325_raimundus_lullus_ars_magna_combinatorial_wheel_showdown import run_exp325
from exp326_marginal_month_names_and_f116v_anchor_5slot_bridge import run_exp326
from exp327_zodiac_12month_seasonal_slot_drivers_and_humoral_axes import run_exp327
from exp328_herbal_root_vs_canopy_slot_drivers_and_pharma_bridge import run_exp328
from exp329_calibrated_lullian_wheel_5d_victory_and_f57v_ring_map import run_exp329
from exp330_zodiac_warm_cold_vowel_axis_cross_section_and_humoral_test import run_exp330
from exp331_herbal_t_root_markers_blind_pharma_lf_cross_validation import run_exp331
from exp332_f57v_4ring_volvelle_combinatorial_generation_test import run_exp332
from exp333_currier_a_vs_b_5slot_conversion_table_and_herbal_b_visual_audit import run_exp333
from exp334_zodiac_12month_trajectory_and_within_month_decan_vowel_audit import run_exp334
from exp335_f57v_ring3_17char_periodicity_vs_zodiac_lz_direct_mapping import run_exp335
from exp336_zodiac_solstice_flip_labels_vs_rings_confound_control import run_exp336
from exp337_f57v_4x13_motif_vs_all_circular_diagrams import run_exp337
from exp338_ab_unified_ol_or_edy_roots_vs_latin_alignment import run_exp338
from exp339_zodiac_lz_a_vs_e_minimal_pairs_and_slot_template_anatomy import run_exp339
from exp340_340exp_milestone_zodiac_warm_cold_bridge_to_herbal_and_q20 import run_exp340
from exp341_unified_verified_5slot_meaning_atlas_csv import run_exp341
from exp342_zodiac_12signs_nymph_root_sharing_and_cross_month_network import run_exp342
from exp343_medieval_4humors_7planets_12signs_llull9_information_match import run_exp343
from exp344_100fig_milestone_full_manuscript_5slot_decoder_audit import run_exp344
from exp345_zodiac_140_peeled_roots_recurrent_calendar_rules import run_exp345
from exp346_herbalA_remaining_slots_vs_16d_visual_anatomy_ctrl import run_exp346
from exp347_balneo_20folios_hidden_subclusters_and_sequential_structure import run_exp347
from exp348_balneo_6locked_slots_vs_16d_visual_and_bifolium_structure import run_exp348
from exp349_zodiac_va_ve_minimal_pairs_positional_and_cross_section_semantics import run_exp349
from exp350_q20_star_paragraphs_autonomous_recipe_templates_and_zone_grammar import run_exp350
from exp351_va_ve_linefinal_law_vs_zodiac_solstice_reconciliation import run_exp351
from exp352_q20_ingredient_echo_vs_authentic_latin_recipe_positive_controls import run_exp352
from exp353_cross_section_3zone_grammar_and_paragraph_echo_herbalA_balneo_q20 import run_exp353
from exp354_q20_paragraph_echo_5slot_factor_ablation import run_exp354
from exp355_q20_top_repeating_surface_words_cross_section_reverse_map import run_exp355
from exp356_balneo_paragraph_root_echo_and_bifolium_blue_water_coupling import run_exp356
from exp357_route1_medieval_galenic_and_calendrical_crib_triangulation import run_exp357
from exp358_route1_5slot_vocabulary_compression_and_ab_crib_dictionary import run_exp358
from exp359_route2_meaningful_code_vs_nonsemantic_generator_showdown import run_exp359
from exp360_360exp_milestone_5dial_compositional_independence_and_capacity import run_exp360
from exp361_compositional_5dial_structural_decoding_of_real_pages import run_exp361
from exp362_residual_semantic_information_beyond_5dials_stress_test import run_exp362
from exp363_folio_level_6th_layer_causal_sufficiency_across_all_sections import run_exp363
from exp364_f57v_4ring_wheel_vs_5dial_orthogonality_and_slot_mapping import run_exp364
from exp365_blind_5dial_decoder_full_manuscript_pharma_cosmo_astro_map import run_exp365
from exp366_balneo_6th_layer_sub5slot_variant_anatomy import run_exp366
from exp367_herbalA_95folios_5slot_shared_pairs_visual_vs_quire_control import run_exp367
from exp368_7section_solstice_polarity_line_medial_only_confound_control import run_exp368
from exp369_5dial_entropy_allocation_vs_historical_schemas import run_exp369
from exp370_370exp_milestone_full_ms_226folio_5dial_anomaly_and_key_scanner import run_exp370
from exp371_f1r_rosettes_f85v2_and_f116v_5dial_decoding_profile import run_exp371
from exp372_f66r_margin_key_column_vs_body_prose_index_audit import run_exp372
from exp373_all_sections_same_page_labels_vs_prose_5dial_dissociation import run_exp373
from exp374_110fig_milestone_top_anomalous_folios_f3r_f4r_f65v_anatomy import run_exp374
from exp375_f3r_interior_m_anomaly_and_all_ms408_interior_m_audit import run_exp375
from exp376_cross_section_bi_register_pages_and_currierAB_bridge_audit import run_exp376
from exp377_5dial_bigram_transition_grammar_and_markov_predictability import run_exp377
from exp378_5dial_s_to_p_and_s_to_g_exact_syntax_transition_rules import run_exp378
from exp379_5dial_vs_latin_25pair_syntax_wrap_reset_contrast import run_exp379
from exp380_380exp_milestone_unified_5dial_grammar_mdl_and_perplexity_audit import run_exp380
from exp381_5dial_residual_entropy_decomposition_by_dial_and_section import run_exp381
from exp382_5dial_minimal_pair_semantic_contrast_atlas import run_exp382
from exp383_syntax_controlled_high_pmi_5dial_phrase_and_idiom_atlas import run_exp383
from exp384_syntax_residual_idioms_positional_and_zone_anatomy import run_exp384
from exp385_prefix_12values_complete_semantic_and_functional_atlas import run_exp385
from exp386_trigram_5dial_idioms_beyond_bigram_markov_audit import run_exp386
from exp387_routeA_real_medieval_latin_5attribute_code_collision import run_exp387
from exp388_routeB_external_physical_anchors_pharma_zodiac_f116v import run_exp388
from exp389_routeC_untested_encodings_abjad_abbrev_grid_pinyin_collision import run_exp389
from exp390_390exp_milestone_rf_lookup_table_reverse_engineering import run_exp390
from exp391_table_bound_5col_latin_encoder_d5d_closure_test import run_exp391
from exp392_table_bound_5col_encoder_invertibility_and_decipherability import run_exp392
from exp393_option1_5dial_code_to_latin_5attr_code_direct_matching import run_exp393
from exp394_option2_medieval_german_and_occitan_5dial_collision import run_exp394
from exp395_option3_fullpage_structural_table_decoding_f75r_f107r import run_exp395
from exp396_paleographic_cappelli_glyph_shape_to_function_audit import run_exp396
from exp397_glyph_stroke_complexity_zipf_ergonomics_vs_latin import run_exp397
from exp398_circa_instans_antidotarium_slot_structure_vs_q20 import run_exp398
from exp399_full_codex_224folio_operational_table_atlas_csv import run_exp399
from exp400_400exp_milestone_grand_synthesis_and_decipherment_boundary import run_exp400
from exp401_cappelli_direct_expansion_lexical_hit_test import run_exp401
from exp402_cappelli_expansion_on_zodiac_pharma_f116v_anchors import run_exp402
from exp403_cappelli_shape_vs_phonetic_double_dissociation import run_exp403
from exp404_cappelli_bigram_225cell_driver_dissection import run_exp404
from exp405_multichar_ligature_and_syllable_cappelli_expansion import run_exp405
from exp406_vowel_elided_abjad_and_consonantal_skeleton_latin_test import run_exp406
from exp407_transposition_reversal_anagram_cappelli_test import run_exp407
from exp408_strictly_bijective_mcmc_cipher_solver_3languages import run_exp408
from exp409_cappelli_interior_bigram_language_family_fingerprint import run_exp409
from exp410_410exp_milestone_polyalphabetic_alberti_ioc_and_pos_mcmc import run_exp410
from exp411_homophonic_15c_italian_cipher_clustering_and_solver import run_exp411
from exp412_5dial_taxonomic_hierarchy_vs_medieval_pharmacopoeia_tree import run_exp412
from exp413_steganographic_null_char_stripping_cipher_test import run_exp413
from exp414_cardan_grille_and_periodic_extraction_stego_test import run_exp414
from exp415_untested_language_families_phonotactic_collision import run_exp415
from exp416_q20_3zone_idioms_vs_medieval_latin_recipe_phrases import run_exp416
from exp417_currier_ab_deterministic_5dial_conversion_table import run_exp417
from exp418_codex_wide_top10_rosetta_candidate_folios_ranking import run_exp418
from exp419_rosetta_top4_folios_label_to_prose_exact_bridge_anatomy import run_exp419
from exp420_420exp_milestone_f49v_and_f66r_margin_key_codex_index_audit import run_exp420
from exp421_pharma_f99v_f99r_jar_and_plant_label_to_q20_recipe_trace import run_exp421
from exp422_pharma_lf_48words_q20_syntactic_neighbor_verbs import run_exp422
from exp423_herbal_pharma_q20_3section_triangle_bridge import run_exp423
from exp424_pharma_lc_jar_14words_vs_lf_plant_122words_anatomy import run_exp424
from exp425_3section_38words_tfidf_localization_vs_function_words import run_exp425
from exp426_pharma_lf_shelf_tier_vs_herbal_visual_root_canopy import run_exp426
from exp427_q20_recipe_two_channel_process_vs_ingredient_alternation import run_exp427
from exp428_q20_mat_lf_words_vs_herbal_16d_visual_profiles import run_exp428
from exp429_q20_proc_subclasses_paragraph_phase_staging import run_exp429
from exp430_pharma_same_shelf_lf_cooccurrence_on_herbal_folios import run_exp430
from audit_fdr_and_checksums import run_fdr_and_integrity_audit
from build_github_pages_viewer import build_viewer
from exp1_official_naibbe_cryptanalysis import run_exp1
from exp2_syllable_and_contraction_test import run_exp2
from generate_figures import generate_figures
from sync_paper_numbers import sync_paper_numbers


def main():
    parser = argparse.ArgumentParser(description="Voynich MS 408 Reproducibility Suite (v15.9.0 — 430 Experiments, 129 Figures)")
    parser.add_argument(
        "--fast-structural-only",
        action="store_true",
        help="Run structural experiments from scratch and reuse cached cryptanalytic solver JSONs (exp1, exp2, exp24).",
    )
    parser.add_argument(
        "--ci-fast",
        action="store_true",
        help="Fast CI mode (~2–3 min): execute core structural + exp119–exp304 + FDR audit + 87 figures + viewer/paper sync from scratch.",
    )
    args = parser.parse_args()

    def _cached(fname: str):
        return json.loads((ROOT / "results" / fname).read_text(encoding="utf-8"))

    t0 = time.time()
    print("=" * 88)
    print("VOYNICH MANUSCRIPT (MS 408) — 304-EXPERIMENT REPRODUCIBILITY SUITE (v12.1.0)")
    print("=" * 88)

    r3 = run_exp3()
    r4 = run_exp4()
    r5 = run_exp5()
    r6 = run_exp6()
    r7 = run_exp7()
    r8 = run_exp8()
    r9 = run_exp9()
    r10 = run_exp10()
    r11 = run_exp11()
    r12 = run_exp12()
    r13 = run_exp13()
    r14 = run_exp14()
    r15 = run_exp15()
    r16 = _cached("exp16_structural_fingerprints.json") if args.ci_fast else run_exp16()
    r17 = _cached("exp17_cross_line_priming.json") if args.ci_fast else run_exp17()
    r18 = _cached("exp18_paragraph_and_burstiness.json") if args.ci_fast else run_exp18()
    r19 = run_exp19()
    r20 = run_exp20()
    r21 = _cached("exp21_multiscale_generator_and_capacity.json") if args.ci_fast else run_exp21()
    r22 = run_exp22()
    r23 = run_exp23()
    r25 = run_exp25()
    r26 = run_exp26()
    r27 = run_exp27()
    r28 = _cached("exp28_codebook_topology.json") if args.ci_fast else run_exp28()
    r29 = _cached("exp29_self_citation_vs_topology.json") if args.ci_fast else run_exp29()
    r30 = run_exp30()
    r31 = run_exp31()
    r32 = run_exp32()
    r33 = run_exp33()
    r34 = run_exp34()
    r35 = _cached("exp35_root_syntax_and_arrow.json") if args.ci_fast else run_exp35()
    r36 = _cached("exp36_supra_domino_idioms.json") if args.ci_fast else run_exp36()
    r37 = _cached("exp37_formulaic_and_11gate.json") if args.ci_fast else run_exp37()
    r38 = run_exp38()
    r39 = run_exp39()
    r40 = run_exp40()
    r41 = _cached("exp41_thirteen_gate_showdown.json") if args.ci_fast else run_exp41()
    r42 = run_exp42()
    r43 = _cached("exp43_denovo_14gate.json") if args.ci_fast else run_exp43()
    r44 = run_exp44()
    r45 = _cached("exp45_page_continuity_and_leaderboard.json") if args.ci_fast else run_exp45()
    r46 = _cached("exp46_calibrated_denovo_14d.json") if args.ci_fast else run_exp46()
    r47 = run_exp47()
    r48 = run_exp48()
    r49 = _cached("exp49_lossless_slot_cipher_14gate.json") if args.ci_fast else run_exp49()
    r50 = run_exp50()
    r51 = _cached("exp51_adversarial_critic_and_mahalanobis.json") if args.ci_fast else run_exp51()
    r52 = run_exp52()
    r53 = run_exp53()
    r54 = _cached("exp54_compact_17gate_rematch.json") if args.ci_fast else run_exp54()
    r55 = _cached("exp55_nonlinear_compression_audit.json") if args.ci_fast else run_exp55()
    r56 = run_exp56()
    r57 = run_exp57()
    r58 = run_exp58()
    r59 = run_exp59()
    r60 = run_exp60()
    r61 = run_exp61()
    r62 = _cached("exp62_formulaic_controls_and_quire_cv.json") if args.ci_fast else run_exp62()
    r63 = _cached("exp63_gate18_and_split_codex_auroc.json") if args.ci_fast else run_exp63()
    r64 = run_exp64()
    r65 = run_exp65()
    r66 = _cached("exp66_tiebreaker_and_latent_hmm.json") if args.ci_fast else run_exp66()
    r67 = run_exp67()
    r68 = run_exp68()
    r69 = run_exp69()
    r70 = run_exp70()
    r71 = run_exp71()
    r72 = _cached("exp72_hmm_mdl_and_stability.json") if args.ci_fast else run_exp72()
    r73 = _cached("exp73_zeroshot_oov_slot_prediction.json") if args.ci_fast else run_exp73()
    r74 = run_exp74()
    r75 = _cached("exp75_stem_taxonomy_and_lexicon.json") if args.ci_fast else run_exp75()
    r76 = _cached("exp76_medieval_and_identifiability_ceiling.json") if args.ci_fast else run_exp76()
    r77 = run_exp77()
    r78 = _cached("exp78_segmentation_marginalization.json") if args.ci_fast else run_exp78()
    r79 = _cached("exp79_holdout_19gate_and_perplexity.json") if args.ci_fast else run_exp79()
    r80 = _cached("exp80_lexicon_stability_and_minimal_rules.json") if args.ci_fast else run_exp80()
    r81 = _cached("exp81_quire20_drift_decomposition.json") if args.ci_fast else run_exp81()
    r82 = _cached("exp82_relational_and_one_root_challenge.json") if args.ci_fast else run_exp82()
    r83 = _cached("exp83_cross_corpus_pharmacopoeia_graphs.json") if args.ci_fast else run_exp83()
    r84 = _cached("exp84_ary_discrimination_and_hypothesis_ledger.json") if args.ci_fast else run_exp84()
    r85 = _cached("exp85_scribe_drift_and_inverse_vision.json") if args.ci_fast else run_exp85()
    r86 = _cached("exp86_dante_sparsity_substitutability_and_allomorphy.json") if args.ci_fast else run_exp86()
    r87 = _cached("exp87_blind_folio_content_prediction.json") if args.ci_fast else run_exp87()
    r88 = _cached("exp88_decipherability_information_budget.json") if args.ci_fast else run_exp88()
    r89 = _cached("exp89_synonymy_vs_polysemy_strata.json") if args.ci_fast else run_exp89()
    r90 = _cached("exp90_semantic_generative_comparison.json") if args.ci_fast else run_exp90()
    r91 = _cached("exp91_macer_frozen_and_line_controls.json") if args.ci_fast else run_exp91()
    r92 = _cached("exp92_label_prose_system_and_ary_aly.json") if args.ci_fast else run_exp92()
    r93 = _cached("exp93_scribe1_chronology_and_visual_twins.json") if args.ci_fast else run_exp93()
    r94 = _cached("exp94_interior_omp_and_contrastive_pairs.json") if args.ci_fast else run_exp94()
    r95 = _cached("exp95_stem_network_and_continuum_audit.json") if args.ci_fast else run_exp95()
    r96 = _cached("exp96_zodiac_anchors_and_ary_5hypotheses.json") if args.ci_fast else run_exp96()
    r97 = _cached("exp97_subclause_viterbi_and_word_order.json") if args.ci_fast else run_exp97()
    r98 = _cached("exp98_vault_holdout_and_4model_synthesis.json") if args.ci_fast else run_exp98()
    r99 = _cached("exp99_human_rule_card_challenge.json") if args.ci_fast else run_exp99()
    r100 = _cached("exp100_exemplar_folio_structural_reading.json") if args.ci_fast else run_exp100()
    r101 = _cached("exp101_ary_aly_blind_terminator_challenge.json") if args.ci_fast else run_exp101()
    r102 = _cached("exp102_substem_2d_axes_and_differential_semantics.json") if args.ci_fast else run_exp102()
    r103 = _cached("exp103_local_diagram_topology.json") if args.ci_fast else run_exp103()
    r104 = _cached("exp104_internal_rosetta_plant_twins.json") if args.ci_fast else run_exp104()
    r105 = _cached("exp105_process_forensics_and_slips.json") if args.ci_fast else run_exp105()
    r106 = _cached("exp106_cipher_family_fingerprinting.json") if args.ci_fast else run_exp106()
    r107 = _cached("exp107_crib_propagation_and_botanical_ids.json") if args.ci_fast else run_exp107()
    r108 = _cached("exp108_reading_order_and_brier_tournament.json") if args.ci_fast else run_exp108()
    r109 = _cached("exp109_mdl_primitive_alphabet_and_neural_lm.json") if args.ci_fast else run_exp109()
    r110 = _cached("exp110_ink_dip_and_surprisal_sync.json") if args.ci_fast else run_exp110()
    r111 = _cached("exp111_blind_organ_counts_and_layout.json") if args.ci_fast else run_exp111()
    r112 = _cached("exp112_number_anchors_zodiac_slots.json") if args.ci_fast else run_exp112()
    r113 = _cached("exp113_end_to_end_encrypted_macer.json") if args.ci_fast else run_exp113()
    r114 = _cached("exp114_vorlage_periodicity_and_scribe_maps.json") if args.ci_fast else run_exp114()
    r115 = _cached("exp115_transformer_vs_m3_residual.json") if args.ci_fast else run_exp115()
    r116 = _cached("exp116_within_subclause_arrow.json") if args.ci_fast else run_exp116()
    r117 = _cached("exp117_historical_record_formats_and_asemic.json") if args.ci_fast else run_exp117()
    r118 = _cached("exp118_crib_screening_calibration.json") if args.ci_fast else run_exp118()
    r119 = run_exp119()
    r120 = run_exp120()
    r121 = run_exp121()
    r122 = run_exp122()
    r123 = run_exp123()
    r124 = run_exp124()
    r125 = run_exp125()
    r126 = run_exp126()
    r127 = run_exp127()
    r128 = run_exp128()
    r129 = run_exp129()
    r130 = run_exp130()
    r131 = run_exp131()
    r132 = run_exp132()
    r133 = run_exp133()
    r134 = run_exp134()
    r135 = run_exp135()
    r136 = run_exp136()
    r137 = run_exp137()
    r138 = run_exp138()
    r139 = run_exp139()
    r140 = run_exp140()
    r141 = run_exp141()
    r142 = run_exp142()
    r143 = run_exp143()
    r144 = run_exp144()
    r145 = run_exp145()
    r146 = run_exp146()
    r147 = run_exp147()
    r148 = run_exp148()
    r149 = run_exp149()
    r150 = run_exp150()
    r151 = run_exp151()
    r152 = run_exp152()
    r153 = run_exp153()
    r154 = run_exp154()
    r155 = run_exp155()
    r156 = run_exp156()
    r157 = run_exp157()
    r158 = run_exp158()
    r159 = run_exp159()
    r160 = run_exp160()
    r161 = run_exp161()
    r162 = run_exp162()
    r163 = run_exp163()
    r164 = run_exp164()
    r165 = run_exp165()
    r166 = run_exp166()
    r167 = run_exp167()
    r168 = run_exp168()
    r169 = run_exp169()
    r170 = run_exp170()
    r171 = run_exp171()
    r172 = run_exp172()
    r173 = run_exp173()
    r174 = run_exp174()
    r175 = run_exp175()
    r176 = run_exp176()
    r177 = run_exp177()
    r178 = run_exp178()
    r179 = run_exp179()
    r180 = run_exp180()
    r181 = run_exp181()
    r182 = run_exp182()
    r183 = run_exp183()
    r184 = run_exp184()
    r185 = run_exp185()
    r186 = run_exp186()
    r187 = run_exp187()
    r188 = run_exp188()
    r189 = run_exp189()
    r190 = run_exp190()
    r191 = run_exp191()
    r192 = run_exp192()
    r193 = run_exp193()
    r194 = run_exp194()
    r195 = run_exp195()
    r196 = run_exp196()
    r197 = run_exp197()
    r198 = run_exp198()
    r199 = run_exp199()
    r200 = run_exp200()
    r201 = run_exp201()
    r202 = run_exp202()
    r203 = run_exp203()
    r204 = run_exp204()
    r205 = run_exp205()
    r206 = run_exp206()
    r207 = run_exp207()
    r208 = run_exp208()
    r209 = run_exp209()
    r210 = run_exp210()
    r211 = run_exp211()
    r212 = run_exp212()
    r213 = run_exp213()
    r214 = run_exp214()
    r215 = run_exp215()
    r216 = run_exp216()
    r217 = run_exp217()
    r218 = run_exp218()
    r219 = run_exp219()
    r220 = run_exp220()
    r221 = run_exp221()
    r222 = run_exp222()
    r223 = run_exp223()
    r224 = run_exp224()
    r225 = run_exp225()
    r226 = run_exp226()
    r227 = run_exp227()
    r228 = run_exp228()
    r229 = run_exp229()
    r230 = run_exp230()
    r231 = run_exp231()
    r232 = run_exp232()
    r233 = run_exp233()
    r234 = run_exp234()
    r235 = run_exp235()
    r236 = run_exp236()
    r237 = run_exp237()
    r238 = run_exp238()
    r239 = run_exp239()
    r240 = run_exp240()
    r241 = run_exp241()
    r242 = run_exp242()
    r243 = run_exp243()
    r244 = run_exp244()
    r245 = run_exp245()
    r246 = run_exp246()
    r247 = run_exp247()
    r248 = run_exp248()
    r249 = run_exp249()
    r250 = run_exp250()
    r251 = run_exp251()
    r252 = run_exp252()
    r253 = run_exp253()
    r254 = run_exp254()
    r255 = run_exp255()
    r256 = run_exp256()
    r257 = run_exp257()
    r258 = run_exp258()
    r259 = run_exp259()
    r260 = run_exp260()
    r261 = run_exp261()
    r262 = run_exp262()
    r263 = run_exp263()
    r264 = run_exp264()
    r265 = run_exp265()
    r266 = run_exp266()
    r267 = run_exp267()
    r268 = run_exp268()
    r269 = run_exp269()
    r270 = run_exp270()
    r271 = run_exp271()
    r272 = run_exp272()
    r273 = run_exp273()
    r274 = run_exp274()
    r275 = run_exp275()
    r276 = run_exp276()
    r277 = run_exp277()
    r278 = run_exp278()
    r279 = run_exp279()
    r280 = run_exp280()
    r281 = run_exp281()
    r282 = run_exp282()
    r283 = run_exp283()
    r284 = run_exp284()
    r285 = run_exp285()
    r286 = run_exp286()
    r287 = run_exp287()
    r288 = run_exp288()
    r289 = run_exp289()
    r290 = run_exp290()
    r291 = run_exp291()
    r292 = run_exp292()
    r293 = run_exp293()
    r294 = run_exp294()
    r295 = run_exp295()
    r296 = run_exp296()
    r297 = run_exp297()
    r298 = run_exp298()
    r299 = run_exp299()
    r300 = run_exp300()
    r301 = run_exp301()
    r302 = run_exp302()
    r303 = run_exp303()
    r304 = run_exp304()
    r305 = run_exp305()
    r306 = run_exp306()
    r307 = run_exp307()
    r308 = run_exp308()
    r309 = run_exp309()
    r310 = run_exp310()
    r311 = run_exp311()
    r312 = run_exp312()
    r313 = run_exp313()
    r314 = run_exp314()
    r315 = run_exp315()
    r316 = run_exp316()
    r317 = run_exp317()
    r318 = run_exp318()
    r319 = run_exp319()
    r320 = run_exp320()
    r321 = run_exp321()
    r322 = run_exp322()
    r323 = run_exp323()
    r324 = run_exp324()
    r325 = run_exp325()
    r326 = run_exp326()
    r327 = run_exp327()
    r328 = run_exp328()
    r329 = run_exp329()
    r330 = run_exp330()
    r331 = run_exp331()
    r332 = run_exp332()
    r333 = run_exp333()
    r334 = run_exp334()
    r335 = run_exp335()
    r336 = run_exp336()
    r337 = run_exp337()
    r338 = run_exp338()
    r339 = run_exp339()
    r340 = run_exp340()
    r341 = run_exp341()
    r342 = run_exp342()
    r343 = run_exp343()
    r344 = run_exp344()
    r345 = run_exp345()
    r346 = run_exp346()
    r347 = run_exp347()
    r348 = run_exp348()
    r349 = run_exp349()
    r350 = run_exp350()
    r351 = run_exp351()
    r352 = run_exp352()
    r353 = run_exp353()
    r354 = run_exp354()
    r355 = run_exp355()
    r356 = run_exp356()
    r357 = run_exp357()
    r358 = run_exp358()
    r359 = run_exp359()
    r360 = run_exp360()
    r361 = run_exp361()
    r362 = run_exp362()
    r363 = run_exp363()
    r364 = run_exp364()
    r365 = run_exp365()
    r366 = run_exp366()
    r367 = run_exp367()
    r368 = run_exp368()
    r369 = run_exp369()
    r370 = run_exp370()
    r371 = run_exp371()
    r372 = run_exp372()
    r373 = run_exp373()
    r374 = run_exp374()
    r375 = run_exp375()
    r376 = run_exp376()
    r377 = run_exp377()
    r378 = run_exp378()
    r379 = run_exp379()
    r380 = run_exp380()
    r381 = run_exp381()
    r382 = run_exp382()
    r383 = run_exp383()
    r384 = run_exp384()
    r385 = run_exp385()
    r386 = run_exp386()
    r387 = run_exp387()
    r388 = run_exp388()
    r389 = run_exp389()
    r390 = run_exp390()
    r391 = run_exp391()
    r392 = run_exp392()
    r393 = run_exp393()
    r394 = run_exp394()
    r395 = run_exp395()
    r396 = run_exp396()
    r397 = run_exp397()
    r398 = run_exp398()
    r399 = run_exp399()
    r400 = run_exp400()
    r401 = run_exp401()
    r402 = run_exp402()
    r403 = run_exp403()
    r404 = run_exp404()
    r405 = run_exp405()
    r406 = run_exp406()
    r407 = run_exp407()
    r408 = run_exp408()
    r409 = run_exp409()
    r410 = run_exp410()
    r411 = run_exp411()
    r412 = run_exp412()
    r413 = run_exp413()
    r414 = run_exp414()
    r415 = run_exp415()
    r416 = run_exp416()
    r417 = run_exp417()
    r418 = run_exp418()
    r419 = run_exp419()
    r420 = run_exp420()
    r421 = run_exp421()
    r422 = run_exp422()
    r423 = run_exp423()
    r424 = run_exp424()
    r425 = run_exp425()
    r426 = run_exp426()
    r427 = run_exp427()
    r428 = run_exp428()
    r429 = run_exp429()
    r430 = run_exp430()

    if args.fast_structural_only or args.ci_fast:
        r1 = _cached("exp1_official_naibbe.json")["results"]
        r2 = _cached("exp2_syllable_and_contraction.json")["results"]
        r24 = _cached("exp24_two_stage_keyless_solver.json")
    else:
        r1 = run_exp1()
        r2 = run_exp2()
        r24 = run_exp24()

    fdr_audit = run_fdr_and_integrity_audit()
    sync_benchmark()
    sync_paper_numbers()
    build_viewer()

    manifest = {
        "version": "15.9.0",
        "mode": "ci_fast_verified" if args.ci_fast else ("fast_structural_cached_cryptanalysis" if args.ci_fast is False and args.fast_structural_only else "full_from_scratch"),
        "runtime_sec": round(time.time() - t0, 1),
        "headline_summary": {
            "exp1_greshko_pliny_cov_pct": r1["PosCtrl_GreshkoOfficial_Pliny_Latin"]["lex5_cov_pct"],
            "exp1_greshko_dante_cov_pct": r1["PosCtrl_GreshkoOfficial_Dante_Ital"]["lex5_cov_pct"],
            "exp1_voynich_full_latin_cov_pct": r1["Voynich_FullCorpus_Latin"]["lex5_cov_pct"],
            "exp2_shennong_bencao_pos_bigrams": r2["Mandarin_Bencao_PosCtrl_Shennong"]["unique_attested_bigrams"],
            "exp2_voynich_herbal_zh_bigrams": r2["Mandarin_Bencao_Voynich_Herbal"]["unique_attested_bigrams"],
            "exp2_cappelli_latin_pos_bigrams": r2["Cappelli_Latin_PosCtrl_CelsusBookVI"]["unique_attested_bigrams"],
            "exp2_voynich_recipes_lat_bigrams": r2["Cappelli_Latin_Voynich_Recipes"]["unique_attested_bigrams"],
            "exp3_within_folio_self_rep_spearman_r": r3["3A_within_folio_self_repetition"]["spearman_r_within_folio_controlled"],
            "exp3_r_vs_l_folio_wilcoxon_p": r3["3B_r_vs_l_and_bonferroni280"]["folio_clustered_wilcoxon"]["wilcoxon_p"],
            "exp3_bench_y_closure_folio_wilcoxon_p": r3["3CD_strokes_and_bench"]["folio_clustered_tests"]["bench_y_closure"]["wilcoxon_p"],
            "exp4_lofo_label_vs_para_acc_pct": r4["4C_leave_one_folio_out_blind_prediction"]["LOFO_Label_vs_Paragraph"]["accuracy_pct"],
            "exp5_friedman_fsg_r_vs_l_p": r5["FG_Friedman_FSG"]["r_vs_l_to_a"]["folio_wilcoxon_p"],
            "exp5_currier_cd_r_vs_l_p": r5["CD_Currier_1970s"]["r_vs_l_to_a"]["folio_wilcoxon_p"],
            "exp6_excess_mi_lag1_bits": r6["6A_multi_step_memory_decay"]["lag_1"]["excess_mi_bits"],
            "exp6_excess_mi_lag2_bits": r6["6A_multi_step_memory_decay"]["lag_2"]["excess_mi_bits"],
            "exp7_nested81_label_vs_para_acc_pct": r7["7A_nested_lofo_and_sign_flip_permutation"]["Label_vs_Paragraph_81feat_NestedLOFO"]["accuracy_pct"],
            "exp7_currier_ab_loqo_acc_pct": r7["7B_folio_vs_quire_page_classification"]["MultiQuire_Currier_A_vs_B"]["nested_LOQO_leave_one_quire_out"]["accuracy_pct"],
            "exp8_heldout_ce_gain_bits_per_word": r8["8A_factored_generative_grammar"]["heldout_cross_entropy_bits_per_word"]["total_gain_bits_per_word"],
            "exp8_top_prose_outlier_folio": r8["8B_mode_and_dialect_separated_lofo_scanner"]["top10_prose_dominant_outliers"][0]["folio"],
            "exp9_cmi_given_word_state_excess_bits": r9["9A_conditional_mutual_information"]["word_state_conditioned_CMI_I_Ei_Oi2_given_Oi1_Ei1"]["bias_corrected_excess_bits"],
            "exp9_currier_ab_suffix_only_loqo_pct": r9["9B_currier_ab_feature_family_ablation"]["Suffixes_Only"]["loqo_accuracy_pct"],
            "exp10_zero_slot_m4raw_gain_bits": r10["10A_assumption_free_model_baselines"]["cross_entropy_bits_per_word"]["gain_M4Raw_over_B2_bits_per_word"],
            "exp11_loho_unseen_hand3_acc_pct": r11["11A_leave_one_hand_out_and_hand3_experiment"]["blind_test_unseen_hand3"]["accuracy_pct"],
            "exp11_no_dy_no_qo_loqo_acc_pct": r11["11B_progressive_affix_deletion_audit"]["No_dy_And_No_qo_Words_Deleted"]["loqo_accuracy_pct"],
            "exp12_within_folio_lag2_cpt_p": r12["12A_within_folio_and_markov1_lag2_audit"]["within_folio_cpt_given_folio_and_Oi1_Ei1"]["empirical_perm_p"],
            "exp12_surrogate_pooled_excess_bits": r12["12A_within_folio_and_markov1_lag2_audit"]["per_folio_markov1_surrogate_corpus_check"]["surrogate_pooled_dialect_cpt"]["excess_bits"],
            "exp12_open_vocab_all_gain_bits": r12["12B_open_word_vocabulary_oov_evaluation"]["All_Heldout_Tokens"]["bits_per_word"]["gain_PosDomino_over_Char3g_bits_per_word"],
            "exp13_line_wrap_mi_retention_pct": r13["13A_line_break_reset_test"]["voynich_wrap_retention_pct"],
            "exp13_line_wrap_r_vs_l_p": r13["13A_line_break_reset_test"]["exhaustive_342_r_vs_l_across_line_wrap"]["fisher_p_a"],
            "exp14_conjoint_bifolio_mean_cos": r14["14B_conjoint_bifolio_analysis"]["within_quire_same_dialect_cosine_similarity"]["non_adjacent_conjoint_same_bifolio"]["mean_cos"],
            "exp14_same_scribe_leaf_perm_p": r14["14B_conjoint_bifolio_analysis"]["within_quire_same_dialect_AND_same_scribe_cosine_similarity"]["leaf_block_permutation_test_5000x"]["perm_p_conjoint_gt_reading_adj"],
            "exp14_ashman_d_bimodality": r14["14C_unsupervised_ab_bimodality_and_transitions"]["ashman_d_bimodality"],
            "exp15_f57v_char_richness_p": r15["15A_outlier_key_inventory_and_periodicity"]["f57v_Ring_Stream_RC"]["char_type_richness_perm_p"],
            "exp15_intrinsic_label_diversity_bits": r15["15B_label_vs_prose_perplexity_decomposition"]["decomposition_bits_per_symbol"]["residual_intrinsic_label_diversity_CleanL_minus_MatchedP"],
            "exp16_closest_generator_stream": r16["ranked_by_proximity_to_voynich"][1]["stream"],
            "exp17_cross_line_lev1_z": r17["Voynich_MS408_Real"]["within_folio_interior_adjacent_line_test"]["levenshtein_1_variant_d1"]["z_score"],
            "exp18_quire20_single_scribe_fano": r18["18B_fixed_100word_block_burstiness_comparison"]["Voynich_Quire20_SingleScribe3_Only"]["obs_mean_fano_dispersion"],
            "exp19_para_start_hapax_pct": r19["19A_positional_and_gap_hapax_enrichment"]["para_initial_line1_w0"]["global_hapax_pct"],
            "exp19_hapax_within_lev1_of_core_pct": r19["19C_comparative_hapax_and_lev1_neighborhood"]["Voynich_MS408_Real_P"]["pct_len4_hapax_within_lev1_of_core_ge5"],
            "exp20_centered_non_conjoint_lag_spearman_p": r20["20A_lacunae_and_leaf_lag_curve"]["non_conjoint_leaf_distance_spearman"]["within_quire_centered_p_value"],
            "exp21_hierarchical_automaton_gates_passed": r21["21A_nine_constraint_joint_scorecard"]["Gen_Hierarchical_Sheet_Line_Automaton"]["n_gates_passed"],
            "exp21_residual_lexical_freedom_pct": r21["21B_channel_capacity_and_keyless_opacity"]["ms408_empirical_word_entropy_decomposition"]["pct_word_entropy_remaining_bias_corrected"],
            "exp22_pf_hapax_collapse_pct": r22["22A_paragraph_initial_header_anatomy"]["gallows_allomorph_collapse_test"]["pct_pf_hapaxes_collapsing_to_attested_non_init_ge2"],
            "exp22_within_currier_b_blind_topic_nmi": r22["22B_unsupervised_lexical_topic_clustering"]["Strictly_Within_Currier_B_4_Sections"]["nmi"],
            "exp23_peeled_core_unique_stems": r23["23A_vocabulary_and_zipf_under_peeling"]["Voynich_MS408_Commutation_Peeled_Core_L1_L2_L3"]["n_unique_types"],
            "exp24_posctrl_armored_pliny_2stage_cov_pct": r24["PosCtrl_StatefulArmor_Pliny_Naibbe_Latin"]["two_stage_deallomorph_solver"]["lex5_cov_pct"],
            "exp24_voynich_2stage_cov_pct": r24["Voynich_MS408_Full_P_Latin"]["two_stage_deallomorph_solver"]["lex5_cov_pct"],
            "exp25_botanical_twin_perm_p": r25["25B_archival_botanical_twin_test"]["perm_p"],
            "exp25_herbal_b_recipes_vs_balneo_perm_p": r25["25C_cross_section_rare_stem_bridges"]["Currier_B_Herbal_to_Recipes_vs_Balneo"]["perm_p_herbal_closer_to_recipes_than_balneo"],
            "exp26_ring_within_domino_mi_bits": r26["26A_ring_and_zodiac_anatomy"]["within_ring_vs_circle_closure_domino"]["within_ring_adjacent"]["excess_mi_bits"],
            "exp26_circle_closure_mi_bits": r26["26A_ring_and_zodiac_anatomy"]["within_ring_vs_circle_closure_domino"]["circle_wrap_closure_w_last_to_w0"]["excess_mi_bits"],
            "exp27_n_scribes_inline_domino_sig": r27["27B_protocol_universality_vs_scribe_heterogeneity"]["n_scribes_with_significant_inline_domino_p_lt_001"],
            "exp27_between_scribe_ra_het_p": r27["27B_protocol_universality_vs_scribe_heterogeneity"]["between_scribe_heterogeneity_tests"]["r_to_a_rate_p"],
            "exp28_ms408_peeled_clustering_ratio": r28["28A_ppmi_cooccurrence_topology"]["Voynich_MS408_Peeled_Core_Stems"]["clustering_enrichment_ratio"],
            "exp28_automaton_clustering_ratio": r28["28A_ppmi_cooccurrence_topology"]["Gen_Hierarchical_Sheet_Line_Automaton"]["clustering_enrichment_ratio"],
            "exp28_codebook_spectral_rank_ratio": r28["28A_ppmi_cooccurrence_topology"]["ScopeCtrl_7500Word_Codebook_Latin_Peeled"]["spectral_eff_rank_ratio"],
            "exp29_self_citation_hybrid_gates_of_10": r29["29A_manual_self_citation_models"]["Gen_SelfCitation_Plus_LineReset_Allomorphs"]["total_gates_out_of_10"],
            "exp30_within_folio_fatigue_entropy_p": r30["30A_within_folio_scribal_fatigue"]["MS408_All_Long_Folios_ge120w"]["word_entropy_H1_bits"]["wilcoxon_p"],
            "exp30_right_margin_L1_m_pct": r30["30B_right_margin_anticipation"]["slot_profiles"]["L_minus_1_final"]["ends_with_m_pct"],
            "exp31_herbal_b_s2_vs_s3_vocab_cos": r31["31A_herbal_b_scribe2_vs_scribe3"]["top250_vocabulary_cosine"]["HerbalB_Scribe2_vs_HerbalB_Scribe3"],
            "exp32_ms408_final_unique_roots": r32["Voynich_MS408_Peeled_Core_Stems"]["n_final_unique_roots"],
            "exp32_ms408_paradigm_selectivity_U": r32["Voynich_MS408_Peeled_Core_Stems"]["normalized_paradigm_selectivity_U"],
            "exp33_vertical_lev1_perm_p": r33["levenshtein_1_variant_d1"]["perm_p_vertical_gt_null"],
            "exp34_currier_ab_shared_context_z": r34["34A_shared_vocab_contextual_invariance"]["z_score"],
            "exp35_peeled_pos_slot_syntax_z": r35["Voynich_MS408_Peeled_Core_Stems"]["interior_positional_slot_syntax"]["z_score"],
            "exp35_peeled_supra_domino_class2g_z": r35["Voynich_MS408_Peeled_Core_Stems"]["domino_controlled_class_bigram_syntax"]["z_score"],
            "exp36_raw_supra_domino_collocations_z": r36["36A_supra_domino_collocation_audit"]["Voynich_MS408_Raw_Surface"]["z_score"],
            "exp37_section_register_self_citation_gates_of_11": r37["37A_evaluated_models"]["Gen_SectionRegister_Manual_SelfCitation"]["total_gates_out_of_11"],
            "exp38_domino_free_ab_shared_z": r38["38A_domino_free_shared_vocab_alignment"]["z_score"],
            "exp38_bijective_ab_transfer_z": r38["38B_out_of_sample_bijective_ab_transfer"]["z_score"],
            "exp39_cross_section_line_template_r": r39["39B_section_five_slot_line_templates"]["mean_cross_section_template_r"],
            "exp40_w0_wlast_bracket_perm_p": r40["40A_long_range_line_bracket_coupling"]["onset_w0_to_ending_wlast"]["perm_p"],
            "exp40_trigram_wrap_avoidance_fisher_p": r40["40B_supra_domino_trigram_idioms"]["peeled_trigram_line_wrap_avoidance"]["fisher_p"],
            "exp41_workshop_15c_gates_of_13": r41["thirteen_gate_scorecards"]["Gen_SlotTemplate_Manual_Workshop_15c"]["n_gates_passed"],
            "exp42_zl_loqo_template_r": r42["42A_and_42D_four_transcriber_loqo_slot_prediction"]["ZL_Zandbergen_EVA"]["mean_predicted_vs_obs_template_r"],
            "exp42_loqo_pf_gallows_auroc": r42["42B_loqo_boundary_marker_prediction"]["initial_pf_gallows_auroc"],
            "exp43_denovo_workshop_gates_of_14": r43["43C_fourteen_gate_comparison"]["Gen_DeNovo_15c_SlotMorpheme_Workshop"]["n_gates_passed_14"],
            "exp43_denovo_arrow_z": r43["43A_arrow_of_time_residual_resolution"]["exp43_PrefixLayerDomino_DeNovo_arrow_z"],
            "exp44_comma_fuses_ge5_pct": r44["44A_morpheme_seam_fusion_test"]["comma_fuses_to_clear_ge5_pct"],
            "exp45_continuous_page_turn_lev1_p": r45["45A_cross_page_boundary_continuity"]["Continuous_Balneo_and_Recipes"]["lev1_perm_p"],
            "exp46_calibrated_denovo_gates_of_14": r46["46B_calibrated_denovo_workshop"]["scorecard_14gate"]["n_gates_passed_14"],
            "exp46_calibrated_denovo_dist_14d": r46["46A_continuous_14d_distances"]["Gen_DeNovo_Calibrated_15c_Workshop"]["dist_14d_logz"],
            "exp47_it_comma_single_word_fusion_pct": r47["47A_four_transcriber_narrow_space_verification"]["zl_vs_takahashi_it_exact_eva_fusion"]["zl_comma_fused_in_it_pct"],
            "exp47_all_comma_fused_idiom_z": r47["47B_resegmentation_structural_survival"]["Regime_2_Maximal_All_Comma_Fusion"]["supra_domino_collocations"]["z_score"],
            "exp48_short_final_m_jump_p": r48["48A_short_para_final_lines_compression_vs_truncation"]["fisher_p_short_final_m_jump"],
            "exp48_cutout_continuous_span_p": r48["48B_illustration_cutout_split_lines"]["wilcoxon_p"],
            "exp49_lossless_ledger_keyed_acc_pct": r49["49B_lossless_15c_5slot_apothecary_ledger_cipher"]["lossless_decodability_verification"]["keyed_exact_token_recovery_pct"],
            "exp49_lossless_ledger_gates_of_14": r49["49B_lossless_15c_5slot_apothecary_ledger_cipher"]["scorecard_14gate"]["n_gates_passed_14"],
            "exp50_ms408_lag2_root60_z": r50["Voynich_MS408_Real"]["lag2_skip1_root60_coupling"]["z_score"],
            "exp50_ms408_early_late_slot_p": r50["Voynich_MS408_Real"]["early_to_late_slot_root60_coupling"]["perm_p"],
            "exp51_calibrated_mahalanobis_14d": r51["51A_fixed_anchor_and_mahalanobis_bootstrap_distances"]["streams"]["Gen_DeNovo_Calibrated_15c_Workshop"]["whitened_mahalanobis_14d_dist"],
            "exp51_non_layout_critic_auroc": r51["51B_adversarial_critic_gate15_discovery"]["non_layout_10_features_vs_exp46_calibrated"]["five_fold_cv_auroc"],
            "exp52_morph_vs_paleo_indel_fisher_p": r52["52B_transcriber_confusion_vs_morphological_d1"]["fisher_p_indel_vs_sub"],
            "exp53_quire_n_blind_template_r": r53["53A_quire_n_and_fros_protocol_conformance"]["quire_n_prose_blind_5slot_template_r"],
            "exp53_fros_closest_section": r53["53B_rosettes_cross_section_lexical_bridges"]["fRos_9circle_map_face_H4"]["closest_vorlage_section"],
            "exp54_compact_denovo_gates_of_17": r54["54A_seventeen_gate_showdown"]["Gen_DeNovo_Compact_15c_Workshop"]["n_gates_passed_17"],
            "exp54_compact_ledger_gates_of_17": r54["54A_seventeen_gate_showdown"]["Cipher_Compact_Lossless_15c_Ledger"]["scorecard_17gate"]["n_gates_passed_17"],
            "exp54_compact_ledger_keyed_acc_pct": r54["54A_seventeen_gate_showdown"]["Cipher_Compact_Lossless_15c_Ledger"]["lossless_decodability_verification"]["keyed_exact_token_recovery_pct"],
            "exp55_ms408_lzma_bpc": r55["Voynich_MS408_Real"]["original_bpc"]["lzma_bpc"],
            "exp56_zodiac_clockwise_d1_p": r56["56A_zodiac_nymph_labels_anatomy"]["clockwise_d1_perm_p"],
            "exp56_pharma_jar_vs_plant_len_p": r56["56B_pharma_jar_vs_plant_and_label_classes"]["pharma_lc_jars_vs_lf_plants"]["mannwhitney_p_word_len"],
            "exp57_oos_m4_over_m0_gain_bpw": r57["57B_heldout_folio_generative_word_stack"]["total_oos_gain_M4_over_M0_bits_per_word"],
            "exp58_herbal_cross_quire_mantel_p": r58["58A_visual_to_lexical_mantel_hierarchy"]["16D_botanical_pigment_vector"]["Regime2_CrossQuire_Dialect_Scribe_Quire_Stratified"]["perm_p_one_sided_pos"],
            "exp59_herbal_stratified_fdr_survivors": r59["59B_stratified_botanical_trait_x_stem_fdr_scan"]["n_surviving_dialect_scribe_stratified_bh_fdr_005"],
            "exp60_ink_shape_cross_quire_mantel_p": r60["60A_paint_stripped_ink_shape_mantel"]["Regime2_CrossQuire_Dialect_Scribe_Quire_Stratified"]["perm_p_one_sided_pos"],
            "exp60_weber_right_minus_mid_p": r60["60B_physical_text_ink_weber_contrast_and_gutter_audit"]["horizontal_right_Lm1_minus_mid_weber_pct"]["wilcoxon_p_two_sided"],
            "exp61_pharma_lofo_role_auroc": r61["61C_lofo_cross_folio_lc_vs_lf_role_classifier"]["lofo_out_of_sample_auroc"],
            "exp62_latin_1line_pharma_gates_of_17": r62["62A_historical_medieval_genre_and_abjad_controls_17gate"]["Control_Medieval_1Line_Latin_Pharmacopoeia"]["n_gates_passed_17"],
            "exp62_loqo_quire_wilcoxon_p": r62["62B_strict_leave_one_quire_out_group_cv"]["quire_level_wilcoxon_p_M4_over_M0"],
            "exp63_gate18_denovo_gates_of_18": r63["63A_eighteen_gate_showdown"]["Gen_DeNovo_Gate18_15c_Workshop"]["n_gates_passed_18"],
            "exp63_gate18_ledger_gates_of_18": r63["63A_eighteen_gate_showdown"]["Cipher_Gate18_Lossless_15c_Ledger"]["scorecard_18gate"]["n_gates_passed_18"],
            "exp63_gate18_ledger_keyed_acc_pct": r63["63A_eighteen_gate_showdown"]["Cipher_Gate18_Lossless_15c_Ledger"]["lossless_decodability_verification"]["keyed_exact_token_recovery_pct"],
            "exp64_vertical_eyeskip_vs_distant_fisher_p": r64["64A_vertical_eyeskip_homoeoteleuton"]["Voynich_MS408_Real"]["fisher_p_vertical_vs_distant"],
            "exp64_exact_repeat_near_doubt_fisher_p": r64["64B_dittography_and_doubt_forensics"]["dittography_adjacent_exact_repeats"]["fisher_p"],
            "exp65_validated_line_sync_spearman_r": r65["65_sync_validation"]["validated_lines_spearman_r_charlen_vs_pxwidth"],
            "exp65_mid_para_m_slack_wilcoxon_p": r65["65A_m_shortening_vs_physical_margin"]["wilcoxon_p_within_folio_slack"],
            "exp66_multiseed_mean_gates_of_18": r66["66A_multiseed_stability_and_compactlen18_rematch"]["five_consecutive_independent_seeds_6601_6605"]["mean_gates_passed_18"],
            "exp66_ms408_cross_section_pair_perm_p": r66["66B_cross_section_tiebreaker_and_inverse_hmm"]["cross_section_nonadjacent_pair_transfer_blind"]["Voynich_MS408_Real"]["perm_p"],
            "exp66_ms408_inverse_hmm_fwd_rev_bpl": r66["66B_cross_section_tiebreaker_and_inverse_hmm"]["unsupervised_k6_baum_welch_hmm_blind"]["Voynich_MS408_Real"]["blind_fwd_minus_rev_bits_per_line"],
            "exp67_blind_even_quire_role_pos_r": r67["67A_blind_odd_to_even_quire_functional_roles"]["blind_stem_position_spearman_r"],
            "exp67_four_transcriber_folio_role_r": r67["67B_four_transcriber_multi_alphabet_role_stability"]["mean_pairwise_folio_role_pearson_r"],
            "exp68_dinov2_root_crop_partial_mantel_p": r68["68A_dinov2_herbal_whole_and_part_crop_mantel"]["views"]["root_rhizome_crop"]["regime2_partial_controlling_textlen_and_illust_area"]["perm_p_one_sided_pos"],
            "exp68_dinov2_pharma_root_lofo_auroc": r68["68B_dinov2_visual_twins_and_page_clustered_pharma"]["pharma_15_tiers_page_clustered_audit"]["dinov2_root_vs_leafy_lofo_auroc"],
            "exp69_grayscale_root_partial_mantel_p": r69["69A_grayscale_hue_stripped_dinov2_mantel"]["root_gray_dinov2"]["layout_partial_cross_quire"]["perm_p_one_sided_pos"],
            "exp69_root_vs_R3_R4_nominals_mantel_p": r69["69B_role_separated_multimodal_bridging"]["root_gray_vs_R3_R4_nominals"]["perm_p_one_sided_pos"],
            "exp70_mean_loso_scribe_role_r": r70["70A_leave_one_scribe_out_role_transfer"]["mean_loso_spearman_r"],
            "exp70_kfree_continuous_odd_even_r": r70["70B_zero_5slot_assumption_and_rare_stem_audit"]["unclustered_continuous_odd_to_even"]["spearman_r"],
            "exp71_late_doubt_margin_slack_wilcoxon_p": r71["71_validated_synced_pages_r_ge_040"]["doubt_axis"]["wilcoxon_p_within_folio_late_doubt_tighter"],
            "exp71_terminal_mg_flourish_doubt_fisher_p": r71["71C_terminal_mg_flourish_vs_margin_resolution"]["fisher_p_mg_vs_other_L1"],
            "exp72_ms408_mdl_optimal_K": r72["72A_state_count_competition_and_mdl"]["Voynich_MS408_Real"]["optimal_K_by_MDL_BIC"],
            "exp72_ms408_k5_hungarian_emission_cos": r72["72B_multiseed_hungarian_reproducibility_ms408"]["K_5"]["mean_hungarian_emission_cosine"],
            "exp73_ms408_peeled_oov_spearman_r": r73["Voynich_MS408_Peeled_Stems"]["oov_spearman_r"],
            "exp73_cipher_gate18_oov_spearman_r": r73["Cipher_Gate18_Lossless_Ledger_Peeled"]["oov_spearman_r"],
            "exp74_pure_lag2_ab_twins_pos_r": r74["74A_cross_dialect_currier_ab_and_lag2_twins"]["pure_lag2_bijective_45pair_twins"]["position_spearman_r"],
            "exp74_mean_loseco_section_role_r": r74["74B_leave_one_section_out_genre_invariance"]["mean_loseco_spearman_r"],
            "exp75_gmm_bic_optimal_K": r75["75A_model_free_stem_vector_taxonomy"]["optimal_K_by_GMM_BIC"],
            "exp75_exported_lexicon_stems_ge5": r75["75B_open_stem_role_lexicon_csv"]["n_exported_stems_ge5"],
            "exp76_tier1_macro_role_acc": r76["76B_blind_semantic_identifiability_ceiling"]["tier1_macro_5slot_role_recovery"]["mean_accuracy"],
            "exp76_tier3_exact_species_acc": r76["76B_blind_semantic_identifiability_ceiling"]["tier3_exact_32species_plaintext_recovery_without_cribs"]["mean_accuracy"],
            "exp77_single_scribe_bifolia_count": r77["77A_codicological_singulion_bifolium_audit"]["single_scribe_bifolia_count"],
            "exp77_quire20_winners_curse_perm_p": r77["77B_exhaustive_lsa_singulion_reordering_and_winners_curse"]["Quire20_Starred_6Bifolia_720Perms"]["winners_curse_corrected_perm_p"],
            "exp77_lobo_52bifolia_stem_r": r77["77C_conjoint_continuity_and_lobo_role_invariance"]["lobo_all_52_bifolia"]["mean_per_bifolium_stem_spearman_r"],
            "exp78_takahashi_marginal_oov_r": r78["regimes"]["Regime1_TakahashiPrior_29pct_Marginal"]["zeroshot_oov_stem_r_mean"],
            "exp79_ms408_blind_even_gates_of_19": r79["79A_holdout_19gate_and_parameter_dof_audit"]["scorecards"]["Voynich_MS408_EvenQuires_BlindTest"]["n_gates_passed_19"],
            "exp79_ms408_mdl_net_bits_saved": r79["79B_gate_free_heldout_perplexity_and_mdl"]["Voynich_MS408_BlindEvenQuires"]["mdl_bic_net_bits_saved_LM2"],
            "exp80_gold_anchor_stem_count": r80["80A_lexicon_stability_polysemy_and_substitutability"]["n_gold_anchor_stems"],
            "exp80_integer_8rule_raw_oov_r": r80["80B_minimal_oov_spelling_rules"]["raw_oov_words"]["integer_8rule_mental_checklist_oov_r"],
            "exp81_quire20_topic_vs_habit_r": r81["81C_topic_vs_orthography_cross_view_alignment"]["landscape_720perm_spearman_r"],
            "exp82_celsus_blind_even_graph_p": r82["82A_celsus_pharmacopoeia_procedural_graph_alignment"]["exact_120perm_p_blind_even"],
            "exp82_top5_anchor_blind_even_L_perm_p": r82["82C_preregistered_one_root_and_top5_anchor_challenge"]["top5_pooled_blind_even_L_perm_p"],
            "exp83_macer_floridus_11c_pmi_r": r83["corpora"]["Macer_Floridus_DeViribusHerbarum_11c"]["marginal_controlled_pmi_r"],
            "exp83_vitruvius_negctrl_pmi_r": r83["corpora"]["Vitruvius_DeArchitectura_LiberII_NegCtrl"]["marginal_controlled_pmi_r"],
            "exp84_tier_a_structural_anchor_count": r84["84B_569stem_epistemic_hypothesis_ledger"]["confidence_grade_counts"]["TIER_A_STRUCTURAL_ANCHOR"],
            "exp85_scribe2_q13_habit_spearman_r": r85["85A_cross_scribe_singulion_drift"]["Scribe2_Quire13_Balneological_5Sing"]["habit_top_vs_bot_spearman_r"],
            "exp85_herbal_fdr_surviving_stems": r85["85B_inverse_visual_archetype_loqo"]["n_stems_surviving_stratified_bh_fdr_005"],
            "exp86_ms408_omp_k1_pct_of_ridge": r86["86A_omp_oov_sparsity_vs_dante_verse"]["Voynich_MS408_Real"]["omp_curve"][0]["pct_of_full_ridge"],
            "exp86_dante_omp_k1_pct_of_ridge": r86["86A_omp_oov_sparsity_vs_dante_verse"]["Dante_Inferno_Authentic_Verse"]["omp_curve"][0]["pct_of_full_ridge"],
            "exp87_loqo_folio_5role_jsd_red_pct": r87["T1_functional_5role_mix"]["jsd_error_reduction_pct"],
            "exp88_ms408_k9_joint_mi_bits": r88["budgets"]["Voynich_MS408_K9Clusters"]["mi_joint_all4_bits"],
            "exp89_single_hand_s1_twin_pct": r89["89C_within_scribe_vs_pooled_twins"]["SingleHand_Scribe1_HerbalA"]["pct_high_synonym_twins_cos_ge_075"],
            "exp90_m3_vs_m1_even_quire_bit_savings": r90["even_quire_comparisons"]["M3_vs_M1_total_bit_savings"],
            "exp90_m3_vs_m1_wilcoxon_p": r90["even_quire_comparisons"]["M3_vs_M1_wilcoxon_p"],
            "exp91_macer_loco_blind_even_pmi_r": r91["91A_three_regime_bijection_and_chapter_bootstrap"]["corpora"]["Macer_Floridus_DeViribusHerbarum_11c"]["tier2_loco_blind_even_pmi_r"],
            "exp92_ary_vs_aly_line_final_fisher_p": r92["92B_ary_vs_aly_grammatical_separation"]["fisher_p_line_final_ary_vs_aly"],
            "exp93_scribe1_global_seriation_r": r93["93A_scribe1_21singulion_spectral_seriation"]["top_vs_bottom_fiedler_spearman_r"],
            "exp94_interior_m_free_oov_ridge_r": r94["94A_pure_interior_m_free_omp_sparsity"]["Voynich_MS408_PureInterior_NoMG"]["full_ridge_oov_r"],
            "exp94_oov_substem_section_r": r94["94B_substem_domain_vs_slot_and_contrastive_pairs"]["oov_substem_to_section_pos_controlled_r"],
            "exp95_tibshirani_continuum_k": r95["95B_continuum_vs_cluster_and_oos_coverage"]["tibshirani_1se_optimal_k"],
            "exp95_loqo_oos_coverage_pct": r95["95B_continuum_vs_cluster_and_oos_coverage"]["loqo_mean_coverage_pct"],
            "exp96_astro_ary_multi_token_pos": r96["96B_astro_5hypothesis_test_ary_aly"]["ary"]["multi_token_mean_rel_pos"],
            "exp97_mean_subclauses_per_line": r97["97B_cross_corpus_procedural_sequence_comparison"]["Voynich_MS408_BlindEvenQuires_Viterbi"]["mean_subclauses_per_line"],
            "exp98_surviving_M1000_bonferroni": r98["98A_clustered_inference_and_M1000_rdof_audit"]["n_surviving_M1000_bonferroni_005"],
            "exp99_human_card_label_vs_p0_auroc": r99["blind_even_quire_benchmark"]["Task3_DiagramLabel_vs_ParaHeader_AUROC"]["human_31item_card_auroc"],
            "exp100_replicated_stem_count": r100["100A_six_state_569stem_ledger_summary"]["status_6state_counts"]["REPLICATED"],
            "exp101_blind_even_ary_eos_fisher_p": r101["101A_blind_even_quire_ary_vs_aly_prediction"]["even_prose_eos_fisher_p"],
            "exp102_axis2_domain_orth_oov_r": r102["102A_orthogonal_2d_substem_decomposition"]["axis2_domain_pos_dialect_controlled_oov_r"],
            "exp103_rosette_9disc_mantel_r": r103["103B_rosettes_9disc_and_balneo_topology"]["rosette_3x3_mantel_spearman_r"],
            "exp104_deconfounded_clock_perm_p": r104["104B_circular_diagram_clock_cardinal_alignment"]["deconfounded_nonstart_rotation_perm_p_2000x"],
            "exp105_blind_even_d1_slot_concordance": r105["105B_scribe_d1_near_duplicate_forensics"]["blind_even_quire_d1_slot_concordance_rate"],
            "exp106_f5_hybrid_ledger_dist8d": r106["cipher_family_fingerprints"]["F5_Position_Indexed_Hybrid_Ledger"]["std_8d_dist"],
            "exp107_ms408_k40_top5_recall_pct": r107["107A_anchor_count_phase_transition_curves"]["Voynich_MS408_OddEven_PeeledStems"]["curve"]["k=40"]["top5_candidate_recall_pct"],
            "exp108_specialist_a_brier": r108["108B_four_specialist_proper_scoring_tournament"]["specialist_scores"]["Specialist_A_Procedural_SubStem_Linguist"]["brier_multiclass"],
            "exp109_ms408_raw_eva_tr_bpc": r109["109A_colab_gpu_transformer_bpe_sweep"]["ms408_raw_eva_tr_bpc"],
            "exp109_bpe35_oov_ridge_r": r109["109B_primitive_glyph_bpe35_structural_invariance"]["primitive_oov_ridge_r"],
            "exp110_dip_surprisal_mw_p": r110["110A_validated_sync_pages_ink_dip_audit"]["mw_p_dip_surprisal_gt_nodip"],
            "exp111_organ_stem_fdr_hits": r111["111A_blind_herbal_organ_counts"]["n_surviving_bh_fdr_005"],
            "exp112_zodiac_day_slot_perm_p": r112["112A_zodiac_30day_nymph_slot_alignment"]["circular_shift_perm_p_3000x"],
            "exp113_patient2_slot_oov_r": r113["end_to_end_known_ground_truth_patients"]["Patient2_SlotIndexed_Bijective_Macer"]["tier2_oov_char_to_slot_r"],
            "exp114_scribe1_vs_2_1char_swap_share": r114["114B_cross_scribe_key_conversion_audit"]["Scribe1_vs_Scribe2"]["share_explained_by_1char_key_substitution"],
            "exp115_m3_vs_gpu_tr_token_corr_r": r115["115A_transformer_vs_m3_residual_anatomy"]["token_surprisal_spearman_r"],
            "exp116_intra_subclause_markov_arrow_bits": r116["116B_exact_markov_directional_ce"]["MS408_IntraSubclause"]["fwd_minus_rev_bits"],
            "exp117_ms408_gpu_tr_intact_bpc": r117["format_comparison_matrix"]["Voynich_MS408_BlindEven"]["gpu_tr_intact_bpc"],
            "exp118_crib_cli_k20_auroc": r118["calibration_by_crib_count"]["k=20"]["auroc_true_vs_bogus_ms408"],
            "exp119_sae_reconstruction_r2": r119["119B_colab_gpu_sae_mechanistic_audit"]["sae_reconstruction_r2"],
            "exp120_cache_masked_oov_ridge_r": r120["120C_cache_masked_oov_ridge"]["oov_ridge_spearman_r"],
            "exp121_non_circular_post_m_reset_mw_p": r121["121B_line_interior_clause_final_terminators"]["non_circular_post_m_reset_mw_p"],
            "exp122_posctrl_macer_comp_z": r122["screened_glossary_proposals"]["PositiveControl_25_True_Macer_Cribs"]["composite_z"],
            "exp123_ablate_rel_pos_delta_bpc": r123["123A_causal_sae_ablation"]["ablate_rel_pos"]["delta_bpc_vs_sae_passthrough"],
            "exp124_dinov2_loqo_5scribe_acc_pct": r124["124A_zero_text_loqo_5scribe_classification"]["loqo_5scribe_accuracy_pct"],
            "exp125_global_first_occ_peeled_oov_r": r125["strict_global_first_occurrence_peeled_oov"]["global_first_occ_spearman_r"],
            "exp126_cache_half_life_lines": r126["126A_within_folio_line_lag_decay"]["exponential_half_life_lines"],
            "exp127_coda_gt_core_slot_wilcoxon_p": r127["127A_counterfactual_oov_mutation"]["wilcoxon_p_coda_gt_core_on_slot"],
            "exp128_top10_blind_slot_r": r128["128B_preregistered_top10_stem_blind_forecast"]["slot_spearman_r"],
            "exp129_zero_eva_k40_wrap_retention_pct": r129["129A_zero_eva_dinov2_visual_glyphs"]["quantization"]["K=40"]["wrap_retention_pct"],
            "exp130_ctx1024_intact_bpc": r130["models"]["ctx_1024"]["blind_even_intact_bpc"],
            "exp131_currier_b_specific_twin_lift": r131["131_word_level_currier_ab_twin_steering"]["alpha_pos2_currierB"]["specific_twin_lift"],
            "exp132_dinov2_canopy_twins_perm_p": r132["132_unsupervised_dinov2_botanical_twins"]["canopy"]["perm_p_5000x"],
            "exp133_residual_semantic_r": r133["133A_position_dialect_controlled_residual_semantic_persistence"]["odd_to_even_residual_spearman_r"],
            "exp134_ms408_blind_em_rel_z": r134["134A_constrained_em_decipherment_attempt"]["Real_MS408_BlindEven_vs_Macer_k30"]["relational_z"],
            "exp135_binarized_zero_eva_inline_mi": r135["135_binarized_zero_eva_visual_grammar"]["within_line_excess_mi_bits"],
            "exp136_gw_closest_corpus": r136["closest_corpus_by_gw"],
            "exp137_rope_w512_bpc": r137["window_bpc"]["W=512"],
            "exp138_pigment_fdr_hits": r138["138A_scribe1_herbal_pigment_palette_audit"]["n_top50_stems_surviving_bh_fdr_005"],
            "exp139_inductive_k40_inline_mi": r139["139_strictly_inductive_zero_eva"]["inductive_quantization"]["K=40"]["even_inline_excess_mi_bits"],
            "exp140_nearest_typology": r140["nearest_non_ms408_typology"],
            "exp141_rank_norm_gw_closest": r141["closest_corpus_rank_norm_gw"],
            "exp142_bijective_heldout_top3_pct": r142["142A_strictly_heldout_multicipher_soft_em"]["bijective"]["heldout_top3_pct"],
            "exp143_graduation_auroc": r143["adversarial_critic_5fold_auroc"]["Final_Graduation_SubClause_Cache13"]["auroc"],
            "exp144_best_linear_inside_cv_auroc": r144["best_linear_inside_cv_auroc"],
            "exp145_loco_semantic_vs_meaningless_auroc": r145["145A_loco_semantic_vs_meaningless_auroc"],
            "exp146_pure_axis1_even_1to1_r": r146["146A_slot_orthogonalized_pure_topic_axes"]["pure_axis_1"]["even_1to1_axis_abs_r"],
            "exp147_nearest_real_language_neural": r147["nearest_real_language_neural_2d"],
            "exp148_zero_eva_cache_p": r148["p_lag1_gt_cross_folio"],
            "exp149_best_logit_knn_cnn_auroc": r149["best_logit_knn_cnn_auroc"],
            "exp150_closest_system_overall": r150["closest_system_overall"],
            "exp151_winning_latent_family": r151["winning_latent_family"],
            "exp152_ms408_sa_dict_hit_pct": r152["ms408_sa_dict_hit_pct"],
            "exp153_gray_locked_perm_p": r153["gray_locked_all_perm_p"],
            "exp154_winning_hypothesis": r154["winning_hypothesis"],
            "exp155_total_phase7_gpu_runs": r155["total_phase7_gpu_runs"],
            "exp156_padfree_hier_vae_bpc": r156["noncausal_hier_vae_padding_free_elbo_bpc"],
            "exp157_closest_real_system": r157["closest_real_system_overall"],
            "exp158_p0_header_section_p": r158["158B_p0_paragraph_header_functional_test"]["section_header_vs_interior_fisher_p"],
            "exp159_scribe1_gray_clip_p": r159["scribe1_gray_clip_perm_p"],
            "exp160_unseen_7th_hybrid_dict_pct": r160["unseen_7th_hybrid_cipher"]["latin_dict_hit_pct"],
            "exp161_t100_domino_kl": r161["161B_temp1_vs_temp09_domino_audit"]["T1.00_lam0.00"]["cross_word_domino_kl_bits"],
            "exp162_closest_unified_system": r162["closest_unified_system"],
            "exp163_line_msa_z": r163["line_level_msa_contrast"]["z_over_within_line_shuffle"],
            "exp164_l4_1200_cnn_auroc": r164["l4_1200_cnn_auroc"],
            "exp165_ensemble_slot_r_mean": r165["ensemble_slot_r_mean"],
            "exp166_ms408_t2_stress": r166["ms408_t2_stress"],
            "exp167_ms408_h1_to_h0_ratio": r167["ms408_h1_to_h0_ratio"],
            "exp168_within_stratum_ink_vocab_p": r168["within_stratum_ink_vs_vocab_p"],
            "exp169_s16_even_bpc": r169["s16_even_bpc"],
            "exp170_rosettes_cent_vs_er_p": r170["rosettes_centralization_vs_er_p"],
            "exp171_ms408_grid_harmonic_R": r171["ms408_grid_harmonic_R"],
            "exp172_ms408_n_positive_3cycles": r172["ms408_n_positive_3cycles"],
            "exp173_ms408_hurst_word_len": r173["ms408_hurst_word_len"],
            "exp174_p_4panel_half_unfold": r174["p_4panel_2x2_gt_null"],
            "exp175_ms408_all_delta": r175["ms408_all_folios_mean_delta"],
            "exp176_ms408_blind_sub_correct_pct": r176["ms408_blind_sub_correct_pct"],
            "exp177_facing_opening_min_cons_p": r177["facing_opening_min_conservation_p"],
            "exp178_winning_workshop_locked_test": r178["winning_workshop_locked_test"],
            "exp179_locked_ecc_correct_pct": r179["headline_metrics"]["locked_test_blind_sub_correct_pct"],
            "exp180_5workshop_winner": r180["winner_locked_test"],
            "exp181_parchment_conjoint_perm_p": r181["headline_metrics"]["conjoint_bifolio_within_quire_perm_p"],
            "exp182_timm_official_wrap_retention_pct": r182["headline_metrics"]["timm_official_wrap_retention_pct"],
            "exp183_conjoint_leaf_block_p": r183["headline_metrics"]["conjoint_leaf_block_p"],
            "exp184_mirror_offset_block_p": r184["headline_metrics"]["mirror_offset_block_p"],
            "exp185_timm_official_axes_passed": r185["headline_metrics"]["timm_official_axes_passed"],
            "exp186_ghost_codex_global_z": r186["headline_metrics"]["global_block_z"],
            "exp187_parch_vs_lex_spearman_r": r187["headline_metrics"]["all_parch_vs_lex_spearman_r"],
            "exp188_interior_m_period_p": r188["headline_metrics"]["ms408_interior_m_period_p"],
            "exp189_herbalA_semantic_z": r189["headline_metrics"]["ms408_herbalA_z_over_sa_null"],
            "exp190_red_pigment_offset_z": r190["headline_metrics"]["red_offset_block_z"],
            "exp191_f58v_f65r_hp_red_pct": r191["headline_metrics"]["f58v_f65r_hp_red_pct"],
            "exp192_herbalA_deg_pres_z": r192["headline_metrics"]["herbalA_deg_pres_z"],
            "exp193_ms408_cross_line_d1_ratio": r193["headline_metrics"]["ms408_cross_line_d1_ratio"],
            "exp194_cnn_critic_auroc": r194["headline_metrics"]["cnn_critic_auroc"],
            "exp195_hp_dark_global_z": r195["headline_metrics"]["hp_dark_global_z"],
            "exp196_n_other_corpora_passing_all_3": r196["headline_metrics"]["n_other_corpora_passing_all_3"],
            "exp197_encoder_paradox_gates_of_3": r197["headline_metrics"]["encoder_paradox_gates_of_3"],
            "exp198_f108v_in_top10_after_sinkhorn": r198["headline_metrics"]["f108v_in_top10_after_sinkhorn"],
            "exp199_n_scribe_dialect_subsets_passing_3of3": r199["headline_metrics"]["n_scribe_dialect_subsets_passing_3of3"],
            "exp200_ms408_best_peeled_rel_z": r200["headline_metrics"]["ms408_best_peeled_rel_z"],
            "exp201_posctrl_perm_p": r201["headline_metrics"]["posctrl_perm_p"],
            "exp202_blind_hps_odd_even_spearman_r": r202["headline_metrics"]["blind_hps_odd_even_spearman_r"],
            "exp203_posctrl_lofo_acc": r203["headline_metrics"]["posctrl_lofo_acc"],
            "exp204_ms408_macer_agree_pct": r204["headline_metrics"]["ms408_macer_agree_pct"],
            "exp205_n_surviving_bh_fdr_005": r205["headline_metrics"]["n_surviving_bh_fdr_005"],
            "exp206_ms408_blocks_per_word": r206["headline_metrics"]["ms408_blocks_per_word"],
            "exp207_ms408_anti_cooc_z": r207["headline_metrics"]["ms408_anti_cooc_z"],
            "exp208_k15_pmihub_unanchored_top1_pct": r208["headline_metrics"]["k15_pmihub_unanchored_top1_pct"],
            "exp209_axis2_eig_z": r209["headline_metrics"]["axis2_eig_z"],
            "exp210_blind_hub_odd_even_r": r210["headline_metrics"]["blind_hub_odd_even_r"],
            "exp211_posctrl_syllable_top1_pct": r211["headline_metrics"]["posctrl_syllable_top1_pct"],
            "exp212_recipes_blind_r": r212["headline_metrics"]["recipes_blind_r"],
            "exp213_os_mean_slot": r213["headline_metrics"]["os_mean_slot"],
            "exp214_posctrl_key_hit_pct": r214["headline_metrics"]["posctrl_key_hit_pct"],
            "exp215_posctrl_anagram_char_recovery_pct": r215["headline_metrics"]["posctrl_anagram_char_recovery_pct"],
            "exp216_nomenclator_paradox_of_3": r216["headline_metrics"]["nomenclator_paradox_of_3"],
            "exp217_n_falsified": r217["headline_metrics"]["n_falsified"],
            "exp218_closest_class": r218["headline_metrics"]["closest_class"],
            "exp219_ms408_vs_celsus_graphlet_z": r219["headline_metrics"]["ms408_vs_celsus_graphlet_z"],
            "exp220_blind_odd_even_top100_hub_r": r220["headline_metrics"]["blind_odd_even_top100_hub_r"],
            "exp221_ms408_raw_vs_celsus_z": r221["headline_metrics"]["ms408_raw_vs_celsus_z"],
            "exp222_macer_line12_enrichment_z": r222["headline_metrics"]["macer_line12_enrichment_z"],
            "exp223_fused_latin_paradox_of_3": r223["headline_metrics"]["fused_latin_paradox_of_3"],
            "exp224_ms408_vs_celsus_prefix_z": r224["headline_metrics"]["ms408_vs_celsus_prefix_z"],
            "exp225_fused_latin_ecc_5gram_pct": r225["headline_metrics"]["fused_latin_ecc_5gram_pct"],
            "exp226_ms408_coreslot_excess_cmi_bits": r226["headline_metrics"]["ms408_coreslot_excess_cmi_bits"],
            "exp227_blind_odd_even_pmi_r": r227["headline_metrics"]["blind_odd_even_pmi_r"],
            "exp228_v2_max_abs_cohens_d": r228["headline_metrics"]["v2_max_abs_cohens_d"],
            "exp229_n_universal_grammar_frames": r229["headline_metrics"]["n_universal_grammar_frames"],
            "exp230_top1_A_replacement": r230["headline_metrics"]["top1_A_replacement"],
            "exp231_v3_ecc_5gram_pct": r231["headline_metrics"]["v3_ecc_5gram_pct"],
            "exp232_top40_coverage_pct": r232["headline_metrics"]["top40_coverage_pct"],
            "exp233_norm_ab_top80_jaccard": r233["headline_metrics"]["norm_ab_top80_jaccard"],
            "exp234_v4_max_abs_cohens_d": r234["headline_metrics"]["v4_max_abs_cohens_d"],
            "exp235_total_csv_rows_exported": r235["headline_metrics"]["total_csv_rows_exported"],
            "exp236_v5_max_abs_cohens_d": r236["headline_metrics"]["v5_max_abs_cohens_d"],
            "exp237_ed_bridge_slot_r": r237["headline_metrics"]["ed_bridge_slot_r"],
            "exp238_q20_odd_even_zone_r": r238["headline_metrics"]["q20_odd_even_zone_r"],
            "exp239_q20_vs_celsus_z": r239["headline_metrics"]["ms408_q20_vs_celsus_z"],
            "exp240_ms408_vs_latin_bipartite_p": r240["headline_metrics"]["ms408_vs_latin_bipartite_p"],
            "exp241_ms408_k12_avalanche_z": r241["headline_metrics"]["ms408_exp239_k12_avalanche_z"],
            "exp242_ms408_zero_leakage_avalanche_p": r242["headline_metrics"]["ms408_zero_leakage_avalanche_p"],
            "exp243_circumfix_s4_retention_pct": r243["headline_metrics"]["s4_retention_pct"],
            "exp244_pure_root_best_4d_dist": r244["headline_metrics"]["closest_4d_dist"],
            "exp245_stage2_ab_top80_jaccard": r245["headline_metrics"]["stage2_ab_top80_jaccard"],
            "exp246_s3_best_qap_z": r246["headline_metrics"]["s3_best_qap_z"],
            "exp247_s3_top50_cov_pct": r247["headline_metrics"]["s3_top50_cov_pct"],
            "exp248_s2_pmi_hub_r": r248["headline_metrics"]["s2_pmi_hub_r"],
            "exp249_attackC_best_z": r249["headline_metrics"]["attackC_best_z"],
            "exp250_top30_blind_slot_r": r250["headline_metrics"]["top30_blind_slot_r"],
            "exp251_stage2_bigram_pmi_r": r251["headline_metrics"]["blind_odd_even_pmi_r"],
            "exp252_balneo_vs_herbalB_r": r252["headline_metrics"]["balneo_vs_herbalB_odd_even_r"],
            "exp253_nomenclator_network_ratio": r253["headline_metrics"]["proximity_advantage_ratio"],
            "exp254_posctrl_block_acc": r254["headline_metrics"]["posctrl_macer_secret_block_acc"],
            "exp255_liquid_vs_botanical_auroc": r255["headline_metrics"]["blind_even_liquid_vs_botanical_auroc"],
            "exp256_stage2_nn_cosine": r256["headline_metrics"]["ms408_stage2_nn_cosine"],
            "exp257_ms408_blind_bigram_z": r257["headline_metrics"]["ms408_blind_even_bigram_z"],
            "exp258_pharma_to_recipes_rate": r258["headline_metrics"]["pharma_label_recipes_s_presence_rate"],
            "exp259_stage2_context_eff_rank": r259["headline_metrics"]["ms408_stage2_eff_rank"],
            "exp260_axis1_var_share": r260["headline_metrics"]["axis1_odd_var_share"],
            "exp261_ms408_pos_slot_r2": r261["headline_metrics"]["ms408_blind_positional_slot_r2"],
            "exp262_pharma_axis2_p": r262["headline_metrics"]["axis2_pharma_vs_non_mwu_p"],
            "exp263_folio_topic_eff_rank": r263["headline_metrics"]["ms408_folio_topic_eff_rank"],
            "exp263_odd_even_doc_corr_r": r263["headline_metrics"]["ms408_odd_even_80x80_doc_corr_r"],
            "exp265_line_start_r": r265["headline_metrics"]["odd_even_line_start_r"],
            "exp266_ms408_vs_celsus_z": r266["headline_metrics"]["ms408_vs_celsus_blind_even_z"],
            "exp267_max_interior_sort_r": r267["headline_metrics"]["max_interior_sort_abs_r"],
            "exp268_unsup_k6_section_nmi": r268["headline_metrics"]["unsup_k6_vs_section_nmi"],
            "exp269_herbalA_quire_nmi": r269["headline_metrics"]["nmi_vs_quire"],
            "exp270_3cue_doc_z": r270["headline_metrics"]["ms408_vs_celsus_3cue_doc_z"],
            "exp271_zodiac_same_season_p": r271["headline_metrics"]["same_season_perm_p"],
            "exp272_near_dup_pairs_z": r272["headline_metrics"]["z_pairs_jacc_ge50"],
            "exp273_bencao_rank1_z": r273["headline_metrics"]["rank1_blind_even_z"],
            "exp274_f57v_ring_tokens": r274["headline_metrics"]["f57v_n_ring_tokens"],
            "exp275_same_dialect_swap_rate": r275["headline_metrics"]["same_dialect_swap_rate"],
            "exp276_f57v_volvelle_cov": r276["headline_metrics"]["volvelle_body_token_coverage"],
            "exp277_shennong_z": r277["headline_metrics"]["shennong_z"],
            "exp278_sec_distinct_suffixes": r278["headline_metrics"]["n_suffix_pairs_sec_distinct_v_ge010"],
            "exp279_botanical_min_p": r279["headline_metrics"]["min_p_across_all_botanical_tests"],
            "exp280_origin_winner": r280["headline_metrics"]["winner_class"],
            "exp282_suffix_grid_r": r282["headline_metrics"]["suffix_70cell_odd_even_spearman_r"],
            "exp283_currierB_suffix_topic_z": r283["headline_metrics"]["currierB_suffix_diff_root_z"],
            "exp283_currierA_suffix_topic_z": r283["headline_metrics"]["currierA_suffix_diff_root_z"],
            "exp284_suffix_locus_r": r284["headline_metrics"]["suffix_x_locus_60cell_odd_even_r"],
            "exp285_same_root_lp_chi2": r285["headline_metrics"]["same_root_label_vs_prose_chi2"],
            "exp286_2block_purity": r286["headline_metrics"]["ms408_block_purity_2cluster"],
            "exp287_obj_proc_pmi_r": r287["headline_metrics"]["obj_proc_bipartite_odd_even_pmi_r"],
            "exp288_f57v_ring3_zod_chi2": r288["A2_f57v_ring3_glyph_coverage"]["chi2"],
            "exp289_shennong_prop_z": r289["headline_metrics"]["ms408_vs_chinese_prop_z"],
            "exp290_without_o_p": r290["headline_metrics"]["without_o_p"],
            "exp291_macer_stem4_z": r291["headline_metrics"]["macer_stem4_76herb_z"],
            "exp292_m2_bits_saved": r292["headline_metrics"]["M2_bits_saved_total"],
            "exp293_currierA_root_final_z": r293["headline_metrics"]["currierA_root_final_z"],
            "exp294_gallows_odd_even_r": r294["headline_metrics"]["gallows_28cell_odd_even_r"],
            "exp295_ms408_total_corr_pct": r295["headline_metrics"]["ms408_total_corr_pct"],
            "exp296_e_vs_o_herbal_diff": r296["headline_metrics"]["e_vs_o_herbal_diff"],
            "exp297_rfinal_odd_even_r": r297["headline_metrics"]["rfinal_70cell_odd_even_r"],
            "exp298_curB_zerodict_acc_pct": r298["headline_metrics"]["task2_curB_5slot_blind_acc_pct"],
            "exp299_latin_same_author_acc_pct": r299["headline_metrics"]["latin_same_author_celsus_28slot_acc_pct"],
            "exp300_oov_start_end_auroc": r300["headline_metrics"]["oov_zeroshot_start_vs_end_auroc"],
            "exp301_code_folio_mi_pct": r301["headline_metrics"]["ms408_code_share_of_folio_mi_pct"],
            "exp302_balneo_fdr_hits": r302["headline_metrics"]["n_fdr_survivors_of_50"],
            "exp303_pharma_lofo_auroc": r303["headline_metrics"]["lofo_5slot_jar_vs_plant_auroc"],
            "exp304_wilkins_d4": r304["headline_metrics"]["wilkins_d4"],
            "exp305_all6_labels_bal_acc": r305["global_6class_lofo"]["lofo_balanced_acc"],
            "exp306_lc_vs_lf_recipes_or": r306["cross_section_flow_contrasts"]["Lc_Jars_vs_Lf_Plants_in_Recipes_S"]["odds_ratio"],
            "exp307_wilkins_d5": r307["models"]["Wilkins_1668_Real_Character_40Genus"]["dist_5d_to_ms408"],
            "exp308_lc_left_lf_fold": r308["length_matched_prose_controls"]["lf_plus_f5_min3"]["fold"],
            "exp309_lf_shelf_fdr_hits": r309["vertical_shelf_gradient"]["n_surviving_bh_fdr_005"],
            "exp310_within_astro_lofo_auroc": r310["within_astro_Ls_Stars_vs_A_Rings"]["lofo_auroc"],
            "exp311_lf_o_peel_or": r311["productive_o_labelization_by_class"]["Lf"]["odds_ratio"],
            "exp312_lf_top_after_edy_rate": r312["quire20_slot_profiles"]["Lf_top_Ingredients"]["after_edy_rate"],
            "exp313_rulebook22_oov_start_end_auroc": r313["rulebook22_blind_even_oov_auroc"]["axis1_line_start_vs_end_oov_auroc"],
            "exp314_scribe2_5slot_folio_z": r314["single_scribe_within_5slot_folio_locking"]["Scribe2_Balneo_B"]["perm_z"],
            "exp315_q20_prog_odd_even_r": r315["odd_to_even_18cell_progression_replication"]["spearman_r"],
            "exp316_within_folio_para_burst_pp": r316["MS408_All_Prose_WithinFolio_Within5Slot"]["excess_pp"],
            "exp317_q20_pure5slot_burst_z": r317["results"]["MS408_Quire20_Pure5Slot_Unigram"]["perm_z"],
            "exp318_q20_k3_blind_r2_z": r318["k_sweep_blind_even_r2"]["K3"]["perm_z"],
            "exp319_herbal_arch2_split_r": r319["split_half_affinity_reliability_all_herbal"]["Archetype_2"]["r"],
            "exp320_q20_archetypes_tok_H": r320["kruskal_token_count"]["H"],
            "exp321_scribe1_herbalA_visual_fdr_hits": r321["Scribe1_CurrierA_Herbal_Only"]["n_fdr_005"],
            "exp322_gloss_csv_rows": r322["n_total_token_rows"],
            "exp323_scribe1_arch2_vert_both_r": r323["controlled_pairs"]["Arch2_vs_vertical_paint_centroid"]["quire_and_layout_controlled"]["r"],
            "exp324_meaning_table_pass_of_6": r324["predictions_passed_of_6"],
            "exp325_llull_residual_bits": r325["models_5d"]["Ramon_Llull_1305_ArsMagna_4Ring_Wheel"]["inv5_within_slot_residual_bits"],
            "exp326_zodiac_lz_cyclic_r": r326["zodiac_Lz_labels_calendar_5slot"]["cyclic_month_proximity"]["spearman_r_dist_vs_sim"],
            "exp327_zodiac_vowel_only_r": r327["single_slot_only_cyclic_r"]["Only_Vowel"],
            "exp328_herbal_rft_vert_ctrl_r": r328["top_10_slot_drivers_quire_and_layout_controlled"][0]["r_vert_centroid_ctrl"],
            "exp329_soft_llull_d5": r329["models_5d"]["Soft_Ramon_Llull_1305_4Ring_Wheel"]["dist_5d_to_ms408"],
            "exp330_balneo_va_pct": r330["section_profiles"]["B"]["V_a_pct"],
            "exp331_pharma_f88r_rc_diff": r331["testA_zandbergen_f88r_roots_vs_f89_complete_plants"]["score_diff_root_minus_leaf"],
            "exp332_f57v_4ring_prose_cov_pct": r332["full_4ring_union_inventory"]["all_prose_word_coverage_pct"],
            "exp333_ab_suffix_pres_pct": r333["partC_same_root_AB_5slot_preservation"]["S"]["same_dominant_value_pct"],
            "exp334_cancer_f72r3_diff_pp": r334["monthly_trajectory"][6]["a_minus_e_pp"],
            "exp335_ring3_lag13_match": r335["best_period_match_rate"],
            "exp336_zodiac_lz_month_r": r336["month_trend_spearman"]["month_vs_Lz_a_minus_e"]["r"],
            "exp337_total_rings_audited": r337["total_circular_rings_ge8_tokens"],
            "exp338_ab_cos_lift": r338["partA_currier_AB_overlap"]["vocab_cosine_lift_uni_over_raw"],
            "exp339_zodiac_4slot_frame_or": r339["partB_identical_4slot_frame_a_e_minimal_pairs"]["pooled_within_shared_frames_2x2"]["odds_ratio"],
            "exp340_herbalA_vs_recipes_zodiac_or": r340["partA_herbalA_vs_recipes_pre_post_fisher"]["odds_ratio"],
            "exp341_atlas_cov_ge2_pct": r341["corpus_token_coverage"]["pct_ge2_verified_slot_meanings"],
            "exp342_zodiac_root_mantel_r": r342["partB_cross_sign_root_sharing"]["cyclic_month_dist_vs_root_jaccard_r"],
            "exp343_solstice_cohesion_z": r343["models"]["M1_2Polarity_Solstice_Half"]["cohesion_z"],
            "exp344_atlas21_odd_even_r": r344["partA_blind_odd_to_even_replication"]["spearman_r"],
            "exp345_fixed_day_p": r345["partB_fixed_day_of_month_consistency"]["perm_p"],
            "exp346_herbal330_min_q": r346["min_global_q"],
            "exp347_balneo_pc1_r": r347["partB_blind_top_to_bottom_pc1_reliability"]["5slot_pc1_top_vs_bot_r"],
            "exp348_balneo_conjoint_bifolium_cos": r348["partB_physical_codex_structure"]["conjoint_bifolium_cos_mean"],
            "exp348_balneo_pc1_blue_pigment_r": r348["partA_visual_16d_vs_7targets"]["water_focused_pc1_5"][0]["spearman_r"],
            "exp349_va_ve_line_final_or": r349["partB_positional_bias_identical_frames"]["Line-Final_vs_Line-Medial"]["pooled_OR"],
            "exp350_q20_3zone_odd_even_r": r350["partB_3zone_recipe_template_grammar"]["odd_vs_even_folio_44dim_spearman_r"],
            "exp350_q20_ingredient_echo_p": r350["partC_within_recipe_ingredient_echo"]["content_echo_wilcoxon_p_greater"],
            "exp351_fixed_suffix_va_lf_or": r351["partB_fixed_suffix_linefinal_va_test"]["pooled_OR_within_shared_suffixes"],
            "exp352_apicius_start20_lift": r352["partA_start20_to_body80_echo"]["Apicius_Recipes_Latin_4charStem"]["lift_ratio"],
            "exp352_q20_surface_50_50_lift": r352["partB_first50_to_second50_burstiness"]["MS408_Q20_SurfaceWords"]["lift_ratio"],
            "exp353_herbalA_q20_44d_r": r353["partA_cross_section_44d_3zone_alignment"]["Herbal-A_vs_Q20-Recipes"]["spearman_r_44d"],
            "exp353_balneo_echo_lift": r353["section_profiles_and_echo"]["Balneo"]["echo_start20_to_body80"]["lift"],
            "exp354_q20_5slot_tuple_lift": r354["partA_50_50_df50_ablation_ranked"][0]["lift"],
            "exp354_q20_5slot_df25_lift": r354["partB_50_50_df25_rare_items"]["5Slot_Tuple"]["lift"],
            "exp355_top30_excess_pp": r355["top30_mean_excess_pp"],
            "exp356_balneo_5slot_tuple_lift": r356["partA_50_50_ablation"]["5Slot_Tuple"]["lift"],
            "exp356_balneo_adj_para_p": round(r356["partB_within_folio_adjacent_para_continuity"]["adj_5slot_mw_p"], 4),
            "exp357_q20_gp_steepness_or": r357["crib_H2_recipe_3zone_steepness_q20_vs_apicius"]["q20_Gp_start_vs_end_OR"],
            "exp358_5slot_ab_jaccard_lift": r358["partA_5slot_lexicon_compression_and_ab_convergence"]["AB_jaccard_lift"],
            "exp359_m3_meaningful_code_gates": r359["models"]["M3_Meaningful_Structured_Code"]["gates_passed"],
            "exp359_m2_session_drift_gates": r359["models"]["M2_NonSemantic_SessionDrift"]["gates_passed"],
            "exp360_ms408_5dial_indep_ratio": r360["MS408_All"]["independence_ratio_joint_over_sum"],
            "exp361_blind_even_3domain_acc": r361["partA_blind_4task_compositional_5dial_decoder"]["task1_blind_even_folio_3domain_accuracy"],
            "exp361_blind_q20_zone_auroc": r361["partA_blind_4task_compositional_5dial_decoder"]["task2_blind_even_q20_start_vs_end_auroc"],
            "exp362_q20_6th_layer_emp_p": r362["Q20_280_paragraphs_causal_5slot_sufficiency"]["empirical_p_6th_layer_gt_5slot"],
            "exp362_balneo_6th_layer_emp_p": r362["Balneo_81_paragraphs_causal_5slot_sufficiency"]["empirical_p_6th_layer_gt_5slot"],
            "exp363_herbalA_rare_6th_layer_p": r363["sections"]["Herbal-A"]["df20_rare_emp_p_6th_layer"],
            "exp363_balneo_rare_6th_layer_p": r363["sections"]["Balneo"]["df20_rare_emp_p_6th_layer"],
            "exp364_4ring_wheel_indep": r364["partB_wheel_simulation_vs_ms408_and_latin"]["Sim2_4Ring_Wheel_with_RFS_Coupling"]["independence_ratio"],
            "exp365_7section_zodiac_kw": r365["partB_7section_zodiac_solstice_polarity_map"]["kruskal_stat"],
            "exp366_balneo_fdr_allograph_pairs": r366["partA_sub5slot_folio_locked_tuples"]["n_fdr_lt_005"],
            "exp367_herbalA_cross_quire_vis_p": r367["partB_cross_quire_visual_similarity"]["rare_jaccard_vs_16d_visual_mantel_p"],
            "exp368_7section_medial_only_kw": r368["partA_strictly_line_medial_only"]["kruskal_stat"],
            "exp368_7section_linelen_resid_kw": r368["partB_line_length_residualization"]["residualized_7section_kruskal_stat"],
            "exp369_top_schema_dist_5d": r369["schemas_ranked_closest_to_ms408"][0]["dist_5d_to_ms408"],
            "exp370_f57v_global_rank": r370["partB_landmark_ranks"]["f57v"]["global_rank"],
            "exp370_f57v_anomaly": r370["partB_landmark_ranks"]["f57v"]["global_22d_anomaly"],
            "exp371_f66r_margin_vs_body_p": r371["partC_f66r_and_f116v"]["f66r_margin_gt_body_zod_llr_mw_p"],
            "exp371_rosettes_rings_vs_prose_p": r371["partB_rosettes_f85_f86_foldout"]["rings_vs_prose_Va_Ve_fisher_p"],
            "exp372_f66r_z1_currierA_or": r372["partC_zone1_currier_AB_reverse_lookup"]["A_vs_B_OR"],
            "exp373_pharma_labels_va_or": r373["per_section_comparison"][1]["va_OR"],
            "exp373_n_sections_labels_gt_body_va": r373["n_sections_labels_higher_Va"],
            "exp374_f3r_sm_pct": r374["partB_top_anomalous_prose_folios"][0]["S_m_pct"],
            "exp374_gpf_para_start_r": r374["partA_layout_mechanics_correlations"]["Gp_Gf_rate_vs_para_start_rate_r"],
            "exp375_f3r_interior_m_or": r375["partA_interior_m_distribution"]["f3r_vs_rest_interior_OR"],
            "exp376_bireg_labels_vs_prose_n": r376["partA_same_folio_labels_vs_prose_scan"]["n_biregister_crossing_zero_fdr"],
            "exp377_sp_wrap_retention_pct": r377["key_channels"]["S_to_P_domino"]["wrap_retention_pct"],
            "exp377_rf_rf_wrap_retention_pct": next(r["wrap_retention_pct"] for r in r377["all_25_transitions_sorted"] if r["transition"] == "RF_t -> RF_t+1"),
            "exp378_ab_sp_invariance_r": r378["partB_currierAB_syntax_invariance"]["S_to_P_AB_spearman_r"],
            "exp378_s_edy_to_p_qo_or": r378["partA_top_attracted_S_to_P"][0]["odds_ratio"],
            "exp379_apicius_sp_wrap_retention_pct": r379["Latin_Apicius_Wrapped_25Pair"]["S_to_P_retention_pct"],
            "exp379_macer_sp_wrap_retention_pct": r379["Latin_Macer_Wrapped_25Pair"]["S_to_P_retention_pct"],
            "exp380_total_blind_gain_bpt": r380["stepwise_gains_bits_per_token"]["Total_T0_to_T4_gain"],
            "exp380_total_bits_saved_even": r380["stepwise_gains_bits_per_token"]["Total_bits_saved_on_blind_even_half"],
            "exp381_prefix_payload_share_pct": r381["partA_per_dial_residual_entropy"]["P_Prefix"]["share_of_remaining_payload_pct"],
            "exp381_section_residual_kw": r381["partB_section_residual_entropy"]["kruskal_stat"],
            "exp382_suffix_minpair_dom_r": r382["partA_5dial_minimal_pair_commutation_matrix"]["S_Suffix"]["blind_odd_even_domain_r"],
            "exp383_syntax_res_pmi_r": r383["partA_blind_odd_to_even_syntax_residual_pmi"]["spearman_r"],
            "exp383_idioms_blind_even_lift": r383["partB_odd_discovered_idioms_blind_even_test"]["blind_even_lift_over_syntax"],
            "exp384_idioms_wrap_or": r384["partA_blind_even_line_wrap_cohesion"]["inline_vs_wrap_OR"],
            "exp385_prefix_110cell_r": r385["blind_odd_even_full_matrix_spearman_r"],
            "exp386_trigram_even_obs": r386["MS408_5Dial_Trigrams"]["blind_even_obs_sum"],
            "exp387_latin_5attr_d5d": r387["winner_dist_5d"],
            "exp388_zodiac_solstice_or": r388["Landmark2_Zodiac_External_Physical_Attributes"]["PreSolstice_vs_PostSolstice_VaVe_OR"],
            "exp389_5col_grid_d5d": r389["winner_dist_5d"],
            "exp390_rf_pgv_top3_acc_pct": r390["partA_factor_decomposition_RF_prediction"]["Given_PGV"]["blind_even_top3_acc_pct"],
            "exp391_tablebound_latin_d5d": r391["TableBound_Real_Latin_5Col_Encoder"]["dist_5d_to_MS408"],
            "exp392_word_entropy_retained_pct": r392["information_theoretic_budget"]["pct_Latin_word_entropy_retained"],
            "exp393_code_to_latin_even_z": r393["blind_even_50x50_ppmi_alignment"]["perm_z"],
            "exp394_mhg_raw_wrap_pct": r394["models"]["MHG_German_Raw_Wrapped"]["I2_S_to_P_wrap_retention_pct"],
            "exp395_f75r_lofo_slot_r": r395["f75r_Balneo_FullPage_Decoding"]["blind_LOFO_slot_order_spearman_r"],
            "exp396_cappelli_shape_r": r396["observed_visual_bijection_spearman_r"],
            "exp397_ms408_zipf_stroke_r": r397["zipf_stroke_law_MS408"]["spearman_r_strokes_vs_freq"],
            "exp398_q20_50_50_echo_lift": r398["MS408_Q20_StarParagraphs"]["within_recipe_50_50_5dial_echo_lift"],
            "exp399_codex_pos_lofo_pct": r399["pct_folios_positive_lofo_r"],
            "exp400_codex_mean_lofo_r": r400["verified_structural_pillars"]["codex_wide_blind_LOFO_mean_r"],
            "exp401_fixed_cappelli_latin_hit_pct": r401["regime1_fixed_visual_cappelli_MS408"]["latin_dict4_hit_pct"],
            "exp401_posctrl_macer_hit_pct": r401["positive_control_cappelli_macer_latin_hit_pct"],
            "exp402_zodiac_cappelli_p": r402["Zodiac_Cappelli_SignMonth_Alignment"]["perm_p_1000x"],
            "exp403_cappelli_bigram_225_r": r403["Axis3_CharBigramMatrix_225cells"]["spearman_r"],
            "exp403_cappelli_bigram_225_p": r403["Axis3_CharBigramMatrix_225cells"]["perm_p_10000x"],
            "exp404_interior_bigram_15x15_r": r404["strict_word_interior_only_15x15"]["spearman_r"],
            "exp404_interior_bigram_15x15_p": r404["strict_word_interior_only_15x15"]["perm_p_10000x"],
            "exp405_fixed_ligature_latin_hit_pct": r405["regime1_fixed_15c_ligature_MS408"]["latin_dict4_hit_pct"],
            "exp406_fixed_abjad_latin_skel_pct": r406["regime1_fixed_visual_consonants_MS408"]["latin_skel_hit_pct"],
            "exp406_fixed_abjad_latin_p": r406["regime1_fixed_visual_consonants_MS408"]["latin_perm_p_1000x"],
            "exp407_anagram_latin_pct": r407["ms408_cappelli_transposition_tests"]["anag_lat"]["obs_full_even_pct"],
            "exp408_posctrl_bijective_hit_pct": r408["positive_control_bijective_encrypted_macer_latin"]["blind_dict4_hit_pct"],
            "exp408_ms408_bijective_latin_pct": r408["ms408_strictly_bijective_blind_even"]["Latin"]["blind_dict4_hit_pct"],
            "exp409_cappelli15_top_mean_z": r409["cappelli_15glyph_language_ranking"][0]["combined_mean_z"],
            "exp409_raw13_pinyin_bigram_r": next(x["interior_bigram_r"] for x in r409["raw_13glyph_language_ranking"] if x["language"] == "Raw_Mandarin_Pinyin"),
            "exp410_ms408_ioc_peak_ratio": r410["partA_friedman_ioc_periodic_scan_p1_to_20"]["MS408_Voynich"]["peak_to_base_ratio"],
            "exp410_3pos_ms408_hit_pct": r410["partB_position_dependent_3alphabet_bijective_sa"]["MS408_Voynich_to_Latin"]["blind_even_dict4_hit_pct"],
            "exp411_homophonic_posctrl_hit_pct": r411["homophone_merge_plus_bijective_sa"]["PosCtrl_28Sym_Homophonic_Latin"]["blind_dict4_hit_pct"],
            "exp411_homophonic_ms408_hit_pct": r411["homophone_merge_plus_bijective_sa"]["MS408_Voynich_22to18_Merged"]["blind_dict4_hit_pct"],
            "exp412_classical_ciphers_falsified": r412["n_classical_cipher_families_falsified_with_posctrl"],
            "exp413_null_stego_best_ms408_pct": r413["best_ms408_null_subset"]["blind_even_dict4_hit_pct"],
            "exp414_cardan_max_ms408_cov_pct": r414["max_ms408_channel_cov_pct"],
            "exp415_book_cipher_d5d": r415["Book_Cipher_15c_Wrapped_Latin"]["dist_5d_to_MS408"],
            "exp416_q20_fwd_bwd_ratio": r416["MS408_Q20_3Zone_Transition"]["fwd_to_bwd_ratio"],
            "exp417_ab_conv_top1_pct": r417["blind_even_B_suffix_prediction"]["A_to_B_conv_top1_acc_pct"],
            "exp417_ab_conv_gain_bpt": r417["blind_even_B_suffix_prediction"]["mean_folio_ce_gain_bpt"],
            "exp418_top1_rosetta_folio": r418["top10_rosetta_candidate_folios"][0]["folio"],
            "exp419_pooled_5dial_overlap": r419["pooled_mean_5dial_overlap"],
            "exp420_f49v_row_key_p": r420["folios"]["f49v"]["H1_row_by_row_init_match"]["perm_p_5000x"],
            "exp421_pharma_lf_in_q20_pct": r421["pharma_label_inventory"]["Lf_in_Q20_pct"],
            "exp421_pharma_lf_q20_pos": r421["q20_paragraph_position_of_traced_labels"]["Lf_only_mean_para_pos"],
            "exp422_lf_left_odd_even_r": r422["blind_odd_even_replication"]["left_neighbor_5dial_profile"]["spearman_r"],
            "exp423_3section_triangle_or": r423["contingency_122_Lf_labels_Herbal_x_Q20"]["odds_ratio"],
            "exp424_lc_global_hapax_pct": r424["codex_wide_hapax_test"]["Lc_hapax_pct"],
            "exp424_lc_mean_len": r424["word_length_test"]["Lc_mean_len"],
            "exp425_rare_med_triangle_or": r425["freq_controlled_rare_medium_le30_triangle"]["odds_ratio"],
            "exp426_shelf_root_canopy_r": r426["herbal_visual_coupling"]["top_minus_bot_Lf_vs_root_to_canopy_ratio"]["spearman_r"],
            "exp427_q20_2chan_odd_even_r": r427["blind_odd_even_3x3_replication"]["spearman_r"],
            "exp427_proc_to_proc_obs": r427["within_line_transition_vs_1000x_shuffle"]["PROC_to_PROC_obs"],
            "exp428_lf_16d_fdr_hits": r428["bh_fdr_lt_005_pairs"],
            "exp428_lf_16d_odd_even_r": r428["blind_odd_even_replication"]["spearman_r"],
            "exp429_q20_4chan_kw_h": r429["kruskal_wallis_4channel_position"]["H"],
            "exp429_q20_4x4_odd_even_r": r429["blind_odd_even_4x4_replication"]["spearman_r"],
            "exp429_edy_to_qo_asym": r429["directed_asymmetry_vs_1000x_shuffle"]["QO_to_EDY_vs_rev"]["asym"],
            "exp430_same_pharma_q20_ratio": r430["same_pharma_folio_on_q20_paras"]["ratio_same_over_diff"],
            "audit_positive_claims_surviving_bh_fdr_005": fdr_audit["multiple_testing_summary"]["n_positive_claims_surviving_bh_fdr_005"],
        },
    }
    (ROOT / "results/summary_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    figs = generate_figures()

    print("\n" + "=" * 88)
    print(f"SUITE COMPLETED CLEANLY IN {manifest['runtime_sec']}s -> results/summary_manifest.json + {len(figs)} SVG figures")
    print("=" * 88)


if __name__ == "__main__":
    main()
