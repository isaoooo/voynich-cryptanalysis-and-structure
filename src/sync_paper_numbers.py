#!/usr/bin/env python3
"""
Auto-syncs key empirical metrics from `results/*.json` into `paper/numbers.tex`
so `paper/main.tex` can never drift out of sync with the reproducible experiment suite.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def sync_paper_numbers() -> Path:
    def load(name):
        return json.loads((ROOT / "results" / name).read_text(encoding="utf-8"))

    fdr = load("fdr_and_integrity_audit.json")
    r79 = load("exp79_holdout_19gate_and_perplexity.json")
    r90 = load("exp90_semantic_generative_comparison.json")
    r121 = load("exp121_subclause_syntactic_archetypes.json")
    r123 = load("exp123_sae_causal_steering_and_ablation.json")
    r124 = load("exp124_dinov2_handwriting_manifold.json")
    r125 = load("exp125_global_first_occurrence_oov.json")
    r126 = load("exp126_lexical_cache_spatial_decay.json")
    r129 = load("exp129_zero_eva_dinov2_visual_glyphs.json")
    r130 = load("exp130_full_page_deep_transformer_horizon.json")
    r133 = load("exp133_residual_semantic_space_and_cka_geometry.json")
    r134 = load("exp134_constrained_em_decipherment_and_prereg_semantic.json")
    r135 = load("exp135_binarized_zero_eva_visual_grammar.json")["135_binarized_zero_eva_visual_grammar"]
    r137 = load("exp137_rope_single_model_window_scaling.json")["window_bpc"]
    r138 = load("exp138_pigment_palette_and_soft_em_audit.json")
    r139 = load("exp139_strictly_inductive_zero_eva.json")["139_strictly_inductive_zero_eva"]["inductive_quantization"]["K=40"]
    r143 = load("exp143_final_graduation_generator_and_adversarial_critic.json")
    r144 = load("exp144_folio_hapax_anatomy_and_graduation_reexam.json")
    r145 = load("exp145_semantic_vs_meaningless_loco_benchmark.json")
    r146 = load("exp146_slot_orthogonalized_pure_topics_and_external_alignment.json")
    r147 = load("exp147_authentic_natural_language_typology_and_agglutination.json")
    r150 = load("exp150_shorthand_notation_typology_and_currier_a_topics.json")
    r151 = load("exp151_phase7_trackA_latent_script_farm.json")
    r154 = load("exp154_phase7_bayesian_mdl_tournament.json")
    r156 = load("exp156_causal_hierarchical_vae_and_padding_fix.json")
    r157 = load("exp157_authentic_real_notation_typology.json")
    r159 = load("exp159_stratified_clip_and_diagram_topology.json")
    r161 = load("exp161_formal_grammar_nesting_and_temp1_domino.json")
    r162 = load("exp162_unified_medieval_nonprose_typology.json")
    r163 = load("exp163_quire20_msa_boilerplate_vs_slots.json")
    r164 = load("exp164_domino_mismatch_pairs_and_scaling.json")
    r165 = load("exp165_zodiac_rosettes_and_4transcriber_ensemble.json")
    r166 = load("exp166_torus_manifold_physical_table.json")
    r167 = load("exp167_tda_persistent_homology.json")
    r169 = load("exp169_minimal_discrete_pfst_discovery.json")
    r170 = load("exp170_rosettes_topological_archaeology.json")
    r171 = load("exp171_torus_coordinate_grid_and_axes.json")
    r172 = load("exp172_nonequilibrium_probability_current.json")
    r173 = load("exp173_modulation_spectrum_and_hurst.json")
    r174 = load("exp174_rosettes_fold_state_archaeology.json")
    r175 = load("exp175_phylogenetic_splits_network_reticulation.json")
    r176 = load("exp176_error_correcting_code_audit.json")
    r178 = load("exp178_manuscript_genesis_4workshops.json")
    r179 = load("exp179_ecc_audit_and_self_repair.json")
    r180 = load("exp180_five_workshop_showdown.json")
    r181 = load("exp181_parchment_provenance_archaeology.json")
    r182 = load("exp182_external_research_integration_audit.json")
    r183 = load("exp183_parchment_block_audit_and_skin_order.json")
    r184 = load("exp184_codex_event_stratigraphy.json")
    r185 = load("exp185_external_generator_arena.json")
    r186 = load("exp186_ghost_codex_contact_network.json")
    r187 = load("exp187_physics_text_boundary_alignment.json")
    r188 = load("exp188_ghost_line_breaks_vorlage_scan.json")
    r189 = load("exp189_semantic_prior_slot_decoder.json")
    r190 = load("exp190_chromatic_ghost_contacts.json")
    r191 = load("exp191_highpass_rebinding_forensics.json")
    r192 = load("exp192_degree_preserving_pmi_showdown.json")
    r193 = load("exp193_timm_plus_reset_adversarial_duel.json")
    r194 = load("exp194_adversarial_forgery_audit.json")
    r195 = load("exp195_full_highpass_ghost_scan.json")
    r196 = load("exp196_cross_corpus_3way_paradox.json")
    r197 = load("exp197_paradox_anatomy_and_3of3_solver.json")
    r198 = load("exp198_sinkhorn_mnn_ghost_contacts.json")
    r199 = load("exp199_decipherment_paradigm_and_scribe_invariance.json")
    r200 = load("exp200_peeled_core_multilingual_decipherment.json")
    r201 = load("exp201_zodiac_month_crib_phonetic_attack.json")
    r202 = load("exp202_hps_triad_ingredient_dossier.json")
    r203 = load("exp203_zodiac_latin_month_deep_audit.json")
    r204 = load("exp204_multicue_anchored_decipherment_solver.json")
    r205 = load("exp205_hps_top25_visual_botanical_alignment.json")
    r206 = load("exp206_syllabic_ligature_decipherment_probe.json")
    r207 = load("exp207_galenic_humoral_antipmi_grid.json")
    r208 = load("exp208_multicue_crib_phase_transition.json")
    r209 = load("exp209_scribe1_opposition_spectral_dissection.json")
    r210 = load("exp210_golden_pmi_hub_top15_dossier.json")
    r211 = load("exp211_full_corpus_block_syllable_qap.json")
    r212 = load("exp212_axis2_cross_section_blind_transfer.json")
    r213 = load("exp213_golden_hub_role_anatomy.json")
    r214 = load("exp214_external_keys_and_homophonic_multiscript_showdown.json")
    r215 = load("exp215_sorted_letter_anagram_cipher_audit.json")
    r216 = load("exp216_renaissance_nomenclator_cipher_test.json")
    r217 = load("exp217_12cipher_elimination_scorecard.json")
    r218 = load("exp218_final_2class_nomenclator_vs_notation_showdown.json")
    r219 = load("exp219_nomenclator_word_graphlet_attack.json")
    r220 = load("exp220_nomenclator_crib_targets_dossier.json")
    r221 = load("exp221_function_word_nomenclator_attack.json")
    r222 = load("exp222_herbal_line1_plant_name_extractor.json")
    r223 = load("exp223_preposition_fused_nomenclator_test.json")
    r224 = load("exp224_prefix_preposition_alignment_attack.json")
    r225 = load("exp225_fused_nomenclator_graduation_audit.json")
    r226 = load("exp226_prepositional_government_prefix_suffix.json")
    r227 = load("exp227_circumfix_inventory_and_replication.json")
    r228 = load("exp228_compact_circumfix_nomenclator_v2.json")
    r229 = load("exp229_circumfix_functional_dissection.json")
    r230 = load("exp230_currier_b_edy_replacement_map.json")
    r231 = load("exp231_rigid_phonotactic_nomenclator_v3.json")
    r232 = load("exp232_circumfix_paradigm_export.json")
    r233 = load("exp233_currier_ab_unified_normalization_test.json")
    r234 = load("exp234_calibrated_nomenclator_v4_showdown.json")
    r235 = load("exp235_unified_235exp_preprint_audit.json")
    r236 = load("exp236_pareto_breakthrough_nomenclator_v5.json")
    r237 = load("exp237_normalized_ab_cross_dialect_crib_attack.json")
    r238 = load("exp238_quire20_recipe_template_and_csv.json")
    r239 = load("exp239_q20_recipe_zone_latin_alignment.json")
    r240 = load("exp240_circumfix_case_paradigm_inversion.json")
    r241 = load("exp241_anchored_q20_recipe_avalanche_test.json")
    r242 = load("exp242_zero_leakage_odd_even_avalanche_audit.json")
    r243 = load("exp243_circumfix_causal_anatomy_phonotactic_vs_topic.json")
    r244 = load("exp244_pure_root_multilingual_network_showdown.json")
    r245 = load("exp245_root_internal_allomorph_homophone_discovery.json")
    r246 = load("exp246_skeleton_root_5language_showdown.json")
    r247 = load("exp247_skeleton_lexicon_size_and_top50_dossier.json")
    r248 = load("exp248_stage2_root_topic_and_ab_validation.json")
    r249 = load("exp249_stage2_triple_decipherment_attack.json")
    r250 = load("exp250_250exp_golden_stage2_crib_dossier.json")
    r251 = load("exp251_stage2_phrase_collocation_and_dosage_audit.json")
    r252 = load("exp252_balneo_recipes_liquid_bridge_cribs.json")
    r253 = load("exp253_stage2_network_nomenclator_vs_notation_verdict.json")
    r254 = load("exp254_syllable_abbreviation_block_lm_decoder.json")
    r255 = load("exp255_rosetta_4domain_csp_recipe_decoder.json")
    r256 = load("exp256_pmi_gap_homophone_polysemy_diagnostic.json")
    r257 = load("exp257_rosetta_codebook_inversion_vs_latin.json")
    r258 = load("exp258_pharma_jar_to_herbal_folio_1to1_cribs.json")
    r259 = load("exp259_nn_cosine_symmetry_language_vs_lookup_table.json")
    r260 = load("exp260_rank3_svd_axes_complete_anatomy.json")
    r261 = load("exp261_3to4_slot_record_grammar_and_line_decoder.json")
    r262 = load("exp262_pharma_labels_on_3axes_and_4slots.json")
    r263 = load("exp263_folio_level_topic_cooccurrence_vs_macer.json")
    r264 = load("exp264_line_transposition_vs_bulleted_list_verdict.json")
    r265 = load("exp265_margin_anchor_closed_set_vs_latin_frames.json")
    r266 = load("exp266_folio_topic_graph_qap_vs_macer.json")
    r267 = load("exp267_line_internal_transposition_key_audit.json")
    r268 = load("exp268_folio_topic_clustering_and_herbal_subtopics.json")
    r269 = load("exp269_herbalA_3subtopics_vs_visual_and_quire_features.json")
    r270 = load("exp270_3cue_anchored_folio_graph_qap.json")
    r271 = load("exp271_zodiac_4seasons_vs_body_stage2_roots.json")
    r272 = load("exp272_near_duplicate_lines_and_recipe_variants.json")
    r273 = load("exp273_multilingual_folio_graph_qap_showdown.json")
    r274 = load("exp274_external_script_and_key_folios_audit.json")
    r275 = load("exp275_parallel_lines_affix_swap_grammar.json")
    r276 = load("exp276_f57v_4ring_cipher_wheel_audit.json")
    r277 = load("exp277_bencao_vs_shennong_macer_celsus_genre_control.json")
    r278 = load("exp278_f57v_13glyph_key_and_suffix_allomorph_verdict.json")
    r279 = load("exp279_concrete_botanical_folio_crib_attack.json")
    r280 = load("exp280_plaintext_existence_3way_verdict.json")
    r281 = load("exp281_taxonomic_code_factorability_decomposition.json")
    r282 = load("exp282_prefix_x_suffix_taxonomic_table_atlas.json")
    r283 = load("exp283_taxonomic_prefix_semantic_coherence_test.json")
    r284 = load("exp284_suffix_classifier_topic_and_label_anatomy.json")
    r285 = load("exp285_same_root_minimal_pair_classifier_grammar.json")
    r286 = load("exp286_prefix_x_suffix_taxonomic_hierarchy_and_block_code.json")
    r287 = load("exp287_block1_operator_and_block0_object_process_grammar.json")
    r288 = load("exp288_routeA_astronomical_zodiac_f57v_f116v_anchor_hunt.json")
    r289 = load("exp289_routeB_historical_taxonomic_and_multilingual_crib_propagation.json")
    r290 = load("exp290_f57v_ring3_vs_zodiac_12signs_dissection.json")
    r291 = load("exp291_shennong_catalog_propagation_anatomy_and_latin_catalog_control.json")
    r292 = load("exp292_block0_block1_syntax_mdl_compression_and_290_milestone.json")
    r293 = load("exp293_stage2_root_internal_semantic_classifier_test.json")
    r294 = load("exp294_gallows_4letters_ktpf_functional_dissection.json")
    r295 = load("exp295_3layer_hierarchy_prefix_root_suffix_information_tree.json")
    r296 = load("exp296_vowel_eoa_minimal_pair_semantic_coordinates.json")
    r297 = load("exp297_root_final_classifier_atlas_and_5slot_codebook.json")
    r298 = load("exp298_zero_dictionary_5slot_code_folio_classifier.json")
    r299 = load("exp299_zero_dict_28slot_vs_natural_latin_3genre_control.json")
    r300 = load("exp300_300exp_milestone_5slot_code_decoder_and_structural_translation.json")
    r301 = load("exp301_5slot_code_vs_residual_root_id_information_budget.json")
    r302 = load("exp302_balneo_visual_water_nymphs_vs_5slot_code.json")
    r303 = load("exp303_pharma_jar_plant_counts_vs_5slot_code.json")
    r304 = load("exp304_semitic_templatic_vs_apriori_taxonomic_5slot_showdown.json")
    r305 = load("exp305_all_label_types_5slot_physical_taxonomy.json")
    r306 = load("exp306_physical_label_to_prose_and_recipe_tracking.json")
    r307 = load("exp307_historical_wilkins_and_pharmacopoeia_code_showdown.json")
    r308 = load("exp308_pharma_jar_lc_compound_decomposition_test.json")
    r309 = load("exp309_pharma_lf_shelf_row_position_and_jar_proximity.json")
    r310 = load("exp310_celestial_stars_ls_vs_zodiac_lz_confound_controlled_audit.json")
    r311 = load("exp311_po_stripped_label_root_to_ring_and_prose_matching.json")
    r312 = load("exp312_pharma_top_shelf_ingredients_in_quire20_recipes.json")
    r313 = load("exp313_90fig_milestone_unified_5slot_physical_functional_rulebook.json")
    r314 = load("exp314_within_5slot_residual_0657bits_anatomy.json")
    r315 = load("exp315_quire20_starred_recipe_4element_flow_grammar.json")
    r316 = load("exp316_residual_id_burstiness_and_local_topic_vs_latin.json")
    r317 = load("exp317_5slot_sequence_phrase_burstiness_within_recipes.json")
    r318 = load("exp318_quire20_239_recipes_unsupervised_5slot_clustering.json")
    r319 = load("exp319_herbal_128folios_to_quire20_recipe_archetypes_matching.json")
    r320 = load("exp320_320exp_milestone_q20_archetypes_structure_and_gallows.json")
    r321 = load("exp321_herbal_archetypes_vs_16d_botanical_visual_features.json")
    r322 = load("exp322_q20_3archetypes_structural_translation_catalog_csv.json")
    r323 = load("exp323_scribe1_herbal_root_canopy_quire_controlled_verdict.json")
    r324 = load("exp324_5slot_hypothetical_meaning_table_blind_consistency_test.json")
    r325 = load("exp325_raimundus_lullus_ars_magna_combinatorial_wheel_showdown.json")
    r326 = load("exp326_marginal_month_names_and_f116v_anchor_5slot_bridge.json")
    r327 = load("exp327_zodiac_12month_seasonal_slot_drivers_and_humoral_axes.json")
    r328 = load("exp328_herbal_root_vs_canopy_slot_drivers_and_pharma_bridge.json")
    r329 = load("exp329_calibrated_lullian_wheel_5d_victory_and_f57v_ring_map.json")
    r330 = load("exp330_zodiac_warm_cold_vowel_axis_cross_section_and_humoral_test.json")
    r331 = load("exp331_herbal_t_root_markers_blind_pharma_lf_cross_validation.json")
    r332 = load("exp332_f57v_4ring_volvelle_combinatorial_generation_test.json")
    r333 = load("exp333_currier_a_vs_b_5slot_conversion_table_and_herbal_b_visual_audit.json")
    r334 = load("exp334_zodiac_12month_trajectory_and_within_month_decan_vowel_audit.json")
    r335 = load("exp335_f57v_ring3_17char_periodicity_vs_zodiac_lz_direct_mapping.json")
    r336 = load("exp336_zodiac_solstice_flip_labels_vs_rings_confound_control.json")
    r337 = load("exp337_f57v_4x13_motif_vs_all_circular_diagrams.json")
    r338 = load("exp338_ab_unified_ol_or_edy_roots_vs_latin_alignment.json")
    r339 = load("exp339_zodiac_lz_a_vs_e_minimal_pairs_and_slot_template_anatomy.json")
    r340 = load("exp340_340exp_milestone_zodiac_warm_cold_bridge_to_herbal_and_q20.json")
    r341 = load("exp341_unified_verified_5slot_meaning_atlas_csv.json")
    r342 = load("exp342_zodiac_12signs_nymph_root_sharing_and_cross_month_network.json")
    r343 = load("exp343_medieval_4humors_7planets_12signs_llull9_information_match.json")
    r344 = load("exp344_100fig_milestone_full_manuscript_5slot_decoder_audit.json")
    r345 = load("exp345_zodiac_140_peeled_roots_recurrent_calendar_rules.json")
    r346 = load("exp346_herbalA_remaining_slots_vs_16d_visual_anatomy_ctrl.json")
    r347 = load("exp347_balneo_20folios_hidden_subclusters_and_sequential_structure.json")
    r348 = load("exp348_balneo_6locked_slots_vs_16d_visual_and_bifolium_structure.json")
    r349 = load("exp349_zodiac_va_ve_minimal_pairs_positional_and_cross_section_semantics.json")
    r350 = load("exp350_q20_star_paragraphs_autonomous_recipe_templates_and_zone_grammar.json")
    r351 = load("exp351_va_ve_linefinal_law_vs_zodiac_solstice_reconciliation.json")
    r352 = load("exp352_q20_ingredient_echo_vs_authentic_latin_recipe_positive_controls.json")
    r353 = load("exp353_cross_section_3zone_grammar_and_paragraph_echo_herbalA_balneo_q20.json")
    r354 = load("exp354_q20_paragraph_echo_5slot_factor_ablation.json")
    r355 = load("exp355_q20_top_repeating_surface_words_cross_section_reverse_map.json")
    r356 = load("exp356_balneo_paragraph_root_echo_and_bifolium_blue_water_coupling.json")
    r357 = load("exp357_route1_medieval_galenic_and_calendrical_crib_triangulation.json")
    r358 = load("exp358_route1_5slot_vocabulary_compression_and_ab_crib_dictionary.json")
    r359 = load("exp359_route2_meaningful_code_vs_nonsemantic_generator_showdown.json")
    r360 = load("exp360_360exp_milestone_5dial_compositional_independence_and_capacity.json")
    r361 = load("exp361_compositional_5dial_structural_decoding_of_real_pages.json")
    r362 = load("exp362_residual_semantic_information_beyond_5dials_stress_test.json")
    r363 = load("exp363_folio_level_6th_layer_causal_sufficiency_across_all_sections.json")
    r364 = load("exp364_f57v_4ring_wheel_vs_5dial_orthogonality_and_slot_mapping.json")
    r365 = load("exp365_blind_5dial_decoder_full_manuscript_pharma_cosmo_astro_map.json")
    r366 = load("exp366_balneo_6th_layer_sub5slot_variant_anatomy.json")
    r367 = load("exp367_herbalA_95folios_5slot_shared_pairs_visual_vs_quire_control.json")
    r368 = load("exp368_7section_solstice_polarity_line_medial_only_confound_control.json")
    r369 = load("exp369_5dial_entropy_allocation_vs_historical_schemas.json")
    r370 = load("exp370_370exp_milestone_full_ms_226folio_5dial_anomaly_and_key_scanner.json")
    r371 = load("exp371_f1r_rosettes_f85v2_and_f116v_5dial_decoding_profile.json")
    r372 = load("exp372_f66r_margin_key_column_vs_body_prose_index_audit.json")
    r373 = load("exp373_all_sections_same_page_labels_vs_prose_5dial_dissociation.json")
    r374 = load("exp374_110fig_milestone_top_anomalous_folios_f3r_f4r_f65v_anatomy.json")
    r375 = load("exp375_f3r_interior_m_anomaly_and_all_ms408_interior_m_audit.json")
    r376 = load("exp376_cross_section_bi_register_pages_and_currierAB_bridge_audit.json")
    r377 = load("exp377_5dial_bigram_transition_grammar_and_markov_predictability.json")
    r378 = load("exp378_5dial_s_to_p_and_s_to_g_exact_syntax_transition_rules.json")
    r379 = load("exp379_5dial_vs_latin_25pair_syntax_wrap_reset_contrast.json")
    r380 = load("exp380_380exp_milestone_unified_5dial_grammar_mdl_and_perplexity_audit.json")
    r381 = load("exp381_5dial_residual_entropy_decomposition_by_dial_and_section.json")
    r382 = load("exp382_5dial_minimal_pair_semantic_contrast_atlas.json")
    r383 = load("exp383_syntax_controlled_high_pmi_5dial_phrase_and_idiom_atlas.json")
    r384 = load("exp384_syntax_residual_idioms_positional_and_zone_anatomy.json")
    r385 = load("exp385_prefix_12values_complete_semantic_and_functional_atlas.json")
    r386 = load("exp386_trigram_5dial_idioms_beyond_bigram_markov_audit.json")
    r387 = load("exp387_routeA_real_medieval_latin_5attribute_code_collision.json")
    r388 = load("exp388_routeB_external_physical_anchors_pharma_zodiac_f116v.json")
    r389 = load("exp389_routeC_untested_encodings_abjad_abbrev_grid_pinyin_collision.json")
    r390 = load("exp390_390exp_milestone_rf_lookup_table_reverse_engineering.json")
    r391 = load("exp391_table_bound_5col_latin_encoder_d5d_closure_test.json")
    r392 = load("exp392_table_bound_5col_encoder_invertibility_and_decipherability.json")
    r393 = load("exp393_option1_5dial_code_to_latin_5attr_code_direct_matching.json")
    r394 = load("exp394_option2_medieval_german_and_occitan_5dial_collision.json")
    r395 = load("exp395_option3_fullpage_structural_table_decoding_f75r_f107r.json")
    r396 = load("exp396_paleographic_cappelli_glyph_shape_to_function_audit.json")
    r397 = load("exp397_glyph_stroke_complexity_zipf_ergonomics_vs_latin.json")
    r398 = load("exp398_circa_instans_antidotarium_slot_structure_vs_q20.json")
    r399 = load("exp399_full_codex_224folio_operational_table_atlas_csv.json")
    r400 = load("exp400_400exp_milestone_grand_synthesis_and_decipherment_boundary.json")
    r401 = load("exp401_cappelli_direct_expansion_lexical_hit_test.json")
    r402 = load("exp402_cappelli_expansion_on_zodiac_pharma_f116v_anchors.json")
    r403 = load("exp403_cappelli_shape_vs_phonetic_double_dissociation.json")
    r404 = load("exp404_cappelli_bigram_225cell_driver_dissection.json")
    r405 = load("exp405_multichar_ligature_and_syllable_cappelli_expansion.json")
    r406 = load("exp406_vowel_elided_abjad_and_consonantal_skeleton_latin_test.json")
    r407 = load("exp407_transposition_reversal_anagram_cappelli_test.json")
    r408 = load("exp408_strictly_bijective_mcmc_cipher_solver_3languages.json")
    r409 = load("exp409_cappelli_interior_bigram_language_family_fingerprint.json")
    r410 = load("exp410_410exp_milestone_polyalphabetic_alberti_ioc_and_pos_mcmc.json")
    r411 = load("exp411_homophonic_15c_italian_cipher_clustering_and_solver.json")
    r412 = load("exp412_5dial_taxonomic_hierarchy_vs_medieval_pharmacopoeia_tree.json")
    r413 = load("exp413_steganographic_null_char_stripping_cipher_test.json")
    r414 = load("exp414_cardan_grille_and_periodic_extraction_stego_test.json")
    r415 = load("exp415_untested_language_families_phonotactic_collision.json")
    r416 = load("exp416_q20_3zone_idioms_vs_medieval_latin_recipe_phrases.json")
    r417 = load("exp417_currier_ab_deterministic_5dial_conversion_table.json")
    r418 = load("exp418_codex_wide_top10_rosetta_candidate_folios_ranking.json")
    r419 = load("exp419_rosetta_top4_folios_label_to_prose_exact_bridge_anatomy.json")
    r420 = load("exp420_420exp_milestone_f49v_and_f66r_margin_key_codex_index_audit.json")
    r421 = load("exp421_pharma_f99v_f99r_jar_and_plant_label_to_q20_recipe_trace.json")
    r422 = load("exp422_pharma_lf_48words_q20_syntactic_neighbor_verbs.json")
    r423 = load("exp423_herbal_pharma_q20_3section_triangle_bridge.json")
    r424 = load("exp424_pharma_lc_jar_14words_vs_lf_plant_122words_anatomy.json")
    r425 = load("exp425_3section_38words_tfidf_localization_vs_function_words.json")
    r426 = load("exp426_pharma_lf_shelf_tier_vs_herbal_visual_root_canopy.json")
    r427 = load("exp427_q20_recipe_two_channel_process_vs_ingredient_alternation.json")
    r428 = load("exp428_q20_mat_lf_words_vs_herbal_16d_visual_profiles.json")
    r429 = load("exp429_q20_proc_subclasses_paragraph_phase_staging.json")
    r430 = load("exp430_pharma_same_shelf_lf_cooccurrence_on_herbal_folios.json")
    r431 = load("exp431_q20_other_channel_post_qo_grammar_dissection.json")
    r432 = load("exp432_currier_b_cross_section_microsyntax_q20_balneo_herbalb.json")
    r433 = load("exp433_q20_microsyntax_vs_medieval_latin_apicius_word_order.json")
    r434 = load("exp434_qo_vs_edy_vs_mat_lexical_openness_and_folio_specificity.json")
    r435 = load("exp435_qo_vs_edy_topic_transfer_balneo_vs_q20_cross_section.json")
    r436 = load("exp436_q20_line_clause_repetition_list_vs_prose_vs_latin.json")
    r437 = load("exp437_edy_qo_pair_internal_coupling_fixed_idioms_vs_free_slots.json")
    r438 = load("exp438_split_word_hypothesis_edy_qo_fusion_vs_word_boundary.json")
    r439 = load("exp439_codex_wide_period2_rhythm_scan_all_sections.json")
    r440 = load("exp440_440exp_milestone_period2_rhythm_vs_7real_corpora_and_table_ctrl.json")
    r441 = load("exp441_herbalA_line_internal_grammar_anatomy_vs_currierB.json")
    r442 = load("exp442_blind_even_folio_4channel_slot_sequence_predictor.json")
    r443 = load("exp443_herbalA_w0_headers_vs_pharma_lf_and_16d_visuals.json")
    r444 = load("exp444_herbalA_para_first_word_p0_vs_subsequent_w0_headers.json")
    r445 = load("exp445_herbalA_same_folio_w0_header_cohesion_and_stem_sharing.json")
    r446 = load("exp446_herbalA_w0_sol_vs_green_foliage_confound_and_split.json")
    r447 = load("exp447_herbalA_p0_gallows_stripped_plant_title_roots.json")
    r448 = load("exp448_herbalA_vertical_prefix_rotation_order_audit.json")
    r449 = load("exp449_vertical_line_start_antirepeat_vs_5real_languages.json")
    r450 = load("exp450_450exp_milestone_codex_wide_vertical_antirepeat_by_scribe.json")
    r451 = load("exp451_herbalA_w0_sol_green_foliage_anatomical_dissection.json")
    r452 = load("exp452_vertical_antirepeat_left_margin_w0_vs_right_margin_wlast_and_medial.json")
    r453 = load("exp453_vertical_antirepeat_lag1_vs_lag2_vs_lag3_memory_decay.json")
    r454 = load("exp454_q20_within_paragraph_vertical_antirepeat_and_star_boundary_check.json")
    r455 = load("exp455_balneo_lag2_alternating_pairs_and_period2_driver_dissection.json")
    r456 = load("exp456_herbalA_lag3_cycle_directionality_and_volvelle_order_test.json")
    r457 = load("exp457_left_margin_w0_prefix_to_line_interior_content_coupling.json")
    r458 = load("exp458_directed_vertical_loop_odd_even_replication_and_cross_scribe_test.json")
    r459 = load("exp459_vertical_w0_column_acrostic_and_all_slot_memory_scan.json")
    r460 = load("exp460_460exp_milestone_f57v_f49v_f66r_margin_keys_vs_vertical_loop.json")
    r461 = load("exp461_horizontal_inline_vs_vertical_margin_directed_loop_comparison.json")
    r462 = load("exp462_balneo_w0_vertical_suffix_clustering_and_line_body_sync.json")
    r463 = load("exp463_140fig_milestone_full_6prefix_vertical_flowchart_herbalA_vs_balneo.json")
    r464 = load("exp464_codex_wide_canonical_vertical_flowchart_all_sections_scan.json")
    r465 = load("exp465_vertical_flowchart_compliance_vs_quire_fatigue_and_visuals.json")
    r466 = load("exp466_vertical_flowchart_mechanism_showdown_cipher_vs_list_vs_prose.json")
    r467 = load("exp467_peeled_w0_roots_same_folio_echo_and_pharma_lf_matching.json")
    r468 = load("exp468_herbalA_w0_sol_green_foliage_peeled_root_and_prefix_dissection.json")
    r469 = load("exp469_right_margin_wlast_function_summary_vs_nextline_preview_all5.json")
    r470 = load("exp470_470exp_milestone_right_margin_wlast_suffix_unmasking_test.json")
    r471 = load("exp471_dual_margin_unmasked_stems_herbalA_to_pharma_lf_bridge.json")
    r472 = load("exp472_herbalA_compound_w0_l_ol_stems_cross_section_tracking.json")
    r473 = load("exp473_unmasked_ms408_vocabulary_compression_and_zipf_vs_latin.json")
    r474 = load("exp474_unmasked_stems_herbalA_93folios_pairwise_visual_mantel_retest.json")
    r475 = load("exp475_low_green_l_ol_stems_pharma_shelf_tier_and_visual_cross_anchor.json")
    r476 = load("exp476_dual_peeled_1852_core_stems_multilingual_typology_showdown.json")
    r477 = load("exp477_dual_peeled_core_stems_currier_ab_cooccurrence_and_order_test.json")
    r478 = load("exp478_145fig_milestone_top100_core_stems_unsupervised_pos_clustering.json")
    r479 = load("exp479_4class_pos_inline_transition_grammar_vs_latin_and_italian.json")
    r480 = load("exp480_480exp_milestone_abjad_latin_vs_ms408_core_stems_qap_attack.json")
    r481 = load("exp481_class2_line_initial_and_class3_line_final_core_stems_anatomy.json")
    r482 = load("exp482_abjad_latin_qap_double_centered_zero_diagonal_torture_test.json")
    r483 = load("exp483_abjad_latin_macer_apicius_replication_and_30pair_inspection.json")
    r484 = load("exp484_abjad_latin_30pair_character_level_1to1_consistency_test.json")
    r485 = load("exp485_f116v_and_zodiac_marginal_anchors_vs_1852_core_stems.json")
    r486 = load("exp486_syllabary_1char_per_syllable_latin_italian_compression_test.json")
    r487 = load("exp487_countable_diagram_elements_vs_text_and_stem_counts_audit.json")
    r488 = load("exp488_peeled_core_a_vs_e_minimal_pairs_cross_section_anatomy.json")
    r489 = load("exp489_compact_13to25_symbol_encoding_mechanisms_showdown.json")
    r490 = load("exp490_490exp_milestone_1852_core_stems_internal_anatomy_and_residual_bits.json")
    r491 = load("exp491_core_stem_all_char_contrasts_grammar_vs_lexical_scan.json")
    r492 = load("exp492_vowel_neutralized_consonant_skeleton_cohesion_and_compression.json")
    r493 = load("exp493_150fig_milestone_abjad_vs_collapsed_syllabary_3gate_showdown.json")
    r494 = load("exp494_core_stem_strict_char_dag_topological_order_audit.json")
    r495 = load("exp495_top30_consonant_skeletons_cross_domain_and_vowel_atlas.json")
    r496 = load("exp496_dag_plus_line_slot_4mechanism_final_showdown.json")
    r497 = load("exp497_authentic_shennong_bencao_pinyin_1line_herbal_4gate_test.json")
    r498 = load("exp498_core_stem_dag_violation_20pct_syllable_boundary_anatomy.json")
    r499 = load("exp499_top30_consonant_skeleton_bigram_syntax_and_fixed_idioms.json")
    r500 = load("exp500_500exp_grand_milestone_10_mandatory_constraints_and_decipherment_frontier.json")
    r501 = load("exp501_dag_seam_automatic_2block_segmentation_test.json")
    r502 = load("exp502_atomic_dag_block_vocabulary_compression_and_typology.json")
    r503 = load("exp503_compound_blockA_vs_blockB_functional_asymmetry_audit.json")
    r504 = load("exp504_pure_blockB_3section_herbal_pharma_q20_bridge_test.json")
    r505 = load("exp505_pure_blockB_herbalA_16d_visual_mantel_and_trait_scan.json")
    r506 = load("exp506_atomic_97blocks_A_to_B_word_formation_grammar_audit.json")
    r507 = load("exp507_AB_grammar_boundary_char_vs_whole_block_class_dissection.json")
    r508 = load("exp508_AB_selectivity_benchmark_vs_latin_italian_and_chinese_compounds.json")
    r509 = load("exp509_155fig_milestone_97_atomic_blocks_3role_taxonomy_and_atlas.json")
    r510 = load("exp510_68_standalone_roots_cross_section_and_domain_map.json")
    r511 = load("exp511_15_left_head_blocks_paired_line_position_shift_atlas.json")
    r512 = load("exp512_3block_stacked_compounds_left_root_right_anatomy.json")
    r513 = load("exp513_14_right_core_blocks_paired_shift_and_selectivity_atlas.json")
    r514 = load("exp514_22_codex_universal_roots_function_word_vs_content_audit.json")
    r515 = load("exp515_pure_68roots_inline_order_and_section_skeleton_grammar.json")
    r516 = load("exp516_pure_68roots_3zone_partition_and_within_line_repeat_audit.json")
    r517 = load("exp517_pure_68roots_vs_pharma_and_zodiac_diagram_labels_alignment.json")
    r518 = load("exp518_pure_68roots_inline_grammar_vs_latin_italian_and_chinese_prose.json")
    r519 = load("exp519_pure_top25_roots_vs_latin_macer_apicius_direct_qap_attack.json")
    r520 = load("exp520_520exp_milestone_3layer_atomic_grammar_vs_latin_morphology_wall.json")
    r521 = load("exp521_latin_3compression_mechanisms_vs_ms408_97blocks_showdown.json")
    r522 = load("exp522_68_pure_roots_cross_section_context_homonymy_audit.json")
    r523 = load("exp523_160fig_milestone_top25_qap_matched_pairs_role_anatomy.json")
    r524 = load("exp524_68_pure_roots_unsupervised_family_clustering_and_replication.json")
    r525 = load("exp525_97block_1line_template_grammar_and_entropy_compression.json")
    r526 = load("exp526_cross_system_notation_showdown_stability_pmi_and_reset.json")
    r527 = load("exp527_1line_templates_by_section_and_paragraph_header_vs_body.json")
    r528 = load("exp528_herbalA_header_line_templates_and_roots_vs_16d_visuals.json")
    r529 = load("exp529_independent_1line_card_latin_97code_3gate_closure_test.json")
    r530 = load("exp530_530exp_milestone_pure68_1line_card_similarity_and_within_folio_clustering.json")
    r531 = load("exp531_near_duplicate_1line_cards_1slot_substitution_paradigm_extractor.json")
    r532 = load("exp532_q20_star_paragraph_line_progression_first_vs_mid_vs_last_card.json")
    r533 = load("exp533_q20_opening_vs_closing_roots_vs_pharma_labels_and_herbal_map.json")
    r534 = load("exp534_top20_1slot_substitution_pairs_synonym_vs_topic_contrast_audit.json")
    r535 = load("exp535_herbalA_and_balneo_paragraph_vertical_progression_vs_q20.json")
    r536 = load("exp536_shared_balneo_q20_opening_vs_closing_roots_gallows_and_affix_atlas.json")
    r537 = load("exp537_herbalB_and_astro_paragraph_vertical_progression_transfer.json")
    r538 = load("exp538_165fig_milestone_latin_macer_apicius_paragraph_vertical_progression_benchmark.json")
    r539 = load("exp539_line0_header_to_own_body_preview_and_exclusivity.json")
    r540 = load("exp540_line0_header_internal_slot_grammar_and_opening_roots.json")
    r541 = load("exp541_paragraph_closing_short_line_marker_and_truncation_test.json")
    r542 = load("exp542_length_matched_continuing_vs_para_final_m_marker.json")
    r543 = load("exp543_line0_words1plus_pf_stripping_vs_own_body.json")
    r544 = load("exp544_line0_top6_framing_roots_vs_paragraph_typology.json")
    r545 = load("exp545_line0_nonpf_topic_preview_roots_and_pharma_lf_bridge.json")
    r546 = load("exp546_length_matched_m_vs_nonm_line_anatomy_and_next_line_coupling.json")
    r547 = load("exp547_within_folio_paragraph_info_channel_decomposition.json")
    r548 = load("exp548_m_line_end_to_next_w0_prefix_and_flowchart_audit.json")
    r549 = load("exp549_line0_pf_header_lexicon_anatomy_and_cross_section_overlap.json")
    r550 = load("exp550_550exp_milestone_within_folio_bigram_and_modifier_channel_audit.json")
    r551 = load("exp551_m_to_next_qo_scope_endings_and_cross_section_audit.json")
    r552 = load("exp552_line0_p_vs_f_partners_and_body_contrast.json")
    r553 = load("exp553_within_folio_68roots_vs_29modifiers_orthogonal_channel_audit.json")
    r554 = load("exp554_m_to_next_line_1line_template_and_card_shift_audit.json")
    r555 = load("exp555_herbalB_f_header_scribe_vs_genre_confound_control.json")
    r556 = load("exp556_within_folio_4layer_paragraph_retrieval_ablation.json")
    r557 = load("exp557_outer_affix_prefix_vs_suffix_paragraph_register_drivers.json")
    r558 = load("exp558_herbalB_f_header_vocabulary_shared_vs_herbal_specific.json")
    r559 = load("exp559_external_latin_and_diagram_affix_vs_stem_showdown.json")
    r560 = load("exp560_560exp_milestone_within_folio_suffix_register_tradeoff_modes.json")
    r561 = load("exp561_line0_header_predicts_body_suffix_register.json")
    r562 = load("exp562_external_latin_verb_noun_and_visual_predicate_ratio_showdown.json")
    r563 = load("exp563_edy_vs_ey_same_stem_minimal_pair_anatomy.json")
    r564 = load("exp564_edy_vs_in_strongest_paragraph_tradeoff_dissection.json")
    r565 = load("exp565_torture_tested_6suffix_to_latin_inflection_720bijection.json")
    r566 = load("exp566_edy_vs_in_pure68_root_inventory_and_section_consistency.json")
    r567 = load("exp567_edy_vs_ey_minimal_pair_section_invariance_and_left_context.json")
    r568 = load("exp568_cross_language_720bijection_and_physical_label_suffix_anchor.json")
    r569 = load("exp569_edy_ey_self_chain_inline_vs_linewrap_and_switch_triggers.json")
    r570 = load("exp570_570exp_milestone_balneo_label_vs_prose_same_stem_y_vs_edy_pairs.json")
    r571 = load("exp571_physical_label_suffixes_zodiac_solstice_and_pharma_prose_transfer.json")
    r572 = load("exp572_edy_ey_paragraph_register_drivers_decomposition.json")
    r573 = load("exp573_same_stem_minimal_pairs_y_vs_ol_or_line_position_control.json")
    r574 = load("exp574_zodiac_solstice_edy_confound_control_rings_and_f116v_anchor.json")
    r575 = load("exp575_page_top_to_bottom_edy_to_ey_drift_section_scribe_and_recto_verso.json")
    r576 = load("exp576_complete_6suffix_same_stem_minimal_pair_grammar_table.json")
    r577 = load("exp577_zodiac_solstice_edy_single_scribe4_foldout_and_cyclic_calendar_audit.json")
    r578 = load("exp578_verso_vs_recto_sawtooth_edy_ey_drift_opening_and_layout_audit.json")
    r579 = load("exp579_in_suffix_isolated_stem_family_and_syntactic_role_anatomy.json")
    r580 = load("exp580_580exp_milestone_zodiac_12month_full_scan_linear_vs_solstice_step.json")
    r581 = load("exp581_closed_class_in_top5_function_words_syntactic_dissection.json")
    r582 = load("exp582_verso_sawtooth_full_feature_covary_scan_q20_and_balneo.json")
    r583 = load("exp583_180fig_milestone_zodiac_dual_solstice_anchor_and_external_latin_regime.json")
    r584 = load("exp584_two_word_particle_aiin_phrases_vs_daiin_context_equivalence.json")
    r585 = load("exp585_verso_4feature_sawtooth_codicological_quire_and_layout_audit.json")
    r586 = load("exp586_zodiac_dual_solstice_anchor_zeroshot_projection_to_astro_cosmo_diagrams.json")
    r587 = load("exp587_left_context_trigger_dissection_pair_aiin_vs_daiin.json")
    r588 = load("exp588_same_leaf_paired_recto_vs_verso_physical_and_register_audit.json")
    r589 = load("exp589_zodiac_outer_vs_inner_concentric_ring_dual_solstice_anchor.json")
    r590 = load("exp590_currier_a_left_context_trigger_daiin_vs_pair_aiin.json")
    r591 = load("exp591_currier_a_same_leaf_paired_recto_vs_verso_gradient_audit.json")
    r592 = load("exp592_external_medieval_corpora_closed_class_trigger_showdown.json")
    r593 = load("exp593_verso_only_gradient_root_cause_herbalB_astro_and_facing_opening.json")
    r594 = load("exp594_closed_class_function_words_left_vs_right_jsd_asymmetry_atlas.json")
    r595 = load("exp595_external_latin_wackernagel_2ndpos_microsyntax_showdown.json")
    r596 = load("exp596_currier_a_top20_function_words_left_vs_right_jsd_atlas.json")
    r597 = load("exp597_verso_within_paragraph_gradient_physical_trigger_dissection.json")
    r598 = load("exp598_external_5lang_6corpora_top20_function_words_left_vs_right_atlas_showdown.json")
    r599 = load("exp599_currier_a_right_governing_sho_o_syntax_and_currier_b_correspondence.json")
    r600 = load("exp600_600exp_milestone_currier_b_16L_0R_domino_vs_pure_stem_decomposition.json")
    r601 = load("exp601_external_postpositional_mirror_latin_italian_and_symmetric_word_jsd_showdown.json")
    r602 = load("exp602_currier_b_top50_symmetric_wholeword_constituent_network.json")
    r603 = load("exp603_verso_page_drift_bifolium_position_and_scribe_dissection.json")
    r604 = load("exp604_external_top15_function_word_transition_network_qap_showdown.json")
    r605 = load("exp605_currier_b_rl_constituent_4word_frame_anatomy.json")
    r606 = load("exp606_verso_page_drift_quintile_curve_linear_ramp_vs_bottom_step.json")
    r607 = load("exp607_external_top15_qap_specificity_chinese_and_mirror_reversed_showdown.json")
    r608 = load("exp608_unified_qo_blocker_audit_inline_vs_crossline.json")
    r609 = load("exp609_verso_vs_recto_q1_top_and_q5_bottom_seesaw_redistribution_test.json")
    r610 = load("exp610_external_pure_antisymmetric_directed_flow_qap_showdown.json")
    r611 = load("exp611_ms408_low_antisymmetry_36pct_root_cause_dissection.json")
    r612 = load("exp612_qo_post_context_and_line_final_m_clause_boundary_anatomy.json")
    r613 = load("exp613_external_12corpora_genre_and_cipher_antisymmetry_showdown.json")
    r614 = load("exp614_allomorph_collapse_antisymmetry_recovery_test.json")
    r615 = load("exp615_continuing_vs_parafinal_m_nextline_w0_w1_separation.json")
    r616 = load("exp616_external_apicius_celsus_homophonic_split_3d_convergence_showdown.json")
    r617 = load("exp617_symmetric_pmi_community_cross_section_invariance.json")
    r618 = load("exp618_continuing_m_spatial_decay_w0_to_body_and_scribe_universality.json")
    r619 = load("exp619_external_local_parallel_window_swap_3d_convergence_showdown.json")
    r620 = load("exp620_620exp_milestone_within_line_shuffle_subtraction_pure_wordorder_pmi.json")
    r621 = load("exp621_two_register_line_score_autocorrelation_and_continuing_m_flip.json")
    r622 = load("exp622_external_2register_latin_line_mixture_3d_convergence_showdown.json")
    r623 = load("exp623_four_level_hierarchical_variance_decomposition_2register_score.json")
    r624 = load("exp624_verso_drift_and_2register_commA_to_commB_grand_unification.json")
    r625 = load("exp625_external_deconfounded_pure_wordorder_M_pure_top15_qap_showdown.json")
    r626 = load("exp626_six_class_bothsides_vs_verso_only_page_progress_dissection.json")
    r627 = load("exp627_line0_header_predicts_within_folio_paragraph_2register_body.json")
    r628 = load("exp628_physical_diagram_labels_mapped_onto_currier_b_2register_axis.json")
    r629 = load("exp629_exhaustive_mutually_exclusive_recto_vs_verso_page_budget.json")
    r630 = load("exp630_630exp_milestone_line0_w0_vs_w1end_paragraph_2register_preview.json")
    r631 = load("exp631_balneo_tubes_Lt_vs_nymphs_Ln_same_page_olal_and_stem_switch_audit.json")
    r632 = load("exp632_recto_olal_vs_verso_ey_same_stem_tradeoff_audit.json")
    r633 = load("exp633_currier_a_line0_w0_vs_w1end_paragraph_register_preview.json")
    r634 = load("exp634_full_manuscript_6label_by_4liquid_suffix_matrix.json")
    r635 = load("exp635_shared_stems_recto_verso_switch_by_scribe_and_lineslot.json")
    r636 = load("exp636_prose_2d_factorial_anatomy_4liquid_suffixes.json")
    r637 = load("exp637_hand4_celestial_stars_Ls_vs_zodiac_Lz_vs_rings_4liquid_audit.json")
    r638 = load("exp638_zodiac_12month_liquid_suffix_trajectory_vs_solstice_anchors.json")
    r639 = load("exp639_prose_4liquid_10class_left_right_neighbor_grammar_atlas.json")
    r640 = load("exp640_640exp_milestone_external_4ending_latin_italian_showdown.json")
    r641 = load("exp641_standalone_vs_stemmed_4liquid_left_right_grammar_dissection.json")
    r642 = load("exp642_zodiac_12month_label_vs_ring_opposite_L_dissection.json")
    r643 = load("exp643_200fig_milestone_mirror_chinese_cipher_4ending_showdown.json")
    r644 = load("exp644_currier_ab_shared_stem_4liquid_conversion_and_slot_attenuation.json")
    r645 = load("exp645_full_100pct_6label_by_10suffix_physical_classification_matrix.json")
    r646 = load("exp646_zeroshot_physical_classifier_projection_rosettes_and_cosmo.json")
    r647 = load("exp647_rosettes_9discs_individual_4liquid_and_10suffix_physical_map.json")
    r648 = load("exp648_hand2_cosmo_vs_balneo_LR_flip_and_hand4_f70r_zodiac_bridge.json")
    r649 = load("exp649_lc_pharma_jars_container_grammar_and_lf_prose_contrast.json")
    r650 = load("exp650_650exp_milestone_unified_2d_10suffix_physical_and_prose_atlas.json")
    r651 = load("exp651_5scribes_by_7sections_orthogonal_variance_decomposition_4liquids.json")
    r652 = load("exp652_lc_pharma_jars_vs_special_nonprose_headers_p0_f66r_f57v.json")
    r653 = load("exp653_all_10suffixes_5scribes_by_7sections_orthogonal_anova.json")
    r654 = load("exp654_lc_container_frame_o_gk_nonliquid_prose_reverse_search.json")
    r655 = load("exp655_external_5genre_latin_italian_10suffix_lofo_domain_showdown.json")
    r656 = load("exp656_in_n_sole_pure_scribe_marker_subvariants_and_same_stem_audit.json")
    r657 = load("exp657_ok_vs_ot_2x3_factorial_wlast_m_vs_ybare_dissection.json")
    r658 = load("exp658_loso_unseen_scribe_pure_domain_5suffixes_cross_scribe_generalization.json")
    r659 = load("exp659_aiin_vs_ain_minimal_pairs_domain_position_and_syntax.json")
    r660 = load("exp660_660exp_milestone_prefix_and_gallows_5x9_anova_and_loso.json")
    r661 = load("exp661_pure_ybare_universal_second_line_closer_and_nextline_qo_test.json")
    r662 = load("exp662_peeling_line_final_pure_ybare_stem_collapse.json")
    r663 = load("exp663_hand2_single_scribe_balneo_ain_surge_control.json")
    r664 = load("exp664_zeroshot_12d_pure_domain_boundary_folios.json")
    r665 = load("exp665_continuing_m_vs_enclitic_ybare_complementary_distribution.json")
    r666 = load("exp666_within_hand2_balneo_ain_uniformity_and_syntax.json")
    r667 = load("exp667_quire14_4layer_independent_split_hb_vs_f86v6_stars.json")
    r668 = load("exp668_balneo_folio_aiin_swing_parchment_vs_register.json")
    r669 = load("exp669_external_benchmark_99pct_phonotactic_line_closer_split.json")
    r670 = load("exp670_670exp_milestone_f86v6_full_ms_2axis_scan.json")
    r671 = load("exp671_currierB_cross_section_aiin_edy_ar_replication.json")
    r672 = load("exp672_multiscale_spatial_turnon_aiin_edy_ar_line_para_folio.json")
    r673 = load("exp673_codex_wide_paragraph_length_vs_line0_pf_and_qo_scaling.json")
    r674 = load("exp674_stars_paragraph_length_w0_qo_depth_vs_type.json")
    r675 = load("exp675_f86v6_line0_pf_header_lexical_and_positional_anatomy.json")
    r676 = load("exp676_balneo_two_folio_modes_labels_layout_and_lofo.json")
    r677 = load("exp677_line1_qo_suppression_non_m_control_and_replacement.json")
    r678 = load("exp678_balneo_lofo_feature_ablation_and_label_echo.json")
    r679 = load("exp679_full_ms_scan_line0_w1end_pf_header_density.json")
    r680 = load("exp680_680exp_milestone_line1_o_surge_curA_scope_and_lexicon.json")
    r681 = load("exp681_line1_o_surge_line0_pf_loop_confound_control.json")
    r682 = load("exp682_external_benchmark_3stage_paragraph_opening.json")
    r683 = load("exp683_syllable_split_natural_language_6fingerprint_showdown.json")
    r684 = load("exp684_reverse_despacing_pmi_merge_audit.json")
    r685 = load("exp685_6lang_10month_zodiac_blind_alignment.json")
    r686 = load("exp686_positive_adj_len_r_01556_causal_decomposition.json")
    r687 = load("exp687_mechanism_class_7fingerprint_showdown.json")
    r688 = load("exp688_eva_multistroke_glyph_collapse_entropy_and_len_audit.json")
    r689 = load("exp689_4channel_affix_length_coupling_and_top_drivers.json")
    r690 = load("exp690_690exp_milestone_bpe35_collapsed_ms408_rediagnosis.json")
    r691 = load("exp691_nonlinguistic_and_diverse_corpora_lag1_adj_len_showdown.json")
    r692 = load("exp692_bpe35_collapsed_glyph_abjad_latin_cipher_showdown.json")
    r693 = load("exp693_bare_to_bare_55pct_covariance_anatomy.json")
    r694 = load("exp694_gate20_seam_coupled_slot_workshop_validation.json")
    r695 = load("exp695_comma_fusion_and_it2a_adj_len_r_survival_test.json")
    r696 = load("exp696_dual_debiased_comma_fused_bpe35_rediagnosis.json")
    r697 = load("exp697_narrow_comma_gap_scribe_vs_morpheme_boundary_atlas.json")
    r698 = load("exp698_non_comma_seam_coupling_drivers_after_100pct_fusion.json")
    r699 = load("exp699_comma_fused_currier_ab_and_section_vocabulary_audit.json")
    r700 = load("exp700_700exp_milestone_dual_debiased_mechanism_showdown.json")
    r701 = load("exp701_post_fusion_seam_matrix_cross_scribe_and_dialect.json")
    r702 = load("exp702_selective_attested_comma_fusion_sensitivity.json")
    r703 = load("exp703_stem_invariant_stateful_affix_and_inverse_stem_showdown.json")
    r704 = load("exp704_section_stratified_peeled_stem_antisymmetry.json")
    r705 = load("exp705_currier_ab_seam_matrix_diff_anatomy.json")
    r706 = load("exp706_order_free_stem_set_vs_ordered_affix_information_test.json")
    r707 = load("exp707_ms408_stem_order_edge_vs_interior_decomposition.json")
    r708 = load("exp708_currier_ab_seam_shifts_on_shared_stems.json")
    r709 = load("exp709_12system_offline_showdown_on_stem_vs_affix_order_plane.json")
    r710 = load("exp710_currierA_negative_interior_stem_order_cause.json")
    r711 = load("exp711_line_edge_w0_and_wlast_stem_inventory_atlas.json")
    r712 = load("exp712_710exp_milestone_zero_interior_order_vs_topic_reset_paradox.json")
    r713 = load("exp713_line_edge_stems_cross_section_universality.json")
    r714 = load("exp714_unordered_same_line_stem_cooccurrence_beyond_folio_bag.json")
    r715 = load("exp715_meaningful_encyclopedia_bag_vs_procedural_bag_network.json")
    r716 = load("exp716_within_paragraph_control_of_sameline_stem_cooccurrence.json")
    r717 = load("exp717_top30_function_stem_stripped_content_bag_network.json")
    r718 = load("exp718_pure_content_stem_physical_anchor_test_pharma_and_zodiac.json")
    r719 = load("exp719_currierB_within_para_sameline_top_stem_pairs.json")
    r720 = load("exp720_anatomy_of_24_pharma_lf_pure_content_bridge_stems.json")
    r721 = load("exp721_720exp_milestone_adversarial_hoax_vs_shared_lexicon_showdown.json")
    r722 = load("exp722_24_pharma_bridge_hubs_position_and_affix_grammar.json")
    r723 = load("exp723_currierB_sameline_pairs_orthographic_echo_vs_lexical_audit.json")
    r724 = load("exp724_24_bridge_hubs_vs_medieval_latin_materia_medica_structure.json")
    r725 = load("exp725_within_line_orthographic_echo_lag1_vs_lag2plus_audit.json")
    r726 = load("exp726_length_matched_control_of_24_pharma_bridge_wlast_lock.json")
    r727 = load("exp727_725exp_milestone_selfecho_hoax_7of7_gate_decider.json")
    r728 = load("exp728_universal_length_matched_wlast_lock_across_6_diagram_labels.json")
    r729 = load("exp729_cross_line_reset_of_orthographic_stem_echo.json")
    r730 = load("exp730_730exp_milestone_5_physical_diagram_locks_hoax_killer_audit.json")
    r731 = load("exp731_suffix_controlled_6class_diagram_wlast_lock.json")
    r732 = load("exp732_multiline_decay_halflife_of_stem_echo_and_exact_repeat.json")
    r733 = load("exp733_230fig_milestone_zeroshot_physical_feature_transfer_to_unseen_diagrams.json")
    r734 = load("exp734_wlast_diagram_label_share_across_5_prose_sections.json")
    r735 = load("exp735_3timescale_decay_curve_vs_latin_and_timm_schinner.json")
    r736 = load("exp736_1line_structured_latin_record_vs_diagram_aware_hoax_showdown.json")
    r737 = load("exp737_strict_freq_matched_reaudit_of_diagram_wlast_lock.json")
    r738 = load("exp738_anatomy_of_ms408_same_line_exact_stem_repetition.json")
    r739 = load("exp739_unified_2x2_elemental_humoral_axis_test_across_4_sections.json")
    r740 = load("exp740_nontop10_content_stem_sameline_exact_repetition_test.json")
    r741 = load("exp741_folio_level_odd_even_line_reliability_of_2x2_axes.json")
    r742 = load("exp742_740exp_milestone_directed_paradigm_progression_on_sameline_repeats.json")
    r743 = load("exp743_conjoint_bifolio_vs_reading_adjacent_2d_axis_coherence.json")
    r744 = load("exp744_notop20_content_stem_repeats_diagram_label_vs_prose_only.json")
    r745 = load("exp745_745exp_milestone_herbalA_folio_2d_coordinate_vs_16d_botanical_visuals.json")
    r746 = load("exp746_facing_spread_vs_same_leaf_2d_axis_coherence.json")
    r747 = load("exp747_line_edge_w0_and_wlast_16d_visual_scan_herbalA.json")
    r748 = load("exp748_235fig_milestone_final_2family_origin_scorecard_6_walls.json")
    r749 = load("exp749_section_stratified_same_leaf_rv_2d_coherence.json")
    r750 = load("exp750_750exp_milestone_strict_freq_matched_wlast_by_6_diagram_classes.json")
    r751 = load("exp751_750exp_grand_milestone_hoax7_hybrid_vs_ms408_3_untuned_tests.json")
    r752 = load("exp752_herbalA_same_leaf_rv_axis1_axis2_vs_vocab_decomposition.json")
    r753 = load("exp753_pharma_lf_herbalA_q20_freqrank_vs_nonlabel_control.json")
    r754 = load("exp754_zodiac_12month_lomo_phase_vs_solar_declination_and_4elements.json")
    r755 = load("exp755_zodiac_solar_declination_jackknife_and_rings_rc_audit.json")
    r756 = load("exp756_herbalA_content_vocab_leaf_vs_spread_vs_conjoint.json")
    r757 = load("exp757_zodiac_cyclic_rebound_vs_linear_folio_drift_and_diagram_counts.json")
    r758 = load("exp758_zodiac_lz_vs_cc_same_folio_stem_vowel_flip_audit.json")
    r759 = load("exp759_herbalA_same_leaf_rv_shared_content_stem_anatomy.json")
    r760 = load("exp760_760exp_milestone_zodiac_va_dial_cross_section_semantic_vs_phonetic_test.json")
    r761 = load("exp761_herbalA_exclusive_rv_stems_ortho_echo_vs_distinct_vocab.json")
    r762 = load("exp762_zodiac_summer_va_flip_outer_vs_inner_ring_and_decan_angle.json")
    r763 = load("exp763_240fig_milestone_6dial_x_4domain_productive_parameter_census.json")
    r764 = load("exp764_zodiac_va_vs_edy_independence_zero_edy_control.json")
    r765 = load("exp765_herbalA_full_content_vocab_rv_after_top100_lev2_filter.json")
    r766 = load("exp766_zodiac_12month_declination_vs_6lang_months_and_medieval_astrology.json")
    r767 = load("exp767_zodiac_decouple_latin_signs_hebrew_vs_solar_declination.json")
    r768 = load("exp768_zodiac_non_ae_residual_tokens_12month_scan.json")
    r769 = load("exp769_whole_ms_nontop100_orthodist_topic_and_latin_control.json")
    r770 = load("exp770_770exp_milestone_length_matched_abjad_latin_and_lev1_control.json")
    r771 = load("exp771_zodiac_unified_final_y_vs_va_12month_compression.json")
    r772 = load("exp772_ms408_s2_levle2_parent_cooccurrence_lexicon_vs_mutation.json")
    r773 = load("exp773_s2_parent_cooccurrence_by_5sections_and_5scribes.json")
    r774 = load("exp774_s2_parent_child_temporal_order_and_edit_ops_anatomy.json")
    r775 = load("exp775_775exp_milestone_reverse_collapse_s2_to_active_parent_test.json")
    r776 = load("exp776_s2_mutation_character_alphabet_hand1_vs_hand3.json")
    r777 = load("exp777_reverse_collapse_radius_lev1_vs_lev2_saturation_test.json")
    r778 = load("exp778_245fig_milestone_demutated_core_lexicon_order_bits_and_bridge.json")
    r779 = load("exp779_s2_mutation_position_and_char_dag_compliance.json")
    r780 = load("exp780_780exp_milestone_diagram_labels_s2_parent_coocc_and_collapse.json")
    r781 = load("exp781_hoax8_parent_mutation_generator_vs_ms408_5_new_walls.json")
    r782 = load("exp782_calibrated_hoax8_local_mutation_mixing_fraction_alpha.json")
    r783 = load("exp783_pharma_lc_container_labels_51pct_s3_forensic_audit.json")
    r784 = load("exp784_calibrated_hoax8_10wall_unified_layer1to4_stress_test.json")
    r785 = load("exp785_785exp_milestone_closed_mutational_branching_factor_v2441.json")
    r786 = load("exp786_balneo_hand2_low_alpha_saturation_vs_true_difference.json")
    r787 = load("exp787_closed_repertoire_hoax9_vs_ms408_10wall_irreducible_core.json")
    r788 = load("exp788_anatomy_of_ms408_69pct_stem_hapax_tail.json")
    r789 = load("exp789_length_controlled_currierB_vs_currierA_mutation_engine.json")
    r790 = load("exp790_790exp_milestone_hoax10_pitman_yor_vs_ms408_10walls.json")
    r791 = load("exp791_currierA_vs_currierB_line0_header_parent_first_inversion.json")
    r792 = load("exp792_lev1_vs_lev2_recurrence_cliff_ms408_vs_latin.json")
    r793 = load("exp793_250fig_grand_milestone_hoax11_vs_ms408_10wall_showdown.json")
    r794 = load("exp794_w4_folio_signature_core_parents_anatomy.json")
    r795 = load("exp795_audit_of_15_crossfolio_s3_and_14_repeated_s2l2_stems.json")
    r796 = load("exp796_demutated_r2_herbalA_folio_signature_vs_16d_visuals.json")
    r797 = load("exp797_zodiac_12month_exact_medieval_astronomical_and_galenic_models.json")
    r798 = load("exp798_stars_w4_signature_folios_vs_zodiac_solar_dial_and_q20_structure.json")
    r799 = load("exp799_15th_century_pen_and_paper_instrument_showdown.json")
    r800 = load("exp800_800exp_grand_milestone_f57v_physical_volvelle_audit.json")
    r801 = load("exp801_projecting_stars_25folios_and_6label_classes_onto_solstice_plane.json")
    r802 = load("exp802_1420ce_julian_calendar_solstice_shift_bootstrap_phase_audit.json")
    r803 = load("exp803_dissecting_bimodal_stars_25folios_two_regimes.json")
    r804 = load("exp804_within_scribe_control_dry_summer_vs_wet_winter_polarity.json")
    r805 = load("exp805_805exp_milestone_operational_wordgen_test_of_literal_f57v.json")
    r806 = load("exp806_quire8_f58rv_forensic_bridge_audit_beside_f57v.json")
    r807 = load("exp807_same_stem_within_scribe_d1_va_ve_flip_audit_h1_to_h4.json")
    r808 = load("exp808_f57v_4x13_calendar_audit_and_morpheme_slot_volvelle_wordgen.json")
    r809 = load("exp809_f58rv_ring_and_quire8_neighbor_bridge_audit.json")
    r810 = load("exp810_cross_scribe_shared_samebase_va_ve_flippers_atlas.json")
    r811 = load("exp811_810exp_milestone_108entry_morpheme_volvelle_ms408_vs_natural_languages.json")
    r812 = load("exp812_f57v_ring1_shared_words_with_f58rv_and_codex_distribution.json")
    r813 = load("exp813_universal_otv_okv_paradigm_12month_solar_and_6label_test.json")
    r814 = load("exp814_length_matched_5char_volvelle_and_slot_independence_vs_abjad.json")
    r815 = load("exp815_within_hand1_pharma_ok_vs_herbalA_ot_same_stem_audit.json")
    r816 = load("exp816_five_prefix_families_x_zodiac_12month_and_6diagram_classes.json")
    r817 = load("exp817_815exp_milestone_all_lengths_l3_to_l8_108entry_volvelle_blueprint.json")
    r818 = load("exp818_cross_scribe_ok_vs_ot_same_stem_dial_hand2_and_hand3.json")
    r819 = load("exp819_anatomy_of_108entry_volvelle_rings_vs_diagram_dials_and_f57v.json")
    r820 = load("exp820_820exp_grand_milestone_unified_15c_volvelle_2dial_synthesis.json")
    r821 = load("exp821_outside_108entry_volvelle_tail_and_lc_pharma_jar_dissection.json")
    r822 = load("exp822_2x2_orthogonal_d1_d2_plane_vs_medieval_knowledge_taxonomies.json")
    r823 = load("exp823_260fig_grand_milestone_14_15c_european_volvelle_archetype_showdown.json")
    r824 = load("exp824_1edit_extension_grammar_of_outside_volvelle_tail_and_line0.json")
    r825 = load("exp825_825exp_milestone_folio_level_2x2_botanical_compounding_map.json")
    r826 = load("exp826_constructive_simulation_v5_hybrid_llullian_computus_volvelle.json")
    r827 = load("exp827_final_4_6pct_lev2plus_residual_and_lc_compound_dissection.json")
    r828 = load("exp828_72_ring2_stem_operational_catalog_on_2x2_botanical_plane.json")
    r829 = load("exp829_15c_folding_medical_almanac_astronomical_count_confrontation.json")
    r830 = load("exp830_830exp_milestone_last_1_56pct_residual_and_99pct_closure.json")
    r831 = load("exp831_astro_f67_f70_and_rosettes_on_orthogonal_2x2_plane.json")
    r832 = load("exp832_14_15c_european_medical_astronomical_manuscript_8feature_matrix.json")
    r833 = load("exp833_final_29_unexplained_types_and_loanword_audit.json")
    r834 = load("exp834_astro_f67_f70_same_base_label_vs_ring_d1_audit.json")
    r835 = load("exp835_835exp_milestone_15c_workshop_physical_cognitive_economy_audit.json")
    r836 = load("exp836_cross_codex_meta_audit_of_universal_otv_okv_switch.json")
    r837 = load("exp837_anatomy_of_f67r2_sole_astronomical_count_outlier_39.json")
    r838 = load("exp838_265fig_milestone_pareto_knee_of_1sheet_volvelle_k36_to_k144.json")
    r839 = load("exp839_f67r2_12_radial_sectors_cyclic_d1_d2_wave_test.json")
    r840 = load("exp840_840exp_grand_milestone_loso_single_k108_volvelle_transfer.json")
    r841 = load("exp841_840exp_grand_milestone_10pillar_synthesis_and_layer4_roadmap.json")
    r842 = load("exp842_ring_by_ring_h1_h2_h3_k108_volvelle_slot_overlap.json")
    r843 = load("exp843_astro_lunar_solar_f68_f69_folio_ring_d1_d2_audit.json")
    r844 = load("exp844_18x72x18_ring_cardinality_vs_15c_vademecum_inventories.json")
    r845 = load("exp845_845exp_milestone_68slot_invariant_core_d1_d2_and_zodiac_test.json")
    r846 = load("exp846_unified_all_circular_diagrams_dry_label_vs_ring_meta_audit.json")
    r847 = load("exp847_845exp_milestone_v5_volvelle_3ring_entropy_and_outer_mi_showdown.json")
    r848 = load("exp848_41_invariant_ring2_stems_hub_conditioning_entropy_audit.json")
    r849 = load("exp849_complete_codex_wide_physical_diagram_d1_d2_atlas.json")
    r850 = load("exp850_850exp_grand_milestone_complete_108slot_physical_volvelle_blueprint.json")
    r851 = load("exp851_108slot_blueprint_left_to_right_line_position_mapping.json")
    r852 = load("exp852_codex_quire_order_q1_to_q20_d1_d2_dial_reset_trajectory.json")
    r853 = load("exp853_270fig_grand_milestone_concentric_volvelle_operating_spec.json")
    r854 = load("exp854_adjacent_word_3ring_transition_domino_mapping.json")
    r855 = load("exp855_222folio_4quadrant_d1_d2_extreme_outlier_codicology_audit.json")
    r856 = load("exp856_855exp_milestone_layer4_bilingual_crib_power_curve_on_41_core_stems.json")
    r857 = load("exp857_same_leaf_rv_vs_facing_spread_d1_d2_dial_lock_audit.json")
    r858 = load("exp858_18x18_r3_to_r1_seam_domino_matrix_cross_scribe_universality.json")
    r859 = load("exp859_108slot_volvelle_parse_of_top4_extreme_quadrant_exemplar_folios.json")
    r860 = load("exp860_860exp_milestone_v5_plus_18x18_seam_unified_simulation.json")
    r861 = load("exp861_within_section_page_by_page_d2_driver_audit_herbalA_and_balneo.json")
    r862 = load("exp862_1500test_grand_milestone_cross_family_fdr_and_epistemic_audit.json")
    r863 = load("exp863_v5_plus_seam_blind_even_mdl_compression_audit.json")
    r864 = load("exp864_circular_rings_vs_linear_prose_r3_to_r1_seam_audit.json")
    r865 = load("exp865_865exp_milestone_4transcriber_zl_it_fg_cd_volvelle_and_seam_replication.json")
    r866 = load("exp866_non_eva_fsg_and_currier_pareto_knee_sweep_k36_to_k144.json")
    r867 = load("exp867_cross_transcriber_zodiac_solstice_astro_dry_pole_and_fsg_2x2.json")
    r868 = load("exp868_275fig_milestone_alphabet_invariant_track_ab_convergence_matrix.json")
    r869 = load("exp869_1sheet_volvelle_vs_3_classic_15c_16c_ciphers_5d_fingerprint.json")
    r870 = load("exp870_870exp_milestone_label_vs_prose_108slot_sector_specialization.json")
    r871 = load("exp871_870exp_milestone_standalone_core_track_ab_verification_audit.json")
    r872 = load("exp872_6_physical_label_classes_x_15_label_specialized_volvelle_slots.json")
    r873 = load("exp873_syllabic_morphemic_15c_nomenclator_and_llullian_table_vs_ms408_5d.json")
    r874 = load("exp874_108slot_volvelle_circular_ring_ordering_and_physical_layout_test.json")
    r875 = load("exp875_875exp_milestone_r1_s_prefix_noncircular_botanical_anatomy.json")
    r876 = load("exp876_closed_72_stem_inventory_functional_cluster_structure.json")
    r877 = load("exp877_875exp_milestone_108slot_volvelle_angular_rotation_cost_audit.json")
    r878 = load("exp878_closed72_k4_functional_clusters_vs_2x2_plane_and_diagrams.json")
    r879 = load("exp879_blind_volvelle_rotation_cost_5scribes_and_non_eva_fsg.json")
    r880 = load("exp880_880exp_grand_milestone_10_falsifications_and_108slot_master_summary.json")
    r881 = load("exp881_pharma_sameblock_and_samefolio_label_to_prose_1to1_test.json")
    r882 = load("exp882_illustration_collision_gap_and_shortline_physical_constraint_audit.json")
    r883 = load("exp883_4_competing_mechanisms_discriminative_elimination_audit.json")
    r884 = load("exp884_pharma_stem_overlap_rare_content_vs_common_dialect_dissection.json")
    r885 = load("exp885_illustration_gap_left_vs_right_stem_topic_continuity_test.json")
    r886 = load("exp886_adjacent_line_lev1_echo_inflection_vs_stem_mutation_anatomy.json")
    r887 = load("exp887_pharma_rare_matched_stems_inventory_and_herbal_folio_concentration.json")
    r888 = load("exp888_herbalA_drawing_wrap_and_p0w0_folio_specific_rare_stem_test.json")
    r889 = load("exp889_zodiac_12month_cyclic_wraparound_vs_linear_folio_drift_decider.json")
    r890 = load("exp890_herbalA_p0w0_gallows_stripped_true_title_vs_ornament_decider.json")
    r891 = load("exp891_balneo_f75_f84_physical_figure_counts_and_label_to_prose_audit.json")
    r892 = load("exp892_within_paragraph_line_by_line_lev1_echo_trajectory_audit.json")
    r893 = load("exp893_herbalA_p0w0_and_pharma_bridge_internal_structure_vs_foreign_nouns.json")
    r894 = load("exp894_two_stage_header_plus_body_rolling_echo_generative_verification.json")
    r895 = load("exp895_f116v_inline_voynichese_and_codex_wide_foreign_outlier_word_audit.json")
    r896 = load("exp896_herbalA_24_alien_p0w0_words_compound_split_vs_foreign_noun_dissection.json")
    r897 = load("exp897_cross_section_p0w0_grammar_break_herbalA_vs_herbalB_balneo_stars.json")
    r898 = load("exp898_high_freq_function_word_role_profiles_ms408_vs_latin.json")
    r899 = load("exp899_within_folio_cross_paragraph_rare_stem_cohesion_vs_latin.json")
    r900 = load("exp900_900exp_milestone_top12_lr_asymmetry_comma_fusion_artifact_test.json")
    r901 = load("exp901_zero_inflation_evidence_balance_meaningful_vs_nonlinguistic_ledger.json")
    r902 = load("exp902_stars_cross_paragraph_distance_decay_vs_folio_topic_and_rv.json")
    r903 = load("exp903_clear_space_s_or_aiin_syntax_frame_vs_latin_prepositions.json")
    r904 = load("exp904_stars_vs_balneo_cross_paragraph_cohesion_gap_root_cause.json")
    r905 = load("exp905_stars_leaf_cohesion_ortho_distant_lev3_vs_lev2_family_test.json")
    r906 = load("exp906_herbalA_different_plants_rv_vs_facing_spread_session_test.json")
    r907 = load("exp907_clear_space_s_aiin_or_aiin_vs_fused_saiin_oraiin_context_equivalence.json")
    r908 = load("exp908_stars_lev3_459x_shared_rare_stems_actual_inventory_and_cross_section_bridge.json")
    r909 = load("exp909_stars_25folios_distant_rare_stem_topic_clustering_vs_celsus.json")
    r910 = load("exp910_910exp_milestone_aiin_family_split_vs_fused_role_grammar_atlas.json")
    r911 = load("exp911_stars_33_shared_rare_stems_herbalB_specific_plant_link_test.json")
    r912 = load("exp912_stars_33_shared_rare_stems_paragraph_and_line_slot_profile.json")
    r913 = load("exp913_290fig_milestone_prev_ending_r_vs_y_bare_vs_sd_onset_alternation_codex_wide.json")
    r914 = load("exp914_all_12_onset_prefixes_context_sandhi_classification_matrix.json")
    r915 = load("exp915_onset_buffer_stripped_corpus_vocab_compression_and_word_order_audit.json")
    r916 = load("exp916_ms408_onset_sandhi_magnitude_vs_latin_and_old_italian_corpora.json")
    r917 = load("exp917_buffer_stripped_core_stream_seam_mi_and_line_wrap_reset_test.json")
    r918 = load("exp918_buffer_stripped_core_pharma_label_bridge_and_stars_cohesion_test.json")
    r919 = load("exp919_suffix_minimal_pair_causal_direction_prev_to_next_vs_next_to_prev.json")
    r920 = load("exp920_920exp_milestone_residual_61pct_seam_mi_qo_ch_sh_o_decomposition.json")
    r921 = load("exp921_stripped_bare_core_ms408_vs_stripped_latin_zipf_and_topic_structure.json")
    r922 = load("exp922_post_reset_40exp_layer4_evidence_balance_and_final_wall_synthesis.json")
    r923 = load("exp923_pure_core_within_folio_demeaned_seam_mi_and_wrap_reset_test.json")
    r924 = load("exp924_bimodal_core_top50_carrier_vs_rare_tail_slot_and_morphology_anatomy.json")
    r925 = load("exp925_historical_encoding_classes_bimodal_core_showdown.json")
    r926 = load("exp926_rare_lev2plus_compound_decomposition_and_stars_cohesion_survival.json")
    r927 = load("exp927_stars_leaf_cohesion_header_edge_vs_strict_interior_body_test.json")
    r928 = load("exp928_within_folio_25pct_core_seam_unstripped_affix_vs_top50_carrier_test.json")
    r929 = load("exp929_stars_393x_atomic_rare_stems_inventory_and_cross_section_comparison.json")
    r930 = load("exp930_930exp_milestone_atomic_vs_compound_across_pharma_and_herbalA_anchors.json")
    r931 = load("exp931_top50_carrier_core_directed_transition_grammar_and_asymmetry.json")
    r932 = load("exp932_pharma_zodiac_herbalA_atomic_label_stems_cross_section_attestation.json")
    r933 = load("exp933_rare_atomic_internal_lev1_root_family_clustering_vs_latin.json")
    r934 = load("exp934_top50_carrier_directedness_ablation_dropping_aiin_in_particles.json")
    r935 = load("exp935_paleographic_1glyph_collapse_of_623_atomic_lev1_giant_web.json")
    r936 = load("exp936_pharma_atomic_labels_lev1_fuzzy_same_folio_vs_diff_folio_bridge_test.json")
    r937 = load("exp937_14_single_char_top50_particles_surface_origin_and_line_slot_atlas.json")
    r938 = load("exp938_nondestructive_min2glyph_strip_zipf_and_word_order_recheck.json")
    r939 = load("exp939_slot_conditioned_pure_local_order_vs_1d_marginal_slot_null.json")
    r940 = load("exp940_940exp_milestone_60exp_post_reset_3layer_blueprint_and_layer4_synthesis.json")
    r941 = load("exp941_stars_rare_stem_inflection_rate_vs_celsus_latin_and_old_italian.json")
    r942 = load("exp942_3layer_blueprint_constructive_sufficiency_6fingerprint_test.json")
    r943 = load("exp943_300fig_grand_milestone_complete_zero_inflation_audit.json")
    r944 = load("exp944_stars_70pct_overinflection_left_prefix_vs_right_suffix_decomposition.json")
    r945 = load("exp945_calibrated_3layer_probe_exact_slot13_local11_topic139_match.json")
    r946 = load("exp946_21_highest_confidence_anchor_stems_cross_section_semantic_profile.json")
    r947 = load("exp947_calibrated_3layer_probe_untuned_out_of_sample_overinflection_test.json")
    r948 = load("exp948_15_universal_hub_anchors_vs_celsus_latin_base_ingredients_and_operators.json")
    r949 = load("exp949_currierA_vs_currierB_dual_sided_overinflection_comparison.json")
    r950 = load("exp950_950exp_grand_milestone_15hubs_vs_latin_ingredients_blind_qap_test.json")
    r951 = load("exp951_calibrated_3layer_probe_adversarial_stress_test_line0_and_lev1_echo.json")
    r952 = load("exp952_950exp_grand_milestone_72exp_post_reset_zero_inflation_ledger.json")
    r953 = load("exp953_unified_4component_model_horizontal_and_vertical_m5_sufficiency.json")
    r954 = load("exp954_external_historical_genre_and_synthetic_cipher_8d_showdown.json")
    r955 = load("exp955_seeded_crib_power_and_minimum_bilingual_anchor_threshold_13x13.json")
    r956 = load("exp956_unified_4comp_untuned_oos_dual_stress_test_rareclump_and_parareset.json")
    r957 = load("exp957_physical_crib_anchor_channel_quantitative_ranking.json")
    r958 = load("exp958_falsifiable_4hypothesis_x_4component_origin_scorecard.json")
    r959 = load("exp959_pharma_lf_plantpart_vs_lc_jar_prose_functional_differentiation.json")
    r960 = load("exp960_960exp_milestone_zodiac_lz_earlywarm_vs_latecool_prose_transfer.json")
    r961 = load("exp961_960exp_milestone_open_layer4_physical_anchor_crib_benchmark.json")
    r962 = load("exp962_cmh_vowel_x_ending_confound_control_of_pharma_and_zodiac_dissociations.json")
    r963 = load("exp963_precision_anatomy_of_5_dual_channel_physical_anchors.json")
    r964 = load("exp964_33anchor_cross_channel_folio_cooccurrence_integration_vs_segregation.json")
    r965 = load("exp965_pharma_lf_wlast_joint_multivariate_and_stemlevel_confound_check.json")
    r966 = load("exp966_29x29_seeded_qap_scaling_test_celsus_posctrl.json")
    r967 = load("exp967_physical_leaf_cliff_spatial_closure_of_unified_4comp_model.json")

    mts = fdr["multiple_testing_summary"]
    macros = [
        "% Auto-generated by src/sync_paper_numbers.py — DO NOT EDIT MANUALLY",
        f"\\newcommand{{\\SuiteVersion}}{{15.46.0}}",
        f"\\newcommand{{\\NumExperiments}}{{565}}",
        f"\\newcommand{{\\NumFigures}}{{166}}",
        f"\\newcommand{{\\NumPrimaryTests}}{{{mts['n_total_tests']}}}",
        f"\\newcommand{{\\NumPosClaims}}{{{mts['n_positive_claims']}}}",
        f"\\newcommand{{\\NumPosGlobalFDR}}{{{mts['n_positive_claims_surviving_bh_fdr_005']}}}",
        f"\\newcommand{{\\NumPosFamilyFDR}}{{{mts['n_positive_claims_surviving_family_bh_fdr_005']}}}",
        f"\\newcommand{{\\ExpSeventyNineMDLSaved}}{{{r79['79B_gate_free_heldout_perplexity_and_mdl']['Voynich_MS408_BlindEvenQuires']['mdl_bic_net_bits_saved_LM2']:.1f}}}",
        f"\\newcommand{{\\ExpNinetyBitsSaved}}{{{r90['even_quire_comparisons']['M3_vs_M1_total_bit_savings']:.1f}}}",
        f"\\newcommand{{\\ExpOneTwoOneNullP}}{{{r121['121B_line_interior_clause_final_terminators']['non_circular_post_m_reset_mw_p']:.4f}}}",
        f"\\newcommand{{\\ExpOneTwoThreeAblatePos}}{{{r123['123A_causal_sae_ablation']['ablate_rel_pos']['delta_bpc_vs_sae_passthrough']:.5f}}}",
        f"\\newcommand{{\\ExpOneTwoThreeAblateRand}}{{{r123['123A_causal_sae_ablation']['ablate_random_12_ctrl']['delta_bpc_vs_sae_passthrough']:.5f}}}",
        f"\\newcommand{{\\ExpOneTwoFourAcc}}{{{r124['124A_zero_text_loqo_5scribe_classification']['loqo_5scribe_accuracy_pct']:.1f}\\%}}",
        f"\\newcommand{{\\ExpOneTwoFivePeeledR}}{{{r125['strict_global_first_occurrence_peeled_oov']['global_first_occ_spearman_r']:.4f}}}",
        f"\\newcommand{{\\ExpOneTwoFiveRawR}}{{{r125['strict_global_first_occurrence_raw_oov']['global_first_occ_spearman_r']:.4f}}}",
        f"\\newcommand{{\\ExpOneTwoSixHalfLife}}{{{r126['126A_within_folio_line_lag_decay']['exponential_half_life_lines']:.1f}}}",
        f"\\newcommand{{\\ExpOneTwoNineKFortyRet}}{{{r129['129A_zero_eva_dinov2_visual_glyphs']['quantization']['K=40']['wrap_retention_pct']:.1f}\\%}}",
        f"\\newcommand{{\\ExpOneTwoNineTextBandAcc}}{{{r129['129B_pure_textband_only_loqo_5scribe']['loqo_5scribe_accuracy_pct']:.1f}\\%}}",
        f"\\newcommand{{\\ExpOneThreeZeroCtxSixFour}}{{{r130['models']['ctx_64']['blind_even_intact_bpc']:.4f}}}",
        f"\\newcommand{{\\ExpOneThreeZeroCtxTenTwoFour}}{{{r130['models']['ctx_1024']['blind_even_intact_bpc']:.4f}}}",
        f"\\newcommand{{\\ExpOneThreeThreeNodeR}}{{{r133['133A_position_dialect_controlled_residual_semantic_persistence']['odd_to_even_residual_spearman_r']:.4f}}}",
        f"\\newcommand{{\\ExpOneThreeThreeNodeP}}{{{r133['133A_position_dialect_controlled_residual_semantic_persistence']['stem_node_mantel_perm_p_2000x']:.5f}}}",
        f"\\newcommand{{\\ExpOneThreeFourPosAcc}}{{{r134['134A_constrained_em_decipherment_attempt']['PosCtrl_Encrypted_Macer_k30']['exact_top1_recovery_pct']:.1f}\\%}}",
        f"\\newcommand{{\\ExpOneThreeFourMSRelZ}}{{{r134['134A_constrained_em_decipherment_attempt']['Real_MS408_BlindEven_vs_Macer_k30']['relational_z']:+.2f}}}",
        f"\\newcommand{{\\ExpOneThreeFiveInLineMI}}{{{r135['within_line_excess_mi_bits']:.4f}}}",
        f"\\newcommand{{\\ExpOneThreeFiveWrapMI}}{{{r135['line_wrap_excess_mi_bits']:.4f}}}",
        f"\\newcommand{{\\ExpOneThreeFiveWrapP}}{{{r135['line_wrap_perm_p']:.4f}}}",
        f"\\newcommand{{\\ExpOneThreeFiveSlotR}}{{{r135['visual_slot_all_even_r']:+.4f}}}",
        f"\\newcommand{{\\ExpOneThreeSevenWSixteen}}{{{r137['W=16']:.5f}}}",
        f"\\newcommand{{\\ExpOneThreeSevenWSixtyFour}}{{{r137['W=64']:.5f}}}",
        f"\\newcommand{{\\ExpOneThreeSevenWFiveTwelve}}{{{r137['W=512']:.5f}}}",
        f"\\newcommand{{\\ExpOneThreeEightPigMinQ}}{{{r138['138A_scribe1_herbal_pigment_palette_audit']['min_bh_fdr_q']:.4f}}}",
        f"\\newcommand{{\\ExpOneThreeEightPosTopThree}}{{{r138['138B_many_to_many_soft_sinkhorn_em']['PosCtrl_Encrypted_Macer']['top3_recall_pct']:.1f}\\%}}",
        f"\\newcommand{{\\ExpOneThreeNineKFortyInLine}}{{{r139['even_inline_excess_mi_bits']:.4f}}}",
        f"\\newcommand{{\\ExpOneThreeNineKFortySlotR}}{{{r139['inductive_slot_all_r']:+.4f}}}",
        f"\\newcommand{{\\ExpOneFourThreeGradAUROC}}{{{r143['adversarial_critic_5fold_auroc']['Final_Graduation_SubClause_Cache13']['auroc']:.4f}}}",
        f"\\newcommand{{\\ExpOneFourFourBestLinAUROC}}{{{r144['best_linear_inside_cv_auroc']:.4f}}}",
        f"\\newcommand{{\\ExpOneFourFiveLOCOAUROC}}{{{r145['145A_loco_semantic_vs_meaningless_auroc']:.4f}}}",
        f"\\newcommand{{\\ExpOneFourSixAxisOneR}}{{{r146['146A_slot_orthogonalized_pure_topic_axes']['pure_axis_1']['even_1to1_axis_abs_r']:.4f}}}",
        f"\\newcommand{{\\ExpOneFourSixAxisTwoP}}{{{r146['146A_slot_orthogonalized_pure_topic_axes']['pure_axis_2']['blind_even_herbal_b_vs_recipes_p']:.2e}}}",
        f"\\newcommand{{\\ExpOneFourSevenMSEffRank}}{{{r147['147A_authentic_9corpus_typology_and_grammar']['MS408_Voynich']['effective_rank']:.2f}}}",
        f"\\newcommand{{\\ExpOneFourSevenMSFill}}{{{r147['147A_authentic_9corpus_typology_and_grammar']['MS408_Voynich']['agglutination_6metrics']['paradigm_fill_ratio']:.3f}}}",
        f"\\newcommand{{\\ExpOneFiveZeroCurAZ}}{{{r150['150B_currier_a_pure_topic_axes']['currierA_pure_axis_1']['even_energy_z']:+.1f}}}",
        f"\\newcommand{{\\ExpOneFiveOneLineVAE}}{{{r151['winning_locked_test_bpc']:.4f}}}",
        f"\\newcommand{{\\ExpOneFiveFourWinProb}}{{{r154['winning_posterior_prob']:.3f}}}",
        f"\\newcommand{{\\ExpOneFiveSixPadFree}}{{{r156['noncausal_hier_vae_padding_free_elbo_bpc']:.4f}}}",
        f"\\newcommand{{\\ExpOneFiveSixCausalGRU}}{{{r156['causal_line_only_baseline_bpc']:.4f}}}",
        f"\\newcommand{{\\ExpOneFiveSevenRealABCDist}}{{{r157['closest_real_system_dist_4d']:.3f}}}",
        f"\\newcommand{{\\ExpOneFiveNineSOneP}}{{{r159['scribe1_gray_clip_perm_p']:.4f}}}",
        f"\\newcommand{{\\ExpOneSixOneTOneKL}}{{{r161['161B_temp1_vs_temp09_domino_audit']['T1.00_lam0.00']['cross_word_domino_kl_bits']:.4f}}}",
        f"\\newcommand{{\\ExpOneSixTwoClosestDist}}{{{r162['closest_unified_dist_4d']:.3f}}}",
        f"\\newcommand{{\\ExpOneSixThreeLineZ}}{{{r163['line_level_msa_contrast']['z_over_within_line_shuffle']:+.2f}}}",
        f"\\newcommand{{\\ExpOneSixFourBestAUROC}}{{{r164['l4_1200_cnn_auroc']:.4f}}}",
        f"\\newcommand{{\\ExpOneSixFourBestKL}}{{{r164['best_domino_kl_bits']:.4f}}}",
        f"\\newcommand{{\\ExpOneSixFiveEnsembleR}}{{{r165['ensemble_slot_r_mean']:+.3f}}}",
        f"\\newcommand{{\\ExpOneSixSixMSTorus}}{{{r166['ms408_t2_stress']:.4f}}}",
        f"\\newcommand{{\\ExpOneSixSevenMSHOneRatio}}{{{r167['ms408_h1_to_h0_ratio']:.4f}}}",
        f"\\newcommand{{\\ExpOneSixNineSSixteenBPC}}{{{r169['s16_even_bpc']:.4f}}}",
        f"\\newcommand{{\\ExpOneSevenZeroRosCentP}}{{{r170['rosettes_centralization_vs_er_p']:.4f}}}",
        f"\\newcommand{{\\ExpOneSevenOneGridR}}{{{r171['ms408_grid_harmonic_R']:.4f}}}",
        f"\\newcommand{{\\ExpOneSevenTwoCycles}}{{{r172['ms408_n_positive_3cycles']}}}",
        f"\\newcommand{{\\ExpOneSevenThreeHurst}}{{{r173['ms408_hurst_word_len']:.4f}}}",
        f"\\newcommand{{\\ExpOneSevenFourHalfUnfoldP}}{{{r174['p_4panel_2x2_gt_null']:.4f}}}",
        f"\\newcommand{{\\ExpOneSevenFiveDelta}}{{{r175['ms408_all_folios_mean_delta']:.4f}}}",
        f"\\newcommand{{\\ExpOneSevenSixMSCorr}}{{{r176['ms408_blind_sub_correct_pct']:.1f}\\%}}",
        f"\\newcommand{{\\ExpOneSevenSixLatCorr}}{{{r176['macer_blind_sub_correct_pct']:.1f}\\%}}",
        f"\\newcommand{{\\ExpOneSevenEightWinDist}}{{{r178['winning_workshop_9d_dist']:.3f}}}",
        f"\\newcommand{{\\ExpOneSevenNineLockedCor}}{{{r179['headline_metrics']['locked_test_blind_sub_correct_pct']:.2f}\\%}}",
        f"\\newcommand{{\\ExpOneSevenNineSlotNull}}{{{r179['headline_metrics']['slot_null_blind_sub_correct_pct']:.2f}\\%}}",
        f"\\newcommand{{\\ExpOneSevenNineZlAgree}}{{{r179['headline_metrics']['inter_transcriber_zl_vs_it_ecc_prefers_zl_pct']:.2f}\\%}}",
        f"\\newcommand{{\\ExpOneEightZeroWinDist}}{{{r180['headline_metrics']['workshopC_9d_dist']:.2f}}}",
        f"\\newcommand{{\\ExpOneEightZeroSixTblDist}}{{{r180['headline_metrics']['workshopE_6table_9d_dist']:.2f}}}",
        f"\\newcommand{{\\ExpOneEightOneRvD}}{{{r181['headline_metrics']['recto_verso_cohens_d']:.3f}}}",
        f"\\newcommand{{\\ExpOneEightOneConjD}}{{{r181['headline_metrics']['conjoint_bifolio_within_quire_cohens_d']:.3f}}}",
        f"\\newcommand{{\\ExpOneEightOneCurrierNmi}}{{{r181['headline_metrics']['batch_vs_currier_nmi']:.4f}}}",
        f"\\newcommand{{\\ExpOneEightTwoTimmWrap}}{{{r182['headline_metrics']['timm_official_wrap_retention_pct']:.1f}\\%}}",
        f"\\newcommand{{\\ExpOneEightTwoGallowsZ}}{{{r182['headline_metrics']['simple_gallows_para_start_z']:.2f}}}",
        f"\\newcommand{{\\ExpOneEightThreeConjZ}}{{{r183['headline_metrics']['conjoint_leaf_block_z']:.2f}}}",
        f"\\newcommand{{\\ExpOneEightThreeConjP}}{{{r183['headline_metrics']['conjoint_leaf_block_p']:.5f}}}",
        f"\\newcommand{{\\ExpOneEightFourMirrorZ}}{{{r184['headline_metrics']['mirror_offset_block_z']:.2f}}}",
        f"\\newcommand{{\\ExpOneEightFourMirrorP}}{{{r184['headline_metrics']['mirror_offset_block_p']:.5f}}}",
        f"\\newcommand{{\\ExpOneEightSixGhostZ}}{{{r186['headline_metrics']['global_block_z']:.2f}}}",
        f"\\newcommand{{\\ExpOneEightSixGhostTopFive}}{{{r186['headline_metrics']['top5_retrieval_pct']:.1f}\\%}}",
        f"\\newcommand{{\\ExpOneEightSevenParchLexR}}{{{r187['headline_metrics']['all_parch_vs_lex_spearman_r']:.3f}}}",
        f"\\newcommand{{\\ExpOneEightSevenParchLexP}}{{{r187['headline_metrics']['all_parch_vs_lex_perm_p']:.4f}}}",
        f"\\newcommand{{\\ExpOneEightEightNullP}}{{{r188['headline_metrics']['ms408_interior_m_period_p']:.3f}}}",
        f"\\newcommand{{\\ExpOneEightNineHerbalAZ}}{{{r189['headline_metrics']['ms408_herbalA_z_over_sa_null']:.2f}}}",
        f"\\newcommand{{\\ExpOneNineZeroRedZ}}{{{r190['headline_metrics']['red_offset_block_z']:.2f}}}",
        f"\\newcommand{{\\ExpOneNineZeroChromaZ}}{{{r190['headline_metrics']['combined_chroma_block_z']:.2f}}}",
        f"\\newcommand{{\\ExpOneNineOneGapRedPct}}{{{r191['headline_metrics']['f58v_f65r_hp_red_pct']:.1f}\\%}}",
        f"\\newcommand{{\\ExpOneNineTwoHerbalAZ}}{{{r192['headline_metrics']['herbalA_deg_pres_z']:.2f}}}",
        f"\\newcommand{{\\ExpOneNineThreeMsDOne}}{{{r193['headline_metrics']['ms408_cross_line_d1_ratio']:.2f}x}}",
        f"\\newcommand{{\\ExpOneNineThreeTimmDOne}}{{{r193['headline_metrics']['timm_reset_cross_line_d1_ratio']:.2f}x}}",
        f"\\newcommand{{\\ExpOneNineFourCnnAuroc}}{{{r194['headline_metrics']['cnn_critic_auroc']:.4f}}}",
        f"\\newcommand{{\\ExpOneNineFourForgedDOne}}{{{r194['headline_metrics']['forged_cross_line_d1_ratio']:.2f}x}}",
        f"\\newcommand{{\\ExpOneNineFiveHpDarkZ}}{{{r195['headline_metrics']['hp_dark_global_z']:+.2f}}}",
        f"\\newcommand{{\\ExpOneNineSixExtPass}}{{{r196['headline_metrics']['n_other_corpora_passing_all_3']}}}",
        f"\\newcommand{{\\ExpOneNineSevenAffixPct}}{{{r197['headline_metrics']['ms408_d1_prefix_pct'] + r197['headline_metrics']['ms408_d1_suffix_pct']:.1f}\\%}}",
        f"\\newcommand{{\\ExpOneNineSevenEncScore}}{{{r197['headline_metrics']['encoder_paradox_gates_of_3']}}}",
        f"\\newcommand{{\\ExpOneNineEightHubAfter}}{{{r198['headline_metrics']['f108v_in_top10_after_sinkhorn']}}}",
        f"\\newcommand{{\\ExpOneNineNineSubsetsPass}}{{{r199['headline_metrics']['n_scribe_dialect_subsets_passing_3of3']}}}",
        f"\\newcommand{{\\ExpOneNineNineParadigms}}{{{r199['headline_metrics']['n_multi_form_paradigms_found']}}}",
        f"\\newcommand{{\\ExpTwoZeroZeroApicZ}}{{{r200['headline_metrics']['ms408_best_peeled_rel_z']:+.2f}}}",
        f"\\newcommand{{\\ExpTwoZeroOneLatMonP}}{{{r201['headline_metrics']['ms408_latin_months_p']:.4f}}}",
        f"\\newcommand{{\\ExpTwoZeroTwoHpsR}}{{{r202['headline_metrics']['blind_hps_odd_even_spearman_r']:+.4f}}}",
        f"\\newcommand{{\\ExpTwoZeroTwoTopRep}}{{{r202['headline_metrics']['top25_odd_even_replicated_count']}}}",
        f"\\newcommand{{\\ExpTwoZeroThreePosLofo}}{{{r203['headline_metrics']['posctrl_lofo_acc']*100:.1f}\\%}}",
        f"\\newcommand{{\\ExpTwoZeroThreeMsLofo}}{{{r203['headline_metrics']['ms408_lofo_acc']*100:.1f}\\%}}",
        f"\\newcommand{{\\ExpTwoZeroFourMacerAgree}}{{{r204['headline_metrics']['ms408_macer_agree_pct']:.1f}\\%}}",
        f"\\newcommand{{\\ExpTwoZeroFiveFwerP}}{{{r205['headline_metrics']['global_fwer_perm_p']:.3f}}}",
        f"\\newcommand{{\\ExpTwoZeroSixBlocksPerW}}{{{r206['headline_metrics']['ms408_blocks_per_word']:.2f}}}",
        f"\\newcommand{{\\ExpTwoZeroSevenAntiZ}}{{{r207['headline_metrics']['ms408_anti_cooc_z']:+.2f}}}",
        f"\\newcommand{{\\ExpTwoZeroSevenPhiR}}{{{r207['headline_metrics']['ms408_odd_even_phi_r']:+.4f}}}",
        f"\\newcommand{{\\ExpTwoZeroEightHubTopOne}}{{{r208['headline_metrics']['k15_pmihub_unanchored_top1_pct']:.1f}\\%}}",
        f"\\newcommand{{\\ExpTwoZeroNineAxTwoZ}}{{{r209['headline_metrics']['axis2_eig_z']:+.2f}}}",
        f"\\newcommand{{\\ExpTwoZeroNineAxTwoQP}}{{{r209['headline_metrics']['axis2_quire_kruskal_p']:.3f}}}",
        f"\\newcommand{{\\ExpTwoOneZeroHubR}}{{{r210['headline_metrics']['blind_hub_odd_even_r']:+.4f}}}",
        f"\\newcommand{{\\ExpTwoOneOnePosTopOne}}{{{r211['headline_metrics']['posctrl_syllable_top1_pct']:.1f}\\%}}",
        f"\\newcommand{{\\ExpTwoOneTwoRecR}}{{{r212['headline_metrics']['recipes_blind_r']:+.3f}}}",
        f"\\newcommand{{\\ExpTwoOneThreeOsSlot}}{{{r213['headline_metrics']['os_mean_slot']:.3f}}}",
        f"\\newcommand{{\\ExpTwoOneFourBaxHit}}{{{r214['headline_metrics']['bax_2014_latin_hit_pct']:.1f}\\%}}",
        f"\\newcommand{{\\ExpTwoOneFourHomoZ}}{{{r214['headline_metrics']['homophonic_2to1_latin_z']:+.2f}}}",
        f"\\newcommand{{\\ExpTwoOneFivePosRec}}{{{r215['headline_metrics']['posctrl_anagram_char_recovery_pct']:.1f}\\%}}",
        f"\\newcommand{{\\ExpTwoOneFiveMsZ}}{{{r215['headline_metrics']['ms408_vs_latin_anagram_z']:+.2f}}}",
        f"\\newcommand{{\\ExpTwoOneSixNomZ}}{{{r216['headline_metrics']['nomenclator_block_vs_latin_z']:+.2f}}}",
        f"\\newcommand{{\\ExpTwoOneSevenFals}}{{{r217['headline_metrics']['n_falsified']}}}",
        f"\\newcommand{{\\ExpTwoOneEightNomDist}}{{{r218['headline_metrics']['class11_nomenclator_dist_4d']:.2f}}}",
        f"\\newcommand{{\\ExpTwoOneEightNotDist}}{{{r218['headline_metrics']['class12_notation_dist_4d']:.2f}}}",
        f"\\newcommand{{\\ExpTwoOneNineCelsusZ}}{{{r219['headline_metrics']['ms408_vs_celsus_graphlet_z']:+.2f}}}",
        f"\\newcommand{{\\ExpTwoTwoZeroHubR}}{{{r220['headline_metrics']['blind_odd_even_top100_hub_r']:+.4f}}}",
        f"\\newcommand{{\\ExpTwoTwoOneRawCelsusZ}}{{{r221['headline_metrics']['ms408_raw_vs_celsus_z']:+.2f}}}",
        f"\\newcommand{{\\ExpTwoTwoTwoMacerZ}}{{{r222['headline_metrics']['macer_line12_enrichment_z']:+.2f}}}",
        f"\\newcommand{{\\ExpTwoTwoTwoMsP}}{{{r222['headline_metrics']['ms408_peeled_line12_perm_p']:.3f}}}",
        f"\\newcommand{{\\ExpTwoTwoThreeHapax}}{{{r223['headline_metrics']['fused_latin_peeled_hapax_pct']:.1f}\\%}}",
        f"\\newcommand{{\\ExpTwoTwoFourCelsusZ}}{{{r224['headline_metrics']['ms408_vs_celsus_prefix_z']:+.2f}}}",
        f"\\newcommand{{\\ExpTwoTwoFiveEccLat}}{{{r225['headline_metrics']['fused_latin_ecc_5gram_pct']:.1f}\\%}}",
        f"\\newcommand{{\\ExpTwoTwoSixMsCmi}}{{{r226['headline_metrics']['ms408_coreslot_excess_cmi_bits']:.4f}}}",
        f"\\newcommand{{\\ExpTwoTwoSixMsSlotZ}}{{{r226['headline_metrics']['ms408_coreslot_z']:+.1f}}}",
        f"\\newcommand{{\\ExpTwoTwoSevenPmiR}}{{{r227['headline_metrics']['blind_odd_even_pmi_r']:+.4f}}}",
        f"\\newcommand{{\\ExpTwoTwoEightMaxD}}{{{r228['headline_metrics']['v2_max_abs_cohens_d']:.2f}}}",
        f"\\newcommand{{\\ExpTwoTwoNineChiSq}}{{{r229['headline_metrics']['top15_currier_ab_chi2']:.1f}}}",
        f"\\newcommand{{\\ExpTwoTwoNineUniv}}{{{r229['headline_metrics']['n_universal_grammar_frames']}}}",
        f"\\newcommand{{\\ExpTwoThreeZeroOlGain}}{{+{r230['headline_metrics']['top1_A_gain_pp']:.1f}}}",
        f"\\newcommand{{\\ExpTwoThreeZeroOrGain}}{{+{r230['headline_metrics']['top2_A_gain_pp']:.1f}}}",
        f"\\newcommand{{\\ExpTwoThreeOneEcc}}{{{r231['headline_metrics']['v3_ecc_5gram_pct']:.1f}\\%}}",
        f"\\newcommand{{\\ExpTwoThreeOneMaxD}}{{{r231['headline_metrics']['v3_max_abs_cohens_d']:.2f}}}",
        f"\\newcommand{{\\ExpTwoThreeThreeNormJacc}}{{{r233['headline_metrics']['norm_ab_top80_jaccard']:.3f}}}",
        f"\\newcommand{{\\ExpTwoThreeThreeMacerZ}}{{{r233['headline_metrics']['norm_hps_vs_macer_z']:+.2f}}}",
        f"\\newcommand{{\\ExpTwoThreeFourMaxD}}{{{r234['headline_metrics']['v4_max_abs_cohens_d']:.2f}}}",
        f"\\newcommand{{\\ExpTwoThreeFiveCsvRows}}{{{r235['headline_metrics']['total_csv_rows_exported']}}}",
        f"\\newcommand{{\\ExpTwoThreeSixMaxD}}{{{r236['headline_metrics']['v5_max_abs_cohens_d']:.2f}}}",
        f"\\newcommand{{\\ExpTwoThreeSixHTwo}}{{{r236['headline_metrics']['v5_char_H2']:.3f}}}",
        f"\\newcommand{{\\ExpTwoThreeSevenEdSlotR}}{{{r237['headline_metrics']['ed_bridge_slot_r']:+.3f}}}",
        f"\\newcommand{{\\ExpTwoThreeEightOddEvenR}}{{{r238['headline_metrics']['q20_odd_even_zone_r']:+.4f}}}",
        f"\\newcommand{{\\ExpTwoThreeNineCelsZ}}{{{r239['headline_metrics']['ms408_q20_vs_celsus_z']:+.2f}}}",
        f"\\newcommand{{\\ExpTwoFourZeroLatP}}{{{r240['headline_metrics']['ms408_vs_latin_bipartite_p']:.3f}}}",
        f"\\newcommand{{\\ExpTwoFourOnePosTopOne}}{{{r241['headline_metrics']['posctrl1_k12_top1_pct']:.1f}\\%}}",
        f"\\newcommand{{\\ExpTwoFourOneMsZ}}{{{r241['headline_metrics']['ms408_exp239_k12_avalanche_z']:+.2f}}}",
        f"\\newcommand{{\\ExpTwoFourTwoHoldoutP}}{{{r242['headline_metrics']['ms408_zero_leakage_avalanche_p']:.3f}}}",
        f"\\newcommand{{\\ExpTwoFourThreeRetPct}}{{{r243['headline_metrics']['s4_retention_pct']:.1f}\\%}}",
        f"\\newcommand{{\\ExpTwoFourFourBestDist}}{{{r244['headline_metrics']['closest_4d_dist']:.3f}}}",
        f"\\newcommand{{\\ExpTwoFourFourBestQapZ}}{{{r244['headline_metrics']['best_qap_z']:+.2f}}}",
        f"\\newcommand{{\\ExpTwoFourFiveAbJacc}}{{{r245['headline_metrics']['stage2_ab_top80_jaccard']:.3f}}}",
        f"\\newcommand{{\\ExpTwoFourSixQapZ}}{{{r246['headline_metrics']['s3_best_qap_z']:+.2f}}}",
        f"\\newcommand{{\\ExpTwoFourSevenChaoV}}{{{r247['chao1_lexicon_size_comparison']['MS408_Stage2_Allomorph_Skeleton']['chao1_estimated_V']:.0f}}}",
        f"\\newcommand{{\\ExpTwoFourSevenCov}}{{{r247['headline_metrics']['s3_top50_cov_pct']:.1f}\\%}}",
        f"\\newcommand{{\\ExpTwoFourEightHubR}}{{{r248['headline_metrics']['s2_pmi_hub_r']:+.3f}}}",
        f"\\newcommand{{\\ExpTwoFourNineApicZ}}{{{r249['headline_metrics']['attackC_best_z']:+.2f}}}",
        f"\\newcommand{{\\ExpTwoFiveZeroSlotR}}{{{r250['headline_metrics']['top30_blind_slot_r']:+.4f}}}",
        f"\\newcommand{{\\ExpTwoFiveZeroCsvRows}}{{{r250['headline_metrics']['total_csv_rows_7ledgers']}}}",
        f"\\newcommand{{\\ExpTwoFiveOnePmiR}}{{{r251['headline_metrics']['blind_odd_even_pmi_r']:+.3f}}}",
        f"\\newcommand{{\\ExpTwoFiveTwoBalR}}{{{r252['headline_metrics']['balneo_vs_herbalB_odd_even_r']:+.3f}}}",
        f"\\newcommand{{\\ExpTwoFiveThreeNomD}}{{{r253['headline_metrics']['class13_nomenclator_mean_dist']:.2f}}}",
        f"\\newcommand{{\\ExpTwoFiveThreeNotD}}{{{r253['headline_metrics']['class14_notation_mean_dist']:.2f}}}",
        f"\\newcommand{{\\ExpTwoFiveFourPosHit}}{{{r254['headline_metrics']['posctrl_macer_blind_dict4_hit']*100:.1f}}}",
        f"\\newcommand{{\\ExpTwoFiveFourMsLatHit}}{{{r254['headline_metrics']['ms408_latin_blind_dict4_hit']*100:.1f}}}",
        f"\\newcommand{{\\ExpTwoFiveFiveAuroc}}{{{r255['headline_metrics']['blind_even_liquid_vs_botanical_auroc']:.3f}}}",
        f"\\newcommand{{\\ExpTwoFiveFiveChiSq}}{{{r255['headline_metrics']['blind_even_q20_5role_x_5zone_chi2']:.1f}}}",
        f"\\newcommand{{\\ExpTwoFiveSixNnCos}}{{{r256['headline_metrics']['ms408_stage2_nn_cosine']:.3f}}}",
        f"\\newcommand{{\\ExpTwoFiveSevenMsZ}}{{{r257['headline_metrics']['ms408_blind_even_bigram_z']:+.2f}}}",
        f"\\newcommand{{\\ExpTwoFiveEightRecPct}}{{{r258['headline_metrics']['pharma_label_recipes_s_presence_rate']*100:.1f}}}",
        f"\\newcommand{{\\ExpTwoFiveNineEffRank}}{{{r259['headline_metrics']['ms408_stage2_eff_rank']:.2f}}}",
        f"\\newcommand{{\\ExpTwoFiveNineTopThreeVar}}{{{r259['headline_metrics']['ms408_stage2_top3_svd_var']*100:.1f}}}",
        f"\\newcommand{{\\ExpTwoSixZeroAxisOneVar}}{{{r260['headline_metrics']['axis1_odd_var_share']*100:.1f}}}",
        f"\\newcommand{{\\ExpTwoSixOnePosRTwo}}{{{r261['headline_metrics']['ms408_blind_positional_slot_r2']:.4f}}}",
        f"\\newcommand{{\\ExpTwoSixTwoAxisTwoP}}{{{r262['headline_metrics']['axis2_pharma_vs_non_mwu_p']:.5f}}}",
        f"\\newcommand{{\\ExpTwoSixThreeMsRank}}{{{r263['headline_metrics']['ms408_folio_topic_eff_rank']:.2f}}}",
        f"\\newcommand{{\\ExpTwoSixThreeMacerRank}}{{{r263['headline_metrics']['macer_folio_topic_eff_rank']:.2f}}}",
        f"\\newcommand{{\\ExpTwoSixThreeDocR}}{{{r263['headline_metrics']['ms408_odd_even_80x80_doc_corr_r']:+.4f}}}",
        f"\\newcommand{{\\ExpTwoSixFiveStartR}}{{{r265['headline_metrics']['odd_even_line_start_r']:+.4f}}}",
        f"\\newcommand{{\\ExpTwoSixSixMacerZ}}{{{r266['headline_metrics']['ms408_vs_macer_blind_even_z']:+.2f}}}",
        f"\\newcommand{{\\ExpTwoSixSixCelsZ}}{{{r266['headline_metrics']['ms408_vs_celsus_blind_even_z']:+.2f}}}",
        f"\\newcommand{{\\ExpTwoSixSevenIntR}}{{{r267['headline_metrics']['max_interior_sort_abs_r']:.4f}}}",
        f"\\newcommand{{\\ExpTwoSixEightSecNmi}}{{{r268['headline_metrics']['unsup_k6_vs_section_nmi']:.4f}}}",
        f"\\newcommand{{\\ExpTwoSixNineQuireNmi}}{{{r269['headline_metrics']['nmi_vs_quire']:.4f}}}",
        f"\\newcommand{{\\ExpTwoSevenZeroDocZ}}{{{r270['headline_metrics']['ms408_vs_celsus_3cue_doc_z']:+.2f}}}",
        f"\\newcommand{{\\ExpTwoSevenZeroMargZ}}{{{r270['headline_metrics']['ms408_vs_celsus_3cue_margin_z']:+.2f}}}",
        f"\\newcommand{{\\ExpTwoSevenOneSeasonP}}{{{r271['headline_metrics']['same_season_perm_p']:.4f}}}",
        f"\\newcommand{{\\ExpTwoSevenTwoPairsZ}}{{{r272['headline_metrics']['z_pairs_jacc_ge50']:+.2f}}}",
        f"\\newcommand{{\\ExpTwoSevenThreeBencaoZ}}{{{r273['headline_metrics']['rank1_blind_even_z']:+.2f}}}",
        f"\\newcommand{{\\ExpTwoSevenFourRingN}}{{{r274['headline_metrics']['f57v_n_ring_tokens']}}}",
        f"\\newcommand{{\\ExpTwoSevenFiveSwapPct}}{{{r275['headline_metrics']['same_dialect_swap_rate']*100:.1f}}}",
        f"\\newcommand{{\\ExpTwoSevenSixVolCov}}{{{r276['headline_metrics']['volvelle_body_token_coverage']*100:.1f}}}",
        f"\\newcommand{{\\ExpTwoSevenSevenShenZ}}{{{r277['headline_metrics']['shennong_z']:+.2f}}}",
        f"\\newcommand{{\\ExpTwoSevenEightSecSig}}{{{r278['headline_metrics']['n_suffix_pairs_sec_distinct_v_ge010']}}}",
        f"\\newcommand{{\\ExpTwoSevenNineMinP}}{{{r279['headline_metrics']['min_p_across_all_botanical_tests']:.3f}}}",
        f"\\newcommand{{\\ExpTwoEightZeroWinD}}{{{r280['headline_metrics']['winner_5d_dist']:.2f}}}",
        f"\\newcommand{{\\ExpTwoEightZeroRatio}}{{{r280['headline_metrics']['winner_advantage_ratio']:.2f}}}",
        f"\\newcommand{{\\ExpTwoEightTwoSufR}}{{{r282['headline_metrics']['suffix_70cell_odd_even_spearman_r']:+.4f}}}",
        f"\\newcommand{{\\ExpTwoEightThreeCurBZ}}{{{r283['headline_metrics']['currierB_suffix_diff_root_z']:+.2f}}}",
        f"\\newcommand{{\\ExpTwoEightThreeCurAZ}}{{{r283['headline_metrics']['currierA_suffix_diff_root_z']:+.2f}}}",
        f"\\newcommand{{\\ExpTwoEightThreeLatZ}}{{{r283['headline_metrics']['latin_suffix2_diff_root_z']:+.2f}}}",
        f"\\newcommand{{\\ExpTwoEightFourLocusR}}{{{r284['headline_metrics']['suffix_x_locus_60cell_odd_even_r']:+.4f}}}",
        f"\\newcommand{{\\ExpTwoEightFiveChiSq}}{{{r285['headline_metrics']['same_root_label_vs_prose_chi2']:.1f}}}",
        f"\\newcommand{{\\ExpTwoEightSixPurity}}{{{r286['headline_metrics']['ms408_block_purity_2cluster']*100:.1f}\\%}}",
        f"\\newcommand{{\\ExpTwoEightSixPmiR}}{{{r286['headline_metrics']['ms408_144cell_odd_even_pmi_r']:+.4f}}}",
        f"\\newcommand{{\\ExpTwoEightSevenBipR}}{{{r287['headline_metrics']['obj_proc_bipartite_odd_even_pmi_r']:+.4f}}}",
        f"\\newcommand{{\\ExpTwoEightEightRingChi}}{{{r288['A2_f57v_ring3_glyph_coverage']['chi2']:.1f}}}",
        f"\\newcommand{{\\ExpTwoEightNineZhZ}}{{{r289['headline_metrics']['ms408_vs_chinese_prop_z']:+.2f}}}",
        f"\\newcommand{{\\ExpTwoEightNineLatZ}}{{{r289['headline_metrics']['ms408_vs_latin_prop_z']:+.2f}}}",
        f"\\newcommand{{\\ExpTwoNineZeroNoOP}}{{{r290['headline_metrics']['without_o_p']:.3f}}}",
        f"\\newcommand{{\\ExpTwoNineOneMacZ}}{{{r291['headline_metrics']['macer_stem4_76herb_z']:+.2f}}}",
        f"\\newcommand{{\\ExpTwoNineTwoMOneBits}}{{{r292['headline_metrics']['M1_bits_saved_total']:,.1f}}}",
        f"\\newcommand{{\\ExpTwoNineTwoMTwoBits}}{{{r292['headline_metrics']['M2_bits_saved_total']:,.1f}}}",
        f"\\newcommand{{\\ExpTwoNineThreeCurAZ}}{{{r293['headline_metrics']['currierA_root_final_z']:+.2f}}}",
        f"\\newcommand{{\\ExpTwoNineThreeCurBZ}}{{{r293['headline_metrics']['currierB_root_final_z']:+.2f}}}",
        f"\\newcommand{{\\ExpTwoNineFourGalR}}{{{r294['headline_metrics']['gallows_28cell_odd_even_r']:+.4f}}}",
        f"\\newcommand{{\\ExpTwoNineFiveRedPct}}{{{r295['headline_metrics']['ms408_total_corr_pct']:.1f}\\%}}",
        f"\\newcommand{{\\ExpTwoNineSixHerbDiff}}{{{r296['headline_metrics']['e_vs_o_herbal_diff']*100:+.1f}}}",
        f"\\newcommand{{\\ExpTwoNineSevenRfR}}{{{r297['headline_metrics']['rfinal_70cell_odd_even_r']:+.4f}}}",
        f"\\newcommand{{\\ExpTwoNineEightCurBAcc}}{{{r298['headline_metrics']['task2_curB_5slot_blind_acc_pct']:.1f}\\%}}",
        f"\\newcommand{{\\ExpTwoNineEightFiveAcc}}{{{r298['headline_metrics']['task1_5slot_blind_acc_pct']:.1f}\\%}}",
        f"\\newcommand{{\\ExpTwoNineNineLatSame}}{{{r299['headline_metrics']['latin_same_author_celsus_28slot_acc_pct']:.1f}\\%}}",
        f"\\newcommand{{\\ExpThreeZeroZeroOovSe}}{{{r300['headline_metrics']['oov_zeroshot_start_vs_end_auroc']:.4f}}}",
        f"\\newcommand{{\\ExpThreeZeroZeroOovLp}}{{{r300['headline_metrics']['oov_zeroshot_label_vs_prose_auroc']:.4f}}}",
        f"\\newcommand{{\\ExpThreeZeroOneFolioPct}}{{{r301['headline_metrics']['ms408_code_share_of_folio_mi_pct']:.1f}\\%}}",
        f"\\newcommand{{\\ExpThreeZeroOneResBits}}{{{r301['headline_metrics']['ms408_residual_root_folio_bits']:.4f}}}",
        f"\\newcommand{{\\ExpThreeZeroTwoMinQ}}{{{r302['headline_metrics']['min_bh_fdr_q']:.3f}}}",
        f"\\newcommand{{\\ExpThreeZeroThreeAuroc}}{{{r303['headline_metrics']['lofo_5slot_jar_vs_plant_auroc']:.4f}}}",
        f"\\newcommand{{\\ExpThreeZeroFourWilD}}{{{r304['headline_metrics']['wilkins_d4']:.2f}}}",
        f"\\newcommand{{\\ExpThreeZeroFourSemD}}{{{r304['headline_metrics']['semitic_d4']:.2f}}}",
        f"\\newcommand{{\\ExpThreeZeroFourRatio}}{{{r304['headline_metrics']['winner_advantage_ratio']:.2f}}}",
        f"\\newcommand{{\\ExpThreeZeroFiveBalAcc}}{{{r305['global_6class_lofo']['lofo_balanced_acc']*100:.1f}\\%}}",
        f"\\newcommand{{\\ExpThreeZeroFiveLsLzAuroc}}{{{r305['within_section_contrasts']['Celestial_Ls_Stars_vs_Lz_Zodiac']['lofo_auroc']:.4f}}}",
        f"\\newcommand{{\\ExpThreeZeroSixLcLen}}{{{r306['word_length_profile']['per_class']['Lc']['mean_len']:.2f}}}",
        f"\\newcommand{{\\ExpThreeZeroSixLfLen}}{{{r306['word_length_profile']['per_class']['Lf']['mean_len']:.2f}}}",
        f"\\newcommand{{\\ExpThreeZeroSevenWilD}}{{{r307['models']['Wilkins_1668_Real_Character_40Genus']['dist_5d_to_ms408']:.2f}}}",
        f"\\newcommand{{\\ExpThreeZeroSevenPharRfZ}}{{{r307['models']['Medieval_Antidotarium_Pharmacopoeia_Code']['inv2_rfinal_topic_z']:+.2f}}}",
        f"\\newcommand{{\\ExpThreeZeroEightLfFold}}{{{r308['length_matched_prose_controls']['lf_plus_f5_min3']['fold']:.2f}}}",
        f"\\newcommand{{\\ExpThreeZeroNineHerbR}}{{{r309['vertical_shelf_gradient']['top_5_features'][0]['spearman_r_top_to_bottom']:+.4f}}}",
        f"\\newcommand{{\\ExpThreeOneZeroAstroAuroc}}{{{r310['within_astro_Ls_Stars_vs_A_Rings']['lofo_auroc']:.4f}}}",
        f"\\newcommand{{\\ExpThreeOneZeroZodAuroc}}{{{r310['within_zodiac_Lz_Nymphs_vs_Z_Rings']['lofo_auroc']:.4f}}}",
        f"\\newcommand{{\\ExpThreeOneOneLfOr}}{{{r311['productive_o_labelization_by_class']['Lf']['odds_ratio']:.2f}}}",
        f"\\newcommand{{\\ExpThreeOneTwoLfAftEdy}}{{{r312['quire20_slot_profiles']['Lf_top_Ingredients']['after_edy_rate']*100:.1f}\\%}}",
        f"\\newcommand{{\\ExpThreeOneThreeOovCov}}{{{r313['blind_even_quire_coverage_oov_only']['pct_ge2_tags']:.1f}\\%}}",
        f"\\newcommand{{\\ExpThreeOneThreeStartEnd}}{{{r313['rulebook22_blind_even_oov_auroc']['axis1_line_start_vs_end_oov_auroc']:.4f}}}",
        f"\\newcommand{{\\ExpThreeOneFourDOnePct}}{{{r314['within_cell_pair_edit_distance_freq_ge5']['d1_pct']:.1f}\\%}}",
        f"\\newcommand{{\\ExpThreeOneFourScribeTwoZ}}{{{r314['single_scribe_within_5slot_folio_locking']['Scribe2_Balneo_B']['perm_z']:+.2f}}}",
        f"\\newcommand{{\\ExpThreeOneFiveProgR}}{{{r315['odd_to_even_18cell_progression_replication']['spearman_r']:+.4f}}}",
        f"\\newcommand{{\\ExpThreeOneSixAllBurstPp}}{{{r316['MS408_All_Prose_WithinFolio_Within5Slot']['excess_pp']:+.2f}}}",
        f"\\newcommand{{\\ExpThreeOneSevenQTwoZeroZ}}{{{r317['results']['MS408_Quire20_Pure5Slot_Unigram']['perm_z']:+.2f}}}",
        f"\\newcommand{{\\ExpThreeOneEightKThreeZ}}{{{r318['k_sweep_blind_even_r2']['K3']['perm_z']:+.2f}}}",
        f"\\newcommand{{\\ExpThreeOneNineAgreePct}}{{{r319['split_half_archetype_agreement_pct']:.1f}\\%}}",
        f"\\newcommand{{\\ExpThreeOneNineArchTwoR}}{{{r319['split_half_affinity_reliability_all_herbal']['Archetype_2']['r']:+.3f}}}",
        f"\\newcommand{{\\ExpThreeTwoZeroTokH}}{{{r320['kruskal_token_count']['H']:.2f}}}",
        f"\\newcommand{{\\ExpThreeTwoOneSOneHits}}{{{r321['Scribe1_CurrierA_Herbal_Only']['n_fdr_005']}}}",
        f"\\newcommand{{\\ExpThreeTwoOneCentR}}{{{r321['Scribe1_CurrierA_Herbal_Only']['top_5'][0]['spearman_r']:+.3f}}}",
        f"\\newcommand{{\\ExpThreeTwoTwoRows}}{{{r322['n_total_token_rows']}}}",
        f"\\newcommand{{\\ExpThreeTwoThreeBothR}}{{{r323['controlled_pairs']['Arch2_vs_vertical_paint_centroid']['quire_and_layout_controlled']['r']:+.3f}}}",
        f"\\newcommand{{\\ExpThreeTwoFourPass}}{{{r324['predictions_passed_of_6']}}}",
        f"\\newcommand{{\\ExpThreeTwoFiveLlullRes}}{{{r325['models_5d']['Ramon_Llull_1305_ArsMagna_4Ring_Wheel']['inv5_within_slot_residual_bits']:.3f}}}",
        f"\\newcommand{{\\ExpThreeTwoSixZodR}}{{{r326['zodiac_Lz_labels_calendar_5slot']['cyclic_month_proximity']['spearman_r_dist_vs_sim']:+.3f}}}",
        f"\\newcommand{{\\ExpThreeTwoSevenVowelR}}{{{r327['single_slot_only_cyclic_r']['Only_Vowel']:+.3f}}}",
        f"\\newcommand{{\\ExpThreeTwoEightRftR}}{{{r328['top_10_slot_drivers_quire_and_layout_controlled'][0]['r_vert_centroid_ctrl']:+.3f}}}",
        f"\\newcommand{{\\ExpThreeTwoNineLlullD}}{{{r329['models_5d']['Soft_Ramon_Llull_1305_4Ring_Wheel']['dist_5d_to_ms408']:.2f}}}",
        f"\\newcommand{{\\ExpThreeTwoNineRingThreeV}}{{{r329['f57v_circular_rings_inventory'][1]['vowel_eoa_pct']:.1f}\\%}}",
        f"\\newcommand{{\\ExpThreeThreeZeroBalVa}}{{{r330['section_profiles']['B']['V_a_pct']:.1f}\\%}}",
        f"\\newcommand{{\\ExpThreeThreeOnePharmaDiff}}{{{r331['testA_zandbergen_f88r_roots_vs_f89_complete_plants']['score_diff_root_minus_leaf']:+.3f}}}",
        f"\\newcommand{{\\ExpThreeThreeTwoFourRingCov}}{{{r332['full_4ring_union_inventory']['all_prose_word_coverage_pct']:.2f}\\%}}",
        f"\\newcommand{{\\ExpThreeThreeThreeSufPres}}{{{r333['partC_same_root_AB_5slot_preservation']['S']['same_dominant_value_pct']:.1f}\\%}}",
        f"\\newcommand{{\\ExpThreeThreeFourCancerDiff}}{{{r334['monthly_trajectory'][6]['a_minus_e_pp']:+.1f}}}",
        f"\\newcommand{{\\ExpThreeThreeFiveLagMatch}}{{{r335['best_period_match_rate']*100:.1f}\\%}}",
        f"\\newcommand{{\\ExpThreeThreeSixLzMonthR}}{{{r336['month_trend_spearman']['month_vs_Lz_a_minus_e']['r']:+.3f}}}",
        f"\\newcommand{{\\ExpThreeThreeSixRingMonthR}}{{{r336['month_trend_spearman']['month_vs_Ring_a_minus_e']['r']:+.3f}}}",
        f"\\newcommand{{\\ExpThreeThreeSevenTotalRings}}{{{r337['total_circular_rings_ge8_tokens']}}}",
        f"\\newcommand{{\\ExpThreeThreeEightCosLift}}{{{r338['partA_currier_AB_overlap']['vocab_cosine_lift_uni_over_raw']:.2f}}}",
        f"\\newcommand{{\\ExpThreeThreeNineFrameOr}}{{{r339['partB_identical_4slot_frame_a_e_minimal_pairs']['pooled_within_shared_frames_2x2']['odds_ratio']:.1f}}}",
        f"\\newcommand{{\\ExpThreeFourZeroHrOr}}{{{r340['partA_herbalA_vs_recipes_pre_post_fisher']['odds_ratio']:.2f}}}",
        f"\\newcommand{{\\ExpThreeFourOneCovTwo}}{{{r341['corpus_token_coverage']['pct_ge2_verified_slot_meanings']:.2f}\\%}}",
        f"\\newcommand{{\\ExpThreeFourTwoMantelR}}{{{r342['partB_cross_sign_root_sharing']['cyclic_month_dist_vs_root_jaccard_r']:+.3f}}}",
        f"\\newcommand{{\\ExpThreeFourThreeSolsticeZ}}{{{r343['models']['M1_2Polarity_Solstice_Half']['cohesion_z']:+.2f}}}",
        f"\\newcommand{{\\ExpThreeFourFourOddEvenR}}{{{r344['partA_blind_odd_to_even_replication']['spearman_r']:+.4f}}}",
        f"\\newcommand{{\\ExpThreeFourFiveFixedDayP}}{{{r345['partB_fixed_day_of_month_consistency']['perm_p']:.3f}}}",
        f"\\newcommand{{\\ExpThreeFourSixMinQ}}{{{r346['min_global_q']:.3f}}}",
        f"\\newcommand{{\\ExpThreeFourSevenBalPcR}}{{{r347['partB_blind_top_to_bottom_pc1_reliability']['5slot_pc1_top_vs_bot_r']:+.3f}}}",
        f"\\newcommand{{\\ExpThreeFourEightBifCos}}{{{r348['partB_physical_codex_structure']['conjoint_bifolium_cos_mean']:+.3f}}}",
        f"\\newcommand{{\\ExpThreeFourNineLfOr}}{{{r349['partB_positional_bias_identical_frames']['Line-Final_vs_Line-Medial']['pooled_OR']:.2f}}}",
        f"\\newcommand{{\\ExpThreeFiveZeroZoneR}}{{{r350['partB_3zone_recipe_template_grammar']['odd_vs_even_folio_44dim_spearman_r']:+.3f}}}",
        f"\\newcommand{{\\ExpThreeFiveZeroEchoP}}{{{r350['partC_within_recipe_ingredient_echo']['content_echo_wilcoxon_p_greater']:.3f}}}",
        f"\\newcommand{{\\ExpThreeFiveOneFixedSOr}}{{{r351['partB_fixed_suffix_linefinal_va_test']['pooled_OR_within_shared_suffixes']:.2f}}}",
        f"\\newcommand{{\\ExpThreeFiveTwoApiciusLift}}{{{r352['partA_start20_to_body80_echo']['Apicius_Recipes_Latin_4charStem']['lift_ratio']:.2f}}}",
        f"\\newcommand{{\\ExpThreeFiveTwoQTwoSurfLift}}{{{r352['partB_first50_to_second50_burstiness']['MS408_Q20_SurfaceWords']['lift_ratio']:.2f}}}",
        f"\\newcommand{{\\ExpThreeFiveThreeHaQTwoR}}{{{r353['partA_cross_section_44d_3zone_alignment']['Herbal-A_vs_Q20-Recipes']['spearman_r_44d']:+.3f}}}",
        f"\\newcommand{{\\ExpThreeFiveFourFiveSlotLift}}{{{r354['partA_50_50_df50_ablation_ranked'][0]['lift']:.3f}}}",
        f"\\newcommand{{\\ExpThreeFiveFiveTopExcess}}{{{r355['top30_mean_excess_pp']:+.1f}}}",
        f"\\newcommand{{\\ExpThreeFiveSixBalFiveSlotLift}}{{{r356['partA_50_50_ablation']['5Slot_Tuple']['lift']:.3f}}}",
        f"\\newcommand{{\\ExpThreeFiveSixAdjParaP}}{{{r356['partB_within_folio_adjacent_para_continuity']['adj_5slot_mw_p']:.4f}}}",
        f"\\newcommand{{\\ExpThreeFiveSevenGpOr}}{{{r357['crib_H2_recipe_3zone_steepness_q20_vs_apicius']['q20_Gp_start_vs_end_OR']:.2f}}}",
        f"\\newcommand{{\\ExpThreeFiveEightAbJacLift}}{{{r358['partA_5slot_lexicon_compression_and_ab_convergence']['AB_jaccard_lift']:.2f}}}",
        f"\\newcommand{{\\ExpThreeFiveNineMThreeGates}}{{{r359['models']['M3_Meaningful_Structured_Code']['gates_passed']}}}",
        f"\\newcommand{{\\ExpThreeFiveNineMTwoGates}}{{{r359['models']['M2_NonSemantic_SessionDrift']['gates_passed']}}}",
        f"\\newcommand{{\\ExpThreeSixZeroIndepRatio}}{{{r360['MS408_All']['independence_ratio_joint_over_sum']*100:.1f}\\%}}",
        f"\\newcommand{{\\ExpThreeSixOneDomAcc}}{{{r361['partA_blind_4task_compositional_5dial_decoder']['task1_blind_even_folio_3domain_accuracy']*100:.1f}\\%}}",
        f"\\newcommand{{\\ExpThreeSixOneZoneAuroc}}{{{r361['partA_blind_4task_compositional_5dial_decoder']['task2_blind_even_q20_start_vs_end_auroc']:.4f}}}",
        f"\\newcommand{{\\ExpThreeSixTwoQTwoExpPct}}{{{r362['Q20_280_paragraphs_causal_5slot_sufficiency']['pct_echo_explained_by_5slot_alone']:.1f}\\%}}",
        f"\\newcommand{{\\ExpThreeSixThreeHaRareP}}{{{r363['sections']['Herbal-A']['df20_rare_emp_p_6th_layer']:.3f}}}",
        f"\\newcommand{{\\ExpThreeSixThreeBalRareP}}{{{r363['sections']['Balneo']['df20_rare_emp_p_6th_layer']:.4f}}}",
        f"\\newcommand{{\\ExpThreeSixFourWheelIndep}}{{{r364['partB_wheel_simulation_vs_ms408_and_latin']['Sim2_4Ring_Wheel_with_RFS_Coupling']['independence_ratio']*100:.1f}\\%}}",
        f"\\newcommand{{\\ExpThreeSixFiveKwStat}}{{{r365['partB_7section_zodiac_solstice_polarity_map']['kruskal_stat']:.1f}}}",
        f"\\newcommand{{\\ExpThreeSixSixFdrPairs}}{{{r366['partA_sub5slot_folio_locked_tuples']['n_fdr_lt_005']}}}",
        f"\\newcommand{{\\ExpThreeSixSevenVisP}}{{{r367['partB_cross_quire_visual_similarity']['rare_jaccard_vs_16d_visual_mantel_p']:.3f}}}",
        f"\\newcommand{{\\ExpThreeSixEightMedKw}}{{{r368['partA_strictly_line_medial_only']['kruskal_stat']:.1f}}}",
        f"\\newcommand{{\\ExpThreeSixEightResKw}}{{{r368['partB_line_length_residualization']['residualized_7section_kruskal_stat']:.1f}}}",
        f"\\newcommand{{\\ExpThreeSixNineTopDist}}{{{r369['schemas_ranked_closest_to_ms408'][0]['dist_5d_to_ms408']:.2f}}}",
        f"\\newcommand{{\\ExpThreeSevenZeroFfiveSevenAnom}}{{{r370['partB_landmark_ranks']['f57v']['global_22d_anomaly']:.2f}}}",
        f"\\newcommand{{\\ExpThreeSevenOneFsixSixMarginLlr}}{{{r371['partC_f66r_and_f116v']['f66r_by_locus']['Margin_Labels']['zodiac_pre_minus_post_llr']:+.3f}}}",
        f"\\newcommand{{\\ExpThreeSevenOneFsixSixBodyLlr}}{{{r371['partC_f66r_and_f116v']['f66r_by_locus']['Body_Prose']['zodiac_pre_minus_post_llr']:+.3f}}}",
        f"\\newcommand{{\\ExpThreeSevenTwoZOneOr}}{{{r372['partC_zone1_currier_AB_reverse_lookup']['A_vs_B_OR']:.2f}}}",
        f"\\newcommand{{\\ExpThreeSevenThreePharmaVaOr}}{{{r373['per_section_comparison'][1]['va_OR']:.2f}}}",
        f"\\newcommand{{\\ExpThreeSevenFourFthreeSmPct}}{{{r374['partB_top_anomalous_prose_folios'][0]['S_m_pct']:.1f}\\%}}",
        f"\\newcommand{{\\ExpThreeSevenFourGpfR}}{{{r374['partA_layout_mechanics_correlations']['Gp_Gf_rate_vs_para_start_rate_r']:+.3f}}}",
        f"\\newcommand{{\\ExpThreeSevenFiveFthreeOr}}{{{r375['partA_interior_m_distribution']['f3r_vs_rest_interior_OR']:.2f}}}",
        f"\\newcommand{{\\ExpThreeSevenSixBiregLp}}{{{r376['partA_same_folio_labels_vs_prose_scan']['n_biregister_crossing_zero_fdr']}}}",
        f"\\newcommand{{\\ExpThreeSevenSevenSpRet}}{{{r377['key_channels']['S_to_P_domino']['wrap_retention_pct']:.1f}\\%}}",
        f"\\newcommand{{\\ExpThreeSevenSevenRfRet}}{{{next(r['wrap_retention_pct'] for r in r377['all_25_transitions_sorted'] if r['transition']=='RF_t -> RF_t+1'):.1f}\\%}}",
        f"\\newcommand{{\\ExpThreeSevenEightAbSpR}}{{{r378['partB_currierAB_syntax_invariance']['S_to_P_AB_spearman_r']:+.4f}}}",
        f"\\newcommand{{\\ExpThreeSevenEightEdyQoOr}}{{{r378['partA_top_attracted_S_to_P'][0]['odds_ratio']:.2f}}}",
        f"\\newcommand{{\\ExpThreeSevenNineApicSpRet}}{{{r379['Latin_Apicius_Wrapped_25Pair']['S_to_P_retention_pct']:.1f}\\%}}",
        f"\\newcommand{{\\ExpThreeSevenNineMacerSpRet}}{{{r379['Latin_Macer_Wrapped_25Pair']['S_to_P_retention_pct']:.1f}\\%}}",
        f"\\newcommand{{\\ExpThreeEightZeroTotalGain}}{{{r380['stepwise_gains_bits_per_token']['Total_T0_to_T4_gain']:.4f}}}",
        f"\\newcommand{{\\ExpThreeEightZeroBitsSaved}}{{{r380['stepwise_gains_bits_per_token']['Total_bits_saved_on_blind_even_half']:,.1f}}}",
        f"\\newcommand{{\\ExpThreeEightOnePrefShare}}{{{r381['partA_per_dial_residual_entropy']['P_Prefix']['share_of_remaining_payload_pct']:.1f}\\%}}",
        f"\\newcommand{{\\ExpThreeEightOneSecKw}}{{{r381['partB_section_residual_entropy']['kruskal_stat']:.2f}}}",
        f"\\newcommand{{\\ExpThreeEightTwoSufDomR}}{{{r382['partA_5dial_minimal_pair_commutation_matrix']['S_Suffix']['blind_odd_even_domain_r']:+.3f}}}",
        f"\\newcommand{{\\ExpThreeEightThreeIdiomR}}{{{r383['partA_blind_odd_to_even_syntax_residual_pmi']['spearman_r']:+.4f}}}",
        f"\\newcommand{{\\ExpThreeEightThreeEvenLift}}{{{r383['partB_odd_discovered_idioms_blind_even_test']['blind_even_lift_over_syntax']:.2f}}}",
        f"\\newcommand{{\\ExpThreeEightFourWrapOr}}{{{r384['partA_blind_even_line_wrap_cohesion']['inline_vs_wrap_OR']:.2f}}}",
        f"\\newcommand{{\\ExpThreeEightFiveMatR}}{{{r385['blind_odd_even_full_matrix_spearman_r']:+.4f}}}",
        f"\\newcommand{{\\ExpThreeEightSixTriObs}}{{{r386['MS408_5Dial_Trigrams']['blind_even_obs_sum']}}}",
        f"\\newcommand{{\\ExpThreeEightSevenWinDist}}{{{r387['winner_dist_5d']:.3f}}}",
        f"\\newcommand{{\\ExpThreeEightEightSolOr}}{{{r388['Landmark2_Zodiac_External_Physical_Attributes']['PreSolstice_vs_PostSolstice_VaVe_OR']:.2f}}}",
        f"\\newcommand{{\\ExpThreeEightNineGridDist}}{{{r389['winner_dist_5d']:.3f}}}",
        f"\\newcommand{{\\ExpThreeNineZeroTopThreeAcc}}{{{r390['partA_factor_decomposition_RF_prediction']['Given_PGV']['blind_even_top3_acc_pct']:.2f}\\%}}",
        f"\\newcommand{{\\ExpThreeNineOneDist}}{{{r391['TableBound_Real_Latin_5Col_Encoder']['dist_5d_to_MS408']:.3f}}}",
        f"\\newcommand{{\\ExpThreeNineTwoRetPct}}{{{r392['information_theoretic_budget']['pct_Latin_word_entropy_retained']:.1f}\\%}}",
        f"\\newcommand{{\\ExpThreeNineThreeEvenZ}}{{{r393['blind_even_50x50_ppmi_alignment']['perm_z']:+.2f}}}",
        f"\\newcommand{{\\ExpThreeNineFourMhgWrap}}{{{r394['models']['MHG_German_Raw_Wrapped']['I2_S_to_P_wrap_retention_pct']:.1f}\\%}}",
        f"\\newcommand{{\\ExpThreeNineFiveFsevenFiveR}}{{{r395['f75r_Balneo_FullPage_Decoding']['blind_LOFO_slot_order_spearman_r']:+.4f}}}",
        f"\\newcommand{{\\ExpThreeNineSixCappelliR}}{{{r396['observed_visual_bijection_spearman_r']:+.4f}}}",
        f"\\newcommand{{\\ExpThreeNineSevenZipfR}}{{{r397['zipf_stroke_law_MS408']['spearman_r_strokes_vs_freq']:+.4f}}}",
        f"\\newcommand{{\\ExpThreeNineEightQtwoEcho}}{{{r398['MS408_Q20_StarParagraphs']['within_recipe_50_50_5dial_echo_lift']:.3f}}}",
        f"\\newcommand{{\\ExpThreeNineNineCodexPct}}{{{r399['pct_folios_positive_lofo_r']:.1f}\\%}}",
        f"\\newcommand{{\\ExpFourZeroZeroMeanR}}{{{r400['verified_structural_pillars']['codex_wide_blind_LOFO_mean_r']:+.4f}}}",
        f"\\newcommand{{\\ExpFourZeroOneLatHit}}{{{r401['regime1_fixed_visual_cappelli_MS408']['latin_dict4_hit_pct']:.2f}\\%}}",
        f"\\newcommand{{\\ExpFourZeroOneCtrlHit}}{{{r401['positive_control_cappelli_macer_latin_hit_pct']:.2f}\\%}}",
        f"\\newcommand{{\\ExpFourZeroTwoZodP}}{{{r402['Zodiac_Cappelli_SignMonth_Alignment']['perm_p_1000x']:.4f}}}",
        f"\\newcommand{{\\ExpFourZeroThreeBigramR}}{{{r403['Axis3_CharBigramMatrix_225cells']['spearman_r']:+.4f}}}",
        f"\\newcommand{{\\ExpFourZeroThreeBigramP}}{{{r403['Axis3_CharBigramMatrix_225cells']['perm_p_10000x']:.5f}}}",
        f"\\newcommand{{\\ExpFourZeroFourIntR}}{{{r404['strict_word_interior_only_15x15']['spearman_r']:+.4f}}}",
        f"\\newcommand{{\\ExpFourZeroFourIntP}}{{{r404['strict_word_interior_only_15x15']['perm_p_10000x']:.5f}}}",
        f"\\newcommand{{\\ExpFourZeroFiveLigHit}}{{{r405['regime1_fixed_15c_ligature_MS408']['latin_dict4_hit_pct']:.2f}\\%}}",
        f"\\newcommand{{\\ExpFourZeroSixAbjHit}}{{{r406['regime1_fixed_visual_consonants_MS408']['latin_skel_hit_pct']:.2f}\\%}}",
        f"\\newcommand{{\\ExpFourZeroSixAbjP}}{{{r406['regime1_fixed_visual_consonants_MS408']['latin_perm_p_1000x']:.4f}}}",
        f"\\newcommand{{\\ExpFourZeroSevenAnagLat}}{{{r407['ms408_cappelli_transposition_tests']['anag_lat']['obs_full_even_pct']:.2f}\\%}}",
        f"\\newcommand{{\\ExpFourZeroEightPosCtrl}}{{{r408['positive_control_bijective_encrypted_macer_latin']['blind_dict4_hit_pct']:.1f}\\%}}",
        f"\\newcommand{{\\ExpFourZeroEightMsLat}}{{{r408['ms408_strictly_bijective_blind_even']['Latin']['blind_dict4_hit_pct']:.2f}\\%}}",
        f"\\newcommand{{\\ExpFourZeroNineMhgZ}}{{{r409['cappelli_15glyph_language_ranking'][0]['combined_mean_z']:+.2f}}}",
        f"\\newcommand{{\\ExpFourZeroNinePinyinR}}{{{next(x['interior_bigram_r'] for x in r409['raw_13glyph_language_ranking'] if x['language']=='Raw_Mandarin_Pinyin'):+.4f}}}",
        f"\\newcommand{{\\ExpFourOneZeroMsIocRat}}{{{r410['partA_friedman_ioc_periodic_scan_p1_to_20']['MS408_Voynich']['peak_to_base_ratio']:.3f}}}",
        f"\\newcommand{{\\ExpFourOneZeroThreePosMs}}{{{r410['partB_position_dependent_3alphabet_bijective_sa']['MS408_Voynich_to_Latin']['blind_even_dict4_hit_pct']:.2f}\\%}}",
        f"\\newcommand{{\\ExpFourOneOneHomCtrl}}{{{r411['homophone_merge_plus_bijective_sa']['PosCtrl_28Sym_Homophonic_Latin']['blind_dict4_hit_pct']:.1f}\\%}}",
        f"\\newcommand{{\\ExpFourOneOneHomMs}}{{{r411['homophone_merge_plus_bijective_sa']['MS408_Voynich_22to18_Merged']['blind_dict4_hit_pct']:.2f}\\%}}",
        f"\\newcommand{{\\ExpFourOneTwoFalsified}}{{{r412['n_classical_cipher_families_falsified_with_posctrl']}}}",
        f"\\newcommand{{\\ExpFourOneThreeBestMs}}{{{r413['best_ms408_null_subset']['blind_even_dict4_hit_pct']:.2f}\\%}}",
        f"\\newcommand{{\\ExpFourOneFourMaxMs}}{{{r414['max_ms408_channel_cov_pct']:.2f}\\%}}",
        f"\\newcommand{{\\ExpFourOneFiveBookDist}}{{{r415['Book_Cipher_15c_Wrapped_Latin']['dist_5d_to_MS408']:.3f}}}",
        f"\\newcommand{{\\ExpFourOneSixFwdRat}}{{{r416['MS408_Q20_3Zone_Transition']['fwd_to_bwd_ratio']:.3f}}}",
        f"\\newcommand{{\\ExpFourOneSevenConvTopOne}}{{{r417['blind_even_B_suffix_prediction']['A_to_B_conv_top1_acc_pct']:.2f}\\%}}",
        f"\\newcommand{{\\ExpFourOneSevenGainBpt}}{{{r417['blind_even_B_suffix_prediction']['mean_folio_ce_gain_bpt']:+.4f}}}",
        f"\\newcommand{{\\ExpFourOneEightTopFolio}}{{{r418['top10_rosetta_candidate_folios'][0]['folio']}}}",
        f"\\newcommand{{\\ExpFourOneNineMeanFiveD}}{{{r419['pooled_mean_5dial_overlap']*100:.1f}\\%}}",
        f"\\newcommand{{\\ExpFourTwoZeroFfourNineP}}{{{r420['folios']['f49v']['H1_row_by_row_init_match']['perm_p_5000x']:.4f}}}",
        f"\\newcommand{{\\ExpFourTwoOneLfPct}}{{{r421['pharma_label_inventory']['Lf_in_Q20_pct']:.1f}\\%}}",
        f"\\newcommand{{\\ExpFourTwoOneLfPos}}{{{r421['q20_paragraph_position_of_traced_labels']['Lf_only_mean_para_pos']:.4f}}}",
        f"\\newcommand{{\\ExpFourTwoTwoLeftR}}{{{r422['blind_odd_even_replication']['left_neighbor_5dial_profile']['spearman_r']:+.4f}}}",
        f"\\newcommand{{\\ExpFourTwoThreeTriOr}}{{{r423['contingency_122_Lf_labels_Herbal_x_Q20']['odds_ratio']:.2f}}}",
        f"\\newcommand{{\\ExpFourTwoFourLcHapPct}}{{{r424['codex_wide_hapax_test']['Lc_hapax_pct']:.1f}\\%}}",
        f"\\newcommand{{\\ExpFourTwoFourLcLen}}{{{r424['word_length_test']['Lc_mean_len']:.2f}}}",
        f"\\newcommand{{\\ExpFourTwoFiveRareOr}}{{{r425['freq_controlled_rare_medium_le30_triangle']['odds_ratio']:.2f}}}",
        f"\\newcommand{{\\ExpFourTwoSixRootR}}{{{r426['herbal_visual_coupling']['top_minus_bot_Lf_vs_root_to_canopy_ratio']['spearman_r']:+.4f}}}",
        f"\\newcommand{{\\ExpFourTwoSevenOeR}}{{{r427['blind_odd_even_3x3_replication']['spearman_r']:+.4f}}}",
        f"\\newcommand{{\\ExpFourTwoSevenProcClust}}{{{r427['within_line_transition_vs_1000x_shuffle']['PROC_to_PROC_obs']*100:.1f}\\%}}",
        f"\\newcommand{{\\ExpFourTwoEightFdrHits}}{{{r428['bh_fdr_lt_005_pairs']}}}",
        f"\\newcommand{{\\ExpFourTwoEightOeR}}{{{r428['blind_odd_even_replication']['spearman_r']:+.4f}}}",
        f"\\newcommand{{\\ExpFourTwoNineOeR}}{{{r429['blind_odd_even_4x4_replication']['spearman_r']:+.4f}}}",
        f"\\newcommand{{\\ExpFourTwoNineKwH}}{{{r429['kruskal_wallis_4channel_position']['H']:.2f}}}",
        f"\\newcommand{{\\ExpFourThreeZeroQTwoRat}}{{{r430['same_pharma_folio_on_q20_paras']['ratio_same_over_diff']:.2f}}}",
        f"\\newcommand{{\\ExpFourThreeOneQoLfOr}}{{{r431['qo_line_final_avoidance']['odds_ratio']:.3f}}}",
        f"\\newcommand{{\\ExpFourThreeOneQoSelfOr}}{{{r431['post_qo_8bin_enrichment'][0]['odds_ratio']:.3f}}}",
        f"\\newcommand{{\\ExpFourThreeTwoQTwoBalR}}{{{r432['cross_section_4x4_alignment']['Q20_vs_Balneo']['spearman_r']:+.4f}}}",
        f"\\newcommand{{\\ExpFourThreeThreeBestR}}{{{r433['best_of_24_bijections']['spearman_r']:+.4f}}}",
        f"\\newcommand{{\\ExpFourThreeThreeSovR}}{{{r433['pre_registered_SOV_mapping_score']['spearman_r']:+.4f}}}",
        f"\\newcommand{{\\ExpFourThreeFourMatTtr}}{{{r434['ms408_currierB_4channels']['MAT']['ttr_at_500_mean']:.3f}}}",
        f"\\newcommand{{\\ExpFourThreeFourEdyTtr}}{{{r434['ms408_currierB_4channels']['PROC_EDY']['ttr_at_500_mean']:.3f}}}",
        f"\\newcommand{{\\ExpFourThreeFiveMatJsd}}{{{r435['channels']['MAT']['matched_jsd_400_bits_mean']:.3f}}}",
        f"\\newcommand{{\\ExpFourThreeFiveMatAuroc}}{{{r435['channels']['MAT']['lofo_balneo_vs_q20_auroc']:.4f}}}",
        f"\\newcommand{{\\ExpFourThreeSixQTwoEdyLagTwo}}{{{r436['Q20_S_edy']['lag1_to_4_lift'][1]:.3f}}}",
        f"\\newcommand{{\\ExpFourThreeSixBalEdyCv}}{{{r436['Balneo_S_edy']['gap_cv']:.3f}}}",
        f"\\newcommand{{\\ExpFourThreeSevenOeR}}{{{r437['blind_odd_even_pmi_replication']['spearman_r']:+.4f}}}",
        f"\\newcommand{{\\ExpFourThreeEightCommaOr}}{{{r438['test2_narrow_comma_space_enrichment']['odds_ratio']:.3f}}}",
        f"\\newcommand{{\\ExpFourThreeEightInlinePct}}{{{r438['test1_line_wrap_reset']['inline_edy_to_qo_pct']:.1f}\\%}}",
        f"\\newcommand{{\\ExpFourThreeNineHerbAP}}{{{r439['sections']['Herbal_A']['P_qo']['lag2_perm_p_gt']:.4f}}}",
        f"\\newcommand{{\\ExpFourFourZeroTableOsc}}{{{r440['corpora']['PosCtrl_2Col_Formula_Table']['oscillation_L2_over_L1']:.3f}}}",
        f"\\newcommand{{\\ExpFourFourOneStartEndR}}{{{r441['blind_odd_even_start_vs_end_18feat']['spearman_r']:+.4f}}}",
        f"\\newcommand{{\\ExpFourFourOneWZeroIdf}}{{{r441['zone_openness_and_specificity']['w0_LineStart']['mean_idf_bits']:.2f}}}",
        f"\\newcommand{{\\ExpFourFourTwoTopOne}}{{{r442['models_blind_even']['M3']['top1_acc_pct']:.2f}\\%}}",
        f"\\newcommand{{\\ExpFourFourTwoTopTwo}}{{{r442['models_blind_even']['M3']['top2_acc_pct']:.2f}\\%}}",
        f"\\newcommand{{\\ExpFourFourThreeSolGreenR}}{{{r443['w0_8feat_x_8visual_scan_scribe1_herbalA']['top6_pairs'][0]['spearman_r']:+.4f}}}",
        f"\\newcommand{{\\ExpFourFourFourPZeroHap}}{{{r444['P0_w0_para_start']['global_hapax_pct']:.1f}\\%}}",
        f"\\newcommand{{\\ExpFourFourFourEchoPct}}{{{r444['P0_w0_same_folio_lev1_echo_test']['obs_same_folio_echo_pct']:.1f}\\%}}",
        f"\\newcommand{{\\ExpFourFourFiveAdjPref}}{{{r445['vertical_adjacent_line_w0_priming']['adj_prefix_obs_pct']:.2f}\\%}}",
        f"\\newcommand{{\\ExpFourFourSixCtrlR}}{{{r446['controlled_for_folio_lines_and_illus_area']['partial_r']:+.4f}}}",
        f"\\newcommand{{\\ExpFourFourSixEvenR}}{{{r446['split_half_replication']['even_folios']['spearman_r']:+.4f}}}",
        f"\\newcommand{{\\ExpFourFourSevenCollPct}}{{{r447['hapax_collapse_to_attested_ge2_pct']:.1f}\\%}}",
        f"\\newcommand{{\\ExpFourFourEightDiagPct}}{{{r448['body_line_diagonal_antirepeat']['mean_5prefix_obs_pct']:.2f}\\%}}",
        f"\\newcommand{{\\ExpFourFourEightOffR}}{{{r448['blind_odd_even_vertical_6x6']['off_diagonal_30cells_r']:+.4f}}}",
        f"\\newcommand{{\\ExpFourFourNineMsRat}}{{{r449['streams']['MS408_Herbal_A_Body']['all_char_ratio']:.2f}}}",
        f"\\newcommand{{\\ExpFourFiveZeroBalRat}}{{{r450['by_section']['Balneo_B']['core5_ratio']:.2f}}}",
        f"\\newcommand{{\\ExpFourFiveZeroQTwoRat}}{{{r450['by_section']['Q20_Recipes_B']['core5_ratio']:.2f}}}",
        f"\\newcommand{{\\ExpFourFiveOneGreenD}}{{{r451['all_16d_visual_profile_ranked'][0]['cohens_d_high_vs_zero']:+.2f}}}",
        f"\\newcommand{{\\ExpFourFiveTwoHerbLeftRat}}{{{r452['Herbal_A_S1']['Left_w0_Prefix']['ratio']:.2f}}}",
        f"\\newcommand{{\\ExpFourFiveTwoBalLeftRat}}{{{r452['Balneo_S2']['Left_w0_Prefix']['ratio']:.2f}}}",
        f"\\newcommand{{\\ExpFourFiveThreeBalLagTwo}}{{{r453['Balneo_S2']['lag_2']['ratio']:.2f}}}",
        f"\\newcommand{{\\ExpFourFiveThreeHerbLagThree}}{{{r453['Herbal_A_S1']['lag_3']['ratio']:.2f}}}",
        f"\\newcommand{{\\ExpFourFiveFourQTwoParaRat}}{{{r454['Q20_within_paragraph_body_core5']['ratio']:.2f}}}",
        f"\\newcommand{{\\ExpFourFiveFiveBalOeR}}{{{r455['blind_odd_even_offdiag_20cells']['spearman_r']:+.4f}}}",
        f"\\newcommand{{\\ExpFourFiveSixHerbLagTwoObs}}{{{r456['lag2_vs_markov_lag1_avoid_ctrl']['obs_lag2_pct']:.2f}\\%}}",
        f"\\newcommand{{\\ExpFourFiveSixPairChiSq}}{{{r456['directed_order_time_reversibility_test']['pairwise_asym_chi2']:.2f}}}",
        f"\\newcommand{{\\ExpFourFiveSevenHerbNullP}}{{{r457['Herbal_A_S1']['MI_w0_to_w2plus_prefix_bits']['perm_p_gt']:.4f}}}",
        f"\\newcommand{{\\ExpFourFiveEightBalChiSq}}{{{r458['cross_scribe_directed_flip_test']['Balneo_S2_All']['obs_chi2']:.2f}}}",
        f"\\newcommand{{\\ExpFourFiveNineBalSufRat}}{{{r459['Balneo_S2']['all_5_dials_vertical_lag1']['D5_Suffix']['ratio']:.2f}}}",
        f"\\newcommand{{\\ExpFourFiveNineHerbDeltaH}}{{{r459['Herbal_A_S1']['vertical_first_char_acrostic']['delta_H2_bits']:+.4f}}}",
        f"\\newcommand{{\\ExpFourSixZeroRingTwoP}}{{{r460['f57v_4ring_wheel']['per_ring_first_char_antirepeat'][1]['perm_p_lt']:.4f}}}",
        f"\\newcommand{{\\ExpFourSixOneBalVhFluxR}}{{{r461['Balneo_S2']['vertical_vs_horizontal_alignment']['directed_10flux_spearman_r']:+.4f}}}",
        f"\\newcommand{{\\ExpFourSixTwoSedyRat}}{{{r462['per_suffix_vertical_repeat']['S:edy']['ratio']:.2f}}}",
        f"\\newcommand{{\\ExpFourSixThreeCrossR}}{{{r463['cross_scribe_S1_vs_S2_vertical_alignment']['offdiag_20cell_cond_prob_spearman_r']:+.4f}}}",
        f"\\newcommand{{\\ExpFourSixThreeBalEntryO}}{{{r463['Balneo_S2']['p0_entry_distribution']['P:o']['lift']:.2f}}}",
        f"\\newcommand{{\\ExpFourSixFourUnseenPct}}{{{r464['blind_unseen_3sections_pooled']['loop_3edge_fwd_pct']:.2f}\\%}}",
        f"\\newcommand{{\\ExpFourSixFourAllPct}}{{{r464['all_5_prose_sections_pooled']['loop_3edge_fwd_pct']:.2f}\\%}}",
        f"\\newcommand{{\\ExpFourSixFiveBalOrdR}}{{{r465['Balneo_S2']['folio_order_drift']['spearman_r']:+.3f}}}",
        f"\\newcommand{{\\ExpFourSixSixMFourGates}}{{{r466['mechanisms']['M4_Autonomous_LeftMargin_PrefixDial']['n_gates_passed_of_4']}}}",
        f"\\newcommand{{\\ExpFourSixSevenUnmRat}}{{{r467['Herbal_A_S1']['strictly_unmasked_peeled_w0_same_folio_echo']['ratio']:.2f}}}",
        f"\\newcommand{{\\ExpFourSixEightSlR}}{{{r468['full_4zone_x_6suffix_ranked_top8'][0]['spearman_r']:+.4f}}}",
        f"\\newcommand{{\\ExpFourSixEightCompR}}{{{r468['short_vs_compound_w0_sol']['compound_len_ge5']['spearman_r']:+.4f}}}",
        f"\\newcommand{{\\ExpFourSixNineQTwoWlastHap}}{{{r469['Q20_Recipes_S3']['zone_profiles']['wLast']['global_hapax_pct']:.2f}\\%}}",
        f"\\newcommand{{\\ExpFourSevenZeroHerbUnm}}{{{r470['Herbal_A_S1']['strictly_unmasked_peeled_wLast_same_folio_echo']['ratio']:.2f}}}",
        f"\\newcommand{{\\ExpFourSevenZeroQTwoUnm}}{{{r470['Q20_Recipes_S3']['strictly_unmasked_peeled_wLast_same_folio_echo']['ratio']:.2f}}}",
        f"\\newcommand{{\\ExpFourSevenOneJaccRat}}{{{r471['herbalA_left_w0_vs_right_wLast_peeled_same_folio_cohesion']['ratio']:.2f}}}",
        f"\\newcommand{{\\ExpFourSevenTwoOr}}{{{r472['herbalA_vs_balneo_peeled_stem_OR']:.2f}}}",
        f"\\newcommand{{\\ExpFourSevenThreeDualRed}}{{{r473['compression_summary']['dual_peeled_vocab_reduction_pct']:.2f}\\%}}",
        f"\\newcommand{{\\ExpFourSevenThreeDualV}}{{{r473['streams']['MS408_Full_Dual_Peeled']['vocab_V']}}}",
        f"\\newcommand{{\\ExpFourSevenFourDistP}}{{{r474['representations']['Full_Dual_Peeled']['distant_ge10_folios_mantel']['perm_p_gt']:.4f}}}",
        f"\\newcommand{{\\ExpFourSevenFiveBodyGreenP}}{{{r475['green_foliage_body_only']['p_value']:.4f}}}",
        f"\\newcommand{{\\ExpFourSevenSixAbjadDist}}{{{r476['ranked_closest_benchmarks'][0]['std_5d_dist']:.3f}}}",
        f"\\newcommand{{\\ExpFourSevenSevenPosR}}{{{r477['currier_ab_line_position_invariance']['spearman_r']:+.4f}}}",
        f"\\newcommand{{\\ExpFourSevenSevenJacc}}{{{r477['currier_ab_top100_jaccard']['dual_peeled_stems_jaccard']:.3f}}}",
        f"\\newcommand{{\\ExpFourSevenEightOeR}}{{{r478['blind_odd_even_4x11_cluster_replication']['spearman_r']:+.4f}}}",
        f"\\newcommand{{\\ExpFourSevenNineSpreadRat}}{{{r479['line_position_spread_max_minus_min_class']['ratio_ms408_over_latin']:.2f}}}",
        f"\\newcommand{{\\ExpFourEightZeroAbjZ}}{{{r480['AttackA_MS408_Core_vs_Abjad_Latin']['holdout_z']:+.2f}}}",
        f"\\newcommand{{\\ExpFourEightZeroItZ}}{{{r480['AttackB_MS408_Core_vs_Stemmed_Italian']['holdout_z']:+.2f}}}",
        f"\\newcommand{{\\ExpFourEightOneQTwoGap}}{{{r481['by_section_class2_vs_class3_pos']['Q20_Recipes']['gap_c3_minus_c2']:.3f}}}",
        f"\\newcommand{{\\ExpFourEightTwoReseedZ}}{{{r482['Real_MS408_Core_vs_Abjad_Latin']['Raw_Standardized_PMI']['holdout_z']:+.2f}}}",
        f"\\newcommand{{\\ExpFourEightThreeItNegZ}}{{{r483['corpora']['Abjad_Old_Italian_NegCtrl']['double_centered_zero_diag']['holdout_z']:+.2f}}}",
        f"\\newcommand{{\\ExpFourEightFourCharP}}{{{r484['Real_MS408_Core_vs_Abjad_Latin']['perm_p_char_consistency']:.4f}}}",
        f"\\newcommand{{\\ExpFourEightFourLenR}}{{{r484['Real_MS408_Core_vs_Abjad_Latin']['stem_length_spearman_r']:+.3f}}}",
        f"\\newcommand{{\\ExpFourEightFiveZodOr}}{{{r485['zodiac_lz_core_audit']['pre_vs_post_solstice_peeled_a_vs_e']['odds_ratio']:.2f}}}",
        f"\\newcommand{{\\ExpFourEightFiveZodCov}}{{{r485['zodiac_lz_core_audit']['peeled_prose_coverage_pct']:.2f}\\%}}",
        f"\\newcommand{{\\ExpFourEightSixSylRat}}{{{r486['key_verdict_ratios']['latin_syllabary_alpha95_over_ms408_blocks']:.2f}}}",
        f"\\newcommand{{\\ExpFourEightSixHOneGap}}{{{r486['key_verdict_ratios']['latin_syllabary_H1_minus_ms408_blocks_bits']:.2f}}}",
        f"\\newcommand{{\\ExpFourEightSevenHerbP}}{{{r487['herbalA_physical_area_vs_text']['area_vs_word_count']['p_value']:.4f}}}",
        f"\\newcommand{{\\ExpFourEightSevenZodR}}{{{r487['zodiac_nymphs_vs_ring_words']['Lz_count_vs_ring_words']['spearman_r']:+.3f}}}",
        f"\\newcommand{{\\ExpFourEightEightAeShift}}{{{r488['a_vs_e_minimal_pairs']['line_position_shift']['mean_pos_1_minus_2']:+.4f}}}",
        f"\\newcommand{{\\ExpFourEightEightAeOeR}}{{{r488['a_vs_e_minimal_pairs']['blind_odd_even_ratio_replication']['spearman_r']:+.4f}}}",
        f"\\newcommand{{\\ExpFourEightEightKtP}}{{{r488['k_vs_t_control_minimal_pairs']['line_position_shift']['wilcoxon_p']:.4f}}}",
        f"\\newcommand{{\\ExpFourEightNineBestDist}}{{{r489['ranked_closest_to_ms408_core'][0]['dist_7d']:.3f}}}",
        f"\\newcommand{{\\ExpFourEightNineCodeDist}}{{{r489['ranked_closest_to_ms408_core'][-1]['dist_7d']:.3f}}}",
        f"\\newcommand{{\\ExpFourNineZeroOovR}}{{{r490['blind_odd_to_even_internal_cue_prediction']['line_position_zero_shot_oov_stems']['spearman_r']:+.4f}}}",
        f"\\newcommand{{\\ExpFourNineZeroResBits}}{{{r490['core_stem_bit_budget']['H_core_given_sec_folio_bits']:.3f}}}",
        f"\\newcommand{{\\ExpFourNineOnePosSw}}{{{r491['summary_counts']['n_grammar_pos_switches_fdr005']}}}",
        f"\\newcommand{{\\ExpFourNineOnePureLex}}{{{r491['summary_counts']['n_pure_lexical_contrasts']}}}",
        f"\\newcommand{{\\ExpFourNineTwoSkelV}}{{{r492['vocabulary_compression']['Consonant_Skeleton']['vocab_full']}}}",
        f"\\newcommand{{\\ExpFourNineTwoLfCov}}{{{r492['pharma_lf_to_herbalA_bridge']['skeleton_cov_in_herbalA_pct']:.2f}\\%}}",
        f"\\newcommand{{\\ExpFourNineThreePosRat}}{{{r493['key_ratios']['ms408_over_italian_abjad_pos_std']:.2f}}}",
        f"\\newcommand{{\\ExpFourNineThreeAsymRat}}{{{r493['key_ratios']['ms408_over_italian_abjad_asym_kl']:.2f}}}",
        f"\\newcommand{{\\ExpFourNineFourCoreDag}}{{{r494['by_stream']['MS408_DualPeeled_Core']['blind_forward_dag_pct']:.2f}\\%}}",
        f"\\newcommand{{\\ExpFourNineFourPinyinDag}}{{{r494['by_stream']['Mandarin_Pinyin_Syllables']['blind_forward_dag_pct']:.2f}\\%}}",
        f"\\newcommand{{\\ExpFourNineFiveTopCov}}{{{r495['top30_prose_coverage_pct']:.2f}\\%}}",
        f"\\newcommand{{\\ExpFourNineFivePosR}}{{{r495['blind_odd_even_top30_replication']['line_position_spearman_r']:+.4f}}}",
        f"\\newcommand{{\\ExpFourNineSixMsGates}}{{{r496['mechanisms']['MS408_DualPeeled_Core']['n_gates_passed_of_4']}}}",
        f"\\newcommand{{\\ExpFourNineSixPinyinGates}}{{{r496['mechanisms']['M2_Mandarin_Pinyin_Wrapped']['n_gates_passed_of_4']}}}",
        f"\\newcommand{{\\ExpFourNineSevenShenGates}}{{{r497['four_gate_showdown']['Shennong_Bencao_1Line_Pinyin']['n_gates_passed_of_4']}}}",
        f"\\newcommand{{\\ExpFourNineEightCoreOr}}{{{r498['streams']['MS408_DualPeeled_Core']['long_ge4_vs_len2_fisher']['odds_ratio']:.2f}}}",
        f"\\newcommand{{\\ExpFourNineNineOeR}}{{{r499['blind_odd_even_30x30_pmi']['spearman_r']:+.4f}}}",
        f"\\newcommand{{\\ExpFourNineNineWrapOr}}{{{r499['top12_idiom_line_wrap_avoidance']['inline_over_wrap_OR']:.2f}}}",
        f"\\newcommand{{\\ExpFiveZeroZeroConstraints}}{{{r500['n_mandatory_constraints']}}}",
        f"\\newcommand{{\\ExpFiveZeroZeroFalsified}}{{{r500['n_falsified_families']}}}",
        f"\\newcommand{{\\ExpFiveZeroOneCoreOr}}{{{r501['streams']['MS408_DualPeeled_Core']['both_attested_OR']:.2f}}}",
        f"\\newcommand{{\\ExpFiveZeroOneRawOr}}{{{r501['streams']['MS408_Raw_Words']['both_attested_OR']:.2f}}}",
        f"\\newcommand{{\\ExpFiveZeroTwoAtomicV}}{{{r502['full_corpus_compression']['vocab_atomic_blocks']}}}",
        f"\\newcommand{{\\ExpFiveZeroTwoVNineFive}}{{{r502['matched_20k_unit_typology']['MS408_Atomic_DAG_Blocks']['vocab_95pct_cov']}}}",
        f"\\newcommand{{\\ExpFiveZeroThreeIdfDiff}}{{{r503['folio_specificity_idf']['diff_A_minus_B_bits']:+.3f}}}",
        f"\\newcommand{{\\ExpFiveZeroThreePosA}}{{{r503['blind_line_position_dominance']['BlockA_standalone_r']:+.4f}}}",
        f"\\newcommand{{\\ExpFiveZeroFourLfCov}}{{{r504['three_section_triangle_bridge']['Rightmost_Atomic_BlockB']['lf_in_both_herbalA_and_q20_pct']:.2f}\\%}}",
        f"\\newcommand{{\\ExpFiveZeroFiveVisHits}}{{{r505['trait_scan_30x8_240tests']['n_surviving_bh_fdr_005']}}}",
        f"\\newcommand{{\\ExpFiveZeroSixSelU}}{{{r506['blind_even_selectivity']['normalized_selectivity_U']:.3f}}}",
        f"\\newcommand{{\\ExpFiveZeroSixOeR}}{{{r506['matrix_20x25_replication']['blind_odd_even_r']:+.4f}}}",
        f"\\newcommand{{\\ExpFiveZeroSixAbR}}{{{r506['matrix_20x25_replication']['currier_ab_r']:+.4f}}}",
        f"\\newcommand{{\\ExpFiveZeroSevenResR}}{{{r507['pmi_20x25_blind_odd_even']['residual_whole_block_r']:+.4f}}}",
        f"\\newcommand{{\\ExpFiveZeroSevenBndPct}}{{{r507['pmi_20x25_blind_odd_even']['pct_r2_explained_by_boundary_char_alone']:.1f}\\%}}",
        f"\\newcommand{{\\ExpFiveZeroEightLatPrefR}}{{{r508['systems']['Latin_Real_Prefix_Plus_Stem']['blind_20x25_pmi_r']:+.4f}}}",
        f"\\newcommand{{\\ExpFiveZeroNineCov}}{{{r509['prose_token_coverage_pct']:.2f}\\%}}",
        f"\\newcommand{{\\ExpFiveZeroNineStR}}{{{r509['blind_odd_even_97block_replication']['standalone_share_r']:+.4f}}}",
        f"\\newcommand{{\\ExpFiveOneZeroHerbR}}{{{r510['blind_odd_even_domain_share_replication']['Herbal_A']['spearman_r']:+.4f}}}",
        f"\\newcommand{{\\ExpFiveOneZeroQTwoR}}{{{r510['blind_odd_even_domain_share_replication']['Q20']['spearman_r']:+.4f}}}",
        f"\\newcommand{{\\ExpFiveOneOneShiftR}}{{{r511['blind_odd_even_shift_replication']['spearman_r']:+.4f}}}",
        f"\\newcommand{{\\ExpFiveOneOnePoolP}}{{{r511['pooled_paired_shift_all_15']['wilcoxon_p']:.4f}}}",
        f"\\newcommand{{\\ExpFiveOneTwoHerbPct}}{{{r512['section_3block_rates_pct']['Herbal_A']:.2f}\\%}}",
        f"\\newcommand{{\\ExpFiveOneTwoPosP}}{{{r512['line_position_by_block_count']['mw_p_3block_vs_1block']:.4f}}}",
        f"\\newcommand{{\\ExpFiveOneThreeShift}}{{{r513['pooled_paired_shift_all_14']['mean_shift']:+.4f}}}",
        f"\\newcommand{{\\ExpFiveOneThreeOeR}}{{{r513['blind_odd_even_shift_replication']['spearman_r']:+.4f}}}",
        f"\\newcommand{{\\ExpFiveOneFourCovPct}}{{{r514['universal_vs_specialist_comparison']['universal_mean_folio_cov_pct']:.2f}\\%}}",
        f"\\newcommand{{\\ExpFiveOneFourFanoR}}{{{r514['blind_odd_even_universal22_replication']['fano_burstiness_spearman_r']:+.4f}}}",
        f"\\newcommand{{\\ExpFiveOneFivePosR}}{{{r515['blind_odd_even_pure68_line_pos']['spearman_r']:+.4f}}}",
        f"\\newcommand{{\\ExpFiveOneFivePmiR}}{{{r515['pure68_inline_bigram_syntax']['top25x25_pmi_odd_even_r']:+.4f}}}",
        f"\\newcommand{{\\ExpFiveOneSixZoneMatch}}{{{r516['odd_even_3zone_exact_agreement_pct']:.1f}\\%}}",
        f"\\newcommand{{\\ExpFiveOneSixAdjRat}}{{{r516['within_line_same_root_repeats']['adjacent_ratio_real_over_null']:.3f}}}",
        f"\\newcommand{{\\ExpFiveOneSevenPoolR}}{{{r517['pooled_all_4_label_classes']['prose_pos_vs_label_enrichment_r']:+.4f}}}",
        f"\\newcommand{{\\ExpFiveOneEightMacerDist}}{{{r518['ranked_closest_to_ms408_pure68'][0]['dist_4d']:.3f}}}",
        f"\\newcommand{{\\ExpFiveOneEightApicDist}}{{{r518['ranked_closest_to_ms408_pure68'][1]['dist_4d']:.3f}}}",
        f"\\newcommand{{\\ExpFiveOneNineMacerZ}}{{{r519['AttackA_MS408_vs_Macer_ZeroPos']['blind_even_pmi_z']:+.2f}}}",
        f"\\newcommand{{\\ExpFiveOneNineApicZ}}{{{r519['AttackB_MS408_vs_Apicius_ZeroPos']['blind_even_pmi_z']:+.2f}}}",
        f"\\newcommand{{\\ExpFiveOneNineVitZ}}{{{r519['NegCtrl_MS408_vs_Vitruvius_PosAnchored']['blind_even_pmi_z']:+.2f}}}",
        f"\\newcommand{{\\ExpFiveTwoZeroVNineFiveRat}}{{{r520['six_gate_scorecard'][4]['ratio_latin_over_ms408']:.1f}}}",
        f"\\newcommand{{\\ExpFiveTwoOneBestDist}}{{{r521['ranked_closest_to_ms408'][0]['dist_4d']:.3f}}}",
        f"\\newcommand{{\\ExpFiveTwoOneConsPmi}}{{{r521['systems']['C1_Latin_2Char_Consonant_Abbrev']['top25x25_odd_even_pmi_r']:+.3f}}}",
        f"\\newcommand{{\\ExpFiveTwoTwoMsCross}}{{{r522['MS408_HerbalA_vs_Q20']['mean_cross_cos']:.3f}}}",
        f"\\newcommand{{\\ExpFiveTwoTwoLatCross}}{{{r522['Latin_Uncompressed_Macer_vs_Apicius']['mean_cross_cos']:.3f}}}",
        f"\\newcommand{{\\ExpFiveTwoThreeRoleP}}{{{r523['cross_corpus_role_agreement']['perm_p_1000x']:.4f}}}",
        f"\\newcommand{{\\ExpFiveTwoFourCohP}}{{{r524['blind_even_family_cohesion']['perm_p_1000x']:.4f}}}",
        f"\\newcommand{{\\ExpFiveTwoFiveTplR}}{{{r525['blind_odd_even_top50_template_r']:+.4f}}}",
        f"\\newcommand{{\\ExpFiveTwoFiveFwdRat}}{{{r525['forward_E_to_L_vs_reverse_L_to_E']['ratio_fwd_over_rev']:.2f}}}",
        f"\\newcommand{{\\ExpFiveTwoSixBestDist}}{{{r526['ranked_closest_to_ms408'][0]['dist_3d']:.3f}}}",
        f"\\newcommand{{\\ExpFiveTwoSevenHqJsd}}{{{r527['section_template_specialization']['HerbalA_vs_Q20']['jsd_bits']:.4f}}}",
        f"\\newcommand{{\\ExpFiveTwoSevenPZeroP}}{{{r527['paragraph_header_P0_vs_body']['perm_p_500x']:.4f}}}",
        f"\\newcommand{{\\ExpFiveTwoEightHits}}{{{r528['trait_scan_10x8_80tests']['n_surviving_bh_fdr_005']}}}",
        f"\\newcommand{{\\ExpFiveTwoNineRedPct}}{{{r529['card_vs_continuous_distance_reduction_pct']:.1f}\\%}}",
        f"\\newcommand{{\\ExpFiveThreeZeroQTwoRat}}{{{r530['by_section']['Q20']['same_over_diff_ratio']:.3f}}}",
        f"\\newcommand{{\\ExpFiveThreeOneSubstCos}}{{{r531['context_4gram_1slot_minimal_pairs']['blind_even_subst_mean_cos']:.4f}}}",
        f"\\newcommand{{\\ExpFiveThreeTwoVposR}}{{{r532['blind_odd_even_vertical_root_pos']['spearman_r']:+.4f}}}",
        f"\\newcommand{{\\ExpFiveThreeTwoOcJsd}}{{{r532['pure68_root_jsd_progression']['Opening_vs_Closing']['jsd_bits']:.4f}}}",
        f"\\newcommand{{\\ExpFiveThreeThreeVhR}}{{{r533['correlations_with_q20_vertical_paragraph_pos']['vertical_pos_vs_horizontal_inline_pos']['spearman_r']:+.4f}}}",
        f"\\newcommand{{\\ExpFiveThreeFourTopicN}}{{{r534['classification_counts'].get('TOPIC_OR_DIALECT_CONTRAST', 0)}}}",
        f"\\newcommand{{\\ExpFiveThreeFiveBqR}}{{{r535['cross_section_vertical_root_pos']['Balneo_vs_Q20']['spearman_r']:+.4f}}}",
        f"\\newcommand{{\\ExpFiveThreeFiveHerbP}}{{{r535['by_section']['Herbal_A']['odd_even_vpos_p']:.4f}}}",
        f"\\newcommand{{\\ExpFiveThreeSixNoLZeroR}}{{{r536['balneo_vs_q20_line0_removed_control']['spearman_r']:+.4f}}}",
        f"\\newcommand{{\\ExpFiveThreeSixQoR}}{{{r536['morphological_drivers_of_vertical_pos']['qo_pct']['spearman_r']:+.4f}}}",
        f"\\newcommand{{\\ExpFiveThreeSevenOtherR}}{{{r537['zero_shot_transfers']['Unseen_Other_Prose']['zero_shot_spearman_r']:+.4f}}}",
        f"\\newcommand{{\\ExpFiveThreeEightMacerR}}{{{r538['Authentic_Latin_Macer_76Chapters']['odd_even_vertical_r']:+.4f}}}",
        f"\\newcommand{{\\ExpFiveThreeNineDelta}}{{{r539['section_preview_tests']['ALL_CURRIER_B_PROSE']['pure_roots_delta_vs_same_folio']:+.4f}}}",
        f"\\newcommand{{\\ExpFiveFourZeroNoWZeroR}}{{{r540['word0_removal_vertical_correlation_test']['no_line0_word0_balneo_q20_r']:+.4f}}}",
        f"\\newcommand{{\\ExpFiveFourZeroPfRatio}}{{{r540['line0_words1plus_vs_body_words1plus']['features']['pf_gallows']['ratio_l0_over_body']:.2f}}}",
        f"\\newcommand{{\\ExpFiveFourOneMDrop}}{{{r541['para_final_vs_body_line_final_word']['candidate_endings']['-m']['ratio_pf_over_bf']:.3f}}}",
        f"\\newcommand{{\\ExpFiveFourTwoMhOr}}{{{r542['groups']['CurrierB_Other']['length_matched_mh_all']['mh_or_cont_over_final']:.2f}}}",
        f"\\newcommand{{\\ExpFiveFourThreeEchoP}}{{{r543['own_body_echo_w1plus']['within_folio_perm_p_1000x']:.4f}}}",
        f"\\newcommand{{\\ExpFiveFourFourCohP}}{{{r544['ALL_CurrierB_Other']['frame_top6_key']['cohesion_perm_p_1000x']:.4f}}}",
        f"\\newcommand{{\\ExpFiveFourFiveNonPfDelta}}{{{r545['line0_pf_vs_nonpf_preview']['non_pf_line0']['delta']:+.4f}}}",
        f"\\newcommand{{\\ExpFiveFourSixNextP}}{{{r546['next_line_coupling']['next_w0_prefix_perm_p_500x']:.4f}}}",
        f"\\newcommand{{\\ExpFiveFourSevenOeP}}{{{r547['blind_odd_even_replication']['p_value']:.4f}}}",
        f"\\newcommand{{\\ExpFiveFourEightQoOr}}{{{next(x['fisher_or'] for x in r548['next_line_w0_prefix_profile']['ranked_prefixes'] if x['prefix']=='qo'):.3f}}}",
        f"\\newcommand{{\\ExpFiveFourNineBqCos}}{{{r549['cross_section_pf_lexicon_sharing']['balneo_vs_q20_cosine']:.3f}}}",
        f"\\newcommand{{\\ExpFiveFiveZeroModDelta}}{{{r550['split_half_own_para_vs_same_folio_peer']['modifiers_29']['delta']:+.4f}}}",
        f"\\newcommand{{\\ExpFiveFiveOneFiveEndR}}{{{r551['five_endings_to_next_w0_qo']['blind_odd_even_spearman_r']:+.2f}}}",
        f"\\newcommand{{\\ExpFiveFiveTwoHerbBF}}{{{r552['section_p_vs_f_distribution']['by_section']['Herbal_B']['f_share_pct']:.1f}\\%}}",
        f"\\newcommand{{\\ExpFiveFiveThreeCombRet}}{{{r553['within_folio_top1_retrieval_pct']['combined_all']:.2f}\\%}}",
        f"\\newcommand{{\\ExpFiveFiveFourTplP}}{{{r554['next_line_template_distribution']['length_stratified_perm_p_500x']:.4f}}}",
        f"\\newcommand{{\\ExpFiveFiveFiveSThreeOr}}{{{r555['controlled_contrasts']['same_scribe3_HerbalB_vs_Q20']['fisher_or']:.2f}}}",
        f"\\newcommand{{\\ExpFiveFiveSixAffixRet}}{{{r556['layer_results']['L3_Affixes_only']['top1_all_pct']:.2f}\\%}}",
        f"\\newcommand{{\\ExpFiveFiveSevenAffOeR}}{{{r557['per_affix_dispersion_odd_even']['spearman_r']:+.3f}}}",
        f"\\newcommand{{\\ExpFiveFiveEightHbQbCos}}{{{r558['herbalB_f_stem_similarity']['cos_HerbalB_vs_Q20Balneo']:.3f}}}",
        f"\\newcommand{{\\ExpFiveFiveNineMacerRat}}{{{r559['partA_external_latin_showdown']['Latin_Macer_Floridus_11c']['affix_over_stem_gain_ratio']:.3f}}}",
        f"\\newcommand{{\\ExpFiveSixZeroMatOeR}}{{{r560['matrix_15pair_replications']['blind_odd_even_r']:+.3f}}}",
        f"\\newcommand{{\\ExpFiveSixOneSufDelta}}{{{r561['line0_suffix_to_body_suffix_preview']['l0_all']['delta']:+.4f}}}",
        f"\\newcommand{{\\ExpFiveSixTwoApicR}}{{{r562['partA_verb_vs_noun_tradeoff']['Latin_Apicius_Recipes']['folio_centered_verb_vs_noun_r']:+.3f}}}",
        f"\\newcommand{{\\ExpFiveSixThreePosDelta}}{{{r563['line_position_edy_minus_ey']['mean_delta']:+.4f}}}",
        f"\\newcommand{{\\ExpFiveSixFourRootOeR}}{{{r564['body_pure68_root_contrast']['blind_odd_even_root_lor_r']:+.3f}}}",
        f"\\newcommand{{\\ExpFiveSixFiveApicEvenR}}{{{r565['corpora_blind_even_720perm']['Apicius_Recipes_Target']['blind_even_frozen_r']:+.3f}}}",
        f"\\newcommand{{\\ExpFiveSixSixDisjQoEdy}}{{{r566['disjoint_qo_pct_edy_high']:.2f}\\%}}",
        f"\\newcommand{{\\ExpFiveSixSevenPrevEdyPp}}{{{r567['all_currier_b']['prev_suffix_diff_pp']['edy']['mean_diff_pp']:+.2f}}}",
        f"\\newcommand{{\\ExpFiveSixEightLabEdyOr}}{{{r568['part_b_physical_label_anchor']['edy_collapse_all_labels_vs_prose_or']:.4f}}}",
        f"\\newcommand{{\\ExpFiveSixNineWrapOr}}{{{r569['line_wrap_last_edy_ey_to_next_first_edy_ey']['all']['fisher_or']:.2f}}}",
        f"\\newcommand{{\\ExpFiveSevenZeroShOr}}{{{r570['shared_stem_controlled_y_vs_edy_shift']['fisher_or_y_over_edy_in_labels']:.2f}}}",
        f"\\newcommand{{\\ExpFiveSevenOneQTwoYPos}}{{{r571['part_b_pharma_lf_y_vs_olor_prose_transfer']['q20_line_pos_lf_y_mean']:.3f}}}",
        f"\\newcommand{{\\ExpFiveSevenTwoOosRTwo}}{{{r572['blind_odd_to_even_oos_r2']['folio_plus_line0_plus_vpos']:.4f}}}",
        f"\\newcommand{{\\ExpFiveSevenThreeCbDiff}}{{{r573['part1_same_stem_minimal_pairs_y_vs_olor']['currier_b_all']['mean_diff_y_minus_other']:+.4f}}}",
        f"\\newcommand{{\\ExpFiveSevenFourRingOr}}{{{r574['part3_zodiac_circular_rings']['ring_edy_pre_vs_post_or']:.2f}}}",
        f"\\newcommand{{\\ExpFiveSevenFiveQTwoR}}{{{r575['by_section']['Q20']['r']:+.4f}}}",
        f"\\newcommand{{\\ExpFiveSevenSixPosOeR}}{{{r576['blind_odd_even_replication']['pos_spearman_r']:+.4f}}}",
        f"\\newcommand{{\\ExpFiveSevenSevenZodR}}{{{r577['monotonic_12month_progression']['label_edy_spearman_r']:+.4f}}}",
        f"\\newcommand{{\\ExpFiveSevenEightQTwoVersoR}}{{{r578['section_x_side_2x2']['Q20_Verso']['r']:+.4f}}}",
        f"\\newcommand{{\\ExpFiveSevenNineInCos}}{{{r579['stem_cosine_isolation_test']['in_mean_cos_to_other5']:.4f}}}",
        f"\\newcommand{{\\ExpFiveEightZeroStepRTwo}}{{{r580['part_b_model_showdown_pooled_edy']['M2_Binary_Solstice_Step']['loo_r2']:+.4f}}}",
        f"\\newcommand{{\\ExpFiveEightOneAiinOr}}{{{r581['aiin_vs_daiin_preceded_by_or_ol_ar_al']['fisher_or']:.2f}}}",
        f"\\newcommand{{\\ExpFiveEightTwoQbR}}{{{r582['q20_vs_balneo_verso_12feat_spearman_r']:+.4f}}}",
        f"\\newcommand{{\\ExpFiveEightThreeLofoAcc}}{{{r583['part_a_zodiac_dual_solstice_anchors']['lofo_12folio_combined_dual_anchor']['acc_pct']:.1f}\\%}}",
        f"\\newcommand{{\\ExpFiveEightFourRightCos}}{{{r584['right_context_prefix_comparison']['pair_vs_daiin']['cosine']:.4f}}}",
        f"\\newcommand{{\\ExpFiveEightFiveIntR}}{{{r585['endpoint_removal_controls']['strictly_interior_paragraphs_only']['r']:+.4f}}}",
        f"\\newcommand{{\\ExpFiveEightSixOosP}}{{{r586['oos_dual_anchor_ve_vs_edy_lock']['p']:.3f}}}",
        f"\\newcommand{{\\ExpFiveEightSevenOeR}}{{{r587['blind_odd_even_left_log_or_r']:+.4f}}}",
        f"\\newcommand{{\\ExpFiveEightEightSlopeP}}{{{r588['paired_recto_vs_verso']['edy_slope']['wilcoxon_p']:.4f}}}",
        f"\\newcommand{{\\ExpFiveEightNineOutVeOr}}{{{r589['concentric_layers']['OUTER_NYMPHS']['ve_or']:.1f}}}",
        f"\\newcommand{{\\ExpFiveNineZeroABNoEdyR}}{{{r590['cross_dialect_currier_a_vs_b_no_edy_r']:.3f}}}",
        f"\\newcommand{{\\ExpFiveNineOneVersoQoSlope}}{{{r591['paired_leaf_metrics']['slope_qo']['verso_mean']:.4f}}}",
        f"\\newcommand{{\\ExpFiveNineTwoMsAsym}}{{{r592['comparisons'][0]['asym_left_minus_right_bits']:.4f}}}",
        f"\\newcommand{{\\ExpFiveNineThreeWithinParaQo}}{{{r593['within_paragraph_slope_paired']['currier_a_within_para_qo']['b_mean']:.4f}}}",
        f"\\newcommand{{\\ExpFiveNineFourOeR}}{{{r594['blind_odd_even_replication']['pearson_r']:.4f}}}",
        f"\\newcommand{{\\ExpFiveNineFiveMacerDist}}{{{r595['closest_external_class_ranking'][0]['z_dist_to_ms408']:.3f}}}",
        f"\\newcommand{{\\ExpFiveNineSixABSharedR}}{{{r596['cross_dialect_currier_a_vs_b']['pearson_r']:.4f}}}",
        f"\\newcommand{{\\ExpFiveNineSevenVersoEyBeta}}{{{r597['currier_b_q20_balneo_ey']['ols_verso']['predictors']['rel_page_y']['std_beta']:.4f}}}",
        f"\\newcommand{{\\ExpFiveNineEightCurBMeanAsym}}{{{r598['corpora'][0]['mean_asym_bits']:.4f}}}",
        f"\\newcommand{{\\ExpFiveNineNineShoGalOr}}{{{r599['sho_currier_a_right_profile']['next_prefix_enrichment'][0]['fisher_or']:.2f}}}",
        f"\\newcommand{{\\ExpSixZeroZeroWholeWordAsym}}{{{r600['summary'][4]['mean_asym']:.4f}}}",
        f"\\newcommand{{\\ExpSixZeroOneItMirrorAsym}}{{{r601['corpora'][9]['whole_word_symmetric']['mean_asym']:.4f}}}",
        f"\\newcommand{{\\ExpSixZeroTwoRLOr}}{{{r602['constituent_coupling_R_to_L']['fisher_or']:.2f}}}",
        f"\\newcommand{{\\ExpSixZeroThreeScribeThreeP}}{{{r603['per_scribe_paired_leaves']['Scribe3_Q20_ey']['paired_p']:.4f}}}",
        f"\\newcommand{{\\ExpSixZeroFourMacerZ}}{{{r604['comparisons'][3]['blind_even_z']:+.2f}}}",
        f"\\newcommand{{\\ExpSixZeroFiveQoOr}}{{{r605['full_currier_b']['right_outer_W_plus_2'][-1]['fisher_or']:.3f}}}",
        f"\\newcommand{{\\ExpSixZeroSixEyIntR}}{{{r606['currier_b_q20_balneo_ey']['verso']['interior_Q1_to_Q4_excl_bottom20_r']:+.4f}}}",
        f"\\newcommand{{\\ExpSixZeroSevenFwdEuroZ}}{{{r607['group_mean_blind_even_z']['Forward_European_mean_z']:+.2f}}}",
        f"\\newcommand{{\\ExpSixZeroEightQoProfileR}}{{{r608['blind_odd_vs_even_trigger_profile_replication']['spearman_r']:+.4f}}}",
        f"\\newcommand{{\\ExpSixZeroNineCurAQFiveP}}{{{r609['analyses'][3]['all_paired_leaves']['Q5_bottom20_pct']['wilcoxon_p']:.4f}}}",
        f"\\newcommand{{\\ExpSixOneZeroMsAntiPct}}{{{r610['antisymmetric_variance_pct_of_M']['MS408_Currier_B']:.1f}\\%}}",
        f"\\newcommand{{\\ExpSixOneOneCelsBootZ}}{{{r611['token_matched_200x_bootstrap_vs_ms408']['Latin_Celsus']['ms408_z_vs_corpus']:+.2f}}}",
        f"\\newcommand{{\\ExpSixOneTwoPostMWOneEdyOr}}{{{r612['line_final_m_anatomy']['next_line_W1_after_m'][-1]['fisher_or']:.2f}}}",
        f"\\newcommand{{\\ExpSixOneThreeApicDist}}{{{r613['closest_external_ranking'][0]['dist_to_ms408_2d']:.3f}}}",
        f"\\newcommand{{\\ExpSixOneFourLThreeAntiPct}}{{{r614['collapse_levels']['L3_Collapse_L2_plus_aral_orol']['antisym_var_pct']:.1f}\\%}}",
        f"\\newcommand{{\\ExpSixOneFiveContWOneEdyOr}}{{{r615['within_paragraph_continuing_len8_to_12']['W1_S_edy']['fisher_or']:.2f}}}",
        f"\\newcommand{{\\ExpSixOneSixApicRawThreeD}}{{{r616['top5_closest_to_ms408_3d'][0]['dist_3d_to_ms408']:.3f}}}",
        f"\\newcommand{{\\ExpSixOneSevenBalQTwoSR}}{{{r617['cross_section_matrix_correlations']['Balneo_vs_Q20_S']['pearson_r']:+.4f}}}",
        f"\\newcommand{{\\ExpSixOneEightWTwoQoOr}}{{{r618['spatial_decay_W0_to_W4plus']['W2']['P_qo']['fisher_or']:.2f}}}",
        f"\\newcommand{{\\ExpSixOneNineApicSwapOneD}}{{{r619['all_conditions'][1]['dist_3d_to_ms408']:.3f}}}",
        f"\\newcommand{{\\ExpSixTwoZeroMsPureAntiPct}}{{{r620['corpora'][0]['pure_wordorder_M_obs_minus_M_shuf']['antisym_var_pct']:.1f}\\%}}",
        f"\\newcommand{{\\ExpSixTwoOneRegLagOneZ}}{{{r621['within_paragraph_register_autocorrelation']['lag_1']['perm_z']:+.2f}}}",
        f"\\newcommand{{\\ExpSixTwoTwoMixTwoD}}{{{r622['ranked_closest_to_ms408_3d'][1]['dist_3d_to_ms408']:.3f}}}",
        f"\\newcommand{{\\ExpSixTwoThreeParaVarPct}}{{{r623['full_currier_b']['pct_var_between_paragraphs_in_folio']:.1f}\\%}}",
        f"\\newcommand{{\\ExpSixTwoFourRectoR}}{{{r624['currier_b_all_quintiles']['r']['full_page_spearman_r']:+.4f}}}",
        f"\\newcommand{{\\ExpSixTwoFiveMpureFwdZ}}{{{r625['group_mean_blind_even_z']['M_pure_wordorder']['Forward_European_mean_z']:+.2f}}}",
        f"\\newcommand{{\\ExpSixTwoSixVersoEyR}}{{{r626['classes'][2]['verso']['spearman_r']:+.4f}}}",
        f"\\newcommand{{\\ExpSixTwoSevenDmLZeroR}}{{{r627['all_multi_para_folios']['within_folio_demeaned_l0_reg_vs_body_reg']['spearman_r']:+.4f}}}",
        f"\\newcommand{{\\ExpSixTwoEightLblCommBPct}}{{{r628['diagram_labels_vs_currier_b_prose']['ALL_6_Physical_Labels_Pooled']['commB_share_of_AB_pct']:.1f}\\%}}",
        f"\\newcommand{{\\ExpSixTwoNineVersoEyDq}}{{{r629['verso']['classes_sorted_by_delta'][0]['Q5_minus_Q1_pp']:+.2f}}}",
        f"\\newcommand{{\\ExpSixThreeZeroWOneEndAR}}{{{r630['predictors']['W1_to_end_CommA_rate_vs_body_CommA']['all_spearman_r']:+.4f}}}",
        f"\\newcommand{{\\ExpSixThreeOneLtAlOr}}{{{r631['suffix_enrichment_tests']['Lt_vs_BalneoProse_S_al_only']['fisher_or']:.2f}}}",
        f"\\newcommand{{\\ExpSixThreeTwoSharedEyPp}}{{{r632['verso_Q1_to_Q5']['breakdown']['shared_stem_ey']['Q5_minus_Q1_pp']:+.2f}}}",
        f"\\newcommand{{\\ExpSixThreeThreeCurANullR}}{{{r633['strict_ge3_lines_per_para']['metrics']['A_composite_bench_qo_minus_liqnas']['w1e']['all_spearman_r']:+.4f}}}",
        f"\\newcommand{{\\ExpSixThreeFourSixFourV}}{{{r634['global_contingency']['cramers_v_6x4']:.3f}}}",
        f"\\newcommand{{\\ExpSixThreeFiveXscribeR}}{{{r635['cross_scribe_26stem_verso_ey_replication']['balneo_S2_vs_q20_S3_spearman_r']:+.4f}}}",
        f"\\newcommand{{\\ExpSixThreeSixCurBOeR}}{{{r636['Currier_B_prose']['blind_odd_even_20cell_profile']['spearman_r']:+.4f}}}",
        f"\\newcommand{{\\ExpSixThreeSevenSameFolOr}}{{{r637['key_comparisons']['All_Ls_Stars_vs_SameFolio_Rings']['suffix_or_all_tokens_or']:.2f}}}",
        f"\\newcommand{{\\ExpSixThreeEightRcLR}}{{{r638['streams']['RC_Rings']['month_1to12_vs_L_spearman_r']:+.4f}}}",
        f"\\newcommand{{\\ExpSixThreeNineRightOeR}}{{{r639['Currier_B']['right_neighbors']['blind_odd_even_40cell_dev']['spearman_r']:+.4f}}}",
        f"\\newcommand{{\\ExpSixFourZeroPosSpreadRatio}}{{{r640['summary_ms408_vs_natural_languages']['ms408_over_natlang_pos_spread_ratio']:.2f}}}",
        f"\\newcommand{{\\ExpSixFourOneStemmedLQoOr}}{{{r641['Currier_B']['Stemmed_ge4char']['right_neighbors']['L_vs_R_next_P_qo']['fisher_or']:.2f}}}",
        f"\\newcommand{{\\ExpSixFourTwoOuterLzLOr}}{{{r642['concentric_layer_breakdown']['Lz_OuterHalf']['post_vs_pre_or']:.1f}}}",
        f"\\newcommand{{\\ExpSixFourThreeMirrorDanteD}}{{{r643['ranked_closest_external_to_ms408_3d'][0]['dist_3d_to_ms408']:.3f}}}",
        f"\\newcommand{{\\ExpSixFourFourVaOr}}{{{r644['suffix_migration_on_identical_stems']['B_vs_A_Va_over_Vo_fisher_or']:.2f}}}",
        f"\\newcommand{{\\ExpSixFourFiveSixTenV}}{{{r645['global_6x10_all_labels']['cramers_v']:.3f}}}",
        f"\\newcommand{{\\ExpSixFourSixCosmoChi}}{{{r646['cosmo_plus_fros_4liquid_heterogeneity']['chi2']:.2f}}}",
        f"\\newcommand{{\\ExpSixFourSevenFrosNineP}}{{{r647['global_heterogeneity']['9disc_x_4liquid']['p']:.3f}}}",
        f"\\newcommand{{\\ExpSixFourEightHandTwoROr}}{{{r648['part_A_hand2_single_scribe']['tests']['Q14_All_vs_Balneo_Prose_R_over_L']['or']:.2f}}}",
        f"\\newcommand{{\\ExpSixFourNineLcLofoAuroc}}{{{r649['lofo_container_vs_plant_classifier']['lofo_auroc']:.4f}}}",
        f"\\newcommand{{\\ExpSixFiveZeroLofoAcc}}{{{r650['lofo_unseen_folio_5section_classifier']['top1_acc_pct']:.1f}\\%}}",
        f"\\newcommand{{\\ExpSixFiveOneSecLPct}}{{{r651['L_share_decomposition']['unique_section_given_scribe_pct']:.1f}\\%}}",
        f"\\newcommand{{\\ExpSixFiveTwoLcOOr}}{{{r652['direct_comparisons']['Lc_vs_All_P0_w0']['starts_o']['or']:.1f}}}",
        f"\\newcommand{{\\ExpSixFiveThreeCurBSecPct}}{{{r653['within_currier_b_only']['mean_unique_section_pct']:.1f}\\%}}",
        f"\\newcommand{{\\ExpSixFiveFourLcWlastOr}}{{{r654['line_position_and_boundary']['wlast_LcFrame_vs_Ctrl1']['or']:.2f}}}",
        f"\\newcommand{{\\ExpSixFiveFiveLatDiffPp}}{{{r655['key_ratios']['MS408_5sec_vs_Latin5Authors_Top10_acc_diff_pp']:+.1f}}}",
        f"\\newcommand{{\\ExpSixFiveSixAiinSecPct}}{{{r656['currier_b_subvariant_anova']['aiin_ratio']['unique_section_pct']:.1f}\\%}}",
        f"\\newcommand{{\\ExpSixFiveSevenOkYbareOr}}{{{r657['tests']['ok_ybare_vs_ok_Liquid_Wlast']['or']:.2f}}}",
        f"\\newcommand{{\\ExpSixFiveEightLosoAuroc}}{{{r658['test_A_H2_to_H3_unseen_scribe']['auroc']:.4f}}}",
        f"\\newcommand{{\\ExpSixFiveNineAiinChi}}{{{r659['section_profile']['8section_chi2']:.1f}}}",
        f"\\newcommand{{\\ExpSixSixZeroCombLofo}}{{{r660['loso_and_lofo_benchmark']['Combined_WordWide_Domain']['5sec_lofo_pct']:.1f}\\%}}",
        f"\\newcommand{{\\ExpSixSixOneYbareOr}}{{{r661['prefix_by_prefix_wlast']['pooled_or']:.2f}}}",
        f"\\newcommand{{\\ExpSixSixTwoLrnOr}}{{{r662['pre_y_groups']['complete_lrn']['or']:.2f}}}",
        f"\\newcommand{{\\ExpSixSixThreeHtwoAinOr}}{{{r663['hand2_3section']['B_vs_HB_all']['ain_or']:.2f}}}",
        f"\\newcommand{{\\ExpSixSixFourLofoPct}}{{{r664['training_5sec']['lofo_zcos_pct']:.1f}\\%}}",
        f"\\newcommand{{\\ExpSixSixFiveCramersV}}{{{r665['phonological_complementary_distribution']['cramers_v']:.4f}}}",
        f"\\newcommand{{\\ExpSixSixSixBalneoChi}}{{{r666['folio_audit']['homogeneity_chi2']:.1f}}}",
        f"\\newcommand{{\\ExpSixSixSevenQoOr}}{{{r667['layer3_paragraph_and_headers']['f86v6_vs_Q14HB_w0_qo']['or']:.2f}}}",
        f"\\newcommand{{\\ExpSixSixEightEdyAiinR}}{{{r668['folio_register_correlations']['edy_pct']['all_r']:+.3f}}}",
        f"\\newcommand{{\\ExpSixSixNineWlastRatio}}{{{r669['summary']['wlast_or_ratio_vs_max_ext']:.1f}}}",
        f"\\newcommand{{\\ExpSixSevenZeroSevenDR}}{{{r670['joint_7d_odd_even_centroid_r']:+.3f}}}",
        f"\\newcommand{{\\ExpSixSevenOneCurBCommAR}}{{{r671['subsets']['CurB_Pooled_SecDemeaned']['correlations']['comm_a']['all_r']:+.3f}}}",
        f"\\newcommand{{\\ExpSixSevenTwoLineDmP}}{{{r672['hand2_balneo']['scale1_para_demeaned_line']['edy_p']:.3f}}}",
        f"\\newcommand{{\\ExpSixSevenThreeLongPfOr}}{{{r673['f86v6_length_matched_control']['ALL_LONG']['f86v6_vs_ctrl_or']:.2f}}}",
        f"\\newcommand{{\\ExpSixSevenFourStarsJumpOr}}{{{r674['sections']['S']['pooled_L2plus_vs_L1']['or']:.2f}}}",
        f"\\newcommand{{\\ExpSixSevenFiveLzeroBodyOr}}{{{r675['f86v6_l0_vs_body']['or']:.1f}}}",
        f"\\newcommand{{\\ExpSixSevenSixBalneoAuroc}}{{{r676['zero_circularity_lofo']['auroc']:.4f}}}",
        f"\\newcommand{{\\ExpSixSevenSevenLineOneOOr}}{{{r677['line1_replacement_onsets']['by_onset']['o']['l1_vs_l2p_or']:.2f}}}",
        f"\\newcommand{{\\ExpSixSevenEightOnlyTwoAuroc}}{{{r678['ablation_lofo']['Only_2_edy_ar']['auroc']:.4f}}}",
        f"\\newcommand{{\\ExpSixSevenNineRank}}{{{r679['f86v6_rank']}}}",
        f"\\newcommand{{\\ExpSixEightZeroCurBLineOneOOr}}{{{r680['w0_o_surge']['Dial_B']['or']:.2f}}}",
        f"\\newcommand{{\\ExpSixEightOneNonPfOOr}}{{{r681['results']['Currier_B']['o_after_nonpf']['vs_l2_or']:.2f}}}",
        f"\\newcommand{{\\ExpSixEightTwoLOneRatio}}{{{r682['summary']['L1_ratio_vs_max_ext']:.1f}}}",
        f"\\newcommand{{\\ExpSixEightThreeAdjLenR}}{{{r683['corpora'][0]['adj_len_r']:+.4f}}}",
        f"\\newcommand{{\\ExpSixEightFourMergePct}}{{{r684['corpora'][0]['merge_curve']['K1000']['merge_rate_pct']:.2f}\\%}}",
        f"\\newcommand{{\\ExpSixEightFiveBonfHits}}{{{r685['n_surviving_bonferroni_0042']}}}",
        f"\\newcommand{{\\ExpSixEightSixLagOneZ}}{{{r686['lag_decay']['lag_1']['perm_z']:+.2f}}}",
        f"\\newcommand{{\\ExpSixEightSevenExtPosN}}{{{r687['summary']['n_external_with_pos_adj_len_r_ge_005']}}}",
        f"\\newcommand{{\\ExpSixEightEightBpeThreeFiveH}}{{{r688['regime_B_bpe_curves']['Voynich_MS408'][4]['h2_bits']:.3f}}}",
        f"\\newcommand{{\\ExpSixEightNineSeamZ}}{{{r689['summary']['seam_perm_z']:+.2f}}}",
        f"\\newcommand{{\\ExpSixNineZeroAbjadDist}}{{{r690['summary']['closest_external_to_bpe35_dist']:.3f}}}",
        f"\\newcommand{{\\ExpSixNineOneToyZ}}{{{r691['summary']['toy_seam_lag1_perm_z']:+.2f}}}",
        f"\\newcommand{{\\ExpSixNineTwoBpeAbjR}}{{{r692['summary']['ms408_bpe35_vs_abjad_r']:+.3f}}}",
        f"\\newcommand{{\\ExpSixNineThreeCommaOr}}{{{r693['narrow_comma_gap_test']['fisher_or']:.2f}}}",
        f"\\newcommand{{\\ExpSixNineFourSeamZ}}{{{r694['summary']['new_gate20_seam_z']:+.1f}}}",
        f"\\newcommand{{\\ExpSixNineFiveFusedZ}}{{{r695['summary']['fused_lag1_z']:+.2f}}}",
        f"\\newcommand{{\\ExpSixNineSixDualH}}{{{r696['summary']['fused_bpe35_h2']:.3f}}}",
        f"\\newcommand{{\\ExpSixNineSevenSeamR}}{{{r697['cross_scribe_char_seam_replication']['Hand_1_vs_Hand_2']['spearman_r']:+.4f}}}",
        f"\\newcommand{{\\ExpSixNineEightHapaxZ}}{{{r698['summary']['hapax_eq1_seam_z']:+.2f}}}",
        f"\\newcommand{{\\ExpSixNineNineItOr}}{{{r699['summary']['attested_it2a_or']:.2f}}}",
        f"\\newcommand{{\\ExpSevenZeroZeroMsGates}}{{{r700['summary']['ms408_dual_gates_of_6']}}}",
        f"\\newcommand{{\\ExpSevenZeroOneHTwoThreeR}}{{{r701['summary']['h2_vs_h3_pmi_r']:+.4f}}}",
        f"\\newcommand{{\\ExpSevenZeroTwoSelV}}{{{r702['summary']['sel_zl_vocab_V']}}}",
        f"\\newcommand{{\\ExpSevenZeroThreeAntiPct}}{{{r703['partB_inverse_stem_showdown']['profiles_5d'][0]['top50_antisym_pct']:.1f}\\%}}",
        f"\\newcommand{{\\ExpSevenZeroFourLatRat}}{{{r704['summary']['ratio_latin_over_ms408_stem_excess']:.1f}}}",
        f"\\newcommand{{\\ExpSevenZeroFiveDeltaR}}{{{r705['summary']['delta_pmi_odd_even_r']:+.4f}}}",
        f"\\newcommand{{\\ExpSevenZeroSixStemSh}}{{{r706['summary']['ms408_stem_share_pct']:.1f}\\%}}",
        f"\\newcommand{{\\ExpSevenZeroSevenIntSt}}{{{r707['summary']['ms408_stem_interior_bits']:+.3f}}}",
        f"\\newcommand{{\\ExpSevenZeroEightShR}}{{{r708['summary']['delta_full_vs_shared_r']:+.4f}}}",
        f"\\newcommand{{\\ExpSevenZeroNineRankOneD}}{{{r709['summary']['rank1_d4d']:.3f}}}",
        f"\\newcommand{{\\ExpSevenOneZeroTopFiftyB}}{{{r710['summary']['all_top50_sym_bits']:+.4f}}}",
        f"\\newcommand{{\\ExpSevenOneOneWZeroR}}{{{r711['summary']['w0_oe_r']:+.4f}}}",
        f"\\newcommand{{\\ExpSevenOneTwoTopicG}}{{{r712['summary']['mech3_topicbag_stateful_gates_of_6']}}}",
        f"\\newcommand{{\\ExpSevenOneThreeWZeroR}}{{{r713['summary']['mean_cross_sec_w0_r']:+.4f}}}",
        f"\\newcommand{{\\ExpSevenOneFourLineZ}}{{{r714['summary']['ms408_perm_z']:+.2f}}}",
        f"\\newcommand{{\\ExpSevenOneFiveLatD}}{{{r715['summary']['latin_5works_d4d']:.3f}}}",
        f"\\newcommand{{\\ExpSevenOneSixCurBZ}}{{{r716['summary']['curB_within_para_z']:+.2f}}}",
        f"\\newcommand{{\\ExpSevenOneSevenLatD}}{{{r717['summary']['latin_5works_d4d']:.3f}}}",
        f"\\newcommand{{\\ExpSevenOneEightTriOr}}{{{r718['summary']['pharma_triangle_or']:.2f}}}",
        f"\\newcommand{{\\ExpSevenOneNineOeR}}{{{r719['summary']['oe_sameline_r']:+.4f}}}",
        f"\\newcommand{{\\ExpSevenTwoZeroHaFol}}{{{r720['bridge_mean_herbalA_folios']:.2f}}}",
        f"\\newcommand{{\\ExpSevenTwoOneHoaxMax}}{{{max(r721['summary']['hoax3_pair_gates_of_7'], r721['summary']['hoax4_regime_pair_max_gates_of_7'])}}}",
        f"\\newcommand{{\\ExpSevenTwoTwoWlastOr}}{{{r722['summary']['all_wlast_or']:.2f}}}",
        f"\\newcommand{{\\ExpSevenTwoThreeDistZ}}{{{r723['summary']['distant_within_para_z']:+.2f}}}",
        f"\\newcommand{{\\ExpSevenTwoFourDfOneLift}}{{{r724['summary']['ms408_df1_lift']:.2f}}}",
        f"\\newcommand{{\\ExpSevenTwoFiveLagTwoZ}}{{{r725['summary']['curB_lag2plus_z']:+.2f}}}",
        f"\\newcommand{{\\ExpSevenTwoSixMhOr}}{{{r726['summary']['mh_wlast_or']:.2f}}}",
        f"\\newcommand{{\\ExpSevenTwoSevenHoaxEight}}{{{r727['summary']['hoax5_selfecho_gates_of_8']}}}",
        f"\\newcommand{{\\ExpSevenTwoEightNSig}}{{{r728['summary']['n_classes_sig_wlast_of_6']}}}",
        f"\\newcommand{{\\ExpSevenTwoNineCurBRet}}{{{r729['summary']['curB_adj_line_retention_close_pct']:.1f}\\%}}",
        f"\\newcommand{{\\ExpSevenThreeZeroCombLogP}}{{{r730['summary']['combined_neg_log10_p']:.2f}}}",
        f"\\newcommand{{\\ExpSevenThreeOneMhZeroM}}{{{r731['summary']['mh_zero_m_or']:.2f}}}",
        f"\\newcommand{{\\ExpSevenThreeTwoRepHL}}{{{r732['summary']['curB_halflife_rep_lines']:.2f}}}",
        f"\\newcommand{{\\ExpSevenThreeThreeCosmoAuc}}{{{r733['summary']['t2_cosmo_labels_vs_prose_auroc']:.4f}}}",
        f"\\newcommand{{\\ExpSevenThreeFourNSig}}{{{r734['summary']['n_sections_sig_of_5']}}}",
        f"\\newcommand{{\\ExpSevenThreeFiveRepZ}}{{{r735['summary']['ms408_d1_rep_z']:+.1f}}}",
        f"\\newcommand{{\\ExpSevenThreeSixHoaxSix}}{{{r736['summary']['hoax6_aware_of_10']}}}",
        f"\\newcommand{{\\ExpSevenThreeSevenMhFive}}{{{r737['summary']['mh_wlast_5p']:.2f}}}",
        f"\\newcommand{{\\ExpSevenThreeEightDiffAf}}{{{r738['summary']['curB_diff_affix_pct']:.1f}\\%}}",
        f"\\newcommand{{\\ExpSevenThreeNineAxOneR}}{{{r739['summary']['axis1_oe_r']:+.3f}}}",
        f"\\newcommand{{\\ExpSevenFourZeroNoTopZ}}{{{r740['summary']['curB_notop20_z']:+.2f}}}",
        f"\\newcommand{{\\ExpSevenFourOneCodexR}}{{{r741['summary']['codex_axis1_r']:+.3f}}}",
        f"\\newcommand{{\\ExpSevenFourTwoOeR}}{{{r742['summary']['curB_oe_skew_r']:+.3f}}}",
        f"\\newcommand{{\\ExpSevenFourThreeConjP}}{{{r743['summary']['conj_2d_p']:.3f}}}",
        f"\\newcommand{{\\ExpSevenFourFourOrOne}}{{{r744['summary']['or_ge1']:.2f}}}",
        f"\\newcommand{{\\ExpSevenFourFiveNFdr}}{{{r745['summary']['n_fdr_partial']}}}",
        f"\\newcommand{{\\ExpSevenFourSixFaceP}}{{{r746['summary']['facing_vs_distant_p']:.3f}}}",
        f"\\newcommand{{\\ExpSevenFourSevenWZeroFdr}}{{{r747['summary']['w0_n_fdr_partial']}}}",
        f"\\newcommand{{\\ExpSevenFourEightFamA}}{{{r748['summary']['family_A_structured_code_walls']}}}",
        f"\\newcommand{{\\ExpSevenFourNineHaP}}{{{r749['summary']['herbalA_rv_p']:.4f}}}",
        f"\\newcommand{{\\ExpSevenFiveZeroNpOr}}{{{r750['summary']['non_pharma_wlast_or']:.2f}}}",
        f"\\newcommand{{\\ExpSevenFiveOneUOneR}}{{{r751['summary']['u1_zodiac_r2']:.3f}}}",
        f"\\newcommand{{\\ExpSevenFiveTwoRvLP}}{{{r752['summary']['axis2_l_p']:.4f}}}",
        f"\\newcommand{{\\ExpSevenFiveThreeLfP}}{{{r753['summary']['p_lf_gt_ctrl']:.4f}}}",
        f"\\newcommand{{\\ExpSevenFiveFourSolR}}{{{r754['summary']['solar_decl_r']:+.3f}}}",
        f"\\newcommand{{\\ExpSevenFiveFiveJkN}}{{{r755['summary']['jk_n_sig_of_12']}}}",
        f"\\newcommand{{\\ExpSevenFiveSixRvP}}{{{r756['summary']['rv_p']:.4f}}}",
        f"\\newcommand{{\\ExpSevenFiveSevenPartP}}{{{r757['summary']['partial_decl_given_lin_p']:.4f}}}",
        f"\\newcommand{{\\ExpSevenFiveEightBaseOr}}{{{r758['summary']['within_base_season_or']:.2f}}}",
        f"\\newcommand{{\\ExpSevenFiveNineExclRatio}}{{{r759['by_hub_class']['HerbalA_Exclusive']['ratio']:.2f}}}",
        f"\\newcommand{{\\ExpSevenSixZeroZodProseR}}{{{r760['summary']['t1_zod_prose_r']:+.3f}}}",
        f"\\newcommand{{\\ExpSevenSixOneOrthoP}}{{{r761['summary']['ortho_distant_p']:.3f}}}",
        f"\\newcommand{{\\ExpSevenSixTwoOuterR}}{{{r762['summary']['outer_r']:+.3f}}}",
        f"\\newcommand{{\\ExpSevenSixThreeNFdr}}{{{r763['summary']['n_fdr_survivors_of_24']}}}",
        f"\\newcommand{{\\ExpSevenSixFourZeroEdyR}}{{{r764['summary']['zero_edy_r']:+.3f}}}",
        f"\\newcommand{{\\ExpSevenSixFiveOrthoP}}{{{r765['summary']['nontop100_orthodist_p']:.3f}}}",
        f"\\newcommand{{\\ExpSevenSixSixTopR}}{{{r766['summary']['top_model_r']:+.3f}}}",
        f"\\newcommand{{\\ExpSevenSixSevenDeclHebP}}{{{r767['summary']['decl_given_hebrew_p']:.4f}}}",
        f"\\newcommand{{\\ExpSevenSixEightYbareQ}}{{{next(m['q_fdr'] for m in r768['metrics'] if m['metric'] == 'ends_y_bare_pct'):.4f}}}",
        f"\\newcommand{{\\ExpSevenSixNineMsLofo}}{{{r769['summary']['ms408_s3_lofo_pct']:.1f}\\%}}",
        f"\\newcommand{{\\ExpSevenSevenZeroAbjLofo}}{{{r770['summary']['abjad_r1_lofo']:.1f}\\%}}",
        f"\\newcommand{{\\ExpSevenSevenOneMTwoR}}{{{r771['summary']['m2_lomo_r2']:.3f}}}",
        f"\\newcommand{{\\ExpSevenSevenTwoFolZ}}{{{r772['summary']['ms408_fol_z']:+.2f}}}",
        f"\\newcommand{{\\ExpSevenSevenThreeHOneZ}}{{{r773['summary']['hand1_z']:+.2f}}}",
        f"\\newcommand{{\\ExpSevenSevenFourPfP}}{{{r774['summary']['ms408_pf_p']:.4f}}}",
        f"\\newcommand{{\\ExpSevenSevenFiveCosP}}{{{r775['summary']['ms408_cos_p']:.4f}}}",
        f"\\newcommand{{\\ExpSevenSevenSixInsR}}{{{r776['summary']['h1_vs_h3_ins_r']:+.3f}}}",
        f"\\newcommand{{\\ExpSevenSevenSevenRTwoTop}}{{{r777['summary']['ms408_r2_top1']:.2f}\\%}}",
        f"\\newcommand{{\\ExpSevenSevenEightDemB}}{{{r778['summary']['ms408_dem_int_bits']:+.3f}}}",
        f"\\newcommand{{\\ExpSevenSevenNineDagZ}}{{{r779['ALL_INS_SUB']['randpos_samechar_dag_z']:+.2f}}}",
        f"\\newcommand{{\\ExpSevenEightZeroLblZ}}{{{r780['label_to_label_coocc']['z_score']:+.2f}}}",
        f"\\newcommand{{\\ExpSevenEightOneHoaxPass}}{{{r781['hoax8_pass_count']}}}",
        f"\\newcommand{{\\ExpSevenEightTwoAlphaStar}}{{{r782['best_alpha']:.2f}}}",
        f"\\newcommand{{\\ExpSevenEightThreeLcP}}{{{r783['length_matched_s3_test']['prose_len_matched_p']:.4f}}}",
        f"\\newcommand{{\\ExpSevenEightFourHoaxTen}}{{{r784['hoax8_pass_of_10']}}}",
        f"\\newcommand{{\\ExpSevenEightFiveChildPar}}{{{r785['ms408']['mean_children_per_parent']:.2f}}}",
        f"\\newcommand{{\\ExpSevenEightSixBalCos}}{{{r786['by_section']['Balneo']['r2_cos_gain_pct']:+.1f}\\%}}",
        f"\\newcommand{{\\ExpSevenEightSevenHoaxNine}}{{{r787['hoax9_pass_of_10']}}}",
        f"\\newcommand{{\\ExpSevenEightEightHapZ}}{{{r788['ms408']['same_folio_lev1_z']:+.2f}}}",
        f"\\newcommand{{\\ExpSevenEightNineCurBPf}}{{{r789['short_scale_80tok']['stars_balneo_chunked']['w3_parent_first_delta_pp']:+.2f}}}",
        f"\\newcommand{{\\ExpSevenNineZeroHoaxTen}}{{{r790['hoax10_pass_of_10']}}}",
        f"\\newcommand{{\\ExpSevenNineOneHaOr}}{{{r791['CurA_HerbalA']['s2_vs_parent_line0_or']:.2f}}}",
        f"\\newcommand{{\\ExpSevenNineTwoCliff}}{{{r792['ms408']['l1_to_l2_wf_ratio']:.2f}}}",
        f"\\newcommand{{\\ExpSevenNineThreeHoaxEleven}}{{{r793['hoax11_pass_of_10']}}}",
        f"\\newcommand{{\\ExpSevenNineFourSigZ}}{{{r794['within_section_top3_sig_match']['z_score']:+.2f}}}",
        f"\\newcommand{{\\ExpSevenNineFiveSThreeRv}}{{{r795['cross_folio_s3']['same_leaf_rv']}}}",
        f"\\newcommand{{\\ExpSevenNineSixFdr}}{{{r796['top15_x_16d_scan']['n_fdr_005']}}}",
        f"\\newcommand{{\\ExpSevenNineSevenPeak}}{{{r797['circular_phase']['D1_Va_vs_Ve']['peak_ecl_deg']:.1f}}}",
        f"\\newcommand{{\\ExpSevenNineEightStarsF}}{{{r798['paragraph_anova']['va_F']:.2f}}}",
        f"\\newcommand{{\\ExpSevenNineNineVolv}}{{{r799['I1_Volvelle_3Ring']['pass_of_6']}}}",
        f"\\newcommand{{\\ExpEightZeroZeroRFourR}}{{{r800['alphabet_correlations']['r4_vs_exp776_ins_r']:+.3f}}}",
        f"\\newcommand{{\\ExpEightZeroOneAshD}}{{{r801['stars_25_folios']['bimodality']['ashman_d']:.2f}}}",
        f"\\newcommand{{\\ExpEightZeroTwoPeak}}{{{r802['peaks_and_ci95']['Joint_Solstice']['peak_deg']:.1f}}}",
        f"\\newcommand{{\\ExpEightZeroThreeHighN}}{{{r803['cluster_split']['n_high_s_sol']}}}",
        f"\\newcommand{{\\ExpEightZeroFourDPass}}{{{r804['summary']['n_d1_sig_of_5']}}}",
        f"\\newcommand{{\\ExpEightZeroFiveWordZ}}{{{r805['results']['Prose_All']['vs_freq_word_z']:+.2f}}}",
        f"\\newcommand{{\\ExpEightZeroSixWordOr}}{{{r806['f57v_bridge_test']['word_or']:.2f}}}",
        f"\\newcommand{{\\ExpEightZeroSevenCmhPass}}{{{r807['summary']['n_pass_cmh_of_5']}}}",
        f"\\newcommand{{\\ExpEightZeroEightVolvCov}}{{{r808['part_b_morpheme_volvelle']['results']['BlindEven_Prose']['volvelle_word_cov_pct']:.1f}\\%}}",
        f"\\newcommand{{\\ExpEightZeroNineROneOr}}{{{r809['ring_breakdown']['R1_Outer_54']['word_or']:.2f}}}",
        f"\\newcommand{{\\ExpEightOneZeroCrossR}}{{{r810['cross_contrast_correlations']['H1_vs_H3_f58']['r']:+.3f}}}",
        f"\\newcommand{{\\ExpEightOneOneMsCov}}{{{r811['summary']['ms408_k108_cov_pct']:.1f}\\%}}",
        f"\\newcommand{{\\ExpEightOneTwoVaPct}}{{{r812['shared_tokens_va_purity']['va_pct']:.1f}\\%}}",
        f"\\newcommand{{\\ExpEightOneThreeChiSq}}{{{r813['ot_vs_ok_dissociation']['prose_chi2']:.1f}}}",
        f"\\newcommand{{\\ExpEightOneFourOovRec}}{{{r814['ms408_curB_vs_abjad_celsus_oov']['ms408_oov_recall_pct']:.1f}\\%}}",
        f"\\newcommand{{\\ExpEightOneFiveCmhOr}}{{{r815['same_stem_control']['cmh_or']:.2f}}}",
        f"\\newcommand{{\\ExpEightOneSixOtSolR}}{{{r816['zodiac_12m_by_prefix']['ot']['va_vs_decl_r']:+.3f}}}",
        f"\\newcommand{{\\ExpEightOneSevenOovW}}{{{r817['summary']['ms408_wins_oov_of_6']}}}",
        f"\\newcommand{{\\ExpEightOneEightOkPass}}{{{r818['summary']['n_pass_cmh_of_5']}}}",
        f"\\newcommand{{\\ExpEightOneNineFfiveCov}}{{{r819['zero_shot_diagram_coverage']['f57v_Ring1_54']['cov_pct']:.1f}\\%}}",
        f"\\newcommand{{\\ExpEightTwoZeroMOnePass}}{{{r820['scorecard_7_pillars']['M1_15c_108Entry_Morpheme_Volvelle_2Dial']['pass_of_7']}}}",
        f"\\newcommand{{\\ExpEightTwoOneLevOneCov}}{{{r821['even_prose']['total_cov_within_lev1_pct']:.1f}\\%}}",
        f"\\newcommand{{\\ExpEightTwoTwoBotR}}{{{r822['medieval_taxonomy_models']['T1_Medieval_Botanical_Compounding']['joint_2d_r']:+.3f}}}",
        f"\\newcommand{{\\ExpEightTwoThreeVFivePass}}{{{r823['archetype_scorecard_7_constraints']['V5_Hybrid_Llullian_Computus_Medical_Volvelle']['pass_of_7']}}}",
        f"\\newcommand{{\\ExpEightTwoFourLineZeroOr}}{{{r824['line0_vs_body_pf_edit']['or']:.2f}}}",
        f"\\newcommand{{\\ExpEightTwoFivePhDTwo}}{{{r825['within_scribe_folio_contrasts']['H1_Pharma_vs_HerbalA']['d2_a_mean']:.1f}\\%}}",
        f"\\newcommand{{\\ExpEightTwoSixSimPass}}{{{r826['v5_pass_of_8']}}}",
        f"\\newcommand{{\\ExpEightTwoSevenCumCov}}{{{r827['even_prose_lev2_residual']['cumulative_cov_with_2part_pct']:.2f}\\%}}",
        f"\\newcommand{{\\ExpEightTwoEightStemR}}{{{r828['blind_odd_even_replication']['d1_r']:+.4f}}}",
        f"\\newcommand{{\\ExpEightTwoNineAlmHit}}{{{r829['monte_carlo_canon_match']['obs_within_pm1_pct']:.1f}\\%}}",
        f"\\newcommand{{\\ExpEightThreeZeroCov}}{{{r830['final_residual']['cumulative_cov_pct']:.2f}\\%}}",
        f"\\newcommand{{\\ExpEightThreeOneRosD}}{{{r831['groups']['Rosettes_fRos']['d1_va_pct']:.1f}\\%}}",
        f"\\newcommand{{\\ExpEightThreeTwoHyb}}{{{r832['traditions_scorecard']['M6_Hybrid_Vademecum_x_Llullian_Volvelle']['pass_of_8']}}}",
        f"\\newcommand{{\\ExpEightThreeThreeReach}}{{{r833['cumulative_1wheel_reach_pct']:.2f}\\%}}",
        f"\\newcommand{{\\ExpEightThreeFourOr}}{{{r834['pooled']['or']:.2f}}}",
        f"\\newcommand{{\\ExpEightThreeFiveWork}}{{{r835['production_modes_scorecard']['P1_1Sheet_Hybrid_Vademecum_108Volvelle']['pass_of_6']}}}",
        f"\\newcommand{{\\ExpEightThreeSixSufR}}{{{r836['suffix_conversion_lockstep']['spearman_r']:+.4f}}}",
        f"\\newcommand{{\\ExpEightThreeSevenLs}}{{{r837['subtype_loci_counts']['L:Ls']}}}",
        f"\\newcommand{{\\ExpEightThreeEightKnee}}{{{r838['pareto_knee_K']}}}",
        f"\\newcommand{{\\ExpEightThreeNineHarmP}}{{{r839['clockwise_12sector_harmonic']['perm_p']:.4f}}}",
        f"\\newcommand{{\\ExpEightFourZeroLoso}}{{{r840['summary']['mean_loso_with_2part_pct']:.2f}\\%}}",
        f"\\newcommand{{\\ExpEightFourOnePillars}}{{{r841['n_pillars_verified']}}}",
        f"\\newcommand{{\\ExpEightFourTwoOverlap}}{{{r842['rings']['R1']['h2_cap_h3']}}}",
        f"\\newcommand{{\\ExpEightFourThreeLblD}}{{{r843['summary']['labels_d1_pct']:.1f}\\%}}",
        f"\\newcommand{{\\ExpEightFourFourGap}}{{{r844['key_contrasts']['ring2_top72_mass_advantage_pp']:.2f}pp}}",
        f"\\newcommand{{\\ExpEightFourFiveCoreD}}{{{r845['folio_preservation']['d1_r']:+.4f}}}",
        f"\\newcommand{{\\ExpEightFourSixCmhOr}}{{{r846['meta_cmh']['cmh_or']:.2f}}}",
        f"\\newcommand{{\\ExpEightFourSevenVFiveD}}{{{r847['winner_d7d']:.3f}}}",
        f"\\newcommand{{\\ExpEightFourEightHubR}}{{{r848['cross_scribe_replication']['H2_vs_H3']['r']:+.4f}}}",
        f"\\newcommand{{\\ExpEightFourNineAllOr}}{{{r849['all_physical_labels_vs_prose_d1']['or']:.2f}}}",
        f"\\newcommand{{\\ExpEightFiveZeroPillars}}{{{r850['n_pillars_verified']}}}",
        f"\\newcommand{{\\ExpEightFiveOneRThreeR}}{{{r851['rings']['R3']['odd_even_r']:+.4f}}}",
        f"\\newcommand{{\\ExpEightFiveTwoDTwoRatio}}{{{r852['d2_trajectory']['sec_vs_within_q_ratio']:.2f}x}}",
        f"\\newcommand{{\\ExpEightFiveThreeSlots}}{{{r853['physical_device']['total_engraved_slots']}}}",
        f"\\newcommand{{\\ExpEightFiveFourSeamZ}}{{{r854['seam_r3_to_r1_z']:+.1f}}}",
        f"\\newcommand{{\\ExpEightFiveFiveQuadV}}{{{r855['section_x_4quadrant_chi2']['cramers_v']:.3f}}}",
        f"\\newcommand{{\\ExpEightFiveSixKStar}}{{{r856['k_star_clean_80pct_p1e4']}}}",
        f"\\newcommand{{\\ExpEightFiveSevenRvD}}{{{r857['within_same_section']['d1']['same_leaf_r']:+.3f}}}",
        f"\\newcommand{{\\ExpEightFiveEightSeamR}}{{{r858['cross_scribe_pmi']['H2_vs_H3']['spearman_r']:+.4f}}}",
        f"\\newcommand{{\\ExpEightFiveNineParse}}{{{r859['summary']['mean_zeroshot_with_2part_pct']:.2f}\\%}}",
        f"\\newcommand{{\\ExpEightSixZeroPass}}{{{r860['v5_plus_seam_pass_of_5']}}}",
        f"\\newcommand{{\\ExpEightSixOneFdr}}{{{r861['n_bh_fdr_survivors']}}}",
        f"\\newcommand{{\\ExpEightSixTwoTot}}{{{r862['grand_totals']['n_total_primary_tests']}}}",
        f"\\newcommand{{\\ExpEightSixThreeMdl}}{{{r863['models']['M1_108Volvelle_Concentric']['net_mdl_saved_vs_m0']:,.1f}}}",
        f"\\newcommand{{\\ExpEightSixFourCircZ}}{{{r864['groups']['00_ALL_Circular_Rings']['within_ring_seam_z']:+.2f}}}",
        f"\\newcommand{{\\ExpEightSixFiveFsgCov}}{{{r865['transcribers']['FG2a_FSG']['blind_even_lev1_pct']:.2f}\\%}}",
        f"\\newcommand{{\\ExpEightSixSixFsgKnee}}{{{r866['pareto_knees']['FG2a_FSG']}}}",
        f"\\newcommand{{\\ExpEightSixSevenFsgR}}{{{r867['fg2a_fsg_non_eva']['folio_d1_vs_zl_r']:+.4f}}}",
        f"\\newcommand{{\\ExpEightSixEightInv}}{{{r868['n_pillars_verified']}}}",
        f"\\newcommand{{\\ExpEightSixNineGates}}{{{r869['ms408_gates_passed']}}}",
        f"\\newcommand{{\\ExpEightSevenZeroFdr}}{{{r870['total_fdr_significant_slots']}}}",
        f"\\newcommand{{\\ExpEightSevenOnePass}}{{{r871['n_gates_passed']}}}",
        f"\\newcommand{{\\ExpEightSevenTwoChi}}{{{r872['matrix_6x15_chi2']:.2f}}}",
        f"\\newcommand{{\\ExpEightSevenThreeOpen}}{{{r873['results']['OpenLatin_18x72x18_Table']['gates_passed']}}}",
        f"\\newcommand{{\\ExpEightSevenFourMantel}}{{{r874['rings']['R1_Prefix_18']['odd_even_mantel_r']:+.4f}}}",
        f"\\newcommand{{\\ExpEightSevenFiveWZero}}{{{r875['line_position']['w0_or']:.2f}}}",
        f"\\newcommand{{\\ExpEightSevenSixOptK}}{{{r876['optimal_k']}}}",
        f"\\newcommand{{\\ExpEightSevenSevenSaveDeg}}{{{r877['rotation_saving_deg']:.2f}}}",
        f"\\newcommand{{\\ExpEightSevenEightDChi}}{{{r878['tests']['d1_chi2']:.1f}}}",
        f"\\newcommand{{\\ExpEightSevenNineFsgDeg}}{{{r879['non_eva_fsg']['saving_deg']:.2f}}}",
        f"\\newcommand{{\\ExpEightEightZeroPass}}{{{r880['n_items_verified']}}}",
        f"\\newcommand{{\\ExpEightEightOneStemExc}}{{{r881['same_block']['peeled_stem']['excess_pp']:+.2f}}}",
        f"\\newcommand{{\\ExpEightEightTwoGapRet}}{{{r882['seam_mi_across_gap']['across_gap_retention_pct']:.1f}}}",
        f"\\newcommand{{\\ExpEightEightThreeParaRatio}}{{{r883['results']['MS408_Real']['D2_cross_over_in_ratio']:.3f}}}",
        f"\\newcommand{{\\ExpEightEightFourFolExc}}{{{r884['results']['02_Drop_Top20_Content']['same_folio']['excess_pp']:+.2f}}}",
        f"\\newcommand{{\\ExpEightEightFiveGapRet}}{{{r885['all_stems']['stem_continuity_retention_pct']:.1f}}}",
        f"\\newcommand{{\\ExpEightEightSixMutShare}}{{{r886['ms408_in_para_diff_stem_share_pct']:.1f}}}",
        f"\\newcommand{{\\ExpEightEightSevenHaPct}}{{{r887['herbalA_presence']['matched_pct']:.1f}}}",
        f"\\newcommand{{\\ExpEightEightEightPZeroRare}}{{{r888['results']['P0_w0_ParaInit']['rare_le3f_all']['hit_pct']:.2f}}}",
        f"\\newcommand{{\\ExpEightEightNinePisces}}{{{r889['wraparound_lz']['pisces_f70v2_pct']:.1f}}}",
        f"\\newcommand{{\\ExpEightNineZeroOr}}{{{r890['gallows_stripped_core']['or']:.2f}}}",
        f"\\newcommand{{\\ExpEightNineOneFdr}}{{{r891['n_figure_x_prose_fdr_survivors']}}}",
        f"\\newcommand{{\\ExpEightNineTwoLTwo}}{{{r892['adjacent_line_trajectory'][1]['excess_pp']:+.2f}}}",
        f"\\newcommand{{\\ExpEightNineThreeRareCov}}{{{r893['herbalA_p0w0_rare24']['volvelle_lev1_pct']:.1f}}}",
        f"\\newcommand{{\\ExpEightNineFourPara}}{{{r894['m5_two_stage']['D2_cross_over_in_ratio']:.3f}}}",
        f"\\newcommand{{\\ExpEightNineFiveSheey}}{{{r895['f116v_inline_words']['sheey']['codex_count']}}}",
        f"\\newcommand{{\\ExpEightNineSixSplit}}{{{r896['attested_2word_split_pct']:.1f}}}",
        f"\\newcommand{{\\ExpEightNineSevenStars}}{{{r897['sections']['Stars']['bpc_excess']:+.3f}}}",
        f"\\newcommand{{\\ExpEightNineEightRatio}}{{{r898['pos_dispersion_ratio_ms_over_latin']:.2f}}}",
        f"\\newcommand{{\\ExpEightNineNineStars}}{{{r899['ms408']['Drop_Top50']['Stars']['ratio']:.3f}}}",
        f"\\newcommand{{\\ExpNineZeroZeroFused}}{{{r900['fused_summary']['mean_abs_lr_asym']:.3f}}}",
        f"\\newcommand{{\\ExpNineZeroOneClaims}}{{{r901['historical_plaintext_words_claimed']}}}",
        f"\\newcommand{{\\ExpNineZeroTwoDistThree}}{{{r902['ms408_stars']['Drop_Top50']['SameFolio_Dist3plus']['ratio_vs_distant']:.2f}}}",
        f"\\newcommand{{\\ExpNineZeroThreeTopFive}}{{{r903['ms_s_or_mean_top5_right_pct']:.1f}}}",
        f"\\newcommand{{\\ExpNineZeroFourBalPool}}{{{r904['section_vocab_concentration']['Balneo']['top20_of_rare_share_pct']:.1f}}}",
        f"\\newcommand{{\\ExpNineZeroFiveLevThree}}{{{r905['ms408_stars_strata']['Distant_Lev3plus']['SameFolio_All_ratio']:.2f}}}",
        f"\\newcommand{{\\ExpNineZeroSixStarsRv}}{{{r906['results']['Stars']['Distant_Lev2plus']['rv_ratio']:.2f}}}",
        f"\\newcommand{{\\ExpNineZeroSevenSaiinWZero}}{{{r907['pair_comparisons']['s.aiin_vs_saiin']['fused']['w0_pct']:.1f}}}",
        f"\\newcommand{{\\ExpNineZeroEightOtherSec}}{{{r908['Lev2plus']['shared_rates']['in_any_other_sec_pct']:.1f}}}",
        f"\\newcommand{{\\ExpNineZeroNineStarsR}}{{{r909['ms408_stars']['cross_leaf_dist_spearman_r']:+.3f}}}",
        f"\\newcommand{{\\ExpNineOneZeroWZero}}{{{r910['key_contrasts']['saiin_daiin_w0_pct']:.1f}}}",
        f"\\newcommand{{\\ExpNineOneOnePermP}}{{{r911['stars_x_herbalB_concentration']['top10_perm_p']:.3f}}}",
        f"\\newcommand{{\\ExpNineOneTwoInfl}}{{{r912['same_folio_inflected_pct']:.1f}}}",
        f"\\newcommand{{\\ExpNineOneThreeSWZero}}{{{r913['prefix_s']['pooled_pref_w0_pct']:.1f}}}",
        f"\\newcommand{{\\ExpNineOneFourBuffers}}{{{len(r914['sandhi_buffer_prefixes'])}}}",
        f"\\newcommand{{\\ExpNineOneFiveDelta}}{{{r915['sdy_antisym_delta_pp']:+.2f}}}",
        f"\\newcommand{{\\ExpNineOneSixMsSig}}{{{r916['relaxed_f3_p3']['MS408']['n_sig_prev_1e4']}}}",
        f"\\newcommand{{\\ExpNineOneSevenDrop}}{{{r917['sdytprl_inline_mi_drop_pct']:.1f}}}",
        f"\\newcommand{{\\ExpNineOneEightStars}}{{{r918['stars_cross_paragraph_drop50_words']['BufferStripped_7']['ratio']:.3f}}}",
        f"\\newcommand{{\\ExpNineOneNineRatio}}{{{r919['causal_direction_summary']['LR_over_RL_mean_ratio']:.2f}}}",
        f"\\newcommand{{\\ExpNineTwoZeroCoreMI}}{{{r920['stages']['07_Pure_Core_Stem_18x18']['inline_retained_vs_raw_pct']:.1f}}}",
        f"\\newcommand{{\\ExpNineTwoOneVocabRatio}}{{{r921['vocab_ratio_core_over_latin_stem']:.3f}}}",
        f"\\newcommand{{\\ExpNineTwoTwoPlaintext}}{{{r922['historical_plaintext_words_claimed']}}}",
        f"\\newcommand{{\\ExpNineTwoThreeWfCoreMI}}{{{r923['overall_within_folio_demeaned']['02_Pure_Core_18x18']['wf_inline_retained_vs_raw_pct']:.1f}}}",
        f"\\newcommand{{\\ExpNineTwoFourRareWZeroOR}}{{{r924['rare_lev2plus_vs_top50_tests']['w0_or']:.2f}}}",
        f"\\newcommand{{\\ExpNineTwoFiveBestD}}{{{r925['ranking_4d'][0]['d4D']:.2f}}}",
        f"\\newcommand{{\\ExpNineTwoSixAtomicRatio}}{{{r926['stars_cohesion_by_class']['Strictly_Atomic_NonComp']['ratio']:.2f}}}",
        f"\\newcommand{{\\ExpNineTwoSevenInteriorRatio}}{{{r927['slot_stratified_cohesion']['04_Strict_Interior_Body']['ratio']:.2f}}}",
        f"\\newcommand{{\\ExpNineTwoEightTopFiftyMI}}{{{r928['within_folio_ablations']['02_Core18_Top50_Only']['pct_of_raw_wf_mi']:.1f}}}",
        f"\\newcommand{{\\ExpNineTwoNineAtomicOtherPct}}{{{r929['atomic_shared_summary']['other_prose_pct']:.1f}}}",
        f"\\newcommand{{\\ExpNineThreeZeroPharmaAtomicPct}}{{{r930['four_domain_label_composition']['Pharma_LfLc']['Rare_Atomic_pct']:.1f}}}",
        f"\\newcommand{{\\ExpNineThreeOneTopFiftyAsym}}{{{r931['ms408_top50_antisymmetry']['excess_pp']:.2f}}}",
        f"\\newcommand{{\\ExpNineThreeTwoPharmaOther}}{{{r932['pocket_audits']['Pharma_LfLc']['in_other_prose_pct']:.1f}}}",
        f"\\newcommand{{\\ExpNineThreeThreeAtomDeg}}{{{r933['ms408_rare_atomic_graph']['mean_lev1_degree']:.3f}}}",
        f"\\newcommand{{\\ExpNineThreeFourLenTwoZ}}{{{r934['ms408_ablations']['03_LenGe2_Top50']['z']:.1f}}}",
        f"\\newcommand{{\\ExpNineThreeFivePaleoOR}}{{{r935['paleo_vs_latin_has_lev1_or']:.2f}}}",
        f"\\newcommand{{\\ExpNineThreeSixFuzzyP}}{{{r936['results']['Rare_Atomic_Fuzzy_Lev1']['fisher_p']:.3f}}}",
        f"\\newcommand{{\\ExpNineThreeSevenSlotR}}{{{r937['slot_gradient_vs_bigram_direction']['spearman_r']:.3f}}}",
        f"\\newcommand{{\\ExpNineThreeEightNonDestTopFifty}}{{{r938['lexicon']['MS408_NonDestruct_Min2']['top50_cov_pct']:.1f}}}",
        f"\\newcommand{{\\ExpNineThreeNineSlotPct}}{{{r939['results']['MS408_Core18_Top50']['explained_by_1d_slot_pct']:.1f}}}",
        f"\\newcommand{{\\ExpNineFourZeroPlaintext}}{{{r940['historical_plaintext_words_claimed']}}}",
        f"\\newcommand{{\\ExpNineFourOneInflectPct}}{{{r941['comparisons']['MS408_Stars_NonDest_Min2']['inflected_ge2_pct']:.1f}}}",
        f"\\newcommand{{\\ExpNineFourTwoGates}}{{{r942['n_gates_passed']}}}",
        f"\\newcommand{{\\ExpNineFourThreePlaintext}}{{{r943['historical_plaintext_words_claimed']}}}",
        f"\\newcommand{{\\ExpNineFourFourCorePrePct}}{{{r944['decomposition']['MS408_Core18']['prefix_varies_pct']:.1f}}}",
        f"\\newcommand{{\\ExpNineFourFiveMatched}}{{{r945['n_metrics_matched']}}}",
        f"\\newcommand{{\\ExpNineFourSixHubs}}{{{r946['role_breakdown'].get('Universal_CrossCodex_Hub', 0)}}}",
        f"\\newcommand{{\\ExpNineFourSevenOosPre}}{{{r947['probe_truesplit_oos']['prefix_varies_pct']:.1f}}}",
        f"\\newcommand{{\\ExpNineFourEightHubFano}}{{{r948['ms408_15_hubs']['median_fano']:.3f}}}",
        f"\\newcommand{{\\ExpNineFourNineAbP}}{{{r949['curA_vs_curB_core18_prefix']['p']:.3f}}}",
        f"\\newcommand{{\\ExpNineFiveZeroQapP}}{{{r950['blind_target_ms408_vs_latin']['perm_p']:.4f}}}",
        f"\\newcommand{{\\ExpNineFiveOneLZeroGap}}{{{r951['real_ms408']['l0_minus_body_pp']:.2f}}}",
        f"\\newcommand{{\\ExpNineFiveTwoPlaintext}}{{{r952['historical_plaintext_words_claimed']}}}",
        f"\\newcommand{{\\ExpNineFiveThreeNineOfNine}}{{{r953['n_hit_of_9']}}}",
        f"\\newcommand{{\\ExpNineFiveFourFourCompDist}}{{{r954['ranked_models_and_corpora'][0]['d_8D_norm']:.3f}}}",
        f"\\newcommand{{\\ExpNineFiveFiveSevenCribAcc}}{{{r955['crib_power_curve'][-1]['pos_ctrl_free_recovery_acc_pct']:.1f}}}",
        f"\\newcommand{{\\ExpNineFiveSixOosRareOr}}{{{r956['oos1_rare_to_rare_clumping']['model_4comp']['rare_to_rare_or']:.3f}}}",
        f"\\newcommand{{\\ExpNineFiveSevenPharmaUtil}}{{{r957['ranked_channels'][0]['crib_utility_index']:.1f}}}",
        f"\\newcommand{{\\ExpNineFiveEightPlaintext}}{{{r958['historical_plaintext_words_claimed']}}}",
        f"\\newcommand{{\\ExpNineFiveNineLfWlastOr}}{{{r959['tests_lf_vs_lc']['wlast_or']:.2f}}}",
        f"\\newcommand{{\\ExpNineSixZeroZodWlastOr}}{{{r960['tests_early_vs_late']['wlast_or']:.2f}}}",
        f"\\newcommand{{\\ExpNineSixOneUnionAnchors}}{{{r961['counts']['unique_union_anchors']}}}",
        f"\\newcommand{{\\ExpNineSixTwoPharmaCmhOr}}{{{r962['results']['pharma_lf_vs_lc_wlast']['cmh_stratified']['cmh_or']:.2f}}}",
        f"\\newcommand{{\\ExpNineSixThreeKeeTokens}}{{{r963['dossiers'][4]['prose_tokens']}}}",
        f"\\newcommand{{\\ExpNineSixFourSegP}}{{{r964['segregation_test']['perm_p_segregation']:.4f}}}",
        f"\\newcommand{{\\ExpNineSixFiveAdjOr}}{{{r965['multivariate_logistic_regression']['adjusted_or']:.3f}}}",
        f"\\newcommand{{\\ExpNineSixSixFiveCribLift}}{{{r966['crib_power_curve_29x29'][2]['acc_lift_over_chance']:.2f}}}",
        f"\\newcommand{{\\ExpNineSixSevenFacingRatio}}{{{r967['leaf_locked_4comp_model']['facing_spread_ratio']:.3f}}}",
    ]
    out_path = ROOT / "paper/numbers.tex"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(macros) + "\n", encoding="utf-8")
    print(f"Synced {len(macros)-1} LaTeX macros -> {out_path.relative_to(ROOT)}")
    return out_path


if __name__ == "__main__":
    sync_paper_numbers()
