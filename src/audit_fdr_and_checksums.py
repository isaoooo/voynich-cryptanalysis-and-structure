#!/usr/bin/env python3
"""
Multiple-Testing Audit (Benjamini-Hochberg FDR & Holm-Bonferroni) and Bundled Data SHA-256 Manifest.

1. Computes SHA-256 digests for every bundled dataset in `data/` and writes `data/SHA256SUMS.txt`.
2. Extracts all primary inferential p-values across `exp3`..`exp28` directly from `results/*.json`,
   computes both Benjamini-Hochberg FDR q-values and Holm-Bonferroni family-wise adjusted p-values,
   and writes `results/fdr_and_integrity_audit.json`.
"""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def compute_data_sha256_manifest() -> dict[str, str]:
    data_dir = ROOT / "data"
    checksums = {}
    lines = []
    for p in sorted(data_dir.rglob("*")):
        if p.is_file() and p.name != "SHA256SUMS.txt" and not p.name.startswith("."):
            h = hashlib.sha256(p.read_bytes()).hexdigest()
            rel = p.relative_to(ROOT).as_posix()
            checksums[rel] = h
            lines.append(f"{h}  {rel}")
    (data_dir / "SHA256SUMS.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return checksums


def benjamini_hochberg(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    q = [1.0] * m
    prev = 1.0
    for rank_rev, idx in enumerate(reversed(order)):
        rank = m - rank_rev
        val = min(prev, pvals[idx] * m / rank)
        q[idx] = min(val, 1.0)
        prev = q[idx]
    return q


def holm_bonferroni(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    adj = [1.0] * m
    prev = 0.0
    for k, idx in enumerate(order):
        val = max(prev, pvals[idx] * (m - k))
        adj[idx] = min(val, 1.0)
        prev = adj[idx]
    return adj


def run_fdr_and_integrity_audit() -> dict:
    print("\n=== AUDIT: DATA SHA-256 MANIFEST & CROSS-SUITE FDR / HOLM-BONFERRONI CORRECTION ===")
    checksums = compute_data_sha256_manifest()

    def load(name: str):
        return json.loads((ROOT / "results" / name).read_text(encoding="utf-8"))

    r3 = load("exp3_domino_and_strokes.json")
    r5 = load("exp5_transcriber_robustness.json")
    r6 = load("exp6_transition_memory_dialects.json")
    r12 = load("exp12_block_markov_oov_and_regime_models.json")
    r13 = load("exp13_line_break_and_layout.json")
    r14 = load("exp14_scribes_bifolios_and_bimodality.json")
    r15 = load("exp15_key_tables_and_label_decomposition.json")
    r17 = load("exp17_cross_line_priming.json")
    r18 = load("exp18_paragraph_and_burstiness.json")
    r19 = load("exp19_hapax_anatomy.json")
    r20 = load("exp20_lacunae_and_drift.json")
    r22 = load("exp22_header_and_topics.json")
    r23 = load("exp23_canonical_peeling.json")
    r25 = load("exp25_lexical_bridges.json")
    r26 = load("exp26_rings_and_labels.json")
    r27 = load("exp27_scribe_microrules.json")
    r30 = load("exp30_scribal_ergonomics.json")
    r31 = load("exp31_workshop_and_ab_boundary.json")
    r32 = load("exp32_root_suffix_paradigms.json")
    r33 = load("exp33_vertical_visual_priming.json")
    r34 = load("exp34_currier_ab_alignment.json")
    r35 = load("exp35_root_syntax_and_arrow.json")
    r36 = load("exp36_supra_domino_idioms.json")
    r38 = load("exp38_domino_free_ab_transfer.json")
    r39 = load("exp39_slot_vs_chain_templates.json")
    r40 = load("exp40_line_brackets_and_trigrams.json")
    r42 = load("exp42_loqo_blind_prediction.json")
    r44 = load("exp44_narrow_spaces_and_seams.json")
    r45 = load("exp45_page_continuity_and_leaderboard.json")
    r47 = load("exp47_comma_resegmentation.json")
    r48 = load("exp48_short_lines_cutouts_and_slots.json")
    r50 = load("exp50_relational_slot_tiebreaker.json")
    r52 = load("exp52_paleographic_doubt_and_confusion.json")
    r53 = load("exp53_rosettes_foldout_diagnosis.json")
    r56 = load("exp56_zodiac_nymphs_and_jar_labels.json")
    r57 = load("exp57_heldout_folio_prediction.json")
    r58 = load("exp58_multimodal_herbal_mantel.json")
    r59 = load("exp59_multimodal_pigment_and_balneo.json")
    r60 = load("exp60_ink_silhouette_and_contrast.json")
    r61 = load("exp61_pharma_labels_and_scans.json")
    r62 = load("exp62_formulaic_controls_and_quire_cv.json")
    r64 = load("exp64_copying_error_forensics.json")
    r65 = load("exp65_line_margin_sync.json")
    r66 = load("exp66_tiebreaker_and_latent_hmm.json")
    r67 = load("exp67_functional_root_roles.json")
    r68 = load("exp68_dinov2_multimodal_audit.json")
    r69 = load("exp69_dinov2_grayscale_and_roles.json")
    r70 = load("exp70_scribe_loso_and_role_anatomy.json")
    r71 = load("exp71_margin_double_dissociation.json")
    r73 = load("exp73_zeroshot_oov_slot_prediction.json")
    r74 = load("exp74_dialect_section_ring_roles.json")
    r75 = load("exp75_stem_taxonomy_and_lexicon.json")
    r76 = load("exp76_medieval_and_identifiability_ceiling.json")
    r77 = load("exp77_singulion_bifolium_order_audit.json")
    r79 = load("exp79_holdout_19gate_and_perplexity.json")
    r80 = load("exp80_lexicon_stability_and_minimal_rules.json")
    r81 = load("exp81_quire20_drift_decomposition.json")
    r82 = load("exp82_relational_and_one_root_challenge.json")
    r83 = load("exp83_cross_corpus_pharmacopoeia_graphs.json")
    r85 = load("exp85_scribe_drift_and_inverse_vision.json")
    r86 = load("exp86_dante_sparsity_substitutability_and_allomorphy.json")
    r87 = load("exp87_blind_folio_content_prediction.json")
    r89 = load("exp89_synonymy_vs_polysemy_strata.json")
    r90 = load("exp90_semantic_generative_comparison.json")
    r91 = load("exp91_macer_frozen_and_line_controls.json")
    r92 = load("exp92_label_prose_system_and_ary_aly.json")
    r93 = load("exp93_scribe1_chronology_and_visual_twins.json")
    r94 = load("exp94_interior_omp_and_contrastive_pairs.json")
    r95 = load("exp95_stem_network_and_continuum_audit.json")
    r96 = load("exp96_zodiac_anchors_and_ary_5hypotheses.json")
    r97 = load("exp97_subclause_viterbi_and_word_order.json")
    r98 = load("exp98_vault_holdout_and_4model_synthesis.json")
    r101 = load("exp101_ary_aly_blind_terminator_challenge.json")
    r102 = load("exp102_substem_2d_axes_and_differential_semantics.json")
    r103 = load("exp103_local_diagram_topology.json")
    r104 = load("exp104_internal_rosetta_plant_twins.json")
    r105 = load("exp105_process_forensics_and_slips.json")
    r107 = load("exp107_crib_propagation_and_botanical_ids.json")
    r109 = load("exp109_mdl_primitive_alphabet_and_neural_lm.json")
    r110 = load("exp110_ink_dip_and_surprisal_sync.json")
    r111 = load("exp111_blind_organ_counts_and_layout.json")
    r112 = load("exp112_number_anchors_zodiac_slots.json")
    r114 = load("exp114_vorlage_periodicity_and_scribe_maps.json")
    r115 = load("exp115_transformer_vs_m3_residual.json")
    r116 = load("exp116_within_subclause_arrow.json")
    r119 = load("exp119_m3_cache_closure_and_sae.json")
    r120 = load("exp120_cache_masked_generalization.json")
    r121 = load("exp121_subclause_syntactic_archetypes.json")
    r122 = load("exp122_published_glossary_screening.json")
    r124 = load("exp124_dinov2_handwriting_manifold.json")
    r125 = load("exp125_global_first_occurrence_oov.json")
    r126 = load("exp126_lexical_cache_spatial_decay.json")
    r127 = load("exp127_counterfactual_mutation_and_masking.json")
    r129 = load("exp129_zero_eva_dinov2_visual_glyphs.json")
    r132 = load("exp132_unsupervised_dinov2_botanical_twins.json")
    r133 = load("exp133_residual_semantic_space_and_cka_geometry.json")
    r134 = load("exp134_constrained_em_decipherment_and_prereg_semantic.json")
    r135 = load("exp135_binarized_zero_eva_visual_grammar.json")
    r138 = load("exp138_pigment_palette_and_soft_em_audit.json")
    r139 = load("exp139_strictly_inductive_zero_eva.json")
    r144 = load("exp144_folio_hapax_anatomy_and_graduation_reexam.json")
    r146 = load("exp146_slot_orthogonalized_pure_topics_and_external_alignment.json")
    r148 = load("exp148_inductive_zero_eva_cache_and_visual_hapax.json")
    r149 = load("exp149_logit_knn_lm_saliency_and_hapax_cooccurrence.json")
    r150 = load("exp150_shorthand_notation_typology_and_currier_a_topics.json")
    r153 = load("exp153_phase7_trackC_clip_image_text_farm.json")
    r158 = load("exp158_p0_header_and_latent_role_discovery.json")
    r159 = load("exp159_stratified_clip_and_diagram_topology.json")
    r163 = load("exp163_quire20_msa_boilerplate_vs_slots.json")
    r165 = load("exp165_zodiac_rosettes_and_4transcriber_ensemble.json")
    r168 = load("exp168_physical_ink_seams_vs_lexical_seams.json")
    r170 = load("exp170_rosettes_topological_archaeology.json")
    r171 = load("exp171_torus_coordinate_grid_and_axes.json")
    r172 = load("exp172_nonequilibrium_probability_current.json")
    r174 = load("exp174_rosettes_fold_state_archaeology.json")
    r177 = load("exp177_conservation_laws_and_ledger_balance.json")
    r179 = load("exp179_ecc_audit_and_self_repair.json")
    r181 = load("exp181_parchment_provenance_archaeology.json")
    r182 = load("exp182_external_research_integration_audit.json")
    r183 = load("exp183_parchment_block_audit_and_skin_order.json")
    r184 = load("exp184_codex_event_stratigraphy.json")
    r186 = load("exp186_ghost_codex_contact_network.json")
    r187 = load("exp187_physics_text_boundary_alignment.json")
    r188 = load("exp188_ghost_line_breaks_vorlage_scan.json")
    r189 = load("exp189_semantic_prior_slot_decoder.json")
    r190 = load("exp190_chromatic_ghost_contacts.json")
    r191 = load("exp191_highpass_rebinding_forensics.json")
    r192 = load("exp192_degree_preserving_pmi_showdown.json")
    r195 = load("exp195_full_highpass_ghost_scan.json")
    r198 = load("exp198_sinkhorn_mnn_ghost_contacts.json")
    r200 = load("exp200_peeled_core_multilingual_decipherment.json")
    r201 = load("exp201_zodiac_month_crib_phonetic_attack.json")
    r202 = load("exp202_hps_triad_ingredient_dossier.json")
    r203 = load("exp203_zodiac_latin_month_deep_audit.json")
    r204 = load("exp204_multicue_anchored_decipherment_solver.json")
    r205 = load("exp205_hps_top25_visual_botanical_alignment.json")
    r206 = load("exp206_syllabic_ligature_decipherment_probe.json")
    r207 = load("exp207_galenic_humoral_antipmi_grid.json")
    r209 = load("exp209_scribe1_opposition_spectral_dissection.json")
    r210 = load("exp210_golden_pmi_hub_top15_dossier.json")
    r211 = load("exp211_full_corpus_block_syllable_qap.json")
    r212 = load("exp212_axis2_cross_section_blind_transfer.json")
    r214 = load("exp214_external_keys_and_homophonic_multiscript_showdown.json")
    r215 = load("exp215_sorted_letter_anagram_cipher_audit.json")
    r216 = load("exp216_renaissance_nomenclator_cipher_test.json")
    r219 = load("exp219_nomenclator_word_graphlet_attack.json")
    r220 = load("exp220_nomenclator_crib_targets_dossier.json")
    r221 = load("exp221_function_word_nomenclator_attack.json")
    r222 = load("exp222_herbal_line1_plant_name_extractor.json")
    r224 = load("exp224_prefix_preposition_alignment_attack.json")
    r226 = load("exp226_prepositional_government_prefix_suffix.json")
    r227 = load("exp227_circumfix_inventory_and_replication.json")
    r229 = load("exp229_circumfix_functional_dissection.json")
    r230 = load("exp230_currier_b_edy_replacement_map.json")
    r233 = load("exp233_currier_ab_unified_normalization_test.json")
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
    r254 = load("exp254_syllable_abbreviation_block_lm_decoder.json")
    r255 = load("exp255_rosetta_4domain_csp_recipe_decoder.json")
    r256 = load("exp256_pmi_gap_homophone_polysemy_diagnostic.json")
    r257 = load("exp257_rosetta_codebook_inversion_vs_latin.json")
    r258 = load("exp258_pharma_jar_to_herbal_folio_1to1_cribs.json")
    r260 = load("exp260_rank3_svd_axes_complete_anatomy.json")
    r262 = load("exp262_pharma_labels_on_3axes_and_4slots.json")
    r263 = load("exp263_folio_level_topic_cooccurrence_vs_macer.json")
    r265 = load("exp265_margin_anchor_closed_set_vs_latin_frames.json")
    r266 = load("exp266_folio_topic_graph_qap_vs_macer.json")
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
    r296 = load("exp296_vowel_eoa_minimal_pair_semantic_coordinates.json")
    r297 = load("exp297_root_final_classifier_atlas_and_5slot_codebook.json")
    r298 = load("exp298_zero_dictionary_5slot_code_folio_classifier.json")
    r299 = load("exp299_zero_dict_28slot_vs_natural_latin_3genre_control.json")
    r302 = load("exp302_balneo_visual_water_nymphs_vs_5slot_code.json")
    r303 = load("exp303_pharma_jar_plant_counts_vs_5slot_code.json")
    r305 = load("exp305_all_label_types_5slot_physical_taxonomy.json")
    r306 = load("exp306_physical_label_to_prose_and_recipe_tracking.json")
    r308 = load("exp308_pharma_jar_lc_compound_decomposition_test.json")
    r309 = load("exp309_pharma_lf_shelf_row_position_and_jar_proximity.json")
    r310 = load("exp310_celestial_stars_ls_vs_zodiac_lz_confound_controlled_audit.json")
    r311 = load("exp311_po_stripped_label_root_to_ring_and_prose_matching.json")
    r312 = load("exp312_pharma_top_shelf_ingredients_in_quire20_recipes.json")
    r314 = load("exp314_within_5slot_residual_0657bits_anatomy.json")
    r315 = load("exp315_quire20_starred_recipe_4element_flow_grammar.json")
    r316 = load("exp316_residual_id_burstiness_and_local_topic_vs_latin.json")
    r317 = load("exp317_5slot_sequence_phrase_burstiness_within_recipes.json")
    r318 = load("exp318_quire20_239_recipes_unsupervised_5slot_clustering.json")
    r319 = load("exp319_herbal_128folios_to_quire20_recipe_archetypes_matching.json")
    r320 = load("exp320_320exp_milestone_q20_archetypes_structure_and_gallows.json")
    r321 = load("exp321_herbal_archetypes_vs_16d_botanical_visual_features.json")
    r323 = load("exp323_scribe1_herbal_root_canopy_quire_controlled_verdict.json")
    r324 = load("exp324_5slot_hypothetical_meaning_table_blind_consistency_test.json")
    r326 = load("exp326_marginal_month_names_and_f116v_anchor_5slot_bridge.json")
    r327 = load("exp327_zodiac_12month_seasonal_slot_drivers_and_humoral_axes.json")
    r328 = load("exp328_herbal_root_vs_canopy_slot_drivers_and_pharma_bridge.json")
    r330 = load("exp330_zodiac_warm_cold_vowel_axis_cross_section_and_humoral_test.json")
    r331 = load("exp331_herbal_t_root_markers_blind_pharma_lf_cross_validation.json")
    r332 = load("exp332_f57v_4ring_volvelle_combinatorial_generation_test.json")
    r333 = load("exp333_currier_a_vs_b_5slot_conversion_table_and_herbal_b_visual_audit.json")
    r334 = load("exp334_zodiac_12month_trajectory_and_within_month_decan_vowel_audit.json")
    r335 = load("exp335_f57v_ring3_17char_periodicity_vs_zodiac_lz_direct_mapping.json")
    r336 = load("exp336_zodiac_solstice_flip_labels_vs_rings_confound_control.json")
    r338 = load("exp338_ab_unified_ol_or_edy_roots_vs_latin_alignment.json")
    r339 = load("exp339_zodiac_lz_a_vs_e_minimal_pairs_and_slot_template_anatomy.json")
    r340 = load("exp340_340exp_milestone_zodiac_warm_cold_bridge_to_herbal_and_q20.json")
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
    r414 = load("exp414_cardan_grille_and_periodic_extraction_stego_test.json")
    r416 = load("exp416_q20_3zone_idioms_vs_medieval_latin_recipe_phrases.json")
    r417 = load("exp417_currier_ab_deterministic_5dial_conversion_table.json")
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
    r522 = load("exp522_68_pure_roots_cross_section_context_homonymy_audit.json")
    r523 = load("exp523_160fig_milestone_top25_qap_matched_pairs_role_anatomy.json")
    r524 = load("exp524_68_pure_roots_unsupervised_family_clustering_and_replication.json")
    r525 = load("exp525_97block_1line_template_grammar_and_entropy_compression.json")
    r527 = load("exp527_1line_templates_by_section_and_paragraph_header_vs_body.json")
    r528 = load("exp528_herbalA_header_line_templates_and_roots_vs_16d_visuals.json")
    r530 = load("exp530_530exp_milestone_pure68_1line_card_similarity_and_within_folio_clustering.json")
    r531 = load("exp531_near_duplicate_1line_cards_1slot_substitution_paradigm_extractor.json")
    r532 = load("exp532_q20_star_paragraph_line_progression_first_vs_mid_vs_last_card.json")
    r533 = load("exp533_q20_opening_vs_closing_roots_vs_pharma_labels_and_herbal_map.json")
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

    tests = [
        ("exp3B_r_vs_l_to_a_folio_wilcoxon", "positive_claim", float(r3["3B_r_vs_l_and_bonferroni280"]["folio_clustered_wilcoxon"]["wilcoxon_p"])),
        ("exp3CD_bench_y_closure_folio_wilcoxon", "positive_claim", float(r3["3CD_strokes_and_bench"]["folio_clustered_tests"]["bench_y_closure"]["wilcoxon_p"])),
        ("exp5_friedman_fsg_r_vs_l_wilcoxon", "positive_claim", float(r5["FG_Friedman_FSG"]["r_vs_l_to_a"]["folio_wilcoxon_p"])),
        ("exp5_currier_cd_r_vs_l_wilcoxon", "positive_claim", float(r5["CD_Currier_1970s"]["r_vs_l_to_a"]["folio_wilcoxon_p"])),
        ("exp6A_domino_lag1_perm", "positive_claim", float(r6["6A_multi_step_memory_decay"]["lag_1"]["empirical_perm_p"])),
        ("exp12A_within_folio_lag2_cpt", "null_result", float(r12["12A_within_folio_and_markov1_lag2_audit"]["within_folio_cpt_given_folio_and_Oi1_Ei1"]["empirical_perm_p"])),
        ("exp13A_mid_para_line_wrap_domino_reset", "null_result", float(r13["13A_line_break_reset_test"]["voynich_mid_paragraph_line_wrap_mi"]["empirical_perm_p"])),
        ("exp13A_r_vs_l_across_line_wrap_fisher", "null_result", float(r13["13A_line_break_reset_test"]["exhaustive_342_r_vs_l_across_line_wrap"]["fisher_p_a"])),
        ("exp14B_conjoint_bifolio_same_scribe_leaf_perm", "positive_claim", float(r14["14B_conjoint_bifolio_analysis"]["within_quire_same_dialect_AND_same_scribe_cosine_similarity"]["leaf_block_permutation_test_5000x"]["perm_p_conjoint_gt_reading_adj"])),
        ("exp15A_f57v_char_type_richness_perm", "positive_claim", float(r15["15A_outlier_key_inventory_and_periodicity"]["f57v_Ring_Stream_RC"]["char_type_richness_perm_p"])),
        ("exp17_cross_line_lev1_priming_perm", "positive_claim", float(r17["Voynich_MS408_Real"]["within_folio_interior_adjacent_line_test"]["levenshtein_1_variant_d1"]["perm_p"])),
        ("exp17_cross_line_stem4_priming_perm", "positive_claim", float(r17["Voynich_MS408_Real"]["within_folio_interior_adjacent_line_test"]["shared_4char_stem"]["perm_p"])),
        ("exp18A_within_folio_para_coherence_rare", "positive_claim", float(r18["18A_within_folio_paragraph_coherence"]["All_MultiParagraph_Folios"]["rare_medium_words_2_to_40_cooccurrence"]["perm_p"])),
        ("exp18B_quire20_single_scribe3_burstiness", "positive_claim", float(r18["18B_fixed_100word_block_burstiness_comparison"]["Voynich_Quire20_SingleScribe3_Only"]["fano_perm_p"])),
        ("exp19A_para_start_hapax_wilcoxon", "positive_claim", float(r19["19A_positional_and_gap_hapax_enrichment"]["para_initial_line1_w0"]["wilcoxon_p_vs_interior"])),
        ("exp20A_non_conjoint_leaf_lag_centered_spearman", "null_result", float(r20["20A_lacunae_and_leaf_lag_curve"]["non_conjoint_leaf_distance_spearman"]["within_quire_centered_p_value"])),
        ("exp22A_pf_vs_len_matched_interior_pure1char", "positive_claim", float(r22["22A_paragraph_initial_header_anatomy"]["gallows_allomorph_collapse_test"]["length_matched_truncation_controls"]["fisher_p_pf_vs_len_matched_interior_pure1char"])),
        ("exp22A_own_para_header_echo", "null_result", float(r22["22A_paragraph_initial_header_anatomy"]["within_folio_title_to_body_echo_test"]["echo_near_perm_p"])),
        ("exp22B_within_currier_b_blind_topic_nmi", "positive_claim", float(r22["22B_unsupervised_lexical_topic_clustering"]["Strictly_Within_Currier_B_4_Sections"]["nmi_perm_p"])),
        ("exp23B_quire20_peeled_rare_para_coherence", "exploratory", float(r23["23B_paragraph_coherence_raw_vs_peeled"]["Quire20_Recipes_Peeled_Core"]["rare_medium_words_2_to_40_cooccurrence"]["perm_p"])),
        ("exp25A_pharma_herbal_late_quire_fisher", "positive_claim", float(r25["25A_subcluster_confounder_dissection"]["Pharma_clustered_Herbal_A_folios"]["fisher_p_late_codex_enrichment"])),
        ("exp25B_archival_botanical_twins_perm", "null_result", float(r25["25B_archival_botanical_twin_test"]["perm_p"])),
        ("exp25C_herbal_b_recipes_vs_balneo_perm", "positive_claim", float(r25["25C_cross_section_rare_stem_bridges"]["Currier_B_Herbal_to_Recipes_vs_Balneo"]["perm_p_herbal_closer_to_recipes_than_balneo"])),
        ("exp26A_ring_within_domino_perm", "positive_claim", float(r26["26A_ring_and_zodiac_anatomy"]["within_ring_vs_circle_closure_domino"]["within_ring_adjacent"]["perm_p"])),
        ("exp26A_circle_closure_domino_reset", "null_result", float(r26["26A_ring_and_zodiac_anatomy"]["within_ring_vs_circle_closure_domino"]["circle_wrap_closure_w_last_to_w0"]["perm_p"])),
        ("exp26A_zodiac_calendar_sequence_perm", "positive_claim", float(r26["26A_ring_and_zodiac_anatomy"]["zodiac_calendar_sequence_similarity"]["perm_p_adjacent_gt_null"])),
        ("exp27B_between_scribe_pf_heterogeneity", "positive_claim", float(r27["27B_protocol_universality_vs_scribe_heterogeneity"]["between_scribe_heterogeneity_tests"]["p0_pf_rate_p"])),
        ("exp27B_between_scribe_ra_heterogeneity", "positive_claim", float(r27["27B_protocol_universality_vs_scribe_heterogeneity"]["between_scribe_heterogeneity_tests"]["r_to_a_rate_p"])),
        ("exp30A_within_folio_fatigue_entropy_wilcoxon", "positive_claim", float(r30["30A_within_folio_scribal_fatigue"]["MS408_All_Long_Folios_ge120w"]["word_entropy_H1_bits"]["wilcoxon_p"])),
        ("exp30A_no_line1_folio_entropy_wilcoxon", "exploratory", float(r30["30A_within_folio_scribal_fatigue"]["MS408_InteriorLines_NoLine1_ge100w"]["word_entropy_H1_bits"]["wilcoxon_p"])),
        ("exp30A_within_folio_fatigue_len_wilcoxon", "positive_claim", float(r30["30A_within_folio_scribal_fatigue"]["MS408_All_Long_Folios_ge120w"]["mean_word_len_chars"]["wilcoxon_p"])),
        ("exp30B_right_margin_m_terminal_step_L1_vs_L2", "positive_claim", float(r30["30B_right_margin_anticipation"]["step_vs_ramp_fisher_tests"]["m_ending_L1_vs_L2_terminal_step_p"])),
        ("exp30C_within_line_lag1_rhyme_perm", "positive_claim", float(r30["30C_oral_cadence_alliteration_rhyme"]["Voynich_MS408_P"]["lag1_rhyme_same_2char_suffix_pct"]["perm_p_two_sided"])),
        ("exp31B_intermediate_ab_pooled_line_contiguity", "exploratory", float(r31["31B_intermediate_ab_folios_line_scan"]["pooled_line_contiguity_test"]["perm_p_contiguous_blocks"])),
        ("exp32_root_suffix_paradigm_selectivity_perm", "positive_claim", float(r32["Voynich_MS408_Peeled_Core_Stems"]["perm_p"])),
        ("exp33_vertical_above_word_lev1_priming_perm", "exploratory", float(r33["levenshtein_1_variant_d1"]["perm_p_vertical_gt_null"])),
        ("exp34A_currier_ab_shared_context_invariance_perm", "positive_claim", float(r34["34A_shared_vocab_contextual_invariance"]["perm_p"])),
        ("exp35A_peeled_root_positional_slot_syntax_perm", "positive_claim", float(r35["Voynich_MS408_Peeled_Core_Stems"]["interior_positional_slot_syntax"]["perm_p"])),
        ("exp35A_peeled_supra_domino_class_bigram_perm", "positive_claim", float(r35["Voynich_MS408_Peeled_Core_Stems"]["domino_controlled_class_bigram_syntax"]["perm_p"])),
        ("exp35B_raw_renyi2_directional_arrow_perm", "null_result", float(r35["Voynich_MS408_Raw_Surface"]["renyi2_directional_arrow_of_time"]["perm_p_two_sided"])),
        ("exp36A_raw_supra_domino_collocations_perm", "positive_claim", float(r36["36A_supra_domino_collocation_audit"]["Voynich_MS408_Raw_Surface"]["perm_p"])),
        ("exp36B_peeled_collocation_line_wrap_avoidance_fisher", "positive_claim", float(r36["36B_peeled_collocation_line_wrap_avoidance"]["fisher_p_recurring_ge5"])),
        ("exp38A_domino_free_ab_shared_alignment_perm", "positive_claim", float(r38["38A_domino_free_shared_vocab_alignment"]["perm_p"])),
        ("exp38B_out_of_sample_bijective_ab_transfer_perm", "positive_claim", float(r38["38B_out_of_sample_bijective_ab_transfer"]["perm_p"])),
        ("exp39B_within_currier_b_line_template_specialization_perm", "positive_claim", float(r39["39B_section_five_slot_line_templates"]["within_currier_b_balneo_vs_recipes_specialization"]["perm_p"])),
        ("exp40A_long_range_w0_wlast_onset_end_bracket_perm", "null_result", float(r40["40A_long_range_line_bracket_coupling"]["onset_w0_to_ending_wlast"]["perm_p"])),
        ("exp40A_long_range_w0_wlast_root_class_bracket_perm", "null_result", float(r40["40A_long_range_line_bracket_coupling"]["root_class_w0_to_root_class_wlast"]["perm_p"])),
        ("exp40B_raw_supra_domino_trigram_idioms_perm", "positive_claim", float(r40["40B_supra_domino_trigram_idioms"]["Voynich_MS408_Raw_Surface"]["perm_p"])),
        ("exp40B_peeled_trigram_line_wrap_avoidance_fisher", "positive_claim", float(r40["40B_supra_domino_trigram_idioms"]["peeled_trigram_line_wrap_avoidance"]["fisher_p"])),
        ("exp42A_zl_loqo_blind_slot_ll_gain_wilcoxon", "positive_claim", float(r42["42A_and_42D_four_transcriber_loqo_slot_prediction"]["ZL_Zandbergen_EVA"]["wilcoxon_p_ll_gain_gt_0"])),
        ("exp42A_fg_friedman_loqo_slot_ll_gain_wilcoxon", "positive_claim", float(r42["42A_and_42D_four_transcriber_loqo_slot_prediction"]["FG_Friedman_FSG"]["wilcoxon_p_ll_gain_gt_0"])),
        ("exp42C_loqo_unseen_quire_idiom_wrap_avoidance_fisher", "positive_claim", float(r42["42C_loqo_unseen_quire_idiom_generalization"]["fisher_p"])),
        ("exp44A_narrow_comma_length_matched_fusion_fisher", "positive_claim", float(r44["44A_morpheme_seam_fusion_test"]["length_matched_5_to_7_chars"]["fisher_p"])),
        ("exp44A_narrow_comma_left_proclitic_fisher", "positive_claim", float(r44["44A_morpheme_seam_fusion_test"]["left_proclitic_enrichment"]["fisher_p"])),
        ("exp44B_narrow_comma_horizontal_zone_chi2", "positive_claim", float(r44["44B_three_column_horizontal_zone_profile"]["chi2_p"])),
        ("exp45A_same_leaf_recto_verso_page_turn_lev1_perm", "null_result", float(r45["45A_cross_page_boundary_continuity"]["SameLeaf_Recto_to_Verso"]["lev1_perm_p"])),
        ("exp45A_catalog_herbal_page_turn_lev1_perm", "null_result", float(r45["45A_cross_page_boundary_continuity"]["Catalog_Herbal_Pages"]["lev1_perm_p"])),
        ("exp45A_continuous_balneo_recipes_page_turn_lev1_perm", "positive_claim", float(r45["45A_cross_page_boundary_continuity"]["Continuous_Balneo_and_Recipes"]["lev1_perm_p"])),
        ("exp47A_takahashi_it_narrow_comma_single_word_fusion_fisher", "positive_claim", float(r47["47A_four_transcriber_narrow_space_verification"]["zl_vs_takahashi_it_exact_eva_fusion"]["fisher_p"])),
        ("exp47A_friedman_fg_narrow_comma_word_deficit_spearman", "positive_claim", float(r47["47A_four_transcriber_narrow_space_verification"]["cross_alphabet_line_word_count_deficits"]["FG_Friedman_FSG"]["spearman_p"])),
        ("exp47A_currier_cd_narrow_comma_word_deficit_spearman", "positive_claim", float(r47["47A_four_transcriber_narrow_space_verification"]["cross_alphabet_line_word_count_deficits"]["CD_Currier_1970s"]["spearman_p"])),
        ("exp47B_all_comma_fused_clear_dot_idioms_perm", "positive_claim", float(r47["47B_resegmentation_structural_survival"]["Regime_2_Maximal_All_Comma_Fusion"]["supra_domino_collocations"]["perm_p"])),
        ("exp48A_short_para_final_root_compression_vs_truncation_wilcoxon", "null_result", float(r48["48A_short_para_final_lines_compression_vs_truncation"]["wilcoxon_p"])),
        ("exp48A_short_para_final_terminal_m_closing_fisher", "positive_claim", float(r48["48A_short_para_final_lines_compression_vs_truncation"]["fisher_p_short_final_m_jump"])),
        ("exp48B_illustration_cutout_continuous_span_vs_dual_wilcoxon", "positive_claim", float(r48["48B_illustration_cutout_split_lines"]["wilcoxon_p"])),
        ("exp48B_pre_cutout_m_closing_fisher", "null_result", float(r48["48B_illustration_cutout_split_lines"]["fisher_p_pre_cutout_m_jump"])),
        ("exp48C_five_section_illustration_slot_specialization_perm", "positive_claim", float(r48["48C_illustration_regime_five_slot_variance"]["folio_permutation_p_total_specialization"])),
        ("exp50_ms408_lag2_skip1_root60_coupling_perm", "positive_claim", float(r50["Voynich_MS408_Real"]["lag2_skip1_root60_coupling"]["perm_p"])),
        ("exp50_ms408_lag3_skip2_root60_coupling_perm", "null_result", float(r50["Voynich_MS408_Real"]["lag3_skip2_root60_coupling"]["perm_p"])),
        ("exp50_ms408_early_to_late_slot_root60_perm", "null_result", float(r50["Voynich_MS408_Real"]["early_to_late_slot_root60_coupling"]["perm_p"])),
        ("exp52A_line_final_L1_vs_interior_paleo_doubt_fisher", "positive_claim", float(r52["52A_paleographic_doubt_anatomy"]["line_slot_doubt_pct"]["fisher_p_L1_vs_interior"])),
        ("exp52A_within_folio_top_vs_bottom_paleo_doubt_wilcoxon", "null_result", float(r52["52A_paleographic_doubt_anatomy"]["within_folio_top_vs_bottom_doubt"]["wilcoxon_p"])),
        ("exp52B_cross_line_morph_vs_paleo_indel_fisher", "positive_claim", float(r52["52B_transcriber_confusion_vs_morphological_d1"]["fisher_p_indel_vs_sub"])),
        ("exp53A_quire_n_prose_within_line_domino_perm", "positive_claim", float(r53["53A_quire_n_and_fros_protocol_conformance"]["quire_n_prose_within_line_domino"]["perm_p"])),
        ("exp53A_quire_n_prose_line_wrap_domino_reset_perm", "null_result", float(r53["53A_quire_n_and_fros_protocol_conformance"]["quire_n_prose_line_wrap_domino_reset"]["perm_p"])),
        ("exp53A_fros_map_face_within_locus_domino_perm", "positive_claim", float(r53["53A_quire_n_and_fros_protocol_conformance"]["fRos_map_streams_within_locus_domino"]["perm_p"])),
        ("exp53B_fros_map_face_top_vorlage_bridge_perm", "positive_claim", float(r53["53B_rosettes_cross_section_lexical_bridges"]["fRos_9circle_map_face_H4"]["perm_p_top_bridge"])),
        ("exp53B_quire_n_prose_top_vorlage_bridge_perm", "positive_claim", float(r53["53B_rosettes_cross_section_lexical_bridges"]["QuireN_surrounding_prose_panels_H2"]["perm_p_top_bridge"])),
        ("exp56A_zodiac_clockwise_adjacent_d1_priming_perm", "positive_claim", float(r56["56A_zodiac_nymph_labels_anatomy"]["clockwise_d1_perm_p"])),
        ("exp56A_zodiac_within_sign_stem_localization_perm", "null_result", float(r56["56A_zodiac_nymph_labels_anatomy"]["within_sign_stem_localization_perm_p"])),
        ("exp56B_pharma_lc_jars_vs_lf_plants_word_len_mw", "positive_claim", float(r56["56B_pharma_jar_vs_plant_and_label_classes"]["pharma_lc_jars_vs_lf_plants"]["mannwhitney_p_word_len"])),
        ("exp56B_pharma_lc_jars_vs_lf_plants_rl_ending_fisher", "positive_claim", float(r56["56B_pharma_jar_vs_plant_and_label_classes"]["pharma_lc_jars_vs_lf_plants"]["fisher_p_ends_r_or_l"])),
        ("exp57A_heldout_folio_vorlage_over_dialect_wilcoxon", "positive_claim", float(r57["57A_heldout_folio_stem_distribution_prediction"]["wilcoxon_p_vorlage_over_dialect"])),
        ("exp57A_heldout_folio_opposite_conjoint_bifolio_wilcoxon", "positive_claim", float(r57["57A_heldout_folio_stem_distribution_prediction"]["conjoint_bifolio_partner_subset"]["wilcoxon_p"])),
        ("exp57B_heldout_folio_generative_stack_M4_over_M0_wilcoxon", "positive_claim", float(r57["57B_heldout_folio_generative_word_stack"]["wilcoxon_p_M4_over_M0"])),
        ("exp58A_multimodal_herbal_naive_uncontrolled_mantel_perm", "exploratory", float(r58["58A_visual_to_lexical_mantel_hierarchy"]["16D_botanical_pigment_vector"]["Regime0_Naive_Uncontrolled"]["perm_p_one_sided_pos"])),
        ("exp58A_multimodal_herbal_cross_quire_controlled_mantel_perm", "null_result", float(r58["58A_visual_to_lexical_mantel_hierarchy"]["16D_botanical_pigment_vector"]["Regime2_CrossQuire_Dialect_Scribe_Quire_Stratified"]["perm_p_one_sided_pos"])),
        ("exp58B_multimodal_top20_pixel_twins_rare_stem_perm", "null_result", float(r58["58B_pixel_visual_twins_audit"]["perm_p_twins_gt_background"])),
        ("exp59A_multimodal_currier_ab_red_pigment_shift_mw", "positive_claim", float(r59["59A_currier_ab_herbal_palette_confound_audit"]["traits"]["red_crimson_pct"]["mannwhitney_p"])),
        ("exp59C_multimodal_quire13_balneo_pool_color_mantel_perm", "null_result", float(r59["59C_single_scribe_quire13_balneo_pool_mantel"]["perm_p"])),
        ("exp60A_ink_shape_cross_quire_mantel_perm", "null_result", float(r60["60A_paint_stripped_ink_shape_mantel"]["Regime2_CrossQuire_Dialect_Scribe_Quire_Stratified"]["perm_p_one_sided_pos"])),
        ("exp60B_horizontal_right_Lm1_weber_contrast_wilcoxon", "null_result", float(r60["60B_physical_text_ink_weber_contrast_and_gutter_audit"]["horizontal_right_Lm1_minus_mid_weber_pct"]["wilcoxon_p_two_sided"])),
        ("exp60B_vertical_bot_minus_top_weber_contrast_wilcoxon", "null_result", float(r60["60B_physical_text_ink_weber_contrast_and_gutter_audit"]["vertical_bottom_minus_top_weber_pct"]["wilcoxon_p_two_sided"])),
        ("exp61A_pharma_same_vs_cross_folio_lf_in_prose_perm", "null_result", float(r61["61A_pharma_label_to_prose_cooccurrence"]["same_vs_cross_folio_perm_p"])),
        ("exp61C_pharma_lofo_lc_vs_lf_role_auroc_perm", "positive_claim", float(r61["61C_lofo_cross_folio_lc_vs_lf_role_classifier"]["perm_p_auroc"])),
        ("exp62B_strict_loqo_quire_level_M4_over_M0_wilcoxon", "positive_claim", float(r62["62B_strict_leave_one_quire_out_group_cv"]["quire_level_wilcoxon_p_M4_over_M0"])),
        ("exp62B_strict_loqo_quire_level_domino_step_wilcoxon", "positive_claim", float(r62["62B_strict_leave_one_quire_out_group_cv"]["quire_level_wilcoxon_p_domino_step"])),
        ("exp64A_vertical_vs_distant_homoeoteleuton_eyeskip_fisher", "null_result", float(r64["64A_vertical_eyeskip_homoeoteleuton"]["Voynich_MS408_Real"]["fisher_p_vertical_vs_distant"])),
        ("exp64B_dittography_repeat_vs_paleo_doubt_depletion_fisher", "positive_claim", float(r64["64B_dittography_and_doubt_forensics"]["dittography_adjacent_exact_repeats"]["fisher_p"])),
        ("exp64B_doubtful_word_vertical_suffix_echo_depletion_fisher", "positive_claim", float(r64["64B_dittography_and_doubt_forensics"]["vertical_above_2char_suffix_echo_on_doubtful_words"]["fisher_p"])),
        ("exp65_zero_width_leakage_line_sync_validation_spearman", "positive_claim", float(r65["65_sync_validation"]["validated_lines_spearman_p"])),
        ("exp65A_mid_para_m_vs_non_m_physical_margin_slack_wilcoxon", "null_result", float(r65["65A_m_shortening_vs_physical_margin"]["wilcoxon_p_within_folio_slack"])),
        ("exp65A_wide_open_slack_m_word_shortening_mw", "positive_claim", float(r65["65A_m_shortening_vs_physical_margin"]["mw_p_wide_slack_m_shorter"])),
        ("exp65B_late_narrow_comma_vs_physical_margin_slack_wilcoxon", "null_result", float(r65["65B_late_narrow_comma_vs_margin_squeeze"]["wilcoxon_p_within_folio_comma_tighter"])),
        ("exp66B_ms408_cross_section_stem_pair_transfer_perm", "null_result", float(r66["66B_cross_section_tiebreaker_and_inverse_hmm"]["cross_section_nonadjacent_pair_transfer_blind"]["Voynich_MS408_Real"]["perm_p"])),
        ("exp66B_posctrl_global_ledger_cross_section_pair_perm", "positive_claim", float(r66["66B_cross_section_tiebreaker_and_inverse_hmm"]["cross_section_nonadjacent_pair_transfer_blind"]["Control_Global_CrossSection_Ledger"]["perm_p"])),
        ("exp66B_ms408_unsupervised_hmm_blind_slot_monotonicity_spearman", "positive_claim", float(r66["66B_cross_section_tiebreaker_and_inverse_hmm"]["unsupervised_k6_baum_welch_hmm_blind"]["Voynich_MS408_Real"]["blind_viterbi_slot_monotonicity_p"])),
        ("exp67A_blind_odd_to_even_quire_functional_role_slot_perm", "positive_claim", float(r67["67A_blind_odd_to_even_quire_functional_roles"]["blind_stem_position_perm_p"])),
        ("exp67B_zl_vs_friedman_fg_token_role_concordance_spearman", "positive_claim", float(r67["67B_four_transcriber_multi_alphabet_role_stability"]["pairwise_comparisons"]["ZL_EVA__vs__FG_Friedman_FSG"]["token_role_spearman_p"])),
        ("exp68A_dinov2_whole_leaf_cross_quire_mantel_perm", "null_result", float(r68["68A_dinov2_herbal_whole_and_part_crop_mantel"]["views"]["whole_illustration"]["regime2_cross_quire_same_dialect_scribe"]["perm_p_one_sided_pos"])),
        ("exp68A_dinov2_root_crop_layout_partial_cross_quire_mantel_perm", "positive_claim", float(r68["68A_dinov2_herbal_whole_and_part_crop_mantel"]["views"]["root_rhizome_crop"]["regime2_partial_controlling_textlen_and_illust_area"]["perm_p_one_sided_pos"])),
        ("exp68A_dinov2_foliage_crop_layout_partial_cross_quire_mantel_perm", "positive_claim", float(r68["68A_dinov2_herbal_whole_and_part_crop_mantel"]["views"]["foliage_leaf_crop"]["regime2_partial_controlling_textlen_and_illust_area"]["perm_p_one_sided_pos"])),
        ("exp68B_dinov2_canopy_twins_rare_stem_jaccard_perm", "positive_claim", float(r68["68B_dinov2_visual_twins_and_page_clustered_pharma"]["herbal_top20_same_ds_nonconjoint_twins"]["canopy_blossom_crop"]["perm_p_one_sided_pos"])),
        ("exp68B_pharma_page_clustered_dinov2_vs_lf_label_perm", "null_result", float(r68["68B_dinov2_visual_twins_and_page_clustered_pharma"]["pharma_15_tiers_page_clustered_audit"]["page_clustered_exact_5fact_perm_p"])),
        ("exp69A_grayscale_root_layout_partial_cross_quire_mantel_perm", "positive_claim", float(r69["69A_grayscale_hue_stripped_dinov2_mantel"]["root_gray_dinov2"]["layout_partial_cross_quire"]["perm_p_one_sided_pos"])),
        ("exp69A_texterased_gray_foliage_layout_partial_mantel_perm", "positive_claim", float(r69["69A_grayscale_hue_stripped_dinov2_mantel"]["foliage_texterased_gray_dinov2"]["layout_partial_cross_quire"]["perm_p_one_sided_pos"])),
        ("exp69B_grayscale_root_vs_R3_R4_nominals_mantel_perm", "null_result", float(r69["69B_role_separated_multimodal_bridging"]["root_gray_vs_R3_R4_nominals"]["perm_p_one_sided_pos"])),
        ("exp69C_strict_loqo_within_quire_visual_stem_retrieval_wilcoxon", "null_result", float(r69["69C_strict_loqo_visual_to_stem_blind_prediction"]["wilcoxon_p_greater"])),
        ("exp70A_loso_unseen_scribe1_role_transfer_perm", "positive_claim", float(r70["70A_leave_one_scribe_out_role_transfer"]["per_scribe"]["Scribe_1"]["perm_p_3000x"])),
        ("exp70A_loso_unseen_scribe2_role_transfer_perm", "positive_claim", float(r70["70A_leave_one_scribe_out_role_transfer"]["per_scribe"]["Scribe_2"]["perm_p_3000x"])),
        ("exp70A_loso_unseen_scribe5_role_transfer_perm", "positive_claim", float(r70["70A_leave_one_scribe_out_role_transfer"]["per_scribe"]["Scribe_5"]["perm_p_3000x"])),
        ("exp70B_unclustered_kfree_odd_to_even_stem_pos_spearman", "positive_claim", float(r70["70B_zero_5slot_assumption_and_rare_stem_audit"]["unclustered_continuous_odd_to_even"]["spearman_p"])),
        ("exp70B_top50_deleted_blind_even_role_pos_spearman", "positive_claim", float(r70["70B_zero_5slot_assumption_and_rare_stem_audit"]["top50_frequent_stems_deleted_blind_even"]["role_spearman_p"])),
        ("exp71B_late_paleo_doubt_vs_physical_margin_slack_wilcoxon", "null_result", float(r71["71_validated_synced_pages_r_ge_040"]["doubt_axis"]["wilcoxon_p_within_folio_late_doubt_tighter"])),
        ("exp71C_terminal_mg_flourish_L1_paleo_doubt_enrichment_fisher", "positive_claim", float(r71["71C_terminal_mg_flourish_vs_margin_resolution"]["fisher_p_mg_vs_other_L1"])),
        ("exp73_zeroshot_oov_peeled_stem_pos_perm", "positive_claim", float(r73["Voynich_MS408_Peeled_Stems"]["oov_perm_p_5000x"])),
        ("exp73_zeroshot_oov_raw_word_pos_perm", "positive_claim", float(r73["Voynich_MS408_Raw_Surface_Words"]["oov_perm_p_5000x"])),
        ("exp73_arbitrary_spelling_codebook_oov_null", "null_result", float(r73["Control_Arbitrary_Spelling_Codebook"]["oov_perm_p_5000x"])),
        ("exp73_cipher_gate18_ledger_oov_null", "null_result", float(r73["Cipher_Gate18_Lossless_Ledger_Peeled"]["oov_perm_p_5000x"])),
        ("exp74A_currier_A_to_B_stem_role_transfer_perm", "positive_claim", float(r74["74A_cross_dialect_currier_ab_and_lag2_twins"]["Currier_A_to_B_shared_stems"]["perm_p_5000x"])),
        ("exp74A_pure_lag2_bijective_ab_twins_pos_spearman", "positive_claim", float(r74["74A_cross_dialect_currier_ab_and_lag2_twins"]["pure_lag2_bijective_45pair_twins"]["analytic_p"])),
        ("exp74B_loseco_heldout_balneo_role_perm", "positive_claim", float(r74["74B_leave_one_section_out_genre_invariance"]["per_heldout_section"]["Balneological_I_B"]["perm_p_5000x"])),
        ("exp74C_circular_ring_clockwise_prose_slope_null", "null_result", float(r74["74C_circular_rings_without_page_margins"]["clockwise_pos_vs_prose_role_p"])),
        ("exp74C_circular_ring_nominal_register_shift_mw", "positive_claim", float(r74["74C_circular_rings_without_page_margins"]["mw_p_ring_late_nominal_shift_gt_prose"])),
        ("exp75A_withheld_label_L_share_across_gmm_clusters_kruskal", "positive_claim", float(r75["75A_model_free_stem_vector_taxonomy"]["out_of_view_external_validation"]["withheld_label_L_share_kruskal_p"])),
        ("exp75A_withheld_section_hhi_across_gmm_clusters_null", "null_result", float(r75["75A_model_free_stem_vector_taxonomy"]["out_of_view_external_validation"]["withheld_section_HHI_kruskal_p"])),
        ("exp76A_verbatim_celsus_latin_prose_split_pos_null", "null_result", float(next(x["split_half_stem_pos_p"] for x in r76["76A_verbatim_historical_corpora_comparison"] if x["corpus"] == "Verbatim_Celsus_DeMedicina_Latin"))),
        ("exp77B_quire20_lsa_720perm_winners_curse_corrected_null", "null_result", float(r77["77B_exhaustive_lsa_singulion_reordering_and_winners_curse"]["Quire20_Starred_6Bifolia_720Perms"]["winners_curse_corrected_perm_p"])),
        ("exp77B_quire20_split_vocab_perm_landscape_spearman", "positive_claim", float(r77["77B_exhaustive_lsa_singulion_reordering_and_winners_curse"]["Quire20_Starred_6Bifolia_720Perms"]["split_vocab_perm_landscape_p"])),
        ("exp77C_lobo_52bifolia_token_role_perm", "positive_claim", float(r77["77C_conjoint_continuity_and_lobo_role_invariance"]["lobo_all_52_bifolia"]["quire_or_bifolium_signflip_perm_p_5000x"])),
        ("exp77C_lobo_within_scribe1_herbal_role_perm", "positive_claim", float(r77["77C_conjoint_continuity_and_lobo_role_invariance"]["lobo_within_scribe1_herbal_A"]["quire_or_bifolium_signflip_perm_p_5000x"])),
        ("exp77C_lobo_within_scribe3_starred_role_perm", "positive_claim", float(r77["77C_conjoint_continuity_and_lobo_role_invariance"]["lobo_within_scribe3_starred_B"]["quire_or_bifolium_signflip_perm_p_5000x"])),
        ("exp79B_blind_even_quire_char_perplexity_slot_domino_wilcoxon", "positive_claim", float(r79["79B_gate_free_heldout_perplexity_and_mdl"]["Voynich_MS408_BlindEvenQuires"]["quire_wilcoxon_p_LM2_over_LM0"])),
        ("exp79B_celsus_latin_wrapped_char_perplexity_slot_domino_null", "null_result", float(r79["79B_gate_free_heldout_perplexity_and_mdl"]["Verbatim_Celsus_Latin_Wrapped"]["quire_wilcoxon_p_LM2_over_LM0"])),
        ("exp80A_same_pos_terminal_substitutability_jsd_mw", "positive_claim", float(r80["80A_lexicon_stability_polysemy_and_substitutability"]["substitutability_same_pos_test"]["mw_less_p"])),
        ("exp80B_minimal_8rule_mental_checklist_peeled_oov_perm", "positive_claim", float(r80["80B_minimal_oov_spelling_rules"]["peeled_oov_stems"]["integer_8rule_perm_p_5000x"])),
        ("exp80B_minimal_8rule_mental_checklist_raw_oov_perm", "positive_claim", float(r80["80B_minimal_oov_spelling_rules"]["raw_oov_words"]["integer_8rule_perm_p_5000x"])),
        ("exp81A_quire20_rare_stem_topic_landscape_spearman", "positive_claim", float(r81["81A_rare_stem_topic_drift"]["top_vs_bottom_half_p"])),
        ("exp81B_quire20_scribe3_orthographic_habit_landscape_spearman", "positive_claim", float(r81["81B_scribe3_orthographic_habit_drift"]["top_vs_bottom_half_p"])),
        ("exp81C_quire20_topic_vs_orthography_cross_view_spearman", "positive_claim", float(r81["81C_topic_vs_orthography_cross_view_alignment"]["landscape_720perm_p"])),
        ("exp82A_celsus_to_ms408_blind_even_5node_graph_exact_120perm", "positive_claim", float(r82["82A_celsus_pharmacopoeia_procedural_graph_alignment"]["exact_120perm_p_blind_even"])),
        ("exp82B_blind_loqo_botanical_part_to_gmm_cluster_fdr_null", "null_result", float(r82["82B_blind_loqo_botanical_part_to_stem_cluster"]["min_bh_fdr_q_across_9_clusters"])),
        ("exp82C_top5_gold_anchor_blind_even_label_L_enrichment_perm", "positive_claim", float(r82["82C_preregistered_one_root_and_top5_anchor_challenge"]["top5_pooled_blind_even_L_perm_p"])),
        ("exp82C_one_root_ary_blind_even_visual_scan_null", "null_result", float(r82["82C_preregistered_one_root_and_top5_anchor_challenge"]["candidates"][0]["blind_even_visual_one_sided_perm_p"])),
        ("exp83B_macer_floridus_11c_marginal_pmi_graph_120perm", "positive_claim", float(r83["corpora"]["Macer_Floridus_DeViribusHerbarum_11c"]["marginal_controlled_pmi_exact_p"])),
        ("exp83B_latin_pharma_vs_negctrl_pmi_mw", "positive_claim", float(r83["group_comparison"]["mw_p_latin_pharma_pmi_gt_negctrl"])),
        ("exp83B_vitruvius_architecture_pmi_negctrl_null", "null_result", float(r83["corpora"]["Vitruvius_DeArchitectura_LiberII_NegCtrl"]["marginal_controlled_pmi_exact_p"])),
        ("exp85A_scribe2_quire13_orthographic_habit_landscape_spearman", "positive_claim", float(r85["85A_cross_scribe_singulion_drift"]["Scribe2_Quire13_Balneological_5Sing"]["habit_top_vs_bot_p"])),
        ("exp85A_scribe1_herbal_early_orthographic_habit_landscape_spearman", "positive_claim", float(r85["85A_cross_scribe_singulion_drift"]["Scribe1_HerbalA_EarlyQuires_6Sing"]["habit_top_vs_bot_p"])),
        ("exp85B_blind_loqo_visual_archetype_stem_gain_null", "null_result", float(r85["85B_inverse_visual_archetype_loqo"]["wilcoxon_p_greater"])),
        ("exp85B_herbal_110stems_visual_root_stratified_fdr_null", "null_result", float(r85["85B_inverse_visual_archetype_loqo"]["min_bh_fdr_q"])),
        ("exp86B_same_slot_coda_context_substitutability_mw", "positive_claim", float(r86["86B_same_slot_bilateral_substitutability"]["mw_p_same_coda_lt_diff_coda"])),
        ("exp86B_currier_ab_pairwise_substitutability_spearman", "positive_claim", float(r86["86B_same_slot_bilateral_substitutability"]["currier_ab_substitutability_p"])),
        ("exp87_loqo_folio_5role_mix_codicological_wilcoxon", "positive_claim", float(r87["T1_functional_5role_mix"]["wilcoxon_p_m2_vs_m0"])),
        ("exp87_loqo_folio_k9_cluster_mix_codicological_wilcoxon", "positive_claim", float(r87["T3_k9_cluster_mixture"]["wilcoxon_p_m2_vs_m0"])),
        ("exp87_loqo_folio_visual_scan_content_stem_gain_null", "null_result", float(r87["T4_rare_medium_content_stems_250d"]["wilcoxon_p_visual_scan_gain"])),
        ("exp89A_currier_ab_orthographic_minimal_pair_allomorph_null", "null_result", float(r89["89A_cross_dialect_allomorph_twins"]["mw_p_near_gt_far"])),
        ("exp89B_multidomain_diagram_label_prose_slot_dispersion_null", "null_result", float(r89["89B_diagram_label_multiplicity"]["mw_p_two_sided_pos_std"])),
        ("exp90A_procedural_role_graph_vs_surface_bigram_even_quires_wilcoxon", "positive_claim", float(r90["even_quire_comparisons"]["M3_vs_M1_wilcoxon_p"])),
        ("exp90A_procedural_role_graph_vs_static_slot_even_quires_wilcoxon", "positive_claim", float(r90["even_quire_comparisons"]["M3_vs_M2_wilcoxon_p"])),
        ("exp91A_macer_hard_frozen_exp82_bijection_120perm", "positive_claim", float(r91["91A_three_regime_bijection_and_chapter_bootstrap"]["corpora"]["Macer_Floridus_DeViribusHerbarum_11c"]["tier1_exact_120perm_p"])),
        ("exp91A_macer_leave_one_corpus_out_loco_120perm", "positive_claim", float(r91["91A_three_regime_bijection_and_chapter_bootstrap"]["corpora"]["Macer_Floridus_DeViribusHerbarum_11c"]["tier2_loco_exact_120perm_p"])),
        ("exp92A_astro_zodiac_labels_8rule_prose_system_mw", "positive_claim", float(r92["92A_label_vs_prose_system_equivalence"]["AstroZodiac_Label_LzLa"]["mw_p_8rule_gt_prose_mean"])),
        ("exp92B_ary_vs_aly_line_final_fisher", "positive_claim", float(r92["92B_ary_vs_aly_grammatical_separation"]["fisher_p_line_final_ary_vs_aly"])),
        ("exp92B_ary_vs_aly_bilateral_ctx_perm", "positive_claim", float(r92["92B_ary_vs_aly_grammatical_separation"]["bilateral_ctx_perm_p"])),
        ("exp93A_scribe1_global_21singulion_seriation_null", "null_result", float(r93["93A_scribe1_21singulion_spectral_seriation"]["top_vs_bottom_perm_p_5000x"])),
        ("exp93B_heldout_visual_twins_rare_stem_null", "null_result", float(r93["93B_heldout_visual_twins_rare_stem_test"]["mw_p_twins_gt_nontwins"])),
        ("exp94A_pure_interior_m_free_oov_ridge_perm", "positive_claim", float(r94["94A_pure_interior_m_free_omp_sparsity"]["Voynich_MS408_PureInterior_NoMG"]["full_ridge_perm_p_5000x"])),
        ("exp94B_oov_substem_to_section_pos_controlled_spearman", "positive_claim", float(r94["94B_substem_domain_vs_slot_and_contrastive_pairs"]["oov_substem_to_section_p"])),
        ("exp95A_blind_odd_communities_on_even_network_perm", "positive_claim", float(r95["95A_scribe_controlled_569stem_network"]["blind_even_modularity_perm_p"])),
        ("exp96A_zodiac_within_sign_lz_repeat_null", "null_result", float(r96["96A_zodiac_medallion_anchor_audit"]["within_sign_perm_p_5000x"])),
        ("exp96B_ary_zodiac_month_sequence_null", "null_result", float(r96["96B_astro_5hypothesis_test_ary_aly"]["ary"]["zodiac_month_p"])),
        ("exp97A_viterbi_subclause_reset_comma_null", "null_result", float(r97["97A_blind_even_viterbi_subclause_architecture"]["fisher_p_comma_at_reset"])),
        ("exp98A_folio_clustered_line_final_m_step_wilcoxon", "positive_claim", float(r98["98A_clustered_inference_and_M1000_rdof_audit"]["claims"][1]["clustered_raw_p"])),
        ("exp101A_blind_even_quire_ary_vs_aly_eos_fisher", "positive_claim", float(r101["101A_blind_even_quire_ary_vs_aly_prediction"]["even_prose_eos_fisher_p"])),
        ("exp101A_midline_ary_post_reset_null", "null_result", float(r101["101A_blind_even_quire_ary_vs_aly_prediction"]["midline_post_reset_mw_p"])),
        ("exp101B_apicius_recipe_closer_vs_ingredient_eos_fisher", "positive_claim", float(r101["101B_medieval_terminator_parallel"]["apicius_fisher_p"])),
        ("exp102A_axis1_slot_zeroshot_oov_spearman", "positive_claim", float(r102["102A_orthogonal_2d_substem_decomposition"]["axis1_slot_oov_p"])),
        ("exp102A_axis2_domain_orth_pos_dialect_controlled_oov_perm", "positive_claim", float(r102["102A_orthogonal_2d_substem_decomposition"]["axis2_domain_perm_p_5000x"])),
        ("exp102B_odd_to_even_569stem_context_persistence_spearman", "positive_claim", float(r102["102B_differential_569stem_meaning_taxonomy"]["odd_to_even_context_similarity_p"])),
        ("exp103A_pharma_intrapage_band_specificity_null", "null_result", float(r103["103A_pharma_local_horizontal_band_correspondence"]["intrapage_band_specificity_perm_p"])),
        ("exp103B_rosettes_9disc_planar_mantel_null", "null_result", float(r103["103B_rosettes_9disc_and_balneo_topology"]["rosette_mantel_perm_p_5000x"])),
        ("exp103B_balneo_quire13_nymph_same_page_null", "null_result", float(r103["103B_rosettes_9disc_and_balneo_topology"]["balneo_same_page_perm_p_5000x"])),
        ("exp104A_petersen_stolfi_plant_twins_rare_jaccard_null", "null_result", float(r104["104A_petersen_stolfi_botanical_twins_rosetta_test"]["perm_p_rare_jaccard_5000x"])),
        ("exp104B_deconfounded_nonstart_clock_sector_null", "null_result", float(r104["104B_circular_diagram_clock_cardinal_alignment"]["deconfounded_nonstart_rotation_perm_p_2000x"])),
        ("exp105A_altered_vs_clean_surprisal_per_char_mw", "positive_claim", float(r105["105A_surprisal_vs_palaeographic_hesitation"]["mw_p_altered_gt_clean"])),
        ("exp105A_clean_predecessor_before_alteration_mw", "positive_claim", float(r105["105A_surprisal_vs_palaeographic_hesitation"]["mw_p_clean_predecessor_before_alter"])),
        ("exp105A_comma_len45_matched_bpc_null", "null_result", float(r105["105A_surprisal_vs_palaeographic_hesitation"]["mw_p_comma_len45_bpc_lt_dot"])),
        ("exp105A_right_margin_slack_vs_final_surprisal_spearman", "positive_claim", float(r105["105A_surprisal_vs_palaeographic_hesitation"]["right_margin_vs_final_surprisal_p"])),
        ("exp105B_blind_even_d1_slot_inflection_concordance_binom", "positive_claim", float(r105["105B_scribe_d1_near_duplicate_forensics"]["blind_even_quire_d1_binom_p"])),
        ("exp107B_published_botanical_id_macer_propagation_null", "null_result", float(r107["107B_published_botanical_id_propagation_test"]["mantel_perm_p_5000x"])),
        ("exp109B_primitive_bpe35_oov_ridge_perm", "positive_claim", float(r109["109B_primitive_glyph_bpe35_structural_invariance"]["primitive_oov_perm_p_5000x"])),
        ("exp110A_ink_dip_at_viterbi_reset_null", "null_result", float(r110["110A_validated_sync_pages_ink_dip_audit"]["page_clustered_perm_p_dip_at_reset"])),
        ("exp110A_ink_dip_elevated_m3_surprisal_page_clustered_perm", "positive_claim", float(r110["110A_validated_sync_pages_ink_dip_audit"]["page_clustered_perm_p_dip_surprisal"])),
        ("exp111A_blind_organ_counts_vs_tokens_null", "null_result", float(r111["111A_blind_herbal_organ_counts"]["total_organ_count_vs_tokens_p"])),
        ("exp111B_close_wrap_layout_vs_words_per_line_spearman", "positive_claim", float(r111["111B_page_layout_geometry"]["close_wrap_vs_words_per_line_p"])),
        ("exp112A_zodiac_30day_nymph_slot_alignment_null", "null_result", float(r112["112A_zodiac_30day_nymph_slot_alignment"]["circular_shift_perm_p_3000x"])),
        ("exp112B_countable_elements_vs_label_ttr_spearman", "positive_claim", float(r112["112B_countable_diagram_elements_vs_labels"]["element_count_vs_ttr_p"])),
        ("exp114A_scribe1_vorlage_line_width_periodicity_null", "null_result", float(r114["114A_vorlage_line_width_periodicity"]["Scribe_1"]["max_lag_corrected_perm_p"])),
        ("exp115A_transformer_cache_advantage_mw", "positive_claim", float(r115["115A_transformer_vs_m3_residual_anatomy"]["mw_p_transformer_cache_advantage"])),
        ("exp115A_transformer_prevline_d1_echo_mw", "positive_claim", float(r115["115A_transformer_vs_m3_residual_anatomy"]["mw_p_transformer_prevline_d1_echo_advantage"])),
        ("exp116A_within_subclause_renyi2_arrow_perm", "positive_claim", float(r116["116A_within_subclause_renyi2_arrow"]["MS408_BlindEven_IntraSubclause"]["perm_p_two_sided"])),
        ("exp116A_viterbi_on_reversed_selection_bias_null", "null_result", float(r116["116A_within_subclause_renyi2_arrow"]["SelectionBiasCtrl_ViterbiOnTimeReversedEven"]["perm_p_two_sided"])),
        ("exp116B_within_subclause_markov_arrow_wilcoxon", "positive_claim", float(r116["116B_exact_markov_directional_ce"]["MS408_IntraSubclause"]["folio_clustered_wilcoxon_p"])),
        ("exp119A_m3_plus_folio_cache_closure_wilcoxon", "positive_claim", float(r119["119A_m3_plus_folio_cache_closure"]["quire_wilcoxon_p"])),
        ("exp120A_cache_masked_first_occ_slot_spearman", "positive_claim", float(r120["120A_cache_masked_role_transfer"]["first_occurrence_slot_p"])),
        ("exp120C_cache_masked_oov_ridge_perm", "positive_claim", float(r120["120C_cache_masked_oov_ridge"]["perm_p_3000x"])),
        ("exp121B_non_circular_post_m_reset_null", "null_result", float(r121["121B_line_interior_clause_final_terminators"]["non_circular_post_m_reset_mw_p"])),
        ("exp122_proposal_a_latin_romance_glossary_null", "null_result", float(r122["screened_glossary_proposals"]["ProposalA_LatinRomance_FunctionAndHerbal_Glosses"]["relational_perm_p"])),
        ("exp124A_dinov2_zero_text_loqo_5scribe_perm", "positive_claim", float(r124["124A_zero_text_loqo_5scribe_classification"]["quire_perm_p_3000x"])),
        ("exp124B_dinov2_ink_vs_eva_lexical_mantel_perm", "positive_claim", float(r124["124B_handwriting_vs_lexical_mantel"]["all_prose_mantel_p_2000x"])),
        ("exp124B_dinov2_within_scribe1_herbal_mantel_null", "null_result", float(r124["124B_handwriting_vs_lexical_mantel"]["within_scribe1_herbal_mantel_p_2000x"])),
        ("exp125_global_first_occ_peeled_oov_perm", "positive_claim", float(r125["strict_global_first_occurrence_peeled_oov"]["perm_p_3000x"])),
        ("exp125_global_first_occ_raw_oov_perm", "positive_claim", float(r125["strict_global_first_occurrence_raw_oov"]["perm_p_3000x"])),
        ("exp126A_lexical_cache_line_lag_decay_spearman", "positive_claim", float(r126["126A_within_folio_line_lag_decay"]["decay_spearman_p"])),
        ("exp127A_counterfactual_coda_gt_core_slot_wilcoxon", "positive_claim", float(r127["127A_counterfactual_oov_mutation"]["wilcoxon_p_coda_gt_core_on_slot"])),
        ("exp129A_zero_eva_k40_inline_domino_perm", "positive_claim", float(r129["129A_zero_eva_dinov2_visual_glyphs"]["quantization"]["K=40"]["within_line_perm_p"])),
        ("exp129A_zero_eva_k40_line_wrap_reset_null", "null_result", float(r129["129A_zero_eva_dinov2_visual_glyphs"]["quantization"]["K=40"]["line_wrap_perm_p"])),
        ("exp129B_pure_textband_only_loqo_5scribe_null", "null_result", float(r129["129B_pure_textband_only_loqo_5scribe"]["quire_perm_p_3000x"])),
        ("exp132_dinov2_canopy_unsupervised_twins_perm", "positive_claim", float(r132["132_unsupervised_dinov2_botanical_twins"]["canopy"]["perm_p_5000x"])),
        ("exp132_dinov2_foliage_texterased_gray_twins_null", "null_result", float(r132["132_unsupervised_dinov2_botanical_twins"]["foliage_texterased_gray"]["perm_p_5000x"])),
        ("exp133A_residual_same_slot_currierB_semantic_node_mantel", "positive_claim", float(r133["133A_position_dialect_controlled_residual_semantic_persistence"]["stem_node_mantel_perm_p_2000x"])),
        ("exp134A_ms408_blind_em_decipherment_rel_null", "null_result", float(r134["134A_constrained_em_decipherment_attempt"]["Real_MS408_BlindEven_vs_Macer_k30"]["relational_perm_p"])),
        ("exp135A_binarized_zero_eva_inline_domino_perm", "positive_claim", float(r135["135_binarized_zero_eva_visual_grammar"]["within_line_perm_p"])),
        ("exp135A_binarized_zero_eva_line_wrap_reset_null", "null_result", float(r135["135_binarized_zero_eva_visual_grammar"]["line_wrap_perm_p"])),
        ("exp135B_binarized_zero_eva_visual_slot_spearman", "positive_claim", float(r135["135_binarized_zero_eva_visual_grammar"]["visual_slot_all_even_p"])),
        ("exp138A_scribe1_herbal_pigment_palette_fdr_null", "null_result", float(r138["138A_scribe1_herbal_pigment_palette_audit"]["min_bh_fdr_q"])),
        ("exp139A_inductive_zero_eva_k40_inline_perm", "positive_claim", float(r139["139_strictly_inductive_zero_eva"]["inductive_quantization"]["K=40"]["even_inline_perm_p"])),
        ("exp139A_inductive_zero_eva_k40_wrap_reset_null", "null_result", float(r139["139_strictly_inductive_zero_eva"]["inductive_quantization"]["K=40"]["even_wrap_perm_p"])),
        ("exp139B_inductive_zero_eva_k40_slot_all_spearman", "positive_claim", float(r139["139_strictly_inductive_zero_eva"]["inductive_quantization"]["K=40"]["inductive_slot_all_p"])),
        ("exp144A_section_hapax_partial_beyond_len_dialect", "positive_claim", float(r144["144A_folio_hapax_taxonomy_and_blind_predictability"]["section_partial_p"])),
        ("exp146A_pure_slot_free_axis1_even_energy_perm", "positive_claim", max(float(r146["146A_slot_orthogonalized_pure_topic_axes"]["pure_axis_1"]["even_fixed_axis_perm_p"]), 1.0 / 1001.0)),
        ("exp146A_pure_slot_free_axis2_herbal_vs_recipes_mw", "positive_claim", float(r146["146A_slot_orthogonalized_pure_topic_axes"]["pure_axis_2"]["blind_even_herbal_b_vs_recipes_p"])),
        ("exp148_inductive_zero_eva_cache_lag1_gt_cross_null", "null_result", float(r148["p_lag1_gt_cross_folio"])),
        ("exp149B_oov_morph_to_known_neighbor_context_null", "null_result", float(r149["149B_oov_hapax_contextual_cluster_prediction"]["oov_morph_to_known_neighbor_context_p"])),
        ("exp150B_currierA_pure_slot_free_axis1_even_energy_perm", "positive_claim", float(r150["150B_currier_a_pure_topic_axes"]["currierA_pure_axis_1"]["even_energy_perm_p"])),
        ("exp150B_currierA_pure_slot_free_axis2_even_energy_perm", "positive_claim", float(r150["150B_currier_a_pure_topic_axes"]["currierA_pure_axis_2"]["even_energy_perm_p"])),
        ("exp153_clip_grayscale_locked_test_perm_null", "null_result", float(r153["gray_locked_all_perm_p"])),
        ("exp158B_p0_paragraph_header_section_vs_interior_null", "null_result", float(r158["158B_p0_paragraph_header_functional_test"]["section_header_vs_interior_fisher_p"])),
        ("exp158C_unsupervised_latent_roles_k8_A_to_B_spearman", "positive_claim", float(r158["158C_unsupervised_latent_roles_A_to_B_sweep"]["K=8"]["p_value"])),
        ("exp159A_5fold_quire_clip_all136_grayscale_perm", "positive_claim", float(r159["159A_stratified_5fold_quire_clip"]["all_136_grayscale"]["perm_p"])),
        ("exp159A_5fold_quire_clip_scribe1_only_grayscale_null", "null_result", float(r159["scribe1_gray_clip_perm_p"])),
        ("exp159B_diagram_topology_nodes_vs_prose_ttr_null", "null_result", float(r159["159B_diagram_structural_topology_alignment"]["diagram_node_count_vs_fixed30_prose_ttr_p"])),
        ("exp163_quire20_msa_blind_vs_wrong_cluster_perm", "positive_claim", float(r163["blind_heldout_validation"]["perm_p_over_wrong_cluster"])),
        ("exp163_quire20_line_msa_vs_within_line_shuffle_perm", "positive_claim", float(r163["line_level_msa_contrast"]["perm_p_over_within_line_shuffle"])),
        ("exp163_quire20_para_msa_vs_within_para_shuffle_null", "null_result", float(r163["blind_heldout_validation"]["perm_p_over_within_para_shuffle"])),
        ("exp165A_zodiac_ring_vs_label_lofo_auroc_perm", "positive_claim", float(r165["165A_zodiac_and_rosettes_confound_controlled"]["zodiac_ring_vs_label_lofo"]["perm_p_1000x"])),
        ("exp165A_rosettes_within_locus_cohesion_null", "null_result", float(r165["165A_zodiac_and_rosettes_confound_controlled"]["rosettes_fRos_within_locus_cohesion"]["perm_p_500x"])),
        ("exp168_within_stratum_ink_optics_vs_vocab_null", "null_result", float(r168["within_stratum_ink_vs_vocab_p"])),
        ("exp168_conjoint_bifolio_ink_unity_null", "null_result", float(r168["conjoint_ink_unity_mw_p"])),
        ("exp170A_rosettes_centralization_vs_erdos_renyi_perm", "positive_claim", float(r170["rosettes_centralization_vs_er_p"])),
        ("exp170C_rosettes_graph_degree_vs_wordlen_null", "null_result", float(r170["graph_degree_vs_wordlen_p"])),
        ("exp171_torus_grid_harmonic_vs_uniform_perm", "positive_claim", float(r171["ms408_grid_perm_p"])),
        ("exp171_torus_axis2_vs_wordlen_perm", "positive_claim", float(r171["ms408_strongest_axis_p"])),
        ("exp172_noneq_entropy_production_sigma_perm", "positive_claim", float(r172["ms408_sigma_perm_p"])),
        ("exp174_rosettes_4panel_half_unfold_coherence_perm", "positive_claim", float(r174["p_4panel_2x2_gt_null"])),
        ("exp177A_facing_opening_debit_credit_conservation_null", "null_result", float(r177["facing_opening_min_conservation_p"])),
        ("exp177C_line_level_sub_poisson_quota_null", "null_result", float(r177["ms408_m_ary_sub_poisson_p"])),
        ("exp179B_inter_transcriber_zl_vs_it_ecc_binom", "positive_claim", float(r179["headline_metrics"]["inter_transcriber_zl_vs_it_binom_p"])),
        ("exp181_parchment_recto_verso_perm", "positive_claim", float(r181["headline_metrics"]["recto_verso_perm_p"])),
        ("exp181_parchment_conjoint_bifolio_within_quire_perm", "positive_claim", float(r181["headline_metrics"]["conjoint_bifolio_within_quire_perm_p"])),
        ("exp181_parchment_batch_vs_currier_nmi_perm", "positive_claim", float(r181["headline_metrics"]["batch_vs_currier_perm_p"])),
        ("exp182B_simple_gallows_para_start_z", "positive_claim", float(r182["182B_antenore_voynich_toolkit_replication"]["simple_gallows_tkpf"]["p_value"])),
        ("exp182C_zodiac_clockwise_sigla_null", "null_result", float(r182["headline_metrics"]["zodiac_clockwise_sigla_perm_p"])),
        ("exp183A_parchment_rv_leaf_block_perm", "positive_claim", float(r183["headline_metrics"]["rv_leaf_block_p"])),
        ("exp183A_parchment_conjoint_leaf_block_perm", "positive_claim", float(r183["headline_metrics"]["conjoint_leaf_block_p"])),
        ("exp183A_parchment_grayscale6d_conjoint_leaf_block_perm", "positive_claim", float(r183["headline_metrics"]["grayscale_6d_conjoint_leaf_block_p"])),
        ("exp183C_cross_quire_skin_vs_lex_mantel_null", "null_result", float(r183["headline_metrics"]["cross_quire_skin_vs_lex_p"])),
        ("exp184A_facing_page_mirror_offset_block_perm", "positive_claim", float(r184["headline_metrics"]["mirror_offset_block_p"])),
        ("exp184B_all_folios_paint_over_ink_null", "null_result", float(r184["headline_metrics"]["paint_over_ink_perm_p"])),
        ("exp186_ghost_codex_global_facing_block_perm", "positive_claim", float(r186["headline_metrics"]["global_block_perm_p"])),
        ("exp187_parchment_vs_lexical_jump_spearman_perm", "exploratory", float(r187["headline_metrics"]["all_parch_vs_lex_perm_p"])),
        ("exp187_parchment_vs_bigram_jump_spearman_perm", "exploratory", float(r187["headline_metrics"]["all_parch_vs_bg_perm_p"])),
        ("exp187_quire_boundary_lexical_jump_perm", "positive_claim", float(r187["headline_metrics"]["quire_boundary_lex_jump_p"])),
        ("exp187_within_quire_parch_vs_lex_null", "null_result", float(r187["headline_metrics"]["within_quire_parch_vs_lex_p"])),
        ("exp188_ghost_line_breaks_within_line_period_null", "null_result", float(r188["headline_metrics"]["ms408_interior_m_period_p"])),
        ("exp189A_semantic_qap_herbalA_exploratory", "exploratory", float(r189["headline_metrics"]["ms408_herbalA_p"])),
        ("exp189A_semantic_qap_q20_null", "null_result", float(r189["headline_metrics"]["ms408_q20_p"])),
        ("exp190_red_pigment_mirror_offset_block_perm", "positive_claim", float(r190["headline_metrics"]["red_offset_block_p"])),
        ("exp190_combined_chromatic_mirror_offset_block_perm", "positive_claim", float(r190["headline_metrics"]["combined_chroma_block_p"])),
        ("exp191_herbal_facing_highpass_dark_exploratory", "exploratory", float(r191["headline_metrics"]["herbal_facing_hp_dark_p"])),
        ("exp192_posctrl_latin_deg_preserving_pmi", "exploratory", float(r192["headline_metrics"]["posctrl_latin_deg_pres_p"])),
        ("exp192_herbalA_deg_preserving_pmi_null", "null_result", float(r192["headline_metrics"]["herbalA_deg_pres_p"])),
        ("exp195_full_highpass_dark_facing_block_perm", "positive_claim", float(r195["headline_metrics"]["hp_dark_global_p"])),
        ("exp195_full_highpass_red_facing_exploratory", "exploratory", float(r195["headline_metrics"]["hp_red_global_p"])),
        ("exp198_sinkhorn_highpass_dark_facing_exploratory", "exploratory", float(r198["headline_metrics"]["sinkhorn_dark_block_p"])),
        ("exp200_peeled_core_apicius_qap_exploratory", "exploratory", float(r200["headline_metrics"]["ms408_best_peeled_perm_p"])),
        ("exp201_zodiac_posctrl_occitan_months_perm", "positive_claim", float(r201["headline_metrics"]["posctrl_perm_p"])),
        ("exp201_zodiac_ms408_occitan_months_null", "null_result", float(r201["headline_metrics"]["ms408_occitan_months_p"])),
        ("exp201_zodiac_ms408_latin_months_exploratory", "exploratory", float(r201["headline_metrics"]["ms408_latin_months_p"])),
        ("exp202_hps_triad_blind_odd_even_perm", "positive_claim", float(r202["headline_metrics"]["blind_hps_odd_even_perm_p"])),
        ("exp203_zodiac_posctrl_latin_lofo_perm", "positive_claim", float(r203["headline_metrics"]["posctrl_lofo_p"])),
        ("exp203_zodiac_ms408_lofo_exploratory", "exploratory", float(r203["headline_metrics"]["ms408_lofo_p"])),
        ("exp204_multicue_ms408_macer_split_consistency_perm", "positive_claim", float(r204["headline_metrics"]["ms408_macer_consistency_p"])),
        ("exp205_hps_top25_scribe1_visual_fwer_null", "null_result", float(r205["headline_metrics"]["global_fwer_perm_p"])),
        ("exp206_syllabic_zodiac_lofo_null", "null_result", float(r206["headline_metrics"]["ms408_syllabic_lofo_p"])),
        ("exp207_scribe1_herbal_anti_cooc_perm", "positive_claim", float(r207["headline_metrics"]["ms408_anti_cooc_p"])),
        ("exp207_scribe1_odd_even_phi_replication_spearman", "positive_claim", float(r207["headline_metrics"]["ms408_odd_even_phi_p"])),
        ("exp209_scribe1_axis1_eig_perm", "positive_claim", float(r209["headline_metrics"]["axis1_eig_p"])),
        ("exp209_scribe1_axis2_quire_indep_eig_perm", "positive_claim", float(r209["headline_metrics"]["axis2_eig_p"])),
        ("exp209_scribe1_axis2_quire_kruskal_null", "null_result", float(r209["headline_metrics"]["axis2_quire_kruskal_p"])),
        ("exp210_golden_pmi_hub_odd_even_perm", "positive_claim", float(r210["headline_metrics"]["blind_hub_odd_even_perm_p"])),
        ("exp211_ms408_block_vs_latin_syl_exploratory", "exploratory", float(r211["headline_metrics"]["ms408_vs_latin_syl_p"])),
        ("exp211_ms408_block_vs_italian_syl_null", "null_result", float(r211["headline_metrics"]["ms408_vs_italian_syl_p"])),
        ("exp212_axis2_recipes_blind_exploratory", "exploratory", float(r212["headline_metrics"]["recipes_blind_p"])),
        ("exp214_bax2014_key_vs_latin_null", "null_result", float(r214["headline_metrics"]["bax_2014_latin_p"])),
        ("exp214_antenore_abjad_vs_latin_null", "null_result", float(r214["headline_metrics"]["antenore_abjad_p"])),
        ("exp214_ms408_vs_latin_abjad_null", "null_result", float(r214["headline_metrics"]["ms408_vs_latin_abjad_p"])),
        ("exp215_sorted_anagram_ms408_vs_latin_null", "null_result", float(r215["headline_metrics"]["ms408_vs_latin_anagram_p"])),
        ("exp216_nomenclator_block_vs_latin_null", "null_result", float(r216["headline_metrics"]["nomenclator_block_vs_latin_p"])),
        ("exp219_ms408_hps_vs_macer_graphlet_perm", "positive_claim", float(r219["headline_metrics"]["ms408_vs_macer_graphlet_p"])),
        ("exp219_ms408_hps_vs_celsus_graphlet_perm", "positive_claim", float(r219["headline_metrics"]["ms408_vs_celsus_graphlet_p"])),
        ("exp219_ms408_hps_vs_apicius_graphlet_perm", "positive_claim", float(r219["headline_metrics"]["ms408_vs_apicius_graphlet_p"])),
        ("exp220_top100_crib_hub_odd_even_spearman", "positive_claim", float(r220["blind_odd_even_hub_degree_p"])),
        ("exp221_ms408_raw_top35_vs_celsus_perm", "positive_claim", float(r221["headline_metrics"]["ms408_raw_vs_celsus_p"])),
        ("exp221_ms408_raw_top35_vs_italian_perm", "positive_claim", float(r221["headline_metrics"]["ms408_raw_vs_italian_p"])),
        ("exp222_macer_posctrl_line12_herb_title_perm", "positive_claim", float(r222["headline_metrics"]["macer_line12_perm_p"])),
        ("exp222_ms408_raw_herbal_line12_null", "null_result", float(r222["headline_metrics"]["ms408_raw_line12_perm_p"])),
        ("exp222_ms408_peeled_herbal_line12_null", "null_result", float(r222["headline_metrics"]["ms408_peeled_line12_perm_p"])),
        ("exp224_ms408_prefix_vs_celsus_exploratory", "exploratory", float(r224["headline_metrics"]["ms408_vs_celsus_prefix_p"])),
        ("exp226_latin_prepositional_government_cmi_perm", "positive_claim", float(r226["headline_metrics"]["latin_p"])),
        ("exp226_ms408_prefix_suffix_given_core_cmi_perm", "positive_claim", float(r226["headline_metrics"]["ms408_core_p"])),
        ("exp226_ms408_prefix_suffix_given_core_slot_cmi_perm", "positive_claim", float(r226["headline_metrics"]["ms408_coreslot_p"])),
        ("exp227_circumfix_pmi_odd_even_replication_perm", "positive_claim", float(r227["headline_metrics"]["blind_odd_even_pmi_perm_p"])),
        ("exp229_circumfix_top15_currier_ab_chi2", "positive_claim", max(float(r229["headline_metrics"]["top15_currier_ab_p"]), 1e-300)),
        ("exp230_currier_b_edy_drop_paired_wilcoxon", "positive_claim", float(r230["headline_metrics"]["edy_wilcoxon_p"])),
        ("exp230_currier_a_ol_replacement_wilcoxon", "positive_claim", float(r230["headline_metrics"]["top1_A_wilcoxon_p"])),
        ("exp230_currier_a_or_replacement_wilcoxon", "positive_claim", float(r230["suffix_shifts_A_minus_B"]["or"]["wilcoxon_p"])),
        ("exp233_norm_hps_vs_celsus_graphlet_perm", "positive_claim", float(r233["headline_metrics"]["norm_hps_vs_celsus_p"])),
        ("exp233_norm_ab_pmi_hub_spearman_null", "null_result", float(r233["headline_metrics"]["norm_ab_pmi_hub_p"])),
        ("exp237_norm_all_bridges_ab_slot_spearman", "positive_claim", float(r237["headline_metrics"]["all_bridge_slot_p"])),
        ("exp237_norm_strict_ed_bridges_ab_slot_spearman", "positive_claim", float(r237["headline_metrics"]["ed_bridge_slot_p"])),
        ("exp237_bridge40_vs_macer_graphlet_perm", "positive_claim", float(r237["headline_metrics"]["bridge40_vs_macer_p"])),
        ("exp238_q20_recipe_zone_x_frame_chi2", "positive_claim", float(r238["headline_metrics"]["q20_zone_p"])),
        ("exp238_q20_odd_even_zone_profile_spearman", "positive_claim", float(r238["headline_metrics"]["q20_odd_even_zone_p"])),
        ("exp239_q20_5zone_vs_celsus_qap_perm", "positive_claim", float(r239["headline_metrics"]["ms408_q20_vs_celsus_p"])),
        ("exp239_q20_5zone_vs_apicius_qap_perm", "positive_claim", float(r239["headline_metrics"]["ms408_q20_vs_apicius_p"])),
        ("exp240_posctrl_latin_prep_case_bipartite_perm", "positive_claim", float(r240["headline_metrics"]["posctrl_latin_bipartite_p"])),
        ("exp240_ms408_circumfix_vs_latin_bipartite_null", "null_result", float(r240["headline_metrics"]["ms408_vs_latin_bipartite_p"])),
        ("exp240_ms408_circumfix_vs_italian_bipartite_null", "null_result", float(r240["headline_metrics"]["ms408_vs_italian_bipartite_p"])),
        ("exp241_ms408_exp239_k12_avalanche_exploratory", "exploratory", float(r241["headline_metrics"]["ms408_exp239_k12_avalanche_p"])),
        ("exp242_ms408_zero_leakage_even_avalanche_null", "null_result", float(r242["headline_metrics"]["ms408_zero_leakage_avalanche_p"])),
        ("exp243_circumfix_cmi_after_dialect_scribe_sec_perm", "positive_claim", float(r243["headline_metrics"]["s4_p"])),
        ("exp243_circumfix_cmi_within_same_folio_perm", "positive_claim", float(r243["headline_metrics"]["s5_same_folio_p"])),
        ("exp244_pure_roots_vs_abjad_latin_graphlet_perm", "positive_claim", float(r244["headline_metrics"]["best_qap_p"])),
        ("exp245_stage2_skeleton_blind_odd_even_slot_spearman", "positive_claim", float(r245["headline_metrics"]["stage2_blind_odd_even_slot_p"])),
        ("exp246_stage3_consonantal_vs_abjad_latin_qap_perm", "positive_claim", float(r246["headline_metrics"]["s3_best_qap_p"])),
        ("exp247_stage3_top50_blind_odd_even_slot_spearman", "positive_claim", float(r247["headline_metrics"]["s3_odd_even_slot_p"])),
        ("exp247_stage3_top50_hps_topic_spearman_null", "null_result", float(r247["headline_metrics"]["s3_odd_even_hps_p"])),
        ("exp248_stage2_top100_blind_odd_even_pmi_hub_spearman", "positive_claim", float(r248["headline_metrics"]["s2_pmi_hub_p"])),
        ("exp248_stage2_currier_ab_slot_spearman", "positive_claim", float(r248["headline_metrics"]["s2_ab_slot_p"])),
        ("exp249_stage2_hps_50x50_vs_apicius_graphlet_perm", "positive_claim", float(r249["headline_metrics"]["attackC_best_p"])),
        ("exp250_golden_top30_stage2_blind_slot_spearman", "positive_claim", float(r250["headline_metrics"]["top30_blind_slot_p"])),
        ("exp250_golden_top30_stage2_blind_hub_spearman", "positive_claim", float(r250["headline_metrics"]["top30_blind_hub_p"])),
        ("exp251_stage2_bigram_blind_odd_even_pmi_spearman", "positive_claim", float(r251["headline_metrics"]["blind_odd_even_pmi_p"])),
        ("exp251_stage2_top50_even_shuffle_enrichment_perm", "positive_claim", float(r251["headline_metrics"]["top50_even_enrichment_p"])),
        ("exp252_currierB_balneo_vs_herbalB_odd_even_spearman", "positive_claim", float(r252["headline_metrics"]["balneo_vs_herbalB_odd_even_p"])),
        ("exp252_currierB_recipes_vs_herbalB_odd_even_spearman", "positive_claim", float(r252["headline_metrics"]["recipes_vs_herbalB_odd_even_p"])),
        ("exp252_cross_split_balneo_recipes_exploratory", "exploratory", float(r252["headline_metrics"]["cross_split_balneo_recipes_p"])),
        ("exp254_syllable_block_latin_dict4_null_check", "null_result", float(r254["ms408_vs_medieval_latin"]["dict4_hit_perm_p"])),
        ("exp254_syllable_block_italian_dict4_null_check", "null_result", float(r254["ms408_vs_old_italian"]["dict4_hit_perm_p"])),
        ("exp255_4domain_H_odd_even_spearman", "positive_claim", float(r255["domain_odd_even_replication"]["H"]["p"])),
        ("exp255_4domain_B_odd_even_spearman", "positive_claim", float(r255["domain_odd_even_replication"]["B"]["p"])),
        ("exp255_4domain_S_odd_even_spearman", "positive_claim", float(r255["domain_odd_even_replication"]["S"]["p"])),
        ("exp255_4domain_P_odd_even_spearman", "positive_claim", float(r255["domain_odd_even_replication"]["P"]["p"])),
        ("exp255_blind_even_q20_5role_x_5zone_perm", "positive_claim", float(r255["headline_metrics"]["blind_even_q20_5role_x_5zone_perm_p"])),
        ("exp255_blind_even_liquid_vs_botanical_auroc_perm", "positive_claim", float(r255["headline_metrics"]["blind_even_liquid_vs_botanical_p"])),
        ("exp256_stage2_full_odd_even_pmi_spearman", "positive_claim", float(r256["ms408_stage2_profile"]["odd_even_pmi_p"])),
        ("exp257_50word_codebook_latin_bigram_null_check", "null_result", float(r257["headline_metrics"]["ms408_blind_even_bigram_p"])),
        ("exp257_50word_codebook_latin_zone_null_check", "null_result", float(r257["headline_metrics"]["ms408_blind_even_zone_p"])),
        ("exp258_pharma_label_herbal_1to1_specificity_null_check", "null_result", float(r258["headline_metrics"]["herbal_specificity_mwu_two_sided_p"])),
        ("exp258_pharma_label_recipes_s_transfer_perm", "positive_claim", float(r258["headline_metrics"]["recipes_s_enrichment_perm_p"])),
        ("exp260_svd_axis1_blind_odd_even_spearman", "positive_claim", float(r260["raw_svd_3axes_anatomy"]["Axis1"]["blind_odd_even_p"])),
        ("exp260_svd_axis2_blind_odd_even_spearman", "positive_claim", float(r260["raw_svd_3axes_anatomy"]["Axis2"]["blind_odd_even_p"])),
        ("exp260_svd_axis3_blind_odd_even_spearman", "positive_claim", float(r260["raw_svd_3axes_anatomy"]["Axis3"]["blind_odd_even_p"])),
        ("exp262_pharma_labels_axis2_mwu", "positive_claim", float(r262["headline_metrics"]["axis2_pharma_vs_non_mwu_p"])),
        ("exp262_pharma_labels_hmm_4slot_null_check", "null_result", float(r262["headline_metrics"]["hmm_4slot_pharma_vs_non_p"])),
        ("exp263_folio_80x80_doc_corr_odd_even_spearman", "positive_claim", max(float(r263["headline_metrics"]["ms408_odd_even_80x80_doc_corr_p"]), 1e-300)),
        ("exp265_margin_line_start_odd_even_spearman", "positive_claim", float(r265["headline_metrics"]["odd_even_line_start_p"])),
        ("exp265_margin_line_end_odd_even_spearman", "positive_claim", float(r265["headline_metrics"]["odd_even_line_end_p"])),
        ("exp265_margin_para_init_odd_even_spearman", "positive_claim", float(r265["headline_metrics"]["odd_even_para_init_p"])),
        ("exp266_folio_graph_qap_ms408_vs_macer_blind_even_perm", "positive_claim", float(r266["headline_metrics"]["ms408_vs_macer_blind_even_p"])),
        ("exp266_folio_graph_qap_ms408_vs_celsus_blind_even_perm", "positive_claim", float(r266["headline_metrics"]["ms408_vs_celsus_blind_even_p"])),
        ("exp268_unsup_k6_vs_section_nmi_perm", "positive_claim", float(r268["headline_metrics"]["unsup_k6_vs_section_perm_p"])),
        ("exp268_herbal_all_k3_split_half_nmi_perm", "positive_claim", float(r268["headline_metrics"]["herbal_all_k3_split_half_p"])),
        ("exp268_herbal_A_only_k3_split_half_nmi_perm", "positive_claim", float(r268["headline_metrics"]["herbal_A_only_k3_split_half_p"])),
        ("exp269_herbalA_3subtopics_quire_nmi_perm", "positive_claim", float(r269["headline_metrics"]["nmi_vs_quire_perm_p"])),
        ("exp269_herbalA_3subtopics_word_len_kw", "positive_claim", float(r269["headline_metrics"]["kw_word_len_p"])),
        ("exp270_3cue_qap_ms408_vs_celsus_doc_perm", "positive_claim", float(r270["headline_metrics"]["ms408_vs_celsus_3cue_doc_p"])),
        ("exp270_3cue_qap_ms408_vs_celsus_margin_perm", "positive_claim", float(r270["headline_metrics"]["ms408_vs_celsus_3cue_margin_p"])),
        ("exp271_zodiac_adjacent_month_stage2_perm", "positive_claim", float(r271["headline_metrics"]["adjacent_month_perm_p"])),
        ("exp271_zodiac_same_season_stage2_perm", "positive_claim", float(r271["headline_metrics"]["same_season_perm_p"])),
        ("exp271_zodiac_moist_vs_balneo_null_check", "null_result", float(r271["headline_metrics"]["zodiac_moist_vs_balneo_body_p"])),
        ("exp272_cross_folio_near_dup_lines_ge50_perm", "positive_claim", float(r272["headline_metrics"]["perm_p_ge50"])),
        ("exp273_multilingual_bencao_folio_qap_perm", "positive_claim", float(r273["ranked_showdown"][0]["blind_even_p"])),
        ("exp274_f66r_margin_key_freq_order_null_check", "null_result", float(r274["headline_metrics"]["f66r_order_vs_global_freq_p"])),
        ("exp275_parallel_lines_suffix_8x8_chi2", "positive_claim", max(float(r275["headline_metrics"]["suffix_8x8_contingency_p"]), 1e-300)),
        ("exp275_same_vs_diff_dialect_swap_null_check", "null_result", float(r275["headline_metrics"]["same_vs_diff_dialect_fisher_p"])),
        ("exp276_f57v_ring3_4fold_periodicity_perm", "positive_claim", float(r276["headline_metrics"]["best_ring_4fold_firstchar_p"])),
        ("exp276_f57v_volvelle_body_coverage_perm", "positive_claim", float(r276["headline_metrics"]["volvelle_coverage_perm_p"])),
        ("exp277_shennong_herbal_folio_qap_perm", "positive_claim", float(r277["ranked_2x2_showdown"][0]["blind_even_p"])),
        ("exp278_suffix_edy_vs_ey_same_root_pos_mwu", "positive_claim", float(r278["suffix_pair_controlled_audits"][0]["pos_mwu_p"])),
        ("exp278_suffix_edy_vs_ol_same_root_sec_chi2", "positive_claim", max(float(r278["suffix_pair_controlled_audits"][5]["section_p"]), 1e-300)),
        ("exp279_botanical_latin_header_len_null_check", "null_result", float(r279["headline_metrics"]["latin_header_len_p"])),
        ("exp279_botanical_flower_color_null_check", "null_result", float(r279["headline_metrics"]["flower_color_propagation_p"])),
        ("exp282_prefix_70cell_odd_even_spearman", "positive_claim", float(r282["headline_metrics"]["prefix_70cell_odd_even_p"])),
        ("exp282_suffix_70cell_odd_even_spearman", "positive_claim", float(r282["headline_metrics"]["suffix_70cell_odd_even_p"])),
        ("exp283_currierB_suffix_diff_root_topic_perm", "positive_claim", float(r283["headline_metrics"]["currierB_suffix_diff_root_p"])),
        ("exp283_currierA_suffix_diff_root_topic_perm", "positive_claim", float(r283["headline_metrics"]["currierA_suffix_diff_root_p"])),
        ("exp283_currierA_prefix_diff_root_topic_perm", "positive_claim", float(r283["headline_metrics"]["currierA_prefix_diff_root_p"])),
        ("exp283_currierB_prefix_diff_root_topic_perm", "positive_claim", float(r283["headline_metrics"]["currierB_prefix_diff_root_p"])),
        ("exp284_suffix_x_locus_60cell_odd_even_spearman", "positive_claim", float(r284["headline_metrics"]["suffix_x_locus_60cell_odd_even_p"])),
        ("exp284_suffix_x_locus_chi2", "positive_claim", max(float(r284["headline_metrics"]["suffix_x_locus_p"]), 1e-300)),
        ("exp285_same_root_label_vs_prose_chi2", "positive_claim", max(float(r285["headline_metrics"]["same_root_label_vs_prose_p"]), 1e-300)),
        ("exp285_same_root_edy_before_aiin_freq_ctrl", "positive_claim", float(r285["headline_metrics"]["top_order_p"])),
        ("exp286_prefix_x_suffix_144cell_odd_even_spearman", "positive_claim", float(r286["headline_metrics"]["ms408_144cell_odd_even_pmi_p"])),
        ("exp287_block0_block1_4x4_transition_chi2", "positive_claim", max(float(r287["headline_metrics"]["class_4x4_transition_p"]), 1e-300)),
        ("exp287_obj_proc_bipartite_odd_even_pmi_spearman", "positive_claim", float(r287["headline_metrics"]["obj_proc_bipartite_odd_even_pmi_p"])),
        ("exp288_zodiac_suffix_vs_4elements_null_check", "null_result", float(r288["headline_metrics"]["zodiac_suffix_vs_4Elements_p"])),
        ("exp288_f57v_ring3_zodiac_init_enrichment_chi2", "positive_claim", float(r288["headline_metrics"]["f57v_ring3_zodiac_vs_body_p"])),
        ("exp289_ms408_vs_latin_k10_prop_null_check", "null_result", float(r289["headline_metrics"]["ms408_vs_latin_prop_p"])),
        ("exp289_ms408_vs_shennong_k10_prop_perm", "positive_claim", float(r289["headline_metrics"]["ms408_vs_chinese_prop_p"])),
        ("exp290_f57v_ring3_without_o_zodiac_null_check", "null_result", float(r290["headline_metrics"]["without_o_p"])),
        ("exp291_shennong_doc_shuffled_null_check", "null_result", float(r291["propagation_and_ablation_table"]["Shennong_DocShuffled_Null"]["p"])),
        ("exp291_macer_stem4_76herb_catalog_perm", "positive_claim", float(r291["propagation_and_ablation_table"]["Macer_Latin_76Herb_Stem4"]["p"])),
        ("exp292_block01_syntax_even_quires_wilcoxon", "positive_claim", float(r292["headline_metrics"]["M1_quire_wilcoxon_p"])),
        ("exp292_block01_section_even_quires_wilcoxon", "positive_claim", float(r292["headline_metrics"]["M2_quire_wilcoxon_p"])),
        ("exp293_currierA_root_final_topic_perm", "positive_claim", float(r293["headline_metrics"]["currierA_root_final_p"])),
        ("exp293_currierB_root_final_topic_perm", "positive_claim", float(r293["headline_metrics"]["currierB_root_final_p"])),
        ("exp293_currierB_vowel_topic_perm", "positive_claim", float(r293["headline_metrics"]["currierB_vowel_p"])),
        ("exp293_latin_stem_final_null_check", "null_result", float(r293["latin_celsus_stem4_control"]["root_final_char"]["p"])),
        ("exp294_gallows_28cell_odd_even_spearman", "positive_claim", float(r294["headline_metrics"]["gallows_28cell_odd_even_p"])),
        ("exp294_k_vs_t_domain_chi2", "positive_claim", float(r294["headline_metrics"]["k_vs_t_domain_p"])),
        ("exp296_vowel_18cell_odd_even_spearman", "positive_claim", float(r296["headline_metrics"]["vowel_18cell_odd_even_p"])),
        ("exp296_same_skel_e_vs_o_herbal_wilcoxon", "positive_claim", float(r296["headline_metrics"]["e_vs_o_herbal_p"])),
        ("exp297_rfinal_70cell_odd_even_spearman", "positive_claim", float(r297["headline_metrics"]["rfinal_70cell_odd_even_p"])),
        ("exp297_currierB_rfinal_x_domain_chi2", "positive_claim", max(float(r297["headline_metrics"]["currierB_rfinal_x_domain_p"]), 1e-300)),
        ("exp298_zero_dict_5section_blind_even_perm", "positive_claim", float(r298["headline_metrics"]["task1_5slot_perm_p"])),
        ("exp298_zero_dict_currierB_blind_even_perm", "positive_claim", float(r298["headline_metrics"]["task2_curB_5slot_perm_p"])),
        ("exp299_same_author_latin_28slot_null_check", "null_result", float(r299["headline_metrics"]["latin_same_author_celsus_perm_p"])),
        ("exp302_balneo_visual_vs_5slot_min_q_null_check", "null_result", float(r302["headline_metrics"]["min_bh_fdr_q"])),
        ("exp303_pharma_jar_vs_plant_lofo_5slot_perm", "positive_claim", float(r303["headline_metrics"]["lofo_perm_p"])),
        ("exp305_all6_physical_labels_lofo_5slot_perm", "positive_claim", float(r305["global_6class_lofo"]["perm_p"])),
        ("exp305_celestial_stars_vs_zodiac_lofo_perm", "positive_claim", float(r305["within_section_contrasts"]["Celestial_Ls_Stars_vs_Lz_Zodiac"]["perm_p"])),
        ("exp305_balneo_nymphs_vs_tubes_lofo_null_check", "null_result", float(r305["within_section_contrasts"]["Balneo_Ln_Nymphs_vs_Lt_Tubes_Scribe2_CurrierB"]["perm_p"])),
        ("exp306_lc_jars_vs_lf_plants_recipe_flow_fisher", "positive_claim", float(r306["cross_section_flow_contrasts"]["Lc_Jars_vs_Lf_Plants_in_Recipes_S"]["p"])),
        ("exp306_lc_vs_lf_word_length_mwu", "positive_claim", float(r306["word_length_profile"]["lc_vs_lf_mannwhitney_p"])),
        ("exp306_same_folio_lf_prose_recurrence_null_check", "null_result", float(r306["same_folio_label_to_prose_recurrence"]["Pharma_Lf_PlantParts_to_OwnFolio_Prose"]["perm_p"])),
        ("exp308_lc_left_lf_compound_len_matched_perm", "positive_claim", float(r308["length_matched_prose_controls"]["lf_plus_f5_min3"]["p_greater"])),
        ("exp308_lc_same_folio_3g_overlap_null_check", "null_result", float(r308["same_folio_jar_to_plant_ngram_overlap"]["char_3gram_jaccard"]["perm_p"])),
        ("exp309_lf_vertical_shelf_in_herbal_spearman", "positive_claim", float(r309["vertical_shelf_gradient"]["top_5_features"][0]["p"])),
        ("exp309_lf_vertical_shelf_word_len_spearman", "positive_claim", float(r309["vertical_shelf_gradient"]["top_5_features"][1]["p"])),
        ("exp309_jar_proximity_5slot_null_check", "null_result", float(r309["same_folio_jar_proximity"]["slot_5d_jaccard"]["perm_p"])),
        ("exp310_within_astro_ls_vs_rings_lofo_perm", "positive_claim", float(r310["within_astro_Ls_Stars_vs_A_Rings"]["perm_p"])),
        ("exp310_within_zodiac_lz_vs_rings_lofo_perm", "positive_claim", float(r310["within_zodiac_Lz_Nymphs_vs_Z_Rings"]["perm_p"])),
        ("exp311_productive_o_labelization_pooled_fisher", "positive_claim", float(r311["productive_o_labelization_operator_pooled"]["fisher_p"])),
        ("exp311_productive_o_labelization_lf_fisher", "positive_claim", float(r311["productive_o_labelization_by_class"]["Lf"]["fisher_p"])),
        ("exp311_zodiac_o_peeled_same_folio_null_check", "null_result", float(r311["same_folio_zodiac_Lz_to_Z_Rings"]["o_peeled"]["p"])),
        ("exp312_lf_top_vs_bot_in_recipes_S_fisher", "positive_claim", float(r312["top_vs_bottom_shelf_recurrence_in_S"]["fisher_p"])),
        ("exp312_lf_top_repels_after_edy_vs_baseline_fisher", "positive_claim", float(r312["contrasts"]["Lf_top_vs_ALL_S_BASELINE"]["after_edy_p"])),
        ("exp312_lf_top_repels_after_edy_vs_edy_fisher", "positive_claim", float(r312["contrasts"]["Lf_top_vs_Process_edy"]["after_edy_p"])),
        ("exp314_scribe2_within_5slot_folio_lock_perm", "positive_claim", float(r314["single_scribe_within_5slot_folio_locking"]["Scribe2_Balneo_B"]["perm_p"])),
        ("exp314_scribe3_within_5slot_folio_lock_perm", "positive_claim", float(r314["single_scribe_within_5slot_folio_locking"]["Scribe3_Recipes_S"]["perm_p"])),
        ("exp314_scribe1_within_5slot_folio_lock_null_check", "null_result", float(r314["single_scribe_within_5slot_folio_locking"]["Scribe1_Herbal_A"]["perm_p"])),
        ("exp315_q20_18cell_para_progression_odd_even_spearman", "positive_claim", float(r315["odd_to_even_18cell_progression_replication"]["p"])),
        ("exp316_within_folio_within_5slot_para_burst_null_check", "null_result", float(r316["MS408_All_Prose_WithinFolio_Within5Slot"]["perm_p"])),
        ("exp316_q20_within_folio_within_5slot_para_burst_null_check", "null_result", float(r316["MS408_Quire20_Recipes_WithinFolio_Within5Slot"]["perm_p"])),
        ("exp317_all_pure_5slot_unigram_para_burst_perm", "positive_claim", float(r317["results"]["MS408_All_Pure5Slot_Unigram"]["perm_p"])),
        ("exp317_q20_pure_5slot_unigram_para_burst_perm", "positive_claim", float(r317["results"]["MS408_Quire20_Pure5Slot_Unigram"]["perm_p"])),
        ("exp317_all_pure_5slot_bigram_para_burst_perm", "positive_claim", float(r317["results"]["MS408_All_Pure5Slot_Bigram"]["perm_p"])),
        ("exp318_q20_k3_blind_even_r2_perm", "positive_claim", float(r318["k_sweep_blind_even_r2"]["K3"]["perm_p"])),
        ("exp319_herbal_all_arch2_split_half_spearman", "positive_claim", float(r319["split_half_affinity_reliability_all_herbal"]["Archetype_2"]["p"])),
        ("exp319_herbalB_arch2_split_half_spearman", "positive_claim", float(r319["split_half_affinity_reliability_herbal_B"]["Archetype_2"]["p"])),
        ("exp320_q20_archetypes_token_count_kruskal", "positive_claim", float(r320["kruskal_token_count"]["p"])),
        ("exp320_q20_archetypes_line_count_kruskal", "positive_claim", float(r320["kruskal_line_count"]["p"])),
        ("exp320_q20_archetypes_init_gallows_null_check", "null_result", float(r320["chi2_para_initial_gallows"]["p"])),
        ("exp321_scribe1_herbalA_arch2_vs_vert_centroid_spearman", "positive_claim", float(r321["Scribe1_CurrierA_Herbal_Only"]["top_5"][0]["p"])),
        ("exp321_scribe1_herbalA_arch1_vs_root_canopy_spearman", "positive_claim", float(r321["Scribe1_CurrierA_Herbal_Only"]["top_5"][2]["p"])),
        ("exp321_currierB_herbal_visual_min_q_null_check", "null_result", float(r321["CurrierB_Herbal_Only"]["min_q"])),
        ("exp323_scribe1_arch2_vert_centroid_quire_layout_ctrl", "positive_claim", float(r323["controlled_pairs"]["Arch2_vs_vertical_paint_centroid"]["quire_and_layout_controlled"]["p"])),
        ("exp323_scribe1_arch1_root_canopy_quire_layout_ctrl", "positive_claim", float(r323["controlled_pairs"]["Arch1_vs_root_to_canopy_ratio"]["quire_and_layout_controlled"]["p"])),
        ("exp324_blind_even_oov_po_label_fisher", "positive_claim", float(r324["P1_Prefix_o_EntityLabel_OOV"]["fisher_p"])),
        ("exp324_blind_even_oov_vo_herbal_fisher", "positive_claim", float(r324["P4_Vowel_e_Process_vs_o_Botanical_OOV"]["V_o_in_H"]["fisher_p"])),
        ("exp324_blind_even_oov_sm_closer_fisher", "positive_claim", float(r324["P5_Suffix_m_Closer_and_edy_Chain_Even"]["S_m_line_end_OOV"]["fisher_p"])),
        ("exp326_zodiac_lz_cyclic_12month_mantel", "positive_claim", float(r326["zodiac_Lz_labels_calendar_5slot"]["cyclic_month_proximity"]["mantel_p_closer_more_similar"])),
        ("exp326_zodiac_lz_4season_mantel", "positive_claim", float(r326["zodiac_Lz_labels_calendar_5slot"]["same_season_5slot_cohesion"]["mantel_p"])),
        ("exp326_zodiac_rings_cyclic_month_null_check", "null_result", float(r326["zodiac_rings_calendar_5slot"]["cyclic_month_proximity"]["mantel_p_closer_more_similar"])),
        ("exp327_zodiac_ve_cold_vs_warm_fisher", "positive_claim", float(r327["top_10_warm_vs_cold_features"][0]["fisher_p"])),
        ("exp327_zodiac_va_warm_vs_cold_fisher", "positive_claim", float(r327["top_10_warm_vs_cold_features"][1]["fisher_p"])),
        ("exp327_zodiac_sedy_harmonic_12mo_perm", "positive_claim", float(r327["top_10_harmonic_12month_features"][0]["perm_p"])),
        ("exp328_herbal_rft_root_heavy_quire_layout_ctrl", "positive_claim", float(r328["top_10_slot_drivers_quire_and_layout_controlled"][0]["p_vert_centroid_ctrl"])),
        ("exp328_herbal_gt_root_heavy_quire_layout_ctrl", "positive_claim", float(r328["top_10_slot_drivers_quire_and_layout_controlled"][1]["p_root_canopy_ctrl"])),
        ("exp330_balneo_vs_herbalB_va_collapse_fisher", "positive_claim", float(r330["within_currier_b_controls"]["Balneo_B_vs_Herbal_B"]["token_Va_fisher_p"])),
        ("exp330_balneo_vs_recipes_va_collapse_fisher", "positive_claim", float(r330["within_currier_b_controls"]["Balneo_B_vs_Recipes_S"]["token_Va_fisher_p"])),
        ("exp330_scribe1_herbalA_wc_vs_visual_null_check", "null_result", float(r330["scribe1_herbalA_wc_vs_visual_top5"][0]["p"])),
        ("exp331_pharma_15tiers_root_score_null_check", "null_result", float(r331["testB_objective_15_pharma_scan_tiers"]["mw_p_one_sided_root_gt_leaf"])),
        ("exp331_herbalB_root_score_null_check", "null_result", float(r331["testC_unseen_currierB_herbalB_folios"]["rc_score_vs_vert_centroid"]["p"])),
        ("exp332_f57v_ring3_prose_skeleton_null_check", "null_result", float(r332["ring3_consonantal_skeleton_coverage"]["MS408_All_Prose"]["perm_p"])),
        ("exp333_herbal_ab_gk_shift_fisher", "positive_claim", float(r333["partA_top10_herbal_AB_5slot_shifts"][0]["fisher_p"])),
        ("exp333_herbal_ab_sedy_shift_fisher", "positive_claim", float(r333["partA_top10_herbal_AB_5slot_shifts"][1]["fisher_p"])),
        ("exp333_herbalB_visual_min_q_null_check", "null_result", float(r333["partB_herbalB_visual_top5"][0]["q_root_bh"])),
        ("exp334_zodiac_within_month_half1_vs_half2_null_check", "null_result", float(r334["within_month_half1_vs_half2"]["Va_fisher_p"])),
        ("exp335_f57v_ring3_lag13_periodicity_perm", "positive_claim", float(r335["best_period_perm_p"])),
        ("exp335_f57v_ring3_bigram_order_null_check", "null_result", float(r335["ring3_adjacent_bigram_order_test"]["vs_MS408_All_Prose"]["perm_p"])),
        ("exp336_zodiac_lz_pre_vs_post_va_fisher", "positive_claim", float(r336["zodiac_Lz_labels_pre_vs_post"]["shifts"]["V_a"]["fisher_p"])),
        ("exp336_zodiac_lz_pre_vs_post_ve_fisher", "positive_claim", float(r336["zodiac_Lz_labels_pre_vs_post"]["shifts"]["V_e"]["fisher_p"])),
        ("exp336_zodiac_rings_pre_vs_post_va_null_check", "null_result", float(r336["zodiac_rings_pre_vs_post"]["shifts"]["V_a"]["fisher_p"])),
        ("exp336_zodiac_rings_pre_vs_post_ve_null_check", "null_result", float(r336["zodiac_rings_pre_vs_post"]["shifts"]["V_e"]["fisher_p"])),
        ("exp336_zodiac_lz_month_trend_spearman", "positive_claim", float(r336["month_trend_spearman"]["month_vs_Lz_a_minus_e"]["p"])),
        ("exp336_zodiac_ring_month_trend_null_check", "null_result", float(r336["month_trend_spearman"]["month_vs_Ring_a_minus_e"]["p"])),
        ("exp338_unified_ab_vs_macer_qap_null_check", "null_result", float(r338["partB_external_latin_top30_pmi_qap"]["MS408_Unified_AB_vs_Macer"]["perm_p"])),
        ("exp339_zodiac_identical_4slot_frame_a_e_fisher", "positive_claim", float(r339["partB_identical_4slot_frame_a_e_minimal_pairs"]["pooled_within_shared_frames_2x2"]["fisher_p"])),
        ("exp339_zodiac_po_gt_template_solstice_fisher", "positive_claim", float(r339["partC_top_prefix_gallows_templates"][0]["fisher_p"])),
        ("exp339_zodiac_po_gk_template_solstice_fisher", "positive_claim", float(r339["partC_top_prefix_gallows_templates"][1]["fisher_p"])),
        ("exp340_herbalA_vs_recipes_pre_post_zodiac_fisher", "positive_claim", float(r340["partA_herbalA_vs_recipes_pre_post_fisher"]["p"])),
        ("exp340_q20_archetypes_zodiac_vowel_kruskal", "positive_claim", float(r340["partB_q20_kruskal_a_minus_e"]["p"])),
        ("exp340_herbalA_pre_post_zodiac_vs_root_visual_null_check", "null_result", float(r340["partC_herbalA_pre_minus_post_zodiac_vs_root_visuals"]["vs_vert_centroid_p"])),
        ("exp342_zodiac_12sign_root_sharing_mantel", "positive_claim", float(r342["partB_cross_sign_root_sharing"]["mantel_p"])),
        ("exp342_zodiac_same_sign_lz_ring_null_check", "null_result", float(r342["partC_same_sign_lz_to_ring_root_bridge"]["perm_p"])),
        ("exp343_zodiac_2polarity_solstice_cohesion_perm", "positive_claim", float(r343["models"]["M1_2Polarity_Solstice_Half"]["cohesion_perm_p"])),
        ("exp343_zodiac_4seasons_cohesion_perm", "positive_claim", float(r343["models"]["M2_4Seasons_Calendar"]["cohesion_perm_p"])),
        ("exp343_zodiac_4elements_humors_null_check", "null_result", float(r343["models"]["M3_4Elements_4Humors_Triplicity"]["cohesion_perm_p"])),
        ("exp343_zodiac_7planets_rulership_null_check", "null_result", float(r343["models"]["M5_7Planets_Classical_Rulership"]["cohesion_perm_p"])),
        ("exp344_atlas21_blind_odd_even_replication", "positive_claim", float(r344["partA_blind_odd_to_even_replication"]["p"])),
        ("exp345_zodiac_fixed_day_consistency_null_check", "null_result", float(r345["partB_fixed_day_of_month_consistency"]["perm_p"])),
        ("exp345_zodiac_adj_nymph_same_root_null_check", "null_result", float(r345["partC_adjacent_nymph_same_root_clustering"]["perm_p"])),
        ("exp346_herbalA_330pairs_min_q_null_check", "null_result", float(r346["min_global_q"])),
        ("exp347_balneo_5slot_seq_order_null_check", "null_result", float(r347["partA_sequential_page_continuity"]["5slot_all_pairs"]["mantel_p"])),
        ("exp347_balneo_5slot_pc1_split_half_spearman", "positive_claim", float(r347["partB_blind_top_to_bottom_pc1_reliability"]["5slot_pc1_top_vs_bot_p"])),
        ("exp347_balneo_pch_split_half_spearman", "positive_claim", float(r347["partC_top_8_folio_reliable_5slot_features"][0]["split_half_p"])),
        ("exp347_balneo_ve_split_half_spearman", "positive_claim", float(r347["partC_top_8_folio_reliable_5slot_features"][1]["split_half_p"])),
        ("exp348_balneo_conjoint_bifolium_cos_mw", "positive_claim", float(r348["partB_physical_codex_structure"]["conjoint_mw_p_greater"])),
        ("exp348_balneo_pc1_blue_pigment_spearman", "positive_claim", float(r348["partA_visual_16d_vs_7targets"]["water_focused_pc1_5"][0]["p_value"])),
        ("exp348_balneo_recto_vs_verso_pc1_null_check", "null_result", float(r348["partB_physical_codex_structure"]["recto_vs_verso"]["Balneo_PC1"]["p_value"])),
        ("exp349_va_ve_line_final_18of18_wilcoxon", "positive_claim", float(r349["partB_positional_bias_identical_frames"]["Line-Final_vs_Line-Medial"]["wilcoxon_p"])),
        ("exp349_va_ve_left_neighbor_jsd_wilcoxon", "positive_claim", float(r349["partC_syntactic_neighbor_divergence_top_frames"]["left_wilcoxon_p_greater"])),
        ("exp349_va_ve_right_neighbor_jsd_wilcoxon", "positive_claim", float(r349["partC_syntactic_neighbor_divergence_top_frames"]["right_wilcoxon_p_greater"])),
        ("exp349_va_ve_herbalA_vs_balneo_identical_pg_null_check", "null_result", float(r349["partA_cross_section_polarity_identical_frames"]["Herbal-A_vs_Balneo"]["wilcoxon_p"])),
        ("exp350_q20_adj_vs_nonadj_5slot_mw", "positive_claim", float(r350["partA_paragraph_autonomy_vs_continuity"]["adj_vs_nonadj_5slot_p"])),
        ("exp350_q20_3zone_odd_vs_even_44d_spearman", "positive_claim", float(r350["partB_3zone_recipe_template_grammar"]["odd_vs_even_folio_44dim_p"])),
        ("exp350_q20_gp_start_vs_mid_end_friedman", "positive_claim", float(r350["partB_3zone_recipe_template_grammar"]["top_12_zone_features"][0]["friedman_p"])),
        ("exp350_q20_within_recipe_ingredient_echo_null_check", "null_result", float(r350["partC_within_recipe_ingredient_echo"]["content_echo_wilcoxon_p_greater"])),
        ("exp351_fixed_suffix_va_linefinal_fisher", "positive_claim", float(r351["partB_fixed_suffix_linefinal_va_test"]["pooled_fisher_p"])),
        ("exp351_prose_lflm_vs_vave_suffix_spearman", "positive_claim", float(r351["partA_suffix_shift_reconciliation"]["prose_LFLM_vs_prose_VaVe_p"])),
        ("exp352_apicius_gt_q20_start20_echo_mw", "positive_claim", float(r352["direct_control_vs_q20_tests"]["apicius_gt_q20_start20_mw_p"])),
        ("exp352_q20_surface_50_50_burstiness_wilcoxon", "positive_claim", float(r352["partB_first50_to_second50_burstiness"]["MS408_Q20_SurfaceWords"]["wilcoxon_p_greater"])),
        ("exp352_q20_shuffled_null_echo_check", "null_result", float(r352["partA_start20_to_body80_echo"]["MS408_Q20_WithinFolio_ShuffledNull"]["wilcoxon_p_greater"])),
        ("exp353_herbalA_vs_q20_44d_3zone_spearman", "positive_claim", float(r353["partA_cross_section_44d_3zone_alignment"]["Herbal-A_vs_Q20-Recipes"]["p_value"])),
        ("exp353_balneo_vs_q20_44d_3zone_spearman", "positive_claim", float(r353["partA_cross_section_44d_3zone_alignment"]["Balneo_vs_Q20-Recipes"]["p_value"])),
        ("exp353_balneo_within_para_echo_wilcoxon", "positive_claim", float(r353["section_profiles_and_echo"]["Balneo"]["echo_start20_to_body80"]["wilcoxon_p_greater"])),
        ("exp353_herbalA_within_para_echo_null_check", "null_result", float(r353["section_profiles_and_echo"]["Herbal-A"]["echo_start20_to_body80"]["wilcoxon_p_greater"])),
        ("exp354_q20_5slot_tuple_50_50_echo_wilcoxon", "positive_claim", float(r354["partA_50_50_df50_ablation_ranked"][0]["wilcoxon_p_greater"])),
        ("exp354_q20_full_word_df25_rare_echo_wilcoxon", "positive_claim", float(r354["partB_50_50_df25_rare_items"]["Full_Surface_Word"]["wilcoxon_p_greater"])),
        ("exp354_q20_shuffled_surface_null_check", "null_result", float(r354["partA_50_50_df50_ablation_ranked"][-1]["wilcoxon_p_greater"])),
        ("exp355_q20_top30_balneo_reverse_null_check", "null_result", float(r355["partC_cross_section_reverse_map"]["Balneo"]["mw_p"])),
        ("exp356_balneo_5slot_tuple_50_50_echo_wilcoxon", "positive_claim", float(r356["partA_50_50_ablation"]["5Slot_Tuple"]["wilcoxon_p_greater"])),
        ("exp356_balneo_within_folio_adj_para_5slot_mw", "positive_claim", float(r356["partB_within_folio_adjacent_para_continuity"]["adj_5slot_mw_p"])),
        ("exp356_balneo_echo_vs_blue_pigment_null_check", "null_result", float(r356["partC_top_repeating_balneo_roots_and_water_coupling"]["folio_echo_vs_blue_pigment_p"])),
        ("exp357_galenic_2x2_zodiac_temp_null_check", "null_result", float(r357["crib_H1_galenic_2x2_zodiac"]["temp_fisher_p"])),
        ("exp357_galenic_2x2_zodiac_hum_null_check", "null_result", float(r357["crib_H1_galenic_2x2_zodiac"]["humidity_fisher_p"])),
        ("exp357_q20_gp_start_vs_end_steepness_fisher", "positive_claim", float(r357["crib_H2_recipe_3zone_steepness_q20_vs_apicius"]["q20_Gp_fisher_p"])),
        ("exp357_blind_t_root_q20_start_gt_end_wilcoxon", "positive_claim", float(r357["crib_H3_blind_t_root_radix_test"]["q20_t_root_start_gt_end_wilcoxon_p"])),
        ("exp357_blind_t_root_solid_vs_fluid_q20_null_check", "null_result", float(r357["crib_H3_blind_t_root_radix_test"]["q20_t_root_solid_vs_fluid_q20_p"])),
        ("exp359_m3_meaningful_code_g3_5slot_echo_wilcoxon", "positive_claim", float(r359["models"]["M3_Meaningful_Structured_Code"]["metrics"]["G3_5slot_echo_p"])),
        ("exp359_m3_meaningful_code_g8_ext_visual_spearman", "positive_claim", float(r359["models"]["M3_Meaningful_Structured_Code"]["metrics"]["G8_ext_visual_p"])),
        ("exp359_m2_session_drift_g8_ext_visual_null_check", "null_result", float(r359["models"]["M2_NonSemantic_SessionDrift"]["metrics"]["G8_ext_visual_p"])),
        ("exp361_blind_even_q20_start_end_5dial_nb_mw", "positive_claim", float(r361["partA_blind_4task_compositional_5dial_decoder"]["task2_p"])),
        ("exp361_blind_even_linefinal_5dial_nb_mw", "positive_claim", float(r361["partA_blind_4task_compositional_5dial_decoder"]["task3_p"])),
        ("exp361_loso_zodiac_pre_post_5dial_nb_mw", "positive_claim", float(r361["partA_blind_4task_compositional_5dial_decoder"]["task4_p"])),
        ("exp362_q20_6th_layer_residual_null_check", "null_result", float(r362["Q20_280_paragraphs_causal_5slot_sufficiency"]["empirical_p_6th_layer_gt_5slot"])),
        ("exp362_balneo_6th_layer_residual_null_check", "null_result", float(r362["Balneo_81_paragraphs_causal_5slot_sufficiency"]["empirical_p_6th_layer_gt_5slot"])),
        ("exp363_herbalA_folio_6th_layer_null_check", "null_result", float(r363["sections"]["Herbal-A"]["df20_rare_emp_p_6th_layer"])),
        ("exp363_herbalB_folio_6th_layer_null_check", "null_result", float(r363["sections"]["Herbal-B"]["df20_rare_emp_p_6th_layer"])),
        ("exp363_q20_folio_6th_layer_null_check", "null_result", float(r363["sections"]["Q20-Recipes"]["df20_rare_emp_p_6th_layer"])),
        ("exp363_balneo_folio_6th_layer_rare_emp_p", "positive_claim", float(r363["sections"]["Balneo"]["df20_rare_emp_p_6th_layer"])),
        ("exp365_unmapped_currierAB_3domain_fisher", "positive_claim", float(r365["partA_unmapped_sections_blind_3domain_projection"]["currierA_to_HerbalA_vs_currierB_to_BQ20"]["fisher_p"])),
        ("exp365_7section_zodiac_solstice_kruskal", "positive_claim", float(r365["partB_7section_zodiac_solstice_polarity_map"]["kruskal_p"])),
        ("exp366_balneo_qokedy_qokeedy_folio_lock_perm", "positive_claim", float(r366["partA_sub5slot_folio_locked_tuples"]["top_12_folio_locked_tuples"][1]["perm_p"])),
        ("exp366_balneo_ee_rate_vs_bifolium_null_check", "null_result", float(r366["partC_ee_doubling_physical_correlates"]["conjoint_bifolium_mw_p_less"])),
        ("exp367_herbalA_adj_folio_rare_5slot_mw", "positive_claim", float(r367["partA_codicological_proximity"]["adj_vs_nonadj_mw_p"])),
        ("exp367_herbalA_cross_quire_16d_visual_null_check", "null_result", float(r367["partB_cross_quire_visual_similarity"]["rare_jaccard_vs_16d_visual_mantel_p"])),
        ("exp368_7section_solstice_medial_only_kruskal", "positive_claim", float(r368["partA_strictly_line_medial_only"]["kruskal_p"])),
        ("exp368_7section_solstice_linelen_resid_kruskal", "positive_claim", float(r368["partB_line_length_residualization"]["residualized_7section_kruskal_p"])),
        ("exp370_key_vs_ordinary_folios_null_check", "null_result", float(r370["partA_key_vs_ordinary_folios"]["key_gt_ordinary_mw_p"])),
        ("exp371_rosettes_rings_vs_prose_va_ve_fisher", "positive_claim", float(r371["partB_rosettes_f85_f86_foldout"]["rings_vs_prose_Va_Ve_fisher_p"])),
        ("exp371_f66r_margin_gt_body_zod_llr_mw", "positive_claim", float(r371["partC_f66r_and_f116v"]["f66r_margin_gt_body_zod_llr_mw_p"])),
        ("exp372_f66r_zone1_15words_gt_body_mw", "positive_claim", float(r372["partA_3zone_profiles"]["Zone1_gt_Zone3_zod_llr_mw_p"])),
        ("exp372_f66r_zone1_currierA_enrichment_fisher", "positive_claim", float(r372["partC_zone1_currier_AB_reverse_lookup"]["A_vs_B_fisher_p"])),
        ("exp372_f66r_zone2_row_alignment_null_check", "null_result", float(r372["partB_row_by_row_key_alignment"]["line_initial_perm_p"])),
        ("exp373_pharma_labels_gt_body_va_fisher", "positive_claim", float(r373["per_section_comparison"][1]["va_fisher_p"])),
        ("exp373_balneo_labels_gt_body_ha_llr_mw", "positive_claim", float(r373["per_section_comparison"][2]["ha_llr_mw_p_greater"])),
        ("exp373_zodiac_labels_gt_rings_va_fisher", "positive_claim", float(r373["per_section_comparison"][4]["va_fisher_p"])),
        ("exp374_gpf_vs_para_start_rate_spearman", "positive_claim", float(r374["partA_layout_mechanics_correlations"]["Gp_Gf_rate_vs_para_start_rate_p"])),
        ("exp374_sm_vs_inv_linelen_null_check", "null_result", float(r374["partA_layout_mechanics_correlations"]["S_m_rate_vs_inv_line_len_p"])),
        ("exp375_f3r_interior_m_singularity_fisher", "positive_claim", float(r375["partA_interior_m_distribution"]["f3r_vs_rest_fisher_p"])),
        ("exp375_post_interior_m_pch_fisher", "positive_claim", float(r375["partB_clause_reset_test_post_interior_m"]["marker_comparisons"]["P:ch"]["fisher_p"])),
        ("exp376_f68v3_biregister_labels_vs_prose_mw", "positive_claim", float(r376["partA_same_folio_labels_vs_prose_scan"]["top_10_folios"][1]["mw_p"])),
        ("exp376_f75r_within_prose_biregister_kw", "positive_claim", float(r376["partB_within_prose_paragraph_register_split"]["top_10_split_folios"][2]["kw_p"])),
        ("exp378_s_to_p_currierAB_invariance_spearman", "positive_claim", float(r378["partB_currierAB_syntax_invariance"]["S_to_P_AB_p"])),
        ("exp378_s_to_g_currierAB_invariance_spearman", "positive_claim", float(r378["partB_currierAB_syntax_invariance"]["S_to_G_AB_p"])),
        ("exp378_s_edy_to_p_qo_attraction_fisher", "positive_claim", max(float(r378["partA_top_attracted_S_to_P"][0]["fisher_p"]), 1e-300)),
        ("exp380_tier1_within_word_mdl_wilcoxon", "positive_claim", float(r380["stepwise_gains_bits_per_token"]["T0_to_T1_wilcoxon_p"])),
        ("exp380_tier2_position_3zone_mdl_wilcoxon", "positive_claim", float(r380["stepwise_gains_bits_per_token"]["T1_to_T2_wilcoxon_p"])),
        ("exp380_tier3_within_line_syntax_mdl_wilcoxon", "positive_claim", float(r380["stepwise_gains_bits_per_token"]["T2_to_T3_wilcoxon_p"])),
        ("exp380_tier4_folio_topic_mdl_wilcoxon", "positive_claim", float(r380["stepwise_gains_bits_per_token"]["T3_to_T4_wilcoxon_p"])),
        ("exp381_section_residual_entropy_kruskal", "positive_claim", float(r381["partB_section_residual_entropy"]["kruskal_p"])),
        ("exp382_prefix_minimal_pair_left_vs_right_wilcoxon", "positive_claim", float(r382["partA_5dial_minimal_pair_commutation_matrix"]["P_Prefix"]["left_vs_right_wilcoxon_p"])),
        ("exp382_suffix_minimal_pair_odd_even_domain_spearman", "positive_claim", float(r382["partA_5dial_minimal_pair_commutation_matrix"]["S_Suffix"]["blind_odd_even_domain_p"])),
        ("exp382_rfinal_minimal_pair_odd_even_domain_spearman", "positive_claim", float(r382["partA_5dial_minimal_pair_commutation_matrix"]["RF_RootFinal"]["blind_odd_even_domain_p"])),
        ("exp383_syntax_residual_pmi_odd_even_spearman", "positive_claim", float(r383["partA_blind_odd_to_even_syntax_residual_pmi"]["spearman_p"])),
        ("exp383_odd_idioms_blind_even_lift_wilcoxon", "positive_claim", float(r383["partB_odd_discovered_idioms_blind_even_test"]["blind_even_wilcoxon_p"])),
        ("exp384_idioms_line_wrap_cohesion_fisher", "positive_claim", float(r384["partA_blind_even_line_wrap_cohesion"]["fisher_p_greater"])),
        ("exp384_idioms_odd_even_pos_locking_spearman", "positive_claim", float(r384["partB_blind_odd_even_positional_locking"]["spearman_p"])),
        ("exp385_prefix_110cell_odd_even_matrix_spearman", "positive_claim", float(r385["blind_odd_even_full_matrix_p"])),
        ("exp386_trigram_beyond_bigram_markov_null_check", "null_result", float(r386["MS408_5Dial_Trigrams"]["blind_even_wilcoxon_p"])),
        ("exp388_pharma_lc_lower_entropy_null_check", "null_result", float(r388["Landmark1_Pharma_Lc_Jars_vs_Lf_PlantParts"]["perm_p_Lc_lower_entropy_than_Lf"])),
        ("exp388_pharma_same_folio_lc_lf_null_check", "null_result", float(r388["Landmark1_Pharma_Lc_Jars_vs_Lf_PlantParts"]["same_folio_coupling_perm_p"])),
        ("exp388_zodiac_solstice_vave_fisher", "positive_claim", float(r388["Landmark2_Zodiac_External_Physical_Attributes"]["PreSolstice_vs_PostSolstice_p"])),
        ("exp388_zodiac_melothesia_null_check", "null_result", float(r388["Landmark2_Zodiac_External_Physical_Attributes"]["Melothesia_HeadToFoot_p"])),
        ("exp390_rf_pgv_vs_marginal_bpt_wilcoxon", "positive_claim", float(r390["wilcoxon_p_PGV_vs_Marginal_bpt"])),
        ("exp390_rf_pgv_vs_v_only_bpt_wilcoxon", "positive_claim", float(r390["wilcoxon_p_PGV_vs_V_only_bpt"])),
        ("exp390_rf_pgv_vs_marginal_top1_acc_wilcoxon", "positive_claim", float(r390["wilcoxon_p_PGV_vs_Marginal_top1_acc"])),
        ("exp393_code_to_latin_blind_even_ppmi_perm", "positive_claim", float(r393["blind_even_50x50_ppmi_alignment"]["perm_p_1000x"])),
        ("exp393_code_to_latin_blind_pos_null_check", "null_result", float(r393["blind_even_line_position_alignment"]["p"])),
        ("exp395_f75r_lofo_slot_order_spearman", "positive_claim", float(r395["f75r_Balneo_FullPage_Decoding"]["blind_LOFO_slot_order_p"])),
        ("exp395_f107r_lofo_slot_order_spearman", "positive_claim", float(r395["f107r_Q20Recipes_FullPage_Decoding"]["blind_LOFO_slot_order_p"])),
        ("exp396_paleographic_cappelli_shape_perm", "positive_claim", float(r396["perm_10000x_p"])),
        ("exp397_ms408_zipf_stroke_law_spearman", "positive_claim", float(r397["zipf_stroke_law_MS408"]["p"])),
        ("exp397_5dial_stroke_hierarchy_kruskal", "positive_claim", max(float(r397["five_dial_stroke_hierarchy"]["kruskal_p"]), 1e-300)),
        ("exp398_q20_50_50_echo_wilcoxon", "positive_claim", float(r398["MS408_Q20_StarParagraphs"]["within_recipe_50_50_5dial_echo_p"])),
        ("exp399_codex_wide_206folio_lofo_wilcoxon", "positive_claim", float(r399["codex_wide_wilcoxon_p_gt_0"])),
        ("exp401_fixed_cappelli_latin_null_check", "null_result", float(r401["regime1_fixed_visual_cappelli_MS408"]["latin_perm_p_1000x"])),
        ("exp402_zodiac_cappelli_null_check", "null_result", float(r402["Zodiac_Cappelli_SignMonth_Alignment"]["perm_p_1000x"])),
        ("exp402_pharma_cappelli_null_check", "null_result", float(r402["Pharma_Labels_vs_Prose_BotanicalNouns"]["perm_p_500x"])),
        ("exp403_cappelli_bigram_225cell_perm", "positive_claim", float(r403["Axis3_CharBigramMatrix_225cells"]["perm_p_10000x"])),
        ("exp404_cappelli_interior_bigram_15x15_perm", "positive_claim", float(r404["strict_word_interior_only_15x15"]["perm_p_10000x"])),
        ("exp404_cappelli_no_yq_13x13_null_check", "null_result", float(r404["no_y_no_q_13x13_matrix"]["perm_p_10000x"])),
        ("exp405_fixed_ligature_latin_null_check", "null_result", float(r405["regime1_fixed_15c_ligature_MS408"]["latin_perm_p_1000x"])),
        ("exp406_fixed_abjad_latin_skel_null_check", "null_result", float(r406["regime1_fixed_visual_consonants_MS408"]["latin_perm_p_1000x"])),
        ("exp407_cappelli_reversal_latin_null_check", "null_result", float(r407["ms408_cappelli_transposition_tests"]["rev_lat"]["perm_p_1000x"])),
        ("exp407_cappelli_cyclic_latin_null_check", "null_result", float(r407["ms408_cappelli_transposition_tests"]["cyc_lat"]["perm_p_1000x"])),
        ("exp407_cappelli_anagram_latin_perm", "positive_claim", float(r407["ms408_cappelli_transposition_tests"]["anag_lat"]["perm_p_1000x"])),
        ("exp409_raw13_mhg_pos_perm", "positive_claim", float(r409["raw_13glyph_language_ranking"][0]["word_pos_p"])),
        ("exp409_raw13_pinyin_bigram_null_check", "null_result", float(next(x["interior_bigram_p"] for x in r409["raw_13glyph_language_ranking"] if x["language"] == "Raw_Mandarin_Pinyin"))),
        ("exp414_acrostic_w0_stego_null_check", "null_result", float(r414["ms408_stego_extraction_channels"]["Acrostic_w0"]["perm_p_100x"])),
        ("exp414_telestic_wlast_stego_null_check", "null_result", float(r414["ms408_stego_extraction_channels"]["Telestic_w_last"]["perm_p_100x"])),
        ("exp416_q20_vs_apicius_3x3_spearman", "exploratory", float(r416["alignment_Q20_vs_Apicius_3x3"]["p_value"])),
        ("exp417_currier_ab_conv_table_wilcoxon", "positive_claim", float(r417["blind_even_B_suffix_prediction"]["wilcoxon_p_greater"])),
        ("exp420_f49v_margin_row_key_null_check", "null_result", float(r420["folios"]["f49v"]["H1_row_by_row_init_match"]["perm_p_5000x"])),
        ("exp420_f66r_margin_row_key_null_check", "null_result", float(r420["folios"]["f66r"]["H1_row_by_row_init_match"]["perm_p_5000x"])),
        ("exp421_pharma_lf_vs_lc_q20_transfer_fisher", "positive_claim", float(r421["pharma_label_inventory"]["Lf_vs_Lc_Q20_transfer_fisher_p"])),
        ("exp421_pharma_lf_q20_para_pos_mw", "positive_claim", float(r421["q20_paragraph_position_of_traced_labels"]["mw_p_Lf_vs_Bg"])),
        ("exp422_lf_left_neighbor_odd_even_spearman", "positive_claim", float(r422["blind_odd_even_replication"]["left_neighbor_5dial_profile"]["p_value"])),
        ("exp422_lf_right_repels_pqo_fisher", "positive_claim", float(r422["top8_right_neighbor_5dial_shifts"][0]["fisher_p"])),
        ("exp423_3section_lf_triangle_fisher", "positive_claim", float(r423["contingency_122_Lf_labels_Herbal_x_Q20"]["fisher_p"])),
        ("exp424_lc_vs_lf_global_hapax_fisher", "positive_claim", float(r424["codex_wide_hapax_test"]["fisher_p"])),
        ("exp424_lc_gt_lf_word_len_mw", "positive_claim", float(r424["word_length_test"]["mw_p_Lc_gt_Lf"])),
        ("exp425_rare_med_3section_triangle_fisher", "positive_claim", float(r425["freq_controlled_rare_medium_le30_triangle"]["fisher_p"])),
        ("exp425_freq_matched_burstiness_null_check", "null_result", float(r425["frequency_matched_herbal_localization"]["mw_p_two_sided"])),
        ("exp426_pharma_shelf_vs_herbal_root_canopy_spearman", "positive_claim", float(r426["herbal_visual_coupling"]["top_minus_bot_Lf_vs_root_to_canopy_ratio"]["p_value"])),
        ("exp427_q20_proc_to_proc_clustering_perm", "positive_claim", float(r427["within_line_transition_vs_1000x_shuffle"]["PROC_to_PROC_perm_p_gt"])),
        ("exp427_q20_mat_to_proc_repulsion_perm", "positive_claim", float(r427["within_line_transition_vs_1000x_shuffle"]["MAT_to_PROC_perm_p_lt"])),
        ("exp428_lf_16d_visual_odd_even_null_check", "null_result", float(r428["blind_odd_even_replication"]["p_value"])),
        ("exp429_q20_4channel_phase_staging_kw", "positive_claim", float(r429["kruskal_wallis_4channel_position"]["p_value"])),
        ("exp429_q20_edy_vs_ey_phase_mw", "positive_claim", float(r429["kruskal_wallis_4channel_position"]["mw_p_EDY_vs_EY"])),
        ("exp429_q20_4x4_odd_even_spearman", "positive_claim", float(r429["blind_odd_even_4x4_replication"]["p_value"])),
        ("exp429_q20_edy_precedes_qo_asym_perm", "positive_claim", float(r429["directed_asymmetry_vs_1000x_shuffle"]["QO_to_EDY_vs_rev"]["perm_p_2sided"])),
        ("exp429_q20_mat_precedes_edy_asym_perm", "positive_claim", float(r429["directed_asymmetry_vs_1000x_shuffle"]["EDY_to_MAT_vs_rev"]["perm_p_2sided"])),
        ("exp430_same_pharma_folio_q20_coocc_perm", "positive_claim", float(r430["same_pharma_folio_on_q20_paras"]["perm_p_gt"])),
        ("exp430_same_pharma_folio_herbal_null_check", "null_result", float(r430["same_pharma_folio_on_herbal_s1A"]["perm_p_gt"])),
        ("exp431_qo_line_final_avoidance_fisher", "positive_claim", float(r431["qo_line_final_avoidance"]["fisher_p"])),
        ("exp431_qo_self_chain_fisher", "positive_claim", float(r431["post_qo_8bin_enrichment"][0]["fisher_p"])),
        ("exp432_q20_vs_balneo_4x4_spearman", "positive_claim", float(r432["cross_section_4x4_alignment"]["Q20_vs_Balneo"]["p_value"])),
        ("exp432_balneo_edy_precedes_qo_perm", "positive_claim", float(r432["sections"]["Balneo"]["EDY_to_QO_vs_rev"]["perm_p_gt"])),
        ("exp432_balneo_ey_precedes_qo_perm", "positive_claim", float(r432["sections"]["Balneo"]["EY_to_QO_vs_rev"]["perm_p_gt"])),
        ("exp433_prereg_sov_apicius_null_check", "null_result", float(r433["pre_registered_SOV_mapping_score"]["p_value"])),
        ("exp434_mat_gt_qo_openness_mw", "positive_claim", float(r434["ms408_pairwise_ttr500_mw_p"]["MAT_vs_PROC_QO"])),
        ("exp434_qo_gt_edy_openness_mw", "positive_claim", float(r434["ms408_pairwise_ttr500_mw_p"]["PROC_QO_vs_PROC_EDY"])),
        ("exp435_mat_lofo_balneo_q20_mw", "positive_claim", float(r435["channels"]["MAT"]["lofo_mw_p"])),
        ("exp435_mat_gt_edy_jsd_mw", "positive_claim", float(r435["top_vs_bottom_jsd_mw_p"])),
        ("exp436_q20_sedy_lag2_rhythm_perm", "positive_claim", float(r436["Q20_S_edy"]["lag2_perm_p_gt"])),
        ("exp436_balneo_sedy_cv_rhythm_perm", "positive_claim", float(r436["Balneo_S_edy"]["cv_perm_p_lt_rhythmic"])),
        ("exp436_balneo_pqo_lag2_rhythm_perm", "positive_claim", float(r436["Balneo_P_qo"]["lag2_perm_p_gt"])),
        ("exp436_apicius_noun_lag2_null_check", "null_result", float(r436["Apicius_NOUN"]["lag2_perm_p_gt"])),
        ("exp437_edy_qo_odd_even_pmi_null_check", "null_result", float(r437["blind_odd_even_pmi_replication"]["p_value"])),
        ("exp438_edy_qo_inline_vs_wrap_fisher", "positive_claim", float(r438["test1_line_wrap_reset"]["inline_vs_wrap_p"])),
        ("exp438_edy_qo_comma_avoidance_fisher", "positive_claim", float(r438["test2_narrow_comma_space_enrichment"]["fisher_p"])),
        ("exp438_edy_qo_length_anticorr_null_check", "null_result", float(r438["test3_joint_length_anticorrelation"]["p_value"])),
        ("exp439_q20_pch_sh_lag2_rhythm_perm", "positive_claim", float(r439["sections"]["Q20_Recipes_B"]["P_ch_sh"]["lag2_perm_p_gt"])),
        ("exp439_balneo_pch_sh_lag2_rhythm_perm", "positive_claim", float(r439["sections"]["Balneo_B"]["P_ch_sh"]["lag2_perm_p_gt"])),
        ("exp439_pharma_sy_lag2_rhythm_perm", "positive_claim", float(r439["sections"]["Pharma_Prose_A"]["S_y_family"]["lag2_perm_p_gt"])),
        ("exp439_herbalA_pqo_lag2_null_check", "null_result", float(r439["sections"]["Herbal_A"]["P_qo"]["lag2_perm_p_gt"])),
        ("exp440_posctrl_2col_table_lag2_perm", "positive_claim", float(r440["corpora"]["PosCtrl_2Col_Formula_Table"]["lag2_perm_p_gt"])),
        ("exp440_latin_apicius_lag2_null_check", "null_result", float(r440["corpora"]["Latin_Apicius_Recipes"]["lag2_perm_p_gt"])),
        ("exp441_herbalA_start_end_odd_even_spearman", "positive_claim", float(r441["blind_odd_even_start_vs_end_18feat"]["p_value"])),
        ("exp441_herbalA_w0_gt_med_idf_mw", "positive_claim", float(r441["zone_openness_and_specificity"]["w0_vs_medial_idf_mw_p"])),
        ("exp442_blind_even_m1_over_m0_wilcoxon", "positive_claim", float(r442["nested_ce_gains_bits_per_token"]["M1_over_M0"]["wilcoxon_p"])),
        ("exp442_blind_even_m2_period2_over_m1_wilcoxon", "positive_claim", float(r442["nested_ce_gains_bits_per_token"]["M2_period2_over_M1"]["wilcoxon_p"])),
        ("exp442_blind_even_m3_pos_over_m2_wilcoxon", "positive_claim", float(r442["nested_ce_gains_bits_per_token"]["M3_pos_over_M2"]["wilcoxon_p"])),
        ("exp443_w0_avoids_pharma_lf_fisher", "positive_claim", float(r443["w0_vs_medial_pharma_Lf_overlap"]["token_fisher_p"])),
        ("exp443_w0_sol_vs_green_foliage_spearman", "positive_claim", float(r443["w0_8feat_x_8visual_scan_scribe1_herbalA"]["top6_pairs"][0]["p_value"])),
        ("exp444_p0_vs_body_w0_hapax_fisher", "positive_claim", float(r444["P0_vs_Body_w0_tests"]["hapax_fisher_p"])),
        ("exp444_p0_vs_body_w0_gpf_fisher", "positive_claim", float(r444["P0_vs_Body_w0_tests"]["gallows_pf_fisher_p"])),
        ("exp444_p0_same_folio_lev1_echo_perm", "positive_claim", float(r444["P0_w0_same_folio_lev1_echo_test"]["perm_p_gt"])),
        ("exp445_same_folio_w0_lev1_cohesion_perm", "positive_claim", float(r445["same_folio_w0_cohesion_vs_cross_folio_null"]["lev1_perm_p_gt"])),
        ("exp446_w0_sol_green_ctrl3_partial", "positive_claim", float(r446["controlled_for_folio_lines_and_illus_area"]["p_value"])),
        ("exp446_w0_sol_green_even_split", "positive_claim", float(r446["split_half_replication"]["even_folios"]["p_value"])),
        ("exp446_medial_sol_green_null_check", "null_result", float(r446["medial_sol_control"]["p_value"])),
        ("exp447_p0_collapsed_same_folio_echo_perm", "positive_claim", float(r447["same_folio_collapsed_echo_test"]["perm_p_gt"])),
        ("exp448_vertical_5prefix_antirepeat_perm", "positive_claim", float(r448["body_line_diagonal_antirepeat"]["perm_p_lt_antirepeat"])),
        ("exp448_vertical_offdiag_30cell_odd_even", "positive_claim", float(r448["blind_odd_even_vertical_6x6"]["off_diagonal_30cells_p"])),
        ("exp449_ms408_herbalA_char_antirepeat_perm", "positive_claim", float(r449["streams"]["MS408_Herbal_A_Body"]["all_char_perm_p_lt"])),
        ("exp449_latin_celsus_antirepeat_null_check", "null_result", float(r449["streams"]["Latin_Celsus_Prose"]["all_char_perm_p_lt"])),
        ("exp450_balneo_scribe2_antirepeat_perm", "positive_claim", float(r450["by_section"]["Balneo_B"]["core5_perm_p_lt"])),
        ("exp450_pharma_prose_antirepeat_perm", "positive_claim", float(r450["by_section"]["Pharma_Prose_A"]["core5_perm_p_lt"])),
        ("exp450_q20_scribe3_antirepeat_null_check", "null_result", float(r450["by_section"]["Q20_Recipes_B"]["core5_perm_p_lt"])),
        ("exp451_high20_vs_zero_sol_green_mw", "positive_claim", float(r451["all_16d_visual_profile_ranked"][0]["mw_p_high_vs_zero"])),
        ("exp452_herbalA_left_w0_prefix_antirepeat_perm", "positive_claim", float(r452["Herbal_A_S1"]["Left_w0_Prefix"]["perm_p_lt"])),
        ("exp452_herbalA_right_wlast_prefix_null_check", "null_result", float(r452["Herbal_A_S1"]["Right_wLast_Prefix"]["perm_p_lt"])),
        ("exp452_balneo_left_w0_prefix_antirepeat_perm", "positive_claim", float(r452["Balneo_S2"]["Left_w0_Prefix"]["perm_p_lt"])),
        ("exp453_herbalA_lag3_rebound_perm", "positive_claim", float(r453["Herbal_A_S1"]["lag_3"]["perm_p_gt_rebound"])),
        ("exp453_balneo_lag2_rebound_perm", "positive_claim", float(r453["Balneo_S2"]["lag_2"]["perm_p_gt_rebound"])),
        ("exp454_q20_within_para_antirepeat_perm", "positive_claim", float(r454["Q20_within_paragraph_body_core5"]["perm_p_lt"])),
        ("exp454_balneo_within_para_antirepeat_perm", "positive_claim", float(r454["Balneo_within_paragraph_body_core5"]["perm_p_lt"])),
        ("exp455_balneo_aba_alternation_perm", "positive_claim", float(r455["overall_ABA_alternation"]["perm_p_gt_shuffle"])),
        ("exp455_balneo_odd_even_20cell_spearman", "positive_claim", float(r455["blind_odd_even_offdiag_20cells"]["p_value"])),
        ("exp455_balneo_lag2_vs_markov_ctrl_null_check", "null_result", float(r455["overall_core5_lag2_vs_markov_lag1_avoid_ctrl"]["perm_p_gt_markov_ctrl"])),
        ("exp456_herbalA_lag2_below_markov_2line_mem_perm", "positive_claim", float(r456["lag2_vs_markov_lag1_avoid_ctrl"]["perm_p_lt_markov_ctrl"])),
        ("exp456_herbalA_directed_pair_order_asym_perm", "positive_claim", float(r456["directed_order_time_reversibility_test"]["perm_p_directed_pair_order"])),
        ("exp457_herbalA_w0_to_w2plus_pref_null_check", "null_result", float(r457["Herbal_A_S1"]["MI_w0_to_w2plus_prefix_bits"]["perm_p_gt"])),
        ("exp457_balneo_w0_to_w2plus_pref_null_check", "null_result", float(r457["Balneo_S2"]["MI_w0_to_w2plus_prefix_bits"]["perm_p_gt"])),
        ("exp457_q20_w0_to_w2plus_pref_null_check", "null_result", float(r457["Q20_Recipes_S3"]["MI_w0_to_w2plus_prefix_bits"]["perm_p_gt"])),
        ("exp458_herbalA_directed_vs_pos_ctrl_perm", "positive_claim", float(r458["herbalA_vertical_position_confound_control"]["perm_p_gt_position_ctrl"])),
        ("exp458_balneo_scribe2_directed_flip_perm", "positive_claim", float(r458["cross_scribe_directed_flip_test"]["Balneo_S2_All"]["perm_p_directed"])),
        ("exp459_herbalA_acrostic_h2_drop_perm", "positive_claim", float(r459["Herbal_A_S1"]["vertical_first_char_acrostic"]["perm_p_H2_lt_structured"])),
        ("exp459_balneo_d5_suffix_vertical_repeat_perm", "positive_claim", float(r459["Balneo_S2"]["all_5_dials_vertical_lag1"]["D5_Suffix"]["perm_p_gt"])),
        ("exp459_balneo_d2_gallows_vertical_antirepeat_perm", "positive_claim", float(r459["Balneo_S2"]["all_5_dials_vertical_lag1"]["D2_Gallows"]["perm_p_lt"])),
        ("exp460_f57v_ring2_antirepeat_perm", "positive_claim", float(r460["f57v_4ring_wheel"]["per_ring_first_char_antirepeat"][1]["perm_p_lt"])),
        ("exp460_f57v_vs_herbalA_20cell_null_check", "null_result", float(r460["f57v_4ring_wheel"]["vs_herbalA_vertical_loop"]["p_value"])),
        ("exp461_herbalA_horiz_self_repeat_null_check", "null_result", float(r461["Herbal_A_S1"]["horizontal_inline"]["self_repeat"]["perm_p_lt"])),
        ("exp461_herbalA_vert_vs_horiz_10flux_null_check", "null_result", float(r461["Herbal_A_S1"]["vertical_vs_horizontal_alignment"]["directed_10flux_p"])),
        ("exp461_balneo_vert_vs_horiz_10flux_null_check", "null_result", float(r461["Balneo_S2"]["vertical_vs_horizontal_alignment"]["directed_10flux_p"])),
        ("exp462_balneo_sedy_vertical_repeat_perm", "positive_claim", float(r462["per_suffix_vertical_repeat"]["S:edy"]["perm_p_gt"])),
        ("exp462_balneo_w0_suffix_body_sync_perm", "positive_claim", float(r462["w0_suffix_to_line_interior_w2plus_sync"]["perm_p_match_gt"])),
        ("exp463_s1_vs_s2_20cell_cond_prob_spearman", "positive_claim", float(r463["cross_scribe_S1_vs_S2_vertical_alignment"]["offdiag_20cell_p"])),
        ("exp464_blind_unseen_3sections_clockwise_binom", "positive_claim", float(r464["blind_unseen_3sections_pooled"]["binom_p_gt_05"])),
        ("exp464_all_5sections_clockwise_binom", "positive_claim", max(float(r464["all_5_prose_sections_pooled"]["binom_p_gt_05"]), 1e-7)),
        ("exp465_herbalA_top_vs_bot_fatigue_null_check", "null_result", float(r465["Herbal_A_S1"]["top_vs_bottom_half_fatigue"]["cw_fisher_p"])),
        ("exp465_herbalA_visual_green_compliance_null_check", "null_result", float(r465["Herbal_A_S1"]["visual_complexity_checks"]["green_foliage_pct"]["p_value"])),
        ("exp466_m4_autonomous_prefix_dial_suffix_sync_perm", "positive_claim", float(r466["mechanisms"]["M4_Autonomous_LeftMargin_PrefixDial"]["w0_suffix_body_sync_p"])),
        ("exp467_herbalA_unmasked_peeled_w0_echo_perm", "positive_claim", float(r467["Herbal_A_S1"]["strictly_unmasked_peeled_w0_same_folio_echo"]["perm_p_gt"])),
        ("exp467_herbalA_peeled_w0_pharma_lf_null_check", "null_result", float(r467["herbalA_w0_vs_pharma_lf"]["peeled_fisher_p"])),
        ("exp468_herbalA_w0_sl_green_foliage_spearman", "positive_claim", float(r468["full_4zone_x_6suffix_ranked_top8"][0]["p_value"])),
        ("exp468_herbalA_compound_w0_sol_green_spearman", "positive_claim", float(r468["short_vs_compound_w0_sol"]["compound_len_ge5"]["p_value"])),
        ("exp468_herbalA_short_w0_sol_green_null_check", "null_result", float(r468["short_vs_compound_w0_sol"]["short_len_le4"]["p_value"])),
        ("exp469_herbalA_wlast_next_line_preview_perm", "positive_claim", float(r469["Herbal_A_S1"]["wLast_next_line_preview_suffix_match"]["perm_p_gt"])),
        ("exp470_herbalA_unmasked_wlast_echo_perm", "positive_claim", float(r470["Herbal_A_S1"]["strictly_unmasked_peeled_wLast_same_folio_echo"]["perm_p_gt"])),
        ("exp470_q20_unmasked_wlast_echo_perm", "positive_claim", float(r470["Q20_Recipes_S3"]["strictly_unmasked_peeled_wLast_same_folio_echo"]["perm_p_gt"])),
        ("exp471_dual_peeled_triangle_null_check", "null_result", float(r471["rare_med_3section_triangle_dual_peeled"]["fisher_p"])),
        ("exp472_herbalA_vs_balneo_ol_stems_fisher", "positive_claim", float(r472["herbalA_vs_balneo_fisher_p"])),
        ("exp472_q20_ol_stems_pos_null_check", "null_result", float(r472["q20_recipe_position"]["mw_p_two_sided"])),
        ("exp474_dual_peeled_all_pairs_mantel_confound_check", "null_result", float(r474["representations"]["Full_Dual_Peeled"]["all_pairs_mantel"]["perm_p_gt"])),
        ("exp474_dual_peeled_distant_ge10_mantel_null_check", "null_result", float(r474["representations"]["Full_Dual_Peeled"]["distant_ge10_folios_mantel"]["perm_p_gt"])),
        ("exp475_pharma_lf_lol_shelf_tier_null_check", "null_result", float(r475["pharma_lf_shelf_tier_test"]["S_l_or_ol_labels"]["mw_p_two_sided"])),
        ("exp475_herbalA_body_only_ol_stems_green_null_check", "null_result", float(r475["green_foliage_body_only"]["p_value"])),
        ("exp477_currier_ab_core_stem_freq_spearman", "positive_claim", float(r477["currier_ab_top100_jaccard"]["dual_peeled_freq_p"])),
        ("exp477_currier_ab_line_pos_invariance_spearman", "positive_claim", float(r477["currier_ab_line_position_invariance"]["p_value"])),
        ("exp477_currier_ab_directed_bigram_spearman", "positive_claim", float(r477["currier_ab_directed_stem_bigram_alignment"]["p_value"])),
        ("exp478_top100_4class_blind_even_replication_spearman", "positive_claim", float(r478["blind_odd_even_4x11_cluster_replication"]["p_value"])),
        ("exp479_ms408_4x4_odd_even_spearman", "positive_claim", float(r479["ms408_blind_odd_even_4x4_transition"]["p_value"])),
        ("exp479_ms408_4x4_currier_ab_spearman", "positive_claim", float(r479["ms408_currier_a_vs_b_4x4_transition"]["p_value"])),
        ("exp480_posctrl_abjad_latin_qap_perm", "positive_claim", float(r480["PosCtrl_Encrypted_Abjad_Latin"]["holdout_perm_p"])),
        ("exp480_ms408_vs_abjad_latin_holdout_perm", "positive_claim", float(r480["AttackA_MS408_Core_vs_Abjad_Latin"]["holdout_perm_p"])),
        ("exp480_ms408_vs_stemmed_italian_null_check", "null_result", float(r480["AttackB_MS408_Core_vs_Stemmed_Italian"]["holdout_perm_p"])),
        ("exp481_herbalA_c3_gt_c2_pos_mw", "positive_claim", float(r481["by_section_class2_vs_class3_pos"]["Herbal_A"]["mw_p_c3_gt_c2"])),
        ("exp481_q20_c3_gt_c2_pos_mw", "positive_claim", float(r481["by_section_class2_vs_class3_pos"]["Q20_Recipes"]["mw_p_c3_gt_c2"])),
        ("exp482_posctrl_abjad_zero_diag_qap_perm", "positive_claim", float(r482["PosCtrl_Encrypted_Abjad_Latin"]["Zero_Diagonal_PMI"]["holdout_perm_p"])),
        ("exp482_ms408_abjad_raw_reseed_null_check", "null_result", float(r482["Real_MS408_Core_vs_Abjad_Latin"]["Raw_Standardized_PMI"]["holdout_perm_p"])),
        ("exp482_ms408_abjad_double_centered_null_check", "null_result", float(r482["Real_MS408_Core_vs_Abjad_Latin"]["Double_Centered_Zero_Diag"]["holdout_perm_p"])),
        ("exp483_abjad_old_italian_negctrl_artifact_check", "null_result", float(r483["corpora"]["Abjad_Old_Italian_NegCtrl"]["double_centered_zero_diag"]["holdout_perm_p"])),
        ("exp484_ms408_abjad_char_mi_null_check", "null_result", float(r484["Real_MS408_Core_vs_Abjad_Latin"]["perm_p_char_consistency"])),
        ("exp484_ms408_abjad_stem_len_null_check", "null_result", float(r484["Real_MS408_Core_vs_Abjad_Latin"]["stem_length_p"])),
        ("exp485_zodiac_lz_peeled_solstice_ae_fisher", "positive_claim", float(r485["zodiac_lz_core_audit"]["pre_vs_post_solstice_peeled_a_vs_e"]["fisher_p"])),
        ("exp487_herbalA_area_vs_words_null_check", "null_result", float(r487["herbalA_physical_area_vs_text"]["area_vs_word_count"]["p_value"])),
        ("exp487_pharma_lf_vs_words_null_check", "null_result", float(r487["pharma_labels_vs_prose"]["Lf_count_vs_prose_words"]["p_value"])),
        ("exp487_zodiac_lz_vs_ring_words_null_check", "null_result", float(r487["zodiac_nymphs_vs_ring_words"]["Lz_count_vs_ring_words"]["p_value"])),
        ("exp488_ae_minimal_pairs_line_pos_wilcoxon", "positive_claim", float(r488["a_vs_e_minimal_pairs"]["line_position_shift"]["wilcoxon_p"])),
        ("exp488_ae_minimal_pairs_odd_even_spearman", "positive_claim", float(r488["a_vs_e_minimal_pairs"]["blind_odd_even_ratio_replication"]["p_value"])),
        ("exp488_kt_control_line_pos_null_check", "null_result", float(r488["k_vs_t_control_minimal_pairs"]["line_position_shift"]["wilcoxon_p"])),
        ("exp490_core_internal_cues_blind_even_seen_pos_spearman", "positive_claim", float(r490["blind_odd_to_even_internal_cue_prediction"]["line_position_seen_stems"]["p_value"])),
        ("exp490_core_internal_cues_blind_even_oov_pos_spearman", "positive_claim", float(r490["blind_odd_to_even_internal_cue_prediction"]["line_position_zero_shot_oov_stems"]["p_value"])),
        ("exp490_core_internal_cues_blind_even_sec_spearman", "positive_claim", float(r490["blind_odd_to_even_internal_cue_prediction"]["herbalA_vs_currierB_section_share"]["p_value"])),
        ("exp491_core_top1_od_pos_switch_wilcoxon", "positive_claim", float(r491["top10_strongest_pos_switches"][0]["pos_wilcoxon_p"])),
        ("exp491_core_top2_ly_pos_switch_wilcoxon", "positive_claim", float(r491["top10_strongest_pos_switches"][1]["pos_wilcoxon_p"])),
        ("exp492_herbalA_consonant_skel_cohesion_perm", "positive_claim", float(r492["within_folio_cohesion"]["Herbal_A"]["Consonant_Skeleton"]["perm_p"])),
        ("exp492_q20_consonant_skel_cohesion_perm", "positive_claim", float(r492["within_folio_cohesion"]["Q20"]["Consonant_Skeleton"]["perm_p"])),
        ("exp494_ms408_core_blind_char_dag_perm", "positive_claim", float(r494["by_stream"]["MS408_DualPeeled_Core"]["perm_p"])),
        ("exp494_ms408_raw_blind_char_dag_perm", "positive_claim", float(r494["by_stream"]["MS408_Raw_Words"]["perm_p"])),
        ("exp495_top30_skel_odd_even_pos_spearman", "positive_claim", float(r495["blind_odd_even_top30_replication"]["line_position_p"])),
        ("exp495_top30_skel_odd_even_herbalA_spearman", "positive_claim", float(r495["blind_odd_even_top30_replication"]["herbalA_share_p"])),
        ("exp498_core_dag_viol_long_vs_short_fisher", "positive_claim", float(r498["streams"]["MS408_DualPeeled_Core"]["long_ge4_vs_len2_fisher"]["fisher_p"])),
        ("exp498_raw_dag_viol_long_vs_short_fisher", "positive_claim", float(r498["streams"]["MS408_Raw_Words"]["long_ge4_vs_len2_fisher"]["fisher_p"])),
        ("exp499_top30_skel_30x30_odd_even_spearman", "positive_claim", float(r499["blind_odd_even_30x30_pmi"]["p_value"])),
        ("exp499_top30_skel_30x30_currier_ab_spearman", "positive_claim", float(r499["currier_ab_30x30_pmi"]["p_value"])),
        ("exp499_top12_skel_idioms_wrap_avoidance_fisher", "positive_claim", float(r499["top12_idiom_line_wrap_avoidance"]["fisher_p"])),
        ("exp501_core_dag_seam_both_attested_fisher", "positive_claim", float(r501["streams"]["MS408_DualPeeled_Core"]["fisher_p"])),
        ("exp501_raw_dag_seam_both_attested_fisher", "positive_claim", float(r501["streams"]["MS408_Raw_Words"]["fisher_p"])),
        ("exp501_same_folio_standalone_echo_fisher", "positive_claim", float(r501["even_same_folio_standalone_echo"]["fisher_p"])),
        ("exp502_herbalA_atomic_blocks_cohesion_perm", "positive_claim", float(r502["within_folio_cohesion"]["Herbal_A"]["perm_p"])),
        ("exp503_blockB_gt_blockA_folio_idf_wilcoxon", "positive_claim", float(r503["folio_specificity_idf"]["wilcoxon_p"])),
        ("exp503_blockA_standalone_line_pos_spearman", "positive_claim", float(r503["blind_line_position_dominance"]["BlockA_p"])),
        ("exp504_herbalA_blockB_cohesion_perm", "positive_claim", float(r504["within_folio_cohesion"]["Herbal_A"]["Compound_Right_BlockB"]["perm_p"])),
        ("exp504_q20_blockB_cohesion_perm", "positive_claim", float(r504["within_folio_cohesion"]["Q20"]["Compound_Right_BlockB"]["perm_p"])),
        ("exp505_blockB_herbalA_distant_visual_mantel_null", "null_result", float(r505["mantel_distant_ge10_folios"]["perm_p_gt"])),
        ("exp506_ab_word_formation_selectivity_perm", "positive_claim", float(r506["blind_even_selectivity"]["perm_p_1000x"])),
        ("exp506_ab_20x25_odd_even_pmi_spearman", "positive_claim", float(r506["matrix_20x25_replication"]["blind_odd_even_p"])),
        ("exp506_ab_20x25_currier_ab_pmi_spearman", "positive_claim", float(r506["matrix_20x25_replication"]["currier_ab_p"])),
        ("exp507_ab_beyond_junction_strat_perm", "positive_claim", float(r507["mi_decomposition_blind_even"]["within_junction_perm_p_1000x"])),
        ("exp507_ab_residual_whole_block_spearman", "positive_claim", float(r507["pmi_20x25_blind_odd_even"]["residual_whole_block_p"])),
        ("exp509_97blocks_standalone_odd_even_spearman", "positive_claim", float(r509["blind_odd_even_97block_replication"]["standalone_share_p"])),
        ("exp509_97blocks_leftA_odd_even_spearman", "positive_claim", float(r509["blind_odd_even_97block_replication"]["left_A_share_p"])),
        ("exp509_97blocks_rightB_odd_even_spearman", "positive_claim", float(r509["blind_odd_even_97block_replication"]["right_B_share_p"])),
        ("exp510_68roots_herbalA_odd_even_spearman", "positive_claim", float(r510["blind_odd_even_domain_share_replication"]["Herbal_A"]["p_value"])),
        ("exp510_68roots_q20_odd_even_spearman", "positive_claim", float(r510["blind_odd_even_domain_share_replication"]["Q20"]["p_value"])),
        ("exp511_15left_blocks_shift_odd_even_spearman", "positive_claim", float(r511["blind_odd_even_shift_replication"]["p_value"])),
        ("exp512_3block_vs_1block_line_pos_null_check", "null_result", float(r512["line_position_by_block_count"]["mw_p_3block_vs_1block"])),
        ("exp513_14right_pooled_push_late_wilcoxon", "positive_claim", float(r513["pooled_paired_shift_all_14"]["wilcoxon_p"])),
        ("exp513_14right_blocks_shift_odd_even_spearman", "positive_claim", float(r513["blind_odd_even_shift_replication"]["p_value"])),
        ("exp514_22univ_vs_46spec_idf_mwu", "positive_claim", float(r514["universal_vs_specialist_comparison"]["mw_p_idf_univ_lt_spec"])),
        ("exp514_22univ_fano_odd_even_spearman", "positive_claim", float(r514["blind_odd_even_universal22_replication"]["fano_burstiness_p"])),
        ("exp515_pure68_roots_line_pos_odd_even_spearman", "positive_claim", float(r515["blind_odd_even_pure68_line_pos"]["p_value"])),
        ("exp515_pure68_inline_bigram_pmi_odd_even_spearman", "positive_claim", float(r515["pure68_inline_bigram_syntax"]["top25x25_pmi_odd_even_p"])),
        ("exp516_pure68_within_line_adj_repeat_perm", "positive_claim", float(r516["within_line_same_root_repeats"]["perm_p_two_sided_300x"])),
        ("exp517_pure68_pooled_4label_prose_pos_null_check", "null_result", float(r517["pooled_all_4_label_classes"]["prose_pos_vs_label_enrichment_p"])),
        ("exp518_ms408_pure68_odd_even_pos_spearman", "positive_claim", float(r518["systems"]["MS408_Pure68_Roots"]["odd_even_pos_p"])),
        ("exp518_latin_macer_top68_odd_even_pos_spearman", "positive_claim", float(r518["systems"]["Latin_Macer_1Line_Verse_Top68"]["odd_even_pos_p"])),
        ("exp519_posctrl_disjoint_enc_macer_qap_perm", "positive_claim", float(r519["PosCtrl_Disjoint_EncMacer_PosAnchored"]["blind_even_pmi_perm_p_500x"])),
        ("exp519_ms408_pure25_vs_macer_zeropos_qap_perm", "positive_claim", float(r519["AttackA_MS408_vs_Macer_ZeroPos"]["blind_even_pmi_perm_p_500x"])),
        ("exp519_ms408_pure25_vs_apicius_zeropos_qap_perm", "positive_claim", float(r519["AttackB_MS408_vs_Apicius_ZeroPos"]["blind_even_pmi_perm_p_500x"])),
        ("exp519_negctrl_ms408_vs_vitruvius_qap_null_check", "null_result", float(r519["NegCtrl_MS408_vs_Vitruvius_PosAnchored"]["blind_even_pmi_perm_p_500x"])),
        ("exp522_ms408_herbal_q20_homonymy_gap_null_check", "null_result", float(r522["MS408_HerbalA_vs_Q20"]["wilcoxon_p_gap_gt_0"])),
        ("exp522_latin_uncomp_macer_apicius_drift_wilcoxon", "positive_claim", float(r522["Latin_Uncompressed_Macer_vs_Apicius"]["wilcoxon_p_gap_gt_0"])),
        ("exp523_macer_apicius_exact_role_agree_null_check", "null_result", float(r523["cross_corpus_role_agreement"]["perm_p_1000x"])),
        ("exp524_68roots_k5_blind_even_cohesion_null_check", "null_result", float(r524["blind_even_family_cohesion"]["perm_p_1000x"])),
        ("exp525_1line_top50_templates_odd_even_spearman", "positive_claim", float(r525["blind_odd_even_top50_template_p"])),
        ("exp525_1line_template_entropy_compression_perm", "positive_claim", float(r525["entropy_perm_p_200x"])),
        ("exp527_section_1line_template_herbal_q20_jsd_perm", "positive_claim", float(r527["section_template_specialization"]["HerbalA_vs_Q20"]["perm_p_500x"])),
        ("exp527_section_1line_template_herbal_balneo_jsd_perm", "positive_claim", float(r527["section_template_specialization"]["HerbalA_vs_Balneo"]["perm_p_500x"])),
        ("exp527_p0_vs_body_1line_template_jsd_null_check", "null_result", float(r527["paragraph_header_P0_vs_body"]["perm_p_500x"])),
        ("exp528_herbalA_p0_roots_visual_distant_mantel_null_check", "null_result", float(r528["mantel_P0_pure_roots_vs_16d_visuals"]["distant_df_ge10_perm_p"])),
        ("exp530_q20_same_vs_diff_folio_card_jaccard_mwu", "positive_claim", float(r530["by_section"]["Q20"]["mw_p_same_gt_diff"])),
        ("exp530_balneo_adj_vs_nonadj_card_jaccard_mwu", "positive_claim", float(r530["by_section"]["Balneo"]["mw_p_adj_gt_nonadj"])),
        ("exp531_4gram_subst_vs_nonsubst_blind_even_cos_mwu", "positive_claim", float(r531["context_4gram_1slot_minimal_pairs"]["mw_p_subst_gt_nonsubst"])),
        ("exp532_q20_star_para_open_vs_close_jsd_perm", "positive_claim", float(r532["pure68_root_jsd_progression"]["Opening_vs_Closing"]["perm_p_500x"])),
        ("exp532_q20_star_para_vertical_root_pos_odd_even_spearman", "positive_claim", float(r532["blind_odd_even_vertical_root_pos"]["p_value"])),
        ("exp533_vertical_vs_horizontal_pos_orthogonality_null_check", "null_result", float(r533["correlations_with_q20_vertical_paragraph_pos"]["vertical_pos_vs_horizontal_inline_pos"]["p_value"])),
        ("exp535_balneo_open_vs_close_jsd_perm", "positive_claim", float(r535["by_section"]["Balneo"]["open_vs_close_perm_p"])),
        ("exp535_balneo_odd_even_vpos_spearman", "positive_claim", float(r535["by_section"]["Balneo"]["odd_even_vpos_p"])),
        ("exp535_cross_section_balneo_vs_q20_vpos_spearman", "positive_claim", float(r535["cross_section_vertical_root_pos"]["Balneo_vs_Q20"]["p_value"])),
        ("exp535_herbalA_odd_even_vpos_null_check", "null_result", float(r535["by_section"]["Herbal_A"]["odd_even_vpos_p"])),
        ("exp536_balneo_q20_line0_removed_vpos_null_check", "null_result", float(r536["balneo_vs_q20_line0_removed_control"]["p_value"])),
        ("exp536_vpos_vs_qo_prefix_driver_spearman", "positive_claim", float(r536["morphological_drivers_of_vertical_pos"]["qo_pct"]["p_value"])),
        ("exp537_zero_shot_other_prose_vpos_spearman", "positive_claim", float(r537["zero_shot_transfers"]["Unseen_Other_Prose"]["p_value"])),
        ("exp537_zero_shot_herbalB_vpos_spearman", "positive_claim", float(r537["zero_shot_transfers"]["Unseen_Herbal_B"]["p_value"])),
        ("exp538_latin_macer_76ch_odd_even_vpos_spearman", "positive_claim", float(r538["Authentic_Latin_Macer_76Chapters"]["odd_even_vertical_p"])),
        ("exp539_line0_own_body_preview_vs_same_folio_wilcoxon", "positive_claim", float(r539["section_preview_tests"]["ALL_CURRIER_B_PROSE"]["pure_roots_p_vs_same_folio"])),
        ("exp539_q20_line0_own_body_preview_vs_same_folio_wilcoxon", "positive_claim", float(r539["section_preview_tests"]["Q20"]["pure_roots_p_vs_same_folio"])),
        ("exp540_line0_words1plus_pf_gallows_enrichment_chi2", "positive_claim", float(r540["line0_words1plus_vs_body_words1plus"]["features"]["pf_gallows"]["p_value"])),
        ("exp540_word0_removed_balneo_q20_vertical_spearman", "positive_claim", float(r540["word0_removal_vertical_correlation_test"]["no_line0_word0_p"])),
        ("exp541_para_final_vs_body_line_final_m_drop_chi2", "positive_claim", float(r541["para_final_vs_body_line_final_word"]["candidate_endings"]["-m"]["p_value"])),
        ("exp541_para_final_ending_odd_even_replication_spearman", "positive_claim", float(r541["para_final_vs_body_line_final_word"]["odd_to_even_ending_enrichment_p"])),
        ("exp542_length_matched_continuing_vs_para_final_m_cmh", "positive_claim", float(r542["groups"]["CurrierB_Other"]["length_matched_mh_all"]["cmh_p"])),
        ("exp542_continuing_line_len_vs_m_spearman", "positive_claim", float(r542["groups"]["CurrierB_Other"]["length_vs_m_spearman_continuing"]["p"])),
        ("exp542_herbalA_length_matched_m_null_check", "null_result", float(r542["groups"]["Herbal_A"]["length_matched_mh_all"]["cmh_p"])),
        ("exp543_line0_w1plus_pf_own_body_echo_null_check", "null_result", float(r543["own_body_echo_w1plus"]["within_folio_perm_p_1000x"])),
        ("exp544_line0_top6_framing_body_cohesion_perm", "positive_claim", float(r544["ALL_CurrierB_Other"]["frame_top6_key"]["cohesion_perm_p_1000x"])),
        ("exp544_line0_top6_framing_blind_odd_even_perm", "positive_claim", float(r544["ALL_CurrierB_Other"]["frame_top6_key"]["blind_acc_perm_p_500x"])),
        ("exp544_line0_top6_framing_para_len_null_check", "null_result", float(r544["ALL_CurrierB_Other"]["frame_top6_key"]["kruskal_lines_p"])),
        ("exp545_line0_nonpf_own_body_preview_wilcoxon", "positive_claim", float(r545["line0_pf_vs_nonpf_preview"]["non_pf_line0"]["wilcoxon_p"])),
        ("exp545_line0_pf_only_own_body_preview_null_check", "null_result", float(r545["line0_pf_vs_nonpf_preview"]["pf_only_line0"]["wilcoxon_p"])),
        ("exp545_preview_vs_pharma_lf_null_check", "null_result", float(r545["preview_lift_vs_diagram_labels"]["vs_pharma_lf_p"])),
        ("exp546_m_vs_nonm_interior_roots_perm", "positive_claim", float(r546["interior_root_anatomy_excl_final_word"]["length_stratified_perm_p_500x"])),
        ("exp546_m_vs_nonm_interior_roots_odd_even_spearman", "positive_claim", float(r546["interior_root_anatomy_excl_final_word"]["blind_odd_even_root_lor_p"])),
        ("exp546_m_to_next_line_w0_prefix_perm", "positive_claim", float(r546["next_line_coupling"]["next_w0_prefix_perm_p_500x"])),
        ("exp547_within_folio_para_disp_odd_even_null_check", "null_result", float(r547["blind_odd_even_replication"]["p_value"])),
        ("exp548_m_to_next_w0_qo_suppression_fisher", "positive_claim", float(next(x["fisher_p"] for x in r548["next_line_w0_prefix_profile"]["ranked_prefixes"] if x["prefix"] == "qo"))),
        ("exp548_m_flowchart_interaction_null_check", "null_result", float(r548["exp464_clockwise_flowchart_interaction"]["fisher_p"])),
        ("exp549_line0_p_vs_f_rel_pos_mw", "positive_claim", float(r549["p_vs_f_positioning"]["pos_mw_p"])),
        ("exp549_line0_pf_balneo_q20_spearman", "positive_claim", float(r549["cross_section_pf_lexicon_sharing"]["balneo_vs_q20_spearman_p"])),
        ("exp549_line0_pf_nonpf_coocc_mi_perm", "positive_claim", float(r549["same_line0_pf_to_nonpf_cooccurrence"]["perm_p_500x"])),
        ("exp550_within_folio_68roots_split_half_wilcoxon", "positive_claim", float(r550["split_half_own_para_vs_same_folio_peer"]["single_68roots"]["wilcoxon_p"])),
        ("exp550_within_folio_modifiers29_split_half_wilcoxon", "positive_claim", float(r550["split_half_own_para_vs_same_folio_peer"]["modifiers_29"]["wilcoxon_p"])),
        ("exp550_modifier29_disp_odd_even_null_check", "null_result", float(r550["modifier29_dispersion_odd_even"]["p_value"])),
        ("exp551_m_to_next_qo_blind_even_fisher", "positive_claim", float(r551["blind_odd_even_m_vs_nonm"]["Even"]["fisher_p"])),
        ("exp551_five_endings_next_qo_odd_even_spearman", "positive_claim", float(r551["five_endings_to_next_w0_qo"]["blind_odd_even_p"])),
        ("exp551_own_line_interior_qo_null_check", "null_result", float(r551["spatial_scope"]["own_line_interior_mw_p"])),
        ("exp552_section_p_vs_f_chi2", "positive_claim", float(r552["section_p_vs_f_distribution"]["p_value"])),
        ("exp552_p_only_vs_f_only_body_null_check", "null_result", float(r552["p_only_vs_f_only_tests"]["body_roots_perm_p_500x"])),
        ("exp553_roots68_vs_mods29_lift_spearman", "positive_claim", float(r553["lift_correlation"]["p_value"])),
        ("exp554_m_next_line_template_null_check", "null_result", float(r554["next_line_template_distribution"]["length_stratified_perm_p_500x"])),
        ("exp555_same_scribe2_herbalB_vs_balneo_f_fisher", "positive_claim", float(r555["controlled_contrasts"]["same_scribe2_HerbalB_vs_Balneo"]["fisher_p"])),
        ("exp555_same_scribe3_herbalB_vs_q20_f_fisher", "positive_claim", float(r555["controlled_contrasts"]["same_scribe3_HerbalB_vs_Q20"]["fisher_p"])),
        ("exp555_same_genre_herbalB_s2_vs_s3_null_check", "null_result", float(r555["controlled_contrasts"]["same_genre_HerbalB_S2_vs_S3"]["fisher_p"])),
        ("exp556_outer_affixes_only_para_retrieval_wilcoxon", "positive_claim", float(r556["layer_results"]["L3_Affixes_only"]["wilcoxon_p"])),
        ("exp556_body_3layer_stack_para_retrieval_wilcoxon", "positive_claim", float(r556["layer_results"]["ABL_minus_Line0"]["wilcoxon_p"])),
        ("exp557_suffixes_only_para_retrieval_wilcoxon", "positive_claim", float(r557["prefix_vs_suffix_retrieval"]["suffixes_only"]["wilcoxon_p"])),
        ("exp557_per_affix_dispersion_odd_even_spearman", "positive_claim", float(r557["per_affix_dispersion_odd_even"]["p_value"])),
        ("exp558_herbalB_f_qb_vs_ha_overlap_null_check", "null_result", float(r558["herbalB_f_stem_similarity"]["qb_vs_ha_token_overlap_fisher_p"])),
        ("exp559_latin_macer_stems_para_retrieval_wilcoxon", "positive_claim", float(r559["partA_external_latin_showdown"]["Latin_Macer_Floridus_11c"]["stems_wilcoxon_p"])),
        ("exp559_latin_apicius_stems_para_retrieval_wilcoxon", "positive_claim", float(r559["partA_external_latin_showdown"]["Latin_Apicius_Recipes"]["stems_wilcoxon_p"])),
        ("exp559_para_disp_vs_diagram_label_null_check", "null_result", float(r559["partB_physical_diagram_label_bridge"]["para_dispersion_vs_diagram_rate_p"])),
        ("exp560_suffix_15pair_tradeoff_odd_even_spearman", "positive_claim", float(r560["matrix_15pair_replications"]["blind_odd_even_p"])),
        ("exp560_within_folio_edy_vs_ey_tradeoff_spearman", "positive_claim", float(r560["edy_vs_ey_headline"]["all"]["p"])),
        ("exp561_line0_suffix_to_body_suffix_preview_wilcoxon", "positive_claim", float(r561["line0_suffix_to_body_suffix_preview"]["l0_all"]["wilcoxon_p"])),
        ("exp561_pf_stem_vs_body_edy_ey_null_check", "null_result", float(r561["pf_stem_vs_body_edy_ey_balance"]["kruskal_p"])),
        ("exp562_ms408_edyey_vs_orol_tradeoff_spearman", "positive_claim", float(r562["partA_verb_vs_noun_tradeoff"]["MS408_CurrierB_edyey_vs_orol"]["p_value"])),
        ("exp562_latin_apicius_verb_vs_noun_tradeoff_spearman", "positive_claim", float(r562["partA_verb_vs_noun_tradeoff"]["Latin_Apicius_Recipes"]["p_value"])),
        ("exp562_balneo_visual_predicate_idx_null_check", "null_result", float(r562["partB_physical_illustration_bridge"]["Balneo_folios"]["tests"]["blue_pigment_pct"]["predicate_idx_p"])),
        ("exp563_edy_vs_ey_same_stem_line_pos_wilcoxon", "positive_claim", float(r563["line_position_edy_minus_ey"]["wilcoxon_p"])),
        ("exp563_edy_vs_ey_same_stem_next_qo_wilcoxon", "positive_claim", float(r563["next_qo_attraction_edy_minus_ey"]["wilcoxon_p"])),
        ("exp564_edy_vs_in_para_roots_within_folio_perm", "positive_claim", float(r564["body_pure68_root_contrast"]["within_folio_perm_p_500x"])),
        ("exp564_edy_vs_in_para_roots_odd_even_spearman", "positive_claim", float(r564["body_pure68_root_contrast"]["blind_odd_even_root_lor_p"])),
        ("exp565_apicius_6suffix_blind_even_720perm", "positive_claim", float(r565["corpora_blind_even_720perm"]["Apicius_Recipes_Target"]["blind_even_exact_720perm_p"])),
        ("exp565_vitruvius_negctrl_6suffix_blind_even_720perm", "exploratory", float(r565["corpora_blind_even_720perm"]["Vitruvius_Architecture_NegCtrl"]["blind_even_exact_720perm_p"])),
        ("exp566_disjoint_edy_vs_in_roots_perm", "positive_claim", float(r566["strict_disjoint_within_folio_perm_p"])),
        ("exp566_disjoint_edy_vs_in_qo_mwu", "positive_claim", float(r566["disjoint_qo_mwu_p"])),
        ("exp566_disjoint_edy_vs_in_odd_even_null_check", "null_result", float(r566["strict_disjoint_odd_even_p"])),
        ("exp567_edy_vs_ey_prev_edy_self_chain_wilcoxon", "positive_claim", float(r567["all_currier_b"]["prev_suffix_diff_pp"]["edy"]["wilcoxon_p"])),
        ("exp567_edy_vs_ey_prev_ey_self_chain_wilcoxon", "positive_claim", float(r567["all_currier_b"]["prev_suffix_diff_pp"]["ey"]["wilcoxon_p"])),
        ("exp568_physical_labels_edy_collapse_fisher", "positive_claim", float(r568["part_b_physical_label_anchor"]["edy_collapse_all_labels_vs_prose_p"])),
        ("exp568_within_balneo_labels_y_surge_fisher", "positive_claim", float(r568["part_b_physical_label_anchor"]["within_balneo_ln_vs_prose_y_p"])),
        ("exp568_4label_types_6suffix_chi2", "positive_claim", float(r568["part_b_physical_label_anchor"]["label_4type_x_6suffix_p"])),
        ("exp568_shuffled_italian_720perm_mirage_check", "exploratory", float(r568["part_a_external_720_bijection"]["shuffled_italian_negctrl"]["blind_even_exact_720perm_p"])),
        ("exp569_inline_edy_ey_self_chain_fisher", "positive_claim", float(r569["inline_adjacent_edy_ey"]["all"]["fisher_p"])),
        ("exp569_linewrap_last_to_first_edy_ey_fisher", "positive_claim", float(r569["line_wrap_last_edy_ey_to_next_first_edy_ey"]["all"]["fisher_p"])),
        ("exp570_balneo_shared_stem_label_y_vs_prose_edy_fisher", "positive_claim", float(r570["shared_stem_controlled_y_vs_edy_shift"]["fisher_p"])),
        ("exp570_balneo_same_folio_label_stem_null_check", "null_result", float(r570["same_folio_all_balneo_labels_to_prose_any_stem"]["perm_p_1000x"])),
        ("exp571_zodiac_solstice_y_vs_edyey_fisher", "positive_claim", float(r571["part_a_zodiac_solstice_6suffix"]["y_vs_edyey_pre_vs_post_p"])),
        ("exp571_pharma_lf_y_vs_olor_q20_line_pos_mwu", "positive_claim", float(r571["part_b_pharma_lf_y_vs_olor_prose_transfer"]["q20_line_pos_mwu_p"])),
        ("exp571_pharma_lf_y_vs_olor_herbalA_line_pos_mwu", "positive_claim", float(r571["part_b_pharma_lf_y_vs_olor_prose_transfer"]["herbalA_line_pos_mwu_p"])),
        ("exp572_edy_ey_centered_line0_spearman", "positive_claim", float(r572["driver2_within_folio_line0_centered"]["all_p"])),
        ("exp572_edy_ey_vertical_page_drift_spearman", "positive_claim", float(r572["driver4_vertical_page_order_centered"]["all_p"])),
        ("exp572_edy_ey_adjacent_para_carryover_mwu", "positive_claim", float(r572["driver3_within_folio_adjacent_vs_nonadjacent_para_diff"]["mwu_p_less"])),
        ("exp573_same_stem_y_vs_olor_currierB_wilcoxon", "positive_claim", float(r573["part1_same_stem_minimal_pairs_y_vs_olor"]["currier_b_all"]["wilcoxon_p"])),
        ("exp573_same_stem_y_vs_olor_herbalA_wilcoxon", "positive_claim", float(r573["part1_same_stem_minimal_pairs_y_vs_olor"]["herbal_a_only"]["wilcoxon_p"])),
        ("exp573_pharma_lf_bare_stem_q20_null_check", "null_result", float(r573["part2_bare_stem_control_excluding_y_ol_or_suffixes"]["q20_other_suffix_mwu_p"])),
        ("exp574_zodiac_rings_post_solstice_edy_fisher", "positive_claim", float(r574["part3_zodiac_circular_rings"]["ring_edy_pre_vs_post_p"])),
        ("exp574_zodiac_lz_post_solstice_edy_fisher", "positive_claim", float(r574["part2_vowel_confound_control"]["edy_vs_all_other_pre_vs_post_p"])),
        ("exp575_q20_top_to_bottom_edy_ey_drift_spearman", "positive_claim", float(r575["by_section"]["Q20"]["p"])),
        ("exp575_verso_top_to_bottom_edy_ey_drift_spearman", "positive_claim", float(r575["by_recto_verso"]["Verso"]["p"])),
        ("exp575_sawtooth_recto_bot_to_verso_top_wilcoxon", "positive_claim", float(r575["sawtooth_recto_bottom_to_verso_top"]["wilcoxon_p"])),
        ("exp576_6suffix_same_stem_pos_odd_even_spearman", "positive_claim", float(r576["blind_odd_even_replication"]["pos_p"])),
        ("exp576_6suffix_same_stem_next_qo_odd_even_spearman", "positive_claim", float(r576["blind_odd_even_replication"]["next_qo_p"])),
        ("exp577_zodiac_12month_label_edy_spearman", "positive_claim", float(r577["monotonic_12month_progression"]["label_edy_p"])),
        ("exp577_zodiac_12month_pooled_edy_spearman", "positive_claim", float(r577["monotonic_12month_progression"]["pooled_edy_p"])),
        ("exp577_zodiac_within_f72_foldout_edy_fisher", "positive_claim", float(r577["physical_confound_controls"]["within_f72_foldout_p"])),
        ("exp577_zodiac_12month_qo_dialect_null_check", "null_result", float(r577["dialect_independence_controls_12month"]["pooled_qo_p"])),
        ("exp578_q20_verso_top_to_bottom_edy_ey_spearman", "positive_claim", float(r578["section_x_side_2x2"]["Q20_Verso"]["p"])),
        ("exp578_balneo_verso_top_to_bottom_edy_ey_spearman", "positive_claim", float(r578["section_x_side_2x2"]["Balneo_Verso"]["p"])),
        ("exp578_facing_opening_verso_bot_to_recto_top_wilcoxon", "positive_claim", float(r578["facing_opening_verso_bot_to_next_recto_top"]["wilcoxon_p"])),
        ("exp579_in_suffix_stem_cosine_isolation_mwu", "positive_claim", float(r579["stem_cosine_isolation_test"]["mwu_p_in_less"])),
        ("exp580_zodiac_12month_label_y_drop_spearman", "positive_claim", float(r580["part_a_6suffix_12month_scan"]["y"]["label_p"])),
        ("exp581_top5_in_words_line_pos_kruskal", "positive_claim", float(r581["kruskal_line_pos_p"])),
        ("exp581_aiin_vs_daiin_prev_particle_fisher", "positive_claim", float(r581["aiin_vs_daiin_preceded_by_or_ol_ar_al"]["fisher_p"])),
        ("exp582_verso_ey_rise_spearman", "positive_claim", float(r582["feature_scan_ranked"][0]["verso_p"])),
        ("exp582_verso_q20_balneo_12feat_spearman", "positive_claim", float(r582["q20_vs_balneo_verso_12feat_p"])),
        ("exp583_zodiac_dual_solstice_anchor_spearman", "positive_claim", float(r583["part_a_zodiac_dual_solstice_anchors"]["anchor1_ve_vs_anchor2_edy_p"])),
        ("exp584_pair_aiin_vs_daiin_left_context_perm", "positive_claim", float(r584["left_context_suffix_comparison"]["pair_vs_daiin"]["perm_p"])),
        ("exp584_pair_aiin_vs_daiin_pos_null_check", "null_result", float(r584["line_position"]["pair_vs_daiin_mwu_p"])),
        ("exp585_verso_interior_only_paragraphs_spearman", "positive_claim", float(r585["endpoint_removal_controls"]["strictly_interior_paragraphs_only"]["p"])),
        ("exp585_verso_outer_bifolia_spearman", "positive_claim", float(r585["quire_codicology_controls"]["outer_bifolia"]["p"])),
        ("exp586_oos_astro_cosmo_ve_edy_lock_null_check", "null_result", float(r586["oos_dual_anchor_ve_vs_edy_lock"]["p"])),
        ("exp586_astro_vs_cosmo_solstice_score_null_check", "null_result", float(r586["section_A_astro_vs_section_C_cosmo"]["mwu_p"])),
        ("exp587_pair_aiin_vs_daiin_left_odd_even_spearman", "positive_claim", float(r587["blind_odd_even_left_log_or_p"])),
        ("exp587_pair_aiin_vs_daiin_line_start_fisher", "positive_claim", float(r587["left_categories_ranked"][0]["fisher_p"])),
        ("exp588_same_leaf_verso_vs_recto_edy_slope_wilcoxon", "positive_claim", float(r588["paired_recto_vs_verso"]["edy_slope"]["wilcoxon_p"])),
        ("exp588_same_leaf_recto_vs_verso_n_paras_null_check", "null_result", float(r588["paired_recto_vs_verso"]["n_paragraphs"]["wilcoxon_p"])),
        ("exp589_zodiac_outer_nymphs_ve_solstice_fisher", "positive_claim", float(r589["concentric_layers"]["OUTER_NYMPHS"]["ve_p"])),
        ("exp589_zodiac_inner_nymphs_ve_solstice_fisher", "positive_claim", float(r589["concentric_layers"]["INNER_NYMPHS"]["ve_p"])),
        ("exp589_zodiac_outer_ring_ve_solstice_fisher", "positive_claim", float(r589["concentric_layers"]["OUTER_RING"]["ve_p"])),
        ("exp590_currier_a_vs_b_no_edy_left_trigger_spearman", "positive_claim", float(r590["cross_dialect_currier_a_vs_b_no_edy_p"])),
        ("exp590_currier_a_odd_even_small_n_null_check", "null_result", float(r590["currier_a_blind_odd_even_p"])),
        ("exp591_currier_a_verso_qo_slope_vs_zero_wilcoxon", "positive_claim", float(r591["paired_leaf_metrics"]["slope_qo"]["verso_vs_zero_p"])),
        ("exp591_currier_a_same_leaf_verso_vs_recto_qo_slope_wilcoxon", "positive_claim", float(r591["paired_leaf_metrics"]["slope_qo"]["wilcoxon_p"])),
        ("exp591_currier_a_same_leaf_verso_vs_recto_ch_sh_slope_wilcoxon", "positive_claim", float(r591["paired_leaf_metrics"]["slope_ch_sh"]["wilcoxon_p"])),
        ("exp591_currier_a_same_leaf_y_slope_null_check", "null_result", float(r591["paired_leaf_metrics"]["slope_y"]["wilcoxon_p"])),
        ("exp592_ms408_currierB_left_gt_right_asym_boot", "positive_claim", max(float(r592["comparisons"][0]["boot_p_left_gt_right"]), 1.0 / 501.0)),
        ("exp592_latin_celsus_2ndpos_left_gt_right_asym_boot", "positive_claim", max(float(r592["comparisons"][8]["boot_p_left_gt_right"]), 1.0 / 501.0)),
        ("exp592_latin_apicius_et_vs_prep_left_gt_right_null_check", "null_result", float(r592["comparisons"][2]["boot_p_left_gt_right"])),
        ("exp593_currier_a_within_para_verso_qo_vs_zero_wilcoxon", "positive_claim", float(r593["within_paragraph_slope_paired"]["currier_a_within_para_qo"]["b_vs_zero_p"])),
        ("exp593_currier_a_within_para_verso_vs_recto_qo_wilcoxon", "positive_claim", float(r593["within_paragraph_slope_paired"]["currier_a_within_para_qo"]["wilcoxon_p"])),
        ("exp593_currier_b_facing_opening_verso_vs_recto_ey_wilcoxon", "positive_claim", float(r593["physical_facing_opening_fNv_vs_fN1r"]["currier_b_q20_balneo"]["slope_ey"]["wilcoxon_p"])),
        ("exp593_currier_a_line_shuffle_perm", "positive_claim", max(float(r593["line_shuffle_negative_control_200x"]["currier_a_qo_perm_p"]), 1.0 / 201.0)),
        ("exp593_herbal_b_same_leaf_edy_null_check", "null_result", float(r593["herbal_b_same_leaf"]["metrics"]["slope_edy"]["wilcoxon_p"])),
        ("exp594_closed_class_22target_asym_odd_even_pearson", "positive_claim", float(r594["blind_odd_even_replication"]["pearson_p"])),
        ("exp594_closed_class_22target_asym_odd_even_spearman", "positive_claim", float(r594["blind_odd_even_replication"]["spearman_p"])),
        ("exp594_ol_left_triggered_boot", "positive_claim", max(float(next(x["boot_p_l_gt_r"] for x in r594["atlas_sorted_by_asym"] if x["target"] == "ol")), 1.0 / 401.0)),
        ("exp596_currier_a_top20_asym_odd_even_pearson", "positive_claim", float(r596["blind_odd_even_replication"]["pearson_p"])),
        ("exp596_currier_a_vs_b_14shared_asym_pearson", "positive_claim", float(r596["cross_dialect_currier_a_vs_b"]["pearson_p"])),
        ("exp596_currier_a_sho_right_governing_boot", "positive_claim", max(float(next(x["boot_p_r_gt_l"] for x in r596["atlas_sorted_by_asym"] if x["target"] == "sho")), 1.0 / 401.0)),
        ("exp597_currier_b_verso_ey_rel_page_y_ols", "positive_claim", float(r597["currier_b_q20_balneo_ey"]["ols_verso"]["predictors"]["rel_page_y"]["p_value"])),
        ("exp597_currier_b_uniform_width_verso_vs_recto_ey_wilcoxon", "positive_claim", float(r597["currier_b_q20_balneo_ey"]["uniform_width_only_control"]["paired_wilcoxon_p"])),
        ("exp597_currier_a_verso_qo_rel_page_y_ols", "positive_claim", float(r597["currier_a_qo"]["ols_verso"]["predictors"]["rel_page_y"]["p_value"])),
        ("exp597_currier_b_recto_ey_rel_page_y_null_check", "null_result", float(r597["currier_b_q20_balneo_ey"]["ols_recto"]["predictors"]["rel_page_y"]["p_value"])),
        ("exp597_currier_b_verso_ey_line_len_null_check", "null_result", float(r597["currier_b_q20_balneo_ey"]["ols_verso"]["predictors"]["line_len"]["p_value"])),
        ("exp599_currier_a_sho_governs_right_gallows_fisher", "positive_claim", float(r599["sho_currier_a_right_profile"]["next_prefix_enrichment"][0]["fisher_p"])),
        ("exp599_currier_a_sho_avoids_right_da_fisher", "positive_claim", float(r599["sho_currier_a_right_profile"]["next_prefix_enrichment"][-1]["fisher_p"])),
        ("exp599_sho_currier_a_vs_b_freq_drop_fisher", "positive_claim", float(r599["currier_a_vs_b_frequency_shift"][0]["fisher_p"])),
        ("exp599_sho_12cat_prefix_odd_even_null_check", "null_result", float(r599["sho_blind_odd_even_replication"]["prefix_spearman_p"])),
        ("exp602_currier_b_top50_wholeword_asym_odd_even_pearson", "positive_claim", float(r602["blind_odd_even_replication"]["pearson_p"])),
        ("exp602_currier_b_right_to_left_constituent_coupling_fisher", "positive_claim", float(r602["constituent_coupling_R_to_L"]["fisher_p"])),
        ("exp602_currier_b_right_to_left_shuf_negctrl_null_check", "null_result", float(r602["constituent_coupling_R_to_L"]["shuf_negctrl_p"])),
        ("exp603_gregory_odd_leaves_curA_verso_qo_wilcoxon", "positive_claim", float(r603["gregorys_rule_odd_vs_even_leaves"]["currier_a_qo_odd_leaves"]["verso_vs_zero_p"])),
        ("exp603_gregory_even_leaves_curA_verso_qo_wilcoxon", "positive_claim", float(r603["gregorys_rule_odd_vs_even_leaves"]["currier_a_qo_even_leaves"]["verso_vs_zero_p"])),
        ("exp603_scribe3_q20_verso_vs_recto_ey_wilcoxon", "positive_claim", float(r603["per_scribe_paired_leaves"]["Scribe3_Q20_ey"]["paired_p"])),
        ("exp604_posctrl_encrypted_celsus_top15_qap_perm", "positive_claim", float(r604["comparisons"][0]["blind_even_perm_p"])),
        ("exp604_ms408_vs_latin_macer_top15_qap_perm", "positive_claim", float(r604["comparisons"][3]["blind_even_perm_p"])),
        ("exp604_negctrl2_shuffled_ms408_vs_celsus_null_check", "null_result", float(r604["comparisons"][6]["blind_even_perm_p"])),
        ("exp605_rl_constituent_right_outer_qo_blocker_fisher", "positive_claim", float(r605["full_currier_b"]["right_outer_W_plus_2"][-1]["fisher_p"])),
        ("exp605_rl_constituent_left_outer_odd_even_spearman", "positive_claim", float(r605["blind_odd_even_replication"]["left_outer_W_minus_1"]["spearman_p"])),
        ("exp606_verso_ey_interior_Q1_to_Q4_excl_bottom20_spearman", "positive_claim", float(r606["currier_b_q20_balneo_ey"]["verso"]["interior_Q1_to_Q4_excl_bottom20_p"])),
        ("exp606_verso_qo_full_page_spearman", "positive_claim", float(r606["currier_a_qo"]["verso"]["full_page_spearman_p"])),
        ("exp606_recto_ey_full_page_null_check", "null_result", float(r606["currier_b_q20_balneo_ey"]["recto"]["full_page_spearman_p"])),
        ("exp607_fwd_latin_celsus_top15_qap_perm", "positive_claim", float(r607["comparisons"][5]["blind_even_perm_p"])),
        ("exp607_chinese_bencao_top15_qap_null_check", "null_result", float(r607["comparisons"][7]["blind_even_perm_p"])),
        ("exp607_negctrl_shuffled_ms408_vs_macer_null_check", "null_result", float(r607["comparisons"][9]["blind_even_perm_p"])),
        ("exp608_rl_vs_standalone_lpost_qo_ablation_fisher", "positive_claim", float(r608["full_currier_b"]["direct_ablation_RL_vs_standalone_L_POST"]["fisher_p"])),
        ("exp608_xline_m_qo_blocker_fisher", "positive_claim", float(r608["full_currier_b"]["crossline_triggers"][0]["fisher_p"])),
        ("exp608_odd_even_26trigger_qo_profile_spearman", "positive_claim", float(r608["blind_odd_vs_even_trigger_profile_replication"]["spearman_p"])),
        ("exp608_negctrl_shuffled_rl_qo_null_check", "null_result", float(r608["shuffled_negative_control"]["INLINE_RL_PHRASE"]["fisher_p"])),
        ("exp609_currier_b_ey_paired_leaf_q5_verso_overshoot_wilcoxon", "positive_claim", float(r609["analyses"][0]["all_paired_leaves"]["Q5_bottom20_pct"]["wilcoxon_p"])),
        ("exp609_currier_a_qo_paired_leaf_q5_verso_undershoot_wilcoxon", "positive_claim", float(r609["analyses"][3]["all_paired_leaves"]["Q5_bottom20_pct"]["wilcoxon_p"])),
        ("exp609_currier_b_ey_whole_page_mean_conserved_null_check", "null_result", float(r609["analyses"][0]["all_paired_leaves"]["whole_page_mean_pct"]["wilcoxon_p"])),
        ("exp610_posctrl_encrypted_macer_pure_antisym_qap_perm", "positive_claim", float(r610["comparisons"][0]["pure_antisymmetric_A"]["blind_even_perm_p"])),
        ("exp610_rev_celsus_mirror_pure_antisym_qap_perm", "positive_claim", float(r610["comparisons"][6]["pure_antisymmetric_A"]["blind_even_perm_p"])),
        ("exp610_negctrl_shuffled_ms408_pure_antisym_null_check", "null_result", float(r610["comparisons"][9]["pure_antisymmetric_A"]["blind_even_perm_p"])),
        ("exp611_ms408_low_antisym_vs_celsus_200x_boot", "positive_claim", float(r611["token_matched_200x_bootstrap_vs_ms408"]["Latin_Celsus"]["empirical_p_ms408_lower"])),
        ("exp611_ms408_low_antisym_vs_old_italian_200x_boot", "positive_claim", float(r611["token_matched_200x_bootstrap_vs_ms408"]["Old_Italian"]["empirical_p_ms408_lower"])),
        ("exp611_ms408_odd_even_S_replication_pearson", "positive_claim", float(r611["section_and_dialect_isolation"]["MS408_Currier_B_Full"]["odd_even_S_p"])),
        ("exp612_post_qo_avoid_line_end_fisher", "positive_claim", float(r612["post_qo_W_plus_1_full"][-1]["fisher_p"])),
        ("exp612_post_m_next_line_w1_edy_drop_fisher", "positive_claim", float(r612["line_final_m_anatomy"]["next_line_W1_after_m"][-1]["fisher_p"])),
        ("exp612_m_lines_longer_mwu", "positive_claim", float(r612["line_final_m_anatomy"]["line_length"]["mwu_p"])),
        ("exp613_apicius_odd_even_S_replication_pearson", "positive_claim", float(r613["all_corpora"][8]["odd_even_S_p"])),
        ("exp613_timm_schinner_A_flow_null_check", "null_result", float(r613["all_corpora"][13]["odd_even_A_p"])),
        ("exp613_shuffled_ms408_A_flow_null_check", "null_result", float(r613["all_corpora"][14]["odd_even_A_p"])),
        ("exp614_L3_allomorph_collapse_S_replication_pearson", "positive_claim", float(r614["collapse_levels"]["L3_Collapse_L2_plus_aral_orol"]["odd_even_S_p"])),
        ("exp614_L3_allomorph_collapse_recovery_null_check", "null_result", float(r614["random_6pair_merge_negctrl_50x"]["empirical_p_L3_gt_random_merge"])),
        ("exp615_continuing_m_len_matched_w0_qo_drop_fisher", "positive_claim", float(r615["within_paragraph_continuing_len8_to_12"]["W0_P_qo"]["fisher_p"])),
        ("exp615_continuing_m_len_matched_w1_edy_drop_fisher", "positive_claim", float(r615["within_paragraph_continuing_len8_to_12"]["W1_S_edy"]["fisher_p"])),
        ("exp615_cross_para_m_w0_qo_null_check", "null_result", float(r615["cross_paragraph_boundary_new_para_Line0"]["W0_P_qo"]["fisher_p"])),
        ("exp617_balneo_vs_q20_symmetric_S_pearson", "positive_claim", float(r617["cross_section_matrix_correlations"]["Balneo_vs_Q20_S"]["p"])),
        ("exp617_blind_even_2community_S_perm", "positive_claim", float(r617["blind_community_separation_tests"]["Blind_Even_Currier_B"]["perm_p_1000x"])),
        ("exp617_shuffled_even_line_register_S_perm", "positive_claim", float(r617["blind_community_separation_tests"]["NegCtrl_Shuffled_Even"]["perm_p_1000x"])),
        ("exp618_continuing_m_w2_qo_drop_fisher", "positive_claim", float(r618["spatial_decay_W0_to_W4plus"]["W2"]["P_qo"]["fisher_p"])),
        ("exp618_continuing_m_w3_qo_decay_null_check", "null_result", float(r618["spatial_decay_W0_to_W4plus"]["W3"]["P_qo"]["fisher_p"])),
        ("exp620_ms408_pure_wordorder_odd_even_A_pearson", "positive_claim", float(r620["corpora"][0]["pure_wordorder_M_obs_minus_M_shuf"]["odd_even_A_p"])),
        ("exp620_negctrl_shuffled_ms408_pure_A_null_check", "null_result", float(r620["corpora"][7]["pure_wordorder_M_obs_minus_M_shuf"]["odd_even_A_p"])),
        ("exp621_within_para_register_lag1_autocorr_perm", "positive_claim", float(r621["within_paragraph_register_autocorrelation"]["lag_1"]["perm_p_200x"])),
        ("exp621_continuing_m_len_matched_next_w02_register_flip_mwu", "positive_claim", float(r621["continuing_m_register_flip"]["length_matched_8_to_12"]["next_line_W0_to_W2_reg"]["mwu_p"])),
        ("exp621_continuing_m_even_folios_next_w02_register_flip_mwu", "positive_claim", float(r621["continuing_m_register_flip"]["even_folios"]["next_line_W0_to_W2_reg"]["mwu_p"])),
        ("exp623_para_in_folio_register_variance_perm", "positive_claim", float(r623["within_folio_paragraph_clustering_perm_200x"]["perm_p_200x"])),
        ("exp624_recto_commA_to_commB_page_drift_spearman", "positive_claim", float(r624["currier_b_all_quintiles"]["r"]["full_page_spearman_p"])),
        ("exp624_verso_commA_to_commB_page_drift_spearman", "positive_claim", float(r624["currier_b_all_quintiles"]["v"]["full_page_spearman_p"])),
        ("exp624_paired_leaf_R_morph_seesaw_null_check", "null_result", float(r624["paired_leaf_R_morph_test"]["seesaw_wilcoxon_p"])),
        ("exp625_posctrl_encrypted_macer_Mpure_qap_perm", "positive_claim", float(r625["comparisons"][0]["M_pure_wordorder"]["blind_even_perm_p"])),
        ("exp625_negctrl_shuffled_ms408_Mpure_qap_null_check", "null_result", float(r625["comparisons"][9]["M_pure_wordorder"]["blind_even_perm_p"])),
        ("exp626_recto_qo_universal_page_drop_spearman", "positive_claim", float(r626["classes"][0]["recto"]["spearman_p"])),
        ("exp626_verso_ey_specific_surge_spearman", "positive_claim", float(r626["classes"][2]["verso"]["spearman_p"])),
        ("exp626_recto_ey_flat_null_check", "null_result", float(r626["classes"][2]["recto"]["spearman_p"])),
        ("exp627_within_folio_demeaned_l0_to_body_register_spearman", "positive_claim", float(r627["all_multi_para_folios"]["within_folio_demeaned_l0_reg_vs_body_reg"]["spearman_p"])),
        ("exp627_l0_pf_rate_body_register_null_check", "null_result", float(r627["all_multi_para_folios"]["within_folio_demeaned_l0_pf_rate_vs_body_reg"]["spearman_p"])),
        ("exp628_all6_physical_labels_commB_anchor_fisher", "positive_claim", float(r628["diagram_labels_vs_currier_b_prose"]["ALL_6_Physical_Labels_Pooled"]["fisher_p_vs_ref"])),
        ("exp628_same_page_scribe2_balneo_labels_vs_prose_commB_fisher", "positive_claim", float(r628["same_page_scribe2_balneo_control"]["Balneo_Labels_Ln_plus_Lt_S2"]["fisher_p_vs_ref"])),
        ("exp629_recto_in_compensating_rise_spearman", "positive_claim", float(r629["recto"]["classes_sorted_by_delta"][1]["spearman_p"])),
        ("exp629_verso_ey_compensating_rise_spearman", "positive_claim", float(r629["verso"]["classes_sorted_by_delta"][0]["spearman_p"])),
        ("exp630_line0_w1end_commA_preview_spearman", "positive_claim", float(r630["predictors"]["W1_to_end_CommA_rate_vs_body_CommA"]["all_spearman_p"])),
        ("exp630_line0_w0_only_preview_null_check", "null_result", float(r630["predictors"]["W0_only_reg_vs_body_reg"]["all_spearman_p"])),
        ("exp631_balneo_Lt_tubes_al_only_vs_prose_fisher", "positive_claim", float(r631["suffix_enrichment_tests"]["Lt_vs_BalneoProse_S_al_only"]["fisher_p"])),
        ("exp631_balneo_Ln_nymphs_late_slot_q20_prose_mwu", "positive_claim", float(r631["prose_tracking_in_q20"]["Ln_words_in_Q20_prose"]["pos_mwu_p"])),
        ("exp632_verso_shared_stem_ey_surge_fisher", "positive_claim", float(r632["verso_Q1_to_Q5"]["breakdown"]["shared_stem_ey"]["fisher_p"])),
        ("exp632_within_shared_stems_verso_ey_share_shift_fisher", "positive_claim", float(r632["within_shared_stems_ey_vs_olal_ratio"]["verso_Q1_to_Q5"]["fisher_p"])),
        ("exp633_currier_a_line0_w1end_composite_preview_null_check", "null_result", float(r633["strict_ge3_lines_per_para"]["metrics"]["A_composite_bench_qo_minus_liqnas"]["w1e"]["all_spearman_p"])),
        ("exp633_currier_a_line0_w1end_b_reg_score_null_check", "null_result", float(r633["strict_ge3_lines_per_para"]["metrics"]["Exp630_B_reg_score"]["w1e"]["all_spearman_p"])),
        ("exp634_6label_by_4liquid_suffix_chi2", "positive_claim", float(r634["global_contingency"]["p_6x4_liquid_only"])),
        ("exp634_astro_lz_zodiac_vs_ls_stars_4liquid_chi2", "positive_claim", float(r634["dialect_controls"]["Astro_Lz_Zodiac_vs_Ls_Stars"]["chi2_4liq_p"])),
        ("exp635_q20_scribe3_verso_shared_ey_surge_fisher", "positive_claim", float(r635["by_section_and_scribe"]["Q20_Recipes_Scribe3"]["verso"]["counts"]["shared_ey"]["fisher_p"])),
        ("exp635_balneo_scribe2_vs_q20_scribe3_26stem_spearman", "positive_claim", float(r635["cross_scribe_26stem_verso_ey_replication"]["balneo_S2_vs_q20_S3_spearman_p"])),
        ("exp636_currier_a_same_stem_ar_vs_or_pos_wilcoxon", "positive_claim", float(r636["Currier_A_prose"]["same_stem_minimal_pairs"]["ar_vs_or_vowel_a_vs_o_on_r"]["pos_wilcoxon_p"])),
        ("exp636_currier_b_odd_even_20cell_4liquid_spearman", "positive_claim", float(r636["Currier_B_prose"]["blind_odd_even_20cell_profile"]["spearman_p"])),
        ("exp637_same_folio_astro_Ls_stars_vs_rings_or_fisher", "positive_claim", float(r637["key_comparisons"]["All_Ls_Stars_vs_SameFolio_Rings"]["suffix_or_all_tokens_p"])),
        ("exp637_hand4_astro_rings_vs_zodiac_rings_4liquid_null_check", "null_result", float(r637["key_comparisons"]["H4_Astro_Rings_vs_H4_Zodiac_Rings"]["chi2_4liq_p"])),
        ("exp638_zodiac_lz_12month_L_share_spearman", "positive_claim", float(r638["streams"]["Lz_Labels"]["month_1to12_vs_L_spearman_p"])),
        ("exp638_zodiac_rc_rings_12month_L_share_spearman", "positive_claim", float(r638["streams"]["RC_Rings"]["month_1to12_vs_L_spearman_p"])),
        ("exp639_currier_b_4liquid_right_neighbor_chi2", "positive_claim", float(r639["Currier_B"]["right_neighbors"]["p_4x10"])),
        ("exp639_currier_b_4liquid_right_odd_even_spearman", "positive_claim", float(r639["Currier_B"]["right_neighbors"]["blind_odd_even_40cell_dev"]["spearman_p"])),
        ("exp640_ms408_curA_4liquid_pos_kruskal", "positive_claim", float(r640["corpora"][0]["kruskal_p"])),
        ("exp640_old_italian_prose_4ending_pos_null_check", "null_result", float(r640["corpora"][5]["kruskal_p"])),
        ("exp641_curB_stemmed_ge4_right_4liquid_chi2", "positive_claim", float(r641["Currier_B"]["Stemmed_ge4char"]["right_neighbors"]["p_4x10"])),
        ("exp641_curB_stemmed_ge4_L_launches_qo_fisher", "positive_claim", float(r641["Currier_B"]["Stemmed_ge4char"]["right_neighbors"]["L_vs_R_next_P_qo"]["fisher_p"])),
        ("exp641_curA_stemmed_ge4_left_odd_even_spearman", "positive_claim", float(r641["Currier_A"]["Stemmed_ge4char"]["left_neighbors"]["odd_even_40cell_p"])),
        ("exp642_zodiac_lz_outer_half_post_L_fisher", "positive_claim", float(r642["concentric_layer_breakdown"]["Lz_OuterHalf"]["post_vs_pre_p"])),
        ("exp642_zodiac_lz_L_vs_word_len_null_check", "null_result", float(r642["confound_controls"]["Lz_L_vs_mean_word_len"]["p"])),
        ("exp643_greshko_naibbe_4liquid_pos_null_check", "null_result", float(r643["all_15_corpora"][12]["kruskal_p"])),
        ("exp644_ab_shared_40stems_Va_over_Vo_migration_fisher", "positive_claim", float(r644["suffix_migration_on_identical_stems"]["B_vs_A_Va_over_Vo_fisher_p"])),
        ("exp644_curB_13dual_stems_Va_gt_Vo_pos_wilcoxon", "positive_claim", float(r644["dual_dialect_same_stem_Va_vs_Vo_position"]["B_vs_0_wilcoxon_p"])),
        ("exp644_curB_strictly_interior_Va_gt_Vo_mwu", "positive_claim", float(r644["boundary_vs_interior_position_control"]["B"]["strictly_interior_p"])),
        ("exp645_all_6label_by_10suffix_chi2", "positive_claim", float(r645["global_6x10_all_labels"]["p"])),
        ("exp645_strictly_nonliquid_6x6_chi2", "positive_claim", float(r645["strictly_nonliquid_6x6"]["p"])),
        ("exp646_cosmo_plus_fros_11units_4liquid_heterogeneity_chi2", "positive_claim", float(r646["cosmo_plus_fros_4liquid_heterogeneity"]["p"])),
    ]

    def _assign_claim_family(tid: str) -> str:
        if any(k in tid for k in ("multimodal", "dinov2", "grayscale", "organ", "rosette", "pharma_intra", "balneo", "petersen", "clock", "zodiac_30day", "botanical_id", "visual", "ink_silhouette", "close_wrap", "countable")):
            return "F5_Multimodal_and_Diagram_Anchors"
        if any(k in tid for k in ("macer", "celsus", "apicius", "vitruvius", "cipher", "dante", "procedural_role_graph", "pharma_pmi")):
            return "F4_CrossCorpus_Herbal_and_Ciphers"
        if any(k in tid for k in ("scribe", "bifolio", "singulion", "quire20", "fatigue", "doubt", "altered", "predecessor", "ink_dip", "vorlage", "dittography", "eyeskip", "d1_slot", "seriation")):
            return "F3_Codicology_Scribes_and_Process"
        if any(k in tid for k in ("oov", "role", "stem", "root", "ary", "aly", "substem", "currier", "affix", "allomorph", "label", "paradigm", "network", "axis", "anchor")):
            return "F2_Morphology_OOV_and_Roles"
        return "F1_Line_Record_and_Domino"

    FROZEN_CORE_IDS = {
        "exp3B_r_vs_l_to_a_folio_wilcoxon",
        "exp5_friedman_fsg_r_vs_l_wilcoxon",
        "exp6A_domino_lag1_perm",
        "exp14B_conjoint_bifolio_same_scribe_leaf_perm",
        "exp17_cross_line_lev1_priming_perm",
        "exp18B_quire20_single_scribe3_burstiness",
        "exp30B_right_margin_m_terminal_step_L1_vs_L2",
        "exp35A_peeled_root_positional_slot_syntax_perm",
        "exp42A_zl_loqo_blind_slot_ll_gain_wilcoxon",
        "exp67A_blind_odd_to_even_quire_functional_role_slot_perm",
        "exp70A_loso_unseen_scribe1_role_transfer_perm",
        "exp73_zeroshot_oov_peeled_stem_pos_perm",
        "exp77C_lobo_52bifolia_token_role_perm",
        "exp79B_blind_even_quire_char_perplexity_slot_domino_wilcoxon",
        "exp90A_procedural_role_graph_vs_surface_bigram_even_quires_wilcoxon",
        "exp91A_macer_hard_frozen_exp82_bijection_120perm",
        "exp101A_blind_even_quire_ary_vs_aly_eos_fisher",
        "exp105B_blind_even_d1_slot_inflection_concordance_binom",
        "exp109B_primitive_bpe35_oov_ridge_perm",
        "exp116B_within_subclause_markov_arrow_wilcoxon",
    }

    raw_ps = [t[2] for t in tests]
    bh_qs = benjamini_hochberg(raw_ps)
    holm_ps = holm_bonferroni(raw_ps)

    # Family-stratified BH-FDR
    fam_indices = {}
    for idx, (name, _, _) in enumerate(tests):
        fam = _assign_claim_family(name)
        fam_indices.setdefault(fam, []).append(idx)
    fam_qs = [1.0] * len(tests)
    fam_summary = {}
    for fam, idxs in sorted(fam_indices.items()):
        sub_qs = benjamini_hochberg([raw_ps[i] for i in idxs])
        for i, qv in zip(idxs, sub_qs):
            fam_qs[i] = qv
        pos_in_fam = [i for i in idxs if tests[i][1] == "positive_claim"]
        fam_summary[fam] = {
            "n_tests": len(idxs),
            "n_positive_claims": len(pos_in_fam),
            "n_positive_surviving_family_fdr_005": sum(1 for i in pos_in_fam if fam_qs[i] < 0.05),
        }

    # Frozen 20-Claim Core Registry BH-FDR & Holm
    core_idxs = [i for i, (name, _, _) in enumerate(tests) if name in FROZEN_CORE_IDS]
    core_qs = benjamini_hochberg([raw_ps[i] for i in core_idxs])
    core_hs = holm_bonferroni([raw_ps[i] for i in core_idxs])
    core_registry = {
        "n_frozen_core_claims": len(core_idxs),
        "n_surviving_core_bh_fdr_005": sum(1 for qv in core_qs if qv < 0.05),
        "n_surviving_core_holm_005": sum(1 for hv in core_hs if hv < 0.05),
        "claims": [
            {
                "test_id": tests[i][0],
                "raw_p": raw_ps[i],
                "core_bh_fdr_q": round(qv, 6) if qv >= 1e-6 else float(f"{qv:.3e}"),
                "core_holm_p": round(hv, 6) if hv >= 1e-6 else float(f"{hv:.3e}"),
            }
            for i, qv, hv in zip(core_idxs, core_qs, core_hs)
        ],
    }

    table = []
    for idx, ((name, kind, p), q, hp) in enumerate(zip(tests, bh_qs, holm_ps)):
        fq = fam_qs[idx]
        table.append({
            "test_id": name,
            "family": _assign_claim_family(name),
            "role": kind,
            "raw_p": p,
            "bh_fdr_q": round(q, 6) if q >= 1e-6 else float(f"{q:.3e}"),
            "family_bh_fdr_q": round(fq, 6) if fq >= 1e-6 else float(f"{fq:.3e}"),
            "holm_bonferroni_p": round(hp, 6) if hp >= 1e-6 else float(f"{hp:.3e}"),
            "survives_fdr_005": bool(q < 0.05),
            "survives_family_fdr_005": bool(fq < 0.05),
            "survives_holm_005": bool(hp < 0.05),
        })

    pos_tests = [row for row in table if row["role"] == "positive_claim"]
    n_pos_fdr = sum(row["survives_fdr_005"] for row in pos_tests)
    n_pos_fam_fdr = sum(row["survives_family_fdr_005"] for row in pos_tests)
    n_pos_holm = sum(row["survives_holm_005"] for row in pos_tests)

    print(f"  SHA-256 manifest written for {len(checksums)} files -> data/SHA256SUMS.txt")
    print(
        f"  Global multiple-testing audit across {len(table)} primary tests ({len(pos_tests)} positive claims): "
        f"{n_pos_fdr}/{len(pos_tests)} survive global BH-FDR < 0.05 | {n_pos_fam_fdr}/{len(pos_tests)} survive family BH-FDR < 0.05 | "
        f"{n_pos_holm}/{len(pos_tests)} survive Holm-Bonferroni < 0.05"
    )
    print(
        f"  Frozen 20-Claim Core Registry: {core_registry['n_surviving_core_bh_fdr_005']}/{core_registry['n_frozen_core_claims']} BH-FDR < 0.05 | "
        f"{core_registry['n_surviving_core_holm_005']}/{core_registry['n_frozen_core_claims']} Holm < 0.05"
    )

    out = {
        "n_data_files_hashed": len(checksums),
        "data_sha256_manifest": checksums,
        "multiple_testing_summary": {
            "n_total_tests": len(table),
            "n_positive_claims": len(pos_tests),
            "n_positive_claims_surviving_bh_fdr_005": n_pos_fdr,
            "n_positive_claims_surviving_family_bh_fdr_005": n_pos_fam_fdr,
            "n_positive_claims_surviving_holm_005": n_pos_holm,
        },
        "family_stratified_fdr": fam_summary,
        "frozen_core_claim_registry": core_registry,
        "tests": table,
    }
    (ROOT / "results/fdr_and_integrity_audit.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


if __name__ == "__main__":
    run_fdr_and_integrity_audit()
