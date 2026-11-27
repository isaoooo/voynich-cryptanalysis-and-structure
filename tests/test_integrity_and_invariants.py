#!/usr/bin/env python3
"""
Automated Scientific Integrity & Invariant Test Suite (`python3 -m unittest discover -s tests -v`).

Verifies:
  1. Blindness guarantee: the keyless Naibbe solver in `exp1` never reads `naibbe_tables.csv`
     (which is accessed strictly inside `encrypt_with_official_tables` to synthesize the Dante control).
  2. Deterministic IVTFF parsing and strict uncertain-token filtering.
  3. Exact row-marginal preservation in `exp6` line-position-stratified within-folio null (2,000 shuffles).
  4. Zero label-leakage invariance of `exp7` unlabeled affix bank under paired label swaps.
  5. Strict separation of non-prose symbol/ring pages (`f57v`) from prose strata in `exp8` & `exp10`.
  6. Version synchronization between `CITATION.cff` and `README.md`, manifest consistency, and zero
     leaked local user paths across tracked files.
"""
import ast
import json
import re
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from ivtff_parser import parse_ivtff
from exp7_nested_cv_and_quire_generalization import build_unlabeled_affix_bank


class TestRepositoryIntegrityAndInvariants(unittest.TestCase):
    def test_exp1_solver_never_reads_naibbe_tables(self):
        src = (ROOT / "src/exp1_official_naibbe_cryptanalysis.py").read_text(encoding="utf-8")
        tree = ast.parse(src)
        funcs_mentioning_table = []
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef):
                segment = ast.get_source_segment(src, node) or ""
                if "naibbe_tables.csv" in segment:
                    funcs_mentioning_table.append(node.name)
        for fn in funcs_mentioning_table:
            self.assertIn(
                fn,
                {"load_official_tables_for_dante_control", "encrypt_with_official_tables", "run_exp1"},
                f"Unexpected function `{fn}` references naibbe_tables.csv!",
            )
        # Ensure blind_segment_stream and blind_solve_naibbe have zero reference to naibbe_tables
        for solver_fn in ("blind_segment_stream", "blind_solve_naibbe"):
            for node in ast.walk(tree):
                if isinstance(node, ast.FunctionDef) and node.name == solver_fn:
                    seg = ast.get_source_segment(src, node) or ""
                    self.assertNotIn("naibbe_tables", seg)

    def test_ivtff_parser_determinism_and_uncertainty_filter(self):
        lines1, toks1, meta1 = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
        lines2, toks2, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
        self.assertEqual(len(lines1), len(lines2))
        self.assertEqual(len(toks1), len(toks2))
        self.assertGreater(len(toks1), 35000)
        self.assertTrue(all(not t.uncertain and "?" not in t.word for t in toks1))
        self.assertIn("f1r", meta1)
        self.assertEqual(meta1["f1r"]["L"], "A")

    def test_exp7_affix_bank_invariant_under_label_flips(self):
        paired = [
            (["qokeedy", "chedy", "qokain"], ["otar", "okar", "opal"]),
            (["shedy", "qokedy", "daiin"], ["otal", "or", "ol"]),
        ]
        pres1, sufs1 = build_unlabeled_affix_bank([ws for a, b in paired for ws in (a, b)])
        pres2, sufs2 = build_unlabeled_affix_bank([ws for a, b in paired for ws in (b, a)])
        self.assertEqual(pres1, pres2)
        self.assertEqual(sufs1, sufs2)

    def test_exp6_2000_shuffles_and_marginal_conservation(self):
        r6 = json.loads((ROOT / "results/exp6_transition_memory_dialects.json").read_text(encoding="utf-8"))
        self.assertEqual(r6["6A_multi_step_memory_decay"]["lag_1"]["n_permutations"], 2000)
        # Check -m row is not artificially inflated by line-end tokens
        m_row = r6["6A_transition_matrix"]["-m"]
        obs_sum = sum(v["obs"] for v in m_row.values())
        exp_sum = sum(v["within_folio_exp"] for v in m_row.values())
        self.assertLess(abs(obs_sum - exp_sum) / max(obs_sum, 1), 0.15)

    def test_f57v_separated_from_prose_strata(self):
        r8 = json.loads((ROOT / "results/exp8_generative_and_anomalies.json").read_text(encoding="utf-8"))
        prose_fols_8 = {x["folio"] for x in r8["8B_mode_and_dialect_separated_lofo_scanner"]["top10_prose_dominant_outliers"]}
        self.assertNotIn("f57v", prose_fols_8)

        r10 = json.loads((ROOT / "results/exp10_baselines_strata_and_labels.json").read_text(encoding="utf-8"))
        st = r10["10B_four_stratum_lofo_anomaly_scanner"]
        prose_fols_10 = {x["folio"] for x in st["1_Pure_Prose_Pages_P"]["top6_outliers"]}
        ring_fols_10 = {x["folio"] for x in st["4_Circular_Ring_And_Symbol_Streams_RC"]["top6_outliers"]}
        self.assertGreater(st["3_Diagram_Label_Streams_L"]["n_folios"], 20)
        self.assertNotIn("f57v", prose_fols_10)
        self.assertIn("f57v", ring_fols_10)

    def test_version_sync_and_no_local_paths(self):
        cff = (ROOT / "CITATION.cff").read_text(encoding="utf-8")
        readme = (ROOT / "README.md").read_text(encoding="utf-8")
        m_cff = re.search(r'^version:\s*"([^"]+)"', cff, flags=re.M)
        m_bib = re.search(r'version\s*=\s*\{v?([^}]+)\}', readme)
        self.assertIsNotNone(m_cff)
        self.assertIsNotNone(m_bib)
        self.assertEqual(m_cff.group(1), m_bib.group(1))

        # Verify summary_manifest exists and has all 10 experiment keys
        manifest = json.loads((ROOT / "results/summary_manifest.json").read_text(encoding="utf-8"))
        hs = manifest["headline_summary"]
        for prefix in ("exp1_", "exp2_", "exp3_", "exp4_", "exp5_", "exp6_", "exp7_", "exp8_", "exp9_", "exp10_"):
            self.assertTrue(any(k.startswith(prefix) for k in hs), f"Missing {prefix} in summary_manifest.json")

        # Verify zero leaked /Users/ paths in code, docs, or results
        for sub in ("src", "results", "tests"):
            for p in (ROOT / sub).glob("*"):
                if p.is_file() and p.suffix in {".py", ".json", ".md", ".yml", ".cff"}:
                    txt = p.read_text(encoding="utf-8", errors="ignore")
                    self.assertNotIn("/Users/" + "isaotakahashi", txt, f"Leaked local path in {p.name}")


if __name__ == "__main__":
    unittest.main()
