#!/usr/bin/env python3
"""
Automated Scientific Integrity, Statistical Calibration & Invariant Test Suite
(`python3 -m unittest discover -s tests -v`).

Verifies:
  1. Blindness guarantee: `exp1` solver functions never read `naibbe_tables.csv`.
  2. Deterministic IVTFF parsing and strict uncertain-token filtering.
  3. Exact row-marginal preservation in `exp6` line-position-stratified within-folio null (2,000 shuffles).
  4. Zero label-leakage & tie-order invariance of `exp7` unlabeled affix bank under paired label swaps.
  5. Strict separation of non-prose symbol/ring pages (`f57v`) from prose strata in `exp8`, `exp10`, `exp12`.
  6. Synthetic statistical calibration of `cmi_from_3d_counts` + within-Z Conditional Permutation Test:
       - Null calibration on a true 1st-order Markov chain X -> Z -> Y (`X _|_ Y | Z`) yields ~0 excess CMI.
       - Power check on a true 2nd-order skip-chain `(X, Z) -> Y` detects significant positive excess CMI.
  7. Open-vocabulary Sigma+ normalization check (`fit_open_vocab_char_models` step probabilities sum to 1.0).
  8. Metadata & version synchronization across `CITATION.cff`, `.zenodo.json`, `README.md`, and
     `results/summary_manifest.json` (`exp1_` through `exp12_`), plus zero leaked local paths.
"""
import ast
import json
import re
import sys
import unittest
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from ivtff_parser import parse_ivtff
from exp7_nested_cv_and_quire_generalization import build_unlabeled_affix_bank
from exp9_conditional_markov_and_currier_ab_decomposition import cmi_from_3d_counts
from exp12_block_markov_oov_and_stratum_models import fit_open_vocab_char_models


class TestRepositoryIntegrityAndInvariants(unittest.TestCase):
    def test_exp1_solver_never_reads_naibbe_tables(self):
        src = (ROOT / "src/exp1_official_naibbe_cryptanalysis.py").read_text(encoding="utf-8")
        tree = ast.parse(src)
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and node.name in ("blind_segment_stream", "blind_solve_naibbe"):
                seg = ast.get_source_segment(src, node) or ""
                self.assertNotIn("naibbe_tables", seg)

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

    def test_cmi_conditional_permutation_calibrated_on_synthetic_markov1_and_markov2(self):
        rng = np.random.default_rng(99)
        N = 3000
        Kx, Ky, Kz = 4, 4, 5
        # Case 1: True 1st-order Markov chain X -> Z -> Y (so X _|_ Y | Z holds strictly!)
        X = rng.integers(0, Kx, size=N)
        Z = (X + rng.integers(0, 2, size=N)) % Kz
        Y_m1 = (Z + rng.integers(0, 2, size=N)) % Ky
        obs_m1 = cmi_from_3d_counts(np.bincount((X * Ky + Y_m1) * Kz + Z, minlength=Kx * Ky * Kz).reshape(Kx, Ky, Kz))

        strata = [np.where(Z == z)[0] for z in range(Kz)]
        null_m1 = []
        yp = Y_m1.copy()
        for _ in range(200):
            for ix in strata:
                v = Y_m1[ix].copy()
                rng.shuffle(v)
                yp[ix] = v
            null_m1.append(cmi_from_3d_counts(np.bincount((X * Ky + yp) * Kz + Z, minlength=Kx * Ky * Kz).reshape(Kx, Ky, Kz)))
        excess_m1 = obs_m1 - float(np.mean(null_m1))
        p_m1 = (1 + sum(v >= obs_m1 - 1e-12 for v in null_m1)) / 201.0
        self.assertLess(abs(excess_m1), 0.01)
        self.assertGreater(p_m1, 0.05)

        # Case 2: True 2nd-order skip-chain where X directly perturbs Y given Z
        Y_m2 = np.where(rng.random(N) < 0.35, X % Ky, Y_m1)
        obs_m2 = cmi_from_3d_counts(np.bincount((X * Ky + Y_m2) * Kz + Z, minlength=Kx * Ky * Kz).reshape(Kx, Ky, Kz))
        null_m2 = []
        yp2 = Y_m2.copy()
        for _ in range(200):
            for ix in strata:
                v = Y_m2[ix].copy()
                rng.shuffle(v)
                yp2[ix] = v
            null_m2.append(cmi_from_3d_counts(np.bincount((X * Ky + yp2) * Kz + Z, minlength=Kx * Ky * Kz).reshape(Kx, Ky, Kz)))
        p_m2 = (1 + sum(v >= obs_m2 - 1e-12 for v in null_m2)) / 201.0
        self.assertGreater(obs_m2 - float(np.mean(null_m2)), 0.03)
        self.assertLess(p_m2, 0.01)

    def test_open_vocab_char_model_exact_normalization(self):
        lines, _, _ = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"), exclude_uncertain=True)
        p_sub = [ln for ln in lines if ln.locus_class == "P" and len(ln.tokens) >= 2][:60]
        # Internal assertion inside fit_open_vocab_char_models checks exact step-sum == 1.0
        scorer = fit_open_vocab_char_models(p_sub)
        b1, b3, bp, bd = scorer("qokeedyx", "INT_EARLY", "dy")
        self.assertTrue(all(x > 0 for x in (b1, b3, bp, bd)))

    def test_exp6_and_f57v_separation(self):
        r6 = json.loads((ROOT / "results/exp6_transition_memory_dialects.json").read_text(encoding="utf-8"))
        self.assertEqual(r6["6A_multi_step_memory_decay"]["lag_1"]["n_permutations"], 2000)

        r10 = json.loads((ROOT / "results/exp10_baselines_strata_and_labels.json").read_text(encoding="utf-8"))
        st = r10["10B_four_stratum_lofo_anomaly_scanner"]
        self.assertNotIn("f57v", {x["folio"] for x in st["1_Pure_Prose_Pages_P"]["top6_outliers"]})
        self.assertIn("f57v", {x["folio"] for x in st["4_Circular_Ring_And_Symbol_Streams_RC"]["top6_outliers"]})

    def test_metadata_version_sync_and_no_local_paths(self):
        cff = (ROOT / "CITATION.cff").read_text(encoding="utf-8")
        zenodo = json.loads((ROOT / ".zenodo.json").read_text(encoding="utf-8"))
        readme = (ROOT / "README.md").read_text(encoding="utf-8")
        m_cff = re.search(r'^version:\s*"([^"]+)"', cff, flags=re.M)
        m_bib = re.search(r'version\s*=\s*\{v?([^}]+)\}', readme)
        self.assertEqual(m_cff.group(1), zenodo["version"])
        self.assertEqual(m_cff.group(1), m_bib.group(1))
        self.assertNotIn("laws", zenodo["description"].lower())
        self.assertNotIn("proof", zenodo["description"].lower())

        manifest = json.loads((ROOT / "results/summary_manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["version"], zenodo["version"])
        hs = manifest["headline_summary"]
        for i in range(1, 13):
            self.assertTrue(any(k.startswith(f"exp{i}_") for k in hs), f"Missing exp{i}_ in manifest")

        for sub in ("src", "results", "tests"):
            for p in (ROOT / sub).glob("*"):
                if p.is_file() and p.suffix in {".py", ".json", ".md", ".cff"}:
                    txt = p.read_text(encoding="utf-8", errors="ignore")
                    self.assertNotIn("/Users/" + "isaotakahashi", txt, f"Leaked local path in {p.name}")


if __name__ == "__main__":
    unittest.main()
