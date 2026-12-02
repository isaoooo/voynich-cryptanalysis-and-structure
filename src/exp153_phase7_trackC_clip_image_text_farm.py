#!/usr/bin/env python3
"""
Experiment 153 (Phase 7 Track C): Zero-Leakage Contrastive Image-Text CLIP Alignment
on Locked Blind Quires (50 GPU Runs: RGB Full Botanical vs Paint-Stripped Grayscale
+ Within-Currier-A Confound Control).
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def run_exp153() -> dict:
    print("=" * 72)
    print("EXP 153 (PHASE 7 TRACK C): 50-RUN CONTRASTIVE CLIP IMAGE-TEXT ALIGNMENT")
    print("=" * 72)

    gpu = json.loads((ROOT / "data/ms408_colab_gpu_v700_phase7_farm.json").read_text(encoding="utf-8"))
    g153 = gpu["GPU_153_phase7_trackC_clip_image_text_farm"]
    rgb = g153["RGB_Full"]
    gr = g153["Grayscale_PaintStripped"]

    print(f"  Paired folios: {g153['n_paired_folios']} (Train={g153['n_train']}, Val={g153['n_val']}, LockedTest={g153['n_locked_test']}) | Total CLIP runs={g153['n_clip_runs']}")
    print(f"  [RGB Full Botanical]     LockedAll MRR={rgb['locked_test_all']['mrr']:.4f} (null={rgb['locked_test_all']['null_mrr']:.4f}, p={rgb['locked_test_all']['perm_p']:.4f}) | CurrierA MRR={rgb['locked_test_currierA_controlled']['mrr']:.4f} (p={rgb['locked_test_currierA_controlled']['perm_p']:.4f})")
    print(f"  [Paint-Stripped Gray]    LockedAll MRR={gr['locked_test_all']['mrr']:.4f} (null={gr['locked_test_all']['null_mrr']:.4f}, p={gr['locked_test_all']['perm_p']:.4f}) | CurrierA MRR={gr['locked_test_currierA_controlled']['mrr']:.4f} (p={gr['locked_test_currierA_controlled']['perm_p']:.4f})")

    out = {
        "gpu_device": gpu["gpu_device"],
        "n_clip_runs": g153["n_clip_runs"],
        "n_paired_folios": g153["n_paired_folios"],
        "n_locked_test": g153["n_locked_test"],
        "RGB_Full": rgb,
        "Grayscale_PaintStripped": gr,
        "gray_locked_all_perm_p": gr["locked_test_all"]["perm_p"],
        "gray_locked_currierA_perm_p": gr["locked_test_currierA_controlled"]["perm_p"],
    }
    (ROOT / "results/exp153_phase7_trackC_clip_image_text_farm.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("Saved -> results/exp153_phase7_trackC_clip_image_text_farm.json")
    return out


if __name__ == "__main__":
    run_exp153()
