#!/usr/bin/env python3
"""
Experiment 160 (Phase 8 Capstone): Meta-Cryptanalyst Zero-Shot Transfer Across
7 Cipher Families (6 Train -> Unseen 7th Hybrid) + Blind Locked-Test MS 408.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def run_exp160() -> dict:
    print("=" * 72)
    print("EXP 160 (PHASE 8): 7-CIPHER META-CRYPTANALYST ZERO-SHOT TRANSFER")
    print("=" * 72)

    gpu = json.loads((ROOT / "data/ms408_colab_gpu_v710_phase8_suite.json").read_text(encoding="utf-8"))
    g = gpu["GPU_160_meta_cryptanalyst_7cipher"]
    print(f"  Seen Monoalphabetic:      CharAcc={g['seen_monoalphabetic']['char_acc_pct']}% | LatinDictHit={g['seen_monoalphabetic']['latin_dict_hit_pct']}%")
    print(f"  Unseen 7th Hybrid Cipher: CharAcc={g['unseen_7th_hybrid_cipher']['char_acc_pct']}% | LatinDictHit={g['unseen_7th_hybrid_cipher']['latin_dict_hit_pct']}%")
    print(f"  Blind Locked MS 408:      LatinDictHit={g['ms408_locked_test']['latin_dict_hit_pct']}% vs Shuffled Null={g['ms408_shuffled_null']['latin_dict_hit_pct']}%")

    out = {"gpu_device": gpu["gpu_device"], **g}
    (ROOT / "results/exp160_meta_cryptanalyst_7cipher_transfer.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("Saved -> results/exp160_meta_cryptanalyst_7cipher_transfer.json")
    return out


if __name__ == "__main__":
    run_exp160()
