#!/usr/bin/env python3
"""
Experiment 55: Nonlinear Algorithmic Compression (`zlib`, `bz2`, `lzma`) &
Multi-Scale Shuffle Redundancy Audit (`AI2` Proposal #3).

Tests whether MS 408 contains hidden nonlinear / high-order pattern redundancy beyond
n-grams and PPMI topology by measuring universal algorithmic compression (`bits per char`)
across strictly length-matched (`150,000`-byte) codex streams under four hierarchical
destruction levels:
  0. `Original_Stream` (`\n`-separated lines, space-separated words in codex order)
  1. `Folio_Shuffled` (permutes folio order — destroys quire/bifolio/section adjacency)
  2. `Within_Folio_Line_Shuffled` (permutes lines inside each folio — destroys multi-line copy/glance)
  3. `Within_Line_Word_Shuffled` (permutes words inside each line — destroys 5-slot, domino & idioms)
  4. `Within_Word_Char_Shuffled` (permutes chars inside each word — destroys internal morphology)

Evaluates 3 distinct compression families from Python stdlib:
  - `zlib -9` (LZ77 sliding-window dictionary + Huffman)
  - `bz2 -9` (Burrows-Wheeler Transform context sorting — approximates context-tree clustering)
  - `lzma -9` (Markov-chain LZMA2 range coder — captures long-range higher-order repeats)
"""
import bz2
import json
import lzma
import sys
import zlib
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from exp16_structural_fingerprint_and_cipher_generators import synthesize_benchmark_streams
from exp41_thirteen_gate_manual_model_showdown import load_ms408_codex
from exp45_cross_page_continuity_and_leaderboard import build_codex_from_flat_lines
from exp54_compact_17gate_adversarial_rematch import (
    build_compact_lossless_15c_apothecary_ledger_cipher,
    synthesize_compact_denovo_15c_workshop_codex,
)

TARGET_BYTES = 140000


def _serialize_and_clip(folios_lines: list[list[list[str]]], target_bytes: int = TARGET_BYTES) -> bytes:
    txt = "\n".join(" ".join(ws) for fol in folios_lines for ws in fol if ws)
    raw = txt.encode("ascii", errors="ignore")
    if len(raw) < target_bytes:
        # Repeat only if shorter than target (not needed for full codices, kept safe for FST/natural)
        reps = (target_bytes // max(len(raw), 1)) + 2
        raw = (raw + b"\n") * reps
    return raw[:target_bytes]


def _bpc_triple(buf: bytes) -> dict:
    n_chars = float(len(buf))
    return {
        "zlib_bpc": round(8.0 * len(zlib.compress(buf, level=9)) / n_chars, 4),
        "bz2_bpc": round(8.0 * len(bz2.compress(buf, compresslevel=9)) / n_chars, 4),
        "lzma_bpc": round(8.0 * len(lzma.compress(buf, preset=9)) / n_chars, 4),
    }


def audit_multiscale_compression(codex: list[dict], seed: int = 55, n_shuf: int = 12) -> dict:
    rng = np.random.default_rng(seed)
    fol_lines = [[ws for p in f["paragraphs"] for ws in p if len(ws) >= 2] for f in codex]
    fol_lines = [fl for fl in fol_lines if fl]

    orig_buf = _serialize_and_clip(fol_lines)
    orig = _bpc_triple(orig_buf)

    fol_shuf, ln_shuf, wd_shuf, ch_shuf = [], [], [], []
    for _ in range(n_shuf):
        # 1. Folio order shuffled
        idx_f = rng.permutation(len(fol_lines))
        f1 = [fol_lines[i] for i in idx_f]
        fol_shuf.append(_bpc_triple(_serialize_and_clip(f1)))

        # 2. Within-folio line order shuffled
        f2 = []
        for fl in fol_lines:
            ix = rng.permutation(len(fl))
            f2.append([fl[i] for i in ix])
        ln_shuf.append(_bpc_triple(_serialize_and_clip(f2)))

        # 3. Within-line word order shuffled
        f3 = []
        for fl in fol_lines:
            f3.append([[ws[i] for i in rng.permutation(len(ws))] for ws in fl])
        wd_shuf.append(_bpc_triple(_serialize_and_clip(f3)))

        # 4. Within-word character order shuffled (on top of within-line word shuffle)
        f4 = []
        for fl in f3:
            new_fl = []
            for ws in fl:
                new_ws = ["".join( list(w)[i] for i in rng.permutation(len(w)) ) if len(w) > 1 else w for w in ws]
                new_fl.append(new_ws)
            f4.append(new_fl)
        ch_shuf.append(_bpc_triple(_serialize_and_clip(f4)))

    def mean_dict(lst: list[dict]) -> dict:
        return {k: round(float(np.mean([d[k] for d in lst])), 4) for k in lst[0]}

    m_fol = mean_dict(fol_shuf)
    m_ln = mean_dict(ln_shuf)
    m_wd = mean_dict(wd_shuf)
    m_ch = mean_dict(ch_shuf)

    # Empirical p-value for Within-Line Word Order Gain (`lzma_bpc(wd_shuf) > lzma_bpc(orig)`)
    wd_lz = np.array([d["lzma_bpc"] for d in wd_shuf], dtype=np.float64)
    ln_lz = np.array([d["lzma_bpc"] for d in ln_shuf], dtype=np.float64)
    z_wd = float((wd_lz.mean() - orig["lzma_bpc"]) / (wd_lz.std() + 1e-9))
    z_ln = float((ln_lz.mean() - orig["lzma_bpc"]) / (ln_lz.std() + 1e-9))

    return {
        "n_evaluated_bytes": TARGET_BYTES,
        "original_bpc": orig,
        "folio_shuffled_bpc": m_fol,
        "within_folio_line_shuffled_bpc": m_ln,
        "within_line_word_shuffled_bpc": m_wd,
        "within_word_char_shuffled_bpc": m_ch,
        "redundancy_gains_lzma_bpc": {
            "quire_section_folio_order_gain": round(m_fol["lzma_bpc"] - orig["lzma_bpc"], 4),
            "within_folio_line_order_gain": round(m_ln["lzma_bpc"] - orig["lzma_bpc"], 4),
            "within_line_word_order_gain_over_line_shuf": round(m_wd["lzma_bpc"] - m_ln["lzma_bpc"], 4),
            "total_within_line_word_order_gain": round(m_wd["lzma_bpc"] - orig["lzma_bpc"], 4),
            "internal_word_morphology_gain": round(m_ch["lzma_bpc"] - m_wd["lzma_bpc"], 4),
            "line_order_gain_z": round(z_ln, 2),
            "word_order_gain_z": round(z_wd, 2),
        },
        "redundancy_gains_bz2_bpc": {
            "within_folio_line_order_gain": round(m_ln["bz2_bpc"] - orig["bz2_bpc"], 4),
            "total_within_line_word_order_gain": round(m_wd["bz2_bpc"] - orig["bz2_bpc"], 4),
            "internal_word_morphology_gain": round(m_ch["bz2_bpc"] - m_wd["bz2_bpc"], 4),
        },
    }


def run_exp55():
    print("\n=== EXP 55: NONLINEAR ALGORITHMIC COMPRESSION (ZLIB / BZ2 / LZMA) & SHUFFLE AUDIT ===")
    ms_codex = load_ms408_codex()
    comp_ws = synthesize_compact_denovo_15c_workshop_codex(seed=5401)
    comp_led, _ = build_compact_lossless_15c_apothecary_ledger_cipher(seed=5402)
    s16 = synthesize_benchmark_streams()
    fst_codex = build_codex_from_flat_lines(s16["Gen_LineReset_Domino_FST"])
    lat_codex = build_codex_from_flat_lines(s16["Natural_Latin_Celsus"])

    streams = [
        ("Voynich_MS408_Real", ms_codex),
        ("Gen_DeNovo_Compact_15c_Workshop", comp_ws),
        ("Cipher_Compact_Lossless_15c_Ledger", comp_led),
        ("Gen_LineReset_Domino_FST", fst_codex),
        ("Natural_Latin_Celsus", lat_codex),
    ]
    out = {}
    for idx, (sname, cdx) in enumerate(streams):
        res = audit_multiscale_compression(cdx, seed=550 + idx * 17, n_shuf=15)
        out[sname] = res
        g = res["redundancy_gains_lzma_bpc"]
        print(
            f"  {sname:<36s} | LZMA={res['original_bpc']['lzma_bpc']:.3f} bpc (BZ2={res['original_bpc']['bz2_bpc']:.3f}) | "
            f"Gains: FolOrd={g['quire_section_folio_order_gain']:+.4f}, LineOrd={g['within_folio_line_order_gain']:+.4f} (z={g['line_order_gain_z']:+.1f}), "
            f"WordOrd={g['total_within_line_word_order_gain']:+.4f} (z={g['word_order_gain_z']:+.1f}), Morph={g['internal_word_morphology_gain']:+.4f}"
        )

    # Profile cosine / Euclidean distance of 4-scale LZMA redundancy vector to MS 408
    keys4 = [
        "quire_section_folio_order_gain",
        "within_folio_line_order_gain",
        "within_line_word_order_gain_over_line_shuf",
        "internal_word_morphology_gain",
    ]
    v_ms = np.array([out["Voynich_MS408_Real"]["redundancy_gains_lzma_bpc"][k] for k in keys4], dtype=np.float64)
    prox = {}
    for sname, _ in streams:
        v = np.array([out[sname]["redundancy_gains_lzma_bpc"][k] for k in keys4], dtype=np.float64)
        prox[sname] = round(float(np.linalg.norm(v - v_ms)), 4)
    out["multiscale_lzma_profile_l2_distance_to_ms408"] = prox
    (ROOT / "results/exp55_nonlinear_compression_audit.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


if __name__ == "__main__":
    run_exp55()
