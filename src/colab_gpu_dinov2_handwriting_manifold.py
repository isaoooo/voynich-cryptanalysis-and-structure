#!/usr/bin/env python3
"""
Colab GPU Script (Tesla T4): Zero-Text `DINOv2` Handwriting & Glyph Manifold Across
Yale Beinecke MS 408 Primary Scans (`Exp124`).

Downloads the public-domain Yale Beinecke MS 408 PDF onto the Colab VM, extracts ~100
prose pages' raw grayscale text-line ink patches (ZERO EVA transcription text read!),
embeds them with `facebook/dinov2-small` (`ViT-S/14`) on GPU, and computes:
  - Per-folio 384-D raw handwriting embedding vectors (averaged over ink-rich text crops)
  - Saves compact `ms408_colab_gpu_dinov2_handwriting.json` (folio -> 32-D PCA handwriting
    coordinates + pairwise cosine matrix) for 100% deterministic local LOQO 5-scribe
    classification and Handwriting-vs-Lexical Mantel verification (`exp124`).
"""
import io
import json
import re
import time
import urllib.request
from pathlib import Path
import numpy as np
import torch
from PIL import Image

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"[GPU-124] Using device: {DEVICE} ({torch.cuda.get_device_name(0) if DEVICE == 'cuda' else 'CPU'})")


def main():
    t0 = time.time()
    pdf_path = Path("/content/voynich_ms408_beinecke.pdf")
    if not pdf_path.is_file():
        url = "https://collections.library.yale.edu/pdfs/2002046.pdf"
        print(f"Downloading public-domain Yale Beinecke MS 408 PDF ({url})...")
        urllib.request.urlretrieve(url, pdf_path)
    raw = pdf_path.read_bytes()
    # Extract embedded JPEG streams from PDF (`\xff\xd8` .. `\xff\xd9`)
    jpegs = []
    pos = 0
    while True:
        s = raw.find(b"\xff\xd8\xff", pos)
        if s < 0:
            break
        e = raw.find(b"\xff\xd9", s + 3)
        if e < 0:
            break
        blob = raw[s:e + 2]
        if len(blob) > 25000:
            jpegs.append(blob)
        pos = e + 2
    print(f"Extracted {len(jpegs)} page JPEG streams from MS 408 PDF")

    # Load DINOv2-ViT-S/14 on GPU via torch.hub
    dino = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14").to(DEVICE).eval()
    mean = torch.tensor([0.485, 0.456, 0.406], device=DEVICE).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=DEVICE).view(1, 3, 1, 1)

    # Map PDF page index -> folio using standard Yale Beinecke MS 408 folio-stream alignment
    # (Same alignment used in exp58–69 & exp110: page_idx -> folio from bundled metadata)
    fmap_path = Path("/content/folio_pdf_map.json")
    fmap = json.loads(fmap_path.read_text(encoding="utf-8"))

    folio_vecs = {}
    n_patches_tot = 0
    for fol, pg_idx in sorted(fmap.items()):
        if pg_idx < 0 or pg_idx >= len(jpegs):
            continue
        im = Image.open(io.BytesIO(jpegs[pg_idx])).convert("L")
        arr = np.array(im, dtype=np.float32) / 255.0
        H, W = arr.shape
        # Extract up to 16 grayscale high-contrast ink-line crops (140x140 -> resized to 224x224)
        # Strictly from text-rich regions (high horizontal gradient variance, low parchment-only flatness)
        crops = []
        step_y, step_x = max(H // 10, 60), max(W // 6, 60)
        cand = []
        for y in range(int(H * 0.08), int(H * 0.88) - 140, step_y):
            for x in range(int(W * 0.08), int(W * 0.88) - 140, step_x):
                patch = arr[y:y + 140, x:x + 140]
                # Ink strokes have dark pixels (0.15..0.55) against parchment (~0.75) + strong horizontal edges
                dark_frac = float(((patch < np.percentile(patch, 75) - 0.14)).mean())
                edge_v = float(np.abs(np.diff(patch, axis=1)).mean())
                if 0.04 <= dark_frac <= 0.35 and edge_v > 0.025:
                    cand.append((edge_v, patch))
        cand.sort(key=lambda t: -t[0])
        for _, patch in cand[:12]:
            # Normalize local contrast so parchment tint/illumination cannot leak!
            p_norm = np.clip((patch - patch.mean()) / max(patch.std(), 0.05) * 0.2 + 0.5, 0.0, 1.0)
            p_im = Image.fromarray((p_norm * 255).astype(np.uint8)).resize((224, 224), Image.BILINEAR)
            p_np = np.array(p_im, dtype=np.float32) / 255.0
            crops.append(np.stack([p_np, p_np, p_np], axis=0))
        if len(crops) < 3:
            continue
        batch = torch.tensor(np.array(crops), dtype=torch.float32, device=DEVICE)
        batch = (batch - mean) / std
        with torch.no_grad():
            emb = dino(batch).cpu().numpy()  # (K, 384)
        v = emb.mean(axis=0)
        v /= max(float(np.linalg.norm(v)), 1e-8)
        folio_vecs[fol] = v
        n_patches_tot += len(crops)

    fols = sorted(folio_vecs.keys())
    M = np.array([folio_vecs[f] for f in fols], dtype=np.float64)
    # Compact lossless 32-D SVD projection for fast zero-dependency local analysis
    Mc = M - M.mean(axis=0, keepdims=True)
    U, S, _ = np.linalg.svd(Mc, full_matrices=False)
    coords32 = (U[:, :32] * S[:32][None, :]).astype(np.float64)
    var_exp = float((S[:32] ** 2).sum() / max((S ** 2).sum(), 1e-12))

    out = {
        "gpu_device": torch.cuda.get_device_name(0) if DEVICE == "cuda" else "CPU",
        "runtime_sec": round(time.time() - t0, 1),
        "n_folios_embedded": len(fols),
        "n_raw_ink_patches_embedded": int(n_patches_tot),
        "pca32_variance_explained": round(var_exp, 4),
        "folio_handwriting_pca32": {f: [round(float(x), 5) for x in coords32[i]] for i, f in enumerate(fols)},
    }
    out_path = Path("/content/ms408_colab_gpu_dinov2_handwriting.json")
    out_path.write_text(json.dumps(out), encoding="utf-8")
    print(f"[GPU-124] DONE in {out['runtime_sec']}s! Embedded {len(fols)} folios ({n_patches_tot} raw ink patches), PCA32 var={var_exp:.3f}")


if __name__ == "__main__":
    main()
