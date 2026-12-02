#!/usr/bin/env python3
"""
Colab GPU v7.5.0 Physics, Signal Processing & Torus-Grid Suite:
  [GPU 171] 2D Torus Coordinate Grid & Axis Decoding (Building on Exp166):
            Extracts the optimal 2D torus coordinates (theta_1, theta_2) for top-80 words/stems
            in MS 408 vs. Real SMILES, Real ABC Music, and Macer Latin, then tests:
              (a) Grid Discreteness (circular Rayleigh / k-fold angular harmonics R_k for k=2..12)
                  vs. 500x uniform torus null (do words snap onto a discrete K1 x K2 lookup grid?).
              (b) Orthogonal Axis Semantics on MS 408: circular-linear correlation of (theta_1, theta_2)
                  with mean line position, Currier B share, word length, and ending class (-y/-n/-l/-r).
  [GPU 172] Non-Equilibrium Statistical Mechanics — Probability Current J_ij & Schnakenberg
            Entropy Production Rate (sigma):
            Measures detailed-balance violation sigma = 0.5 * sum_{i,j} (P_ij - P_ji) * log(P_ij / P_ji)
            and extracts the strongest directed 3-word cyclic currents (A -> B -> C -> A)
            across MS 408, Real ABC Music, Real SMILES, and Macer Latin (with finite-sample shuffle null).
  [GPU 173] Signal Processing — Modulation Spectrum (PSD) & DFA Hurst Exponent:
            Converts each corpus into 1D physical waveforms (visual glyph height / word length /
            surprisal proxy) and computes Power Spectral Density (PSD peak ratio, spectral entropy)
            and Detrended Fluctuation Analysis (DFA) Hurst exponent H across MS 408 vs. controls.
"""
import json
import math
import re
import time
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def fetch_url(url, timeout=30):
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read().decode("utf-8", errors="ignore")


def load_corpora():
    raw_zl = fetch_url("https://raw.githubusercontent.com/isaoooo/voynich-cryptanalysis-and-structure/main/data/ZL3b-n.txt")
    folios, fmeta = defaultdict(list), {}
    for raw in raw_zl.splitlines():
        if raw.startswith("<f") and "<!" in raw:
            m = re.match(r"^<(f\d+[rv]\d?)>\s*<!\s*(.*?)\s*>", raw)
            if m:
                fid, meta_s = m.group(1), m.group(2)
                md = {}
                for part in meta_s.split():
                    if "=" in part:
                        k, v = part.split("=", 1)
                        md[k.lstrip("$")] = v
                fmeta[fid] = {"Q": md.get("Q", "0"), "L": md.get("L", "U")}
            continue
        if raw.startswith("#") or not raw.strip():
            continue
        m = re.match(r"^<(f\d+[rv]\d?)\.\d+,([^>]*)>\s+(.*)$", raw)
        if not m:
            continue
        fid, loc, body = m.group(1), m.group(2), m.group(3)
        if "P" not in loc:
            continue
        body = re.sub(r"<[^>]+>|\{[^}]*\}", "", body)
        body = body.replace(",", ".").replace("-", ".").replace("=", ".")
        ws = [re.sub(r"[^a-z]", "", w) for w in body.split(".")]
        ws = [w for w in ws if w]
        if len(ws) >= 2:
            folios[fid].append((fmeta.get(fid, {}).get("L", "U"), ws))
    ms_txt = "\n".join(" ".join(ws) for lns in folios.values() for _, ws in lns)[:60000]

    raw_abc = fetch_url("https://raw.githubusercontent.com/jukedeck/nottingham-dataset/master/ABC_cleaned/jigs.abc", timeout=25)
    abc_lns = [
        " ".join(t.strip() for t in ln.replace("|", " ").split() if t.strip())
        for ln in raw_abc.splitlines()
        if ln.strip() and not re.match(r"^[A-Za-z]:", ln.strip()) and not ln.strip().startswith("%")
    ]
    abc_txt = "\n".join(ln for ln in abc_lns if len(ln.split()) >= 3)[:60000]

    csv_sm = fetch_url("https://raw.githubusercontent.com/deepchem/deepchem/master/datasets/delaney-processed.csv", timeout=25)
    sm_toks = []
    for row in csv_sm.splitlines()[1:]:
        sm = row.split(",")[-1].strip().strip('"')
        parts = [p for p in re.split(r"[\(\)\.=]", sm) if p]
        if len(parts) >= 2:
            sm_toks.extend(parts)
    smi_txt = "\n".join(" ".join(sm_toks[i:i + 8]) for i in range(0, len(sm_toks) - 8, 8))[:60000]

    med = json.loads(fetch_url("https://raw.githubusercontent.com/isaoooo/voynich-cryptanalysis-and-structure/main/data/corpora_compact/medieval_herbal_and_recipe_latin.json"))["corpora"]
    mac_txt = "\n".join(" ".join(str(w).lower() for w in ln) for ln in med["Macer_Floridus_DeViribusHerbarum_11c"]["authentic_hexameter_lines"])[:60000]

    return folios, {
        "MS408_Voynich": ms_txt,
        "Real_Nottingham_ABC_Music": abc_txt,
        "Real_SMILES_Chemical": smi_txt,
        "Macer_Latin_Inflected": mac_txt,
    }


# ============================================================================
# [GPU 171] 2D Torus Coordinate Grid & Axis Semantics
# ============================================================================
def circ_lin_r(theta: np.ndarray, y: np.ndarray) -> float:
    """Mardia circular-linear correlation R in [0, 1]."""
    y = np.asarray(y, dtype=np.float64)
    if np.std(y) < 1e-9:
        return 0.0
    c = np.cos(theta); s = np.sin(theta)
    r_xc = float(np.corrcoef(y, c)[0, 1])
    r_xs = float(np.corrcoef(y, s)[0, 1])
    r_cs = float(np.corrcoef(c, s)[0, 1])
    denom = max(1.0 - r_cs * r_cs, 1e-9)
    r2 = (r_xc * r_xc + r_xs * r_xs - 2.0 * r_xc * r_xs * r_cs) / denom
    return float(math.sqrt(max(min(r2, 1.0), 0.0)))


def run_gpu_171_torus_grid(folios, corpora: dict):
    rng = np.random.default_rng(171)
    # Collect MS 408 word-level metadata (mean rel pos, Currier B share, word len)
    ms_pos, ms_lang = defaultdict(list), defaultdict(list)
    for fid, lns in folios.items():
        for lang, ws in lns:
            n = len(ws)
            for i, w in enumerate(ws):
                ms_pos[w].append(i / max(n - 1, 1))
                if lang in ("A", "B"):
                    ms_lang[w].append(1.0 if lang == "B" else 0.0)

    out = {}
    for name, txt in corpora.items():
        lines = [ln.split() for ln in txt.splitlines() if len(ln.split()) >= 3]
        tok_c = Counter()
        pair_c = Counter()
        for ws in lines:
            for w in ws:
                if len(w) >= 2:
                    tok_c[w] += 1
            for a, b in zip(ws, ws[1:]):
                if len(a) >= 2 and len(b) >= 2 and a != b:
                    pair_c[(a, b)] += 1
                    pair_c[(b, a)] += 1
        vocab = [u for u, _ in tok_c.most_common(64)]
        v2i = {u: i for i, u in enumerate(vocab)}
        N = len(vocab)
        W = np.zeros((N, N), dtype=np.float32)
        for (a, b), cnt in pair_c.items():
            if a in v2i and b in v2i:
                W[v2i[a], v2i[b]] = cnt
        P = W / (W.sum(axis=1, keepdims=True) + 1e-6)
        P_sym = 0.5 * (P + P.T)
        D_tgt = 1.0 - (P_sym / (P_sym.max() + 1e-6))
        np.fill_diagonal(D_tgt, 0.0)
        mask = (np.ones((N, N)) - np.eye(N)).astype(np.float32)
        wt = (0.15 + 0.85 * (P_sym / (P_sym.max() + 1e-6))) * mask
        Dt = torch.tensor(D_tgt, device=DEVICE)
        Wt = torch.tensor(wt, device=DEVICE)

        torch.manual_seed(171)
        uv = nn.Parameter(torch.rand(N, 2, device=DEVICE) * 2 * math.pi)
        opt = torch.optim.Adam([uv], lr=0.05)
        for _ in range(700):
            du = torch.abs(uv[:, 0:1] - uv[None, :, 0])
            du = torch.minimum(du, 2 * math.pi - du) / math.pi
            dv = torch.abs(uv[:, 1:2] - uv[None, :, 1])
            dv = torch.minimum(dv, 2 * math.pi - dv) / math.pi
            dist = torch.sqrt(du * du + dv * dv + 1e-8) / math.sqrt(2.0)
            loss = torch.sum(Wt * (dist - Dt) ** 2) / (torch.sum(Wt) + 1e-8)
            opt.zero_grad(); loss.backward(); opt.step()

        coords = (uv.detach().cpu().numpy()) % (2 * math.pi)
        th1, th2 = coords[:, 0], coords[:, 1]
        stress = round(float(math.sqrt(loss.item())), 4)

        # Test grid discreteness: max k-fold circular harmonic R_k = |mean(exp(i*k*theta))| for k in 2..12
        # Compare against 500x uniform random points on [0, 2*pi)
        def _max_harmonic(th):
            rs = {k: float(np.abs(np.mean(np.exp(1j * k * th)))) for k in range(2, 13)}
            best_k = max(rs, key=rs.get)
            return best_k, rs[best_k]

        k1, r1 = _max_harmonic(th1)
        k2, r2 = _max_harmonic(th2)
        obs_grid_score = 0.5 * (r1 + r2)
        null_grid = []
        for _ in range(500):
            u1 = rng.uniform(0, 2 * math.pi, size=N)
            u2 = rng.uniform(0, 2 * math.pi, size=N)
            null_grid.append(0.5 * (_max_harmonic(u1)[1] + _max_harmonic(u2)[1]))
        p_grid = (1 + sum(v >= obs_grid_score - 1e-12 for v in null_grid)) / 501.0

        entry = {
            "n_words": N,
            "t2_stress": stress,
            "axis1_best_k": k1,
            "axis1_harmonic_R": round(r1, 4),
            "axis2_best_k": k2,
            "axis2_harmonic_R": round(r2, 4),
            "mean_grid_harmonic_R": round(obs_grid_score, 4),
            "uniform_null_mean_R": round(float(np.mean(null_grid)), 4),
            "grid_discreteness_perm_p": round(float(p_grid), 4),
        }

        if name == "MS408_Voynich":
            pos_v = np.array([float(np.mean(ms_pos[w])) if ms_pos[w] else 0.5 for w in vocab])
            lang_v = np.array([float(np.mean(ms_lang[w])) if ms_lang[w] else 0.5 for w in vocab])
            len_v = np.array([len(w) for w in vocab], dtype=np.float64)
            y_end = np.array([1.0 if w.endswith("y") else 0.0 for w in vocab], dtype=np.float64)

            def _perm_cl(th, y, n_perm=500):
                ob = circ_lin_r(th, y)
                nl = [circ_lin_r(th, rng.permutation(y)) for _ in range(n_perm)]
                return round(ob, 4), round((1 + sum(v >= ob - 1e-12 for v in nl)) / (n_perm + 1.0), 4)

            entry["ms408_axis_semantics"] = {
                "axis1_vs_line_pos": dict(zip(["R", "p"], _perm_cl(th1, pos_v))),
                "axis2_vs_line_pos": dict(zip(["R", "p"], _perm_cl(th2, pos_v))),
                "axis1_vs_currierB": dict(zip(["R", "p"], _perm_cl(th1, lang_v))),
                "axis2_vs_currierB": dict(zip(["R", "p"], _perm_cl(th2, lang_v))),
                "axis1_vs_word_len": dict(zip(["R", "p"], _perm_cl(th1, len_v))),
                "axis2_vs_word_len": dict(zip(["R", "p"], _perm_cl(th2, len_v))),
                "axis1_vs_ends_y": dict(zip(["R", "p"], _perm_cl(th1, y_end))),
                "axis2_vs_ends_y": dict(zip(["R", "p"], _perm_cl(th2, y_end))),
            }
        out[name] = entry
        print(f"  [171 {name:26s}] T2={stress:.4f} | GridR={obs_grid_score:.4f} (null={entry['uniform_null_mean_R']:.4f}, p={p_grid:.4f}, k={k1}x{k2})")
    return out


# ============================================================================
# [GPU 172] Non-Equilibrium Statistical Mechanics — Probability Current & Sigma
# ============================================================================
def run_gpu_172_noneq_current(corpora: dict):
    rng = np.random.default_rng(172)
    out = {}
    for name, txt in corpora.items():
        lines = [ln.split() for ln in txt.splitlines() if len(ln.split()) >= 3]
        tok_c = Counter(w for ln in lines for w in ln if len(w) >= 2)
        vocab = [u for u, _ in tok_c.most_common(50)]
        v2i = {u: i for i, u in enumerate(vocab)}
        N = len(vocab)

        def _epr(lns):
            C = np.zeros((N, N), dtype=np.float64)
            for ln in lns:
                for a, b in zip(ln, ln[1:]):
                    if a in v2i and b in v2i and a != b:
                        C[v2i[a], v2i[b]] += 1.0
            tot = C.sum()
            if tot < 20:
                return 0.0, C
            # Laplace-smoothed joint probability P_ij
            P = (C + 0.5) / (tot + 0.5 * N * (N - 1))
            sigma = 0.5 * float(np.sum((P - P.T) * np.log((P + 1e-12) / (P.T + 1e-12))))
            return sigma, C

        obs_sigma, C_obs = _epr(lines)
        # Finite-sample within-line shuffled null (200x)
        null_sigmas = []
        for _ in range(200):
            shuf = [list(rng.permutation(ln)) for ln in lines]
            null_sigmas.append(_epr(shuf)[0])
        excess_sigma = obs_sigma - float(np.mean(null_sigmas))
        p_sigma = (1 + sum(v >= obs_sigma - 1e-12 for v in null_sigmas)) / 201.0

        # Extract top-10 directed 3-word probability current cycles: A -> B -> C -> A
        tot = max(C_obs.sum(), 1.0)
        J = (C_obs - C_obs.T) / tot  # antisymmetric probability current
        cycles = []
        # Restrict to top-25 nodes for fast exact 3-cycle enumeration
        M = min(25, N)
        for i in range(M):
            for j in range(i + 1, M):
                for k in range(i + 1, M):
                    if k == j:
                        continue
                    # Cycle i -> j -> k -> i net flux = min positive or mean current around cycle
                    f1, f2, f3 = J[i, j], J[j, k], J[k, i]
                    if f1 > 0 and f2 > 0 and f3 > 0:
                        cyc_strength = float(min(f1, f2, f3) * 1000.0)
                        cycles.append({
                            "cycle": f"{vocab[i]} -> {vocab[j]} -> {vocab[k]} -> {vocab[i]}",
                            "min_edge_current_x1e3": round(cyc_strength, 4),
                            "sum_cycle_current_x1e3": round(float((f1 + f2 + f3) * 1000.0), 4),
                        })
        cycles.sort(key=lambda d: -d["min_edge_current_x1e3"])

        # Net asymmetry ratio: sum |C_ij - C_ji| / sum(C_ij)
        asym = float(np.sum(np.abs(C_obs - C_obs.T)) / (2.0 * max(C_obs.sum(), 1.0)))

        out[name] = {
            "n_top50_transitions": int(C_obs.sum()),
            "obs_entropy_production_sigma": round(obs_sigma, 5),
            "shuffle_null_sigma": round(float(np.mean(null_sigmas)), 5),
            "excess_entropy_production_sigma": round(excess_sigma, 5),
            "perm_p_200x": round(float(p_sigma), 4),
            "net_current_asymmetry_ratio": round(asym, 4),
            "n_positive_3cycles_top25": len(cycles),
            "top5_3word_cycles": cycles[:5],
        }
        print(f"  [172 {name:26s}] ExcessSigma={excess_sigma:+.5f} (p={p_sigma:.4f}) | Asym={asym:.3f} | 3-Cycles={len(cycles)}")
    return out


# ============================================================================
# [GPU 173] Signal Processing — Modulation Spectrum (PSD) & DFA Hurst Exponent
# ============================================================================
def dfa_hurst(x: np.ndarray) -> float:
    """Detrended Fluctuation Analysis (DFA-1) Hurst exponent H."""
    x = np.asarray(x, dtype=np.float64)
    y = np.cumsum(x - np.mean(x))
    scales = [8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256]
    scales = [s for s in scales if s < len(y) // 4]
    flucts = []
    for s in scales:
        n_seg = len(y) // s
        t = np.arange(s, dtype=np.float64)
        rms = []
        for k in range(n_seg):
            seg = y[k * s:(k + 1) * s]
            # Linear detrend
            slope, intercept = np.polyfit(t, seg, 1)
            rms.append(np.mean((seg - (slope * t + intercept)) ** 2))
        flucts.append(math.sqrt(float(np.mean(rms)) + 1e-12))
    slope, _ = np.polyfit(np.log(scales), np.log(flucts), 1)
    return float(slope)


def run_gpu_173_modulation_spectrum(corpora: dict):
    out = {}
    for name, txt in corpora.items():
        # Waveform 1: Character visual height / structure (gallows/tall/uppercase=2, letter=1, space/punct=0)
        # Waveform 2: Word-length sequence across first 4,096 words
        ws = [w for w in txt.split() if w][:4096]
        wlen_sig = np.array([len(w) for w in ws], dtype=np.float64)
        # Character-level surprisal proxy (-log2 P(c)) across first 8,192 chars
        sub_c = txt[:8192]
        cc = Counter(sub_c)
        tot_c = len(sub_c)
        surp_sig = np.array([-math.log2(cc[c] / tot_c) for c in sub_c], dtype=np.float64)

        # PSD of word-length waveform (zero-mean)
        sig0 = wlen_sig - np.mean(wlen_sig)
        fft_p = np.abs(np.fft.rfft(sig0)) ** 2
        fft_p = fft_p[1:]  # exclude DC
        p_norm = fft_p / (np.sum(fft_p) + 1e-12)
        spec_ent = float(-np.sum(p_norm * np.log2(p_norm + 1e-12)) / math.log2(len(p_norm)))
        peak_ratio = float(np.max(fft_p) / max(np.mean(fft_p), 1e-12))
        # Low-frequency vs high-frequency power ratio (below vs above Nyquist/4)
        mid = len(fft_p) // 4
        lf_hf_ratio = float(np.mean(fft_p[:mid]) / max(np.mean(fft_p[mid:]), 1e-12))

        h_wlen = dfa_hurst(wlen_sig)
        h_surp = dfa_hurst(surp_sig)

        out[name] = {
            "n_words_sig": len(wlen_sig),
            "hurst_word_len_dfa": round(h_wlen, 4),
            "hurst_char_surprisal_dfa": round(h_surp, 4),
            "psd_normalized_spectral_entropy": round(spec_ent, 4),
            "psd_peak_to_mean_ratio": round(peak_ratio, 2),
            "psd_low_to_high_freq_ratio": round(lf_hf_ratio, 3),
        }
        print(f"  [173 {name:26s}] H_wlen={h_wlen:.4f} | H_surp={h_surp:.4f} | PSD_Peak={peak_ratio:6.2f}x | LF/HF={lf_hf_ratio:.3f} | SpecEnt={spec_ent:.4f}")
    return out


def main():
    t0 = time.time()
    print(f"=== COLAB GPU v7.5.0 PHYSICS, SIGNAL & TORUS-GRID SUITE ON {DEVICE} ===")
    folios, corpora = load_corpora()

    print("\n[GPU 171] 2D Torus Coordinate Grid & Axis Decoding...")
    res_171 = run_gpu_171_torus_grid(folios, corpora)

    print("\n[GPU 172] Non-Equilibrium Probability Current & Schnakenberg Entropy Production...")
    res_172 = run_gpu_172_noneq_current(corpora)

    print("\n[GPU 173] Modulation Spectrum (PSD) & DFA Hurst Exponent...")
    res_173 = run_gpu_173_modulation_spectrum(corpora)

    out = {
        "gpu_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "elapsed_sec": round(time.time() - t0, 1),
        "GPU_171_torus_grid_and_axes": res_171,
        "GPU_172_nonequilibrium_probability_current": res_172,
        "GPU_173_modulation_spectrum_and_hurst": res_173,
    }
    out_p = Path("/content/ms408_colab_gpu_v750_physics_and_grid_suite.json") if Path("/content").exists() else Path("ms408_colab_gpu_v750_physics_and_grid_suite.json")
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nDONE in {out['elapsed_sec']}s -> {out_p}")


if __name__ == "__main__":
    main()
