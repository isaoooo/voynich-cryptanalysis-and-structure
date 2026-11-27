#!/usr/bin/env python3
"""
Experiment 5: Multi-Transcriber & Non-EVA Alphabet Robustness Audit (Proposal 9).

Tests whether the headline sub-glyph and cross-word laws are artifacts of Zandbergen-Landini's
EVA transliteration (`ZL3b-n.txt`) by re-running the exact folio-clustered analyses across
FOUR independent human transcriptions spanning 50 years and THREE distinct alphabets:

  1. ZL (Zandbergen-Landini, 2025) — EVA alphabet (`data/ZL3b-n.txt`)
  2. IT (Takeshi Takahashi, 1999)  — Independent full-MS visual reading in EVA (`IT2a-n.txt`)
  3. FG (First Study Group / William F. Friedman team, 1970s) — Native FSG alphabet (`FG2a-n.txt`),
     where EVA digraphs/clusters are atomic single characters:
       r='R', l='E', a='A', d='8', k='D', t='H', ch='T', sh='S', ckh='DZ', cth='HZ', y='G'
  4. CD (Prescott Currier & Mary D'Imperio, 1970s) — Native Currier alphabet (`CD2a-n.txt`),
     where:
       r='R', l='E', a='A', d='8', k='F', t='P', ch='S', sh='Z', ckh='X', cth='Q', y='9'
"""
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parent.parent


def parse_generic_ivtff_p_lines(path: Path):
    """Parses paragraph (@P/+P/*P/=P) lines for any IVTFF 2.0 alphabet (EVA, FSG, or Currier)."""
    line_re = re.compile(r"^<(f\d+[rv]\d?)\.([^,>]+),([^>]+)>\s*(.*)$")
    out = []
    for raw in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if not raw or raw.startswith("#"):
            continue
        m = line_re.match(raw)
        if not m:
            continue
        fol, _, ltag, body = m.groups()
        core = re.sub(r"^[@+*=~&]+", "", ltag)
        if not core.startswith("P"):
            continue
        s = re.sub(r"<!.*?>", "", body)
        s = re.sub(r"<[^>]*>", " ", s)
        s = re.sub(r"@\d+;", "?", s)
        s = re.sub(r"\[([^\]]+)\]", lambda x: x.group(1).split(":")[0], s)
        s = s.replace("{", "").replace("}", "").replace("'", "")
        toks = []
        for p in re.split(r"[.,\s]+", s.strip()):
            cleaned = re.sub(r"[^A-Za-z0-9?]", "", p)
            if cleaned and "?" not in cleaned:
                toks.append(cleaned)
        if toks:
            out.append((fol, toks))
    return out


ALPHABET_SPECS = {
    "ZL_Zandbergen_EVA": {
        "file": "data/ZL3b-n.txt", "case": "lower",
        "r": "r", "l": "l", "a": "a", "d": "d",
        "k": "k", "t": "t", "ch": "ch", "sh": "sh",
        "bench_kt": ("ckh", "cth"),
        "bench_y_end": ("ckhy", "cthy", "ckhey", "cthey"),
        "plain_y_end": ("ky", "ty", "key", "tey"),
    },
    "IT_Takahashi_EVA": {
        "file": "data/transcriptions/IT2a-n.txt", "case": "lower",
        "r": "r", "l": "l", "a": "a", "d": "d",
        "k": "k", "t": "t", "ch": "ch", "sh": "sh",
        "bench_kt": ("ckh", "cth"),
        "bench_y_end": ("ckhy", "cthy", "ckhey", "cthey"),
        "plain_y_end": ("ky", "ty", "key", "tey"),
    },
    "FG_Friedman_FSG": {
        "file": "data/transcriptions/FG2a-n.txt", "case": "upper",
        "r": "R", "l": "E", "a": "A", "d": "8",
        "k": "D", "t": "H", "ch": "T", "sh": "S",
        "bench_kt": ("DZ", "HZ"),
        "bench_y_end": ("DZG", "HZG", "DZCG", "HZCG"),
        "plain_y_end": ("DG", "HG", "DCG", "HCG"),
    },
    "CD_Currier_1970s": {
        "file": "data/transcriptions/CD2a-n.txt", "case": "upper",
        "r": "R", "l": "E", "a": "A", "d": "8",
        "k": "F", "t": "P", "ch": "S", "sh": "Z",
        "bench_kt": ("X", "Q"),
        "bench_y_end": ("X9", "Q9", "XC9", "QC9"),
        "plain_y_end": ("F9", "P9", "FC9", "PC9"),
    },
}


def evaluate_transcription(name, spec):
    raw_lines = parse_generic_ivtff_p_lines(ROOT / spec["file"])
    p_lines = [(fol, [w.lower() if spec["case"] == "lower" else w.upper() for w in ws]) for fol, ws in raw_lines]
    vocab = Counter(w for _, ws in p_lines for w in ws)
    n_folios_total = len({fol for fol, _ in p_lines})

    rc, lc, ac, dc = spec["r"], spec["l"], spec["a"], spec["d"]
    kc, tc, chc, shc = spec["k"], spec["t"], spec["ch"], spec["sh"]
    b1, b2 = spec["bench_kt"]

    # 1. Exhaustive (-r, -l) minimal pairs -> next-word 'a-' and 'd-'
    stems_rl = {w[:-1] for w in vocab if len(w) >= 2 and w.endswith(rc) and (w[:-1] + lc) in vocab}
    r_set = {s + rc for s in stems_rl}
    l_set = {s + lc for s in stems_rl}

    fol_rl = defaultdict(lambda: [0, 0, 0, 0, 0, 0])  # ra, rd, nr, la, ld, nl
    for fol, ws in p_lines:
        for i in range(len(ws) - 1):
            u, v = ws[i], ws[i + 1]
            ia = 1 if v.startswith(ac) else 0
            id_ = 1 if v.startswith(dc) else 0
            if u in r_set:
                fol_rl[fol][0] += ia; fol_rl[fol][1] += id_; fol_rl[fol][2] += 1
            elif u in l_set:
                fol_rl[fol][3] += ia; fol_rl[fol][4] += id_; fol_rl[fol][5] += 1

    valid_rl = [v for v in fol_rl.values() if v[2] >= 2 and v[5] >= 2]
    diff_a = [v[0] / v[2] - v[3] / v[5] for v in valid_rl]
    diff_d = [v[1] / v[2] - v[4] / v[5] for v in valid_rl]

    # 2. Exhaustive (ch-, sh-) minimal pairs & k->t stroke & bench -y closure
    L_ch = len(chc)
    stems_cs = {w[L_ch:] for w in vocab if len(w) > L_ch and w.startswith(chc) and (shc + w[L_ch:]) in vocab}
    ch_set = {chc + s for s in stems_cs}
    sh_set = {shc + s for s in stems_cs}

    fol_kx, fol_tx, fol_chx, fol_shx, fol_by, fol_py = (defaultdict(list) for _ in range(6))
    for fol, ws in p_lines:
        nt = len(ws)
        if nt < 3:
            continue
        for idx, w in enumerate(ws):
            x = idx / (nt - 1)
            if b1 in w or b2 in w:
                fol_by[fol].append(1.0 if w.endswith(spec["bench_y_end"]) else 0.0)
            elif kc in w or tc in w:
                fol_py[fol].append(1.0 if w.endswith(spec["plain_y_end"]) else 0.0)
                if 0 < idx < nt - 1:
                    if kc in w and tc not in w: fol_kx[fol].append(x)
                    elif tc in w and kc not in w: fol_tx[fol].append(x)
            if 0 < idx < nt - 1:
                if w in ch_set: fol_chx[fol].append(x)
                elif w in sh_set: fol_shx[fol].append(x)

    d_kt = [np.mean(fol_tx[f]) - np.mean(fol_kx[f]) for f in sorted(fol_kx) if len(fol_kx[f]) >= 3 and len(fol_tx[f]) >= 3]
    d_cs = [np.mean(fol_shx[f]) - np.mean(fol_chx[f]) for f in sorted(fol_chx) if len(fol_chx[f]) >= 2 and len(fol_shx[f]) >= 2]
    d_by = [np.mean(fol_by[f]) - np.mean(fol_py[f]) for f in sorted(fol_by) if len(fol_by[f]) >= 2 and len(fol_py[f]) >= 3]

    return {
        "n_folios": n_folios_total,
        "n_tokens": sum(vocab.values()),
        "r_vs_l_to_a": {
            "n_minimal_pairs": len(stems_rl), "n_paired_folios": len(diff_a),
            "mean_diff_pct": round(100.0 * float(np.mean(diff_a)), 2),
            "folio_wilcoxon_p": float(wilcoxon(diff_a)[1]),
        },
        "r_vs_l_to_d": {
            "mean_diff_pct": round(100.0 * float(np.mean(diff_d)), 2),
            "folio_wilcoxon_p": float(wilcoxon(diff_d)[1]),
        },
        "k_to_t_dx": {
            "n_paired_folios": len(d_kt), "mean_dx": round(float(np.mean(d_kt)), 4),
            "folio_wilcoxon_p": float(wilcoxon(d_kt)[1]),
        },
        "ch_to_sh_dx": {
            "n_minimal_pairs": len(stems_cs), "n_paired_folios": len(d_cs),
            "mean_dx": round(float(np.mean(d_cs)), 4),
            "folio_wilcoxon_p": float(wilcoxon(d_cs)[1]),
        },
        "bench_y_closure": {
            "n_paired_folios": len(d_by), "mean_diff_pct": round(100.0 * float(np.mean(d_by)), 2),
            "folio_wilcoxon_p": float(wilcoxon(d_by)[1]),
        },
    }


def run_exp5():
    print("\n=== EXP 5: MULTI-TRANSCRIBER & NON-EVA ROBUSTNESS AUDIT (ZL, TAKAHASHI, FRIEDMAN, CURRIER) ===")
    results = {}
    for name, spec in ALPHABET_SPECS.items():
        r = evaluate_transcription(name, spec)
        results[name] = r
        print(
            f"  [{name:18s}] ({r['n_folios']:3d} fols, {r['n_tokens']:5d}w) | "
            f"-r/-l->a: {r['r_vs_l_to_a']['mean_diff_pct']:+5.2f}% (p={r['r_vs_l_to_a']['folio_wilcoxon_p']:.1e}) | "
            f"k->t dx={r['k_to_t_dx']['mean_dx']:+.4f} (p={r['k_to_t_dx']['folio_wilcoxon_p']:.1e}) | "
            f"ch->sh dx={r['ch_to_sh_dx']['mean_dx']:+.4f} (p={r['ch_to_sh_dx']['folio_wilcoxon_p']:.1e}) | "
            f"bench-y={r['bench_y_closure']['mean_diff_pct']:+5.1f}% (p={r['bench_y_closure']['folio_wilcoxon_p']:.1e})"
        )
    (ROOT / "results/exp5_transcriber_robustness.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results


if __name__ == "__main__":
    run_exp5()
