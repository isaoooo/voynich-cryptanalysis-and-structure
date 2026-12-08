#!/usr/bin/env python3
"""
Exp1084 (Layer-4 Direct Showdown — Herbal-A "1-Page = 1-Plant Headword" Re-Mention & Cross-Section
Recipe Citation vs Real Historical Herbals [Shennong Bencao / Bencao Gangmu -> Shanghan Lun & Celsus V -> VI]):
Tests the classic hypothesis that each Herbal-A folio is a 1-page botanical entry whose headword
(P0 first word, gallows-stripped P0, Line-1 words, or First-Half Top-3 TF-IDF distinctive words)
names the illustrated plant and is re-mentioned later on the same page and cited in Pharma @L labels,
Stars Q20 recipes, or Herbal-B — at BOTH Raw Surface Word AND No-a/e Consonant Skeleton levels (Exp1080).
Compares MS 408 Herbal-A directly against authentic historical herbals/prescription pairs from
local_data/corpora_full/ (graceful fallback if local_data/ is absent):
  1) Shennong Bencao Jing (1-entry-per-herb) -> Shanghan Lun prescriptions,
  2) Bencao Gangmu (1-entry-per-herb) -> Shanghan Lun prescriptions,
  3) Celsus De Medicina Book V (Materia Medica) -> Book VI (Organ Remedies).
Zero historical plaintext words are claimed.
"""
import json
import re
import sys
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import fisher_exact

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from ivtff_parser import parse_ivtff
from exp826_constructive_simulation_v5_hybrid_llullian_computus_volvelle import extract_volvelle_108
from exp844_18x72x18_ring_cardinality_vs_15c_vademecum_inventories import strip_with_rings


def eval_entry_collection(entries: list[dict], target_pools: dict[str, set[str]], top_stop: set[str], rng: np.random.Generator) -> dict:
    """
    Generic apples-to-apples evaluator for a collection of herbal entries:
    Each entry dict has:
      - 'head_p0': list of candidate headwords (len 1..2; e.g. P0 or herb title)
      - 'line1': list of candidate tokens from Line 1 / Sentence 1 (non-stop)
      - 'first_half': list of all tokens in 1st half
      - 'second_half': list of all tokens in 2nd half
    Computes:
      1) Within-entry 2nd-half re-mention rate for P0, Line1, First-Half Top-3 TF-IDF, vs Random 1st-half non-stop token.
      2) Cross-section citation rate in each target pool for P0, Line1, Top-3 TF-IDF, vs Random 1st-half non-stop token.
    """
    # Compute corpus DF across first halves for TF-IDF
    n_docs = len(entries)
    df = Counter()
    for e in entries:
        for t in set(e["first_half"]):
            df[t] += 1

    # Collect per-category token hits
    cats = ["head_p0", "line1", "top3_tfidf", "rand_body"]
    re_hits = {c: [0, 0] for c in cats}  # [hits, total]
    type_sets = {c: set() for c in cats}

    for e in entries:
        h1 = e["first_half"]
        h2_set = set(e["second_half"])
        if len(h1) < 4 or len(h2_set) < 4:
            continue
        h1_ns = [t for t in h1 if t not in top_stop]
        if not h1_ns:
            continue

        # Top-3 TF-IDF in first half (non-stop)
        tf = Counter(h1_ns)
        scored = sorted(tf.keys(), key=lambda t: -(tf[t] * np.log((n_docs + 1.0) / (df[t] + 1.0))))
        top3 = scored[:3]

        # Random non-stop baseline from first half (sample 3 tokens)
        r_idx = rng.choice(len(h1_ns), size=min(3, len(h1_ns)), replace=False)
        rands = [h1_ns[i] for i in r_idx]

        # P0 (may be empty if stopword or missing)
        p0s = [t for t in e["head_p0"] if t]
        l1s = [t for t in e["line1"] if t not in top_stop]

        for cname, toks in [("head_p0", p0s), ("line1", l1s), ("top3_tfidf", top3), ("rand_body", rands)]:
            for t in toks:
                re_hits[cname][1] += 1
                if t in h2_set:
                    re_hits[cname][0] += 1
                type_sets[cname].add(t)

    # Compute within-entry re-mention rates & Fisher vs rand_body
    rb_h, rb_n = re_hits["rand_body"]
    within_res = {}
    for c in cats:
        h, n = re_hits[c]
        rate = h / max(n, 1)
        rb_rate = rb_h / max(rb_n, 1)
        or_v, p_v = fisher_exact([[h, n - h], [rb_h, rb_n - rb_h]], alternative="greater") if (c != "rand_body" and n > 0 and rb_n > 0) else (1.0, 1.0)
        within_res[c] = {
            "hits": h, "total": n, "rate_pct": round(100.0 * rate, 2),
            "ratio_vs_rand": round(rate / max(rb_rate, 1e-9), 3),
            "p_fisher_gt_rand": float(f"{p_v:.4e}"),
        }

    # Cross-section citation rates (unique types in each category appearing in target_pool)
    cross_res = {}
    for tname, tpool in target_pools.items():
        cross_res[tname] = {}
        rb_types = type_sets["rand_body"]
        rb_ch = sum(1 for t in rb_types if t in tpool)
        rb_cn = len(rb_types)
        rb_cr = rb_ch / max(rb_cn, 1)
        for c in cats:
            ts = type_sets[c]
            ch = sum(1 for t in ts if t in tpool)
            cn = len(ts)
            cr = ch / max(cn, 1)
            or_v, p_v = fisher_exact([[ch, cn - ch], [rb_ch, rb_cn - rb_ch]], alternative="greater") if (c != "rand_body" and cn > 0 and rb_cn > 0) else (1.0, 1.0)
            cross_res[tname][c] = {
                "cited_types": ch, "total_types": cn, "rate_pct": round(100.0 * cr, 2),
                "ratio_vs_rand": round(cr / max(rb_cr, 1e-9), 3),
                "p_fisher_gt_rand": float(f"{p_v:.4e}"),
            }

    return {"n_entries": n_docs, "within_entry_second_half_remention": within_res, "cross_section_citation": cross_res}


def parse_chinese_bencao(path: Path, max_entries: int = 250) -> list[dict]:
    """Parse <篇名>HERB_NAME entries from shennong_bencao.txt or bencao_gangmu.txt."""
    txt = path.read_text(encoding="utf-8", errors="ignore")
    blocks = txt.split("<篇名>")
    entries = []
    for blk in blocks[1:]:
        lines = [ln.strip() for ln in blk.splitlines() if ln.strip()]
        if not lines:
            continue
        title = re.sub(r"[^\u4e00-\u9fff]", "", lines[0])
        if not (2 <= len(title) <= 4):
            continue
        if any(bad in title for bad in ("序", "目录", "总论", "凡例", "卷", "部", "附")):
            continue
        body_raw = "".join(lines[1:])
        body_raw = re.sub(r"^内容[：:]", "", body_raw)
        chars = re.sub(r"[^\u4e00-\u9fff]", "", body_raw)
        if len(chars) < 50:
            continue
        # Tokenize into overlapping 2-char bigrams (standard classical Chinese lexical unit)
        bigrams = [chars[i:i + 2] for i in range(len(chars) - 1)]
        mid = len(bigrams) // 2
        # Check if exact herb title (or its 2-char core) appears in second half
        t_tok = title[:2]
        entries.append({
            "title": title,
            "head_p0": [t_tok],
            "line1": bigrams[:8],
            "first_half": bigrams[:mid],
            "second_half": bigrams[mid:],
        })
        if len(entries) >= max_entries:
            break
    return entries


def parse_celsus_xml_chapters(path: Path) -> list[list[str]]:
    """Extract Latin word lists per chapter/section from TEI XML."""
    tree = ET.parse(path)
    root = tree.getroot()
    chapters = []
    for elem in root.iter():
        if elem.tag.endswith("div") and elem.attrib.get("subtype") in ("chapter", "section"):
            txt = " ".join(elem.itertext())
            ws = re.findall(r"[a-z]+", txt.lower())
            if len(ws) >= 40:
                chapters.append(ws)
    return chapters


def run_exp1084() -> dict:
    print("=== Exp1084 (Layer-4 Direct Showdown): Herbal-A Headword Re-Mention & Recipe Citation vs Real Herbals ===")
    lines, _, fmeta = parse_ivtff(str(ROOT / "data/ZL3b-n.txt"))
    all_p_ws = [t.word for r in lines if r.locus_class == "P" for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
    r1_set, _, r3_set, _ = extract_volvelle_108(all_p_ws, 18, 72, 18)
    r1_s = sorted([p for p in r1_set if p], key=len, reverse=True)
    r3_s = sorted([s for s in r3_set if s], key=len, reverse=True)

    def peel_no_ae(w: str) -> str:
        _, st, _ = strip_with_rings(w, r1_s, r3_s)
        sk = re.sub(r"[ae]", "", st if st else w)
        return sk if sk else "<V>"

    def strip_gallows_init(w: str) -> str:
        # Exp22A: strip decorative paragraph-initial p/f/t/k gallows
        if len(w) >= 3 and w[0] in ("p", "f", "t", "k"):
            return w[1:]
        return w

    # Group Herbal-A folios (all Herbal-A prose folios)
    ha_fol_lines = defaultdict(list)
    pharma_lbl_raw, stars_raw, hb_raw = [], [], []
    for r in lines:
        ws = [t.word for t in r.tokens if re.match(r"^[a-z]+$", t.word)]
        if not ws:
            continue
        if r.locus_class == "P" and r.section == "H" and r.language == "A":
            ha_fol_lines[r.folio].append(ws)
        elif r.locus_class == "L" and r.section == "P":
            pharma_lbl_raw.extend(ws)
        elif r.locus_class == "P" and r.section == "S" and r.quire == "T":
            stars_raw.extend(ws)
        elif r.locus_class == "P" and r.section == "H" and r.language == "B":
            hb_raw.extend(ws)

    rng = np.random.default_rng(1084)
    ms408_results = {}

    for lvl_name, xform, strip_p0_gal in [
        ("MS408_HerbalA_RawWord", lambda w: w, False),
        ("MS408_HerbalA_RawWord_GallowsStrippedP0", lambda w: w, True),
        ("MS408_HerbalA_NoAE_Skeleton", peel_no_ae, False),
    ]:
        top_stop = {t for t, _ in Counter(xform(w) for w in all_p_ws).most_common(20)} | {"<V>"}
        entries = []
        for f, l_list in sorted(ha_fol_lines.items()):
            flat = [xform(w) for ln in l_list for w in ln]
            if len(flat) < 20:
                continue
            mid = len(flat) // 2
            p0_raw = l_list[0][0]
            p0_tok = xform(strip_gallows_init(p0_raw) if strip_p0_gal else p0_raw)
            l1_toks = [xform(w) for w in l_list[0]]
            entries.append({
                "folio": f, "head_p0": [p0_tok], "line1": l1_toks,
                "first_half": flat[:mid], "second_half": flat[mid:],
            })
        tpools = {
            "Pharma_Labels": {xform(w) for w in pharma_lbl_raw},
            "Stars_Q20_Recipes": {xform(w) for w in stars_raw},
            "Herbal_B_Body": {xform(w) for w in hb_raw},
        }
        res = eval_entry_collection(entries, tpools, top_stop, rng)
        ms408_results[lvl_name] = res
        w_p0 = res["within_entry_second_half_remention"]["head_p0"]
        w_l1 = res["within_entry_second_half_remention"]["line1"]
        w_tf = res["within_entry_second_half_remention"]["top3_tfidf"]
        w_rb = res["within_entry_second_half_remention"]["rand_body"]
        c_ph = res["cross_section_citation"]["Pharma_Labels"]
        c_st = res["cross_section_citation"]["Stars_Q20_Recipes"]
        print(
            f"  [{lvl_name:40s} n={res['n_entries']}] 2nd-Half Re-Mention: P0={w_p0['rate_pct']:.1f}% ({w_p0['ratio_vs_rand']:.2f}x, p={w_p0['p_fisher_gt_rand']:.2e}) | "
            f"L1={w_l1['rate_pct']:.1f}% ({w_l1['ratio_vs_rand']:.2f}x) | Top3={w_tf['rate_pct']:.1f}% ({w_tf['ratio_vs_rand']:.2f}x) | Rand={w_rb['rate_pct']:.1f}%"
        )
        print(
            f"     Citation -> Pharma@L: P0={c_ph['head_p0']['rate_pct']:.1f}% vs Rand={c_ph['rand_body']['rate_pct']:.1f}% (p={c_ph['head_p0']['p_fisher_gt_rand']:.2f}) | "
            f"StarsQ20: P0={c_st['head_p0']['rate_pct']:.1f}% vs Rand={c_st['rand_body']['rate_pct']:.1f}% (p={c_st['head_p0']['p_fisher_gt_rand']:.2f})"
        )

    # External Real Historical Herbal Controls from local_data/corpora_full/
    corp_dir = ROOT / "local_data/corpora_full"
    real_controls = {}
    if (corp_dir / "shennong_bencao.txt").exists() and (corp_dir / "shanghan_lun.txt").exists():
        sh_txt = re.sub(r"[^\u4e00-\u9fff]", "", (corp_dir / "shanghan_lun.txt").read_text(encoding="utf-8", errors="ignore"))
        sh_bigrams = {sh_txt[i:i + 2] for i in range(len(sh_txt) - 1)}

        for cname, fname, max_e in [
            ("Real_Shennong_Bencao_to_ShanghanLun", "shennong_bencao.txt", 250),
            ("Real_Bencao_Gangmu_to_ShanghanLun", "bencao_gangmu.txt", 250),
        ]:
            fp = corp_dir / fname
            if not fp.exists():
                continue
            ents = parse_chinese_bencao(fp, max_entries=max_e)
            all_bg = [t for e in ents for t in e["first_half"] + e["second_half"]]
            stop_cn = {t for t, _ in Counter(all_bg).most_common(30)}
            res = eval_entry_collection(ents, {"ShanghanLun_Prescriptions": sh_bigrams}, stop_cn, rng)
            real_controls[cname] = res
            w_p0 = res["within_entry_second_half_remention"]["head_p0"]
            w_tf = res["within_entry_second_half_remention"]["top3_tfidf"]
            w_rb = res["within_entry_second_half_remention"]["rand_body"]
            c_sh = res["cross_section_citation"]["ShanghanLun_Prescriptions"]
            print(
                f"  [{cname:40s} n={res['n_entries']}] 2nd-Half Re-Mention: Title={w_p0['rate_pct']:.1f}% ({w_p0['ratio_vs_rand']:.2f}x, p={w_p0['p_fisher_gt_rand']:.2e}) | "
                f"Top3={w_tf['rate_pct']:.1f}% ({w_tf['ratio_vs_rand']:.2f}x) | Rand={w_rb['rate_pct']:.1f}%"
            )
            print(
                f"     Citation -> ShanghanLun: Title={c_sh['head_p0']['rate_pct']:.1f}% vs Rand={c_sh['rand_body']['rate_pct']:.1f}% ({c_sh['head_p0']['ratio_vs_rand']:.2f}x, p={c_sh['head_p0']['p_fisher_gt_rand']:.2e})"
            )

    if (corp_dir / "celsus_lat5.xml").exists() and (corp_dir / "celsus_lat6.xml").exists():
        ch5 = parse_celsus_xml_chapters(corp_dir / "celsus_lat5.xml")
        ch6 = parse_celsus_xml_chapters(corp_dir / "celsus_lat6.xml")
        all_lat = [w for ch in ch5 + ch6 for w in ch]
        stop_lat = {w for w, _ in Counter(all_lat).most_common(40)}
        c6_pool = {w for ch in ch6 for w in ch}
        c5_entries = []
        for ch in ch5:
            mid = len(ch) // 2
            ns_first = [w for w in ch[:12] if w not in stop_lat]
            c5_entries.append({
                "head_p0": ns_first[:1],
                "line1": ch[:10],
                "first_half": ch[:mid],
                "second_half": ch[mid:],
            })
        res = eval_entry_collection(c5_entries, {"Celsus_BookVI_Remedies": c6_pool}, stop_lat, rng)
        real_controls["Real_Celsus_BookV_to_BookVI"] = res
        w_p0 = res["within_entry_second_half_remention"]["head_p0"]
        w_tf = res["within_entry_second_half_remention"]["top3_tfidf"]
        w_rb = res["within_entry_second_half_remention"]["rand_body"]
        c_b6 = res["cross_section_citation"]["Celsus_BookVI_Remedies"]
        print(
            f"  [{'Real_Celsus_BookV_to_BookVI':40s} n={res['n_entries']}] 2nd-Half Re-Mention: Head={w_p0['rate_pct']:.1f}% ({w_p0['ratio_vs_rand']:.2f}x, p={w_p0['p_fisher_gt_rand']:.2e}) | "
            f"Top3={w_tf['rate_pct']:.1f}% ({w_tf['ratio_vs_rand']:.2f}x) | Rand={w_rb['rate_pct']:.1f}%"
        )
        print(
            f"     Citation -> Celsus BookVI: Head={c_b6['head_p0']['rate_pct']:.1f}% vs Rand={c_b6['rand_body']['rate_pct']:.1f}% ({c_b6['head_p0']['ratio_vs_rand']:.2f}x, p={c_b6['head_p0']['p_fisher_gt_rand']:.2e})"
        )

    out = {
        "experiment": "Exp1084",
        "title": "Herbal-A 1-Page=1-Plant Headword Re-Mention & Cross-Section Recipe Citation Showdown vs Real Historical Herbals",
        "ms408_herbalA": ms408_results,
        "real_historical_herbals": real_controls,
    }
    out_path = ROOT / "results/exp1084_herbalA_headword_plant_name_remention_and_recipe_citation_vs_real_herbals.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved -> {out_path}")
    return out


if __name__ == "__main__":
    run_exp1084()
