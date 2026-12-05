#!/usr/bin/env python3
"""
Automated Pre-Experiment Prior-Check CLI & Library (`Exp1`-`Exp541`).

Searches across:
  1. `results/master_ledger_exp1_541.json` (4 Unsolved Decipherment Walls, Curated
     Established Facts & Falsified Hypotheses, Open Questions, and all 541 experiments)
  2. `results/fdr_and_integrity_audit.json` (881 primary statistical tests & null controls)

Usage:
  python3 src/check_prior_experiments.py --query "-m margin short continuing"
  python3 src/check_prior_experiments.py --title "Exp542" --wall W4 --query "p/f line 0 gallows strip"
"""
import argparse
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LEDGER_PATH = ROOT / "results" / "master_ledger_exp1_541.json"
FDR_PATH = ROOT / "results" / "fdr_and_integrity_audit.json"

STOP_TOKENS = {"the", "and", "for", "with", "from", "into", "that", "this", "are", "was", "does", "test", "exp"}

SYNONYM_GROUPS = [
    {"-m", "s:m", "wlast", "line-final", "para-final", "ending", "margin"},
    {"margin", "slack", "right-margin", "crowding", "physical"},
    {"line0", "line-0", "p0", "@p0", "header", "opening", "l0"},
    {"p/f", "pf", "gallows", "strip", "peel", "collapse", "allomorph"},
    {"q20", "quire20", "recipes", "starred"},
    {"pure68", "pure-68", "roots68", "97", "atomic", "dag"},
    {"visual", "16d", "pigment", "dinov2", "plant", "herbal"},
    {"fch", "pch", "pa", "tsh", "ted", "to", "top6", "framing"},
    {"latin", "macer", "apicius", "celsus"},
]


def _tokenize_query(q: str) -> list[str]:
    raw = [t.strip().lower() for t in re.split(r"[\s,;]+", q) if t.strip()]
    expanded = []
    seen = set()
    for tok in raw:
        if len(tok) <= 1 and tok not in {"m", "g", "y", "a", "e", "p", "f"}:
            continue
        if tok in STOP_TOKENS:
            continue
        if tok not in seen:
            expanded.append(tok)
            seen.add(tok)
        for grp in SYNONYM_GROUPS:
            if tok in grp:
                for syn in grp:
                    if syn not in seen:
                        expanded.append(syn)
                        seen.add(syn)
    return expanded


def _score_text(tokens: list[str], text: str) -> tuple[int, list[str]]:
    low = text.lower()
    hits = []
    score = 0
    for tok in tokens:
        if len(tok) <= 3 and not tok.startswith("-"):
            matched = bool(re.search(rf"(?<![a-z0-9]){re.escape(tok)}(?![a-z0-9])", low))
        else:
            matched = tok in low
        if matched:
            hits.append(tok)
            score += 2 if len(tok) >= 4 or tok.startswith("-") or ":" in tok else 1
    return score, hits


def check_prior(query: str, title: str = "", wall: str = "", top_n: int = 12) -> dict:
    if not LEDGER_PATH.is_file():
        raise FileNotFoundError(f"Missing {LEDGER_PATH}; run src/build_master_ledger.py first.")
    ledger = json.loads(LEDGER_PATH.read_text(encoding="utf-8"))
    fdr = json.loads(FDR_PATH.read_text(encoding="utf-8"))
    tokens = _tokenize_query(query)

    # 1. Walls
    walls = []
    for w in ledger["unsolved_decipherment_walls"]:
        if wall and w["wall_id"].startswith(wall):
            walls.append(w)
        else:
            sc, _ = _score_text(tokens, f"{w['title_ja']} {w['summary_ja']} {' '.join(w['prior_exps'])}")
            if sc > 0:
                walls.append(w)

    # 2. Curated Falsified Hypotheses & Established Facts
    falsified_hits = []
    established_hits = []
    for c in ledger["curated_claims"]:
        blob = f"{' '.join(c['keywords'])} {' '.join(c['exps'])} {c['summary_ja']}"
        sc, hits = _score_text(tokens, blob)
        if sc > 0:
            item = {
                "id": c["id"],
                "theme": c["theme"],
                "exps": c["exps"],
                "score": sc,
                "matched_tokens": hits[:8],
                "summary_ja": c["summary_ja"],
            }
            if c["status"] == "FALSIFIED":
                falsified_hits.append(item)
            else:
                established_hits.append(item)
    falsified_hits.sort(key=lambda x: -x["score"])
    established_hits.sort(key=lambda x: -x["score"])

    # 3. Open Questions
    open_hits = []
    for q_item in ledger["open_questions"]:
        sc, hits = _score_text(tokens, f"{q_item['title_ja']} {q_item['why_new_ja']}")
        if sc > 0:
            open_hits.append({
                "id": q_item["id"],
                "score": sc,
                "title_ja": q_item["title_ja"],
                "why_new_ja": q_item["why_new_ja"],
            })
    open_hits.sort(key=lambda x: -x["score"])

    # 4. Individual Experiments (Exp1..Exp541)
    exp_hits = []
    for rec in ledger["experiments"]:
        blob = f"{rec['exp_id']} {rec['script']} {rec.get('title', '')} {rec['headline']}"
        sc, hits = _score_text(tokens, blob)
        if sc > 0:
            exp_hits.append({
                "exp_id": rec["exp_id"],
                "exp_num": rec["exp_num"],
                "figure": rec["figure"],
                "score": sc,
                "matched_tokens": hits[:6],
                "headline": rec["headline"],
                "script": rec["script"],
            })
    exp_hits.sort(key=lambda x: (-x["score"], -x["exp_num"]))

    # 5. FDR Null Controls & Positive Tests
    null_hits = []
    pos_hits = []
    for t in fdr["tests"]:
        sc, hits = _score_text(tokens, t["test_id"].replace("_", " "))
        if sc >= 2:
            row = {
                "test_id": t["test_id"],
                "raw_p": t["raw_p"],
                "bh_fdr_q": t["bh_fdr_q"],
                "score": sc,
            }
            if t["role"] == "null_result":
                null_hits.append(row)
            else:
                pos_hits.append(row)
    null_hits.sort(key=lambda x: -x["score"])
    pos_hits.sort(key=lambda x: -x["score"])

    return {
        "proposal_title": title or "(query)",
        "query": query,
        "expanded_tokens": tokens[:16],
        "target_walls": [{"wall_id": w["wall_id"], "title_ja": w["title_ja"]} for w in walls],
        "warnings_falsified_hypotheses": falsified_hits,
        "related_established_facts": established_hits,
        "matching_open_questions": open_hits,
        "top_matching_experiments": exp_hits[:top_n],
        "matching_null_controls": null_hits[:8],
        "matching_fdr_positive_tests": pos_hits[:8],
    }


def _format_human(res: dict) -> str:
    lines = [
        f"=== PRIOR-EXPERIMENT CHECK: {res['proposal_title']} ===",
        f"Query: {res['query']} | Expanded tokens ({len(res['expanded_tokens'])}): {', '.join(res['expanded_tokens'])}",
        "",
    ]
    if res["target_walls"]:
        lines.append("[TARGET DECIPHERMENT WALLS]")
        for w in res["target_walls"]:
            lines.append(f"  * {w['wall_id']}: {w['title_ja']}")
        lines.append("")
    if res["warnings_falsified_hypotheses"]:
        lines.append("[WARNING - ALREADY FALSIFIED / CAVEAT HYPOTHESES]")
        for f in res["warnings_falsified_hypotheses"]:
            lines.append(f"  ! [{f['id']}] ({', '.join(f['exps'])}) matched={f['matched_tokens']}")
            lines.append(f"    {f['summary_ja']}")
        lines.append("")
    if res["related_established_facts"]:
        lines.append("[ESTABLISHED FACTS TO ACCOUNT FOR]")
        for e in res["related_established_facts"]:
            lines.append(f"  + [{e['id']}] ({', '.join(e['exps'])}) matched={e['matched_tokens']}")
            lines.append(f"    {e['summary_ja']}")
        lines.append("")
    if res["matching_null_controls"]:
        lines.append("[PAST NULL-RESULT CONTROLS (DO NOT CONTRADICT OR REPEAT NAIVELY)]")
        for n in res["matching_null_controls"]:
            lines.append(f"  - NULL {n['test_id']} (p = {n['raw_p']})")
        lines.append("")
    if res["top_matching_experiments"]:
        lines.append(f"[TOP {len(res['top_matching_experiments'])} MATCHING EXPERIMENTS IN Exp1-Exp541]")
        for x in res["top_matching_experiments"]:
            fig = f" [{x['figure']}]" if x["figure"] else ""
            lines.append(f"  * {x['exp_id']}{fig} (score={x['score']}): {x['headline']}")
        lines.append("")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description="Pre-experiment check against all 541 prior MS 408 experiments.")
    parser.add_argument("--query", required=True, help="Keywords / hypothesis tokens to check against Exp1-Exp541")
    parser.add_argument("--title", default="", help="Optional proposed experiment title")
    parser.add_argument("--wall", default="", help="Optional Decipherment Wall ID prefix (W1, W2, W3, W4)")
    parser.add_argument("--top", type=int, default=10, help="Number of top experiments to display")
    parser.add_argument("--json", action="store_true", help="Output raw JSON")
    args = parser.parse_args()
    res = check_prior(query=args.query, title=args.title, wall=args.wall, top_n=args.top)
    if args.json:
        print(json.dumps(res, indent=2, ensure_ascii=False))
    else:
        print(_format_human(res))


if __name__ == "__main__":
    main()
