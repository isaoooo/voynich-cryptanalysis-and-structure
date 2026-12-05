#!/usr/bin/env python3
"""
Automated Pre-Experiment Prior-Check & Lineage Tracer CLI / Library (`Exp1`-`Exp541`).

Reads ONLY machine-readable JSON artifacts (never HTML):
  1. `results/master_ledger_exp1_541.json` (4 Unsolved Decipherment Walls, Curated
     Established Facts & Falsified Hypotheses, Open Questions, and all 541 experiments)
  2. `results/experiment_lineage_graph.json` (Directed Acyclic Lineage Graph:
     ancestors, descendants with refuted/null branch warnings, and sibling experiments)
  3. `results/fdr_and_integrity_audit.json` (881 primary statistical tests & null controls)

Usage:
  python3 src/check_prior_experiments.py --exp 541
  python3 src/check_prior_experiments.py --exp 480
  python3 src/check_prior_experiments.py --query "-m margin short continuing"
  python3 src/check_prior_experiments.py --title "Exp542" --wall W4 --query "p/f line 0 gallows strip"
"""
import argparse
import json
import re
from collections import deque
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LEDGER_PATH = ROOT / "results" / "master_ledger.json"
LINEAGE_PATH = ROOT / "results" / "experiment_lineage_graph.json"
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


def _load_graph() -> tuple[dict, dict[int, dict]]:
    if not LINEAGE_PATH.is_file():
        raise FileNotFoundError(f"Missing {LINEAGE_PATH}; run src/build_lineage_graph.py first.")
    graph = json.loads(LINEAGE_PATH.read_text(encoding="utf-8"))
    node_map = {n["exp_num"]: n for n in graph["nodes"]}
    return graph, node_map


def trace_lineage(exp_num: int, max_depth: int = 3) -> dict:
    """Trace ancestors, descendants (flagging refuted/null branches), and siblings in the DAG."""
    _, node_map = _load_graph()
    if exp_num not in node_map:
        raise KeyError(f"Experiment Exp{exp_num} not found in lineage graph.")
    root = node_map[exp_num]

    # 1. BFS Ancestors (parents & synthesis sources)
    ancestors = []
    visited_a = {exp_num}
    qa = deque([(exp_num, 0)])
    while qa:
        cur, depth = qa.popleft()
        if depth >= max_depth:
            continue
        for p in node_map[cur]["parents"]:
            pid = p["exp_num"]
            if pid not in visited_a:
                visited_a.add(pid)
                pn = node_map[pid]
                ancestors.append({
                    "exp_num": pid,
                    "exp_id": pn["id"],
                    "depth": depth + 1,
                    "relation_to_child": p["relation"],
                    "status": pn["status"],
                    "title": pn["title"],
                })
                qa.append((pid, depth + 1))
    ancestors.sort(key=lambda x: (x["depth"], x["exp_num"]))

    # 2. BFS Descendants + explicit refuted/null branch warnings
    descendants = []
    refuted_or_null_branches = []
    visited_d = {exp_num}
    qd = deque([(exp_num, 0)])
    while qd:
        cur, depth = qd.popleft()
        if depth >= max_depth:
            continue
        for c in node_map[cur]["children"]:
            cid = c["exp_num"]
            if cid not in visited_d:
                visited_d.add(cid)
                cn = node_map[cid]
                item = {
                    "exp_num": cid,
                    "exp_id": cn["id"],
                    "depth": depth + 1,
                    "relation_from_parent": c["relation"],
                    "status": cn["status"],
                    "status_reason": cn["status_reason"],
                    "title": cn["title"],
                }
                descendants.append(item)
                if cn["status"] in ("refuted", "null") or c["relation"] in ("refutes", "narrows"):
                    refuted_or_null_branches.append(item)
                qd.append((cid, depth + 1))
    descendants.sort(key=lambda x: (x["depth"], x["exp_num"]))
    refuted_or_null_branches.sort(key=lambda x: (x["depth"], x["exp_num"]))

    # 3. Siblings (other children sharing at least one direct parent)
    siblings = []
    seen_sib = {exp_num}
    for p in root["parents"]:
        pid = p["exp_num"]
        for c in node_map[pid]["children"]:
            sid = c["exp_num"]
            if sid not in seen_sib:
                seen_sib.add(sid)
                sn = node_map[sid]
                siblings.append({
                    "exp_num": sid,
                    "exp_id": sn["id"],
                    "shared_parent": f"Exp{pid}",
                    "relation_from_parent": c["relation"],
                    "status": sn["status"],
                    "title": sn["title"],
                })
    siblings.sort(key=lambda x: x["exp_num"])

    return {
        "exp_num": exp_num,
        "exp_id": root["id"],
        "status": root["status"],
        "status_reason": root["status_reason"],
        "primary_theme": root["primary_theme"],
        "title": root["title"],
        "ancestors": ancestors,
        "descendants": descendants,
        "refuted_or_null_descendant_warnings": refuted_or_null_branches,
        "siblings": siblings,
    }


def check_prior(query: str = "", exp_num: int | None = None, title: str = "", wall: str = "", top_n: int = 10) -> dict:
    if not LEDGER_PATH.is_file():
        raise FileNotFoundError(f"Missing {LEDGER_PATH}; run src/build_master_ledger.py first.")
    ledger = json.loads(LEDGER_PATH.read_text(encoding="utf-8"))
    fdr = json.loads(FDR_PATH.read_text(encoding="utf-8"))

    # If --exp is provided without --query, seed query from that experiment's title
    if exp_num is not None and not query.strip():
        _, node_map = _load_graph()
        if exp_num not in node_map:
            raise KeyError(f"Exp{exp_num} not found.")
        query = f"Exp{exp_num} {node_map[exp_num]['title']}"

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
        if sc > 0 or (exp_num is not None and rec["exp_num"] == exp_num):
            exp_hits.append({
                "exp_id": rec["exp_id"],
                "exp_num": rec["exp_num"],
                "status": rec["status"],
                "figure": rec["figure"],
                "score": sc + (100 if exp_num is not None and rec["exp_num"] == exp_num else 0),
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

    # 6. Lineage Tracing (for --exp if given, otherwise for top 3 matching experiments)
    lineage_targets = [exp_num] if exp_num is not None else [x["exp_num"] for x in exp_hits[:3]]
    lineage_traces = [trace_lineage(eid) for eid in lineage_targets]

    return {
        "proposal_title": title or (f"Exp{exp_num}" if exp_num is not None else "(query)"),
        "query": query,
        "exp_num": exp_num,
        "expanded_tokens": tokens[:16],
        "target_walls": [{"wall_id": w["wall_id"], "title_ja": w["title_ja"]} for w in walls],
        "warnings_falsified_hypotheses": falsified_hits,
        "related_established_facts": established_hits,
        "matching_open_questions": open_hits,
        "top_matching_experiments": exp_hits[:top_n],
        "lineage_traces": lineage_traces,
        "matching_null_controls": null_hits[:8],
        "matching_fdr_positive_tests": pos_hits[:8],
    }


def _format_human(res: dict) -> str:
    lines = [
        f"=== PRIOR-EXPERIMENT & LINEAGE CHECK: {res['proposal_title']} ===",
        f"Query: {res['query']} | Expanded tokens ({len(res['expanded_tokens'])}): {', '.join(res['expanded_tokens'])}",
        "",
    ]
    if res["lineage_traces"]:
        lines.append("[LINEAGE DAG TRACES (ANCESTORS / DESCENDANT WARNINGS / SIBLINGS)]")
        for tr in res["lineage_traces"]:
            lines.append(f"  >> {tr['exp_id']} [{tr['status'].upper()}]: {tr['title']}")
            if tr["ancestors"]:
                anc_str = ", ".join(f"{a['exp_id']}[{a['status']}/{a['relation_to_child']}]" for a in tr["ancestors"][:8])
                lines.append(f"     Ancestors (親・統合元): {anc_str}")
            else:
                lines.append("     Ancestors (親・統合元): none (root)")
            if tr["refuted_or_null_descendant_warnings"]:
                lines.append("     !! WARNING — Refuted / Narrowed / Null Descendant Branches:")
                for w in tr["refuted_or_null_descendant_warnings"][:6]:
                    lines.append(f"        ! {w['exp_id']} [{w['status'].upper()} via {w['relation_from_parent']}]: {w['status_reason']}")
            elif tr["descendants"]:
                desc_str = ", ".join(f"{d['exp_id']}[{d['status']}/{d['relation_from_parent']}]" for d in tr["descendants"][:6])
                lines.append(f"     Descendants (子孫): {desc_str}")
            if tr["siblings"]:
                sib_str = ", ".join(f"{s['exp_id']}[{s['status']} via {s['shared_parent']}]" for s in tr["siblings"][:8])
                lines.append(f"     Siblings (兄弟実験): {sib_str}")
        lines.append("")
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
        n_idx = json.loads(LEDGER_PATH.read_text(encoding="utf-8")).get("n_experiments_indexed", 544)
        lines.append(f"[TOP {len(res['top_matching_experiments'])} MATCHING EXPERIMENTS IN Exp1-Exp{n_idx}]")
        for x in res["top_matching_experiments"]:
            fig = f" [{x['figure']}]" if x["figure"] else ""
            lines.append(f"  * {x['exp_id']}{fig} [{x['status']}] (score={x['score']}): {x['headline']}")
        lines.append("")
    return "\n".join(lines)


def main():
    import sys
    # Allow `--query "-m"` without argparse mistaking `-m` for a CLI flag
    argv = list(sys.argv[1:])
    fixed_argv = []
    i = 0
    while i < len(argv):
        if argv[i] == "--query" and i + 1 < len(argv):
            fixed_argv.append(f"--query={argv[i + 1]}")
            i += 2
        else:
            fixed_argv.append(argv[i])
            i += 1
    parser = argparse.ArgumentParser(description="Pre-experiment & DAG lineage check against Exp1-Exp541.")
    parser.add_argument("--exp", type=int, default=None, help="Specific experiment number to trace (e.g. 541)")
    parser.add_argument("--query", default="", help="Keywords / hypothesis tokens to check against Exp1-Exp541")
    parser.add_argument("--title", default="", help="Optional proposed experiment title")
    parser.add_argument("--wall", default="", help="Optional Decipherment Wall ID prefix (W1, W2, W3, W4)")
    parser.add_argument("--top", type=int, default=8, help="Number of top experiments to display")
    parser.add_argument("--json", action="store_true", help="Output raw JSON")
    args = parser.parse_args(fixed_argv)
    if args.exp is None and not args.query.strip():
        parser.error("Provide at least one of --exp or --query.")
    res = check_prior(query=args.query, exp_num=args.exp, title=args.title, wall=args.wall, top_n=args.top)
    if args.json:
        print(json.dumps(res, indent=2, ensure_ascii=False))
    else:
        print(_format_human(res))


if __name__ == "__main__":
    main()
