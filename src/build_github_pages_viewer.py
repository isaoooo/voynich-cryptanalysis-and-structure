#!/usr/bin/env python3
"""
Builds `docs/index.html` — a single-file, zero-dependency GitHub Pages interactive viewer
for the Voynich MS 408 Reproducibility Suite (v12.1.0):
  1. 569-Stem 6-State Hypothesis Ledger Explorer (searchable, filterable)
  2. Exp99 31-Item Human Rule Card Live Word Scorer
  3. Exp100 Calibrated 3-Folio Structural Reader (f2r, f72v3, f103r)
"""
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def build_viewer() -> Path:
    ledger = []
    with (ROOT / "data/ms408_stem_hypothesis_ledger.csv").open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            ledger.append({
                "s": row["stem"],
                "n": int(row["count"]),
                "t": row["stability_tier"],
                "r": row["role_5class"],
                "h": row["candidate_hypothesis"],
                "sc": float(row["epistemic_score_100"]),
                "st": row["verification_status_6state"],
                "p": row["blind_prediction"],
            })

    r100 = json.loads((ROOT / "results/exp100_exemplar_folio_structural_reading.json").read_text(encoding="utf-8"))
    folios = {}
    for fid, fobj in r100["100B_out_of_quire_exemplar_folio_structural_readings"].items():
        folios[fid] = {
            "meta": f"Quire {fobj['heldout_quire']} · Section {fobj['section']} · Currier {fobj['currier_dialect']} · Scribe {fobj['scribe_hand']} · Ledger Coverage {fobj['pct_tokens_in_569stem_ledger']:.1f}% · Mean Posterior {fobj['mean_role_posterior_confidence']:.2f}",
            "lines": fobj["sample_parsed_lines"][:10],
        }

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>Voynich MS 408 — Interactive Structural Explorer (v12.1.0)</title>
<style>
:root{{--bg:#0f172a;--card:#1e293b;--bd:#334155;--tx:#f1f5f9;--mut:#94a3b8;--acc:#38bdf8;--ok:#34d399;--warn:#fbbf24;--err:#f87171}}
*{{box-sizing:border-box}} body{{margin:0;font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif;background:var(--bg);color:var(--tx);line-height:1.55}}
.wrap{{max-width:1120px;margin:0 auto;padding:24px 18px 60px}}
h1{{margin:0 0 6px;font-size:1.65rem;letter-spacing:-.02em}} .sub{{color:var(--mut);font-size:.92rem;margin:0 0 18px}}
.banner{{background:#172554;border:1px solid #1d4ed8;border-radius:10px;padding:12px 16px;font-size:.88rem;margin-bottom:20px}}
.tabs{{display:flex;gap:8px;flex-wrap:wrap;margin-bottom:18px}}
.tab{{background:var(--card);border:1px solid var(--bd);color:var(--tx);padding:9px 16px;border-radius:8px;cursor:pointer;font-weight:600;font-size:.9rem}}
.tab.active{{background:var(--acc);color:#0f172a;border-color:var(--acc)}}
.panel{{display:none;background:var(--card);border:1px solid var(--bd);border-radius:12px;padding:18px}}
.panel.active{{display:block}}
.controls{{display:flex;gap:10px;flex-wrap:wrap;margin-bottom:14px}}
input,select{{background:#0f172a;color:var(--tx);border:1px solid var(--bd);border-radius:8px;padding:8px 12px;font-size:.9rem}}
table{{width:100%;border-collapse:collapse;font-size:.85rem}}
th,td{{padding:8px 10px;border-bottom:1px solid var(--bd);text-align:left}}
th{{color:var(--mut);font-weight:600;position:sticky;top:0;background:var(--card)}}
.badge{{display:inline-block;padding:2px 7px;border-radius:999px;font-size:.74rem;font-weight:700}}
.REPLICATED{{background:#065f46;color:#a7f3d0}} .SUPPORTED{{background:#1e3a8a;color:#bfdbfe}}
.CANDIDATE{{background:#78350f;color:#fde68a}} .REJECTED,.CONTRADICTED{{background:#7f1d1d;color:#fecaca}}
.UNTESTED{{background:#334155;color:#cbd5e1}}
.tok{{display:inline-block;padding:3px 7px;margin:2px;border-radius:6px;font-family:ui-monospace,monospace;font-size:.82rem}}
.OPENER{{background:#1e3a8a;color:#dbeafe}} .HEAD_SUBST{{background:#065f46;color:#d1fae5}}
.PREP_OPER{{background:#4c1d95;color:#ede9fe}} .QUAL_ATTR{{background:#78350f;color:#fef3c7}}
.CLOSER_TERM{{background:#7f1d1d;color:#fee2e2}} .pipe{{color:var(--warn);font-weight:700;margin:0 6px}}
.scorebox{{background:#0f172a;border:1px solid var(--bd);border-radius:10px;padding:16px;margin-top:14px}}
a{{color:var(--acc);text-decoration:none}} a:hover{{text-decoration:underline}}
</style>
</head>
<body>
<div class="wrap">
  <h1>Voynich Manuscript (MS 408) — Interactive Structural Explorer</h1>
  <p class="sub">v13.0.0 (100-Figure Milestone) · 344 Reproducible Experiments · 100 Vector Figures · Zenodo DOI <a href="https://doi.org/10.5281/zenodo.24582518">10.5281/zenodo.24582518</a> · <a href="https://github.com/isaoooo/voynich-cryptanalysis-and-structure">GitHub Repository</a></p>
  <div class="banner"><strong>Epistemic Boundary:</strong> This interactive archive presents reproducible structural, codicological, neural-causal, and visual-glyph findings on Yale Beinecke MS 408. <strong>Zero historical plaintext words are claimed</strong>; all ledger confidence scores are hard-capped at <code>85/100</code> absent external bilingual cribs.</div>

  <div class="tabs">
    <button class="tab active" onclick="showTab('ledger',this)">1. 569-Stem 6-State Ledger</button>
    <button class="tab" onclick="showTab('scorer',this)">2. Exp99 Live Rule-Card Scorer</button>
    <button class="tab" onclick="showTab('folios',this)">3. Exp100 Calibrated 3-Folio Reader</button>
  </div>

  <div id="ledger" class="panel active">
    <div class="controls">
      <input id="q" placeholder="Search stem (e.g. aiin, ary, chedy)..." oninput="renderLedger()" style="flex:1;min-width:200px"/>
      <select id="fStatus" onchange="renderLedger()">
        <option value="">All 6 States</option>
        <option>REPLICATED</option><option>SUPPORTED</option><option>CANDIDATE</option>
        <option>CONTRADICTED</option><option>REJECTED</option><option>UNTESTED</option>
      </select>
      <select id="fRole" onchange="renderLedger()">
        <option value="">All 5 Roles</option>
        <option>R0_OPENER</option><option>R1_EARLY</option><option>R2_MEDIAL</option>
        <option>R3_LATE</option><option>R4_CLOSER</option>
      </select>
    </div>
    <div id="lCount" style="color:var(--mut);font-size:.84rem;margin-bottom:8px"></div>
    <div style="max-height:520px;overflow:auto">
      <table><thead><tr><th>Stem</th><th>Count</th><th>Role</th><th>State</th><th>Score</th><th>Structural Hypothesis &amp; Blind Prediction</th></tr></thead>
      <tbody id="lBody"></tbody></table>
    </div>
  </div>

  <div id="scorer" class="panel">
    <p style="margin-top:0;color:var(--mut)">Type any EVA Voynich token (e.g. <code>qokeedy</code>, <code>daiin</code>, <code>ary</code>, <code>otam</code>, <code>pchedy</code>, <code>shedy</code>) to score it live using the <strong>Exp80B / Exp99 8-Rule Integer Morphological Checklist</strong> (trained strictly on Odd Quires):</p>
    <input id="wIn" value="otam" oninput="scoreWord()" style="width:100%;max-width:340px;font-family:ui-monospace,monospace;font-size:1.05rem"/>
    <div id="wOut" class="scorebox"></div>
  </div>

  <div id="folios" class="panel">
    <div class="controls">
      <select id="fPick" onchange="renderFolio()">
        <option value="f2r">f2r (Herbal A · Scribe 1 · Held-Out Quire A)</option>
        <option value="f72v3">f72v3 (Zodiac Leo · Scribe 4 · Held-Out Quire K)</option>
        <option value="f103r">f103r (Starred Recipes · Scribe 3 · Held-Out Quire T)</option>
      </select>
    </div>
    <div id="fMeta" style="color:var(--mut);font-size:.86rem;margin-bottom:12px"></div>
    <div id="fLines"></div>
  </div>
</div>
<script>
const LEDGER = {json.dumps(ledger, separators=(",", ":"))};
const FOLIOS = {json.dumps(folios, separators=(",", ":"))};
function showTab(id, btn){{
  document.querySelectorAll('.panel').forEach(p=>p.classList.remove('active'));
  document.querySelectorAll('.tab').forEach(t=>t.classList.remove('active'));
  document.getElementById(id).classList.add('active'); btn.classList.add('active');
}}
function renderLedger(){{
  const q=document.getElementById('q').value.trim().toLowerCase();
  const st=document.getElementById('fStatus').value, rl=document.getElementById('fRole').value;
  const rows=LEDGER.filter(x=>(!q||x.s.includes(q)||x.h.toLowerCase().includes(q))&&(!st||x.st===st)&&(!rl||x.r===rl));
  document.getElementById('lCount').textContent=`Showing ${{rows.length}} of ${{LEDGER.length}} stems (hard epistemic cap: 85/100)`;
  document.getElementById('lBody').innerHTML=rows.slice(0,250).map(x=>`<tr><td><code>${{x.s}}</code></td><td>${{x.n}}</td><td>${{x.r}}</td><td><span class="badge ${{x.st}}">${{x.st}}</span></td><td>${{x.sc}}</td><td>${{x.h}}<br/><span style="color:var(--mut);font-size:.78rem">${{x.p}}</span></td></tr>`).join('');
}}
function scoreWord(){{
  const w=document.getElementById('wIn').value.trim().toLowerCase();
  if(!w){{document.getElementById('wOut').innerHTML='Enter an EVA word.';return;}}
  let sc=0, hits=[];
  if(w.endsWith('m')||w.endsWith('g')){{sc+=2;hits.push('ends -m/-g (+2: strong line-final closer)');}}
  if(w.includes('ly')){{sc+=3;hits.push('contains -ly (+3: late nominal / ring)');}}
  if(w.includes('ry')){{sc+=3;hits.push('contains -ry (+3: terminator / closer)');}}
  if(w.includes('ld')){{sc+=2;hits.push('contains -ld (+2: late nominal)');}}
  if(w.endsWith('ydy')){{sc+=2;hits.push('ends -ydy (+2: late-medial)');}}
  if(w.includes('sh')){{sc-=1;hits.push('contains sh- (-1: early opener/body)');}}
  if(/^[ptkf]/.test(w)){{sc-=1;hits.push('initial gallows p/t/k/f (-1: line/para opener)');}}
  if(w.startsWith('yc')){{sc-=2;hits.push('starts yc- (-2: early opener)');}}
  const slot = sc>=3 ? 'R4_CLOSER / Line-Final (rel_pos ~ 0.75-0.95)' : sc>=1 ? 'R3_LATE_NOMINAL (rel_pos ~ 0.58-0.75)' : sc===0 ? 'R2_MEDIAL (rel_pos ~ 0.45-0.58)' : 'R0/R1_EARLY_OPENER (rel_pos ~ 0.15-0.42)';
  document.getElementById('wOut').innerHTML=`<div style="font-size:1.1rem"><strong><code>${{w}}</code></strong> → 8-Rule Score: <strong>${{sc>=0?'+':''}}${{sc}}</strong></div><div style="color:var(--acc);margin:6px 0">Predicted Functional Slot: <strong>${{slot}}</strong></div><ul style="margin:6px 0 0 18px;color:var(--mut)">${{hits.length?hits.map(h=>`<li>${{h}}</li>`).join(''):'<li>No extreme boundary cues triggered → defaults to medial body slot.</li>'}}</ul>`;
}}
function renderFolio(){{
  const f=FOLIOS[document.getElementById('fPick').value];
  document.getElementById('fMeta').textContent=f.meta+' · Plaintext words claimed: 0';
  document.getElementById('fLines').innerHTML=f.lines.map(ln=>{{
    const parts=ln.structural_gloss.split(' ').map(tok=>{{
      if(tok==='|') return '<span class="pipe">|</span>';
      const m=tok.match(/^(.+?)\\[([A-Z_]+):([0-9.]+)\\]$/);
      if(!m) return `<span class="tok">${{tok}}</span>`;
      return `<span class="tok ${{m[2]}}" title="Posterior ${{m[3]}}">${{m[1]}} <small style="opacity:.75">${{m[2].split('_')[0]}}:${{m[3]}}</small></span>`;
    }}).join('');
    return `<div style="margin-bottom:10px;padding:8px;background:#0f172a;border-radius:8px"><span style="color:var(--mut);font-size:.78rem;margin-right:8px">${{ln.locus}}</span>${{parts}}</div>`;
  }}).join('');
}}
renderLedger(); scoreWord(); renderFolio();
</script>
</body>
</html>
"""
    out_path = ROOT / "docs/index.html"
    out_path.write_text(html, encoding="utf-8")
    print(f"Built {out_path.relative_to(ROOT)} ({len(html):,} bytes)")
    return out_path


if __name__ == "__main__":
    build_viewer()
