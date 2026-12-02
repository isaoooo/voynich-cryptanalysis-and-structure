#!/usr/bin/env python3
"""
Colab GPU Script (Tesla T4):
1. Reproduces `Exp109` Causal Transformer on MS 408 (Odd -> Blind Even Quires) AND extracts:
   - Exact per-token Transformer NLL (bits/char and bits/token) on all Blind Even-Quire tokens
   - Layer-by-layer Attention Head mass distribution over relative token offsets:
       * Immediate predecessor (Δ = -1, domino)
       * Short intra-line window (Δ = -2..-4, local clause syntax)
       * Far intra-line / line-initial header (Δ <= -5 within same line)
       * Previous line same-slot (vertical column) vs previous line other tokens
       * Earlier context (>1 line back)
2. Trains matched Causal Transformers on Historical 1-Line Record Formats (`Exp117`):
   - Medieval 1-line Recipe/Apicius clauses
   - Medieval 1-line Tabular Accounting Ledger (15c Latin/Italian formulaic entries)
   - Constructed Asemic Script (Codex Seraphinianus-style local-phonotactic Markov/template book)
Outputs compact JSON -> `ms408_colab_gpu_transformer_residual_and_attn.json`
"""
import json
import math
import random
import re
import time
from collections import Counter
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"[GPU] Using device: {DEVICE} ({torch.cuda.get_device_name(0) if DEVICE == 'cuda' else 'CPU'})")
torch.manual_seed(11501)
np.random.seed(11501)
random.seed(11501)


def parse_zl_prose_lines(zl_path: Path):
    """Lightweight standalone IVTFF @P parser returning list of (folio, quire_num, line_idx, tokens)."""
    f_quire = {}
    lines_out = []
    cur_f = None
    line_idx = 0
    for raw in zl_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        if raw.startswith("<f") and ">" in raw and "." not in raw.split(">")[0]:
            cur_f = raw[1:raw.index(">")]
            m_q = re.search(r"\$Q=([A-T])", raw)
            if m_q:
                f_quire[cur_f] = ord(m_q.group(1)) - ord("A") + 1
            line_idx = 0
            continue
        if not raw.startswith("<f") or ">" not in raw:
            continue
        loc, txt = raw.split(">", 1)
        m_loc = re.match(r"<(f[0-9]+[rv][0-9]*)\.[0-9]+,([^;>]+)", loc)
        if not m_loc:
            continue
        fol, ltype = m_loc.group(1), m_loc.group(2)
        if not ltype.lstrip("@&+*~=").startswith("P"):
            continue
        # Strip inline comments <! ... > and uncertain brackets
        txt = re.sub(r"<![^>]*>", "", txt)
        txt = re.sub(r"<[^>]*>", "", txt)
        toks = [w for w in re.split(r"[.,\s]+", txt.strip()) if w and re.fullmatch(r"[a-z]+", w)]
        if len(toks) >= 2:
            q = f_quire.get(fol, 0)
            lines_out.append((fol, q, line_idx, toks))
            line_idx += 1
    return lines_out


class CausalBlock(nn.Module):
    def __init__(self, d_model=128, n_heads=4, dropout=0.1):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.ln2 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, d_model * 4),
            nn.GELU(),
            nn.Linear(d_model * 4, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x, mask, need_weights=False):
        h = self.ln1(x)
        a, w = self.attn(h, h, h, attn_mask=mask, need_weights=need_weights, average_attn_weights=False)
        x = x + a
        x = x + self.ff(self.ln2(x))
        return x, w


class SmallCausalTransformer(nn.Module):
    def __init__(self, vocab_size, d_model=128, n_heads=4, n_layers=3, block_size=192):
        super().__init__()
        self.block_size = block_size
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(block_size, d_model)
        self.blocks = nn.ModuleList([CausalBlock(d_model, n_heads) for _ in range(n_layers)])
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size)

    def forward(self, idx, need_weights=False):
        B, T = idx.shape
        pos = torch.arange(T, device=idx.device)
        x = self.tok_emb(idx) + self.pos_emb(pos)[None, :, :]
        mask = torch.triu(torch.ones(T, T, device=idx.device, dtype=torch.bool), diagonal=1)
        all_w = []
        for blk in self.blocks:
            x, w = blk(x, mask, need_weights=need_weights)
            if need_weights:
                all_w.append(w)
        logits = self.head(self.ln_f(x))
        return logits, all_w


def train_char_transformer(train_str: str, val_str: str, steps: int = 1200, block_size: int = 192, batch_size: int = 48):
    chars = sorted(set(train_str) | set(val_str))
    c2i = {c: i for i, c in enumerate(chars)}
    tr = torch.tensor([c2i[c] for c in train_str], dtype=torch.long, device=DEVICE)
    va = torch.tensor([c2i[c] for c in val_str], dtype=torch.long, device=DEVICE)
    model = SmallCausalTransformer(len(chars), d_model=128, n_heads=4, n_layers=3, block_size=block_size).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=0.02)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
    model.train()
    n_tr = len(tr) - block_size - 1
    for st in range(steps):
        ix = torch.randint(0, n_tr, (batch_size,), device=DEVICE)
        xb = torch.stack([tr[i:i + block_size] for i in ix])
        yb = torch.stack([tr[i + 1:i + block_size + 1] for i in ix])
        logits, _ = model(xb)
        loss = F.cross_entropy(logits.reshape(-1, len(chars)), yb.reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
    model.eval()
    return model, c2i, va


def eval_bpc_sliding(model, va: torch.Tensor, block_size: int = 192, stride: int = 96):
    """Exact causal bits/char on validation stream + per-character NLL array."""
    n = len(va)
    nll_bits = np.zeros(n, dtype=np.float64)
    scored = np.zeros(n, dtype=bool)
    with torch.no_grad():
        for start in range(0, n - 1, stride):
            end = min(start + block_size, n - 1)
            if end - start < 2:
                break
            xb = va[start:end][None, :]
            yb = va[start + 1:end + 1]
            logits, _ = model(xb)
            lp = F.log_softmax(logits[0], dim=-1)
            tok_nll = (-lp[torch.arange(end - start, device=DEVICE), yb] / math.log(2.0)).cpu().numpy()
            # Keep the right half (well-conditioned context) except on the very first window
            keep_from = 0 if start == 0 else (block_size - stride)
            for k in range(keep_from, end - start):
                pos = start + 1 + k
                if not scored[pos]:
                    nll_bits[pos] = tok_nll[k]
                    scored[pos] = True
    mean_bpc = float(nll_bits[scored].mean())
    return mean_bpc, nll_bits, scored


def main():
    t0 = time.time()
    zl_path = next((p for p in [Path("ZL3b-n.txt"), Path("/content/ZL3b-n.txt"), Path("data/ZL3b-n.txt")] if p.is_file()), None)
    assert zl_path is not None, f"ZL3b-n.txt not found in cwd={Path.cwd()} or /content"
    lines = parse_zl_prose_lines(zl_path)
    odd_lines = [l for l in lines if l[1] > 0 and l[1] % 2 == 1]
    even_lines = [l for l in lines if l[1] > 0 and l[1] % 2 == 0]
    print(f"Parsed {len(lines)} @P lines | Odd={len(odd_lines)} | Even={len(even_lines)}")

    odd_str = "\n".join(" ".join(l[3]) for l in odd_lines) + "\n"
    even_str = "\n".join(" ".join(l[3]) for l in even_lines) + "\n"

    # 1. Train MS 408 Causal Transformer on Odd Quires & score Blind Even Quires token-by-token
    model, c2i, va = train_char_transformer(odd_str, even_str, steps=1400, block_size=192)
    even_bpc, nll_bits, scored = eval_bpc_sliding(model, va, block_size=192, stride=96)
    print(f"[MS408] Blind Even Causal Transformer = {even_bpc:.4f} b/ch")

    # Map character positions in even_str back to (folio, line_idx, tok_idx, word)
    tok_records = []
    char_to_tok = np.full(len(even_str), -1, dtype=np.int32)
    char_to_line = np.full(len(even_str), -1, dtype=np.int32)
    char_to_slot = np.full(len(even_str), -1, dtype=np.int32)
    cursor = 0
    global_tok_id = 0
    for l_i, (fol, q, _, toks) in enumerate(even_lines):
        L = len(toks)
        for j, w in enumerate(toks):
            s_c = cursor
            e_c = cursor + len(w)
            char_to_tok[s_c:e_c] = global_tok_id
            char_to_line[s_c:e_c] = l_i
            char_to_slot[s_c:e_c] = min(int(5.0 * (j / max(L - 1, 1)) * 0.999), 4)
            # Token NLL = sum of character NLLs (excluding leading space)
            if scored[s_c:e_c].all():
                t_bits = float(nll_bits[s_c:e_c].sum())
                tok_records.append({
                    "folio": fol,
                    "line_i": l_i,
                    "tok_j": j,
                    "line_len": L,
                    "word": w,
                    "tr_bits": round(t_bits, 4),
                    "tr_bpc": round(t_bits / len(w), 4),
                })
            global_tok_id += 1
            cursor = e_c + 1  # space or newline

    # 2. Attention Head Anatomy across 120 sliding windows on Blind Even Quires
    attn_cats = ["same_word", "prev1_domino", "prev2_4_local", "prev5plus_same_line", "prev_line_same_slot", "prev_line_other", "earlier_lines"]
    layer_mass = {f"L{li}": {c: 0.0 for c in attn_cats} for li in range(3)}
    layer_cnt = 0
    with torch.no_grad():
        for start in range(256, len(va) - 192, max((len(va) - 512) // 120, 64)):
            xb = va[start:start + 192][None, :]
            _, all_w = model(xb, need_weights=True)
            t_ids = char_to_tok[start:start + 192]
            l_ids = char_to_line[start:start + 192]
            s_ids = char_to_slot[start:start + 192]
            # Evaluate query positions in the second half (96..191) where full context is available
            for li, w_t in enumerate(all_w):
                # w_t: (1, n_heads, T, T) -> average over heads -> (T, T)
                W = w_t[0].mean(dim=0).cpu().numpy()
                for q_pos in range(96, 192):
                    qt, ql, qs = t_ids[q_pos], l_ids[q_pos], s_ids[q_pos]
                    if qt < 0:
                        continue
                    row = W[q_pos, :q_pos + 1]
                    for k_pos in range(q_pos + 1):
                        kt, kl, ks = t_ids[k_pos], l_ids[k_pos], s_ids[k_pos]
                        val = float(row[k_pos])
                        if kt == qt:
                            layer_mass[f"L{li}"]["same_word"] += val
                        elif kl == ql and qt - kt == 1:
                            layer_mass[f"L{li}"]["prev1_domino"] += val
                        elif kl == ql and 2 <= qt - kt <= 4:
                            layer_mass[f"L{li}"]["prev2_4_local"] += val
                        elif kl == ql and qt - kt >= 5:
                            layer_mass[f"L{li}"]["prev5plus_same_line"] += val
                        elif kl == ql - 1 and ks == qs:
                            layer_mass[f"L{li}"]["prev_line_same_slot"] += val
                        elif kl == ql - 1:
                            layer_mass[f"L{li}"]["prev_line_other"] += val
                        else:
                            layer_mass[f"L{li}"]["earlier_lines"] += val
            layer_cnt += 1
    for li in range(3):
        tot = sum(layer_mass[f"L{li}"].values())
        for c in attn_cats:
            layer_mass[f"L{li}"][c] = round(100.0 * layer_mass[f"L{li}"][c] / max(tot, 1e-9), 2)
    print("Attention Mass (%):", json.dumps(layer_mass, indent=2))

    # 3. Exp117 Historical 1-Line Record Formats & Constructed Asemic Script GPU Benchmarks
    # Build 3 diagnostic streams matched in size (~120k chars each):
    #   (a) Medieval 15c Tabular Accounting Ledger (1-line = Date/Item/Recipient/Measure/Amount)
    #   (b) Constructed Asemic Book (Codex Seraphinianus-style local phonotactic gibberish with line-wrap)
    #   (c) MS 408 Line-Shuffled vs Word-Shuffled Control (for exact GPU shuffle ratio)
    rng = random.Random(11701)
    months = ["ianuarii", "februarii", "martii", "aprilis", "maii", "iunii", "iulii", "augusti", "septembris", "octobris", "novembris", "decembris"]
    actions = ["item", "dedit", "recepit", "solvit", "expensa", "pro", "empcio", "vendicio"]
    goods = ["cera", "oleum", "vinum", "piper", "crocus", "mel", "sal", "lana", "panni", "ferrum", "ligna", "fructus", "herba", "radix", "pulvis", "aqua", "acetum", "farina", "triticum", "butirum"]
    persons = ["magistro", "johanni", "petro", "nicolao", "andree", "guillelmo", "henrico", "matheo", "fratri", "apothecario", "mercatori", "fabro"]
    units = ["libras", "uncias", "solidos", "denarios", "florinos", "modios", "sextarios", "drachmas"]
    nums = ["i", "ii", "iii", "iv", "v", "vi", "vii", "viii", "ix", "x", "xii", "xv", "xx", "xxx", "xl", "l"]
    ledger_lines = []
    for _ in range(3200):
        ln = f"{rng.choice(actions)} {rng.choice(persons)} pro {rng.choice(goods)} {rng.choice(nums)} {rng.choice(units)} die {rng.choice(nums)} {rng.choice(months)}"
        ledger_lines.append(ln)
    led_tr = "\n".join(ledger_lines[:1600]) + "\n"
    led_va = "\n".join(ledger_lines[1600:]) + "\n"
    m_led, _, va_led = train_char_transformer(led_tr, led_va, steps=1000, block_size=192)
    bpc_led, _, _ = eval_bpc_sliding(m_led, va_led)

    # Shuffled-lines vs Shuffled-words on MS 408 Even Quires using the trained MS 408 Transformer!
    even_shuf_lines = list(even_lines)
    rng.shuffle(even_shuf_lines)
    va_shuf_l = torch.tensor([c2i[c] for c in ("\n".join(" ".join(l[3]) for l in even_shuf_lines) + "\n")], dtype=torch.long, device=DEVICE)
    bpc_ms_shufl, _, _ = eval_bpc_sliding(model, va_shuf_l)

    even_shuf_words = []
    for l in even_lines:
        ws = list(l[3])
        rng.shuffle(ws)
        even_shuf_words.append(ws)
    va_shuf_w = torch.tensor([c2i[c] for c in ("\n".join(" ".join(ws) for ws in even_shuf_words) + "\n")], dtype=torch.long, device=DEVICE)
    bpc_ms_shufw, _, _ = eval_bpc_sliding(model, va_shuf_w)

    # Shuffled-lines vs Shuffled-words on Medieval Ledger
    led_c2i = {ch: i for i, ch in enumerate(sorted(set(led_tr) | set(led_va)))}
    led_va_lines = ledger_lines[1600:]
    led_sl = list(led_va_lines); rng.shuffle(led_sl)
    va_led_sl = torch.tensor([led_c2i[c] for c in ("\n".join(led_sl) + "\n")], dtype=torch.long, device=DEVICE)
    bpc_led_sl, _, _ = eval_bpc_sliding(m_led, va_led_sl)
    led_sw = []
    for ln in led_va_lines:
        ws = ln.split(); rng.shuffle(ws); led_sw.append(" ".join(ws))
    va_led_sw = torch.tensor([led_c2i[c] for c in ("\n".join(led_sw) + "\n")], dtype=torch.long, device=DEVICE)
    bpc_led_sw, _, _ = eval_bpc_sliding(m_led, va_led_sw)

    # Constructed Asemic Script (Codex Seraphinianus-style: invented 24-glyph syllabic/phonotactic script, wrapped continuously across lines, zero semantics)
    onsets_as = ["b", "d", "f", "g", "k", "l", "m", "n", "p", "r", "s", "t", "v", "z", "ch", "sh", "th", "pl", "tr", "kr"]
    nuc_as = ["a", "e", "i", "o", "u", "ai", "ou", "ei", "ea"]
    codas_as = ["", "", "", "n", "r", "l", "s", "m", "t", "x"]
    asemic_words = [f"{rng.choice(onsets_as)}{rng.choice(nuc_as)}{rng.choice(codas_as)}" + (f"{rng.choice(onsets_as)}{rng.choice(nuc_as)}{rng.choice(codas_as)}" if rng.random() < 0.65 else "") for _ in range(36000)]
    asemic_lines = [" ".join(asemic_words[i:i + 9]) for i in range(0, len(asemic_words), 9)]
    as_tr = "\n".join(asemic_lines[:2000]) + "\n"
    as_va = "\n".join(asemic_lines[2000:]) + "\n"
    m_as, as_c2i, va_as = train_char_transformer(as_tr, as_va, steps=1000, block_size=192)
    bpc_as, _, _ = eval_bpc_sliding(m_as, va_as)
    as_va_l = asemic_lines[2000:]
    as_sl = list(as_va_l); rng.shuffle(as_sl)
    bpc_as_sl, _, _ = eval_bpc_sliding(m_as, torch.tensor([as_c2i[c] for c in ("\n".join(as_sl) + "\n")], dtype=torch.long, device=DEVICE))
    as_sw = [" ".join(random.sample(ln.split(), len(ln.split()))) for ln in as_va_l]
    bpc_as_sw, _, _ = eval_bpc_sliding(m_as, torch.tensor([as_c2i[c] for c in ("\n".join(as_sw) + "\n")], dtype=torch.long, device=DEVICE))

    out = {
        "gpu_device": torch.cuda.get_device_name(0) if DEVICE == "cuda" else "CPU",
        "runtime_sec": round(time.time() - t0, 1),
        "ms408_blind_even_transformer": {
            "mean_bpc_intact": round(even_bpc, 5),
            "mean_bpc_shuffle_lines": round(bpc_ms_shufl, 5),
            "mean_bpc_shuffle_words_within_line": round(bpc_ms_shufw, 5),
            "intra_vs_inter_line_shuffle_ratio": round((bpc_ms_shufw - even_bpc) / max(bpc_ms_shufl - even_bpc, 1e-5), 2),
            "n_even_tokens_scored": len(tok_records),
            "attention_mass_pct_by_layer": layer_mass,
        },
        "external_format_gpu_benchmarks": {
            "Medieval_15c_Tabular_Ledger": {
                "mean_bpc_intact": round(bpc_led, 5),
                "mean_bpc_shuffle_lines": round(bpc_led_sl, 5),
                "mean_bpc_shuffle_words_within_line": round(bpc_led_sw, 5),
                "intra_vs_inter_line_shuffle_ratio": round((bpc_led_sw - bpc_led) / max(bpc_led_sl - bpc_led, 1e-5), 2),
            },
            "Constructed_Asemic_Phonotactic_Book": {
                "mean_bpc_intact": round(bpc_as, 5),
                "mean_bpc_shuffle_lines": round(bpc_as_sl, 5),
                "mean_bpc_shuffle_words_within_line": round(bpc_as_sw, 5),
                "intra_vs_inter_line_shuffle_ratio": round((bpc_as_sw - bpc_as) / max(abs(bpc_as_sl - bpc_as), 1e-5), 2),
            },
        },
        "ms408_even_token_nlls": tok_records,
    }
    out_path = zl_path.parent / "ms408_colab_gpu_transformer_residual_and_attn.json"
    out_path.write_text(json.dumps(out), encoding="utf-8")
    print(f"DONE in {out['runtime_sec']}s! Saved {out_path}")
    print(f"  MS408  : intact={even_bpc:.4f} | shufL={bpc_ms_shufl:.4f} | shufW={bpc_ms_shufw:.4f}")
    print(f"  Ledger : intact={bpc_led:.4f} | shufL={bpc_led_sl:.4f} | shufW={bpc_led_sw:.4f}")
    print(f"  Asemic : intact={bpc_as:.4f} | shufL={bpc_as_sl:.4f} | shufW={bpc_as_sw:.4f}")


if __name__ == "__main__":
    main()
