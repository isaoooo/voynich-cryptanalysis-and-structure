#!/usr/bin/env python3
"""
Deterministic IVTFF 2.0 parser for Voynich Manuscript (ZL3b-n.txt).
Preserves folio metadata ($Q, $I, $L, $H, etc.), locus types (P=paragraph,
L=label, R=radial/ring, C=circular), line positions, and paragraph markers.
"""
import re
from dataclasses import dataclass, field
from typing import List, Dict, Tuple


@dataclass
class Token:
    word: str
    folio: str
    line_id: str
    locus_type: str
    locus_class: str
    pos_in_line: int
    line_len: int
    is_para_start: bool
    is_para_end: bool
    is_line_start: bool
    is_line_end: bool
    section: str
    language: str
    hand: str
    quire: str
    uncertain: bool


@dataclass
class Line:
    folio: str
    line_id: str
    locus_type: str
    locus_class: str
    is_para_start_line: bool
    is_para_end_line: bool
    section: str
    language: str
    hand: str
    quire: str
    tokens: List[Token] = field(default_factory=list)


def clean_ivtff_text(raw: str) -> Tuple[List[Tuple[str, bool]], bool, bool]:
    is_para_start = '<%>' in raw
    is_para_end = '<$>' in raw
    s = re.sub(r'<!.*?>', '', raw)
    s = re.sub(r'<[^>]*>', ' ', s)
    s = re.sub(r'@\d+;', '?', s)
    s = re.sub(r'\[([^\]]+)\]', lambda m: m.group(1).split(':')[0], s)
    s = s.replace('{', '').replace('}', '').replace("'", "")
    parts = re.split(r'[.,\s]+', s.strip())
    out = []
    for p in parts:
        cleaned = re.sub(r'[^a-zA-Z?]', '', p).lower()
        if not cleaned or cleaned == '?':
            continue
        out.append((cleaned, '?' in cleaned))
    return out, is_para_start, is_para_end


def classify_locus(locus_tag: str) -> Tuple[str, bool]:
    is_start = locus_tag.startswith('@') or locus_tag.startswith('*')
    core = re.sub(r'^[@+*=~&]+', '', locus_tag)
    if core.startswith('P'):
        return 'P', is_start
    if core.startswith('L'):
        return 'L', False
    if core.startswith('R'):
        return 'R', False
    if core.startswith('C'):
        return 'C', False
    return 'Other', False


def parse_ivtff(path: str, exclude_uncertain: bool = True) -> Tuple[List[Line], List[Token], Dict[str, dict]]:
    folio_meta: Dict[str, dict] = {}
    lines: List[Line] = []
    all_tokens: List[Token] = []
    cur_meta = {'I': '?', 'L': '?', 'H': '?', 'Q': '?'}

    folio_re = re.compile(r'^<(f\d+[rv]\d?)>\s*(?:<!(.*?)>)?')
    line_re = re.compile(r'^<(f\d+[rv]\d?)\.([^,>]+),([^>]+)>\s*(.*)$')

    with open(path, 'r', encoding='utf-8', errors='replace') as f:
        for raw_line in f:
            line = raw_line.rstrip('\r\n')
            if not line or line.startswith('#'):
                continue
            m_fol = folio_re.match(line)
            if m_fol and not line_re.match(line):
                fol = m_fol.group(1)
                meta_str = m_fol.group(2) or ''
                meta = {'I': '?', 'L': '?', 'H': '?', 'Q': '?'}
                for k, v in re.findall(r'\$([A-Z])=([^\s>]+)', meta_str):
                    meta[k] = v
                cur_meta = meta
                folio_meta[fol] = dict(meta)
                continue
            m_line = line_re.match(line)
            if m_line:
                fol, lid, ltag, body = m_line.groups()
                meta = folio_meta.get(fol, cur_meta)
                lclass, ltag_start = classify_locus(ltag)
                words, tag_pstart, tag_pend = clean_ivtff_text(body)
                if exclude_uncertain:
                    words = [(w, u) for (w, u) in words if not u]
                if not words:
                    continue
                is_pstart_line = (lclass == 'P') and (tag_pstart or ltag_start)
                is_pend_line = (lclass == 'P') and tag_pend
                ln = Line(
                    folio=fol, line_id=lid, locus_type=ltag, locus_class=lclass,
                    is_para_start_line=is_pstart_line, is_para_end_line=is_pend_line,
                    section=meta.get('I', '?'), language=meta.get('L', '?'),
                    hand=meta.get('H', '?'), quire=meta.get('Q', '?'),
                )
                n = len(words)
                for idx, (w, unc) in enumerate(words):
                    tok = Token(
                        word=w, folio=fol, line_id=lid, locus_type=ltag, locus_class=lclass,
                        pos_in_line=idx, line_len=n,
                        is_para_start=(is_pstart_line and idx == 0),
                        is_para_end=(is_pend_line and idx == n - 1),
                        is_line_start=(idx == 0), is_line_end=(idx == n - 1),
                        section=ln.section, language=ln.language, hand=ln.hand, quire=ln.quire,
                        uncertain=unc,
                    )
                    ln.tokens.append(tok)
                    all_tokens.append(tok)
                lines.append(ln)
    return lines, all_tokens, folio_meta
