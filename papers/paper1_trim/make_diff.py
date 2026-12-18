"""Word-level diff of a section of Paper I: the current text against a proposed text, as one HTML page.

    .venv/bin/python papers/paper1_trim/make_diff.py OLD.tex NEW.tex OUT.html [--title "Section 2"]

OLD is a section file of papers/paper1_v5/sections, NEW is the proposed version of the same file. Both are turned
into readable text (references resolved from the .aux files, drafting boxes and comments removed) and compared word
by word. Removed words are red and struck through, added words are green. A line in NEW that starts with `%%S ` is a
note: it is shown in a box above the paragraph that follows it (the suggestion number, what was removed and where it
remains). LaTeX ignores these lines, so NEW still compiles.
"""
import argparse
import difflib
import html
import re
from pathlib import Path

PAPERS = Path(__file__).resolve().parent.parent
BREAK = '\n\n'


def load_labels():
    """label -> (type, number) from the cleveref entries of the two .aux files (the report's get the prefix T-)."""
    labels = {}
    for aux, prefix in [(PAPERS / 'paper1_v5' / 'main.aux', ''), (PAPERS / 'paper1_techreport' / 'main.aux', 'T-')]:
        if not aux.exists():
            continue
        for m in re.finditer(r'\\newlabel\{([^}]*)@cref\}\{\{\[([a-z]+)\]\[[^\]]*\]\[[^\]]*\]([^}]*)\}', aux.read_text(errors='replace')):
            labels[prefix + m.group(1)] = (m.group(2), m.group(3))
    return labels


LABELS = load_labels()
NAMES = {'figure': 'Figure', 'table': 'Table', 'section': 'Section', 'subsection': 'Section', 'subsubsection': 'Section',
         'appendix': 'Appendix', 'subappendix': 'Appendix', 'equation': 'Equation'}


def ref(label, suffix=''):
    kind, num = LABELS.get(label, ('', '?'))
    return f"{NAMES.get(kind, 'Section')} {num}{suffix}"


def refs(labels):
    parts = [ref(x.strip()) for x in labels.split(',')]
    if len(parts) > 1 and len({p.split()[0] for p in parts}) == 1:
        word = parts[0].split()[0] + 's'
        nums = [p.split()[1] for p in parts]
        return f"{word} {', '.join(nums[:-1])} and {nums[-1]}"
    return ' and '.join(parts)


def strip_cmd(s, name, nargs):
    """Remove \\name{..}{..} with balanced braces."""
    out, i, pat = '', 0, '\\' + name
    while True:
        j = s.find(pat, i)
        if j < 0:
            return out + s[i:]
        k = j + len(pat)
        if k < len(s) and s[k].isalpha():
            out += s[i:k]
            i = k
            continue
        out += s[i:j]
        for _ in range(nargs):
            while k < len(s) and s[k] in ' \n':
                k += 1
            if k < len(s) and s[k] == '{':
                d = 0
                while True:
                    if s[k] == '{' and s[k - 1] != '\\':
                        d += 1
                    elif s[k] == '}' and s[k - 1] != '\\':
                        d -= 1
                    k += 1
                    if d == 0:
                        break
        i = k


def braces(s, k):
    """Content of the brace group that opens at s[k], and the index after it."""
    d, j = 0, k
    while True:
        if s[j] == '{' and s[j - 1] != '\\':
            d += 1
        elif s[j] == '}' and s[j - 1] != '\\':
            d -= 1
        j += 1
        if d == 0:
            return s[k + 1:j - 1], j


MATH = [(r'\\times', '×'), (r'\\pm', '±'), (r'\\Omega', 'Ω'), (r'\\square', '□'), (r'\\approx', '≈'), (r'\\to\b', '→'),
        (r'\\theta', 'θ'), (r'\\sigma', 'σ'), (r'\\varepsilon', 'ε'), (r'\\delta', 'δ'), (r'\\pi', 'π'), (r'\\chi', 'χ'),
        (r'\\partial', '∂'), (r'\\le\b', '≤'), (r'\\ge\b', '≥'), (r'\\sim', '~'), (r'\\vd\b', 'v_d'), (r'\\sqrt', '√'),
        (r'\\tan', 'tan '), (r'\\sin', 'sin '), (r'\\mathrm\{([^}]*)\}', r'\1'), (r'\\text\{([^}]*)\}', r'\1'),
        (r'\^\\circ', '°'), (r'\^2', '²'), (r'\^\{-1\}', '⁻¹'), (r'\\,', ' '), (r'\\ ', ' '), (r'\\[lr]?dots', '…')]


def readable(tex):
    s = tex
    notes = []

    def note(m):
        notes.append(m.group(1).strip())
        return f"{BREAK}@@NOTE{len(notes) - 1}@@{BREAK}"
    s = re.sub(r'^%%S (.*)$', note, s, flags=re.M)
    s = re.sub(r'(?<!\\)%.*', '', s)
    for name, n in [('sectionstate', 2), ('intent', 1), ('askDylan', 1), ('askStephan', 1), ('analysis', 2), ('tbw', 1),
                    ('requote', 1)]:
        s = strip_cmd(s, name, n)
    # floats: keep the caption (and the rows of a table) as paragraphs of their own
    def float_(m):
        kind, body = m.group(1), m.group(2)
        k = body.find('\\caption{')
        cap, _ = braces(body, k + len('\\caption')) if k >= 0 else ('', 0)
        lab = re.search(r'\\label\{([^}]*)\}', body)
        head = ref(lab.group(1)) if lab else kind.capitalize()
        out = f"{BREAK}@@FLOAT@@ {head}. {cap}{BREAK}"
        if kind == 'table':
            t0 = body.find('\\begin{tabular}')
            t1 = body.find('\\end{tabular}')
            if t0 >= 0:
                _, after = braces(body, t0 + len('\\begin{tabular}'))
                for row in body[after:t1].split('\\\\'):
                    row = re.sub(r'\\hline|\\toprule|\\midrule|\\bottomrule', '', row).strip()
                    if row:
                        out += f"@@ROW@@ {' | '.join(c.strip() for c in row.split('&'))}{BREAK}"
        return out
    s = re.sub(r'\\begin\{(figure|table)\}(.*?)\\end\{\1\}', float_, s, flags=re.S)
    s = re.sub(r'\\(sub)?section\{((?:[^{}]|\{[^{}]*\})*)\}', lambda m: f"{BREAK}@@H{3 if m.group(1) else 2}@@ {m.group(2)}{BREAK}", s)
    s = re.sub(r'\\paragraph\{([^}]*)\}', r'\1', s)
    s = re.sub(r'\\label\{[^}]*\}', '', s)
    s = re.sub(r'\\[cC]refp\{([^}]*)\}\{([^}]*)\}', lambda m: ref(m.group(1), m.group(2).replace(', ', ',')), s)
    s = re.sub(r'\\[cC]ref\*?\{([^}]*)\}', lambda m: refs(m.group(1)), s)
    s = re.sub(r'\\TR\{([^}]*)\}', lambda m: '[TR, ' + ref(m.group(1)) + ']', s)
    s = re.sub(r'\\ofTR\{\}', ' of the technical report', s)
    s = re.sub(r'~?\\cite\{[^}]*\}', ' [ref]', s)
    s = re.sub(r'\\begin\{(itemize|enumerate)\}|\\end\{(itemize|enumerate)\}', BREAK, s)
    s = re.sub(r'\\item\b', f'{BREAK}•', s)
    s = re.sub(r'\\\[|\\\]|\\begin\{equation\}|\\end\{equation\}', BREAK, s)
    for a, b in MATH:
        s = re.sub(a, b, s)
    s = re.sub(r'\\textmu\s?', 'µ', s)
    s = re.sub(r'\\textdegree(\{\})?', '°', s)
    for cmd in ['textbf', 'emph', 'texttt', 'shortstack']:
        s = re.sub(r'\\' + cmd + r'\{', '{', s)
    s = s.replace('\\%', '%').replace('\\_', '_').replace('\\&', '&').replace('~', ' ').replace('``', '“').replace("''", '”')
    s = s.replace('---', '—').replace('--', '–')
    s = re.sub(r'\\[a-zA-Z]+\*?(\[[^\]]*\])?', '', s)
    s = re.sub(r'[{}$]', '', s)
    s = re.sub(r'[ \t]*\n[ \t]*\n\s*', BREAK, s)
    s = re.sub(r'(?<!\n)\n(?!\n)', ' ', s)
    s = re.sub(r'[ \t]+', ' ', s)
    s = re.sub(r' ([.,;:)])', r'\1', s)
    return s.strip(), notes


def tokens(text):
    return re.findall(r'\n\n|[^\s]+', text)


def is_word(t):
    return t != BREAK and not t.startswith('@@')


def count(text):
    paras = [p for p in text.split(BREAK) if not p.startswith('@@')]
    return sum(len([w for w in p.split() if re.search(r'[A-Za-z0-9]', w)]) for p in paras)


def diff(old, new):
    """List of (op, tokens) with op in '=', '-', '+'. Short equal runs between two changes are absorbed."""
    a, b = tokens(old), tokens(new)
    ops = []
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        if tag == 'equal':
            ops.append(['=', a[i1:i2], b[j1:j2]])
        else:
            ops.append(['x', a[i1:i2], b[j1:j2]])
    merged = []
    for n, op in enumerate(ops):
        short = op[0] == '=' and 0 < n < len(ops) - 1 and len(op[1]) <= 2 and all(is_word(t) for t in op[1])
        if short:
            op = ['x', op[1], op[2]]
        if merged and merged[-1][0] == 'x' and op[0] == 'x':
            merged[-1][1] += op[1]
            merged[-1][2] += op[2]
        else:
            merged.append([op[0], list(op[1]), list(op[2])])
    out = []
    for tag, x, y in merged:
        if tag == '=':
            out.append(('=', x))
        else:
            if x:
                out.append(('-', x))
            if y:
                out.append(('+', y))
    return out


CSS = """
body{font:16px/1.55 Georgia,'Times New Roman',serif;color:#222;max-width:860px;margin:2em auto;padding:0 1.2em;background:#fff}
h1{font-size:1.5em;margin-bottom:.2em} h2{font-size:1.25em;margin-top:2em;border-bottom:1px solid #ccc;padding-bottom:.2em}
h3{font-size:1.08em;margin-top:1.6em}
.meta{font:14px/1.5 system-ui,sans-serif;color:#444;background:#f5f5f2;border:1px solid #ddd;border-radius:6px;padding:.7em 1em}
del{color:#b3261e;background:#fdecea;text-decoration:line-through;text-decoration-thickness:1px}
ins{color:#17632b;background:#e3f4e6;text-decoration:none}
p{margin:.7em 0} p.same{color:#8a8a8a}
p.float{font-size:.9em;border-left:3px solid #bbb;padding-left:.8em;margin-left:.2em}
p.row{font:13px/1.4 system-ui,sans-serif;margin:.15em 0 .15em 1.2em}
.note{font:14px/1.45 system-ui,sans-serif;background:#eef3fb;border-left:4px solid #3b6fc4;border-radius:0 6px 6px 0;
 padding:.5em .9em;margin:1.6em 0 .4em}
.note b{color:#1f4a94}
.pil{color:#b3261e;font-weight:bold}
"""


def render(ops, notes, title, old_n, new_n, extra):
    paras, cur = [], []

    def close():
        nonlocal cur
        if cur:
            paras.append(cur)
        cur = []
    for op, toks in ops:
        for t in toks:
            if t == BREAK:
                if op == '-':
                    cur.append(('-', '¶'))
                else:
                    close()
            elif t.startswith('@@NOTE'):
                held = cur if cur and all(o == '-' for o, _ in cur) else []
                if held:
                    cur = []
                close()
                paras.append([('note', int(t[6:-2]))])
                cur = [x for x in held if x[1] != '¶']
            else:
                cur.append((op, t))
    close()
    out = [f"<!doctype html><meta charset='utf-8'><title>{html.escape(title)}</title><style>{CSS}</style>",
           f"<h1>{html.escape(title)}</h1>",
           f"<div class='meta'>Running text: <b>{old_n:,}</b> words now, <b>{new_n:,}</b> proposed "
           f"({100 * (new_n - old_n) / old_n:+.0f} %). {extra}<br><del>red, struck through</del>: text that is removed. "
           "<ins>green</ins>: text that is new. Black: text that stays. Gray paragraphs do not change. "
           "A blue box is a note on the paragraph below it. A red ¶ marks two paragraphs that become one. "
           "References are written out as numbers; drafting boxes are not shown.</div>"]
    for p in paras:
        if p[0][0] == 'note':
            txt = html.escape(notes[p[0][1]])
            txt = re.sub(r'^(\d+(?: and \d+)?\.[^:]*:)', r'<b>\1</b>', txt)
            out.append(f"<div class='note'>{txt}</div>")
            continue
        first = next((t for o, t in p if o != '-'), p[0][1])
        kind = first if first.startswith('@@') else ''
        body, run_op, run = [], None, []

        def flush():
            if run:
                txt = html.escape(' '.join(run))
                body.append({'=': txt, '-': f"<del>{txt}</del>", '+': f"<ins>{txt}</ins>"}[run_op])
        for o, t in p:
            if t.startswith('@@'):
                continue
            if o != run_op:
                flush()
                run_op, run = o, []
            run.append(t)
        flush()
        text = ' '.join(body).replace("<del>¶</del>", "<span class='pil'>¶</span>")
        changed = any(o != '=' for o, t in p)
        if kind in ('@@H2@@', '@@H3@@'):
            out.append(f"<h{kind[3]}>{text}</h{kind[3]}>")
        else:
            cls = {'@@FLOAT@@': 'float', '@@ROW@@': 'row'}.get(kind, '')
            if not changed:
                cls = (cls + ' same').strip()
            out.append(f"<p class='{cls}'>{text}</p>")
    return '\n'.join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('old')
    ap.add_argument('new')
    ap.add_argument('out')
    ap.add_argument('--title', default='Proposed text against the current text')
    ap.add_argument('--extra', default='')
    a = ap.parse_args()
    old, _ = readable(Path(a.old).read_text())
    new, notes = readable(Path(a.new).read_text())
    page = render(diff(old, new), notes, a.title, count(old), count(new), a.extra)
    Path(a.out).write_text(page)
    print(f"{a.out}: {count(old)} -> {count(new)} words of running text, {len(notes)} notes")


if __name__ == '__main__':
    main()
