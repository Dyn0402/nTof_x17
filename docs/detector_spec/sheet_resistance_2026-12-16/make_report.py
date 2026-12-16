"""make_report.py -- report.html from README.md, synthesis.png and the text outputs."""
import html, re
from pathlib import Path
H = Path(__file__).resolve().parent; t = html.escape((H / 'README.md').read_text(), quote=False); out, tab, li = [], False, False
f = lambda s: re.sub(r'`(.+?)`', r'<code>\1</code>', re.sub(r'\*\*(.+?)\*\*', r'<b>\1</b>', s))
for l in re.sub(r'\n  (?=\S)', ' ', t).split('\n'):
    if tab and not l.startswith('|'): out.append('</table>'); tab = False
    if li and not l.startswith('- '): out.append('</ul>'); li = False
    if l.startswith('|---'): continue
    if l.startswith('|'):
        if not tab: out.append('<table>'); tab = True
        out.append('<tr>' + ''.join(f'<td>{f(c.strip())}</td>' for c in l.strip('|').split('|')) + '</tr>')
    elif l.startswith('- '):
        if not li: out.append('<ul>'); li = True
        out.append(f'<li>{f(l[2:])}</li>')
    elif l.startswith('#'): n = len(l.split()[0]); out.append(f'<h{n}>{f(l[n+1:])}</h{n}>')
    elif l: out.append(f'<p>{f(l)}</p>')
    if l.startswith('By chamber'):
        out.append('<figure><img src="synthesis.png" alt="sheet resistance per board and chamber"><figcaption>Blue: the probe on three sanded boards. Orange: the charge spread on the five chambers, with three ways to read it. '
                   'The blue and the orange bands are the two means with their uncertainties. The order of the boards is not the order of the chambers.</figcaption></figure>')
pre = ''.join(f'<h3>{n}</h3><pre>{html.escape((H / n).read_text())}</pre>' for n in ('synthesis.txt', 'd_map.txt', 'strip_capacitance.txt', 'flash_tau_free.txt'))
(H / 'report.html').write_text('<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Sheet resistance of the resistive strips</title><style>body{font:16px/1.55 system-ui,sans-serif;max-width:940px;margin:auto;padding:24px 18px;color:#1b2430}img{max-width:100%}td{padding:5px 10px;border-bottom:1px solid #d9dde3}table{border-collapse:collapse}pre{font-size:.75rem;overflow-x:auto;background:#f5f6f8;padding:10px}figcaption{color:#52606d;font-size:.9rem}</style>'
                                + '\n'.join(out) + '<h2>Output of the scripts</h2>' + pre + '</html>')
