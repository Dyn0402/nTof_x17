"""make_page.py [OUT] -- the page of all n_TOF results: one self-contained HTML file.

sections/NN_slug.html  first line <!--{"title","short","group","summary"}-->, then body HTML (h2/h3 with ids, <figure>, <div class="chart" data-chart="slug/name">)
results/slug.json      list of results: id, quantity, value, compare, status (agrees|limit|open|info), kind, refereed, source, anchor, optional ratio [v, lo, hi]
data/slug.json         {name: chart spec}; the chart types and fields are in SPEC.md
img/                   pictures, put in with <img src="img/x.png">
"""
import base64, glob, html, json, os, re, sys
H = os.path.dirname(os.path.abspath(__file__)); OUT = sys.argv[1] if len(sys.argv) > 1 else H + '/ntof-results.html'
TITLE = 'n_TOF results of the X17 set-up'; DATE = '31 December 2026'
ST = {'agrees': 'agrees', 'limit': 'stated limit', 'open': 'open', 'info': 'value'}
rd = lambda p: open(p, encoding='utf-8').read(); esc = html.escape; bad = []

secs, charts, res = [], {}, []
for p in sorted(glob.glob(H + '/sections/*.html')):
    slug = os.path.basename(p)[:-5].split('_', 1)[1]; t = rd(p); m = re.match(r'<!--(\{.*?\})-->', t, re.S)
    meta = json.loads(m[1]); body = t[m.end():]
    dp = f'{H}/data/{slug}.json'; rp = f'{H}/results/{slug}.json'
    if os.path.exists(dp): charts.update({f'{slug}/{k}': v for k, v in json.load(open(dp)).items()})
    if os.path.exists(rp):
        for r in json.load(open(rp)): r['sec'] = slug; r['sect'] = meta['short']; res.append(r)
    secs.append((slug, meta, body))
charts['overview/score'] = {'type': 'rows', 'aria': 'Data divided by expectation for the main results', 'lab': 285, 'ref': 1, 'x': {'min': .3, 'max': 8, 'log': True, 'ticks': [.3, .5, 1, 2, 3, 5], 'label': 'data / expectation'},
    'rows': [dict(name=r['quantity_short'] if 'quantity_short' in r else r['quantity'], v=r['ratio'][0], lo=r['ratio'][1], hi=r['ratio'][2], color={'agrees': 'good', 'limit': 'limit', 'open': 'open', 'info': 'ink2'}[r['status']],
                  label=f"{r['ratio'][0]:.2f} ({r['ratio'][1]:.2f} to {r['ratio'][2]:.2f})", tip=f"{r['quantity']}\n{r['value']}\n{r.get('compare', '')}", href=r.get('anchor') or r['sec']) for r in res if r.get('ratio')]}

def restable(rows, sec=False):
    o = []
    for r in rows:
        for k in ('quantity', 'value', 'status', 'kind', 'source'):
            if k not in r: bad.append(f"{r['sec']}: result {r.get('id')} has no {k}")
        a = r.get('anchor') or r['sec']; ref = {True: 'refereed', False: 'not refereed'}.get(r.get('refereed'), '')
        o.append(f'<tr data-st="{r["status"]}" data-sec="{r["sec"]}"><td><a href="#{a}">{esc(r["quantity"])}</a><span class="src">{esc(", ".join(x for x in (r["sect"] if sec else "", r["kind"], ref) if x))}</span></td>'
                 f'<td>{esc(str(r["value"]))}</td><td>{esc(r.get("compare") or "–")}</td><td><span class="st {r["status"]}">{ST[r["status"]]}</span></td></tr>')
    return '<div class="scroll"><table class="res"%s><thead><tr><th>Quantity</th><th>Result</th><th>Compared with</th><th>Status</th></tr></thead><tbody>%s</tbody></table></div>' % (' id="restab"' if sec else '', ''.join(o))

tools = ('<div class="tools"><input id="q" type="search" placeholder="Search the results" aria-label="Search the results"><select id="qs" aria-label="Status"><option value="">every status</option>' + ''.join(f'<option value="{k}">{v}</option>' for k, v in ST.items())
         + '</select><select id="qt" aria-label="Section"><option value="">every section</option>' + ''.join(f'<option value="{s}">{esc(m["short"])}</option>' for s, m, _ in secs if any(r['sec'] == s for r in res)) + '</select><span class="cnt" id="cnt"></span></div>')
def img(m):
    p = f'{H}/img/{m[1]}'
    if not os.path.exists(p): bad.append('missing image ' + m[1]); return m[0]
    return 'src="data:image/%s;base64,%s"' % ({'jpg': 'jpeg'}.get(p[-3:], p[-3:]), base64.b64encode(open(p, 'rb').read()).decode())
out, nav, grp = [], [], None
for i, (s, m, b) in enumerate(secs):
    b = b.replace('{{ALLRESULTS}}', tools + restable(res, True)).replace('{{SECTIONLIST}}', ''.join(f'<li><a href="#{x}"><b>{esc(y["title"])}</b></a><br>{esc(y["summary"])}</li>' for x, y, _ in secs[1:]))
    mine = [r for r in res if r['sec'] == s]
    b = b.replace('{{RESULTS}}', restable(mine) if mine else '')
    h2 = re.findall(r'<h2 id="([^"]+)"[^>]*>(.*?)</h2>', b, re.S)
    b = b.replace('{{ONPAGE}}', '<div class="on-page">' + ''.join(f'<a href="#{a}">{re.sub("<[^>]+>", "", t)}</a>' for a, t in h2) + '</div>')
    b = re.sub(r'src="img/([^"]+)"', img, b)
    pn = (f'<a href="#{secs[i-1][0]}">← {esc(secs[i-1][1]["short"])}</a>' if i else '') + (f'<a class="next" href="#{secs[i+1][0]}">{esc(secs[i+1][1]["short"])} →</a>' if i + 1 < len(secs) else '')
    out.append(f'<section class="page" id="{s}" data-title="{esc(m["short"])}">\n{b}\n<div class="pn">{pn}</div></section>')
    if m.get('group') != grp: grp = m.get('group'); nav.append(f'<h6>{esc(grp)}</h6>' if grp else '')
    nav.append(f'<a class="nav" href="#{s}">{esc(m["short"])}</a>')
doc = ''.join(out); ids = re.findall(r'\bid="([^"]+)"', doc)
bad += [f'duplicate id {x}' for x in {x for x in ids if ids.count(x) > 1}] + [f'link to missing #{x}' for x in set(re.findall(r'href="#([^"]+)"', doc)) if x not in ids] + [f'missing chart {x}' for x in re.findall(r'data-chart="([^"]+)"', doc) if x not in charts]
bad += [f'unused chart {x}' for x in charts if f'data-chart="{x}"' not in doc]
page = f'''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>{TITLE}</title><meta name="description" content="All results of the 2026 X17 campaign at n_TOF EAR2 so far, by subject: detectors, gamma flash, beam, 12B and other activities, neutron captures, pairs, earlier campaigns, and what is still open.">
<style>{rd(H + "/app.css")}</style></head><body class="nojs"><div class="menu"><button id="menu" type="button">Sections</button><span id="where"></span></div><div class="shell">
<aside><a class="brand" href="#{secs[0][0]}">n_TOF results</a><p class="when">State of {DATE}</p><nav aria-label="Sections">{"".join(nav)}</nav>
<h6>Elsewhere</h6><div class="ext"><a class="nav" href="ntof-week-december-2026.html">Analysis of 20 to 30 December</a><a class="nav" href="../x17/analysis.html">Analysis board</a><a class="nav" href="../x17/">Data and run quality</a><a class="nav" href="ear2-room-3d.html">3D model of the hall</a></div>
<button class="all" id="all" type="button">All sections on one page</button></aside>
<main>{doc}<p class="foot">Working page with preliminary results, not for citation. State of {DATE}. Paths are in the nTof_x17 repository. The page is made by rerun/ntof/results_page/make_page.py.</p></main></div><div id="tip" role="status"></div>
<script>const TITLE={json.dumps(TITLE)},CH={json.dumps(charts, separators=(",", ":"), ensure_ascii=False)};\n{rd(H + "/app.js")}</script></body></html>'''
open(OUT, 'w', encoding='utf-8').write(page); print(OUT, len(page) // 1024, 'kB', len(secs), 'sections', len(res), 'results', len(charts), 'charts')
for b in bad: print('PROBLEM', b)
