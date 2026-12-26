#!/usr/bin/env python3
"""Build index.html, the page where Dylan reads the background of the open Paper II decisions and records his answers.

    ../../../.venv/bin/python make_page.py

Text: content.py and template.html. Chart numbers: ws3_known_angle/results.json and ws7_followup/results/sps_gasdp.json.
Proposed text changes: ../review/crosspaper/*.review.json. The answers are in the artifact's database (README.md).
"""
import difflib, html, json, re
from pathlib import Path
from content import APPLIED, DECISIONS, GROUPS
import figs_extra

HERE = Path(__file__).resolve().parent
UPD = HERE.parent / "update_2026-12-21"
URL = (HERE / "url.txt").read_text().strip() if (HERE / "url.txt").exists() else "the claude.ai link in README.md"
esc = html.escape


def T(x, y, s, cls="", anchor="start"):
    return f'<text x="{x:.1f}" y="{y:.1f}" class="{cls}" text-anchor="{anchor}">{s}</text>'


def L(x1, y1, x2, y2, c="var(--ink)", w=2, extra=""):
    return f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{c}" stroke-width="{w}" {extra}/>'


def dbl(x1, y1, x2, y2):
    return L(x1, y1, x2, y2, "var(--mut)", 1.5, 'marker-start="url(#ar)" marker-end="url(#ar)"')


def fig(w, h, body, cap, label):
    defs = ('<defs><marker id="ar" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">'
            '<path d="M0 0L10 5L0 10z" fill="var(--mut)"/></marker></defs>')
    return (f'<figure><div class="scroll"><svg viewBox="0 0 {w} {h}" role="img" aria-label="{esc(label)}">{defs}{body}</svg></div>'
            f'<figcaption>{cap}</figcaption></figure>')


def mix(f):
    return f"color-mix(in oklab, var(--cop) {100 * (1 - f):.0f}%, var(--blue))"


def basics():
    b = T(10, 20, "In the chamber", "b") + T(430, 20, "On the strips", "b")
    ym, yc, x0 = 220, 80, 120                       # mesh (bottom), cathode (top)
    dx = (ym - yc) * 0.475
    b += L(20, yc, 340, yc, w=4) + T(20, yc - 10, "cathode", "m") + L(20, ym, 340, ym, w=2, extra='stroke-dasharray="6 4"') + T(20, ym - 8, "mesh", "m")
    for i in range(14):
        b += f'<rect x="{22 + i * 23}" y="{ym + 10}" width="17" height="8" fill="var(--mut)"/>'
    b += T(170, ym + 38, "readout strips", "m")
    b += L(x0 - 28, ym + 59, x0 + dx + 25, yc - 53, w=1.5)
    for i in range(9):
        f = (i + .5) / 9
        x, y = x0 + dx * f, ym - (ym - yc) * f
        b += L(x, y + 6, x, ym - 4, mix(f), 1, 'stroke-dasharray="2 3"') + f'<circle cx="{x:.1f}" cy="{y:.1f}" r="5" fill="{mix(f)}"/>'
    b += T(x0 + dx + 34, yc - 42, "track") + dbl(320, yc + 4, 320, ym - 3) + T(312, 155, "gap g", "", "end") + T(208, 178, "electrons drift", "m") + T(208, 195, "to the mesh", "m")
    X0, Y0 = 470, 262
    b += L(X0, Y0, 745, Y0, w=1.5) + L(X0, Y0, X0, 45, w=1.5) + T(745, 284, "arrival time", "m", "end")
    b += f'<text transform="translate(456 160) rotate(-90)" text-anchor="middle" class="m">position on the strips</text>'
    n, x1, x2, y1, y2 = 24, 500, 690, 225, 95
    for i in range(n):
        f = i / (n - 1)
        b += f'<rect x="{x1 + (x2 - x1) * i / n:.1f}" y="{y1 + (y2 - y1) * f - 15:.1f}" width="{(x2 - x1) / n + .6:.1f}" height="30" fill="{mix(f)}" opacity=".5"/>'
    b += L(x1, y1, x2, y2) + T(560, 100, "slope w", "b", "end") + L(563, 104, 600, 150, "var(--mut)", 1)
    b += dbl(x1, 250, x2, 250) + T(595, 243, "duration T", "", "middle") + dbl(712, y1, 712, y2) + T(720, 165, "w × T")
    return fig(780, 300, b, "Left, an inclined track in the drift gap. The first electrons to arrive are drawn in orange and the last in blue. Right, where and "
               "when their charge arrives. Sketch, not to scale.", "Sketch of an inclined track and of the charge arriving on the strips")


def duration():
    b = ""
    for k, (x0, title, end) in enumerate([(30, "On the bench", 1.0), (410, "In the beam", 0.37)]):
        top, base, w = 70, 190, 250
        b += T(x0, 22, title, "b") + L(x0, base, x0 + 330, base, w=1.5) + T(x0 + 330, base + 20, "drift time", "m", "end")
        yE = base - (base - top) * end
        smear = 10 if k == 0 else 34
        b += (f'<path d="M{x0 + 14} {base} C{x0 + 20} {base} {x0 + 20} {top} {x0 + 30} {top} L{x0 + w - smear} {yE + (0 if k == 0 else -4):.0f} '
              f'C{x0 + w} {yE:.0f} {x0 + w} {base} {x0 + w + smear} {base}Z" fill="{"var(--s1)" if k == 0 else "var(--s2)"}" opacity=".45"/>')
        if k == 0:
            b += dbl(x0 + 20, 222, x0 + w, 222) + T(x0 + 135, 242, "all methods agree within about 3 %", "", "middle") + T(x0 + 130, 58, "charge stays the same", "m", "middle")
        else:
            b += L(x0 + w - 20, 92, x0 + w - 20, 226, "var(--mut)", 1.2, 'stroke-dasharray="4 3"') + L(x0 + w + 3, 92, x0 + w + 3, 250, "var(--mut)", 1.2, 'stroke-dasharray="4 3"')
            b += dbl(x0 + 20, 220, x0 + w - 20, 220) + T(x0 + 24, 212, "assumes uniform charge", "m") + dbl(x0 + 20, 246, x0 + w + 3, 246) + T(x0 + 24, 262, "allows falling charge, 6 to 11 % longer", "m")
            b += T(x0 + w + 14, 100, "where is") + T(x0 + w + 14, 118, "the end?") + T(x0 + 36, 58, "26 to 48 % is left at the end", "m")
    return fig(780, 272, b, "The charge that arrives as a function of the drift time. The duration T is the length of this column. Sketch, not data.",
               "Sketch of the charge column on the bench and in the beam")


def conventions():
    r = json.loads((UPD / "ws3_known_angle/results.json").read_text())
    C, S = r["conventions"], r["summary"]
    cf, r6 = [k for k in S if k.startswith("CF4")][0], [k for k in S if k.startswith("run 60")][0]
    rows = [("In the drafts now", "mixed gaps", "c_as_now", 0), ("(b) no calibration", "duration as in the draft", "b_no_bench_factor", 0),
            ("(b) no calibration", "all four duration methods", "b_with_estimator_envelope", 0),
            ("(a) bench calibration", "one duration method", "a_same_estimator_xwidth", 0),
            ("(a) bench calibration", "all four duration methods", "a_with_estimator_envelope", 1)]
    lo, hi, X0, X1 = 0.84, 1.12, 225, 640
    px = lambda v: X0 + (v - lo) / (hi - lo) * (X1 - X0)
    H = 60 + 62 * len(rows)
    b = f'<circle cx="{X0 + 6}" cy="14" r="5.5" fill="var(--s1)"/>' + T(X0 + 18, 19, "CF₄ gas, 5 settings") + f'<circle cx="{X0 + 186}" cy="14" r="5.5" fill="var(--s2)"/>' + T(X0 + 198, 19, "gas change, 8 settings")
    for v in (.85, .9, .95, 1, 1.05, 1.1):
        b += L(px(v), 36, px(v), H - 26, "var(--ink)" if v == 1 else "var(--line)", 1.5 if v == 1 else 1) + T(px(v), H - 8, f"{v:.2f}", "m", "middle")
    for i, (a, sub, key, best) in enumerate(rows):
        y = 66 + 62 * i
        if best:
            b += f'<rect x="0" y="{y - 29}" width="780" height="58" fill="var(--copbg)" rx="5"/>'
            b += "".join(L(px(v), y - 29, px(v), y + 29, "var(--ink)" if v == 1 else "var(--line)", 1.5 if v == 1 else 1) for v in (.85, .9, .95, 1, 1.05, 1.1))
        b += T(10, y - 3, a, "b") + T(10, y + 16, sub, "m")
        for g, col, dy in ((cf, "var(--s1)", -10), (r6, "var(--s2)", 12)):
            q = S[g][key]
            v, u = q["value"], q["uncertainty"]
            b += (f'<g><title>{esc(a)}, {esc(sub)}: {v:.3f} ± {u:.3f}</title>' + L(px(v - u), y + dy, px(v + u), y + dy, col, 2.5)
                  + f'<circle cx="{px(v):.1f}" cy="{y + dy}" r="5.5" fill="{col}" stroke="var(--bg)" stroke-width="1.5"/></g>') + T(668, y + dy + 5, f"{v:.2f} ± {u:.2f}")
    return fig(780, H, b, "Measured tangent divided by the true tangent, for the two options and for the present text. A value of 1 is perfect. All values use the "
               "diffusion constant of the beam gas. The present text uses the bench value, which gives 1.00 and 0.97, or 0.98 for all 13 settings together. "
               "The error bar of the first row is only the statistical error of the mean. The shaded row is the recommendation.",
               "Ratio to the known angle in each convention")


def table():
    d = json.loads((UPD / "ws7_followup/results/sps_gasdp.json").read_text())
    names = {"d550": "191 V/cm", "d600": "208 V/cm", "d650": "226 V/cm", "d700": "243 V/cm", "co2": "243 V/cm, run 59"}
    b = f'<circle cx="140" cy="14" r="5.5" fill="var(--s1)"/>' + T(152, 19, "bench value, in the table now") + f'<circle cx="390" cy="14" r="5.5" fill="var(--s2)"/>' + T(402, 19, "gas value")
    panels = [("s68", 1, .8, 1.2, (.8, .9, 1.0, 1.1, 1.2), "{:.1f}°", 140, 420, "s₆₈ of the waveform fit (smaller is better)", "{:.2f}"),
              ("frac_in5", 100, 70, 82, (70, 74, 78, 82), "{:.0f} %", 500, 750, "tracks within 5° (larger is better)", "{:.0f}")]
    for key, k, lo, hi, ticks, tf, X0, X1, title, vf in panels:
        px = lambda v: X0 + (v - lo) / (hi - lo) * (X1 - X0)
        b += T(X0, 48, title, "b")
        for t in ticks:
            b += L(px(t), 58, px(t), 240, "var(--line)", 1) + T(px(t), 258, tf.format(t), "m", "middle")
        for i, (row, q) in enumerate(d.items()):
            y = 78 + 36 * i
            if key == "s68":
                b += T(0, y + 5, names[row.split("__")[1]])
            v0, v1 = q["bench"]["W"][key] * k, q["gas"]["W"][key] * k
            b += (f"<g><title>{vf.format(v0)} → {vf.format(v1)}</title>" + L(px(v0), y, px(v1), y, "var(--mut)", 2)
                  + f'<circle cx="{px(v0):.1f}" cy="{y}" r="5.5" fill="var(--s1)"/><circle cx="{px(v1):.1f}" cy="{y}" r="5.5" fill="var(--s2)"/></g>')
            b += T(px(v1) - 10, y + 5, vf.format(v1), "", "end") + T(px(v0) + 10, y + 5, vf.format(v0))
    return fig(780, 266, b, "The waveform fit of the five beam settings with the two diffusion constants. The first setting uses 3000 tracks, and the others use 1000 "
               "of their 3000 tracks. Both points of a setting use the same tracks.", "Effect of the diffusion constant on the five beam rows")


def footprint():
    b = ""
    for x0, title, off in ((10, "As we built it", 0.5), (410, "If each strip sat on one column", 0.0)):
        p, s = 110, 110 * 486 / 780
        b += T(x0, 20, title, "b")
        good = off == 0.5
        for i in range(3):
            hot = (i in (0, 1)) if good else i == 1
            b += f'<rect x="{x0 + i * p + 6}" y="150" width="{p - 12}" height="18" rx="2" fill="{"var(--cop)" if hot else "var(--mut)"}" opacity="{1 if hot else .45}"/>'
        cs = [x0 + p * (i + .5 + off) for i in range(2 if good else 3)]
        for j, c in enumerate(cs):
            hit = j == (0 if good else 1)
            b += f'<rect x="{c - s / 2:.1f}" y="104" width="{s:.1f}" height="13" rx="2" fill="{"var(--ink)" if hit else "var(--mut)"}"/>'
        c = cs[0 if good else 1]
        b += L(c, 52, c, 97, "var(--blue)", 2.5, 'marker-end="url(#ar)"') + f'<circle cx="{c:.1f}" cy="47" r="6" fill="var(--blue)"/>' + T(c + 14, 52, "charge")
        for q in ((c - p / 2, c + p / 2) if good else (c,)):
            b += L(c, 119, q, 146, "var(--cop)", 1.8, 'stroke-dasharray="3 3"')
        b += T(x0 + 3 * p / 2, 192, "two columns see it at once" if good else "one column sees it", "", "middle")
    b += T(343, 115, "resistive", "m") + T(343, 132, "strips", "m") + T(343, 157, "columns", "m") + T(343, 174, "of pads", "m")
    return fig(780, 204, b, "Cross-section of the board, seen along the resistive strips. The strips are 486 µm wide and the pads repeat every 780 µm. Between "
               "them there is a thin insulator. For strips centered on the columns, the calculation gives a footprint of only 0.06 mm.",
               "Resistive strips above the borders of the pad columns")


FIX = [("over the 550 strip", "over the 550 µm strip"), ("486 wide on the 780 pad", "486 µm wide on the 780 µm pad"), ("( 1 % per side", "(~1 % per side"),
       ("D_RC", "D_RC"), ("0.25mm", "0.25 mm"), ("0.12mm", "0.12 mm")]


def review(fname):
    """The Paper I files moved on 2026-12-24, when their suggestions became cards on the Writing page."""
    for d in (HERE.parent / "review/crosspaper", HERE.parents[1] / "paper1_trim/moved_to_writing_page"):
        if (d / f"{fname}.review.json").exists():
            return json.loads((d / f"{fname}.review.json").read_text())
    raise FileNotFoundError(fname)


def tiers():
    """s68 on chamber A from tables/tiers.tex and tables of Section 7, as numbers beside choices 3 and 4."""
    a = [("Hit line", "2.1", "2.7", "–", "–"), ("Hit-list fit", "1.2", "1.3", "0.9 to 1.0", "0.9 to 1.0"), ("Waveform fit", "1.0", "1.0", "0.71 to 0.73", "0.64 to 0.66")]
    f = [("A", "0.76", "0.69", "0.99", "0.90"), ("B", "0.80", "0.90", "1.04", "1.13"), ("C", "1.08", "1.35", "1.26", "1.51"), ("D", "1.03", "1.15", "1.18", "1.36"), ("E", "no map", "no map", "2.33", "2.02")]
    def tab(cap, head, rows):
        return (f'<div class="scroll"><table class="num"><caption>{cap}</caption><thead><tr>' + "".join(f"<th>{h}</th>" for h in head) + "</tr></thead><tbody>"
                + "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows) + "</tbody></table></div>")
    return (tab("Choice 3. Resolution of chamber A in the main table, in degrees. The hit-list fit with the map is one range for both views and is in the text only.", ["Method", "X, no map", "Y, no map", "X, with map", "Y, with map"], a)
            + tab("Choice 4. The five chambers in Section 7, in degrees.", ["Chamber", "X, map", "Y, map", "X, bow only", "Y, bow only"], f))


def hunk(fname, hid, title=False):
    d = review(fname)
    h = next(x for x in d["hunks"] if str(x["id"]) == str(hid))
    a, b = h.get("oldDisplay") or h["old"], h.get("newDisplay") or h["new"]
    for o, n in FIX:
        a, b = a.replace(o, n), b.replace(o, n)
    A, B = a.split(), b.split()
    out = []
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(None, A, B, autojunk=False).get_opcodes():
        if op == "equal":
            out.append(esc(" ".join(A[i1:i2])))
            continue
        if i2 > i1:
            out.append(f"<del>{esc(' '.join(A[i1:i2]))}</del>")
        if j2 > j1:
            out.append(f"<ins>{esc(' '.join(B[j1:j2]))}</ins>")
    t = f"<b>{esc(h['title'])}</b>" if title else ""
    return f'<div class="diff">{t}{" ".join(out)}</div>'


def hunks(fname):
    d = review(fname)
    return "".join(hunk(fname, h["id"], True) for h in d["hunks"])


FIGS = dict(basics=basics, duration=duration, conventions=conventions, table=table, footprint=footprint, tiers=tiers, **figs_extra.make(T, L, dbl, fig))
UNCLEAR = ("unclear", "Not clear yet", "Write in the note what is missing. I will answer it before we change anything.", False)


def fill(s):
    s = re.sub(r"\{\{fig:(\w+)\}\}", lambda m: FIGS[m[1]](), s)
    s = re.sub(r"\{\{hunk:(\w+):(\w+)\}\}", lambda m: hunk(m[1], m[2]), s)
    return re.sub(r"\{\{hunks:(\w+)\}\}", lambda m: hunks(m[1]), s)


def card(d):
    i = d["id"]
    o = f'<article id="{i}"><h3>{d["title"]}</h3><p class="short">{d["short"]}</p>{fill(d["ctx"])}<div class="ans">'
    if d["rec"]:
        o += f'<h4>My recommendation</h4><p class="rec">{d["rec"]}</p>'
    if d["opts"]:
        o += "<fieldset><legend>Your decision</legend>"
        for v, lab, what, rec in d["opts"] + [UNCLEAR]:
            o += (f'<label class="opt"><input type="radio" name="{i}" id="{i}-{v}" value="{v}"><span><strong>{esc(lab)}</strong>'
                  f'{"<span class=tag>recommended</span>" if rec else ""}<small>{esc(what)}</small></span></label>')
        o += "</fieldset>"
    ph = "Optional. A condition, another wording, or a question" if d["opts"] else "Write here"
    clr = f'<button type="button" id="clr-{i}" hidden>Clear choice</button>' if d["opts"] else ""
    o += (f'<label for="note-{i}"><b>Note</b></label><textarea id="note-{i}" placeholder="{ph}"></textarea>'
          f'<div class="foot"><span id="at-{i}"></span>{clr}</div></div></article>')
    return o


nav = cards = glance = ""
for g, gt in GROUPS:
    ds = [d for d in DECISIONS if d["group"] == g]
    nav += f"<b>{gt}</b>" + "".join(f'<a href="#{d["id"]}" id="nav-{d["id"]}"><i></i>{d["nav"]}</a>' for d in ds)
    if g != "open":
        glance += f'<tr class="grp"><th colspan="3">{gt}</th></tr>'
    for d in ds:
        if d["opts"]:
            r = next(o for o in d["opts"] if o[3])
            glance += (f'<tr><td><a href="#{d["id"]}">{d["title"]}</a></td><td><span id="g-{d["id"]}">{esc(r[1])}</span></td>'
                       f'<td><button type="button" id="acc-{d["id"]}" aria-label="Accept the recommendation: {esc(r[1])}">Accept</button></td></tr>')
    cards += f"<h2>{gt}</h2>" + "".join(map(card, ds))
done = "".join(f"<tr><td><b>{q}</b></td><td>{a}</td><td>{w}</td></tr>" for q, a, w in APPLIED)
qjson = json.dumps([dict(id=d["id"], title=d["title"], opts=[[v, l] for v, l, *_ in (d["opts"] + [UNCLEAR] if d["opts"] else [])],
                         rec=next((o[0] for o in d["opts"] if o[3]), "")) for d in DECISIONS],
                   ensure_ascii=False).replace("<", "\\u003c")
page = (HERE / "template.html").read_text()
nq = "zero one two three four five six seven eight nine ten eleven twelve thirteen".split()[sum(bool(d["opts"]) for d in DECISIONS)]
for k, v in dict(NQC=nq.capitalize(), NQ=nq, URL=URL, NAV=nav, GLANCE=glance, CARDS=cards, QJSON=qjson, DONE=done).items():
    page = page.replace("{{" + k + "}}", v)
page = fill(page)
assert "{{" not in page, page[page.index("{{"):][:80]
(HERE / "index.html").write_text(page)
print("wrote", HERE / "index.html", len(page), "bytes")
