"""Figures added on 2026-12-26, one per decision that had none. Data figures read the result files; sketches say so."""
import json, math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
P2 = ROOT / "papers/paper2"
J = lambda p: json.loads((ROOT / p).read_text())


def make(T, L, dbl, fig):
    S1, S2, MUT, LINE, INK = "var(--s1)", "var(--s2)", "var(--mut)", "var(--line)", "var(--ink)"
    dot = lambda x, y, c, t="", r=5.5: f'<g><title>{t}</title><circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" fill="{c}" stroke="var(--bg)" stroke-width="1.5"/></g>'
    rect = lambda x, y, w, h, c, o=1, t="": f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" fill="{c}" opacity="{o}" rx="2"><title>{t}</title></rect>'

    def authors():
        b = ""
        for i, (n, cols) in enumerate([("Paper I and report", ["Neff", "Aune", "Mandjavidze", "Dannely-Lamborion", "Papaevangelou"]),
                                       ("Paper II now", None), ("Paper III now", ["Neff", "MX17 collaboration"])]):
            y = 12 + 50 * i
            b += T(0, y + 22, n, "b")
            if cols is None:
                b += f'<rect x="170" y="{y}" width="600" height="34" rx="4" fill="none" stroke="{MUT}" stroke-dasharray="5 4"/>' + T(470, y + 22, "undecided", "m", "middle")
                continue
            x = 170
            for k, c in enumerate(cols):
                w = 26 + 7.9 * len(c)
                b += f'<rect x="{x}" y="{y}" width="{w:.0f}" height="34" rx="4" fill="{"var(--copbg)" if k == 0 else "var(--panel)"}" stroke="{LINE}"/>' + T(x + w / 2, y + 22, c, "", "middle")
                x += w + 8
        return fig(780, 152, b, "The author lists as they are in the files today. You are the corresponding author in Papers I and III.", "Author lists of the papers")

    def clean():
        r = J("rerun/paper1_floor/update_2026-12-21/results.json")["budget"]
        rows = [("A", "A|headline|x"), ("B", "B|headline|x"), ("C", "C|calib|x"), ("D", "D|calib|x")]
        b = T(60, 20, "clean events in the X view", "b") + T(430, 20, "unexplained part of the resolution", "b")
        px = lambda v: 430 + v / 1.0 * 230
        for v in (0, .25, .5, .75, 1):
            b += L(px(v), 32, px(v), 196, LINE, 1) + T(px(v), 214, f"{v:g}°", "m", "middle")
        for i, (c, k) in enumerate(rows):
            y, q = 54 + 40 * i, r[k]
            n, m, e = q["clean_n"], q["remainder_clean"], q["remainder_clean_err"]
            col = S1 if c in "AB" else S2
            w = max(n / 8661 * 250, 2)
            b += T(0, y + 5, f"{c}", "b") + rect(60, y - 11, w, 22, col) + T(66 + w, y + 5, f"{n}")
            b += L(px(m - e), y, px(m + e), y, col, 3) + dot(px(m), y, col, f"{c}: {m:.2f} ± {e:.2f}°") + T(778, y + 5, f"{m:.2f} ± {e:.2f}°", "m", "end")
        return fig(780, 222, b, "Left, the number of clean events for the study. Right, the part of the resolution that stays unexplained, with its statistical error. The errors "
                   "of C and D are 7 to 15 times larger than those of A and B. Chamber E is not in the study. A and B are from their main run, C and D from their calibration run.",
                   "Clean events and unexplained resolution by chamber")

    def gain():
        g = json.loads((P2 / "update_2026-12-21/ws1_angles/results/sec7_map.json").read_text())["gain_scan_csv"]
        sh = [(779.8, .613, .598), (705, .613, .602), (629.8, .613, .613), (580, .618, .617)]
        b = T(0, 20, "August, chamber E, old chain", "b") + T(0, 40, "charge on the neighbors / charge on the main strip", "m")
        X = lambda v: 40 + (v - 560) / 240 * 290
        Y = lambda s: 210 - (s - .5) / .2 * 140
        for t in (.5, .6, .7):
            b += L(40, Y(t), 340, Y(t), LINE, 1) + T(32, Y(t) + 5, f"{t:.1f}", "m", "end")
        for v in (600, 700, 780):
            b += T(X(v), 232, f"{v} V", "m", "middle")
        for v, y, x in sh:
            b += dot(X(v), Y(x), S1, f"X, {v:.0f} V: {x:.3f}") + f'<circle cx="{X(v):.1f}" cy="{Y(y):.1f}" r="5" fill="none" stroke="{S2}" stroke-width="2.2"><title>Y, {v:.0f} V: {y:.3f}</title></circle>'
        b += dot(420, 254, S1) + T(432, 259, "X view") + f'<circle cx="510" cy="254" r="5" fill="none" stroke="{S2}" stroke-width="2.2"/>' + T(522, 259, "Y view")
        b += T(400, 20, "Final chain, chamber A", "b") + T(400, 40, "angular resolution against voltage", "m")
        X2 = lambda v: 440 + (v - 420) / 110 * 320
        Y2 = lambda s: 210 - (s - .4) / .8 * 140
        b += rect(X2(425), 66, X2(490) - X2(425), 144, "var(--copbg)", .7) + T((X2(425) + X2(490)) / 2, 82, "charge grows × 13", "", "middle")
        for t in (.4, .6, .8, 1.0, 1.2):
            b += L(440, Y2(t), 765, Y2(t), LINE, 1) + T(432, Y2(t) + 5, f"{t:.1f}°", "m", "end")
        for v in (430, 460, 490, 520):
            b += T(X2(v), 232, f"{v} V", "m", "middle")
        for v, q in g.items():
            v = float(v)
            b += dot(X2(v), Y2(q["s68_x"]), S1, f"X, {v:.0f} V: {q['s68_x']:.2f}°", 4.5) + f'<circle cx="{X2(v):.1f}" cy="{Y2(q["s68_y"]):.1f}" r="4" fill="none" stroke="{S2}" stroke-width="2"><title>Y, {v:.0f} V: {q["s68_y"]:.2f}°</title></circle>'
        return fig(780, 268, b, "Left, the August check that I left out. The sharing at fixed amplitude hardly changes with the voltage. Right, the result that the paper already "
                   "contains. The resolution stays the same while the charge grows by a factor of 13. It becomes worse only from 510 V, where the strips saturate.",
                   "Charge sharing and resolution against voltage")

    def ntof():
        b = ""
        for x, t, s, c in ((5, "Cosmic bench", "reference tracker gives the true angle", S1), (285, "Calibration constants", "angle scale and shape of each chamber", MUT), (565, "n_TOF", "no reference tracker", S2)):
            b += f'<rect x="{x}" y="14" width="210" height="76" rx="6" fill="var(--panel)" stroke="{c}" stroke-width="2"/>' + T(x + 105, 46, t, "b", "middle")
            w = s.split(" ")
            h = (len(w) + 1) // 2 if len(s) > 28 else len(w)
            b += T(x + 105, 66, " ".join(w[:h]), "m", "middle") + (T(x + 105, 82, " ".join(w[h:]), "m", "middle") if h < len(w) else "")
        b += L(219, 52, 281, 52, MUT, 2, 'marker-end="url(#ar)"') + L(499, 52, 561, 52, MUT, 2, 'stroke-dasharray="5 4" marker-end="url(#ar)"')
        b += T(250, 122, "described in Paper II", "", "middle") + T(530, 122, "the step that the draft does not mention", "", "middle")
        b += L(250, 106, 250, 60, MUT, 1) + L(530, 106, 530, 60, MUT, 1)
        return fig(780, 134, b, "How a chamber gets its angle calibration, and the step that this decision is about.", "Calibration path from the bench to n_TOF")

    def sigma0():
        s = J("papers/paper2/update_2026-12-21/ws5_model/results.json")["sigma0"]
        rows = [(f"{c}, bench", s["bench_pinned"][c]["one"], s["bench_pinned"][c]["one_err"], S1) for c in "ABCDE"] + [("E, beam", s["beam_E_column_start"]["243"], s["beam_E_column_start"]["err"], S2)]
        px = lambda v: 150 + (v - .1) / .3 * 560
        b = ""
        for v in (.1, .2, .3, .4):
            b += L(px(v), 24, px(v), 200, INK if v == .3 else LINE, 2 if v == .3 else 1) + T(px(v), 220, f"{v:.1f} mm", "m", "middle")
        b += T(px(.3), 16, "value in the model", "b", "middle")
        for i, (n, v, e, c) in enumerate(rows):
            y = 42 + 28 * i
            b += T(0, y + 5, n) + L(px(v - e), y, px(v + e), y, c, 3) + dot(px(v), y, c, f"{n}: {v:.3f} ± {e:.3f} mm") + T(770, y + 5, f"{v:.2f} mm", "m", "end")
        return fig(780, 228, b, "Choice 1. The measured footprint of each chamber, with its statistical error. The differences between the chambers are larger than the errors, so one value "
                   "with one uncertainty would be misleading.", "Measured footprint by chamber")

    def widths():
        x0, y0, pit = 390, 178, 190
        mm = pit / .78
        b = ""
        for i in range(-2, 2):
            b += rect(x0 + i * pit + 4, y0 + 8, pit - 8, 14, MUT, .45)
        g = lambda s, h: "M" + "L".join(f"{x0 + u:.1f} {y0 - h * math.exp(-.5 * (u / mm / s) ** 2):.1f}" for u in range(-340, 341, 2)) + "Z"
        b += f'<path d="{g(.30, 95)}" fill="{S1}" opacity=".45"/><path d="{g(.025, 150)}" fill="{S2}"/>'
        b += L(40, y0, 740, y0, INK, 1.2) + T(x0 + 24, 40, "avalanche, about 0.03 mm", "b") + T(x0 + 112, 118, "prompt footprint, 0.30 mm in the model", "b")
        b += T(x0, y0 + 42, "readout columns, one every 0.78 mm", "m", "middle")
        return fig(780, 226, b, "The two widths on the same horizontal scale. The avalanche is about ten times narrower than the footprint. The heights are not to scale.",
                   "Width of the avalanche and of the prompt footprint")

    def like():
        px = lambda v: 260 + v / 3 * 440
        rows = [("Hit line", "tracks within 5° of the reference", 2.1, 2.7, MUT, 0), ("Our fit, in Paper I now", "all tracks", .7, .8, S2, 0),
                ("Our fit, proposed", "tracks within 5° of the reference", .64, .73, S1, 1)]
        b = ""
        for v in (0, 1, 2, 3):
            b += L(px(v), 6, px(v), 176, LINE, 1) + T(px(v), 194, f"{v}°", "m", "middle")
        for i, (a, s, lo, hi, c, best) in enumerate(rows):
            y = 34 + 56 * i
            b += T(0, y - 3, a, "b") + T(0, y + 16, s, "m") + L(px(lo), y, px(hi), y, c, 5) + dot(px(lo), y, c, f"{lo}°", 7) + dot(px(hi), y, c, f"{hi}°", 7) + T(px(hi) + 14, y + 5, f"{lo} to {hi}°")
        return fig(780, 202, b, "The angular resolution of chamber A, in both views. The first and the last row use the same tracks and the same definition. The row in the middle does not, "
                   "but it is the one that the text compares with the first row.", "Comparison of the hit line and of the fit")

    def pillars():
        r = J("rerun/paper1_floor/update_2026-12-21/results.json")["budget"]
        b = ""
        for i, c in enumerate("AB"):
            q = r[f"{c}|headline|x"]
            tot, rem, aft = q["clean_s68"] ** 2, q["remainder_clean"] ** 2, q["remainder_clean_after_pillars"] ** 2
            y, x = 34 + 60 * i, 110
            b += T(0, y + 24, f"Chamber {c}", "b")
            for v, col, o, t in ((tot - rem, MUT, .45, "known"), (rem - aft, S2, .75, "pillars"), (aft, S1, .5, "unknown")):
                w = v / tot * 650
                b += rect(x, y, w - 2, 38, col, o, f"{t}: {100 * v / tot:.0f} %") + T(x + w / 2, y + 24, f"{100 * v / tot:.0f} %", "b", "middle")
                if i == 0:
                    b += T(x + w / 2, 22, t, "", "middle")
                x += w
        return fig(780, 142, b, "The squared resolution of the clean events in the X view. “Known” is the simulated chamber plus the reference tracker. The pillars are the newly explained piece. "
                   "Paper I now calls the pillars and the unknown part together “not identified”.", "Shares of the squared resolution")

    def strip2():
        rows = [("Calculated for our board", 0, .8, "at most 0.8 %", MUT), ("Measured, X view", 6, 7, "6 to 7 %", S1)]
        px = lambda v: 220 + v / 8 * 440
        b = ""
        for v in (0, 2, 4, 6, 8):
            b += L(px(v), 6, px(v), 104, LINE, 1) + T(px(v), 122, f"{v} %", "m", "middle")
        for i, (n, lo, hi, t, c) in enumerate(rows):
            y = 16 + 46 * i
            b += T(0, y + 20, n, "b") + rect(px(0), y, px(hi) - px(0), 30, c, .6, t) + T(px(hi) + 10, y + 20, t)
        return fig(780, 130, b, "The one physics number that changes. It is the charge on the neighbor strip on the far side of the track, as a share of the main strip. The board "
                   "cannot explain the measured charge, so the argument of Paper III becomes stronger.", "Calculated and measured charge")

    def gapcharge():
        px = lambda v: 230 + v / .5 * 450
        rows = [("Charge stays in the gap", .26, .34, S1), ("Charge moves to the strip", .32, .44, S2), ("Measured, five chambers", .17, .35, INK), ("Avalanche alone", .03, .03, MUT)]
        b = ""
        for v in (0, .1, .2, .3, .4, .5):
            b += L(px(v), 6, px(v), 170, LINE, 1) + T(px(v), 190, f"{v:.1f} mm", "m", "middle")
        for i, (n, lo, hi, c) in enumerate(rows):
            y = 26 + 42 * i
            t = f"{lo:.2f} mm" if lo == hi else f"{lo:.2f} to {hi:.2f} mm"
            b += T(0, y + 5, n, "b") + L(px(lo), y, px(hi), y, c, 6) + dot(px(lo), y, c, t, 6.5) + dot(px(hi), y, c, t, 6.5) + T(px(hi) + 14, y + 5, t)
        return fig(780, 200, b, "The width of the prompt footprint in the X view. The first two rows are the calculation for our board. Each range covers what we do not know about the signal of the ions.",
                   "Calculated and measured footprint")

    def gainnew():
        g = J("papers/paper2/update_2026-12-26_gain/summary.json")
        X, Y, b = lambda r: 90 + (1 - r) / .55 * 520, lambda s: 210 - s / .5 * 180, ""
        for t in (0, .1, .2, .3, .4, .5):
            b += L(90, Y(t), 640, Y(t), LINE, 1) + T(82, Y(t) + 5, f"{t:.1f}", "m", "end")
        for r in (1, .9, .8, .7, .6, .5):
            b += T(X(r), 232, f"{r:.1f}", "m", "middle")
        for v, c, up in (("x", S1, -14), ("y", S2, 24)):
            P = g[v]["points"]
            for p in P:
                b += dot(X(p["gain"]), Y(p["share"]), c, f"{v.upper()} view, {p['V']:.0f} V: share {p['share']:.3f} ± {p['err']:.3f}, signal {p['gain']:.2f} of that at 780 V", 5)
            b += T(X(P[-1]["gain"]) + 14, Y(P[-1]["share"]) + up / 2 + 3, f"{v.upper()} view", "b")
        b += T(X(1), 252, "780 V", "m", "middle") + T(X(.504), 252, "580 V", "m", "middle") + T(365, 252, "signal of a track, relative to 780 V", "m", "middle")
        return fig(780, 262, b, "The amplitude of a neighbor strip divided by the amplitude of the main strip, at equal amplitude of the main strip. Chamber E in the beam, nine voltages. "
                   "The statistical errors are smaller than the points.", "Charge sharing against the size of the signal")

    return dict(gapcharge=gapcharge, gainnew=gainnew, authors=authors, clean=clean, gain=gain, ntof=ntof, sigma0=sigma0, widths=widths, like=like, pillars=pillars, strip2=strip2)
