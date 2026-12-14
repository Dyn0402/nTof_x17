#!/usr/bin/env python3
"""pulse_coupling.py -- neighbour pulse from direct strip-to-strip capacitance, old and production capacitances.

The circuit model is the one of papers/paper2/hits_daq/coupling/physics/net.py (2026-11-09), unchanged: a chain of
31 equal strips, each with capacitance C_is to each same-view neighbour and C_g = C_node - 2 C_is to ground, read by
a charge amplifier of input impedance Z_in = R_in + 1/(s C_in), CR-RC^2 shaper of peaking time t_p, 5 us CSA decay.
Input: 10 % of the charge in 4 ns (electrons) and 90 % flat over 150 ns (ions).  R_in and C_in are not known for
DREAM and are bracketed as in the note.  Only C_is and C_node change here.

Usage: python pulse_coupling.py results.json > pulse_coupling.txt
"""
import json, sys
import numpy as np

dt = 0.5e-9; n = 2 ** 14; t = np.arange(n) * dt
w = 2 * np.pi * np.fft.rfftfreq(n, dt); s = 1j * w; s[0] = 1j * 1e-3 * w[1]


def current(fe=0.1, Tion=150e-9):
    i = np.zeros(n); i[(t < 4e-9)] = fe / 4e-9; m = t < Tion; i[m] += (1 - fe) / Tion; return i


I0 = np.fft.rfft(current()) * dt


def sim(Cis, Cnode, Rin, Cin, tp, N=31):
    Cg = max(Cnode - 2 * Cis, 0); Z = Rin + 1 / (s * Cin)
    tau = tp / 2; H = (s * tau) / (1 + s * tau) ** 3
    # tridiagonal Toeplitz system per frequency, solved in one batch
    y = s * Cis
    A = np.zeros((len(s), N, N), complex)
    d = 1 / Z + s * Cg + 2 * y
    for j in range(N):
        A[:, j, j] = d
        if j > 0: A[:, j, j - 1] = -y
        if j < N - 1: A[:, j, j + 1] = -y
    b = np.zeros((len(s), N), complex); b[:, N // 2] = I0
    V = np.linalg.solve(A, b[..., None])[..., 0]
    Ik = (V / Z[:, None]).T
    Tf = 5e-6; out = Ik * H / (s + 1 / Tf)
    yv = np.fft.irfft(out, n=n, axis=1) / dt
    return yv[N // 2], yv[N // 2 + 1], yv[N // 2 + 2]


def report(Cis, Cnode, Rin, Cin, tp):
    a, b, c = sim(Cis, Cnode, Rin, Cin, tp)
    ip = a.argmax(); ipb = np.abs(b).argmax()
    return dict(kpos=b.max() / a.max(), kneg=b.min() / a.max(), lead_ns=(ip - ipb) * dt * 1e9,
                k_at_peak=b[ip] / a.max(), k2=c.max() / a.max())


if __name__ == "__main__":
    R = json.load(open(sys.argv[1]))["cases"]      # results.json from make_tables.py
    sets = [("cap3d note", 6.8, 130.0)]
    for key, label in (("old_gerber_esl_aligned_L7gnd", "old stack rebuilt, resistive strips floating"),
                       ("prod_esl_aligned", "production, resistive strips floating"),
                       ("prod_esl_straddle", "production, straddling resistive strips floating"),
                       ("prod_esl_aligned_t208_hi", "production, high eps, 20.8 um")):
        r = R[key + "@dx20_n4"]["floating_ESL"]
        for view in ("L5 column comb", "L6 row comb"):
            v = r[view]
            sets.append((f"{label}, {view[:2]}", v["C_nb1_each"], v["C_total"]))
    v = R["prod_esl_aligned@dx20_n4"]["floating_ESL"]["L5 column comb"]
    sets.append(("production L5 + 100 pF off-board (pedestal-inferred total)", v["C_nb1_each"], v["C_total"] + 100))
    rows = [(300, 1000, 120), (300, 1000, 230), (100, 1000, 230), (1000, 1000, 230),
            (300, 200, 230), (300, 4000, 230), (1000, 200, 230), (100, 4000, 230)]
    print("| capacitances | C_is, C_node [pF] | R_in [ohm] | C_in [pF] | t_p [ns] | neighbour max / main max | "
          "at main peak | undershoot | lead [ns] | 2nd neighbour |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for lab, cis, cn in sets:
        for Rin, Cin, tp in rows:
            q = report(cis * 1e-12, cn * 1e-12, Rin, Cin * 1e-12, tp * 1e-9)
            print(f"| {lab} | {cis:.1f}, {cn:.0f} | {Rin} | {Cin} | {tp} | {100 * q['kpos']:.1f} % | "
                  f"{100 * q['k_at_peak']:.1f} % | {100 * q['kneg']:.1f} % | {q['lead_ns']:.0f} | {100 * q['k2']:.2f} % |",
                  flush=True)
