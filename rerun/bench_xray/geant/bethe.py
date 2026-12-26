"""bethe.py -- independent K-shell ionisation cross section of a fast unit-charge particle: Weizsaecker-Williams / Fano form with the photoabsorption K cross
section above the edge (XCOM edge value x K fraction, E^-2.75), no density effect: sigma = alpha/(pi b2) [ int s/E (ln(2 m b2 g2 / E) - b2) dE + int dE/E^2 int_Ek^E s dE' ]"""
import numpy as np; m = 511.
for n, Ek, s in (('Ar', 3.206, 76e3), ('Fe', 7.112, 33.1e3), ('Cu', 8.979, 25.4e3)):
    E = np.geomspace(Ek, 3e3, 4000); sg = s * (E / Ek) ** -2.75; tr = lambda y: np.sum((y[1:] + y[:-1]) / 2 * np.diff(E)); I = np.r_[0, np.cumsum((sg[1:] + sg[:-1]) / 2 * np.diff(E))]
    for T in (1e3, 1e4, 2e4, 1e5, 1e6): g = 1 + T / m; b = 1 - 1 / g ** 2; print(n, f'T_e {T/1e3:g} MeV', round(1 / 137.036 / np.pi / b * (tr(sg / E * (np.log(2 * m * b * g * g / E) - b)) + tr(I / E ** 2)), 1), 'b')
