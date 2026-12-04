# Findings so far (2026-12-04, interim; the hypothesis scans h4 and the electron-response runs e1 were still running)

1. **Single photoelectron measured** (LEDGER §5). A muon near the PMT makes ~15 pe. The zero-suppression threshold sat
   at 8–13 pe, because one photoelectron adds only ~2 mV to a scintillation pulse.
2. **The cells collected ~5–10× less light than a clean Al-lined cell.** A clean-Al model (13.5 pe/MeV at the centre)
   needs a light scale s ≈ 0.1–0.2 to match the muon efficiency.
3. **The pulse shape says the light barely reflects, and the liquid is fast.** The mean 20–60 mV pulse of cell A is
   0.165 / 0.094 of its peak at 8 / 12 ns. A clean-Al model gives 0.32 / 0.21, and even the bare scintillator at 4.4 ns
   gives 0.24 / 0.13. A dark wall with a 3 ns fast decay gives 0.15–0.18 / 0.08–0.09. The data also have ~2× more light
   beyond 25 ns than the model (a larger slow component, or PMT late pulses).
4. **A fully dark wall is too dark.** Walls with R ≤ 0.1 need s > 3 (over 30 000 photons/MeV), which is not physical.
   Specular walls with R ≈ 0.3–0.5 fit best with s ≈ 1.2–2.3 (4.4 ns liquid). The 3 ns liquid with R = 0.3–0.7 is set
   h4, not yet fitted. Working diagnosis: **the inner wall reflects only ~30–50 %, not the ~89 % of clean Al** (the liquid
   touches oxidised/attacked Al or the CFRP/epoxy), and the light that arrives is mostly direct.
5. **Cell C's inverted profile was the y mirror.** The shared C4 table (10-08) has v mirrored (Y_FLIP_AUDIT row 14).
   Rebuilt on y-up tracks (`data/c4_rebuild.py`), C rises toward its top PMT: 0.06 → 0.27. All earlier C fits used the
   mirrored table and must be redone. A and D fits used u, but the selection also used the mirrored v: redo them too.
6. **Designs (Geant4, nominal scale, 55 cm bars, 8 cm deep):** acrylic + air gap + Tyvek, 2" at both ends: 340 pe/MeV;
   3" at both ends: 610; 18.3 cm wide with 3": 720; ESR wrap 420 (2"); black wrap 146; Al in contact 147; white R 0.97 in
   contact 320; one end only 200. Liquid attenuation 3 m instead of 15 m costs 38 %. The earlier Python ray-trace agrees
   to ~15 %. Lesson for the new cells: **never let the liquid touch the reflector; use clear acrylic, an air gap and a
   wrap, and read both ends.**
