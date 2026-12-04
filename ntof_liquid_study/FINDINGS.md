# Findings (2026-12-04, end of the first session; all fits on the rebuilt, y-up C4 table)

1. **Single photoelectron measured** (LEDGER §5). A muon near the PMT makes ~15 pe. The zero-suppression threshold sat
   at 8–13 pe, because one photoelectron adds only ~2 mV to a scintillation pulse.
2. **Cell C's inverted profile was the y mirror.** The shared C4 table (10-08) has v mirrored (Y_FLIP_AUDIT row 14).
   Rebuilt on y-up tracks (`data/c4_rebuild.py`), every cell rises toward its PMT: A 0.23 → 0.86, C 0.06 → 0.27,
   D 0.11 → 0.70. Every fit below uses the rebuilt table.
3. **Clean aluminium is excluded.** Each model is fitted with one light scale s (s = 1 is 10 000 photons/MeV with nominal
   QE and collection). The joint likelihood (efficiency per 5 cm band + log-amplitude of fired muons) puts the clean-Al
   model 450 (A), 91 (D) and 148 (C) units of −2 ln L above the best model, at s ≈ 0.13–0.2. Al at R = 0.6–0.8 fits the
   efficiency alone tolerably but not the amplitudes. Table: `$WORK_DATA/ntof_liquid_study/compare/all/summary.csv`.
4. **A fully dark wall is too dark.** Walls with R ≤ 0.1 need s ≈ 3–7 (over 30 000 photons/MeV), which is not physical.
5. **The best models are a specular wall with R ≈ 0.2–0.4** and a fast liquid: A spec20_t3 (s 2.5), spec30/spec40_t3
   (Δ 10–13, s 1.6–2.5); D spec30 (s 2.3), spec30_t3 (Δ 6, s 1.7); C spec30_t3 is the best model with s ≤ 1.5 (s 1.2).
   A wall at R ≈ 0.5 costs Δ ≈ 12–49 and brings s to 0.9–1.3.
6. **The pulse shape agrees, independently of s and of the SPE calibration.** The mean 20–60 mV pulse is 0.165 / 0.094
   (A) and 0.200 / 0.104 (D) of its peak at 8 / 12 ns. spec30_t3 gives 0.161 / 0.087 and 0.173 / 0.088, spec50_t3
   0.194 / 0.091 and 0.202 / 0.095; clean Al gives 0.30–0.32 / 0.19–0.21. So the wall reflects ~30–50 % and the liquid's
   fast decay is ~3 ns. The data have ~2× more light beyond 60 ns than any model (f60_150 0.066–0.075 against ~0.03).
7. **Working diagnosis:** the liquid touches a wall that reflects only ~30–50 %, not the ~89 % of clean Al. The photo
   of an opened cell half in the LS handling procedure (17 June) shows a mirror lining on the large face but bare black
   CFRP at the funnel joint and along the edges, which fits. The light that arrives is mostly direct.
8. **Open tension: the fluor.** The best models need s ≈ 1.6–2.5, a little more light than nominal. The LS handling
   procedure names only "SASOLAB C12H Alkylate" (plain LAB), with no PPO or bis-MSB. If the liquid had no fluor, s would
   be far below 1, and no wall model then fits the amplitudes and the pulse shape together. **Ask Pierfrancesco what was
   mixed.** The volume is also in doubt (procedure ≈ 4 L per cell, run report 6.5 L), and the PMT (procedure 2", the
   bore fits ~1.5").
9. **Unexplained: the high-amplitude tail** of fired muons. q90 of the data is 55 (A), 42 (D), 77 (C) mV; at the best
   s the models reach it for A and D but not for C (≤ ~43 mV in the C-specific models).
10. **Designs (Geant4, nominal scale, 55 cm bars, 8 cm deep):** acrylic + air gap + Tyvek, 2" at both ends: 340 pe/MeV;
    3" at both ends: 610; 18.3 cm wide with 3": 720; ESR wrap 420 (2"); black wrap 146; Al in contact 147; white R 0.97 in
    contact 320; one end only 200. Liquid attenuation 3 m instead of 15 m costs 38 %. The Python ray-trace agrees to
    ~15 %. **Never let the liquid touch the reflector; use clear acrylic, an air gap and a wrap, and read both ends.**
11. **Electron response (set e1/e2, `design/eresp.csv`).** A 1 cm acrylic front wall stops most low-energy electrons:
    only 21 % of 3 MeV electrons reach the liquid, and a 6 MeV electron deposits 3.2 MeV with a 25 % spread. A 3 mm wall
    lets 95 % of 3 MeV electrons through (6 MeV: 11 % spread, 835 pe/MeV); 5 mm: 81 %, 15 %, 790 pe/MeV. At 9–12 MeV the
    leakage out of an 8 cm bar dominates (15–21 %). The light-collection spread is 6–8 % for acrylic + wrap. **Use a
    3 mm front wall.**
