# The floor shielding in EAR2 before and during the MX17 run (2026)

Collected 2026-12-26. The slides and rendered pages are in `/home/dylan/x17/ntof_photos/indico/` (internal: do not publish).
All of them were readable on Indico without a login. Nothing was read from e-mail.

## Answer

- The pile under our set-up is the n_TOF configuration called **"HalfBPEPb"**. It is 20-30 cm of 5 % borated polyethylene (BPE)
  with an incomplete lead layer on top, stacked by hand round the beam pipe on the lithiated-polyethylene (Li-PE) floor disc.
- It was built for the EAR2 background campaign of May 2026 (22-29 May in the schedule). It then stayed for the ²³⁹Pu(n,γ) and
  ²⁵Mg(n,γ) runs in June, and we took it over at the end of June.
- **Evidence that it is the same pile:** the HalfBPEPb photo (Sánchez Caballero slide 8, Allannavar slide 4) and our photos of
  7 July and 4 August show the same objects in the same places: the white block marked "C3" upside down on two green slabs, the row
  of dark rings beside it, the bent metal sheet by the pipe, the brown-wrapped plates, and the frame profile marked "L6#21".
  That we used it "almost as it was" is Dylan's memory, and the photos support it.
- **On 4 August four of the large lead slabs were taken out** for the new EAR1 experiment, and the rest was re-laid to cover
  the gap (logbook). By comparing photos, these are probably the bare grey slabs (inference, see below).

## Who presented what

| Date | Speaker | Talk | URL |
|---|---|---|---|
| 2025-09-24/26 | M. Bacak | Collaboration Board: addendum 2 to INTC-P-587 (text and slides) | https://indico.cern.ch/event/1574823/contributions/6712173/ |
| 2025-11-11 | M. Bacak | INTC 80: "Towards reducing the neutron background for (n,γ) measurements at n_TOF EAR2" | https://indico.cern.ch/event/1598097/contributions/6735570/ |
| **2025-12-10** | **P. Pérez-Maroto** | **Collaboration meeting, Vienna: measured results of 7 configurations (October 2025)** | https://indico.cern.ch/event/1534122/contributions/6820753/ |
| 2025-12-10 | A. Allannavar | Same meeting: status of the FLUKA simulations for EAR2 | https://indico.cern.ch/event/1534122/contributions/6821422/ |
| **2026-03-24** | **A. Allannavar** | **Analysis meeting, CERN: "Background in EAR2 - Ideas", FLUKA study of new configurations** | https://indico.cern.ch/event/1646011/contributions/6980141/ |
| 2026-09-30 | A. Sánchez Caballero | Collaboration meeting, Athens: ²³⁹Pu with 27 sTEDs. Slide 8 names and shows HalfBPEPb | https://indico.cern.ch/event/1671883/contributions/7225676/ |
| **2026-10-01** | **A. Allannavar** | **Same meeting: EAR2 FLUKA simulations, gamma background and dosimetry. The May 2026 campaign, with photos** | https://indico.cern.ch/event/1671883/contributions/7225905/ |
| 2026-09-30 | A. Manna | Same meeting: 2026 run, with the EAR2 schedule | https://indico.cern.ch/event/1671883/contributions/7208422/ |

Weekly n_TOF reports for the machine meeting (weeks 19-32) are saved as `OPweekly_nTOF*.pdf`.

## Why it was built

- There is a 20 cm gap in the collimation, between the end of the second collimator and the pipe above the vacuum shutter.
  Neutrons leak through it into the room (addendum 2, section 2).
- The permanent Li-PE disc covers part of this. In 2023, plain PE and 1.5 % BPE added on top **raised** the gamma background,
  because capture on ¹H and ¹⁰B gives 2.2 MeV and 478 keV gammas. The leak was therefore real and near the pipe.
- The new idea is thick BPE close to the pipe, to stop the neutrons, and lead on top, to stop the 478 keV gammas.
  Li-PE would be better, but costs 50-100 kCHF.

## Design

| Configuration | On top of the Li-PE | Outer Ø | Source |
|---|---|---|---|
| Standard | nothing (8 cm Pb close to the pipe in the FLUKA drawing) | | March s6 |
| 2 (Oct 2025) | 16-16.5 cm BPE 5 % + 5 cm Pb, neutron putty (10 % B, JC261) in the holes | full disc | Vienna s3, 12, 13 |
| 5 | as 2, plus 6-9 cm BPE 1.5 % under the Pb | full disc | Vienna s20 |
| **7, best of 2025** | 25-32 cm BPE 5 % + 5 cm Pb, only near the pipe, ~410 kg | 80 cm (from the FLUKA drawing) | Vienna s39, March s21, 54 |
| Plan for May 2026 | 30 cm BPE + 5 cm Pb, 966 kg | 120 cm | Athens s11, 13 |
| BPEPb, built May 2026 | ~50 cm BPE + ~2 cm Pb (not enough lead available) | 120 cm nominal | Athens s14 |
| **HalfBPEPb, built May 2026, ours** | **20-30 cm BPE + Pb, thickness not stated** | 120 cm nominal | Athens s15 |

A plan with 5 cm of steel under the BPE (1400 kg) was dropped (Athens s13, s40).

**Dimensions near the pipe, read off the FLUKA drawing** (March s21). I scaled it with the 120 cm Li-PE disc. The 30 cm BPE and 5 cm Pb
then come out at 29.9 and 5.0 cm, and the volumes give 416 kg against the quoted ~410 kg, so the scale is right to about 1 %.

- Li-PE disc: Ø 120 cm, height 22 cm, top about 5 cm above the surrounding concrete.
- Pipe above the disc: outer Ø 19.2 cm. Flanges: Ø 30 cm, 3 cm thick.
- Li-PE ring on the lowest flange: Ø 31.5 cm, height 10 cm, from 17 to 27 cm above the disc.
- Lead collimator inside the pipe: Ø 15.9 cm, height 50 cm, bore 2.7 cm (bottom) to 3.7 cm (top).
- Top of the beam-monitor (SiMon2) chamber: 89 cm above the disc.
- The BPE therefore starts at the pipe wall and closes round the ring and the flange.

`parts/shielding_talks.json` holds the disc, the ring and two smooth equivalent layers (BPE and lead). The layers are for material
budget checks. **They must not be drawn together with the bricks and slabs from the photos**, and the file is not in the
`edits.json` build order. Heights use the Li-PE top of `parts/fluka.json` (y = -1037 mm).

## Effect on the background (capture detectors, not our chambers)

- **Configuration 7, measured:** empty background about 35 % lower between 1 eV and 10 keV, signal to background ×1.45 (Vienna s7).
  FLUKA gives 39 % less gamma fluence over all neutron energies (March s25).
- **HalfBPEPb, measured:** about 20-25 % lower than the standard at almost all neutron energies (Sánchez Caballero s8).
- **BPEPb, measured:** up to 40 % lower below 5 keV, but up to 40 % **higher** from 5 to 500 keV, since there was too much BPE for
  the lead (Athens s15, 25). This explains why the pile was reduced to HalfBPEPb (inference; no slide says so).
- **Below 0.1 eV, the measured ratios are close to 1** (Athens s15 plot). Our window after 1 ms is below about 2 eV, so these
  gains do not carry over to our background without a calculation.
- **Our own test of the lead removal:** no change in the recovery time (t50 5.44 ± 0.13 → 5.43 ± 0.12 ms,
  `ntof_july_analysis/leadshield_compare`) or in the flash charge (ratio 0.99, 0.94-1.05, `ntof_gamma_flash/charge_configs`).

## The pile as built, against the design

The speaker calls it "Real world implementation not perfect" (Athens s5). The slabs are rectangular, overhang the disc, are rotated against
each other and leave gaps. In FLUKA it is a closed cylinder.

| Seen in the photos | What it is | Status |
|---|---|---|
| Green slabs, 2-4 layers | 5 % BPE | Named in Athens s14 |
| White blocks, "C3" | BPE. 5 % in the 2025 and 2026 slides, but Athens s6 says config. 7 had ~10 cm of 1.5 % | Boron content open |
| White disc under everything | Li-PE disc | Drawings and addendum 2 |
| Bare grey slabs | Lead sheets: they lie on the BPE in the photo of configuration 2 | Strong inference |
| Pink-wrapped bricks | Lead bricks ("Pb sheets / bricks", Vienna s3) | Strong inference |
| Plates in brown plastic | They form the top layer where the lead belongs, so probably lead | Inference, thickness unknown |
| Dark rings with a hole | Not named in any talk | **Material open** |
| Dark green and white painted bricks | Not named | **Material open** |

**What left on 4 August.** The photos of 7 July (`0707_162848536`, `0707_164447075`) show at least four bare grey slabs: one on the C3
block, one behind the isobutane sensor, one under the white brick, one among the pink bricks. In the photos of 4 August (07:09 UTC,
09:09 local, 24 min after the beam went off) I do not find them at these places. C3 is bare apart from a ring.
The photo of 10 August, 09:38 local (`PXL_20260810_073846167.MP`), shows the same C3 corner, still bare, with the same cable joint on it.
So the photos of 7 July show the pile **before** the removal, and those of 4 August most likely show it **after**.
Limits: the views differ. Two narrow grey taped plates and a grey taped bar are visible on 4 August, so not all grey pieces left (or
some were only moved). Nobody wrote down which slabs were taken.

## Timeline of the hall, 2026 (local time)

| Date | Change | Source |
|---|---|---|
| 5 Feb - early Mar | X17 test beam in EAR2 | A. Manna s8 |
| 5 Feb | Lead target in, then B₄C | `X17 n_TOF Feburary Beam Test.docx` |
| 6 Feb | B₄C out, PE and lead stacked round the pipe with Pablo's help; no clear effect, more noise. Evening: carbon target in | same |
| 13 Feb | Plastic cap found on the beam pipe and removed; it was on for runs 23, 56, 57, 58 | `X17_nTOF_Status_Compiled.docx` |
| 10 Mar - 4 May | natK(n,p) in EAR2, then a FiFi test | A. Manna s8 |
| ~11-17 May | X17 test beam, carbon target | A. Manna s8; May logbook |
| ~18-21 May | Dosimetry | A. Manna s8 |
| **22-29 May** | **Background campaign: standard, StandAddPb, BPEPb, HalfBPEPb** | A. Manna s8; weekly report 21; Athens s15 |
| 28 May | 10 h beam stop to install the 27-sTED set-up | weekly report 21 |
| end May - 17 Jun | ²³⁹Pu(n,γ) with HalfBPEPb | Sánchez Caballero s4, s8 |
| 17 - 28 Jun | ²⁵Mg(n,γ), "same experimental setup" | A. Manna s8; weekly report 24 |
| 29 - 30 Jun | Technical stop. Our frame and chambers installed over the pile. 29 Jun: too little room for cables "with the new shielding"; removing one green slab was discussed, no record that it was done | `~/x17-logbook/daily/2026-06-29.md`, `-30.md` |
| 9 Jul | Three SiPM walls and eight plastic bars installed | logbook |
| 10 Jul, 17:45 | MArEx target hung on strings | logbook |
| 13 Jul | First two liquid cells (A, D), with drip trays below | logbook |
| 14 Jul, 15:00-20:00 | Last liquid cell, plastics moved in front, MArEx target out, B₄C in | logbook; `ntof_run_report` |
| 15 Jul, midday | B₄C out, ³He capsule in | logbook |
| 16 Jul, by 19:01 → 17 Jul, by 11:59 | 20 mm lead filter in the beam. This is not the floor lead | logbook |
| 17 Jul, 15:30 | Survey of the detector stack | logbook |
| 22 Jul | Network switch added in the area | logbook |
| **4 Aug, 08:45** | **Beam off. Four large lead slabs out, rest re-laid. Beam stable again from ~22:05** | logbook 08-04; run_132 ended, run_139 is the first full run after |
| 10 Aug, 09:15 | HV off, capsule out, set-up dismounted; the STAR set-up goes in | `ntof_run_report`; weekly report 32 |

No document found records any other change of the pile between 30 June and 10 August. The last view of it is on 10 August, 09:38 local
(`PXL_20260810_073846167.MP`, one corner only).

The schedule on Manna's slides is a plan drawn in weeks, so those dates are good to a day or two.

## What contradicts what

1. **Li-PE disc thickness:** 10 cm (addendum 2, Vienna), 11 cm (labels in March and Athens s3), 22 cm (Athens table s11, and every FLUKA drawing to scale).
   A thickness of 10-11 cm per layer in two layers would fit both, but no source says this.
2. **Li-PE disc diameter:** 98 cm in the 2022 FLUKA input (`parts/fluka.json`), 120 cm since the "corrections to LiPE" of December 2025. Use 120.
3. **BPE of configuration 7:** all 5 % (Vienna) or about 20 cm of 5 % plus 10 cm of 1.5 % (Athens s6).
4. **Absolute height:** the talks put the sample at L = 19.07 m, 20 cm above the chamber, which puts the chamber top at L = 18.87 m. The Li-PE top
   is 89 cm lower, L ≈ 17.98 m, y ≈ -1.52 m. `parts/fluka.json` has it at y = -1.04 m. This 0.5 m difference is not resolved.
   A tape measure or photo scale has to decide it.

## Not established

- The lead thickness of HalfBPEPb, the number of bricks, and the total mass on the floor during our run.
- The size and thickness of the four slabs removed, and where the lead was re-laid.
- The material of the dark rings and of the painted bricks. The thickness of the brown plates.
- Whether anyone moved pieces between the ²⁵Mg run and our installation. The photos show no sign of it.

People who would know: P. Pérez-Maroto, A. Allannavar, A. Casanovas and M. Bacak (named for the campaign in the schedule; the talk thanks Michi for the BPE), A. Sánchez Caballero (ran with it).
The talks mention two more presentations with no page found: the background-group meeting of April 2026 and a control-room talk by
Allannavar in 2026. A search of Dylan's mail could find the exchange of 3 August on the lead, if Dylan approves it.
The addendum on CDS and the Indico timetable pages were behind an anti-bot page, which I did not try to pass.
