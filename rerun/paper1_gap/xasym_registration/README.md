# The X asymmetry: strip registration, not copper (2026-12-16)

Reopens `MX17_Geant/scratchpad/2026-10-21/FOLLOWUP.md` (closed 2026-10-23), because the June strips are on 780 ± 3 µm and not on the 761 µm of the film. `report.html` has the figure and all outputs.

**Copper deposition is excluded.** Uneven plating, exaggerated up to 1000 times, gives an asymmetry of at most 0.003. We measure 0.1 to 0.25. Both signs on one board and no effect in Y (same copper layer) speak against it too.

**Registration of the resistive strips against the pads explains A and B, and probably E.** The strip offset fitted to the asymmetry alone predicts the sharing map (chance 0.9 %, 0.5 % and 6 %).
The print is 0.05 to 0.15 % larger than the pad grid. The May board (683 µm) has the expected 5.5 mm oscillation (p = 0.011). C and D do not test it.

**Full response simulation (2026-12-17, MX17_Geant `scratchpad/2026-12-16/strip780/`).** It reproduces chamber B's asymmetry in shape and size (factor 1.04 ± 0.19, 22 June) if the charge that lands on a gap goes to the nearest strip. E needs a factor 2.3 ± 0.4.
The sharing varies by the right amount on A and B (0.94 to 1.13).

**Open:** chamber A has a constant asymmetry of −0.08 to −0.13 on top, which a strip offset cannot give. One session of A has a phase error of 17 ± 4°. It is 23 June, a degraded night
(FOLLOWUP §13), like 17 June on B. Stephan has not confirmed the June screen.

| script | what |
|---|---|
| `survey.py` | event tables from the raw October survey (`~/x17/nb_asym_raw`, desktop only) |
| `one_phase.py`, `checks.py`, `pad_class.py`, `shape.py` | the fit, the robustness checks, the dependence on the pad under the track, the second harmonic |
| `may_beat.py` | the May board |
| `model.py`, `copper.py` | the static strip model, the electrostatics of uneven copper |
| `make_report.py` | the report, last |

## Proposed text for the technical report (applied 2026-12-17: Dylan locked 486/780 on 12-16, so the June screen question is for the record only)
Replace "Leading hypothesis, unproven: … does not make the size" in `T6_parked.tex` with:

> The most likely cause is the position of the resistive strips relative to the pads. The resistive strips of these boards were printed with a pitch of 780 ± 3 µm, which is the
> pitch of the pads. The offset between the strips and the pads therefore changes slowly over the board. We fit this offset to the asymmetry alone, and it then predicts how the total
> charge of the two neighbors varies over chambers A and B. A board printed with a pitch of 683 µm shows no such smooth variation. A full simulation of the response with strips at this pitch reproduces the size of the asymmetry on chamber B, but only
> about half of it on chamber E. Chamber A has an additional constant asymmetry that the strip offset does not explain.

The same paragraph lists "the 800 µm strip/pad beat" as excluded. That sentence should go.
