# Which notebook PCB became which chamber? (2026-12-17)

**Status: ADOPTED by Dylan on 2026-12-18** ("I think this is probably the correct matching since it works in both resistivity
and timing. Can we go ahead and codify this?"). The map is A = PCB 2, B = PCB 4, C = PCB 3, D = PCB 6, E = PCB 1. It is now the
working map in the ledger (`../DECISIONS_LEDGER_2026-12-17.md` §2) and in the technical report (T2, sheet resistance). It is an
inference from the resistances and the dates, not a record: the notebook never writes a PCB number next to a chamber, and the
caveats below still hold. Quote it with them. Dylan had dropped the map on 2026-12-16 ("no way of knowing"), and asked on
2026-12-17 whether the resistances give one that works. One does.

The numbers the papers quote (board and chamber in MΩ/□, their ratio, the common factor) come from `paper_numbers.py`
(`paper_numbers.txt`). The chamber value is the mean of the three readings of the charge spread (Dylan, 2026-12-18), with the
spread of the readings (at least 12 %) and 5 % on the conversion as its uncertainty. Each chamber is 0.77 times its board, the
same for all four read boards within 16 % (rms 10 %; 25 % with the pass-1 reading alone). Chamber A: board 4.7 ± 0.9, charge
spread 4.0 ± 1.0 MΩ/□.

| chamber | board | multimeter, MΩ | chamber ρ, MΩ/□ | ρ / reading | dates |
|---|---|---|---|---|---|
| A (det3) | PCB 2 | 4.0 | 4.0 ± 0.9 | 0.99 | measured and sanded 15 June, chamber bulked 15 June |
| B (det2) | PCB 4 | 3.07 | 2.9 ± 0.4 | 0.93 | sanded and de-bulked 10 June, so it has to be bulked again on 12 June |
| C (det6) | PCB 3 | not read | 2.8 ± 1.0 | | written in the notebook (bulk D, page 82) |
| D (det7) | PCB 6 | 3.0 | 2.3 ± 0.2 | 0.76 | measured 15 June, batch of 19 June |
| E (det4) | PCB 1 | 4.5 before sanding, 5.5 scaled | 5.6 ± 0.7 | 1.01 | measured 10 June, batch of 19 June |

The scaling of PCB 1 uses PCB 4, which went from 2.5 to 3.07 MΩ with the sanding. ρ is the mean of three readings of the charge
spread (`../sheet_resistance_2026-12-16/synthesis.json`).

## What supports it (`match.py`, `match.txt`)
- With one common scale this is the best of the 24 assignments: χ² = 1.4 for 3 degrees of freedom, scale 0.88.
- The second best (χ² = 1.7) swaps PCB 4 and PCB 6. The dates exclude it: chamber B was bulked on Friday 12 June, and PCB 2 and
  PCB 6 were measured and sanded on Monday 15 June. The next one that the dates allow has χ² = 6.6 (A = PCB 1, E = PCB 2).
- Each of the three readings of the charge spread gives the same best match on its own, once the dates are applied.
- The common scale is 0.88 MΩ/□ per MΩ, against 1.17 ± 0.18 from the probe geometry. This is 1.4 σ. If the match is right, the probe
  conversion is about 30 % too high for all the boards, and not for one of them.

## What does not
- **The agreement can be chance.** Four unrelated boards with the same scatter reach an equally good best match in 32 % of the trials (17 % with the date cut).
- **An unread board is possible.** PCB 5 is never mentioned. If unread boards are allowed, the most likely board per chamber stays the same, with a
  probability of 37 % (A), 53 % (B), 48 % (D) and 61 % (E). These depend on the equal prior. E = PCB 4 or PCB 6 is excluded, and so is D = PCB 1.
- PCB 1 was ready on 10 June, and the match needs it to wait until 19 June. B = PCB 1 would be the natural guess from the dates
  alone, but its best χ² is 13.4.
- The board D4 (15 N/cm, fold, 21 µA at 800 V) and batch board A did not become chambers A to E. The notebook names no PCB for them. With six boards, at least one was used twice.
- **The nine-point map of PCB 4 decides nothing** (`pcb4_map.py`). Its best correlation with the resistance map of a chamber, over 8 orientations, is
  0.75 for B and 0.73 for D, against 0.37 to 0.54 for A, C and E. Shuffled maps reach this in 9 % and 6 % of the cases. The variation inside a chamber is 9 to 14 %, and 24 % on PCB 4.

## What would settle it
Ask Stephan which PCB numbers were in the bulk of 12 June and in the batch of 19 June (A, B, C). A number on the underside of a chamber also settles it.
E is the best chamber to check, because the prediction (PCB 1) is the strongest there.

Two readings of the notebook were corrected on the way (`../stephan_bulklab_notes_2026-12-08/TRANSCRIPTION.md`): the batch of three is dated 19 June,
not 17, and D2 after washing drew 3.1 µA at 1000 V, not 3.1 nA. Both are now corrected (2026-12-18) in the technical report (T2: the current at 1000 V rose from 1.65 to 3.1 µA) and
in the ledger (mesh tension row: 19 June).
