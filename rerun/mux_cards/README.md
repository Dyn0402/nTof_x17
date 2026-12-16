# Which strips the M2 and M4 multiplexing cards join (2026-12-16)

The readout board ends each group of 256 strips on a field of 10 × 30 pogo pads. A readout card is pressed onto the
field. The M1 card takes every pad to its own DREAM channel. The M2 and M4 cards join 2 or 4 pads onto one channel.
We traced the copper of the cards in Bertrand Mehl's Gerbers of 3–4 September 2025 to find which strips share a
channel.

**Result.** The cards join strips far apart, never neighbours.

- **M2:** 128 channels. Each joins two strips 96, 128 or 160 strips apart (75–125 mm), and the spacing alternates from
  one strip to the next (0+160, 1+129, 2+162, 3+131, …).
- **M4:** 64 channels. Each joins four strips spread over the 256 of the card, at least 16 strips apart (e.g. 0, 80,
  160, 240 and 1, 97, 129, 225).
- For both cards, every cluster of 2, 3 or 4 neighbouring strips fires a set of channels that no other placement of the
  cluster gives. A single track therefore decodes to one place. Only events with many strips firing become ambiguous.

**Caveats.** The trace finds 112 two-strip and 16 one-strip nets on M2. The one-strip nets are the odd strips 225–255,
so the trace most likely misses their partners (a junction it does not recognise), not the card. The strip numbers
use the M1 pin → DREAM channel convention chosen from the det7 data (`rerun/pogo_check/layout.py`) and the x view of
`mx17_m1_map.csv`, card 0. The spacing pattern does not depend on which card or view.

**Files.**
- `card_trace.py M1 M2 M4`: copper connectivity, pogo pad → Mec8 pin (reuses `rerun/det7_pogo/m1_trace.py`). M1 gives
  256 one-pad nets, as it must. Output `out/<card>_pogo_to_mec8.json`.
- `card_strips.py M2 M4`: nets → strip numbers, `out/<card>_strip_groups.json`.
- Gerbers: `~/CLionProjects/MX17_Geant/design/gerbers/{M1,M2,M4}/` (in that repo), the full exports with DXF and PDF in
  `/media/dylan/data/x17/gerber multi/`, and the 7z archives on EOS
  `/eos/experiment/ntof/data/x17/mx17_gerbers/gerber multi/`.
