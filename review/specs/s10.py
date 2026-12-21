TARGET = 'paper2/sections/10_conclusions.tex'
OUT = 'P2_S10_conclusions'
OUT_DIR = 'paper2/review'
TITLE = 'Paper II, Conclusions: update of 2026-12-21'
INTRO = ("The conclusions take the numbers of the update: chamber A on the map of the drift direction with the bow-only "
         "value beside it (D1, D3), the fleet on Paper I's numbers, the hit line on the uniform chambers, and about two "
         "times the diffusion limit with the pillars as the one identified part of the remainder (WS2). The "
         "known-angle sentence (0.98 +- 0.03) is left as it is: it waits for D2.")
HUNKS = [
    dict(id='1', title='Constants: measured on the chamber and its reference tracks',
         old=r'''All of its constants are measured on the
chamber's own data, per chamber and per run condition.''',
         new=r'''All of its constants are measured on the
chamber's own data and its reference tracks, per chamber and per run condition.''',
         note="Audit crosspaper/findings.md 1c; same wording as the abstract hunk 1 and Section 1 hunk 6."),
    dict(id='2', title='The bench results on both footings; the hit line',
         start=r'''On five chambers on a cosmic bench it gives an angle''',
         end=r'''even with its angle scale calibrated on the reference; at''',
         new=r'''We tested the method on five chambers on a cosmic bench. With the map of the drift direction as the last
step of the calibration, chamber~A has an angle resolution of 0.76\textdegree{} in X and 0.69\textdegree{} in Y, and
chamber~B, the second uniform chamber, 0.80\textdegree{} and 0.90\textdegree. With the bow correction alone the
resolution of chamber~A is 0.99\textdegree{} and 0.90\textdegree. The three chambers with known defects reach 1.03
to 1.35\textdegree{} (C and D, with the map) and 2.0 to 2.3\textdegree{} (E, which has no map). On the uniform
chambers the hit line gives 2.0 to 2.3\textdegree, even with its angle scale calibrated on the reference. At''',
         note="D1 and D3. WS1 results.json fleet_{A..E}_{x,y}_map and _bow_same_tracks (A 0.76/0.69 and 0.99/0.90, "
              "B 0.80/0.90, C 1.08/1.35, D 1.03/1.15, E 2.33/2.02 without a map), identical to Paper I and to "
              "Section 7 hunk 2. Hit line on A and B: fleet_map1.json H0 2.03-2.27 (audit resolution_floor #18). "
              "The semicolon becomes a full stop, so 'at' becomes 'At'. The known-angle clause and its value "
              "0.98 +- 0.03 are NOT changed: pending D2."),
    dict(id='3', title='Hit lists: both waveform numbers are without the map; the colon',
         start=r'''halves its spread on the bench (1.2 to 1.3\textdegree{} against 1.0\textdegree{} for the waveforms)''',
         end=r'''the model helps the hits and does not replace the samples.''',
         new=r'''halves its spread on the bench (1.2 to 1.3\textdegree{} against 1.0\textdegree{} for the waveforms, both
without the map). However, it leaves a third of the beam planes more than 5\textdegree{} off. The model therefore
improves the hit lists, but it does not replace the samples.''',
         note="D1: the 1.0 deg of tab:tiers is without the bow correction and without the map (Section 6 hunks 1 "
              "and 7; with the map the waveform fit gives 0.7 deg). 'A third': tab:tiers SPS H2c in5 66-70 %. The "
              "colon and the compressed contrast ('helps the hits and does not replace') are written out."),
    dict(id='4', title='About two times the diffusion limit; the pillars; both views',
         start=r'''The resolution is three times the limit set by transverse diffusion, 0.34\textdegree.''',
         end=r'''and is the main open point of the method.''',
         new=r'''With the map, the resolution of chambers A and B is about two times the limit set by transverse diffusion,
0.30 to 0.35\textdegree. The reference, the alignment and the known event conditions do not account for the
difference. The pillars of the amplification gap, which the model does not contain, account for about a quarter of
the squared remainder on clean events in the X view. The rest behaves as a fluctuation of the charge pattern from
event to event that is larger in the data than in our simulation. It is present in both views, and it is the main
open point of the method.''',
         note="WS2 paper_numbers: ratio_measured_to_floor 1.8-2.3; floor 0.30-0.35 deg over the five chambers "
              "(Section 5; audit resolution_floor #19: '0.34' was chamber A only); pillar_share_of_X_remainder2 "
              "0.18-0.28; Y remainder 0.3-0.6 deg (remainder_clean_Y). The semicolon is split."),
]
