TARGET = 'paper2/main.tex'
OUT = 'P2_S00_abstract'
OUT_DIR = 'paper2/review'
TITLE = 'Paper II, abstract: update of 2026-12-21'
HTML = False
INTRO = ("The abstract moves to the numbers of the update. Chamber A carries the result (D3), with the map of the drift "
         "direction as the headline and the bow-only value beside it (D1), the same numbers as Paper I. The drift gap "
         "is 30 mm by design and 28 to 31 mm as measured, the hit line on the uniform chambers is 2.0 to 2.3 degrees, "
         "and the resolution is about two times the diffusion limit, with the pillars as the one identified part of "
         "the difference. The known-angle clause (0.98 +- 0.03) is left as it is: it waits for D2.")
HUNKS = [
    dict(id='1', title='Constants: measured on the chamber and its reference tracks',
         old=r'''Every constant is measured on the chamber's own data, per
chamber and per run condition.''',
         new=r'''Every constant is measured on the chamber's own data and
its reference tracks, per chamber and per run condition.''',
         note="Audit crosspaper/findings.md 1c: w0, k_w, the bow and the map of the drift direction are fitted to the "
              "reference angles. Same wording as Section 1 hunk 6 ('uses only the chamber's own data and its "
              "reference tracks')."),
    dict(id='2', title='The bench result: chamber A on both footings, measured gaps, hit line 2.0-2.3 degrees',
         start=r'''On five resistive-strip chambers with a 30\,mm drift gap''',
         end=r'''with its scale calibrated on the reference; at a known angle''',
         new=r'''We tested five resistive-strip chambers, with a drift gap of 30\,mm by design and of 28 to 31\,mm as
measured, with cosmic muons against an external tracker. With a map of the drift direction for each mounting, the
angle resolution of chamber~A is 0.76\textdegree{} in X and 0.69\textdegree{} in Y. With the bow correction alone it
is 0.99\textdegree{} and 0.90\textdegree. On the same events of the two uniform chambers, A and B, a line through the hit times
gives 2.0 to 2.3\textdegree, even with its angle scale calibrated on the reference. At a known angle''',
         note="D1 and D3: WS1 results.json fleet_A (0.76/0.69 map, 0.99/0.90 bow only, same tracks), identical to "
              "Paper I v5 (abstract: 0.8/0.7). Gaps: Paper I v5 05_gas.tex:43-58 (28.19 to 31.4 mm; Section 1 hunk 5 "
              "gives 28.2 to 31.4). Hit line on A and B: fleet_map1.json H0 2.03-2.27 (audit resolution_floor #18; "
              "Section 7 hunk 6). The semicolon becomes a full stop, so 'at' becomes 'At'. The known-angle clause "
              "itself, with its value 0.98 +- 0.03, is NOT changed: it is pending D2."),
    dict(id='3', title='About two times the diffusion limit; the pillars',
         old=r'''The
resolution is three times the limit set by diffusion; the difference is characterised but not explained.''',
         new=r'''With the map, the
resolution is about two times the limit set by diffusion. Part of the difference comes from the pillars of the
amplification gap, which the model does not contain. The rest is characterised but not explained.''',
         note="WS2 paper_numbers ratio_measured_to_floor 1.8-2.3 (A and B, map angles); 0.76/0.342 = 2.2 and "
              "0.69/0.342 = 2.0. Paper I says '1.5 to 2 times'. Pillars: pillar_share_of_X_remainder2 0.18-0.28 "
              "(Section 5 hunk 8). The semicolon is split."),
]
