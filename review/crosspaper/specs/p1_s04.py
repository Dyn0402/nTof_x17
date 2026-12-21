TARGET = 'paper1_v5/sections/04_angle.tex'
OUT = 'P1_S04_angle'
OUT_DIR = 'paper2/review/crosspaper'
TITLE = 'Paper I v5, Section 4 (angle): the two sentences that cite Paper II for the resolution (2026-12-21)'
INTRO = ("Two suggestions, for the sentences of the comparison paragraph that cite Paper II. The first puts both "
         "values of the forward-model fit on the statistic of the hit line, as Paper II's tiers table now gives "
         "them. The second names the pillars as an identified part of the excess, as Paper II's Section 5 now does. "
         "The second is Dylan's call, because Paper I is blocked on the pillar-mask question. The known-angle "
         "sentences (decision D2) are not touched.")
HUNKS = [
    dict(id='1', title='The forward-model fit on the statistic of the hit line, with and without the map',
         old=r'''The forward-model fit gives 1.0\textdegree{} without
the map~\cite{paperII} and 0.7--0.8\textdegree{} with it.''',
         new=r'''With the same statistic, the forward-model fit gives 1.0\textdegree{}
without the map and 0.64 to 0.73\textdegree{} with it~\cite{paperII}.''',
         note="The sentence before gives the hit line 'evaluated with the same statistic' (s68 over |d| <= 5 deg, "
              "Paper II tab:tiers: H0 2.06-2.11/2.61-2.68). The old 0.7-0.8 deg was Paper I's own headline (all "
              "angles, unclipped), a different statistic, and the 1.0 had no map; so the sentence mixed two "
              "statistics. Paper II's tiers table now has a block with the map angle on the same planes: chamber A "
              "Run 1 0.71/0.64, Run 2 0.73/0.66 deg (X/Y) (papers/paper2/update_2026-12-21/ws1_angles/README.md "
              "Step 3; papers/paper2/hits_daq/results/tiers_map1_det3.json; tables/tiers.tex). The 1.0 is W "
              "without bow or map, 1.04/1.01. The askDylan box below (lines 93-97) explains the same convention; "
              "it can go once this is accepted. Alternative if Dylan prefers Paper I's headline here: keep "
              "'0.7--0.8 with it' and add 'over all angles' after it."),
    dict(id='2', title='Origin of the excess: the pillars are about a quarter of the rest (Dylan\'s call)',
         old=r'''Part of this excess comes from events with saturated strips or with
an unusually large charge. We have not identified the origin of the rest~\cite{paperII}.''',
         new=r'''Part of this excess comes from events with saturated strips or with
an unusually large charge. Another part, about a quarter of the rest, comes from the pillars of the amplification gap,
which absorb the electrons that land on them~\cite{paperII}. We have not identified the origin of the remainder.''',
         note="DYLAN'S CALL. Sentence proposed by WS2 (rerun/paper1_floor/UPDATE_2026-12-21.md, 'Proposed sentence "
              "for Paper I'; numbers in rerun/paper1_floor/update_2026-12-21/results.json). The pillar term is 0.23 "
              "deg (A) and 0.27 deg (B) in quadrature, 18-22 % (A) and 27-28 % (B) of the X remainder squared, "
              "simulated on the measured triangular 4.49 mm lattice with the measured effective diameters (A 1.25, "
              "B 1.43 mm; bracket 1.0-1.5 mm), and confirmed by the measured shadow control. It rests on the "
              "lattice measured from the tracks, not on the mask file. However, Paper I is blocked from publication "
              "until the pillar mask is identified (papers/PUBLICATION_BLOCK.md), and naming the pillars here ties "
              "this sentence to that question. Reject to keep 'We have not identified the origin of the rest', "
              "which stays true of most of it. The ratio '1.5 to 2 times' two sentences earlier agrees with Paper "
              "II's 'about two times' (1.8-2.3 against the 0.34 deg floor) and is left as is."),
]
