TARGET = 'paper1_techreport/sections/T7_further_detail.tex'
OUT = 'TR_T7_further_detail'
OUT_DIR = 'paper2/review/crosspaper'
TITLE = 'Technical report, Appendix T7 (the design choices in detail): the origin of the prompt footprint (2026-12-21)'
INTRO = ("One suggestion, the same as for Paper I Section 2. The technical report repeats Paper I's sentence that "
         "attributes the prompt footprint to the avalanche. Paper II now says that it is set by the resistive strips.")
HUNKS = [
    dict(id='1', title='Prompt footprint: set by the resistive strips, not by the avalanche',
         old=r'''TPC this adds, in one view, to the mixing of charge from different drift depths onto each strip that diffusion and the
footprint of the avalanche already cause.''',
         new=r'''TPC this adds, in one view, to the mixing of charge from different drift depths onto each strip that diffusion and the
prompt footprint of the charge already cause. This prompt footprint, about 0.3\,mm, is set by the resistive strips and
not by the avalanche~\cite{paperII}.''',
         note="Wording from papers/paper2/update_2026-12-21/ws5_model/README.md ('T7_further_detail.tex:490-491'). "
              "Same physics as hunk 1 of P1_S02_chambers. Dylan's S02 review removes this sentence from Paper I, "
              "but not from the report, so this hunk stands on its own. The citation paperIIb in the next sentence "
              "is the intended key for Paper III (papers/README.md, 'Names'); its bib title is synced in P1_refs."),
]
