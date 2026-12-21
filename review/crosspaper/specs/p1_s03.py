TARGET = 'paper1_v5/sections/03_setup.tex'
OUT = 'P1_S03_setup'
OUT_DIR = 'paper2/review/crosspaper'
TITLE = 'Paper I v5, Section 3 (reconstruction): the prompt footprint, as in Paper II (2026-12-21)'
INTRO = ("One suggestion, from the Paper II update (WS5). The list of what the forward model includes names the "
         "footprint of the avalanche. Paper II now says that the prompt footprint is set by the resistive strips, not "
         "by the avalanche, so the list names the prompt footprint of the charge on the readout instead.")
HUNKS = [
    dict(id='1', title='What the model includes: the prompt footprint',
         old=r'''the drifting electrons, the footprint of the avalanche, the spreading of the charge along the resistive strips and''',
         new=r'''the drifting electrons, the prompt footprint of the charge on the readout, the spreading of the charge along the resistive strips and''',
         note="Wording from papers/paper2/update_2026-12-21/ws5_model/README.md ('Paper I, 03_setup.tex:75'). "
              "Paper I's line 70 already says that t0 is fixed on the bench and free in the beam, which agrees with "
              "Paper II. Paper I quotes no value of sigma0, so no number changes. Line 57 already says 'the prompt "
              "charge footprint'; this makes the two lines use one name."),
]
