TARGET = 'paper1_v5/sections/02_chambers.tex'
OUT = 'P1_S02_chambers'
OUT_DIR = 'paper2/review/crosspaper'
TITLE = 'Paper I v5, Section 2 (chambers): the origin of the prompt footprint, as in Paper II (2026-12-21)'
INTRO = ("One suggestion, from the Paper II update (WS5). Paper I attributes the prompt footprint of the charge to the "
         "avalanche. The avalanche and the static induction are much narrower than a strip, about 0.03 and 0.05 mm, "
         "while the footprint is about 0.3 mm. The suggestion names the resistive strips as its origin, as Paper II "
         "now does. Note: Dylan's own review of this section (S02_chambers.review.json, hunk 3, accepted) deletes this "
         "whole sentence; if that hunk is applied, reject this one.")
HUNKS = [
    dict(id='1', title='Prompt footprint: set by the resistive strips, not by the avalanche',
         old=r'''TPC this adds, in one view, to the mixing of charge from different drift depths onto each strip that diffusion and the
footprint of the avalanche already cause.''',
         new=r'''TPC this adds, in one view, to the mixing of charge from different drift depths onto each strip that diffusion and the
prompt footprint of the charge already cause. This prompt footprint, about 0.3\,mm, is set by the resistive strips and
not by the avalanche~\cite{paperII}.''',
         note="Wording from papers/paper2/update_2026-12-21/ws5_model/README.md ('Paper I, 02_chambers.tex:41-42'). "
              "Physics: avalanche ~0.025 mm and induction through the 53 um insulator ~0.05 mm "
              "(rerun/model_audit/followups/fc_sigma0_trade/results/stackup_induction.json); X: image of the 486 um "
              "resistive strips on the two pad columns under each strip, 0.26-0.34 mm; Y: RC spread in the first "
              "sample, 0.16-0.29 mm (ws5 results.json). Paper II states the same in its sections 1, 2 and 4 review "
              "files. CONFLICT: Dylan's uncommitted papers/paper1_trim/S02_chambers.review.json hunk 3 (accepted) "
              "removes this sentence and its \\cite{paperIIb}. If he applies his hunk, reject this one. The key "
              "paperIIb is kept on purpose (papers/README.md, 'Names'); its bib title is synced in P1_refs."),
]
