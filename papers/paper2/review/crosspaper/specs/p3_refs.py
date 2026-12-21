TARGET = 'tpc_mixing_review/refs.bib'
OUT = 'P3_refs'
OUT_DIR = 'paper2/review/crosspaper'
TITLE = 'Paper III, bibliography: the titles of Papers I and II (2026-12-21)'
INTRO = ("Paper III cites Papers I and II by their titles from before the split. Both titles changed. These two "
         "suggestions take the titles from the two papers' title pages.")
HUNKS = [
    dict(id='1', title='Paper I title',
         old=r'''  title  = {Resistive-strip Micromegas micro-TPCs for the X17 search at n\_TOF: detector and performance},''',
         new=r'''  title  = {Resistive {Micromegas} {TPCs} for an {X17} search: design, production and performance},''',
         note="Title of Paper I v5 (papers/paper1_v5/main.tex \\title; the same string as paperI in "
              "papers/paper1_v2/refs.bib). Audit crosspaper 1e, 'P3 refs.bib'."),
    dict(id='2', title='Paper II title (pre-split title)',
         old=r'''  title  = {Reconstructing micro-TPC tracks on resistive strips: why hit times fail, and a waveform forward model},''',
         new=r'''  title  = {Reconstructing micro-{TPC} tracks on resistive strips with a waveform forward model},''',
         note="'Why hit times fail' was the title before the split of 2026-11-13; that part is now Paper III itself. "
              "Title from papers/paper2/main.tex \\title (and paperII in papers/paper1_v2/refs.bib). Audit "
              "crosspaper 1e."),
]
