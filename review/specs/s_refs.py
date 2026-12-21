TARGET = 'paper2/refs.bib'
OUT = 'P2_refs'
OUT_DIR = 'paper2/review'
TITLE = "Paper II, bibliography: the title of Paper III (2026-12-21)"
INTRO = ("Paper II's entry for Paper III (key paperIIb, kept on purpose) carries the title from before the rename. "
         "This suggestion syncs it with Paper III's title page, as the same suggestion does for Paper I.")
HUNKS = [
    dict(id='1', title='Paper III title',
         old=r'''  title  = {One time per channel: how lateral charge spreading biases track angles in micro-{TPC} readouts},''',
         new=r'''  title  = {One time per channel: how lateral charge spreading biases track angles in micro-{TPC} readouts, measured},''',
         note="Title from papers/tpc_mixing_review/main.tex:33. The key stays paperIIb (papers/README.md, 'Names', "
              "2026-12-18). Same change as crosspaper/P1_refs."),
]
