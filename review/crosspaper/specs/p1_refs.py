TARGET = 'paper1_v2/refs.bib'
OUT = 'P1_refs'
OUT_DIR = 'paper2/review/crosspaper'
TITLE = 'Paper I and the technical report, bibliography: the title of Paper III (2026-12-21)'
INTRO = ("Paper I v5 and the technical report read paper1_v2/refs.bib (standalone.py copies it into each). The key "
         "paperIIb is kept on purpose for Paper III, since readers see only the title. The title in the entry is the "
         "pre-rename one. This suggestion syncs it with Paper III's title page.")
HUNKS = [
    dict(id='1', title='Paper III title',
         old=r'''  title  = {One time per channel: how lateral charge spreading biases track angles in micro-{TPC} readouts},
  note   = {In preparation}}''',
         new=r'''  title  = {One time per channel: how lateral charge spreading biases track angles in micro-{TPC} readouts, measured},
  note   = {Companion paper, in preparation}}''',
         note="Title from papers/tpc_mixing_review/main.tex:33. Note made the same as paperII's. The key stays "
              "paperIIb (papers/README.md, 'Names', 2026-12-18). After applying, run papers/standalone.py so the "
              "copies in paper1_v5/refs.bib and paper1_techreport/refs.bib follow. Paper II's own refs.bib has the "
              "same stale title (audit crosspaper 1e); that file belongs to the Paper II review files."),
]
