# Paper II: the open decisions (page of 2026-12-21)

Dylan reads the background of the 12 open decisions and records his answers here:
<https://claude.ai/artifact/P7cGNkSEPFxiWtdQanKSji> (private artifact of the Claude account of this session). Unpublished results; Paper I and
the technical report are under the publication block, so the page stays private.

**Republished 2026-12-26** on Dylan's main Claude account, because the first page (`39z7pcvRAXYD7bQLFUZobc`) is on another account and cannot be
read from here. New: a figure for every decision (`figs_extra.py`), an overview with an Accept button per question, and the state of 26 December
(Section 2 of Paper I is done; the Paper I changes are also cards on the Writing page: `sjknaj` footprint, `mjdh6r` numbers; close them when applied).

- `content.py`: the text of each decision. The ids and option values are the database keys; do not rename them.
- `template.html`, `make_page.py`: layout, figures and assembly. `../../../.venv/bin/python make_page.py` writes `index.html`.
- `index.html`: the same page as a local file. It keeps answers in the browser only; "Copy my answers" gives them as text.

**Reading the answers:** `db_list` (claude-artifacts server), slug `b3153efb-3d63-4a65-958a-f372f5bac931`, collection `decisions`. One
document per decision: `choice`, `choiceLabel`, `note`, `at`. `unclear` means that he has a question, not a decision. A missing document
means no answer; do not take the recommendation for it. When he says he is done, write the answers in `DECISIONS.md` here and apply them.

To update the page, publish `index.html` to the same slug with the live `base_version`. The answers stay.
