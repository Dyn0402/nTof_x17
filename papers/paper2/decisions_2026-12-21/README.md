# Paper II: the open decisions (page of 2026-12-21)

Dylan reads the background of the 12 open decisions and records his answers here:
<https://claude.ai/artifact/39z7pcvRAXYD7bQLFUZobc> (private artifact of the Claude account of this session). Unpublished results; Paper I and
the technical report are under the publication block, so the page stays private.

- `content.py`: the text of each decision. The ids and option values are the database keys; do not rename them.
- `template.html`, `make_page.py`: layout, figures and assembly. `../../../.venv/bin/python make_page.py` writes `index.html`.
- `index.html`: the same page as a local file. It keeps answers in the browser only; "Copy my answers" gives them as text.

**Reading the answers:** `db_list` (claude-artifacts server), slug `11736d6d-a07b-4839-8097-de63c710c6ff`, collection `decisions`. One
document per decision: `choice`, `choiceLabel`, `note`, `at`. `unclear` means that he has a question, not a decision. A missing document
means no answer; do not take the recommendation for it. When he says he is done, write the answers in `DECISIONS.md` here and apply them.

To update the page, publish `index.html` to the same slug with the live `base_version`. The answers stay.
