"""Build the review files of one section of Paper I from a spec.

    .venv/bin/python papers/paper1_trim/build_review.py papers/paper1_trim/specs/s10.py

A spec is a Python file with TARGET (a path relative to papers/), OUT (base name), TITLE, INTRO and HUNKS. Each hunk
is a dict with `id`, `title`, `note`, and the old text given either as `old` (exact) or as `start` and `end` (the first
and the last words of the old text, each found exactly once in the target; the old text runs from the start of
`start` to the end of `end`). The new text is `new`, or `subs`, a list of (from, to) replacements made in the old text.

It writes, in papers/paper1_trim/:
    <OUT>.review.json     the hunks, for the Review view of Claude Hub (format claude-hub-review/1)
    <OUT>_proposed.tex    the section with every hunk applied (notes as %%S comment lines)
    <OUT>_diff.html       the word-by-word diff page (make_diff.py)
An existing review file keeps its decisions (status, final, comment, applied) for hunks whose old and new text are
unchanged.
"""
import importlib.util
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PAPERS = HERE.parent
sys.path.insert(0, str(HERE))
import make_diff  # noqa: E402

KEEP = ('status', 'final', 'comment', 'applied', 'appliedText', 'appliedBefore', 'appliedAfter')


def load(path):
    spec = importlib.util.spec_from_file_location('spec', path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def old_text(tex, h):
    if 'old' in h:
        old = h['old']
    else:
        assert tex.count(h['start']) == 1, (h['id'], 'start found', tex.count(h['start']))
        a = tex.index(h['start'])
        b = tex.index(h['end'], a)
        assert tex.count(h['end'], a) >= 1
        old = tex[a:b + len(h['end'])]
    assert tex.count(old) == 1, (h['id'], 'old found', tex.count(old))
    return old


def display(text):
    out, _ = make_diff.readable(text)
    return out.replace('@@FLOAT@@ ', '').replace('@@ROW@@ ', '').replace('@@H2@@ ', '').replace('@@H3@@ ', '')


def note_position(tex, pos):
    """Where the note line of a hunk at `pos` goes: the start of its line, or before the float that contains it."""
    for env in ('figure', 'table'):
        a = tex.rfind('\\begin{%s}' % env, 0, pos)
        if a >= 0 and tex.find('\\end{%s}' % env, a) > pos:
            pos = a
    return tex.rfind('\n', 0, pos) + 1


def main():
    spec = load(sys.argv[1])
    target = PAPERS / spec.TARGET
    tex = target.read_text()
    out_json = HERE / f'{spec.OUT}.review.json'
    previous = {}
    if out_json.exists():
        previous = {h['id']: h for h in json.loads(out_json.read_text()).get('hunks', [])}
        done = [i for i, h in previous.items() if h.get('applied')]
        if done:    # the target already holds these hunks, so their old text is gone and a rebuild would lose them
            sys.exit(f"{out_json.name}: hunks {', '.join(done)} are applied to the target. Not rebuilt.")
    hunks = []
    for h in spec.HUNKS:
        old = old_text(tex, h)
        new = h.get('new')
        if new is None:
            new = old
            for a, b in h['subs']:
                assert new.count(a) == 1, (h['id'], 'sub found', new.count(a), a[:40])
                new = new.replace(a, b)
        item = dict(id=h['id'], title=h['title'], note=h['note'], old=old, new=new,
                    oldDisplay=display(old), newDisplay=display(new), status='pending')
        was = previous.get(h['id'])
        if was and was.get('old') == old and was.get('new') == new:
            item.update({k: was[k] for k in KEEP if k in was})
        hunks.append(item)
    hunks.sort(key=lambda x: tex.index(x['old']))
    doc = dict(format='claude-hub-review/1', title=spec.TITLE, target='../' + spec.TARGET, intro=spec.INTRO, hunks=hunks)
    out_json.write_text(json.dumps(doc, indent=1, ensure_ascii=False))

    proposed = tex
    for h in reversed(hunks):                       # from the end, so earlier positions stay valid
        a = proposed.index(h['old'])
        proposed = proposed[:a] + h['new'] + proposed[a + len(h['old']):]
        n = note_position(proposed, a)
        proposed = proposed[:n] + f"%%S {h['id']}. {h['title']}: {h['note']}\n" + proposed[n:]
    out_tex = HERE / f'{spec.OUT}_proposed.tex'
    out_tex.write_text(proposed)

    old_r, _ = make_diff.readable(tex)
    new_r, notes = make_diff.readable(proposed)
    page = make_diff.render(make_diff.diff(old_r, new_r), notes, spec.TITLE, make_diff.count(old_r),
                            make_diff.count(new_r), getattr(spec, 'EXTRA', ''))
    (HERE / f'{spec.OUT}_diff.html').write_text(page)
    print(f"{spec.OUT}: {len(hunks)} hunks, {make_diff.count(old_r)} -> {make_diff.count(new_r)} words of running text")


if __name__ == '__main__':
    main()
