"""Make Paper I v5 and its technical report self-contained, so that each folder can be its own Overleaf project.

In the repo the two documents share files across folders: the figures of papers/paper1_v2/figures/, the bibliography
papers/paper1_v2/refs.bib, the acknowledgements (one file, papers/paper1_techreport/sections/acknowledgements.tex),
and each other's labels through xr (the .aux of the other document). An Overleaf project sees only its own folder.
This script copies into each folder what it needs:

    figures/<name>.pdf          every figure the document includes, from paper1_v2/figures/
    refs.bib                    from paper1_v2/refs.bib
    local.bib                   (report only) from paper1_v5/local.bib
    sections/acknowledgements.tex (v5 only) from the report
    xref_<other>.aux            the other document's main.aux, so \\externaldocument finds its labels

The tex files try the repo path first and fall back to the copy, so local builds keep reading the masters.
The copies are generated: edit the masters, then run this before `overleaf.sh push`:

    .venv/bin/python papers/standalone.py          # both documents (build both first, so the .aux are current)
"""
import re
import shutil
from pathlib import Path

PAPERS = Path(__file__).resolve().parent
FIG_SRC = PAPERS / 'paper1_v2' / 'figures'
DOCS = {'paper1_v5': 'paper1_techreport', 'paper1_techreport': 'paper1_v5'}
INC = re.compile(r'\\(?:includegraphics|figorbox)(?:\[[^\]]*\])?\{([^}#]+)\}')


def used_figures(doc: Path):
    names = set()
    for tex in [doc / 'main.tex', *sorted((doc / 'sections').glob('*.tex'))]:
        for line in tex.read_text().splitlines():
            if line.lstrip().startswith('%'):
                continue
            names.update(INC.findall(line))
    return sorted(names)


def copy(src: Path, dst: Path):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if not dst.exists() or dst.read_bytes() != src.read_bytes():
        shutil.copyfile(src, dst)
        return 1
    return 0


def main():
    for name, other in DOCS.items():
        doc = PAPERS / name
        n_fig = changed = 0
        wanted = set()
        for f in used_figures(doc):
            src = FIG_SRC / (f if Path(f).suffix else f + '.pdf')
            if src.exists():
                wanted.add(src.name)
                changed += copy(src, doc / 'figures' / src.name)
                n_fig += 1
        for stale in (doc / 'figures').glob('*'):
            if stale.name not in wanted:
                stale.unlink()
                changed += 1
        changed += copy(PAPERS / 'paper1_v2' / 'refs.bib', doc / 'refs.bib')
        if name == 'paper1_techreport':
            changed += copy(PAPERS / 'paper1_v5' / 'local.bib', doc / 'local.bib')
        else:
            changed += copy(PAPERS / 'paper1_techreport' / 'sections' / 'acknowledgements.tex',
                            doc / 'sections' / 'acknowledgements.tex')
        aux = PAPERS / other / 'main.aux'
        if aux.exists():
            changed += copy(aux, doc / f'xref_{other}.aux')
        else:
            print(f'  {other}/main.aux missing: build {other} first')
        print(f'{name}: {n_fig} figures; {changed} files written or removed')


if __name__ == '__main__':
    main()
