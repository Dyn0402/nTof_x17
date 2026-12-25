#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
paths.py -- where this analysis reads and writes, on whichever machine.

No script in this package hard-codes ``/media/dylan/data/x17`` -- **not the
Python and not the shell**.  Everything resolves through here, so moving the
tree (to the desktop, to a condor worker with the data staged elsewhere, to a
Windows drive letter) is one environment variable rather than a sweep of edits.
The only remaining occurrence of the literal is the laptop default below.

Resolution, for each root, in order:

  1. its own environment variable, if set -- explicit, wins everywhere
  2. the laptop default

**Nothing here is created and nothing is silently invented.**  ``root()`` and
``require()`` raise if the path is absent, with the variable name and the path
that was tried in the message.  A script that fails because the data is not
staged should say exactly that, at the top, not fail three functions deep on an
empty glob.  The one exception is :func:`out`, which *does* create -- output
directories are ours to make.

Three resolvers, differing only in what they do about absence, which is the
whole point: :func:`root` raises (an input to read), :func:`out` creates (a
directory to write), :func:`spell` does neither (a path being *named* -- an
argparse default, a module constant some later glob will resolve).

The CERN-side paths are here too, as strings rather than ``Path``.  They are
not mounted on this machine; they exist so that a script that builds an
``rsync``/``xrdcp`` command or a condor job spells them the same way as every
other script.

    python -m sept26_prelim_analysis.paths           # what resolves, and what exists
    python -m sept26_prelim_analysis.paths --path out  # ONE root, for a shell script

The second form is why no chain script spells a path of its own.  A bash chain
resolves its output root by asking this module, so moving the tree is still one
environment variable and not a sweep of edits across the ``.sh`` files too.
"""
from __future__ import annotations

import argparse
import os
import re
import sys
from pathlib import Path

# --------------------------------------------------------------------------- #
# Local roots
# --------------------------------------------------------------------------- #
_DEFAULTS = {
    'X17_ROOT': Path('/media/dylan/data/x17'),
}

#: Every local root: name -> (env var, default, one-line description).
#: Paths relative to X17_ROOT are resolved against whatever it turns out to be.
_ROOTS = {
    'x17':        ('X17_ROOT',        None,                'the data tree'),
    'beam_july':  ('X17_BEAM_JULY',   'beam_july',         'July/August n_TOF campaign'),
    'runs':       ('X17_RUNS',        'beam_july/runs',    'DREAM runs, per run/sub-run'),
    'analysis':   ('X17_ANALYSIS',    'beam_july/analysis', 'staged products pulled from CERN'),
    'out':        ('X17_SEPT26_OUT',  'sept26_prelim',     'THIS analysis writes here'),
    'scint':      ('X17_SCINT_OUT',   'scint_stack',       'the scintillator-stack study (ntof_scint_stack)'),
    'calo':       ('X17_CALO_OUT',    'calorimetry',       'calorimetry + MM dE/dx feasibility (ntof_calorimetry)'),
}


#: The track products the analysis reads, by directory name under the ``out`` root.  Since 2026-11-20 (NTOF_PASS_PLAN
#: P7) these are n_TOF pass 1: ``stage3_pass1`` = the analysis view of pass-1 stage 3 (v(t) angles under the plain
#: names; rerun/ntof/stage3/vt_view.py) and ``reco_pass1`` = its canonical stage 2 merged per sub-run and arm
#: (reco_tree.py), both links into $WORK_DATA/ntof_pass1/.  The retired chains: X17_STAGE3=stage3_fullpass
#: X17_RECO=reco_fullpass (production) or stage3_is2_v2 / fullpass_is2_v2.
STAGE3 = os.environ.get('X17_STAGE3', 'stage3_pass1')
RECO = os.environ.get('X17_RECO', 'reco_pass1')


def spell(name: str = 'x17', *parts: str) -> Path:
    """Where a root resolves to, joined with ``parts`` -- created nor checked.

    The three resolvers differ only in what they do about absence, and the
    difference is the whole point:

    ``root``   an input this process is about to READ.  Raises, naming the
               variable that would fix it.
    ``out``    a directory this process is about to WRITE.  Creates it.
    ``spell``  a path being NAMED -- an argparse default, a module constant
               that some later glob will resolve.  Creating a directory there
               would be a lie about what has been produced, and raising at
               import time would be premature: the caller may never use it.

    >>> spell('out', 'fullpass', 'run_145')        # doctest: +SKIP
    PosixPath('/media/dylan/data/x17/sept26_prelim/fullpass/run_145')
    """
    try:
        env, rel, _ = _ROOTS[name]
    except KeyError:
        raise KeyError(f'unknown root {name!r}; known: {", ".join(_ROOTS)}') from None

    override = os.environ.get(env)
    if override:
        p = Path(override).expanduser()
    elif rel is None:
        p = _DEFAULTS[env]
    else:
        p = spell('x17') / rel
    return p.joinpath(*parts)


def root(name: str = 'x17') -> Path:
    """Resolve one root, or raise saying which variable would fix it.

    >>> root('out')                    # doctest: +SKIP
    PosixPath('/media/dylan/data/x17/sept26_prelim')
    """
    p = spell(name)
    if not p.is_dir():
        env, _, what = _ROOTS[name]
        raise FileNotFoundError(
            f'{name} root ({what}) does not exist: {p}\n'
            f'  set ${env} to point at it, or stage the tree there.')
    return p


def require(path, what: str = '') -> Path:
    """Return ``path`` if it exists, else raise naming what was wanted.

    Use at the top of a script for every input it cannot run without, so a
    missing stage-1 product is one clear line and not a confusing empty result
    forty seconds in.
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(
            f'missing {what or "input"}: {p}\n'
            f'  nothing in this package creates it -- see STATUS.md "Resume here".')
    return p


def out(*parts: str) -> Path:
    """A directory under the analysis output root, created if needed.

    The one function here that creates.  Output directories are ours; input
    trees are not.
    """
    p = spell('out', *parts)
    p.mkdir(parents=True, exist_ok=True)
    return p


def figures(stage: str) -> Path:
    """``<out>/<stage>/figures`` -- where a stage's PNG+CSV pairs go."""
    return out(stage, 'figures')


# --------------------------------------------------------------------------- #
# The n_TOF slims of one sub-run -- ALL of them
# --------------------------------------------------------------------------- #
#: ``slim.py::write`` names one file per (DREAM sub-run x n_TOF run) segment.
_SLIM_RE = re.compile(r'^ntof_hits_(run_\d+)_(.+)_(\d+)\.root$')


def slim_dir() -> Path:
    """The directory of exported n_TOF hit tables to READ (``ntof_hits_<run>_<subrun>.parquet``).

    ``<out>/slim`` was exported before 2026-11-22 and holds only the FIRST n_TOF run of the 77 sub-runs that span
    two (14.2 % of all production triggers have no scintillator hit there).  The complete export is
    ``$WORK_DATA/ntof_pass1/context_r2/slim``.  ``$X17_SLIM`` overrides; ``<out>/slim`` is the fallback, with a warning.
    """
    env = os.environ.get('X17_SLIM')
    if env:
        return Path(env).expanduser()
    p = Path(os.environ.get('WORK_DATA', '/media/ucla/work')) / 'ntof_pass1' / 'context_r2' / 'slim'
    if p.is_dir():
        return p
    print(f'paths.slim_dir: {p} not found, reading the old export (77 sub-runs incomplete)', file=sys.stderr)
    return spell('out', 'slim')


def slim_ntof_run(path) -> int:
    """The n_TOF run number of one slim file, from its name."""
    m = _SLIM_RE.match(Path(path).name)
    if not m:
        raise ValueError(f'not a slim file name (ntof_hits_<run>_<subrun>_<ntof run>.root): {path}')
    return int(m.group(3))


def slim_files(run: str, subrun: str, runs_root=None) -> list[Path]:
    """Every n_TOF slim ROOT file of one DREAM sub-run, sorted by n_TOF run.

    A sub-run that spans two (or three) n_TOF runs has one slim per n_TOF run, and
    readers must take them all: 77 of the 293 production sub-runs do, and reading
    only the first left 14.7 % of the pass-1 tracks with no time since the flash
    (tracking audit 2026-11-22, finding 12).  An empty list if there is none; the
    caller decides whether that is an error.  ``runs_root`` defaults to the
    ``runs`` root (``$X17_RUNS``).
    """
    base = Path(runs_root) if runs_root else root('runs')
    d = base / run / subrun / 'ntof_hits'
    return sorted(d.glob('ntof_hits_*.root'), key=slim_ntof_run)


def concat_slim(parts, where: str = '', id_col: str = 'eventId',
                unique_within: bool = False):
    """Concatenate per-file slim frames ``[(ntof_run, DataFrame), ...]``.

    Adds an ``ntof_run`` column (int32): ``bunch`` restarts at 1 in every n_TOF
    run, so a per-bunch key is (ntof_run, bunch).  No time needs offsetting: each
    segment's ``t_pred_ns``, ``tof`` and ``dt_ns`` are flash-referenced on its own
    fitted clock.  Raises if an event id is in two files (each DREAM burst joins
    at most one n_TOF run, so they must be disjoint; verified on all 77 two-file
    sub-runs), and with ``unique_within`` also if one file repeats an id (one row
    per trigger, as in the ``events`` tree).  Tracking audit 2026-11-22, finding 12.
    """
    import numpy as np
    import pandas as pd
    parts = list(parts)
    if not parts:
        raise ValueError(f'no slim frames to concatenate{" for " + where if where else ""}')
    ids = []
    for n, d in parts:
        u = np.unique(d[id_col].to_numpy())
        if unique_within and len(u) != len(d):
            raise ValueError(f'{where}: n_TOF run {n} repeats {len(d) - len(u)} {id_col}(s) in one slim')
        ids.append(u)
    allid = np.concatenate(ids)
    n_dup = len(allid) - len(np.unique(allid))
    if n_dup:
        raise ValueError(f'{where}: {n_dup} {id_col}(s) appear in two slim files '
                         f'(n_TOF runs {[n for n, _ in parts]}) -- the segments overlap')
    out = pd.concat([d.assign(ntof_run=np.int32(n)) for n, d in parts], ignore_index=True)
    out['ntof_run'] = out['ntof_run'].astype('int32')
    return out


def read_slim_tree(run: str, subrun: str, tree: str, columns, runs_root=None,
                   library: str = 'pd', unique_within: bool = False):
    """One tree of every slim of a sub-run, concatenated (:func:`concat_slim`).

    ``library='np'`` returns a dict of numpy arrays, like uproot's, with
    ``ntof_run`` added.  Raises FileNotFoundError if the sub-run has no slim.
    """
    import uproot
    files = slim_files(run, subrun, runs_root)
    if not files:
        base = Path(runs_root) if runs_root else spell('runs')
        raise FileNotFoundError(f'no slim n_TOF file under {base / run / subrun / "ntof_hits"}')
    parts = []
    for f in files:
        with uproot.open(f) as fh:
            parts.append((slim_ntof_run(f), fh[tree].arrays(list(columns), library='pd')))
    d = concat_slim(parts, where=f'{run}/{subrun} {tree}', unique_within=unique_within)
    if library == 'np':
        return {c: d[c].to_numpy() for c in d.columns}
    return d


# --------------------------------------------------------------------------- #
# CERN-side paths -- strings, not Paths: not mounted here
# --------------------------------------------------------------------------- #
#: DREAM runs, sub-runs, waveforms and the n_TOF slim products.
EOS_JULY = os.environ.get(
    'X17_EOS_JULY', '/eos/experiment/ntof/data/x17/july_beam')
#: n_TOF official processing output, one flat ``run<N>.root`` per run.
EOS_NTOF_DONE = os.environ.get(
    'X17_EOS_NTOF_DONE', '/eos/experiment/ntof/processing/official/done')
#: User space -- 2 TB, and where campaign products belong.  AFS work is nearly
#: full (~26 GB free of 100 GB), so nothing large goes there.  See STATUS.md C2.
EOS_USER = os.environ.get('X17_EOS_USER', '/eos/user/d/dneff')

#: ssh target.  GSSAPI, so it needs a live ticket (``kinit dneff@CERN.CH``).
LXPLUS = os.environ.get('X17_LXPLUS', 'lxplus')


def eos_slim(run: str, subrun: str) -> str:
    """The n_TOF slim directory for one sub-run, on EOS.

    ``run`` is the DREAM run (``run_145``), ``subrun`` the sub-run name
    (``stat090_0000``).  The ROOT file inside is
    ``ntof_hits_<run>_<subrun>_<ntof run>.root`` -- the n_TOF run number is not
    derivable from the DREAM one, so glob for it rather than building it.
    """
    return f'{EOS_JULY}/runs/{run}/{subrun}/ntof_hits'


def eos_subrun(run: str, subrun: str, kind: str = '') -> str:
    """One sub-run on EOS; ``kind`` is ``decoded_root``, ``combined_hits_root``,
    ``hits_root``, ``raw_daq_data`` or ``''`` for the sub-run directory."""
    base = f'{EOS_JULY}/runs/{run}/{subrun}'
    return f'{base}/{kind}' if kind else base


def _cli(argv=None) -> int:
    """The command line: a report by default, one resolved path on request."""
    ap = argparse.ArgumentParser(
        prog='python -m sept26_prelim_analysis.paths',
        description='Resolve the roots this analysis reads and writes.')
    ap.add_argument(
        '--path', metavar='ROOT', choices=sorted(_ROOTS),
        help='print ONE resolved root and exit, nothing else on stdout -- the '
             'entry point for shell scripts, so a chain spells a path the same '
             'way the Python does.  "out" is created; an input root is not, and '
             'a missing one is one line on stderr and a non-zero exit.  '
             f'One of: {", ".join(sorted(_ROOTS))}.')
    a = ap.parse_args(argv)

    if a.path:
        try:
            print(out() if a.path == 'out' else root(a.path))
        except OSError as exc:
            if isinstance(exc, FileNotFoundError) and a.path != 'out':
                # root() already names the variable and the path it tried.
                print(exc, file=sys.stderr)
            else:
                # `out` creates, so it is where an unwritable or nonexistent
                # parent surfaces.  One line, not a traceback: the shell caller
                # is about to exit on our status anyway.
                env = _ROOTS[a.path][0]
                print(f'cannot use the {a.path} root: {exc}\n'
                      f'  set ${env} (or $X17_ROOT) to somewhere that exists '
                      f'and is writable.', file=sys.stderr)
            return 1
        return 0

    print('local roots')
    for name, (env, rel, what) in _ROOTS.items():
        mark, detail = 'OK     ', ''
        try:
            p = root(name)
        except FileNotFoundError as exc:
            mark, p = 'MISSING', str(exc).splitlines()[0].split(': ', 1)[-1]
        if os.environ.get(env):
            detail = f'  (${env})'
        print(f'  {name:<10} {mark} {p}{detail}')
        print(f'  {"":<10}         {what}')
    print('\noutput root (created on use)')
    print(f'  out()      {out()}')
    print('\nCERN-side (not mounted here)')
    for k, v in (('EOS_JULY', EOS_JULY), ('EOS_NTOF_DONE', EOS_NTOF_DONE),
                 ('EOS_USER', EOS_USER), ('LXPLUS', LXPLUS)):
        print(f'  {k:<14} {v}')
    return 0


if __name__ == '__main__':
    raise SystemExit(_cli())
