#!/usr/bin/env python3
"""ntof_recipe.py -- the reconstruction configuration of each n_TOF pass, per chamber.

Pass 2 is pass 1 plus the switches adopted from the phase-4 test campaign (rerun/ntof/improve/phase4/results/
report.html; Dylan, 2026-12-01):

    floor30   seed.SIG_FLOOR_LOCAL_MM = 30      the seeding floor judged within 30 mm (roadmap 4.12)   A, C
    t0prior   reco.TWO_TRACK_T0_PRIOR = True    the t0 prior on split children (4.3)                   A, C, D
    headon    wft_beam.HEADON_RESCUE_BEAM       the head-on rescue (4.5)                               A, C, D
    ringing   deflect_hits                      the ringing correction of the waveforms (4.10)         A, C
    reco.STORE_PROFILES = True                  the depth profile of each candidate (4.11; no fit changes)

floor30 is off on D (Dylan, 2026-12-02): run with headon and t0prior, it costs D ~150 wall-confirmed events at
16-75 ms net (adopt1 D +425 vs adopt2 D +276 against ref; results/d_gates.csv), its gains overlapping headon's.

Not adopted: seedrank (4.4, no change after 16 ms), tctol (4.1, removes 2-3 % of real late tracks; stage 3 keeps the
flag xy_time_ok), osc (4.9, D loses wall-confirmed events).  Chamber B was not in the test campaign and stays on
pass 1.

The wft constants are set through wft.diag.recipe, which records them as the dataset's recipe and not as diagnostic
overrides.  They are NOT module defaults of wft, because the bench must not get them: the bench bundles carry a t0
pin, so the t0 prior would act on bench split children, and the bench seeder refuses the local floor.  Every driver
that reconstructs n_TOF data or its simulation with ntof_tracking.wft_beam must call ``install`` (ntof_reco.py does;
the Geant4 digitisation must too, with ringing off: CAMPAIGN.md section 10).
"""
PASS1 = dict(wft={}, headon_rescue=False, ringing='none')
_PASS2 = dict(wft={'seed.SIG_FLOOR_LOCAL_MM': 30.0, 'reco.TWO_TRACK_T0_PRIOR': True, 'reco.STORE_PROFILES': True},
              headon_rescue=True)
RECIPES = {
    'pass1': {arm: dict(PASS1) for arm in 'ABCD'},
    'pass2': {'A': dict(_PASS2, ringing='deflect_hits'), 'C': dict(_PASS2, ringing='deflect_hits'),
              'D': dict(_PASS2, wft={k: v for k, v in _PASS2['wft'].items() if k != 'seed.SIG_FLOOR_LOCAL_MM'},
                        ringing='none'),
              'B': dict(PASS1)},
}
DEFAULT = 'pass2'


def settings(arm: str, name: str = DEFAULT) -> dict:
    """{'name', 'wft', 'headon_rescue', 'ringing'} of chamber ``arm`` under recipe ``name``."""
    if name not in RECIPES:
        raise KeyError(f'unknown n_TOF recipe {name!r}; known: {sorted(RECIPES)}')
    r = RECIPES[name][arm]
    eff = 'pass1' if r == PASS1 else name          # B under pass2 is pass 1: say so in the record
    return dict(name=f'ntof_{eff}', wft=dict(r['wft']), headon_rescue=bool(r['headon_rescue']), ringing=r['ringing'])


def install(arm: str, name: str = DEFAULT, headon_rescue=None) -> dict:
    """Apply the wft constants and the head-on rescue of the recipe in this process (and, through wft.diag.recipe, in
    its workers).  ``headon_rescue`` overrides the recipe's value (a study).  Returns ``settings`` as applied; the
    ringing correction is installed by the caller, which owns the hits and the waveforms."""
    import wft.model, wft.seed, wft.io, wft.reco  # noqa: E401,F401
    from wft import diag
    from ntof_tracking import wft_beam as wb
    s = settings(arm, name)
    if s['wft']:
        diag.recipe(s['name'], s['wft'])
    if headon_rescue is not None:
        s['headon_rescue'] = bool(headon_rescue)
    wb.HEADON_RESCUE_BEAM = s['headon_rescue']
    return s
