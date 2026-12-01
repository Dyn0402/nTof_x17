#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
wft_beam.py -- run the waveform-first reconstruction (`wft/`) on a BEAM run.

PRELIMINARY implementation of PLAN_08 phases 1-2, deliberately minimal: enough
to produce a first run_79 track table that can be joined to the n_TOF
scintillators and checked end to end. It is NOT the calibrated production
chain -- see the caveats in `RUN79_PRELIM_*.md` and PLAN_08 §6 for what a real
in-situ calibration still owes.

Everything beam-specific lives here rather than in `wft/` so that the bench
package keeps its validated behaviour bit-for-bit (and so that concurrent work
on `wft/` does not collide with this).

Three pieces:

  BeamConfig          duck-types the `qa_config` config object that `wft.io`
                      and `wft.reco` consume (paths, FEUs, detector name).
  seeds_from_hits_beam  beam-appropriate seeding: the bench spark veto (50
                      hits/event) would throw away most of run_79, where the
                      median event has tens of hits per plane.
  reconstruct_subrun  per-file-tag streaming driver. The bench driver loads the
                      whole sub-run's hits in one DataFrame; here that is ~32 M
                      hits, so hits and waveforms are handled tag by tag.

Usage:
    python -m ntof_tracking.wft_beam bundle --det A
    python -m ntof_tracking.wft_beam reco   --det A --tags 4 --jobs 6
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from dataclasses import dataclass, field
from typing import Dict, List, Optional

# Pin BLAS to one thread per process, BEFORE numpy is imported (the thread pool
# is sized at import and inherited by the forked workers). The fit is already
# parallel over events, so a threaded BLAS inside each worker only oversubscribes:
# measured here, 6 workers x 8 OpenBLAS threads put 48 runnable threads on 8
# cores, drove the load average to ~39, and made the run SLOWER, not faster.
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
           'NUMEXPR_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ.setdefault(_v, '1')

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

# Overridable so the same driver runs on other hosts (e.g. the desktop, where
# the data lives under /media/ucla/x17match/) without editing this table.
BEAM_BASE = os.environ.get('WFT_BEAM_BASE',
                           '/media/dylan/data/x17/beam_july/runs/')
ANALYSIS_BASE = os.environ.get('WFT_BEAM_ANALYSIS',
                               '/media/dylan/data/x17/beam_july/analysis/wft/')
BENCH_ANALYSIS = os.environ.get('WFT_BENCH_ANALYSIS',
                                '/media/dylan/data/x17/cosmic_bench/Analysis/')

# beam arm -> (bench detector, FEU x, FEU y, bench bundle to seed from).
# Same table as mx_june_wft/bench/framing_compare.py, plus the bundle chosen in
# mx_june_wft/HANDOFF_2026-07-30.md's fleet status table.
BEAM_DETS = {
    'A': dict(bench='mx17_3', feu_x=3, feu_y=4,
              # r06 (2026-08-19): c2 slaved to 0.6*c1. calib_bundle_lp2 carried
              # c2/c1 = 1.14 -- an inverted ladder, physically impossible, since
              # the +-2 strip is reached only through the +-1.
              bundle=BENCH_ANALYSIS + 'mx17_det3_saturday_scan_6-27-26/'
                     'long_run_resist_490V_drift_1000V/mx17_3/wft/calib_bundle_r06',
              gap_mm=27.9),
    'B': dict(bench='mx17_2', feu_x=5, feu_y=6,
              # NB the bench key here is o22_long_det2 (`longer_run`), NOT
              # g_det2 (`long_run`) -- that collision is what hid det2's
              # inversion for two days. lp carried c2/c1 = 1.53.
              bundle=BENCH_ANALYSIS + 'mx17_det2_det3_overnight_6-22-26/'
                     'longer_run/mx17_2/wft/calib_bundle_r06',
              gap_mm=30.5),
    'C': dict(bench='mx17_6', feu_x=7, feu_y=8,
              # NOT moved to r06: det6's lp bundle is already physical
              # (c2/c1 = 0.82), so there is nothing to correct here.
              bundle=BENCH_ANALYSIS + 'mx17_det6_det7_overnight_6-26-26/'
                     'long_run/mx17_6/wft/calib_bundle_lp',
              gap_mm=30.0),
    'D': dict(bench='mx17_7', feu_x=1, feu_y=2,
              # calib_bundle_lp superseded det7's v36 in the 7-31 fleet rollout;
              # r06 supersedes lp in turn -- lp carried c2/c1 = 1.75, the worst
              # inversion in the fleet.
              bundle=BENCH_ANALYSIS + 'mx17_det6_det7_overnight_6-26-26/'
                     'long_run/mx17_7/wft/calib_bundle_r06',
              gap_mm=30.0),
}

# Drift velocity for run_79's Ar/iC4H10 90/10 at 233 V/cm, CERN 720.8 Torr.
# Magboltz clean-gas value from mx_july_beam_qa/DRIFT_WINDOW_ANALYSIS.md §1.
# THIS IS A PREDICTION, NOT A MEASUREMENT: the angle scale is proportional to
# 1/v, and B/C/D breathed ~0.8 % H2O on 07-19 which would cost them ~20 %.
# PLAN_08 §6.3 (column-endpoint + Magboltz) is how it gets measured.
V_DRIFT_MAGBOLTZ = 42.6
# per-arm prior: A was the dry one on 07-19, B/C/D were wet
V_DRIFT_PRIOR = {'A': 42.6, 'B': 34.0, 'C': 34.0, 'D': 36.0}

# run_79 DREAM: 12-bit ADC (hard rail 4095) on a ~330 ADC pedestal.
SAT_ADC_BEAM = 3700.0


# --------------------------------------------------------------------- config
@dataclass
class BeamConfig:
    """The subset of the qa_config interface that wft actually consumes."""
    KEY: str
    RUN: str
    SUB_RUN: str
    DET_NAME: str
    MX17_FEU_X: int
    MX17_FEU_Y: int
    BASE_PATH: str = BEAM_BASE
    MAP_CSV_PATH: str = os.path.join(REPO, 'mx17_m1_map.csv')
    OUT_BASE: str = ''
    file_tags: Optional[List[str]] = None      # None = all tags in the sub-run
    HITS_DIR: str = 'combined_hits_root'       # hits generation (rerun/inputs.py convention: staged under this name)
    conditions: Dict[str, object] = field(default_factory=dict)

    def __post_init__(self):
        self.MX17_FEUS = [self.MX17_FEU_X, self.MX17_FEU_Y]
        if not self.OUT_BASE:
            self.OUT_BASE = os.path.join(ANALYSIS_BASE, self.RUN, self.SUB_RUN,
                                         self.DET_NAME)

    @property
    def run_config_path(self):
        return f'{self.BASE_PATH}{self.RUN}/run_config.json'

    @property
    def combined_hits_dir(self):
        return f'{self.BASE_PATH}{self.RUN}/{self.SUB_RUN}/{self.HITS_DIR}/'

    def out_dir(self, *parts):
        d = os.path.join(self.OUT_BASE, *parts)
        os.makedirs(d, exist_ok=True)
        return d


def beam_config(arm: str, run: str = 'run_79', sub_run: str = 'stat090_0000',
                n_tags: Optional[int] = None) -> BeamConfig:
    d = BEAM_DETS[arm]
    with open(f'{BEAM_BASE}{run}/run_config.json') as f:
        rc = json.load(f)
    daq = rc['dream_daq_info']
    cfg = BeamConfig(KEY=f'{run}_{sub_run}_mx17_{arm}', RUN=run, SUB_RUN=sub_run,
                     DET_NAME=f'mx17_{arm}',
                     MX17_FEU_X=d['feu_x'], MX17_FEU_Y=d['feu_y'],
                     conditions=dict(run=run, sub_run=sub_run,
                                     gas=rc.get('gas'),
                                     sample_ns=float(daq['sample_period']),
                                     n_samples=int(daq['n_samples_per_waveform']),
                                     latency=int(daq['latency'])))
    if n_tags:
        cfg.file_tags = subrun_tags(cfg)[:n_tags]
    return cfg


def subrun_tags(cfg: BeamConfig) -> List[str]:
    """The '<date>_<time>_<idx>' tags of the sub-run, in order."""
    from wft import io as wio
    fx = wio.subrun_files(cfg.BASE_PATH, cfg.RUN, cfg.SUB_RUN, cfg.MX17_FEU_X)
    return sorted({wio.file_tag(f) for f in fx})


def hits_file_for_tag(cfg: BeamConfig, tag: str) -> Optional[str]:
    hits = glob.glob(os.path.join(cfg.combined_hits_dir, f'*{tag}*.root'))
    return hits[0] if hits else None


# ----------------------------------------------------------------- allowlist
ALLOWLIST_SCHEMA = 'sept26_prelim/allowlist/1'


def load_allowlist(path: str, arm: str) -> Dict[str, set]:
    """One arm's slice of a stage-2 allowlist: ``{file tag: {event ids}}``.

    Written by `sept26_prelim_analysis/allowlist.py` from the stage-1 class
    table -- which events, in which arms, are worth the fit.  This reader is
    deliberately a dozen lines and imports nothing: it runs on a condor worker,
    which gets `code.tar.gz` (wft + ntof_tracking + common) and not the
    analysis package.

    An arm that appears nowhere in the document raises rather than returning
    ``{}``.  Empty means "fit nothing", and a typo'd arm silently producing an
    empty output table is the failure this exists to prevent.
    """
    with open(path) as f:
        doc = json.load(f)
    if doc.get('schema') != ALLOWLIST_SCHEMA:
        raise ValueError(f'{path}: schema {doc.get("schema")!r}, '
                         f'expected {ALLOWLIST_SCHEMA!r}')
    if arm not in doc['events']:
        raise KeyError(f'{path}: no entry for arm {arm!r} '
                       f'(has {sorted(doc["events"])}). An allowlist with no '
                       f'rows for this arm means the selection never chose it '
                       f'-- do not run the job rather than run it empty.')
    return {tag: set(int(e) for e in ids)
            for tag, ids in doc['events'][arm].items()}


def allowlist_header(path: str) -> dict:
    """The allowlist's policy/provenance header, for the reco sidecar.

    The events fitted are only interpretable next to the rule that chose them
    (which classes, which prescale, which salt), so the rule travels into
    ``.meta.json`` with the table.
    """
    with open(path) as f:
        doc = json.load(f)
    return {k: doc.get(k) for k in
            ('schema', 'run', 'subrun', 'built', 'source', 'policy', 'counts')}


# --------------------------------------------------------------------- bundle
def make_bundle(arm: str, out: Optional[str] = None, v_drift: Optional[float] = None,
                run: str = 'run_79', sub_run: str = 'stat090_0000',
                keep_t0_prior: bool = False) -> str:
    """Seed a beam bundle from the bench bundle.

    What transfers (PLAN_08 §2): the impulse template and the resistive-strip
    sharing kernel -- hardware properties of the same chambers. What does not:
    v_drift, the diffusion pair, and the DAQ constants. This routine transfers
    the first group verbatim, replaces the DAQ constants with the beam run's,
    and puts a PRIOR (not a measurement) in v_drift; sigma_p0/Dp are left at
    the bench values, which is the largest un-validated assumption in this
    chain.

    ALSO dropped: `t0_abs` and `t0_prior_sigma`. Those are an ABSOLUTE arrival
    time in the readout window, measured on the bench against its scintillator
    trigger and its DAQ latency -- a property of the trigger, not of the
    chamber. A beam run is triggered by n_TOF, so the bench table is a wrong
    answer stated to +-5 ns, which at sigma = 5 is effectively a hard pin.
    This matters because it is SILENT: it arrived only when the fleet moved to
    the *_t0p bundles (r06 derives from calib_bundle_lp2_t0p), so a beam re-run
    that changes nothing but the kernel would have quietly also acquired a
    bench clock. Measured on run_145 tag 004: with the prior the fitted t0
    sits at 236 +- 80 ns, pulled onto the bench's per-bin table (222-305);
    without it the free fit medians 30 ns. Pass keep_t0_prior=True only once
    an in-situ t0 calibration for THIS run exists.
    """
    from wft.calib import CalibrationBundle
    d = BEAM_DETS[arm]
    cal = CalibrationBundle.load(d['bundle'])
    dropped_t0 = None
    if getattr(cal, 'bow', None):
        # the bench bow block is a property of the bench mounting (FB): never transferred to n_TOF
        cal.provenance = dict(cal.provenance, dropped_bow=cal.bow.get('source_row', 'bench'))
        cal.bow = {}
    # FA/F9: the bench v map and the bench rigid tilt w0 (per mounting, M3-referenced) never transfer to n_TOF either;
    # kw stays (the in-situ recipe re-measures it, ntof_cosmics insitu_calib)
    if getattr(cal, 'v_map', None) or any(abs(v) > 0 for v in (cal.w0 or {}).values()):
        cal.provenance = dict(cal.provenance, dropped_v_map=bool(cal.v_map), dropped_w0=dict(cal.w0))
        cal.v_map, cal.w0 = {}, {}
    if not keep_t0_prior and (getattr(cal, 't0_abs', None)
                              or getattr(cal, 't0_prior_sigma', 0)):
        dropped_t0 = dict(t0_prior_sigma=cal.t0_prior_sigma,
                          t0_abs_planes=sorted(cal.t0_abs))
        cal.t0_abs = {}
        cal.t0_prior_sigma = 0.0
    with open(f'{BEAM_BASE}{run}/run_config.json') as f:
        rc = json.load(f)
    daq = rc['dream_daq_info']
    cal.v_drift = float(v_drift if v_drift is not None
                        else V_DRIFT_PRIOR.get(arm, V_DRIFT_MAGBOLTZ))
    cal.sample_ns = float(daq['sample_period'])
    cal.sat_adc = SAT_ADC_BEAM
    # K x 60 ns must still span the full drift column: 18 x 60 = 1080 ns covers
    # the 20-sample (1200 ns) window. The bench ablation found shortening K to
    # match a shorter window makes things WORSE, so it is left alone.
    cal.n_depth_bins = 18
    cal.run_key = f'{run}/{sub_run}/mx17_{arm}'
    cal.conditions = dict(run=run, sub_run=sub_run, gas=rc.get('gas'),
                          n_samples=int(daq['n_samples_per_waveform']),
                          sample_ns=float(daq['sample_period']))
    cal.provenance = dict(cal.provenance)
    cal.provenance.update(
        seeded_from=d['bundle'],
        transferred='template + sharing kernel + w0/kw (bench)',
        replaced=f'v_drift -> {cal.v_drift} um/ns (PRIOR: Magboltz 90/10 '
                 f'@233 V/cm / 07-19 water estimate, NOT measured in situ), '
                 f'sat_adc -> {SAT_ADC_BEAM}, sample_ns/conditions -> run_79',
        not_revalidated='sigma_p0, Dp (gas-dependent), template (assumed same '
                        'DREAM shaping), dt_xy',
        status='PRELIMINARY -- see ntof_tracking/TRACK_PLAN_08 phase 2')
    if dropped_t0:
        cal.provenance['dropped'] = (
            't0_abs + t0_prior_sigma (bench absolute time vs the bench '
            'scintillator trigger; this run is triggered by n_TOF, so the '
            'bench table does not transfer)')
        cal.provenance['dropped_t0_was'] = dropped_t0
    elif keep_t0_prior:
        cal.provenance['kept_t0_prior'] = (
            'BENCH t0_abs/t0_prior_sigma kept on a beam run by explicit '
            'request -- only defensible with an in-situ t0 for this run')
    out = out or os.path.join(ANALYSIS_BASE, run, sub_run, f'mx17_{arm}',
                              'calib_bundle_prelim')
    cal.save(out, note=f'preliminary {run} bundle for arm {arm}')
    print(cal.summary())
    print('wrote', out)
    return out


# --------------------------------------------------------------------- seeding
# Beam seeding constants. The bench numbers (SPARK_VETO_HITS = 50, 3
# candidates) were tuned on cosmics with ~6 strips in one cluster; run_79's
# median event has 19-44 hits per plane and its p99 is the full plane.
BUSY_PLANE_HITS = 150      # after the significance floor: flash/discharge veto
# a column, not a single-strip deposit.  WFT_BEAM_MIN_STRIPS overrides it (opt-in,
# default unchanged): at n_TOF S/N a near-normal track has only 3-4 strips over
# threshold, and 5 loses most head-on tracks -- ntof_cosmics/HANDOFF_TRACKING_
# 2026-10-06.md §9-10, sept26_prelim_analysis/SAME_CHAMBER_PAIRS.md.
MIN_STRIPS_BEAM = int(os.environ.get('WFT_BEAM_MIN_STRIPS', 5))
N_CANDIDATES_BEAM = 5
#: Head-on rescue in the beam driver (roadmap 4.5, tracking audit reco review 11): a plane the clustering left
#: empty gets the bench's 2-strip head-on seeds (wft.seed.headon_seeds, HEADON_SIG) and, if still empty, a
#: whole-plane '_rescue_' window, in which the fit worker looks for a drift column starting at the other view's t0
#: (wft.reco._headon_rescue, as wft.reco.reconstruct_run does on the bench).  Off = pass 1.
HEADON_RESCUE_BEAM = False
WIDE_STRIPS = 10           # >= this many strips AND
ISOCHRONOUS_SPAN = 3       #   < this many samples of time span = not a column
                           #   (det D's X plane is full of these -- see
                           #    mx_june_wft/WINDOW_ABLATION_2026-07-30.md §1)


def read_hits_tag(path: str, feus) -> 'pd.DataFrame':
    """One hits file, the two FEUs of one detector.

    Keeps the LARGEST pulse per (event, channel): at beam a channel can carry
    several hits per event (pileup, and ringing after a saturated event), and a
    later secondary would otherwise be read as the column's deep edge.
    """
    import pandas as pd
    import uproot
    # NO flat-hit drop here (wft.reco.DROP_FLAT_HITS is the bench seeding rule): the n_TOF window (20 x 60 ns) is shorter
    # than a particle's signal and the trigger is not the particle, so a hit above threshold from the first sample to
    # the last can be a track (1.2 % of run_145 hits); bands are absent at n_TOF (rerun/bands).  The fit's band
    # censoring is likewise inactive on windows this short (wft.model.BAND_MIN_WINDOW_NS).
    df = uproot.open(path)['hits'].arrays(
        ['eventId', 'feu', 'channel', 'amplitude', 'significance', 'max_sample'],
        library='pd')
    df = df[df['feu'].isin(list(feus))]
    df = df.sort_values('amplitude').drop_duplicates(
        ['eventId', 'feu', 'channel'], keep='last')
    return df


#: waveform-native hits (Q4, rerun/ntof NTOF_PASS_PLAN 2026-11-02): a channel is a hit when its pedestal- and CM-
#: subtracted waveform (wft.io.FeuReader, the same the fit sees) peaks above WAVE_SIG x its noise, on the single sample
#: or on a 3-sample running sum against that sum's own measured noise (a cheap matched filter for slow columns).  The analyzer's hit threshold is 5 sigma.
WAVE_SIG = 5.0
WAVE_RUN = 3


def hits_from_waveforms(cfg: 'BeamConfig', tag: str, feus, nsig: float = WAVE_SIG) -> 'pd.DataFrame':
    """The hits table of one acquisition built from the decoded waveforms instead of the C++ analyzer's hits: same
    columns as read_hits_tag (eventId, feu, channel, amplitude, significance, max_sample), largest pulse per channel.
    Only 'which channels' leaves this function as geometry input to the fit, as with the analyzer's hits."""
    import pandas as pd
    from wft import io as wio
    out = []
    for feu in feus:
        fs = [f for f in wio.subrun_files(cfg.BASE_PATH, cfg.RUN, cfg.SUB_RUN, feu) if wio.file_tag(f) == tag]
        if not fs:
            continue
        rdr = wio.FeuReader(fs[0])
        nz = np.maximum(rdr.noise.astype(np.float64), 1e-3)

        def runsum(W):
            c = np.cumsum(np.pad(W, ((0, 0), (1, 0))), axis=1)
            return c[:, WAVE_RUN:] - c[:, :-WAVE_RUN]        # (512, n_sample - WAVE_RUN + 1)

        # the running sum's own noise per channel (adjacent samples are correlated by the shaping, so it is not
        # sqrt(WAVE_RUN) x the sample noise): robust sigma over the first N_PED_EVENTS events' samples, like rdr.noise
        evs = [np.asarray(W, np.float64) for _, (_, _, W) in zip(range(wio.N_PED_EVENTS), rdr.iter_events())]
        if evs:
            R = np.concatenate([runsum(W) for W in evs], axis=1)
            nz_run = np.maximum(1.4826 * np.median(np.abs(R - np.median(R, axis=1, keepdims=True)), axis=1), 1e-3)
        else:
            nz_run = nz * np.sqrt(WAVE_RUN)
        for eid, ftst, W in rdr.iter_events():
            W = np.asarray(W, np.float64)                       # (512, n_sample)
            amp = W.max(axis=1)
            sig = np.maximum(amp / nz, runsum(W).max(axis=1) / nz_run)
            ch = np.flatnonzero(sig >= nsig)
            if not len(ch):
                continue
            out.append(pd.DataFrame(dict(eventId=eid, feu=feu, channel=ch, amplitude=amp[ch],
                                         significance=sig[ch], max_sample=W[ch].argmax(axis=1))))
    if not out:
        return pd.DataFrame(columns=['eventId', 'feu', 'channel', 'amplitude', 'significance', 'max_sample'])
    return pd.concat(out, ignore_index=True)


def seeds_from_hits_beam(df, pos_maps, feu_x, feu_y,
                         busy=BUSY_PLANE_HITS,
                         n_candidates=N_CANDIDATES_BEAM,
                         min_strips=MIN_STRIPS_BEAM,
                         hot: Optional[Dict[str, object]] = None,
                         local_mm: Optional[float] = None,
                         local_mode: Optional[str] = None,
                         split_gap_mm: Optional[float] = None,
                         dead: Optional[Dict[str, object]] = None) -> Dict[int, dict]:
    """Beam seeds: {eventId: {'x': [Seed], 'y': [Seed], 'n_hits', 'spark'}}.

    Same contract and the same clustering as `wft.seed.seeds_from_hits` -- only
    channels ever cross the boundary, never hit times as geometry. What differs
    is the event/cluster admission policy:

      * the veto is PER PLANE and much looser (a busy plane is dropped, the
        event's other plane is kept);
      * more candidate clusters are offered to the fit, because multi-cluster
        events are the norm here rather than the exception;
      * clusters that are wide but isochronous are dropped. Using the hit-time
        SPAN to decide that a deposit is not a drift column is a detection
        question (which clusters to fit), not a geometry one -- the fit still
        gets only channels.

    ``hot``: optional ``{'x': [...], 'y': [...]}`` channel numbers -- typically
    ``cal.hot`` -- passed through to ``seed_candidates`` (HANDOFF_D_NOISY_
    CHANNELS.md's wildcard spec, item 1: never seed on a flagged channel).
    ``dead``: ``cal.dead`` -- its strips do not count toward a clustering gap
    (``wft.seed.DEAD_SEED``, on by default), as in ``wft.seed.seeds_from_hits``.
    """
    from wft import seed as wseed
    lm = wseed.SIG_FLOOR_LOCAL_MM if local_mm is None else local_mm
    rescue = wseed.local_floor_rescues(lm, local_mode)
    sg = wseed.SPLIT_GAP_MM if split_gap_mm is None else split_gap_mm
    pos = wseed.strip_positions(df, pos_maps) if lm else None
    loc = None
    if rescue:
        loc = wseed.apply_significance_floor(df, wseed.SIG_REL_FLOOR, local_mm=lm, pos=pos)
        loc = {int(e): g for e, g in loc.groupby('eventId', sort=False)}
    df = wseed.apply_significance_floor(df, wseed.SIG_REL_FLOOR,
                                        local_mm=0.0 if rescue else lm,
                                        pos=None if rescue else pos)
    out: Dict[int, dict] = {}
    if len(df) == 0:
        return out
    hot = hot or {}
    feu_of = {'x': feu_x, 'y': feu_y}
    dead_pos = wseed.dead_positions(dead, pos_maps, feu_x, feu_y)

    def plane_seeds(gp, plane):
        """(every cluster, the ones that survive the isochronous veto)."""
        ch = gp['channel'].to_numpy().astype(int)
        cands = wseed.seed_candidates(pos_maps[feu_of[plane]][ch], ch,
                                      gp['amplitude'].to_numpy(),
                                      min_strips=min_strips,
                                      n_candidates=(10 ** 6 if wseed.SEED_CAP_AFTER_VETO else n_candidates),
                                      hot=hot.get(plane),
                                      dead_pos=dead_pos[plane])
        if sg:
            cands = wseed.split_seeds(cands, pos_maps[feu_of[plane]], sg, min_strips)
        smp = dict(zip(ch, gp['max_sample'].to_numpy()))
        keep = []
        for s in cands:
            m = np.array([smp.get(int(c), np.nan) for c in s.channels],
                         dtype=float)
            m = m[np.isfinite(m)]
            span = (m.max() - m.min()) if len(m) else 0.0
            if s.n_strips >= WIDE_STRIPS and span < ISOCHRONOUS_SPAN:
                continue
            keep.append(s)
        if wseed.SEED_CAP_AFTER_VETO:
            # the cap counts the clusters that survive the veto; `cands` stays every cluster (the rescue's blockers)
            keep = keep[:max(1, n_candidates)]
        return cands, keep

    for eid, g in df.groupby('eventId', sort=False):
        rec = {'x': [], 'y': [], 'n_hits': int(len(g)), 'spark': False}
        for plane, feu in feu_of.items():
            gp = g[g['feu'] == feu]
            if len(gp) == 0 or len(gp) > busy:
                continue
            cands, keep = plane_seeds(gp, plane)
            if loc is not None:
                gl = loc[int(eid)]
                keep = wseed.rescue_candidates(keep, cands,
                                               plane_seeds(gl[gl['feu'] == feu], plane)[1],
                                               pos_maps[feu], n_candidates)
            if not keep and HEADON_RESCUE_BEAM and wseed.HEADON_SIG and 'significance' in gp:
                ch = gp['channel'].to_numpy().astype(int)
                keep = wseed.headon_seeds(pos_maps[feu][ch], ch, gp['significance'].to_numpy(), wseed.HEADON_SIG,
                                          dead_pos=dead_pos[plane], n_raw=len(gp))[:max(1, n_candidates)]
            rec[plane] = keep
        if rec['x'] or rec['y']:
            out[int(eid)] = rec
    return out


# --------------------------------------------------------------------- driver
def reconstruct_subrun(cfg: BeamConfig, bundle_path: str, out_path: str,
                       jobs: int = 6, limit_per_tag: Optional[int] = None,
                       pad_strips: int = 3, verbose: bool = True,
                       allow_events: Optional[Dict[str, set]] = None,
                       allow_meta: Optional[dict] = None,
                       allow_bow: bool = False,
                       min_strips: Optional[int] = None,
                       extra_meta: Optional[dict] = None,
                       seed_source: str = 'hits'):
    """Reconstruct a beam sub-run tag by tag into one parquet table.

    Mirrors `wft.reco.reconstruct_run` (and reuses its worker), but streams the
    hits per file tag instead of concatenating the whole sub-run.

    ``allow_events`` is ``{file tag: {event ids}}`` from `load_allowlist`.  When
    given, only those triggers are fitted -- the stage-2 selection.  Seeding
    still runs over the whole tag, because the seeder is cheap next to the fit
    and because the count it produces is the denominator of the number that
    matters: **how many allowlisted events the seeder could not seed**.  That
    is the stage-1 -> stage-2 loss, it is per tag and per arm, and it goes in
    the sidecar as ``allowlist.n_allowed/n_seeded/n_missing`` rather than being
    left to be inferred later from a short table.
    """
    import pandas as pd
    from concurrent.futures import ProcessPoolExecutor
    from wft import io as wio
    from wft import reco as wreco
    from wft.calib import CalibrationBundle

    cal = CalibrationBundle.load(bundle_path)
    # never pin t0 at n_TOF (FE item 7, ws_t0): the trigger is n_TOF's, not the particle's, so a bench latency pin is a
    # wrong answer stated to 0.05 ns.  make_bundle drops it; refuse a bundle that carries an active one anyway.
    if cal.t0_abs and float(cal.t0_prior_sigma or 0.0) > 0 and not cal.provenance.get('kept_t0_prior'):
        raise ValueError(f'{bundle_path}: carries an active t0 pin/prior (t0_prior_sigma {cal.t0_prior_sigma}); a beam '
                         f'run is not triggered by the particle -- rebuild it with make_bundle (drops t0_abs)')
    # ``allow_bow``: the n_TOF pass-1 bundles (rerun/ntof/ntof_bundle.py) carry the chamber's bow block on purpose
    # (Dylan 2026-11-02, under test); the v map never transfers
    if getattr(cal, 'v_map', None) or (getattr(cal, 'bow', None) and not allow_bow):
        raise ValueError(f'{bundle_path}: carries the bench bow block / v map; they never transfer to n_TOF '
                         f'(rebuild with make_bundle, or rerun/ntof/ntof_bundle.py with allow_bow for the bow)')
    min_strips = MIN_STRIPS_BEAM if min_strips is None else int(min_strips)
    bad = cal.check_conditions(cfg.conditions)
    if bad and verbose:
        print('[wft-beam] bundle/run condition mismatches: ' + '; '.join(bad))
    pos_maps = wio.strip_position_map(cfg)
    feu_x, feu_y = cfg.MX17_FEU_X, cfg.MX17_FEU_Y
    tags = cfg.file_tags or subrun_tags(cfg)
    if verbose:
        print(f'[wft-beam] {cal.summary()}')
        print(f'[wft-beam] {cfg.DET_NAME} {cfg.RUN}/{cfg.SUB_RUN}: '
              f'{len(tags)} file tag(s)', flush=True)
    if allow_events is not None:
        # A tag with no entry is a tag the selection chose nothing in -- legal,
        # and different from a tag whose entry is missing because the allowlist
        # was built for another sub-run. Say which, once, up front.
        unknown = [t for t in tags if t not in allow_events]
        if verbose:
            n_al = sum(len(allow_events.get(t, ())) for t in tags)
            print(f'[wft-beam] allowlist: {n_al:,} event(s) over '
                  f'{len(tags) - len(unknown)}/{len(tags)} tag(s)'
                  + (f'; not named for {unknown}' if unknown else ''), flush=True)
        if len(unknown) == len(tags):
            raise KeyError(
                f'the allowlist names none of this sub-run\'s tags {tags} '
                f'(it has {sorted(allow_events)[:4]}...) -- almost certainly '
                f'an allowlist built for a different run/sub-run')
    allow_acct = []

    def _write(rows, path, tags_done=()):
        d = pd.DataFrame(rows)
        q_med = {}
        if len(d):
            d = d.sort_values('event_id').reset_index(drop=True)
            # per sub-run file here; stage 3 (build_tracks) re-flags per run x arm over all sub-runs (GE 2026-10-28)
            d, q_med = wreco.quality_flags(d)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        d.to_parquet(path, index=False)
        if cand_rows:
            wreco.quality_flags(pd.DataFrame(cand_rows), q_med or None)[0].sort_values(
                ['event_id', 'plane', 'rank']).reset_index(drop=True).to_parquet(
                path.replace('.parquet', '.candidates.parquet'), index=False)
        # one row per joint two-track ATTEMPT (wft/TWO_TRACK_FIT_2026-09-16.md),
        # accepted or not: the statistic, the guards and which trigger fired.
        # Empty unless WFT_TWO_TRACK_FIT is on.
        if split_rows:
            pd.DataFrame(split_rows).sort_values(
                ['event_id', 'plane']).reset_index(drop=True).to_parquet(
                path.replace('.parquet', '.splits.parquet'), index=False)
        # the sidecar goes with EVERY checkpoint: a table without its bundle
        # metadata is unusable downstream (v_drift lives there, and it is the
        # angle scale), and a half-finished run is exactly when that bites
        _write_meta(d, path, cal, cfg, bundle_path, feu_x, feu_y, tags_done,
                    n_seeded, pad_strips, partial=len(tags_done) < len(tags),
                    allow_acct=allow_acct, allow_meta=allow_meta, min_strips=min_strips,
                    extra_meta=dict(extra_meta or {}, seed_source=seed_source, hits_dir=cfg.HITS_DIR))
        return d

    rows, cand_rows, split_rows, n_seeded, done = [], [], [], 0, []
    with ProcessPoolExecutor(max_workers=jobs, initializer=wreco._worker_init,
                             initargs=(bundle_path,)) as pool:
        for tag in tags:
            if seed_source == 'waveform':
                hits = hits_from_waveforms(cfg, tag, (feu_x, feu_y))
            else:
                hp = hits_file_for_tag(cfg, tag)
                if hp is None:
                    print(f'[wft-beam]   {tag}: no hits file, skipped')
                    continue
                hits = read_hits_tag(hp, (feu_x, feu_y))
            seeds = seeds_from_hits_beam(hits, pos_maps, feu_x, feu_y, hot=cal.hot,
                                         min_strips=min_strips, dead=cal.dead)
            del hits
            wanted = set(seeds)
            if allow_events is not None:
                allowed = allow_events.get(tag, set())
                wanted &= allowed
                allow_acct.append(dict(tag=tag, n_allowed=len(allowed),
                                       n_seeded=len(wanted),
                                       n_missing=len(allowed - set(seeds))))
                if verbose:
                    a = allow_acct[-1]
                    print(f'[wft-beam]   {tag}: allowlist {a["n_allowed"]:,} -> '
                          f'{a["n_seeded"]:,} seeded '
                          f'({a["n_missing"]:,} not seeded)', flush=True)
                if not wanted:
                    done.append(tag)
                    continue
            if limit_per_tag:
                wanted = set(sorted(wanted)[:limit_per_tag])
            n_seeded += len(wanted)
            if verbose and allow_events is None:
                print(f'[wft-beam]   {tag}: {len(wanted):,} seeded events',
                      flush=True)
            payloads = _windows_for_tag(cfg, tag, pos_maps, seeds, wanted,
                                        pad_strips, dead=cal.dead)
            if not payloads:
                continue
            for r in pool.map(wreco._worker_fit, payloads, chunksize=8):
                # the acquisition file of every row (pass-1 rule GC: join key with run, subrun, event id)
                cands = r.pop('_cand', [])
                for c in cands:
                    c['acq_tag'] = tag
                cand_rows.extend(cands)
                split_rows.extend(dict(s_, acq_tag=tag) for s_ in r.pop('_splits', []))
                r['acq_tag'] = tag
                rows.append(r)
            done.append(tag)
            if verbose:
                print(f'[wft-beam]   {tag}: {len(payloads):,} windowed, '
                      f'{len(rows):,} events reconstructed total', flush=True)
            # checkpoint after every tag: this machine is shared and a beam
            # sub-run is hours of CPU, so a table that only exists at the end
            # is a table that gets thrown away
            _write(rows, out_path, done)

    df = _write(rows, out_path, done)
    if verbose:
        print(f'[wft-beam] wrote {out_path} ({len(df):,} events)')
    return df


def _write_meta(df, out_path, cal, cfg, bundle_path, feu_x, feu_y, tags_done,
                n_seeded, pad_strips, partial=False, allow_acct=None,
                allow_meta=None, min_strips=None, extra_meta=None):
    from wft import reco as wreco
    from wft import seed as wseed
    meta = dict(n_events=int(len(df)), n_seeded=int(n_seeded),
                status='PRELIMINARY' + (' (PARTIAL: run still going)'
                                        if partial else ''),
                partial=bool(partial), tags_done=list(tags_done),
                calibration=bundle_path,
                bundle=dict(detector=cal.detector, run_key=cal.run_key,
                            v_drift=cal.v_drift, hyper=cal.hyper,
                            sat_adc=cal.sat_adc, n_depth_bins=cal.n_depth_bins,
                            conditions=cal.conditions,
                            provenance=cal.provenance),
                # Same stamp as wft.reco.reconstruct_run: whether the fit
                # applied the per-plane angle constants in-reco. Without it a
                # post-hoc corrector cannot tell this table from a frozen-gen
                # one and would double-apply. applied=False -> the angles are
                # on the uncorrected mapping and need the post-hoc pass.
                angle_constants=dict(applied=bool(cal.w0 or cal.kw),
                                     w0=dict(cal.w0), kw=dict(cal.kw)),
                run=dict(key=cfg.KEY, run=cfg.RUN, sub_run=cfg.SUB_RUN,
                         detector=cfg.DET_NAME, feu_x=feu_x, feu_y=feu_y,
                         file_tags=list(cfg.file_tags or [])),
                selection=dict(seeder='ntof_tracking.wft_beam',
                               dead_seed={p: len(c) for p, c in (cal.dead or {}).items()}
                               if wseed.DEAD_SEED else {},
                               busy_plane_hits=BUSY_PLANE_HITS,
                               min_strips=MIN_STRIPS_BEAM if min_strips is None else min_strips,
                               n_candidates=N_CANDIDATES_BEAM,
                               seed_rank=wseed.SEED_RANK,
                               seed_cap_after_veto=bool(wseed.SEED_CAP_AFTER_VETO),
                               wide_strips=WIDE_STRIPS,
                               isochronous_span=ISOCHRONOUS_SPAN,
                               sig_floor_local_mm=wseed.SIG_FLOOR_LOCAL_MM,
                               sig_floor_local_mode=wseed.SIG_FLOOR_LOCAL_MODE,
                               split_gap_mm=wseed.SPLIT_GAP_MM,
                               pad_strips=pad_strips),
                # what the fit actually ran with (wft constants; the old WFT_PRESCAN / WFT_CHI2DOF_BAD echoes were
                # read by nothing), plus any wft.diag study override
                reco_config=dict(model_frac=__import__('wft.model').model.MODEL_FRAC,
                                 sat_solve=__import__('wft.model').model.SAT_SOLVE,
                                 col_guard=__import__('wft.model').model.COL_GUARD,
                                 rc_t0_interp=__import__('wft.model').model.RC_T0_INTERP,
                                 two_track_min_sep_mm=__import__('wft.model').model.TWO_MIN_SEP_MM,
                                 pair_select=wreco.PAIR_SELECT,
                                 chi2dof_rel=wreco.CHI2DOF_REL,
                                 diagnostic_overrides={k: str(v) for k, v in __import__('wft.diag').diag.ACTIVE.items()},
                                 recipe=dict(name=__import__('wft.diag').diag.RECIPE.get('name'),
                                             settings={k: str(v) for k, v in
                                                       __import__('wft.diag').diag.RECIPE.get('settings', {}).items()}),
                                 xy_pairing=(cal.xy_pairing or {}).get('features'),
                                 xy_select=wreco.pair_select_mode(cal.xy_pairing),
                                 tan_max_raw=wreco.tan_max(cal),
                                 two_sided=wreco.TWO_SIDED,
                                 pivot_start=wreco.PIVOT_START,
                                 two_track_fit=wreco.TWO_TRACK,
                                 two_track=dict(
                                     f=wreco.TWO_TRACK_F,
                                     f_corrob=wreco.TWO_TRACK_F_CORROB,
                                     t0=wreco.TWO_TRACK_T0,
                                     resid_z=wreco.TWO_TRACK_RESID_Z,
                                     width_mm=wreco.TWO_TRACK_WIDTH_MARGIN,
                                     selected_only=wreco.TWO_TRACK_SELECTED_ONLY,
                                     n_splits=int(df['n_splits'].sum())
                                     if 'n_splits' in df else 0)
                                 if wreco.TWO_TRACK else None))
    # The selection this table was fitted under, and what it cost at the seeder.
    # `n_missing` is the number that must not be lost: allowlisted events the
    # beam seeder produced no cluster for. They are a real stage-1 -> stage-2
    # inefficiency, they are invisible in the output table (the rows simply are
    # not there), and every efficiency downstream needs them.
    if len(df):
        meta['quality_rule'] = wreco.quality_rule(wreco.quality_flags(df)[1])
    if allow_acct is not None:
        tot = {k: int(sum(a[k] for a in allow_acct))
               for k in ('n_allowed', 'n_seeded', 'n_missing')} if allow_acct else \
              dict(n_allowed=0, n_seeded=0, n_missing=0)
        meta['allowlist'] = dict(
            applied=True, per_tag=list(allow_acct), **tot,
            seed_efficiency=round(tot['n_seeded'] / max(tot['n_allowed'], 1), 4),
            header=allow_meta or {})
    else:
        meta['allowlist'] = dict(
            applied=False,
            note='no allowlist -- every seeded trigger of every tag was fitted')
    if extra_meta:
        meta['ntof_pass'] = extra_meta
    with open(out_path.replace('.parquet', '.meta.json'), 'w') as f:
        json.dump(meta, f, indent=1, default=str)


def _windows_for_tag(cfg, tag, pos_maps, seeds, wanted, pad_strips, dead=None):
    """Waveform windows for one file tag -> the fit worker's payloads.
    ``dead``: ``cal.dead``, padded across when ``wft.seed.DEAD_SEED`` (the default)."""
    from wft import io as wio
    from wft import seed as wseed
    dead = (dead or {}) if wseed.DEAD_SEED else {}
    fx = [f for f in wio.subrun_files(cfg.BASE_PATH, cfg.RUN, cfg.SUB_RUN,
                                      cfg.MX17_FEU_X) if wio.file_tag(f) == tag]
    fy = [f for f in wio.subrun_files(cfg.BASE_PATH, cfg.RUN, cfg.SUB_RUN,
                                      cfg.MX17_FEU_Y) if wio.file_tag(f) == tag]
    if not fx or not fy:
        return []
    buf = {}
    for plane, path, feu in (('x', fx[0], cfg.MX17_FEU_X),
                             ('y', fy[0], cfg.MX17_FEU_Y)):
        rdr = wio.FeuReader(path)
        want = wanted & set(rdr.event_ids.tolist())
        for eid, ftst, wfm in rdr.iter_events(want):
            cl = seeds[eid][plane]
            if not cl:
                if HEADON_RESCUE_BEAM and not seeds[eid].get('spark'):
                    rec = buf.setdefault(eid, {'w': {}, 's': {}})
                    rec['w'][f'_rescue_{plane}'] = dict(W=wfm, noise=rdr.noise, pos=pos_maps[feu])
                    rec['ftst_' + plane] = ftst
                continue
            wins, used = [], []
            for s in cl:
                win = wio.extract_window(wfm, rdr.noise, pos_maps[feu],
                                         s.channels, pad_strips,
                                         dead=dead.get(plane))
                if win is None:
                    continue
                wins.append(dict(W=win.W, pos=win.pos, noise=win.noise,
                                 ch=win.ch))
                used.append(s)
            if not wins:
                continue
            rec = buf.setdefault(eid, {'w': {}, 's': {}})
            rec['w'][plane] = wins
            rec['s'][plane] = used
            rec['ftst_' + plane] = ftst
    payloads = []
    for eid, rec in buf.items():
        if not any(k in rec['w'] for k in ('x', 'y')):       # a rescue window alone: nothing for it to follow
            continue
        # per-plane ftst dict — wft.reco._worker_fit's contract since the
        # 2026-08-11 t0-prior work (it derives ftst_diff itself; the old
        # scalar here made every event with ftst_x != ftst_y fit as None)
        ftst = {p: rec.get('ftst_' + p) for p in ('x', 'y')}
        payloads.append((eid, rec['w'], rec['s'], seeds[eid]['n_hits'],
                         seeds[eid]['spark'], ftst))
    return payloads


# ------------------------------------------------------------------------ cli
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)

    b = sub.add_parser('bundle', help='seed a run_79 bundle from the bench one')
    b.add_argument('--det', default='A')
    b.add_argument('--run', default='run_79')
    b.add_argument('--subrun', default='stat090_0000')
    b.add_argument('--v-drift', type=float, default=None)
    b.add_argument('--keep-t0-prior', action='store_true',
                   help='keep the bench t0_abs/t0_prior_sigma. Off by '
                        'default, and it should stay off: see make_bundle.')
    b.add_argument('--out', default=None)

    r = sub.add_parser('reco', help='reconstruct a beam sub-run')
    r.add_argument('--det', default='A')
    r.add_argument('--run', default='run_79')
    r.add_argument('--subrun', default='stat090_0000')
    r.add_argument('--tags', type=int, default=None,
                   help='use only the first N file tags (13 per sub-run)')
    r.add_argument('--jobs', type=int, default=6)
    r.add_argument('--limit-per-tag', type=int, default=None)
    r.add_argument('--bundle', default=None)
    r.add_argument('--out', default=None)
    r.add_argument('--allow', default=None,
                   help='stage-2 allowlist JSON (sept26_prelim_analysis/'
                        'allowlist.py). Only the listed events of this arm are '
                        'fitted. Without it every seeded trigger is.')

    a = ap.parse_args()
    if a.cmd == 'bundle':
        make_bundle(a.det, out=a.out, v_drift=a.v_drift, run=a.run,
                    sub_run=a.subrun, keep_t0_prior=a.keep_t0_prior)
        return 0
    cfg = beam_config(a.det, a.run, a.subrun, n_tags=a.tags)
    bundle = a.bundle or os.path.join(ANALYSIS_BASE, a.run, a.subrun,
                                      f'mx17_{a.det}', 'calib_bundle_prelim')
    if not os.path.isdir(bundle):
        bundle = make_bundle(a.det, run=a.run, sub_run=a.subrun)
    out = a.out or cfg.out_dir() + '/events_prelim.parquet'
    allow = load_allowlist(a.allow, a.det) if a.allow else None
    reconstruct_subrun(cfg, bundle, out, jobs=a.jobs,
                       limit_per_tag=a.limit_per_tag, allow_events=allow,
                       allow_meta=allowlist_header(a.allow) if a.allow else None)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
