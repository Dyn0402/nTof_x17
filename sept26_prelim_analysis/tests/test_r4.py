"""n_TOF flags centred per arm, voltage exclusions, full trigger list and denominators (2026-12-26)."""
import numpy as np
import pandas as pd
import pytest
import uproot

from sept26_prelim_analysis import candidate_filter as CF, ntof_center as NC, pass1_tracks as P1

LAT = np.array([-16., 9., 1., 0.])


def toy(n=3000, second=0.1, seed=1):
    """n late triggers, 60 bunches; one arm fires wall + plastic; channel flash times jitter by 6 ns per bunch; a fraction has a
    real second arm at the same moment; every event has a control-window hit in a wall."""
    r = np.random.default_rng(seed)
    ev = pd.DataFrame(dict(eventId=np.arange(n), bunch=np.sort(r.integers(1, 61, n)), t_pred_ns=r.uniform(2e6, 1.5e7, n)))
    jit = r.normal(0, 6, (61, 96))
    arm = r.integers(0, 4, n)
    two = r.random(n) < second
    other = (arm + 1 + r.integers(0, 3, n)) % 4
    H = []

    def leg(m, a, lat, det0, chans, mv, control=0):
        i = np.flatnonzero(m)
        a = np.broadcast_to(a, n)[i]
        det, dn = det0 + a, r.integers(1, chans + 1, len(i))
        c = det * 8 + dn - 1
        true = lat[i] + r.normal(0, 1, len(i))
        dt = true - jit[ev.bunch.to_numpy()[i], c]                    # the stored flash time is late by jit
        tof = ev.t_pred_ns.to_numpy()[i] + control * 1e5 + true + 1000.
        H.append(pd.DataFrame(dict(eventId=i, det=det, detn=dn, dt_ns=dt, amp=mv, is_control=control, tof=tof)))
    leg(np.ones(n, bool), arm, LAT[arm], 0, 8, 100.)
    leg(np.ones(n, bool), arm, LAT[arm], 4, 2, 300.)
    leg(two, other, LAT[arm], 0, 8, 100.)                             # same moment, seen on the clock of the arm that fired
    leg(two, other, LAT[arm], 4, 2, 300.)
    leg(np.ones(n, bool), 0, np.zeros(n), 0, 8, 100., control=1)
    return ev, pd.concat(H, ignore_index=True), arm, two, other


def test_flags_recover_arms():
    ev, h, arm, two, other = toy()
    f, info = NC.trigger_flags(ev.assign(bunch_key=ev.bunch), h, np.ones((12, 9)))
    assert np.allclose(info['arm_latency'], LAT, atol=1.5)
    C = f[[f'coinc_{a}' for a in 'ABCD']].to_numpy()
    n = np.arange(len(ev))
    assert C[n, arm].mean() > 0.999
    assert C[n[two], other[two]].mean() > 0.995
    want = np.zeros_like(C)
    want[n, arm] = True
    want[n[two], other[two]] = True
    assert (C & ~want).sum() == 0                                     # the control-window hits make no flag


def test_arm_flags_full_slim(tmp_path):
    ev, h, arm, two, other = toy()
    p = tmp_path / 'ntof_hits_run_116_stat090_0027_224640.root'
    mv = NC.mv_factors()
    h['amp'] = h.amp / np.where(mv[h.det, h.detn] > 0, mv[h.det, h.detn], np.inf)
    ok = mv[h.det, h.detn] > 0
    def tree(f, name, d):                                             # a TTree, as the slims have
        f.mktree(name, {k: np.asarray(v).dtype for k, v in d.items()})
        f[name].extend({k: np.asarray(v) for k, v in d.items()})
    with uproot.recreate(p) as f:
        tree(f, 'events', dict(eventId=ev.eventId.to_numpy(), bunch=ev.bunch.to_numpy(), t_dream_ns=ev.t_pred_ns.to_numpy(), t_pred_ns=ev.t_pred_ns.to_numpy(),
                              is_flash=np.zeros(len(ev), 'i4'), matched=np.ones(len(ev), 'i4'), arm=arm))
        tree(f, 'hits', {c: h.loc[ok, c].to_numpy() for c in h})
        tree(f, 'bunches', dict(bunch=np.arange(1, 61), has_beam=np.ones(60, 'i4')))
    fl = CF.arm_flags(p)
    assert set(CF.NTOF_COLS) - {'ntof_run'} <= set(fl.columns) and len(fl) == len(ev)
    assert fl[[f'coinc_{a}' for a in 'ABCD']].to_numpy()[np.arange(len(ev)), arm].mean() > 0.995


def test_hv_ok():
    t = [pd.Timestamp(s).timestamp() for s in ('2026-08-10 05:52:00', '2026-08-10 05:56:00', '2026-08-10 06:03:00')] + [np.nan]
    assert list(P1.hv_ok(t, 'A')) == [True, False, True, True]
    assert P1.hv_ok(t, 'C').all()


def test_dream_events_with_full_list(tmp_path, monkeypatch):
    from ntof_dream_merge import bunch_join as bj
    f = tmp_path / 'c.root'
    with uproot.recreate(f) as u:
        u.mktree('hits', dict(eventId='i8', trigger_timestamp_ns='i8'))
        u['hits'].extend(dict(eventId=np.array([1, 1, 3, 4]), trigger_timestamp_ns=np.array([0, 0, 2_000_000, 5_000_000_000], 'i8')))
    monkeypatch.setattr(bj.pm, '_combined_files', lambda r, s: [f])
    assert list(bj.dream_events('r', 's').eventId) == [1, 3, 4]
    full = pd.DataFrame(dict(eventId=[1, 2, 3, 4], trigger_ns=[0, 1_000_000, 2_000_000, 5_000_000_000]))
    d = bj.dream_events('r', 's', full)
    assert list(d.eventId) == [1, 2, 3, 4] and list(d.is_flash) == [True, False, False, True] and d.t_since_flash_ns.iloc[1] == 1_000_000


def test_denominators(tmp_path, monkeypatch):
    n = 1000
    t0 = pd.Timestamp('2026-08-10 05:40:00').timestamp()
    d = pd.DataFrame(dict(run='run_162', t_wall=t0 + np.arange(n) * 2., ntof_run=1, bunch=np.arange(n), intensity_e10=800., has_beam=True, in_bunch=True,
                          is_flash=False, t_since_flash_ns=30e6, no_mm_hit=np.arange(n) % 100 == 0, has_flags=np.arange(n) % 100 != 0, trig_A=np.arange(n) % 4 == 1))
    d.to_parquet(tmp_path / 'triggers_run_162_stat090_0009.parquet')
    monkeypatch.setenv('X17_TRIGGERS', str(tmp_path))
    a = P1.denominators([25, 35, 45])
    assert a.n_recorded.tolist() == [n, 0] and a.n_with_hit[0] == 990 and a.pulses[0] == n and a.n_true[0] > n
    b = P1.denominators([25, 35, 45], arm='A')
    lost = 1 - b.pulses[0] / n
    assert lost == pytest.approx((9 * 60 + 41) / 2000, abs=0.01) and b.n_recorded[0] == b.pulses[0]
    with pytest.raises(ValueError):
        P1.denominators([0.5, 2])
