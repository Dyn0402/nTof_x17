"""Test of rerun/ntof/ringing/live_cm.py on made-up waveforms: pytest rerun/ntof/tests/test_live_cm.py"""
import numpy as np
from rerun.ntof.ringing import live_cm as L

def make(n=200, seed=0):
    r = np.random.default_rng(seed); t = np.arange(20) * 60.
    A = 300 + r.normal(0, 12, (n, 20, 512)); cm = 150 * np.sin(2 * np.pi * t[None] / 370 + r.uniform(0, 6.3, (n, 1)))
    beta = np.ones(512); beta[::17] = 0.1
    A += cm[..., None] * beta
    early = np.arange(n) % 2 == 0                       # half of the events: 60 % of the channels blocked
    blk = np.zeros((n, 512), bool); blk[early, :310] = True
    A = np.where(blk[:, None], 330 + r.normal(0, 1.5, A.shape), A)
    return A.astype(np.float32), blk, beta

def test_state_common_mode_and_signal():
    A, blk, beta = make(); R = L.Ref(A)
    assert not R.never.any() and np.allclose(R.beta, beta, atol=.05) and abs(np.median(R.noise) - 12) < 1.5
    pulse = np.zeros((20, 512), np.float32); pulse[8:14, 400:405] = 200; pulse[8:14, 100:105] = 200
    for i in range(10):
        W, b = R.correct(A[i]); W2, b2 = R.correct(A[i] + pulse * ~blk[i])
        assert (b == blk[i]).mean() > .995 and (W[:, b] == 0).all()
        assert W[:, ~b].std() < 15                       # the wave (rms 106) is gone although most channels are blocked
        assert abs((W2 - W)[8:14, 400:405].mean() - 200) < 6
        if blk[i].any(): assert np.abs(W2 - W)[:, :310].max() == 0

def test_plain_median_fails_here():
    A, blk, _ = make(); X = A[0].reshape(20, 8, 64); P = (X - np.median(X, 2)[..., None]).reshape(20, 512)
    assert P[:, 310:320].std() > 50

def test_short_runs():
    b = np.zeros(512, bool); b[10:13] = True; b[100:120] = True
    assert L.short_runs(b, np.arange(512.)) == [10, 11, 12]


def test_ac():
    r = np.random.default_rng(1); A, blk, beta = make(seed=1); t = np.arange(20) * 60.
    c = 150 * np.sin(2 * np.pi * t / 370)[:, None]; b2 = beta + .5 * np.sin(np.arange(512) / 15.)     # another coupling, smooth along the channels, in one event
    X = (300 + r.normal(0, 12, (20, 512)) + c * b2).astype(np.float32); pulse = np.zeros((20, 512), np.float32); pulse[8:14, 400:405] = 200
    W0 = L.Ref(A).correct(X)[0]; weak = 300 + .15 * c * beta.clip(.5) + r.normal(0, 2, (20, 512))      # the last: an event with weak pick-up
    try:
        L.AC = True; R = L.Ref(A); assert not R.correct(weak.astype(np.float32))[1].any() and (R.correct(A[0])[1] == blk[0]).mean() > .995
        W = R.correct(X)[0]; Wp = R.correct(X + pulse)[0]; q = R.correct(A[1])[0]
    finally: L.AC = False
    assert W0.std() > 30 and W.std() < 15                 # rest of the wave: 0.5 x 106 / sqrt 2 = 37 without the refit
    assert abs((Wp - W)[8:14, 400:405].mean() - 200) < 15
    assert np.abs(q - L.Ref(A).correct(A[1])[0]).max() < 1 # nothing rings: unchanged


def test_supported():
    from types import SimpleNamespace as N
    pos = np.arange(40) * .78; W = np.zeros((40, 20)); nz = np.full(40, 10.); miss = np.zeros((40, 20), bool); miss[:20] = True
    P = dict(pos=pos, W=W, noise=nz, missing=miss); f = N(p0=pos[10], tan_theta=0.)
    assert not L.supported(P, f)                         # on blocked strips only
    W[20, 5], W[21, 6] = 400, 60
    assert L.supported(P, N(p0=pos[19], tan_theta=0.))   # at the edge, two working strips show it
    W[21, 6] = 0
    assert not L.supported(P, N(p0=pos[19], tan_theta=0.))
    assert L.supported(P, N(p0=pos[32], tan_theta=0.))   # no blocked strip in the column: never touched
    assert L.supported(dict(P, missing=None), f)
