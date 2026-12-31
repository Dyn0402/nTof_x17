"""toy closure of wall_bars.position: pulses made from the table must come back without bias and with the stated error"""
import numpy as np, pytest
from ntof_scint_stack import wall_bars as wb
T = wb.load()

def toy(arm, n=40000, seed=1):
    r = np.random.default_rng(seed); q = T[T.arm == arm].sort_values(['grp', 'bar']); g, b = r.integers(0, 4, n), r.integers(0, 4, n); c = lambda k: q[k].to_numpy(float).reshape(4, 4)[g, b]
    v = r.uniform(-150, 150, n); run = r.integers(84, 163, n); lr = c('lr0') + c('lr_slope') * v + c('lr_drift') * (run - 120) + c('lr_rms') * r.normal(size=n)
    dt = np.where(r.random(n) < c('dt_core'), c('dt0') + c('dt_slope') * v + c('dt_rms') * r.normal(size=n), r.uniform(-30, 30, n)); u = wb.EDGE0 + 100 * g + 25 * (b + r.random(n)) + c('sigma_u') * r.normal(size=n)
    return g, b, v, run, 30 * np.exp(lr / 2), 30 * np.exp(-lr / 2), dt, u

@pytest.mark.parametrize('arm', list('ABCD'))
def test_closure(arm):
    g, b, v, run, a1, a2, dt, u = toy(arm); f = lambda **k: wb.position(T, arm, g, a1, a2, dt, 0 * dt, run, **k)
    x, e, p = f(u=u); x0, e0, _ = f(); assert abs(np.median(x - v)) < 4 and abs(np.std((x - v) / e) - 1) < .08 and np.allclose(p.sum(1), 1)
    assert np.std(x - v) < np.std(x0 - v) and abs(np.std((x0 - v) / e0) - 1) < .08

def test_missing_end():
    v, e, p = wb.position(T, 'A', [1, 1], [20., np.nan], [20., 20.], [0., 0.], [0., 0.], [100, 100]); assert np.isfinite(v[0]) and np.isnan(v[1])
