"""stage3_r5 (2026-12-27): the default view of pass 2, and the shape cut of chamber D on unmapped angles."""
import pandas as pd

from sept26_prelim_analysis import pass1_tracks as P1


def test_nomap_keeps_shape_cut():
    d = pd.DataFrame(dict(arm=['D', 'D', 'A'], gated=[False, True, True], gated_nomap=[True, True, True], tanx=0., tanx_nomap=.1,
                          censored_window=False, hv_ok=True, d_shape_ok=[False, True, True]))
    q = P1.nomap(d)
    assert q.gated.tolist() == [False, True, True] and (q.tanx == .1).all()


def test_default_view(tmp_path, monkeypatch):
    monkeypatch.delenv('X17_PASS1_VIEW', raising=False)
    for n, v in (('ntof_pass1', 'stage3_vt'), ('ntof_pass2', 'stage3_r5')):
        for s in ('stage3', 'stage3_vt', 'stage3_r5'):
            (tmp_path / n / s).mkdir(parents=True)
        monkeypatch.setenv('X17_PASS1', str(tmp_path / n))
        assert P1.stage3_dir().name == v
    monkeypatch.setenv('X17_PASS1_VIEW', 'stage3_vt')
    assert P1.stage3_dir().name == 'stage3_vt'
