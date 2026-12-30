"""Reduce the --flash-ps runs (hall_ps_run.py) to per-pulse primary-electron
tables.  Every number is primary electrons (W = 26 eV) in the drift gas per
pulse of 8.5e12 protons at the hall model's FLUKA-dump normalisation; the
x0.86 column (x0.43 before the proton number was corrected on 2026-12-27) is
scaled to the measured in-beam neutron flux above 10 MeV.

Estimator: each record is used L times (L = loops), so a per-pulse sum is
Σ_events w q / L.  Its statistical error treats the records as independent:
err² = Σ_records (Σ_its events w q / L)², which includes the record-sample
variance and the transport variance.  Profile and time-histogram errors come
from the scatter of the 10 independent record chunks.

Outputs (results/): hall_ps_summary.json, hall_ps_chambers.csv,
hall_ps_split_{entering,beam,face,creation,time,deposit}.csv,
hall_ps_profiles.csv, hall_ps_bands.csv, hall_ps_time.csv; figures in
/media/ucla/work/nTof_x17/gamma_flash/out/g4/hall_ps_*.png.
"""
import glob
import json
from pathlib import Path

import numpy as np
import pandas as pd
import uproot

from reduce import ARM, origin_cat, species_cat

WORK = Path('/media/ucla/work/nTof_x17/gamma_flash/g4/hall_ps')
RES = Path(__file__).resolve().parent / 'results'
FIG = Path('/media/ucla/work/nTof_x17/gamma_flash/out/g4')
W_EV = 26.0
SCALE = 0.86      # FLUKA normalisation -> measured in-beam neutron flux
OLD_WEIGHTS = 0.5  # the phase space of 2026-12-03 was weighted with 50 000 protons per FLUKA run; it is 100 000. Set to 1 for newer files
CFGS = ['none', 'capsule']
TBANDS = ['<50 ns (incl. <0)', '50-200 ns', '200-1000 ns', '1-10 us', '10-100 us', '>=100 us']
META = json.load(open(WORK / 'station_ps_meta.json'))
CC = META['creation_classes']
PDG = {22: 'photon', 2112: 'neutron', 2212: 'proton', 11: 'e-', -11: 'e+', 211: 'pi+-', -211: 'pi+-',
       1000010020: 'deuteron'}


def entering_cat(pdg, E):
    s = np.array([PDG.get(int(p), 'other') for p in pdg], dtype=object)
    n = s == 'neutron'
    s[n & (E < 1)] = 'neutron <1 MeV'
    s[n & (E >= 1) & (E < 10)] = 'neutron 1-10 MeV'
    s[n & (E >= 10) & (E < 100)] = 'neutron 10-100 MeV'
    s[n & (E >= 100)] = 'neutron >100 MeV'
    return s


def load(cfg):
    E, G, H, nrec = [], [], {}, 0
    files = sorted(glob.glob(str(WORK / cfg / f'{cfg}_c*_t0.root')))
    for k, f in enumerate(files):
        with uproot.open(f) as r:
            run = r['FlashRun'].arrays(library='np')
            n, a, b = int(run['nEvents'][0]), int(run['ps_first'][0]), int(run['ps_last'][0])
            L = n / (b - a) / OLD_WEIGHTS
            nrec += b - a
            e = r['FlashEvt'].arrays(library='np')
            df = pd.DataFrame({'eventID': e['eventID'], 'rec': e['ps_rec'], 'w': e['ps_w'] / L,
                               'pdg': e['ps_pdg'], 'E': e['ps_E'], 'r': e['ps_r'], 't0': e['ps_t'],
                               'cc': e['ps_cc'], 'face': e['ps_face'], 'ib': e['ps_ib'], 'chunk': k})
            for i in range(4):
                df[f'q{i}'] = e['drift'][:, i] / W_EV
                for j in range(6):
                    df[f'q{i}_t{j}'] = e['driftT'][:, i, j] / W_EV
            E.append(df)
            g = r['FlashGroup'].arrays(['eventID', 'arm', 'det', 'particle', 'origin_vol', 'origin_proc', 'edep'],
                                       library='pd')
            g = g[g['det'] == 0].merge(df[['eventID', 'rec', 'w', 'ib']], on='eventID')
            g['q'] = g['edep'] / W_EV
            g['chunk'] = k
            G.append(g)
            for key in r.keys(cycle=False):
                if key.startswith('h'):
                    vals, edges = r[key].to_numpy()
                    H.setdefault(key, []).append(vals / L)
                    H[key + '_edges'] = edges
    ev = pd.concat(E, ignore_index=True)
    ev['cat'] = entering_cat(ev['pdg'].values, ev['E'].values)
    gr = pd.concat(G, ignore_index=True)
    gr['species'] = [species_cat(p) for p in gr['particle']]
    gr['origin'] = [origin_cat(v, p) for v, p in zip(gr['origin_vol'], gr['origin_proc'])]
    gr.loc[gr['origin'] == 'source particle itself', 'origin'] = 'entering particle itself'
    return ev, gr, H, nrec, len(files)


def est(v, rec):
    """per-pulse sum and its error, records independent"""
    s = pd.Series(v).groupby(np.asarray(rec)).sum()
    return float(s.sum()), float(np.sqrt((s ** 2).sum()))


def chunk_err(arrs):
    a = np.array(arrs)
    return a.sum(0), np.sqrt(len(a) * a.var(0, ddof=1))


def table(ev, key, qcols, labels=None):
    rows = []
    for lab, sub in ev.groupby(key):
        row = {key: labels[lab] if labels else lab}
        for c in qcols:
            v, e = est(sub['w'] * sub[c], sub['rec'])
            row[c], row[c + '_err'] = v, e
        rows.append(row)
    return pd.DataFrame(rows)


def flatness(vals, err, edges, lo=-200, hi=200):
    c = 0.5 * (edges[1:] + edges[:-1])
    m = (c > lo) & (c < hi)
    y, e, x = vals[m], err[m], c[m]
    mean = y.mean()
    p, cov = np.polyfit(x, y / mean, 1, w=mean / np.maximum(e, 1e-30), cov='unscaled')
    top, bot = y[x > 100].mean() / mean, y[x < -100].mean() / mean
    return dict(slope_per_10cm=float(p[0] * 100), slope_err=float(np.sqrt(cov[0, 0]) * 100),
                max_over_mean=float(y.max() / mean), min_over_mean=float(y.min() / mean),
                upper10cm_over_lower10cm=float(top / bot), rms_over_mean=float(y.std() / mean))


def edge_ratio(vals, edges):
    c = 0.5 * (edges[1:] + edges[:-1])
    mid = vals[np.abs(c) < 150].mean()
    return dict(low_edge_25mm=float(vals[(c > -200) & (c < -175)].mean() / mid),
                high_edge_25mm=float(vals[(c > 175) & (c < 200)].mean() / mid))


def main():
    RES.mkdir(exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    qa = [f'q{i}' for i in range(4)]
    summary = dict(units='primary electrons in the drift gas per 8.5e12-proton pulse, FLUKA-dump normalisation',
                   scale_to_measured_inbeam_n=SCALE, W_eV=W_EV, arms=ARM, configs={})
    allrows = {n: [] for n in ['entering', 'beam', 'face', 'creation', 'time', 'deposit', 'chambers',
                               'profiles', 'bands', 'time_hist']}
    figdata = {}
    for cfg in CFGS:
        ev, gr, H, nrec, nfiles = load(cfg)
        ev['qm'] = ev[qa].mean(1)
        S = dict(records=nrec, chunks=nfiles, events_with_deposit=len(ev))
        # ---- per chamber
        ch = {}
        for i, nm in enumerate(ARM):
            v, e = est(ev['w'] * ev[f'q{i}'], ev['rec'])
            ch[nm] = dict(e=v, err=e, e_scaled=v * SCALE, err_scaled=e * SCALE)
        v, e = est(ev['w'] * ev['qm'], ev['rec'])
        ch['mean'] = dict(e=v, err=e, e_scaled=v * SCALE, err_scaled=e * SCALE)
        for nm in ARM:
            # ratio error from records: linearise r = Xi/Xm
            xi = ev['w'] * ev[f'q{ARM.index(nm)}']
            d = (xi - ch[nm]['e'] / ch['mean']['e'] * ev['w'] * ev['qm']) / ch['mean']['e']
            ch[nm]['over_mean'] = ch[nm]['e'] / ch['mean']['e']
            ch[nm]['over_mean_err'] = est(d, ev['rec'])[1]
        S['chambers'] = ch
        for nm, c in ch.items():
            allrows['chambers'].append(dict(config=cfg, chamber=nm, **c))
        # ---- splits (a) entering species, (b) beam/field, face, creation class
        qcols = qa + ['qm']
        for name, key, labels in (('entering', 'cat', None), ('beam', 'ib', {0: 'hall field', 1: 'in-beam uncollided'}),
                                  ('face', 'face', {0: 'bottom', 1: 'top', 2: 'side'}),
                                  ('creation', 'cc', dict(enumerate(CC)))):
            t = table(ev, key, qcols, labels)
            t.insert(0, 'config', cfg)
            allrows[name].append(t)
            S['split_' + name] = {str(r[key]): dict(e=r['qm'], err=r['qm_err'], A=r['q2'], A_err=r['q2_err'])
                                  for _, r in t.iterrows()}
        # field by entering species
        t = table(ev[ev['ib'] == 0], 'cat', ['qm', 'q2'])
        S['field_by_entering'] = {r['cat']: dict(e=r['qm'], err=r['qm_err']) for _, r in t.iterrows()}
        # ---- (c) time bands, total and per beam/field
        trow = []
        for j, tb in enumerate(TBANDS):
            for sel, sname in ((slice(None), 'all'), (ev['ib'] == 1, 'in-beam'), (ev['ib'] == 0, 'hall field')):
                sub = ev[sel]
                qm = sub[[f'q{i}_t{j}' for i in range(4)]].mean(1)
                v, e = est(sub['w'] * qm, sub['rec'])
                vA, eA = est(sub['w'] * sub[f'q2_t{j}'], sub['rec'])
                trow.append(dict(config=cfg, band=tb, part=sname, e_mean=v, err=e, e_A=vA, err_A=eA))
        allrows['time'].append(pd.DataFrame(trow))
        S['split_time'] = {r['band']: dict(e=r['e_mean'], err=r['err']) for r in trow if r['part'] == 'all'}
        # ---- (d) depositing species x birth location (mean chamber)
        gr['wq'] = gr['w'] * gr['q'] / 4.0
        drow = []
        for (sp, og), sub in gr.groupby(['species', 'origin']):
            v, e = est(sub['wq'], sub['rec'])
            vb, _ = est(sub['wq'][sub['ib'] == 1], sub['rec'][sub['ib'] == 1]) if (sub['ib'] == 1).any() else (0, 0)
            drow.append(dict(config=cfg, species=sp, origin=og, e_mean=v, err=e, e_mean_inbeam=vb))
        d = pd.DataFrame(drow).sort_values('e_mean', ascending=False)
        allrows['deposit'].append(d)
        S['deposit_by_species'] = d.groupby('species')['e_mean'].sum().sort_values(ascending=False).to_dict()
        S['deposit_by_origin'] = d.groupby('origin')['e_mean'].sum().sort_values(ascending=False).to_dict()
        # ---- profiles (chunk-scatter errors)
        prof = {}
        for i, nm in enumerate(ARM):
            for h, lab in (('hU', 'u'), ('hV', 'v'), ('hUf', 'u_field'), ('hVf', 'v_field')):
                vals, err = chunk_err(H[f'{h}_{i}'])
                edges = H[f'{h}_{i}_edges']
                vals, err = vals / W_EV, err / W_EV
                prof[(nm, lab)] = (vals, err, edges)
                for lo, hi, v_, e_ in zip(edges[:-1], edges[1:], vals, err):
                    allrows['profiles'].append(dict(config=cfg, chamber=nm, axis=lab, lo_mm=lo, hi_mm=hi, e=v_, err=e_))
        S['profile_A'] = {lab: flatness(*prof[('A', lab)]) for lab in ('u', 'v', 'u_field', 'v_field')}
        S['profile_mean'] = {}
        for lab in ('u', 'v'):
            vals = sum(prof[(nm, lab)][0] for nm in ARM)
            err = np.sqrt(sum(prof[(nm, lab)][1] ** 2 for nm in ARM))
            S['profile_mean'][lab] = flatness(vals, err, prof[('A', lab)][2])
        # strip bands
        bands = {}
        for i, nm in enumerate(ARM):
            for V, view in (('V', 'Y-view (v bands)'), ('U', 'X-view (u bands)')):
                q, eq = chunk_err(H[f'hBand{V}q_{i}'])
                q2, _ = chunk_err(H[f'hBand{V}q2_{i}'])
                nw, _ = chunk_err(H[f'hBand{V}nw_{i}'])
                edges = H[f'hBand{V}q_{i}_edges']
                bands[(nm, V)] = (q, q2, nw, edges, eq)
                for lo, a_, b_, c_, e_ in zip(edges[:-1], q, q2, nw, eq):
                    allrows['bands'].append(dict(config=cfg, chamber=nm, view=view, lo_mm=lo, mean_q=a_, mean_q_err=e_,
                                                 q2_over_q=b_ / a_ if a_ > 0 else np.nan,
                                                 n_eff=a_ * a_ / b_ if b_ > 0 else np.nan, deposits_per_pulse=c_))
                c = 0.5 * (edges[1:] + edges[:-1])
                m = np.abs(c) < 180
                S.setdefault('bands', {})[f'{nm} {view}'] = dict(
                    mean_q_per_strip=float(q[m].mean()), q2_over_q_campbell=float(q2[m].sum() / q[m].sum()),
                    q2_over_q_median=float(np.median(q2[m] / q[m])),
                    n_eff_per_strip=float(np.median(q[m] ** 2 / q2[m])),
                    n_eff_from_sums=float(q[m].mean() / (q2[m].sum() / q[m].sum())),
                    mean_q_per_strip_scaled=float(q[m].mean() * SCALE),
                    n_eff_per_strip_scaled=float(np.median(q[m] ** 2 / q2[m]) * SCALE),
                    n_eff_from_sums_scaled=float(q[m].mean() / (q2[m].sum() / q[m].sum()) * SCALE),
                    edge_ratio=edge_ratio(q, edges))
        # time histograms (mean chamber and A)
        tf = [np.array(H[f'hTfine_{i}']) for i in range(4)]
        tl = [np.array(H[f'hTlog_{i}']) for i in range(4)]
        for nmh, arr, edges in (('fine', tf, H['hTfine_0_edges']), ('log', tl, H['hTlog_0_edges'])):
            mean_c = sum(arr) / 4.0
            v, e = chunk_err(mean_c)
            vA, eA = chunk_err(arr[2])
            lo, hi = edges[:-1], edges[1:]
            if nmh == 'log':
                lo, hi = 10 ** lo, 10 ** hi
            dt = hi - lo
            for k in range(len(v)):
                allrows['time_hist'].append(dict(config=cfg, hist=nmh, t_lo_ns=lo[k], t_hi_ns=hi[k],
                                                 e_per_ns_mean=v[k] / W_EV / dt[k], err=e[k] / W_EV / dt[k],
                                                 e_per_ns_A=vA[k] / W_EV / dt[k], err_A=eA[k] / W_EV / dt[k]))
        summary['configs'][cfg] = S
        figdata[cfg] = dict(prof=prof, bands=bands, ev=ev)
        print(cfg, json.dumps({k: round(v['e']) for k, v in ch.items()}), flush=True)

    for n, rows in allrows.items():
        df = pd.concat(rows) if rows and isinstance(rows[0], pd.DataFrame) else pd.DataFrame(rows)
        df.to_csv(RES / f'hall_ps_{n}.csv', index=False, float_format='%.5g')
    json.dump(summary, open(RES / 'hall_ps_summary.json', 'w'), indent=1, default=float)
    figures(figdata, summary)


def figures(fd, summary):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    th = pd.read_csv(RES / 'hall_ps_time_hist.csv')
    # profiles of chamber A
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True)
    for k, (lab, xl) in enumerate((('u', 'x = u across X strips [mm]'), ('v', 'y = v (up) across Y strips [mm]'))):
        for cfg, col in (('none', 'C0'), ('capsule', 'C3')):
            for sub, ls in ((lab, '-'), (lab + '_field', '--')):
                v, e, ed = fd[cfg]['prof'][('A', sub)]
                c = 0.5 * (ed[1:] + ed[:-1]); m = np.abs(c) < 200
                vr = v[m].reshape(-1, 4).sum(1); er = np.sqrt((e[m] ** 2).reshape(-1, 4).sum(1))
                cr = c[m].reshape(-1, 4).mean(1)
                n = vr.mean()
                ax[k].errorbar(cr + (3 if cfg == 'capsule' else 0), vr / n, er / n, ls=ls, color=col, lw=1.2,
                               capsize=0, marker='o', ms=3,
                               label=f'{cfg}, {"all" if sub == lab else "hall field only"}')
        ax[k].axhspan(0.9, 1.1, color='0.85', zorder=0)
        ax[k].set_xlabel(xl)
    ax[0].set_ylabel('chamber A charge / mean (4 cm bins)')
    ax[0].legend(fontsize=8)
    ax[0].set_ylim(0, 2)
    fig.suptitle('Chamber A charge profile from the hall phase space (grey: data ±10 %)', fontsize=10)
    fig.tight_layout(); fig.savefig(FIG / 'hall_ps_profiles_A.png', dpi=130); plt.close(fig)
    # time
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.6))
    for cfg, col in (('none', 'C0'), ('capsule', 'C3')):
        f = th[(th.config == cfg) & (th['hist'] == 'fine')]
        ax[0].step(f.t_lo_ns, f.e_per_ns_mean, where='post', color=col, label=cfg)
        g = th[(th.config == cfg) & (th['hist'] == 'log')]
        ax[1].step(g.t_lo_ns, g.e_per_ns_mean * g.t_lo_ns * np.log(10), where='post', color=col, label=cfg)
    ax[0].set_xlabel('t after the prompt photon [ns]'); ax[0].set_ylabel('electrons / ns per chamber (mean)')
    ax[0].set_yscale('log'); ax[0].legend()
    ax[1].set_xscale('log'); ax[1].set_xlim(1, 1e6); ax[1].set_xlabel('t [ns]')
    ax[1].set_ylabel('electrons per decade of t')
    fig.tight_layout(); fig.savefig(FIG / 'hall_ps_time.png', dpi=130); plt.close(fig)
    # breakdown by entering species
    en = pd.read_csv(RES / 'hall_ps_entering.csv')
    fig, ax = plt.subplots(figsize=(7, 3.6))
    cats = en.groupby('cat')['qm'].max().sort_values(ascending=False).index
    x = np.arange(len(cats))
    for o, (cfg, col) in enumerate((('none', 'C0'), ('capsule', 'C3'))):
        s = en[en.config == cfg].set_index('cat').reindex(cats)
        ax.bar(x + (o - 0.5) * 0.4, s['qm'], 0.4, yerr=s['qm_err'], color=col, label=cfg)
    ax.set_xticks(x); ax.set_xticklabels(cats, rotation=30, ha='right', fontsize=8)
    ax.set_yscale('log'); ax.set_ylabel('electrons per chamber per pulse'); ax.legend()
    fig.tight_layout(); fig.savefig(FIG / 'hall_ps_entering.png', dpi=130); plt.close(fig)
    # bands
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.6))
    for k, (V, view) in enumerate((('U', 'X view (u bands)'), ('V', 'Y view (v bands)'))):
        for cfg, col in (('none', 'C0'), ('capsule', 'C3')):
            q, q2, nw, ed, eq = fd[cfg]['bands'][('A', V)]
            c = 0.5 * (ed[1:] + ed[:-1]); m = np.abs(c) < 200
            ax[k].plot(c[m], q2[m] / q[m], color=col, lw=0.8, label=f'{cfg} <q²>/<q>')
            ax[k].plot(c[m], q[m], color=col, lw=0.8, ls=':', label=f'{cfg} mean q per strip')
        ax[k].set_yscale('log'); ax[k].set_title(f'chamber A, {view}', fontsize=9); ax[k].set_xlabel('mm')
    ax[0].set_ylabel('electrons'); ax[0].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(FIG / 'hall_ps_bands_A.png', dpi=130); plt.close(fig)


if __name__ == '__main__':
    main()
