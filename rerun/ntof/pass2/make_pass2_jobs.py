#!/usr/bin/env python3
"""make_pass2_jobs.py -- job lists of the n_TOF pass 2 (phase4/CAMPAIGN.md section 8), from the switches Dylan adopts.

    python rerun/ntof/pass2/make_pass2_jobs.py --code <commit> --switches floor30,seedrank,... [--arms ACD]
                                                [--switches-d headon,t0prior]
                                                [--outdir jobs/] [--chunk 4000] [--out-root Analysis_pass2]

--switches-d gives chamber D its own switches (default: those of --switches).  The test campaign of 2026-12-01 judged
floor30 differently on D than on A and C.  D's WFT_DIAG string then goes to diag_D.txt, and the `tomorrow` chunks
(chamber D, and B if it is included) use it.

The rows are pass 1's: every non-excluded registry row, per-row bundles, and the ledger's canon (D of run_104 and every
D beam row of the L2 era on the L1 pin, in the same sub-directories as pass 1, so ntof_stage3 finds them the same way).
The switches are those of the phase-4 test campaign (phase4/make_jobs.py), so that pass 2 runs exactly what was tested:

    floor30   seed.SIG_FLOOR_LOCAL_MM=30                      (roadmap 4.12)
    t0prior   reco.TWO_TRACK_T0_PRIOR=1                       (4.3)
    seedrank  seed.SEED_RANK=charge,seed.SEED_CAP_AFTER_VETO=1 (4.4)
    headon    --headon-rescue                                 (4.5)
    ringing   --ringing deflect_hits, A and C only            (4.10)
    tctol     --tc-tol A 151 / C 296 / D 535 ns               (4.1)
    osc       D's oscillating-channel bundles                 (4.9; needs --osc-bundles on EOS)

reco.STORE_PROFILES=1 is always on (it changes no fit).  Chamber B gets the seeder switches only (it was not in the
test campaign: say so if it is included).

Output, per flavour, chunks of at most --chunk jobs (one log directory per chunk: an AFS directory holds ~64,000
names, and the condor_submit shim refuses one that would pass 25,000 entries):

    jobs_<flavour>_<k>.txt     testmatch = run_79 and run_81 on A and C (pass 1: median 11.6 h, max 22.8 h)
                               tomorrow  = chamber D (pass 1 max 9.3 h) and B
                               workday   = the other A and C rows (pass 1 max 5.9 h)
    diag.txt                   the WFT_DIAG string (the submit macro diag=)
    SUBMIT.txt                 the condor_submit lines, in the order to submit them
"""
import argparse
import csv
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
NT = os.path.abspath(os.path.join(HERE, '..'))
EOS = '/eos/experiment/ntof/data/x17/july_beam'
BUNDLES = f'{EOS}/Analysis_pass1/bundles'
TC_TOL = {'A': 151, 'C': 296, 'D': 535}
PROF = 'reco.STORE_PROFILES=1'
DIAG = {'floor30': ['seed.SIG_FLOOR_LOCAL_MM=30'], 't0prior': ['reco.TWO_TRACK_T0_PRIOR=1'],
        'seedrank': ['seed.SEED_RANK=charge', 'seed.SEED_CAP_AFTER_VETO=1']}
SWITCHES = ('floor30', 't0prior', 'seedrank', 'headon', 'ringing', 'tctol', 'osc')
LONG_RUNS = {'79', '81'}


def extra_args(sw, arm):
    ex = []
    if 'headon' in sw and arm != 'B':
        ex.append('--headon-rescue')
    if 'ringing' in sw and arm in 'AC':
        ex += ['--ringing', 'deflect_hits']
    if 'tctol' in sw and arm in TC_TOL:
        ex += ['--tc-tol', str(TC_TOL[arm])]
    return ' '.join(ex)


def flavour(run, arm):
    if arm in 'AC':
        return 'testmatch' if run in LONG_RUNS else 'workday'
    return 'tomorrow'


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--code', required=True, help='the deployed code commit (lxplus:~/x17rerun/code_<commit>)')
    ap.add_argument('--switches', default='', help='comma list from: ' + ','.join(SWITCHES) + ' (empty = pass 1)')
    ap.add_argument('--switches-d', default=None, help='the switches of chamber D (and B) if they differ')
    ap.add_argument('--recipe', action='store_true',
                    help='the switches are the recipe of the deployed code (rerun/ntof/ntof_recipe.py, pass2): no '
                         'WFT_DIAG and no ntof_reco arguments.  --switches then only names what the code does, in SUBMIT.txt')
    ap.add_argument('--arms', default='ACD')
    ap.add_argument('--outdir', default='jobs')
    ap.add_argument('--chunk', type=int, default=4000)
    ap.add_argument('--out-root', default='Analysis_pass2', help='EOS directory under july_beam/ for stage 2')
    ap.add_argument('--osc-bundles', default=None, help='EOS directory of the D oscillating-channel bundles (osc)')
    ap.add_argument('--maxmat', type=int, default=60, help='max_materialize per submission (4 cores per job)')
    a = ap.parse_args()
    sw = [s for s in a.switches.split(',') if s]
    bad = [s for s in sw if s not in SWITCHES]
    if bad:
        raise SystemExit(f'unknown switches {bad}; known: {SWITCHES}')
    if 'osc' in sw and not a.osc_bundles:
        raise SystemExit('osc needs --osc-bundles: the EOS directory holding every D bundle of '
                         '$WORK_DATA/ntof_pass1/bundles/pf_osc (only D_E2_beam_L1 and D_E2_cos were uploaded for the '
                         'test). Upload them with a checksum and check the L1 pins first.')
    sw_d = sw if a.switches_d is None else [s for s in a.switches_d.split(',') if s]
    bad = [s for s in sw_d if s not in SWITCHES]
    if bad:
        raise SystemExit(f'unknown switches for D {bad}; known: {SWITCHES}')
    if 'osc' in sw_d and not a.osc_bundles:
        raise SystemExit('osc on D needs --osc-bundles')
    # one order whatever the command line gives, so the WFT_DIAG string is the same text as in the test campaign
    sw, sw_d = [s for s in SWITCHES if s in sw], [s for s in SWITCHES if s in sw_d]
    mk = lambda v: ','.join(sum((DIAG[s] for s in v if s in DIAG), []) + [PROF])
    diag, diag_d = mk(sw), mk(sw_d)
    if a.recipe:
        # the code applies its own recipe; an empty WFT_DIAG, so that no table records a diagnostic override
        diag = diag_d = ''
        sw_args, sw_args_d = [], []
    else:
        sw_args, sw_args_d = sw, sw_d
    sw_of = lambda arm: sw_args if arm in 'AC' else sw_args_d

    lines = subprocess.check_output(
        [sys.executable, os.path.join(NT, 'condor', 'make_ntof_jobs.py'), '--bundles', BUNDLES, '--out', 'OUT',
         '--arms', a.arms, '--per-row', '--unplaced', 'L1'], text=True).splitlines()
    rows = [l.split() for l in lines if l.strip()]
    sys.path.insert(0, NT)
    import ntof_ledger as L  # noqa: E402
    canon = L.load_canon(os.path.join(NT, 'ledger_canon.json'))
    reg = {(r['run'], r['subrun'], r['tag']): r for r in csv.DictReader(open(os.path.join(NT, 'ntof_registry.csv')))}
    out = {}
    for r in rows:
        run, sub, tag, arm, bundle = r[:5]
        u = L.rule_for(canon, reg[(run, sub, tag)], arm)
        if u and u.get('bundle'):
            bundle = f'{BUNDLES}/{u["bundle"]}'
        if arm == 'D' and 'osc' in sw_d and not a.recipe:
            bundle = f'{a.osc_bundles}/{os.path.basename(bundle)}'
        subdir = '/'.join(u['dir'].split('/')[1:]) if u else ''
        od = '/'.join(filter(None, [f'{EOS}/{a.out_root}/stage2', subdir, f'run_{run}', sub, arm]))
        ex = extra_args(sw_of(arm), arm)
        out.setdefault(flavour(run, arm), []).append(' '.join([run, sub, tag, arm, bundle, od] + ([ex] if ex else [])))

    os.makedirs(a.outdir, exist_ok=True)
    open(f'{a.outdir}/diag.txt', 'w').write(diag + '\n')
    if diag_d != diag:
        open(f'{a.outdir}/diag_D.txt', 'w').write(diag_d + '\n')
    dfile = lambda fl: 'diag_D.txt' if fl == 'tomorrow' and diag_d != diag else 'diag.txt'
    cmds, total = [], 0
    for fl in ('tomorrow', 'testmatch', 'workday'):     # the longest first
        v = out.get(fl, [])
        for k in range(0, len(v), a.chunk):
            name = f'{fl}_{k // a.chunk}'
            open(f'{a.outdir}/jobs_{name}.txt', 'w').write('\n'.join(v[k:k + a.chunk]) + '\n')
            cmds.append(f'mkdir log_{name} && condor_submit pass2.sub code=$HOME/x17rerun/code_{a.code} '
                        f'jobfile=jobs_{name}.txt logdir=log_{name} diag="$(cat {dfile(fl)})" cpus=4 mem=4000 '
                        f'flavour={fl} maxmat={a.maxmat}')
            print(f'jobs_{name}.txt  {len(v[k:k + a.chunk]):5d} jobs')
        total += len(v)
    open(f'{a.outdir}/SUBMIT.txt', 'w').write(
        f'# pass 2, code {a.code}, ' + ('recipe of the code (no WFT_DIAG, no arguments): ' if a.recipe else '')
        + f'switches {",".join(sw) or "none (pass 1)"}'
        + (f' (D: {",".join(sw_d) or "none"})' if sw_d != sw else '') + f', arms {a.arms}, {total} jobs\n'
        f'# keep the sum of maxmat over running submissions x 4 cores below 1,000\n' + '\n'.join(cmds) + '\n')
    print(f'{total} jobs; switches: {",".join(sw) or "-"}; diag: {diag}' + (f'; D: {",".join(sw_d) or "-"}; diag_D: {diag_d}' if sw_d != sw else ''))


if __name__ == '__main__':
    main()
