# WS3 step 5: plain fixes of the known-angle text (collected 2026-12-21, NOT applied)

These fixes hold whatever Dylan decides for D2. None of them changes the quoted 0.98. They are proposals only: the paper
text was not edited (WS6 turns them into review files, after `papers/overleaf.sh status`/`pull`). Line numbers are those
of the repo at commit `f8bb3c1f`. Sources for every number: `rerun/paper1_spsfigs/results/known_angle.json` and
`results.json` in this folder.

`rerun/paper1_spsfigs/README.md` was corrected directly (tan range, 190 V/cm, the gas split, the k_w note, the path of
`vbox.py`, and a pointer to D2).

## 1. The tan range of the 13 settings

- **File:** `papers/paper2/sections/09_fleet_outlook.tex:54-55`
- **Current:** "On the 13 settings that satisfy this, the reconstructed $\tan\theta$ is 0.467 to 0.496, that is
  $0.98\pm0.03$ of the stage value"
- **Why:** the 13 rows at ≥ 190 V/cm read |tan| 0.442 to 0.495 (ratio 0.93 to 1.04). 0.467 is run63 d525, which is at
  182 V/cm and is not one of the 13. A range of 0.467–0.496 cannot average to 0.98 of 0.475.
- **Proposed:** "On the 13 settings that satisfy this, the reconstructed $\tan\theta$ is 0.442 to 0.495, that is
  $0.98\pm0.03$ of the stage value" (the 0.98 itself waits for D2).

## 2. The gas of the 13 settings

- **File:** `papers/paper2/sections/09_fleet_outlook.tex:53-54`
- **Current:** "which is inside the 64-sample window for drift fields of about 180\,V/cm and above in
  Ar/CF$_4$/iC$_4$H$_{10}$. On the 13 settings that satisfy this, ..."
- **Why:** only 5 of the 13 settings are in Ar/CF$_4$/iC$_4$H$_{10}$ 88/10/2 (run62 d600/d700, run63 d575/d625/d675). The
  other 8 are run 60 (ov01, ov07–09, ov11–14), taken during the change from the CO$_2$ mixture to the CF$_4$ mixture
  (`known_angle.json`: gas "Ar/CO2->CF4 TRANSITION"). The two groups read differently (1.001 and 0.968 as now), so the
  split is worth a sentence.
- **Proposed:** "which is inside the 64-sample window for drift fields of 190\,V/cm and above. Thirteen settings
  satisfy this. Five of them were taken in Ar/CF$_4$/iC$_4$H$_{10}$, and eight during the change from the CO$_2$
  mixture to the CF$_4$ mixture. On these 13 settings, ..." Then give the two groups separately, with the numbers of
  the convention Dylan chooses (D2).

- **File:** `papers/tpc_mixing_review/sections/05_measurements.tex:185` (Paper III)
- **Current:** "on the CF$_4$ rows that do have a column velocity ($0.98 \pm 0.03$ of $\tan\ang{25.4}$~\cite{paperI})"
- **Proposed:** "on the rows in the CF$_4$ mixture, and during the change to it, that do have a column velocity
  ($0.98 \pm 0.03$ of $\tan\ang{25.4}$~\cite{paperII})" (the citation is item 4; the number waits for D2).

## 3. The field cut: 190 V/cm, not "about 180"

- **File:** `papers/paper2/sections/09_fleet_outlook.tex:53`
- **Current:** "for drift fields of about 180\,V/cm and above"
- **Why:** the column fits the window from about 180 V/cm, but `tan_known.py` keeps the rows at ≥ 190 V/cm
  (`E >= 190`). The row at 182 V/cm (run63 d525) has a column velocity and is left out.
- **Proposed:** "for drift fields of 190\,V/cm and above" (as in item 2).

## 4. The circular citation

The result belongs to Paper II (§7.1, `sec:knownangle`). Paper I cites Paper II for it, which is right. Paper II and
Paper III point elsewhere.

- **File:** `papers/paper2/sections/06_hits_vs_waveforms.tex:28-29`
  - **Current:** "its accuracy at a known angle with an independent $v$ is shown in~\cite{paperI}."
  - **Proposed:** "its accuracy at a known angle with an independent $v$ is shown in \cref{sec:knownangle}."
- **File:** `papers/tpc_mixing_review/sections/05_measurements.tex:185`
  - **Current:** "~\cite{paperI}"
  - **Proposed:** "~\cite{paperII}"
- **File:** `papers/paper2/hits_daq/DAG_SCORES_2026-11-13.md:12` (internal note)
  - **Current:** "W's own accuracy is Paper I's known-angle check."
  - **Proposed:** "W's own accuracy is Paper II's known-angle check (§7.1)."

## 5. Related, for the D2 rewrite (not plain fixes)

- `papers/paper1_v5/sections/A3_beam_test.tex:74` quotes "$0.981\pm0.03$". The ± is the rms over the 13 settings, not an
  uncertainty of the mean (0.009). Whatever D2 gives, Paper I should quote the same number and the same kind of error
  as Paper II.
- `papers/paper2/sections/09_fleet_outlook.tex` §7.1 does not say that the bench $k_w$ enters the beam tangent. After
  D2, one sentence must say which scale is used.
- `papers/paper2/sections/04_forward_model.tex:72-75` (askDylan on $k_w$) and `:114-116` (askDylan on the CF$_4$ D_p)
  are answered by D2 and WS4.
- `papers/paper1_v5/sections/04_angle.tex:64-66` ("the angle scale is $0.98\pm0.03$ ... The angle scale therefore
  remains correct at an angle larger than those the bench can reach") depends on D2: see `KNOWN_ANGLE_D2.md` §5.
