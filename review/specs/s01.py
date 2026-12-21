TARGET = 'paper2/sections/01_introduction.tex'
OUT = 'P2_S01_introduction'
OUT_DIR = 'paper2/review'
TITLE = 'Paper II, Section 1 (Introduction): update of 2026-12-21'
INTRO = ("The introduction gets the corrections of the audit of 2026-12-21 that touch it: the drift gap is the design "
         "value with the measured 28 to 31 mm next to it, the footprint is no longer attributed to the avalanche and "
         "the induction, the readout is a plane of pads, the bench gas is named once, chamber A carries the paper (D3), "
         "and the calibration uses the reference tracks as well as the chamber's own data. The other suggestions split "
         "sentences joined by colons and semicolons (WRITING_STYLE.md). No number depends on WS2, WS3 or WS4.")
HUNKS = [
    dict(id='1', title='Opening: the micro-TPC mode',
         start=r'A Micromegas with a drift gap of a few centimetres can be read',
         end=r'(the micro-TPC mode~\cite{paperI}).',
         new=r'''A Micromegas with a drift gap of a few centimetres can be read as a small time projection chamber. The electrons
of an inclined track reach the mesh one after the other. The strip on which they land gives one coordinate, and their
arrival time gives the depth. A single plane therefore measures a track segment with its angle. This is the micro-TPC
mode~\cite{paperI}.''',
         note="Style only: the colon and the three joined claims become four sentences. Audit 1h "
              "(crosspaper/findings.md, style)."),
    dict(id='2', title='Opening: why the hit line is biased',
         start=r'A strip collects charge from several drift depths, because the',
         end=r'no choice of threshold or time estimator removes.',
         new=r'''A strip collects charge from several drift depths, because the
charge spreads laterally on its way to the readout, and the one time it reports is an aggregate of them. The resulting
ladder of hit times is compressed, and the track reads too steep. The size of this bias depends on the angle, and no
choice of threshold or time estimator removes it.''',
         note="Style only: the semicolon becomes a full stop, and the last relative clause becomes its own sentence. "
              "No claim changes."),
    dict(id='3', title='The lateral spreads: the footprint is not the avalanche',
         old=r'''The lateral spreads that
mix the depths are few and physical: drift diffusion, the prompt footprint of the avalanche and its induction, and,
on a resistive anode, the spreading of the charge along the resistive strips.''',
         new=r'''Only a few lateral spreads mix the
depths, and all of them are physical. They are the drift diffusion, the prompt footprint with which the charge reaches
the readout, and, on a resistive anode, the spreading of the charge along the resistive strips.''',
         note="WS5 (D5, the origin of sigma0): the avalanche (about 0.025 mm) and the static induction (about 0.05 mm) "
              "cannot give the 0.3 mm footprint. On X it is the imaging by the resistive strips, on Y the spread "
              "along the strip in the first sample (update_2026-12-21/ws5_model/README.md section 1, results.json "
              "sigma0.physics). Section 2 now says this; here the phrase is WS5's proposed wording. The colon list "
              "becomes two sentences."),
    dict(id='4', title='What the model gives up',
         old=r'''What is given up is generality: the model
describes one straight track per fit, not the curved or scattered trajectories a true TPC can follow.''',
         new=r'''The cost of this approach is generality. The
model describes one straight track per fit, not the curved or scattered trajectories that a true TPC can follow.''',
         note="Style only: the colon becomes a full stop."),
    dict(id='5', title='The detector: drift gap, pad plane, gas, chamber A',
         start=r'The detector is the MX17 chamber of~\cite{paperI}:',
         end=r'where it was also rotated to a known angle.',
         new=r'''The detector is the MX17 chamber of Paper~I~\cite{paperI}. It is a resistive-strip bulk Micromegas with a drift
gap of 30\,mm by design. The gaps measured on the five chambers are 28.2 to 31.4\,mm~\cite{paperI}. A single plane of
pads, joined by vias to X and Y strips, gives two views with a pitch of 0.78\,mm. The DREAM front end samples every
strip every 60\,ns. Five chambers (A to E) were measured with cosmic muons in Ar/iC$_4$H$_{10}$ 95/5\,\% on a test
bench, against an external tracker (M3). As in Paper~I, chamber~A carries the main results, and chambers B to E
support them. Chamber~E was also measured in the SPS H4 beam, where it was rotated to a known angle.''',
         note="(a) '30 mm drift gap' is the design value. Paper I v5 05_gas.tex:43-58 measures 28.19 (A, geometric; "
              "28.4 from v x T), 31.4 (B), 29.4 (C, D) and 29.5 mm (E): audit section 4 and crosspaper/findings.md 1c, "
              "new_physics row 4. (b) 'two strip views' becomes the pad plane (audit section 3; Paper I 02_chambers.tex:27-34, "
              "ledger). (c) The bench gas is named once, as crosspaper 1c asks (section 4 later calls it 'the bench gas'); "
              "wording of Paper I 03_setup.tex:28. (d) Dylan's decision D3: chamber A carries the paper, B to E "
              "support it. Paper II keeps British spelling ('centimetres'); the series choice is open (audit 1h)."),
    dict(id='6', title='Outline of the paper; calibration uses the reference',
         start=r'Section~\ref{sec:kernel} measures how charge reaches the',
         end=r'and the test at a known angle.',
         new=r'''\Cref{sec:kernel} measures how charge reaches the
neighbouring strips. \Cref{sec:hitsfail} shows what this does to hit times. \Cref{sec:model} defines the model, the fit
and the calibration, which uses only the chamber's own data and its reference tracks. \Cref{sec:floor} compares the
resolution with what the ionisation and the diffusion allow. \Cref{sec:tiers} compares three reconstructions on the
same events: the hit line, the same model fitted to hit lists, and the waveform fit. \Cref{sec:fleet} gives the
performance of the five chambers and the test at a known angle.''',
         note="(a) Style: the 78-word sentence with four semicolons (the worst one in the paper, audit 1h) becomes six "
              "sentences. Section~\\ref becomes \\Cref, as elsewhere. (b) 'uses the chamber's own data only' is not "
              "true: w0, k_w and the map of the drift direction are fitted to the reference angles "
              "(crosspaper/findings.md 1c, 'Every constant is measured on the chamber's own data'; D1 makes the map the "
              "last step of the chain)."),
]
