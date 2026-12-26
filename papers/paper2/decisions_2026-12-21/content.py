"""Text of the Paper II decision page. One entry per decision, in reading order.

ctx: HTML shown before the options ({{fig:name}} is filled by make_page.py).
opts: (value, label, what follows if this is chosen, recommended?). ids and values are the database keys: never rename them.
The ten questions answered on 2026-12-26 are in DECISIONS.md, and their old text is in content_2026-12-26_answered.py.
"""

#: the first round, answered on 2026-12-26: question, answer, what was done
APPLIED = [
    ("Authors of Papers II and III", "You alone", "Your name and the Legnaro address are on both papers. The four papers also cite each other with the right authors now."),
    ("Home of the footprint calculation", "Technical report", "New Section 2.6 with a figure and a table. Paper II and Paper III cite it. Please read it once."),
    ("Resolution study on A and B", "A and B only", "No change was needed."),
    ("Charge sharing and gain", "Repeat, then include", "Repeated with the present chain. The text is in Section 2 of Paper II, and the result is <a href='#gain-text'>below</a>."),
    ("n_TOF in the outlook", "Do not mention it", "No change was needed."),
    ("Four small choices", "All fine", "No change was needed."),
    ("Wording of the footprint", "Correct both", "Corrected in Paper I, Section 3, and in the technical report. The card on the Writing page is closed."),
    ("Comparison of the two methods", "Correct it", "Paper I now gives 1.0° without the map and 0.64 to 0.73° with it. The card on the Writing page is closed."),
    ("Pillars in Paper I", "Wait for the mask", "Noted in the list for the day when the block is lifted. Please do not accept the pillar text in its card on the Writing page."),
    ("Small corrections to Paper III", "Apply all", "All eleven are applied. I made one of them more precise. The 0.8 % holds for a charge that lands near the edge of a pad column."),
]

GROUPS = [
    ("main", "Still open from the first round"),
    ("new", "New questions that follow from your answers"),
    ("open", "Anything else"),
]

DECISIONS = [
 dict(id="known-angle", group="main", nav="Known angle in the beam", title="How should we quote the known-angle test?",
  short="Papers I, II and III quote 0.98 ± 0.03. The number is fine, but its meaning and its uncertainty are not.",
  ctx="""
<h4>What we measured</h4>
<p>On the cosmic bench we calibrate the angle of each chamber on the reference tracker. The bench therefore cannot tell us
whether the angle scale is right on its own. The SPS beam can. There, chamber E sat on a stage turned by 25.4°, so every
beam track crossed the Y view at a known angle, with a tangent of 0.475. We reconstruct the tracks, take the median
tangent, and divide it by 0.475. A perfect result is 1.</p>
<p>As the figure in the introduction shows, the tangent is <b>w × T / g</b>. The fit gives w. The duration T of the charge
column and the drift gap g have to come from somewhere else, and this is where the question starts.</p>
<h4>Why there is a question</h4>
<p>On the bench, the angle has one more factor, called <b>k<sub>w</sub></b>. It is fitted so that the angles agree with the
reference tracker. For chamber E in Y it is 0.961. Most of k<sub>w</sub> is not physics. It corrects for an error in the gap
that we put into the calculation, which was 30.48 mm for chamber E.</p>
<p>In the beam we used another gap, 28.8 mm, and we still applied the bench k<sub>w</sub>. The 0.98 in the drafts therefore
corrects for an error of a gap that it does not use. We can make the calculation consistent in two ways, and they answer two
different questions.</p>
<ul>
<li><b>Option (a) asks whether the bench calibration still holds in the beam.</b> We take w × T in the beam, divide it by the
same product on the bench, and compare. The gap and k<sub>w</sub> cancel, so neither of them matters.</li>
<li><b>Option (b) asks whether the method gives the right angle with no calibration at all.</b> We leave k<sub>w</sub> out and
use the gap that we measured geometrically, 28.6 ± 0.5 mm.</li>
</ul>
<h4>Why the uncertainty is about 6 %</h4>
<p>Both options need the duration T of the charge column in the beam. In the beam the column loses much of its charge along the
drift. At its end, only 26 to 48 % of the starting charge is left. On the bench we see no such loss. The end of a fading
column is hard to locate, so methods that agree on the bench disagree in the beam.</p>
{{fig:duration}}
<p>We tried four reasonable methods. In the beam, the two that allow for a falling charge read 6 to 11 % longer than the two that
assume a uniform charge. We have no measurement that tells us which one is right. This gives about ± 5 % on the result, and with
the other terms about ± 6 %.</p>
<p>The ± 0.03 in the drafts does not contain this. It is the scatter of the 13 settings around their mean, and it is not the
uncertainty of the mean.</p>
<h4>What the numbers are</h4>
{{fig:conventions}}
<p>Five settings were taken in the final CF<sub>4</sub> gas. The other eight were taken in run 60, while the gas was changing from
CO<sub>2</sub> to CF<sub>4</sub>. They read about 3 % lower in every convention. We would lead with the CF<sub>4</sub> number, because
its gas is known.</p>
""",
  rec="""I recommend (a). Papers I and III use this test to say that the bench calibration still holds at a larger angle, and (a) is
the version that tests exactly this. The central value stays at 0.98. What changes is that the number has one clear meaning and an
honest uncertainty, which is twice as large.""",
  opts=[
   ("a", "(a) Test of the bench calibration, 0.98 ± 0.06",
    "Paper II quotes 0.98 ± 0.06 in CF₄ and 0.95 ± 0.06 during the gas change. Paper I says that the angle “agrees with the bench calibration within about 6 % at 25.4°”, instead of “remains correct”. Paper III cites the same number.", True),
   ("b", "(b) Test without any calibration, 0.97 to 1.02 ± 0.06",
    "Paper II quotes a value that needs no reference tracker, next to the bench’s own 1.03 ± 0.02 in the same quantity. Paper I still needs (a) for its sentence, because Paper I uses the bench calibration.", False),
   ("both", "Both, (a) as the result and (b) in one sentence",
    "Paper II leads with (a) and adds that the uncalibrated value is 1.02 ± 0.06. Papers I and III use (a).", False),
   ("keep", "Keep 0.98 as it is now",
    "The central value and its mixed gaps stay. The Paper II draft already says that the scale is known to about 6 %, but Papers I and III would still say ± 0.03. I advise against it.", False)]),

 dict(id="sps-table", group="main", nav="Beam rows of the main table", title="Which diffusion constant should the beam rows of the main table use?",
  short="The five beam rows use the diffusion measured on the bench. The beam gas diffuses about four times less.",
  ctx="""
<h4>What the table is</h4>
<p>The main table of Paper II (Table 2) compares three ways to get an angle from the same tracks. The <b>hit line</b> takes one time
per strip and fits a straight line. The <b>hit-list fit</b> gives the same hits to our model. The <b>waveform fit</b> gives the
model the full waveforms. The table has a part for the cosmic bench and a part for chamber E in the beam, with five
settings in the CO<sub>2</sub> gas.</p>
<h4>Why there is a question</h4>
<p>The electrons spread sideways as they drift, and the model needs to know by how much. This is the diffusion constant
D<sub>p</sub>. On the bench we measured 0.020. The beam gas was a different mixture, and the gas simulation Magboltz gives only
0.0049 to 0.0054 for it. The table was made with the bench value for all rows, so the beam rows assume too much spreading.</p>
<h4>What changes with the right value</h4>
<p>I repeated the waveform fit with the gas value, on all 3000 tracks of the first setting and on 1000 tracks of each of the others.</p>
{{fig:table}}
<p>The core of the distribution becomes narrower, as expected. However, a few percent fewer tracks land within 5° of the true angle. The likely
reason is extra charge near the track. A model with a wide spread can absorb some of this extra charge, and a
model with the correct spread cannot.</p>
<p>The conclusion of the paper does not depend on this choice. The waveform fit is still better than the hit line, and about a third of the
hit-list fits are still far off.</p>
<h4>What it costs</h4>
<p>The hit-list column was not repeated, because this fit is slow. It takes 3 to 4 s per track. Finishing all three columns needs about 17
hours of processor time, which is a few hours on the desktop. Without it, one row would mix two diffusion constants.</p>
""",
  rec="""I recommend the gas value. A referee will ask why the beam rows use a diffusion constant from another gas. The remaining
computing is modest, and the present paragraph that explains the difference could then be removed.""",
  opts=[
   ("gas", "Use the gas value, and run what is missing",
    "I run the remaining waveform fits and the hit-list fit, replace the five rows, and remove the explaining paragraph.", True),
   ("bench", "Keep the bench value",
    "The table stays as it is. The text already gives the size of the change.", False),
   ("both", "Use the gas value, and state the bench result in the text",
    "The same computing as the first option. One sentence then says how much the result depends on the diffusion constant.", False)]),

 # ------------------------------------------------------------------ new, 2026-12-26
 dict(id="gap-charge", group="new", nav="Two ranges for the footprint", title="Which range do we quote for the calculated footprint?",
  short="I found this while writing the section of the technical report. The 0.26 to 0.34 mm that you saw rests on one of two assumptions.",
  ctx="""
<p>You asked for the footprint calculation in the technical report, and it is now written. The calculation has to assume what happens to a charge
that lands on the bare insulator between two resistive strips. The first page only told you the result for one assumption.</p>
{{fig:gapcharge}}
<ul>
<li><b>The charge stays where it lands.</b> This gives 0.26 to 0.34 mm, the range that we quoted.</li>
<li><b>The charge moves to the nearer strip.</b> This gives 0.32 to 0.44 mm.</li>
</ul>
<p>We have no direct measurement of what this charge does. However, the full simulation of 17 December describes how the sharing varies
across chamber B only if the charge moves. This favors the second range. The measured footprints are 0.17 to 0.35 mm.</p>
<p>The main statement does not change. The resistive strips are enough to explain the footprint in the X view, and the avalanche is not.</p>
""",
  rec="""I recommend quoting both. Neither assumption is proven, and one range alone would look more certain than it is. The drafts already say it this way.""",
  opts=[
   ("both", "Quote both ranges", "The text of Paper II and of the technical report stays as it is now.", True),
   ("stay", "Quote only 0.26 to 0.34 mm", "Paper II gives one range. The technical report keeps the table with both.", False),
   ("move", "Quote only 0.32 to 0.44 mm", "Paper II gives the range that the simulation of chamber B favors. The technical report keeps the table with both.", False)]),

 dict(id="gain-text", group="new", nav="Result of the gain check", title="Is the sentence on the gain fine as it is now?",
  short="I repeated the check with the present chain. The sharing changes by 2 to 3 % when the signal halves.",
  ctx="""
<p>You asked me to repeat the August check with the present waveform chain and to include it if it holds. I used the same voltage scan of chamber E
(run 66, 780 to 580 V), with the waveforms and the present list of bad channels.</p>
{{fig:gainnew}}
<p>The result holds, with two remarks.</p>
<ul>
<li><b>The change is small, but it is not zero.</b> When the signal halves, the share on the neighbors rises by 3.0 ± 0.5 % in X and by
1.7 ± 0.8 % in Y. August gave 3 % and 1 %.</li>
<li><b>The range of the test is limited.</b> The signal changes by a factor of 2 only, although the voltage changes by 200 V. The August note gave
only the voltage. Therefore I do not write that the sharing is independent of the gain.</li>
</ul>
<p>I also fitted the footprint of the model at 780, 680 and 580 V. These fits are not precise enough to add a limit.</p>
<p>Section 2 of Paper II now says that the first-neighbor fraction increases by about 3 % (X) and 2 % (Y) of its value when the signal
decreases by a factor of two.</p>
""",
  rec="""I recommend keeping it. It is a modest statement that we can defend, and it supports the use of one calibration at different voltages.""",
  opts=[
   ("ok", "Keep the text", "Nothing changes.", True),
   ("out", "Take it out again", "The result with the factor of 13 on chamber A then stands alone.", False)]),

 dict(id="thanks", group="new", nav="Acknowledgements of II and III", title="Whom do Papers II and III thank?",
  short="You are now the only author of both papers. They therefore need an acknowledgement for the people who made the data possible.",
  ctx="""
<p>Paper II has no acknowledgements yet, and Paper III has a placeholder. Paper I and the technical report share a text that you gave on 16 December. It
thanks the Saclay bulk laboratory, the CERN MPT workshop, GDD, the P2 group, the n_TOF and DRD1 collaborations and EURO-LABS.</p>
<p>In Paper I, the four co-authors from Saclay are not thanked, because they are authors. In Papers II and III they are not. These papers use the
chambers, the electronics and the beam data of the same project.</p>
<p>I also suggest that you tell the four co-authors about the author lists before the papers are submitted. This is easier before than after.</p>
""",
  rec="""I recommend the text of Paper I, plus one sentence that thanks S. Aune, I. Mandjavidze, T. Dannely-Lamborion and T. Papaevangelou for the
chambers, the readout electronics and the data taking. Please correct in the note who did what.""",
  opts=[
   ("same", "Text of Paper I, plus the four co-authors by name", "I add it to both papers, for you to check.", True),
   ("own", "I write it myself, or a different list", "Please write the names or the text in the note.", False),
   ("later", "Leave it open for now", "Both papers keep a visible placeholder.", False)]),

 dict(id="other", group="open", nav="Your own points", title="Is there anything else?",
  short="Comments on the draft, questions back to me, or decisions that I did not list.",
  ctx="", rec="", opts=[]),
]
