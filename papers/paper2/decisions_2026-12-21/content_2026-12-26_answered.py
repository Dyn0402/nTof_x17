"""ARCHIVE: the page as Dylan answered it on 2026-12-26 (ten of twelve; DECISIONS.md). Not used by make_page.py.

Text of the Paper II decision page. One entry per decision, in reading order.

ctx: HTML shown before the options ({{fig:name}} and {{hunk:file:id}} are filled by make_page.py).
opts: (value, label, what follows if this is chosen, recommended?). ids and values are the database keys: never rename them.
"""

GROUPS = [
    ("main", "Three decisions that change what the papers say"),
    ("p2", "Smaller choices inside Paper II"),
    ("cross", "Corrections to the other papers"),
    ("open", "Anything else"),
]

DECISIONS = [
 # ------------------------------------------------------------------ main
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

 dict(id="authors", group="main", nav="Authors of Papers II and III", title="Who are the authors of Papers II and III?",
  short="Paper I has its list since 16 December. Papers II and III still have placeholders.",
  ctx="""
<p>You set the author list of Paper I and of the technical report on 16 December, after your meeting with Stephan. It is
D. Neff (corresponding author, INFN Legnaro), S. Aune, I. Mandjavidze, T. Dannely-Lamborion and T. Papaevangelou (all CEA
Saclay). In November you decided that you are first author on both Papers II and III.</p>
{{fig:authors}}
<p>The two other papers have not followed.</p>
<ul>
<li><b>Paper II</b> says “author list undecided”.</li>
<li><b>Paper III</b> has you alone with the addresses of UCLA and CERN, followed by “MX17 collaboration”.</li>
</ul>
<p>This one is about people, so I cannot judge it from the files. Papers II and III are about the reconstruction, so the right list may
differ from that of Paper I. If somebody should be added or left out, please write the names in the note.</p>
""",
  rec="""As a working list I suggest the one of Paper I, with your Legnaro address, so that the three drafts agree. You can still
change it with the co-authors before submission.""",
  opts=[
   ("same", "Use the list of Paper I for both, for now",
    "I put the five names and your Legnaro address in Papers II and III, with a comment that the list is to be confirmed.", True),
   ("other", "A different list",
    "Please write the names, the order and the affiliations in the note, for each paper if they differ.", False),
   ("later", "Leave the placeholders",
    "Nothing changes until you have discussed it with the others.", False)]),

 # ------------------------------------------------------------------ p2
 dict(id="footprint-home", group="p2", nav="Where the footprint calculation goes", title="Where do we document the calculation of the prompt footprint?",
  short="Papers II and III use one result of a calculation that is not described in any paper.",
  ctx="""
<h4>What the footprint is</h4>
<p>Even without any diffusion, the charge of one electron reaches more than one readout strip. We call the width of this
spread the prompt footprint. The model uses 0.30 mm for it. We measured 0.17 to 0.35 mm, depending on the chamber and the
conditions.</p>
<p>We used to say that the avalanche causes it. This is wrong, because the avalanche is only about 0.03 mm wide. In the X view, the
geometry of the board causes it.</p>
{{fig:footprint}}
<p>Each resistive strip lies over the border between two columns of pads. Charge that lands on the strip is therefore seen by both columns at the
same time. I calculated the induced signals for the board as it was built, and this gives the same spread as a Gaussian of 0.26 to
0.34 mm. The range comes from the part of
the signal that the ions induce, which we do not know exactly. This is about the size that we measure.</p>
<h4>Why there is a question</h4>
<p>Paper II quotes the 0.26 to 0.34 mm, and Paper III would quote a second result of the same calculation (at most 0.8 % of the main strip's charge on the
neighbor on the far side of the track). The method, the inputs and the checks are only in our repository. A reader cannot verify the
number.</p>
""",
  rec="""I recommend the technical report. It has no length limit, it already describes the board, and Papers II and III can both cite it.""",
  opts=[
   ("tr", "A section in the technical report",
    "I write one or two pages with the figure, the inputs and the checks. Papers II and III cite it.", True),
   ("appendix", "A short appendix in Paper II",
    "Paper II becomes self-contained and about a page longer. Paper III cites Paper II.", False),
   ("uncited", "No description, only the number",
    "The text says “we calculated”. A referee may well ask for the calculation.", False)]),

 dict(id="budget-chambers", group="p2", nav="Resolution study on A and B only", title="Is it right to study the resolution limit on chambers A and B only?",
  short="Section 5 asks why we are two times worse than the ideal chamber. It uses the two chambers without defects.",
  ctx="""
<p>A simulated, ideal chamber reaches about 0.33°, and the limit comes from diffusion. Our best chambers reach 0.6 to 0.8°. Section 5
looks for the origin of this difference. It removes the events with known problems, such as saturated strips, and it studies the
clean events that remain.</p>
<p>This works on chambers A and B. The three others do not give a useful answer.</p>
{{fig:clean}}
<table class="stack"><thead><tr><th>Chamber</th><th>Why it is not used</th></tr></thead><tbody>
<tr><td>C</td><td>92 % of its tracks have a saturated strip. Only 213 clean events are left.</td></tr>
<tr><td>D</td><td>Only 65 clean events are left in the part of the X view that has a map of the drift direction.</td></tr>
<tr><td>E</td><td>It has no map, and its amplification is not uniform.</td></tr>
</tbody></table>
<p>The resolutions of all five chambers are still given in Section 7. Only the study of the origin is limited to two of them. The draft gives the
reason for C and D in one sentence.</p>
""",
  rec="""I recommend A and B only. A budget from 65 events would have an uncertainty as large as the effect that we look for.""",
  opts=[
   ("ab", "Chambers A and B only", "The text stays as it is.", True),
   ("cd", "Add C and D with their large uncertainties",
    "I add their numbers in one sentence, with a statement that the samples are too small for a conclusion.", False)]),

 dict(id="gain-sharing", group="p2", nav="Charge sharing and gain", title="Do we claim that the charge sharing does not depend on the gain?",
  short="An August analysis found this at the level of 1 to 3 %. I left it out of the draft.",
  ctx="""
<p>Our model describes how the charge of a track is shared between neighboring strips. We measure this at one voltage and use it at
others. This is only correct if the sharing does not depend on the gain.</p>
<p>In August we checked this with a voltage scan of chamber E in the beam (run 66, from 780 down to 580 V). For strips of the same
amplitude, the part of the charge on the neighbors changed by only 1 % in Y and 3 % in X.</p>
<p>I left the claim out for two reasons. First, the check used the old hit times and amplitudes, and not the present waveform
chain. Second, its absolute value (about 0.6) is not the quantity that our model uses. Only the fact that it stays constant is
meaningful.</p>
<p>The paper already contains a related result from the final chain. The angular resolution of chamber A stays the same while the
charge of a track grows by a factor of 13.</p>
{{fig:gain}}
""",
  rec="""I recommend leaving it out. The result with the factor of 13 already makes the point, and it uses the final chain.""",
  opts=[
   ("out", "Leave it out", "The text stays as it is.", True),
   ("redo", "Repeat the check with the present chain, then include it",
    "I reprocess run 66 from the raw waveforms, which we have. If the result holds, it becomes two sentences in Section 2.", False),
   ("old", "Quote the August result with its limitation",
    "One sentence says that at fixed amplitude the hits show no change above 1 to 3 %.", False)]),

 dict(id="ntof-outlook", group="p2", nav="Mention n_TOF in the outlook", title="Should the outlook of Paper II mention the use at n_TOF?",
  short="The draft says what a setup without a reference tracker needs, but it does not say how n_TOF does it.",
  ctx="""
<p>Paper II calibrates each chamber on a reference tracker. At n_TOF there is no reference tracker. A reader who knows our
experiment will wonder how the method works there.</p>
{{fig:ntof}}
<p>The draft says that the angle constants must then come from a bench calibration of the same chamber. It does not mention n_TOF. We
do have methods to check the calibration with the n_TOF data themselves, but they are still developing, and the rule for Paper II has been
to contain no n_TOF analysis.</p>
""",
  rec="""I recommend leaving it out. The method paper is then complete without a result that we would have to defend separately.""",
  opts=[
   ("out", "Do not mention it", "The text stays as it is.", True),
   ("sentence", "One sentence without numbers",
    "It says that the chambers are used at n_TOF with this reconstruction, and that the calibration there will be described with the physics results.", False)]),

 dict(id="small-defaults", group="p2", nav="Four small writing choices", title="Are these four small choices fine?",
  short="I made them while rewriting. None of them changes a conclusion.",
  ctx="""
{{fig:sigma0}}
<ol>
<li><b>The footprint value.</b> The text says that the 0.30 mm of the model lies inside the measured range of 0.17 to 0.35 mm. It does not
give an uncertainty, because the range comes from real differences between chambers and between methods.</li>
<li><b>A dropped number.</b> The first draft said that 59 ± 10 % of the excess resolution is seen when we resample the fit residuals. The newer study in
Section 5 replaces it, and I removed it.</li>
<li><b>The map of the drift direction in the main table.</b> The table shows the waveform fit with and without this map. It shows the two
hit methods without it only, because the map was made from the waveform fit. The text says that the hit-list fit would reach 0.9
to 1.0° with the map. This is still worse than the 0.64 to 0.73° of the waveform fit.</li>
<li><b>The two columns for the five chambers.</b> The resolution table in Section 7 gives each chamber with the map and with the simpler bow
correction, side by side.</li>
</ol>
<p>The numbers for choices 3 and 4 are here.</p>
{{fig:tiers}}
""",
  rec="I recommend keeping all four.",
  opts=[
   ("ok", "All four are fine", "The text stays as it is.", True),
   ("change", "Change something", "Please write in the note which one, and what you prefer.", False)]),

 # ------------------------------------------------------------------ cross
 dict(id="p1-footprint", group="cross", nav="Papers I and TR: footprint wording", title="Correct “the footprint of the avalanche” in Paper I and the technical report?",
  short="Two sentences still blame the avalanche for the prompt footprint. The third one is already gone.",
  ctx="""
<p>This follows from the footprint explained <a href="#footprint-home">above</a>. The avalanche is about ten times narrower than the footprint, so the
sentences are wrong as written.</p>
{{fig:widths}}
<p><b>Paper I, Section 3.</b> A change of a few words.</p>
{{hunk:P1_S03_setup:1}}
<p><b>Technical report, Section 7.</b> The same correction, with one sentence that names the cause.</p>
{{hunk:TR_T7_further_detail:1}}
<p><b>Paper I, Section 2.</b> Nothing is left to do. Your shorter version of this paragraph was applied on 24 December, and it no longer
contains the sentence.</p>
<p>The change in Paper I is also a card on the Writing page. If you answer here, I will close the card.</p>
""",
  rec="""I recommend correcting both sentences.""",
  opts=[
   ("both", "Correct both sentences",
    "I apply the two changes above.", True),
   ("tr", "Correct the technical report only",
    "Paper I keeps its short wording in Section 3.", False),
   ("none", "Change nothing", "The wrong wording stays in Paper I and the report.", False)]),

 dict(id="p1-numbers", group="cross", nav="Paper I: compare like with like", title="Correct the comparison of the two methods in Paper I, Section 4?",
  short="One sentence compares numbers that were computed in two different ways.",
  ctx="""
<p>Paper I says that the usual hit analysis reaches 2.1 and 2.7°, and that our fit reaches 0.7 to 0.8° “with the same statistic”.
The statistic is not the same.</p>
<ul>
<li>The 2.1 and 2.7° use only the tracks that are within 5° of the reference.</li>
<li>The 0.7 to 0.8° uses all tracks.</li>
</ul>
<p>I recomputed our value on the same tracks and with the same definition as the hit analysis. It is 0.64 to 0.73°. The headline resolution of Paper I,
0.8° and 0.7°, does not change, because it is defined with all tracks.</p>
{{fig:like}}
{{hunk:P1_S04_angle:1}}
<p>This is also a card on the Writing page. If you answer here, I will close the card.</p>
""",
  rec="I recommend the correction. It makes the sentence true, and it is slightly in our favor.",
  opts=[
   ("yes", "Correct it", "I apply the change above.", True),
   ("no", "Keep the present numbers", "I would then remove the words “with the same statistic” from the sentence before.", False)]),

 dict(id="p1-pillars", group="cross", nav="Paper I: name the pillars", title="Should Paper I say that the pillars explain part of the resolution?",
  short="We found that the pillars explain about a quarter of the unexplained part. Paper I is blocked because of the pillar mask.",
  ctx="""
<p>Paper I says that part of the resolution has no known origin. In Paper II we now know one piece of it. The pillars that hold the
mesh absorb the electrons that land on them. A track then loses charge at one point, and this turns the fitted angle a little.
They explain 18 to 28 % of what was left (in squared resolution).</p>
{{fig:pillars}}
{{hunk:P1_S04_angle:2}}
<p>This is also a card on the Writing page. If you answer here, I will close the card.</p>
<h4>The connection with the publication block</h4>
<p>You blocked Paper I because we do not know which mask made the pillars. This result does not use the mask file. It uses the grid and the
effective diameter that we measured with tracks (4.49 mm, and 1.25 mm for A and 1.43 mm for B). It would still be strange to
publish a sentence about the pillars while the design section gives a wrong pillar size.</p>
""",
  rec="""I recommend waiting until the mask question is settled, and then adding the sentence together with the corrected pillar
description. Waiting costs nothing, because Paper I cannot be submitted before that.""",
  opts=[
   ("wait", "Add it when the mask question is settled",
    "I note it in the list of things to do when the block is lifted.", True),
   ("now", "Add it now", "I apply the change now. The block stays in place.", False),
   ("no", "Leave it to Paper II", "Paper I keeps “we have not identified the origin of the rest”.", False)]),

 dict(id="p3-fixes", group="cross", nav="Paper III: eleven small fixes", title="Apply the eleven small corrections to Paper III and the references?",
  short="Paper III cites Paper II for results that Paper II does not contain, and it gives a wrong strip width.",
  ctx="""
<p>These corrections follow from the split of the old Paper II. None of them changes a conclusion.</p>
<ul>
<li><b>Seven citations are removed.</b> Paper III cites Paper II for analyses that are Paper III’s own. A reader who follows the
citation would find nothing.</li>
<li><b>One wrong size is corrected.</b> The resistive strips are 486 µm wide, and not 550 µm.</li>
<li><b>One estimate is replaced.</b> The old estimate of the charge on the neighbor strip on the far side of the track was for another strip layout. For our
board the calculation gives at most 0.8 %, and the data show 6 to 7 %. The conclusion of the paragraph becomes stronger.</li>
<li><b>The titles in the reference lists are updated.</b> This concerns Papers I and II in Paper III. The title of Paper III in Paper I was already updated on 24 December.</li>
</ul>
{{fig:strip2}}
<details><summary>Show the nine changes to the text</summary>
{{hunks:P3_S05_measurements}}
</details>
""",
  rec="I recommend applying all of them.",
  opts=[
   ("all", "Apply all of them", "I apply them and rebuild Paper III.", True),
   ("hub", "I want to go through them one by one",
    "Open papers/paper2/review/crosspaper/P3_S05_measurements.review.json in the hub, where you can accept or reject each one.", False),
   ("none", "Not now", "They stay pending.", False)]),

 # ------------------------------------------------------------------ open
 dict(id="other", group="open", nav="Your own points", title="Is there anything else?",
  short="Comments on the draft, questions back to me, or decisions that I did not list.",
  ctx="", rec="", opts=[]),
]
