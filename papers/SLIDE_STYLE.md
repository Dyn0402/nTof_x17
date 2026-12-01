# Writing slide text in Dylan's style

Dylan, 2026-12-01: the INFN 29230 deck was "not bad", but its text was written in the style of his papers. Slide text
looks very different: it is not made of complete sentences. This guide is what was learned from his own decks. Read it
before writing or editing any text that appears **on a slide**: talks, meeting decks, interview decks, and the slide
face of a slide note.

**Status:** confirmed. The INFN 29230 deck was rewritten with this guide the same evening, and Dylan said "this looks
much better" and asked that the style be kept (2026-12-01). The rewrite is a worked example:
`~/Documents/CV/Applications/INFN_Fellowship_29230_LNL_2026/slides/make_deck.py` (README section "Slide-text pass").

`WRITING_STYLE.md` (the paper guide) still applies to everything that is read as prose: speaker notes, the Details
drop-downs of a slide note, READMEs, and explanations in a session. When the two disagree on a slide, this guide wins.

## Sources

- About 45 of his Google Slides decks in Drive "Research", read in full: STAR/UCLA 2021-22 (weekly updates, CF PWG, a
  STAR collaboration meeting, DNP 2021, CPOD 2022, the LANL seminar), Saclay/sPHENIX 2024-25 (cosmic bench, Hourglass,
  Vernier scans, MBD cross section, GDR QCD 2024, the CyMBaL talk, the STAR paper proposal), and n_TOF 2025-26 (test
  beams, weekly X17 meetings, the 3/24 analysis meeting, the IJC and CEA interview talks).
- His hand edits to Claude's text in the Athens and MPGD 2026 decks (git history of `ntof_athens_26/slides`, and the
  MPGD deck as uploaded against as built). These edits are the most direct evidence, so they are quoted below.
- `mpgd26/slides/SLIDE_EDITS_TODO.md` ("Core principle: talk with the figures, not with the text").

Counts quoted here are approximate and are over unique slides (he reuses slides heavily from deck to deck).

## The core rule

**A slide carries fragments, not sentences.** About 85-90 % of his bullets have no grammatical subject, and articles
and the verb "is" are often dropped. The talk supplies the sentences. The slide holds the facts, the result and the
verdict, in as few words as they fit.

| Paper style (wrong on a slide) | Slide style (his) |
|---|---|
| The simulation is still too narrow compared with the data. | Simulation still too narrow |
| Some strips are dead, probably on the connector side. | Some strips dead, probably on the connector side |
| Values smaller than one indicate repulsion. | Values less than 1 → repulsion |
| The angular resolution of the detector is about 2°. | Angular Resolution ~2° (as the title) |

The paper guide's literal-language rules still hold inside a fragment. That means no metaphors, no aphorisms and no
clever compressions. Dylan replaced Claude's title "Our read-out is DREAM — and the γ flash rails every channel of it"
with "Problem: DREAM DAQ Can't Handle Gamma Flash". A fragment drops words. It does not replace plain words with figures
of speech.

## Titles

- **Title Case, no final period.** About 90-97 % of his titles are in Title Case. Small words are usually capitalized
  too ("Detector 0 Is Efficient").
- **Short:** 2 to 7 words, one line.
- **Three kinds, chosen by the slide's job:**
  - A topic as a noun phrase, the most common kind (65-75 %): "Gas Status", "Muon Rates", "Cosmic Test Bench",
    "Beam Width Minimization per Step".
  - A claim that states the result, used on results slides and in talks (10-20 %): "Detector 0 Is Efficient",
    "Repulsion at All Energies", "We Understand Luminosity Decay", "Some Dead Strips Kill Resolution",
    "Stochastic Partitions Fix Problem".
  - A question, used to open a problem or a choice (about 10 %): "Which Beta Star is Optimal?", "Hit Mode?",
    "Where Do We Expect X17?".
- **Fixed patterns he uses:**
  - "X vs Y", with a lowercase "vs" and no period: "Emittance vs Time", "Ratio Distribution : Kurtosis vs Energy".
  - A label and a colon: "Problem: …", "Solution: Stochastic Partitions", "Big Question: Can We Detect Signal Before
    DAQ Saturation?", "Plan A → Plan B: Make the Measurement at Thermal".
  - A topic and a qualifier after a dash or in parentheses: "Describing Head on Collisions - 25cm z Resolution",
    "Counting Rate at Head On (Easy)", "Time Resolution (very roughly)".
- **Keep "I" out of talk titles.** "We" appears in a few claim titles ("We Understand Luminosity Decay").
- In a styled deck with a small section kicker above the title ("X17 AT n_TOF · THE 2026 RUN"), the kicker can stay.
  The title under it still follows the rules above.

## Bullets

- **One line each, typically 4-12 words.** A list item under a header is often 1-4 words ("Reduce noise").
- **At most about 3-5 bullets on a talk slide.** A slide that is only a title and a plot is normal: about 30 % of his
  unique slides, and over half in a logbook or lab-meeting deck.
- **How a bullet starts depends on what the slide does:**
  - Results: a noun phrase and a predicate, with the verb dropped. "Simulation still too narrow". "Most runs close to
    zero, but clear outliers". "Strong proton repulsion observed".
  - Methods: an imperative verb. "Fix beam width at 130 cm in x and y", "Vary beta star and calculate residuals",
    "Divide by mixed standard deviation instead of binomial".
  - Status and plans: "Need to …", "Working on …", "Plan to …", "Will …", "Waiting on …".
  - Interview and CV slides: a past-tense verb. "Took responsibility for organizing and running an SPS test beam",
    "Designed and implemented a synchronization scheme between two independent DAQs".
- **A header and short sub-items** is his standard two-level slide. The header ends in a colon or is a question:
  "Need to:", "Possible Solutions:", "Caveats:", "Key Problem:", "Goal:", "From Here:", "To Do Soon:".
- **The arrow → is a core device** (about 15-25 uses per era). It has three uses:
  - a mapping: "Small variance → lack of clustering", "Plein 2 → Half resist dead";
  - a consequence: "No significant trends with energy or deviations from AMPT observed → no indication of
    non-monotonicity within statistics";
  - an answer or a next step on its own line: "→ n_TOF will cover", "Future update → partition width dependence".
- **"~" means approximately**: "~2°", "~20 % of statistics", "~1 cm off-center". He rarely writes "about".
- **The verdict comes right after the result**, often as a short second fragment: "Not bad.", "Much too large for our
  DREAM DAQ!", "Pretty good!", "Probably overkill".
- **Open questions are bullets that end in "?"**, often several in a row: "Cosmic MIPs? / Gamma Compton edge?",
  "Do we need to order a third bottle?", "Some type of conservation?". A "?" can also hedge a number: "~0.1 mrad?".
- **Hedge honestly, in short words**: seems, looks like, probably, roughly, pretty, likely, "(I think)", "Not sure".
  He states limits plainly on the slide: "Don't really trust either of these calibration methods, but they're all we
  have", "Still no firm conclusions on MBD z efficiency".
- **"!"** marks a surprise, a good result or a key caveat ("Resampled data is correlated!"). Use it about once every
  few slides in a talk, never on every slide. A talk ends with "Thanks for your attention!".
- **Final periods:** none on a fragment. When a bullet holds two short sentences, a period separates them ("Seems to
  work. Not quite homogenous response, but not terrible"). His own decks are inconsistent here; follow this rule and
  keep it the same within a slide.
- **Comma joins are fine** for a result and its caveat: "Some strips dead, probably on the connector side",
  "Pretty stable, don't know if we can trust measurement to this precision anyway".
- **Credit people by name** on the slide: "Takahiro's idea to require ZDC NS trigger", "Thanks to Cheng-Wei",
  "Samy calculated …". Borrowed figures carry the source.

## Who is speaking

- **The default is no subject.** "We" is for a team decision or a question to the room: "Can we make an independent
  measurement?", "We should go to SPS and not Mainz". "I" is rare and appears only in meeting decks, for an opinion or
  an admission ("I think best use of data", "No factor of two, my mistake").
- In a talk, keep "I" off the slide face. In an interview deck the role shows through past-tense verbs ("Led …",
  "Built …"). "I" appears only on the closing slide ("I look forward to discussing the position!"). This agrees with
  his earlier feedback that labels such as "My part" are too direct.

## Numbers

- Put the number in the title or on the figure, not in a sentence. "Angular Resolution ~2°", "Efficiency: 93% on the
  Best Chamber", "41.8 M events".
- Give the value with "~" or as a range, and a share of the total when that is the point ("~80 % of the expected
  yield", "minimum beta star between 75 cm and 79 cm").
- Fit results and settings go as stacked "name: value" lines: "Ratio of amps: 0.73 / Ratio of sigmas: 1.18".
- Gas mixtures: "Ar/Isobutane (95/5)", "He/Ethane 96.5/3.5".
- In a talk, space the units ("30 mm", "11 GeV"). He does this in his polished decks; his weekly decks often do not.

## Figures

- **Most slides are a title and a figure.** Text, if any, is 1-3 takeaway lines under or beside the plot.
- **Callouts on the plot are 1-6 words** and have no period: "Saturate", "Better", "Pretty good", "Look here",
  "Where is zero?", "Dead strip kills y res", "No MUSIC data at 11 GeV".
- **A fixed box of conditions** sits on a data plot: "Argon/Isobutane Gas (95/5) / 30 mm drift gap / Aluminum Frame".
- **One takeaway line, set apart** (in a box or in bold at the bottom): "We should go to SPS and not Mainz",
  "Variance is a good proxy for degree of clustering". This is where a slide's message goes when the title is a topic.
- A legend line explains a colour code in a few words: "BES (black) closer to 1 than AMPT (red)".
- A figure slide in a proposal or a preliminary request has a 1-2 line caption: what is plotted, then "→" and the
  takeaway. "Δσ² vs number of protons per event. Flat dependence justifies taking an average over N → ⟨Δσ²⟩".

## Deck structure

- **Title slide:** title, "Dylan Neff", institution, date, and the meeting. Conference talks add "for the STAR
  Collaboration" or the team.
- **Outline:** only in a long talk. It is a list of 3-6 noun phrases, repeated as section dividers. Shorter talks use
  title-only divider slides instead.
- **Summary of a talk:** 4-5 fragments, in the order result, comparison, outlook. For example (CPOD 2022): "Strong
  signal of proton repulsion found / Present in STAR data as well as AMPT and, to a smaller degree, MUSIC+FIST / STAR
  repulsion magnitude significantly greater than models / Further study needed to identify source and quantify magnitude
  of repulsion / Thanks for your attention!".
- **Outlook in an analysis talk:** "Key Problem: … / Possible Solutions: … / Key Challenges: …" (3/24/26).
- **Weekly meeting:** a "Discussion" agenda slide grouped by place (Saclay / CERN / Logistics), then status slides,
  then "To Do" as imperative fragments, then "Backup".
- **Builds:** one bullet or one callout per click, and the text does not move between clicks.

## Register by audience

| | Weekly or lab meeting | Collaboration or conference talk | Interview talk |
|---|---|---|---|
| Titles | topics; some casual ("Statistics hurt") | topics and claim titles | topics and claim titles |
| Bullets | fragments, up to ~15 words, questions to the room | shorter fragments, fewer questions | past-tense verb fragments |
| Tone | candid ("Not bad.", "Poor man's Geant4") | neutral; no "pretty", "crazy" | neutral, confident, factual |
| Acronyms | as used in the group | spelled out once ("Silicon Vertex Tracker (SVT)") | spelled out once |
| Person | no subject; "I think" allowed | no "I" | no "I" except the closing slide |

For an exam, a job talk or a conference, use the middle or right column. Even there the text stays in fragments. His
most polished summaries (DNP 2021, CPOD 2022, CyMBaL 2024) are still fragment lists.

## What not to copy from his decks

- Typos ("Stong Fit", "Emmitance", "this wext") and unfinished bullets.
- Random capitals inside bullets ("Standard Deviation", "Top strips") and the same term spelled several ways
  (n_TOF / n_Tof / nTof). Use one spelling and one name per thing, as in the paper guide.
- Unrounded precision ("317.1524 mb"). Round to what the claim needs.
- Pasted paper prose. In the 2025 paper-proposal deck, the "Abstract" and "Conclusion" slides are paragraphs from the
  draft. They are paper text, not slide text.

## His edits to Claude's slide text (Athens and MPGD 2026)

| Claude wrote | Dylan changed it to |
|---|---|
| Our read-out is DREAM — and the γ flash rails every channel of it | Problem: DREAM DAQ Can't Handle Gamma Flash |
| So we made a measurement at thermal energies | Plan A → Plan B: Make the Measurement at Thermal (with the bullet "Nothing we tried could recover high energy measurement before July. Let's take the statistics hit and measure at thermal") |
| Situation seems grim | Our Plan B also problematic |
| Tracks image the capsule — and its ²⁷Al pairs are our calibration sample | Demonstrator for future measurement using ²⁷Al pairs – already see good capsule image |
| Head on tracks reasonable and angled tracks approach 1° | Head on tracks reasonable and angled tracks approach physics floor |
| (new slide, his own) | The Problem with Thermals / Statistics disappear |

Lines he wrote himself on the MPGD deck read the same way (typos fixed): "Capsule looks ~1 cm off-center, will confirm after careful
detector/tracking calibration", "Other two detectors more problematic – working to recover", "Correlation implies that
tracks point back to capsule", "Constructed Micromegas µTPCs which measure charged track angle to ~1°".

What the edits show: plain words instead of metaphors ("can't handle" for "rails"), a "Problem:" or "Plan A → Plan B"
label instead of a dramatic sentence, the subject dropped, and the result and its caveat joined by a dash or a comma.

## Example: the INFN 29230 deck (written in paper style on 1 Dec 2026)

| Paper style, as on the slide | Slide style |
|---|---|
| A cross section needs the luminosity. In a Vernier scan, one beam is moved across the other in steps. | Cross section needs luminosity → Vernier scan: move one beam across the other in steps |
| I wrote the simulation and fitted it to the data, to fix the beam parameters that the accelerator cannot measure. | Wrote the beam simulation, fit it to data → beam parameters the accelerator can't measure |
| 79 % of the expected X17 pairs come from 0.1 to 10 MeV neutrons. They arrive within microseconds of the flash, when DREAM is still blind. | ~80 % of X17 pairs from 0.1-10 MeV neutrons / Arrive µs after the flash, DREAM still blind |
| The chambers recover in microseconds. The limit was the read-out, not the detector. | Chambers recover in µs → limit was the readout, not the detector |
| Three nuclear transitions show more e⁺e⁻ pairs than expected at large opening angle. | Excess of e⁺e⁻ pairs at large opening angle, in three nuclear transitions |
| The chambers perform as the measurement requires (title) | Chambers Meet the Requirements |

## Checklist before handing over a slide

1. Is every bullet a fragment of one line, with no subject and no final period?
2. Is the title in Title Case, short, and of the right kind (topic, claim or question)?
3. Is any word a metaphor or a clever compression? Replace it with the plain word.
4. Is a number in a sentence? Move it to the title, the figure or a "name: value" line.
5. Could the figure carry this text? Then cut the text, or make it a 1-6 word callout on the plot.
6. Is there more than about 5 bullets on a talk slide? Cut, or move the detail to the speaker notes or a backup slide.
7. Is the full explanation still needed? Put it in the speaker notes, in complete sentences following `WRITING_STYLE.md`.
