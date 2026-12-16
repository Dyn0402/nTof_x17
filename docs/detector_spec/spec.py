"""The MX17 Micromegas module as we understand it: the data behind the detector-spec page.

Every number here is taken from the Geant4 module description, which is the single source of truth for the
stack, or from the notes and measurements behind it:

  MX17_Geant/shared/MX17ModuleGeometry.hh        AsBuiltSpec(): every thickness and transverse face
  MX17_Geant/design/GEOMETRY_FROM_CAD.md          what the mechanical STEP file says (2026-06-05 export)
  MX17_Geant/design/NEEDED_INPUTS.md              the register of what the model assumes
  MX17_Geant/design/RESPONSE_SIM_PLAN.md          ESL, coverlay adhesive, sheet resistance (response side)
  nTof_x17/docs/detector_spec/stackup_3498A/      the readout board: production stack-up from Bertrand Mehl (2026-12-14)
  MX17_Geant/src/DetectorConstruction.cc          material densities and compositions
  nTof_x17/common/mx17_active_area.py             the measured efficient area (Y-edge passivation)
  nTof_x17/sept26_prelim_analysis/STATUS.md       chamber B field cage, the gas chain, per-chamber state
  nTof_x17/docs/detector_spec/FIELD_CAGE.md       the field cage: rings from the CAD, assembly, resistor chain

If one of those changes, change it here and rebuild (build_page.py). Status of each value:

  ok    measured, or confirmed by someone who built or ran the detector
  cad   read from the mechanical CAD or the production gerbers (a drawing, not a measurement)
  asm   assumed: a placeholder or a guess the model runs on
  open  unknown; the model does not use it, or uses a scan
"""

UPDATED = "2026-12-16"
TITLE = "MX17 Micromegas: detector specification for review"
SLUG = "mx17-detector-spec"
FEEDBACK_ENDPOINT = ("https://script.google.com/macros/s/AKfycby6urhEQy27p2JtRg2o4W60exJZgpk1ALF-YGcUrHJQE2rBKHbfvmI3SJwz"
                     "o_kET3Gt/exec")   # shared with facilities/budget.html; this page sends page="detector"
CONTACT = "dylan.neff@cern.ch"

STATUS = {
    "ok":   ("Confirmed", "measured, or confirmed by someone who built or ran it"),
    "cad":  ("CAD / gerber", "read from the mechanical drawing or the production gerbers"),
    "asm":  ("Assumed", "a placeholder the simulation runs on"),
    "open": ("Unknown", "not known; please tell us"),
}

GROUPS = [
    ("entrance", "Entrance window and drift"),
    ("amp", "Mesh and amplification"),
    ("readout", "Resistive layer and readout board"),
    ("back", "Backing"),
    ("lateral", "Frames, field cage, front-end"),
]

# --------------------------------------------------------------------------------------------- the elements
# side: thickness in mm drawn in the side view (None: not a layer of the stack); x0/x1 transverse extent in mm in
# the active-area frame (the readout board and everything behind it sit offset +15 mm).
P = lambda k, v, st, src="": dict(k=k, v=v, st=st, src=src)

ELEMENTS = [
    dict(id="window", group="entrance", name="Gas window (front foil)", color="mylar",
         short="Mylar 60 µm + 0.2 µm Al",
         params=[P("Material", "Mylar (PET)", "cad", "CAD part name"),
                 P("Thickness", "60 µm", "cad", "STEP solid; the sims used 40 µm before 2026-08-06"),
                 P("Aluminium coating", "0.2 µm (200 nm), one side, facing away from the chamber", "ok", "Stephan Aune, 2026-12-15"),
                 P("Face", "440 × 440 mm", "cad"),
                 P("Free span (flange aperture)", "400.2 mm", "cad"),
                 P("Bulge under overpressure", "8 mm sag (Hencky, ~3 mbar assumed)", "asm", "NEEDED_INPUTS §2; p^⅓ scaling, 1–10 mbar → 6–12 mm")],
         notes="The window is the gas seal, not the drift cathode: the cathode is a separate copper-clad kapton foil "
               "5 mm further in. The CAD carries no coatings, so its silence about the aluminium is not evidence "
               "of absence. The run budget plans new aluminised-mylar windows for all four chambers.",
         questions=["q_window", "q_bulge"]),
    dict(id="flange", group="entrance", name="Window flange and gas gap", color="gas",
         short="5 mm of gas, Al ring",
         params=[P("Flange", "aluminium ring, 440 mm outer, 400.2 mm aperture, 5.000 mm thick", "cad"),
                 P("Gap window → cathode", "5.0 mm of chamber gas", "cad"),
                 P("Is the gap flushed by the chamber gas flow?", "assumed yes (modelled as chamber gas)", "asm")],
         notes="Field-free in the model: charge liberated here does not drift to the mesh.",
         questions=["q_flange"]),
    dict(id="cathode", group="entrance", name="Drift cathode", color="kapton",
         short="Kapton 50 µm + Cu",
         params=[P("Foil", "Kapton (polyimide), 50 µm", "cad"),
                 P("Copper cladding", "9 µm, one side", "ok", "S. Aune, 2026-12-15 (side facing the gas assumed)"),
                 P("Face", "406 × 406 mm", "cad"),
                 P("HV", "−HV through the drift channel; 600–800 V at n_TOF (700 V = 233 V/cm in production)", "ok", "HV monitor")],
         questions=["q_cathode"]),
    dict(id="drift", group="entrance", name="Drift gap", color="drift",
         short="30.000 mm",
         params=[P("Gap, cathode → mesh", "30.000 mm (the Al frame is the spacer)", "cad", "GEOMETRY_FROM_CAD; gas in the model 29.991 mm, the Cu takes 9 µm"),
                 P("Transverse (inside the field cage)", "406.76 × 406.76 mm", "cad"),
                 P("Gas at n_TOF", "Ar/iC₄H₁₀ 90/10, flowed in series A → B → C → D → exhaust", "ok"),
                 P("Gas on the June cosmic bench", "Ar/iC₄H₁₀ 95/5", "ok"),
                 P("Water in the gas", "implied by the measured drift velocity, and rising along the chain A → D", "ok", "inferred from v against Magboltz, not a hygrometer"),
                 P("Drift field", "233 V/cm at 700 V (production)", "ok")],
         notes="The CAD puts the readout board top 0.1 mm inside the frame's z range; the model keeps "
               "kapton → mesh at exactly 30.000 mm (NEEDED_INPUTS §8).",
         questions=["q_drift"]),
    dict(id="mesh", group="amp", name="Micromesh", color="mesh",
         short="Asada MS-400/19, calendered to 23 µm",
         params=[P("Type", "Asada MS-400/19, woven stainless steel (hard mesh type MS)", "ok", "Dylan, 2026-12-14; Asada catalogue, hard mesh type MS"),
                 P("Steel grade", "stainless; grade unknown (X0 of AISI 316 used)", "asm", "the catalogue page does not give the grade; Dylan, 2026-12-16"),
                 P("Wire diameter", "19 µm", "ok", "Dylan, 2026-12-14; Asada catalogue, hard mesh type MS"),
                 P("Opening", "45 µm → pitch 63.5 µm (400 wires per inch)", "ok", "Dylan, 2026-12-14; Asada catalogue, hard mesh type MS"),
                 P("Thickness", "23 ± 1 µm (middle calender); 42 ± 2 µm as woven", "ok", "Dylan, 2026-12-14; Asada catalogue, hard mesh type MS"),
                 P("Tension", "12 N/cm", "ok", "S. Aune, 2026-11-24"),
                 P("Areal mass", "0.0071 g/cm² = 8.9 µm of solid steel, 0.05 % X0", "asm",
                   "π·19²/(2·63.5); calendering removes no steel; the crimp of the wires (about +5 %) is not included"),
                 P("Geant4 model", "23 µm slab of steel at fill 0.388 (the areal mass of the weave)", "ok",
                   "MX17ModuleGeometry.hh, 2026-12-14; it was an 11 µm slab with 0.0018 g/cm² from 2026-11-18"),
                 P("Garfield model", "woven 19 µm wires on a 67 µm pitch, not calendered; electron transparency 0.990 at 333 V/cm", "asm",
                   "not redone for the 63.5 µm pitch and the 23 µm thickness"),
                 P("Optical transparency", "49 % (catalogue; (44.5/63.5)²)", "ok", "Dylan, 2026-12-14; Asada catalogue, hard mesh type MS"),
                 P("Face", "410 × 410 mm", "cad"),
                 P("Potential", "ground; the resistive strips carry +HV. Built floating (mesh cut on Kapton tape) to give access to it; otherwise grounded explicitly with jumpers at the corners", "ok", "Dylan, 2026-12-16")],
         notes="The mesh spec moves three things: its areal mass (backscatter and conversions next to the gap), "
               "the electron transparency, and where the effective electrode plane sits. In the woven field map the "
               "equivalent plane is ~8 µm inside the weave, so the effective gap is 158 µm. That map is for an uncalendered "
               "weave on a 67 µm pitch. Our mesh is calendered to 23 µm on a 63.5 µm pitch, which moves that plane down "
               "a few µm and raises the gap field by ~1–2 %. The map is not redone.",
         questions=["q_mesh", "q_calender"]),
    dict(id="ampgap", group="amp", name="Amplification gap", color="amp",
         short="150 µm",
         params=[P("Gap, resistive strips → mesh underside", "150 µm", "ok", "Dylan, 2026-08-06; the 128 µm bulk standard is not ours"),
                 P("Amplification HV", "490 V on the bench; 520–560 V at n_TOF", "ok", "HV logs"),
                 P("Field", "490 V / 150 µm = 32.7 kV/cm nominal; 31.0 kV/cm mid-gap in the woven-mesh map", "asm")],
         questions=["q_ampgap"]),
    dict(id="pillars", group="amp", name="Bulk pillars", color="pillar",
         short="Ø 0.6 mm mask, 0.7–1.05 mm as built, 4.68 mm grid",
         params=[P("Diameter (mask)", "0.6 mm", "cad", "3498A_bulk.gbr"),
                 P("Diameter (as built, June 2026 bulk)", "0.69 mm across the top of the cap, 1.05 mm across the ring around it; footprint 0.75–1.0 mm (Stephan's labels: top 940, bottom 670 µm)", "ok",
                   "microscope photos of 2026-06-11/18, docs/detector_spec/microscope_2026-12-15/FINDINGS.md §4"),
                 P("Grid", "85 × 85 on a 4.68 mm pitch, spanning ±196.56 mm", "cad", "exact in the gerber"),
                 P("Height", "the amplification gap, 150 µm", "ok"),
                 P("Material", "photoimageable coverlay (modelled as kapton)", "asm"),
                 P("Dead area", "1.3 % of the gap for 0.6 mm; 2.0–3.6 % for the 0.75–1.0 mm footprint measured", "ok")],
         questions=["q_ampgap"]),
    dict(id="esl", group="readout", name="Resistive strips (ESL)", color="esl",
         short="0.486 mm on 0.78 mm, 10 µm thick?",
         params=[P("Strip width", "486 ± 5 µm at the foot (June 2026 print)", "ok",
                   "microscope photos, docs/detector_spec/microscope_2026-12-15/FINDINGS.md §3; adopted for chambers A–E by Dylan, 2026-12-16. Replaces 550 µm (memory) and 100 µm (Stephan, tbc)"),
                 P("Gap / pitch", "294 / 780 ± 3 µm (June 2026 print): the pad pitch, with the gaps over the pad centres", "ok",
                   "as above; strip pitch / pad pitch = 0.997 ± 0.004 in the same photos; 780 µm also on the bare copper bus. Replaces 250 / 800 µm. Jan–May 2026 boards had another print (the M-Cube screen): 683 µm pitch, 200 then 295 µm wide. Chambers A, B and E show none of its 683 µm beat in their cosmic data (FINDINGS §10), so A–E carry the June print. Adopted by Dylan, 2026-12-16"),
                 P("Orientation", "along y (\"vertical\")", "ok", "Dylan, 2026-08-07; microscope photos (strips run from the HV bus at the y ends)"),
                 P("Number", "about 528 strips over the 412 mm deposit", "asm", "412 mm boundary from 3498A_top-resist.gbr; 412 / 0.78 = 528. Geant4 builds 527, an odd number, so that a gap lies over every pad centre"),
                 P("Thickness (print depth)", "10 µm", "open", "Dylan: \"something like 10 µm\"; was a 100 µm guess before 2026-08-07"),
                 P("Paste", "screen-printed ESL resistive paste; grade unknown", "open"),
                 P("Paste in Geant4", "C/H/O organic, 1.4 g/cm³ (no carbon loading)", "asm"),
                 P("Sheet resistance", "4.0 ± 0.7 MΩ/□ from the two-bar probe on three sanded boards; 2.9 with a chamber scatter of 0.7 from the RC fit on chambers A–D", "ok", "stephan_bulklab_notes_2026-12-08/TRANSCRIPTION.md"),
                 P("Grounding / HV feed", "copper bus strips at both y-ends of the active area, nothing in between", "ok", "Dylan, 2026-08-07")],
         notes="The strips are the first solid the avalanche sees and they set how charge spreads to the neighbouring "
               "readout strips, which is the effect that biases hit times (RECONSTRUCTION_BASIS.md). Their "
               "thickness sets the depth of the gas grooves between them; the sheet resistance and the insulator "
               "under them (next layer) together set the spreading time.",
         questions=["q_esl_geom", "q_esl_depth", "q_esl_r", "q_passivation"]),
    dict(id="coverlay", group="readout", name="Insulator under the resistive strips", color="kapton",
         short="Upilex 25 µm + prepreg 28 µm",
         params=[P("Polyimide", "25 µm UBE Upisel (Upilex), the top face of the board", "ok", "B. Mehl (CERN MPT), production stack-up, 2026-12-14"),
                 P("Prepreg under it", "28 µm EM-528 (1 × 28)", "ok", "B. Mehl (CERN MPT), production stack-up, 2026-12-14"),
                 P("Prepreg left over the pads after pressing", "20.8 to 28 µm", "open",
                   "28 µm if the sheet value is the pressed thickness; 20.8 µm if the resin fills the gaps between the 30 µm pads"),
                 P("Effective insulator, resistive strips → pads", "44 to 58 µm (as kapton of permittivity 3.5)", "asm",
                   "docs/detector_spec/stackup_3498A/README.md; permittivities from data sheets"),
                 P("Response model as shipped", "50 µm kapton + 18.8 µm glue = 70.5 µm effective", "asm",
                   "superseded by the production stack-up; still the default of the solver"),
                 P("Response model, production insulator", "kernels of the central case exist (53 µm effective); prompt capture +0.8 %, capacitance ×1.29", "asm",
                   "MX17_Geant PRODUCTION_INSULATOR_2026-12-14.md"),
                 P("Face", "470 × 470 mm (board)", "cad")],
         notes="This thickness and the ESL sheet resistance trade off exactly in the charge-spreading time, so the "
               "data cannot separate them. The production stack-up makes the insulator thinner than the response model "
               "assumed, so the sheet resistance inferred from the charge spread drops by a factor 1.2 to 1.5.",
         questions=["q_kapton"]),
    dict(id="pcb_l3", group="readout", name="PCB L3: top copper (contacts)", color="cu",
         short="Cu 30 µm, outside active only",
         params=[P("Copper", "30 µm (9 µm plated to 30 µm)", "ok", "B. Mehl (CERN MPT), production stack-up, 2026-12-14"),
                 P("Finish", "Ni/Au: about 5 µm Ni, 0.1 µm Au", "ok", "B. Mehl (CERN MPT), production stack-up, 2026-12-14"),
                 P("Carries", "connector pads and the contacts of the resistive strips", "ok", "B. Mehl (CERN MPT), production stack-up, 2026-12-14"),
                 P("Coverage", "0 inside the 399.36 mm window; 0.34 outside", "cad", "gerbers, analyze_cu_coverage.py")],
         notes="The top copper lies on the polyimide, at the level of the resistive strips. Geant4 places it under the "
               "polyimide, in the slab that is the 28 µm prepreg inside the active area. This moves copper that is "
               "outside the active area by 25 µm and changes nothing inside it.",
         questions=[]),
    dict(id="pcb_l4", group="readout", name="PCB L4: pads", color="cu",
         short="0.68 mm pads, 0.78 mm pitch",
         params=[P("Pattern", "512 × 512 square pads, 0.68 mm, on a 0.78 mm pitch", "cad", "every one of the 262 144 flashes checked"),
                 P("Active area (metallised)", "399.36 × 399.36 mm (512 × 0.78)", "cad"),
                 P("Copper", "30 µm (9 µm foil plated to 30 µm, ± a few µm)", "ok", "B. Mehl (CERN MPT), production stack-up, 2026-12-14"),
                 P("Coverage", "0.760 inside the window", "cad")],
         questions=["q_readout"]),
    dict(id="pcb_l5", group="readout", name="PCB L5: Y strips", color="cu",
         short="dot + bus along y",
         params=[P("Pattern", "Ø 0.50 mm dot per cell + 0.098 mm bus along y", "cad"),
                 P("Channels", "512 at 0.78 mm", "cad"),
                 P("Copper", "17 µm (can be a little less after the surface preparation for pressing)", "ok", "B. Mehl (CERN MPT), production stack-up, 2026-12-14"),
                 P("Coverage", "0.458 inside the window", "cad")],
         questions=["q_readout"]),
    dict(id="pcb_l6", group="readout", name="PCB L6: X strips", color="cu",
         short="dot + bus along x",
         params=[P("Pattern", "Ø 0.50 mm dot per cell + 0.098 mm bus along x", "cad"),
                 P("Channels", "512 at 0.78 mm", "cad"),
                 P("Copper", "17 µm (can be a little less after the surface preparation for pressing)", "ok", "B. Mehl (CERN MPT), production stack-up, 2026-12-14"),
                 P("Coverage", "0.457 inside the window", "cad")],
         questions=["q_readout"]),
    dict(id="pcb_l7", group="readout", name="PCB L7: via lands", color="cu",
         short="lands of the pad vias",
         params=[P("Copper", "30 µm (9 µm foil plated to 30 µm)", "ok", "B. Mehl (CERN MPT), production stack-up, 2026-12-14"),
                 P("Carries", "only the 0.65 mm land at the foot of each pad via (not a ground plane)", "ok", "B. Mehl (CERN MPT), production stack-up, 2026-12-14"),
                 P("Coverage", "0.53 inside the window, 0.06 outside", "cad"),
                 P("Vias", "Ø 0.25 mm, one per pad, L4 to L7, not filled", "ok", "B. Mehl (CERN MPT), production stack-up, 2026-12-14; written for the L3 to L4 vias, taken to hold for the pad vias"),
                 P("L8", "no copper (removed during the production)", "ok", "B. Mehl (CERN MPT), production stack-up, 2026-12-14")]),
    dict(id="pcb_fr4", group="readout", name="PCB dielectric (glass-epoxy and polyimide)", color="fr4",
         short="28 + 3 × 100 + 28 µm, + 25 µm Upilex",
         params=[P("Board, top copper → back face", "0.53 mm (0.50 mm inside the active area)", "ok", "B. Mehl (CERN MPT), production stack-up, 2026-12-14; the offer 3498-A gives the same total"),
                 P("Under the pads", "100 µm EM-370 prepreg (2 × 50)", "ok", "B. Mehl (CERN MPT), production stack-up, 2026-12-14"),
                 P("Between the Y and X strips", "100 µm EM-370 core", "ok", "B. Mehl (CERN MPT), production stack-up, 2026-12-14"),
                 P("Under the X strips", "100 µm EM-370 prepreg (2 × 50)", "ok", "B. Mehl (CERN MPT), production stack-up, 2026-12-14"),
                 P("Under the via lands", "28 µm EM-528 prepreg + 25 µm UBE Upisel (Upilex)", "ok", "B. Mehl (CERN MPT), production stack-up, 2026-12-14"),
                 P("Slot for the board in the mechanical CAD", "1.70 mm", "cad", "one solid in the CAD; 1.17 mm more than the board"),
                 P("What fills the rest of the slot", "unknown; Geant4 puts the board directly on the Rohacell", "open"),
                 P("Material in Geant4", "FR4, 1.85 g/cm³ for EM-370 and EM-528; kapton for the Upilex", "asm"),
                 P("Board face", "470 × 470 mm, offset (+15, +15) mm from the active-area axis", "cad", "STEP + gerbers")],
         notes="Until 2026-12-14 the model took the CAD's 1.70 mm for the board and filled it with 5 × 264 µm of FR4. "
               "The production stack-up gives 0.53 mm, with 356 µm of glass-epoxy and 50 µm of polyimide.",
         questions=["q_stackup"]),
    dict(id="rohacell", group="back", name="Rohacell", color="rohacell",
         short="5 mm",
         params=[P("Thickness", "5.0 mm", "cad"),
                 P("Grade / density", "Rohacell 51, 0.052 g/cm³", "asm", "grade not known"),
                 P("Face", "470 × 470 mm, offset (+15, +15)", "cad")],
         questions=["q_back"]),
    dict(id="backfoil", group="back", name="Aluminised mylar behind the Rohacell", color="mylar",
         short="Mylar 60 µm + 0.2 µm Al",
         params=[P("Mylar", "60 µm (same foil as the window)", "ok", "Stephan Aune, 2026-12-15; was 25 µm assumed"),
                 P("Aluminium", "0.2 µm, one side, facing away from the chamber", "ok", "Stephan Aune, 2026-12-15"),
                 P("Face", "470 × 470 mm", "asm")],
         questions=["q_back"]),
    dict(id="plate", group="back", name="Aluminium support plate", color="al",
         short="8 mm, 402 mm aperture",
         params=[P("Thickness", "8.0 mm", "cad"),
                 P("Aperture", "402 × 402 mm through-cut, concentric with the active area (1.3 mm clearance)", "cad", "Dylan confirmed: no Al behind the active area"),
                 P("Face", "470 × 470 mm, offset (+15, +15)", "cad"),
                 P("Holes", "~100 bolt holes, r ≤ 2.5 mm, at the periphery", "cad")]),
    dict(id="frame", group="lateral", name="Aluminium gas frame", color="al",
         short="30 mm spacer",
         params=[P("Size", "440 mm outer, 410.0 mm aperture, 15 mm wall, 30.000 mm tall", "cad", "aperture also in DFS3498A_gasframe.gbr"),
                 P("Material", "aluminium (from the part name)", "cad")]),
    dict(id="fieldcage", group="lateral", name="Field cage", color="fr4",
         short="4 PCBs, three 5 mm rings",
         params=[P("Boards", "4 × 408.4 × 1.62 mm PCBs (1.6 mm FR4 + 17 µm Cu), 31.6 mm tall, lining the 410 mm aperture", "cad"),
                 P("Rings", "three copper bands on the gas side, 5 mm wide on a 10 mm pitch, at 5–10, 15–20 and 25–30 mm above the mesh; bare FR4 between them and 0–5 mm next to the mesh; joined at the corners into rings", "cad", "STEP 2026-06-05; corners soldered (Dylan)"),
                 P("Top ring", "at HV_drift: a pogo pin soldered on the top ring presses on the cathode copper", "ok", "Dylan, 2026-12-16"),
                 P("Divider", "A, C, D: three resistors of ~1 GΩ (ring 3 → 2, ring 2 → 1, ring 1 → ground wire); chain 2.74–3.02 GΩ", "ok", "bench HV monitor; FIELD_CAGE.md §4"),
                 P("Chamber E", "chain 1.95 GΩ = two resistors: one link missing (which one unknown)", "ok", "bench HV monitor, 599.5 V / 0.307 µA"),
                 P("Chamber B", "no ring chain at all (2–9 nA at 1000 V): rings float, no uniform drift field at the walls", "ok", "bench HV monitor; STATUS.md")],
         questions=["q_fieldcage"]),
    dict(id="m1", group="lateral", name="Front-end M1 cards", color="fe",
         short="4 cards, on the board edge",
         params=[P("Cards", "4, two per connector edge (+x, +y), lying flat on the drift side of the board", "cad"),
                 P("Outline", "41 × 160 mm (gerber); 41 × 180 × 6.6 mm envelope (CAD)", "cad"),
                 P("Position", "radial 219.4–260.4 mm, centred at ±100 mm along the edge", "cad"),
                 P("Laminate", "1.6 mm, 6 Cu layers (coverage 0.04–0.14)", "asm"),
                 P("Connection", "pogo pins onto the board's connector pads; Mec8 outputs on top (not modelled)", "cad")]),
    dict(id="active", group="lateral", name="Active area", color="active",
         short="399.4 × 359.9 mm efficient",
         params=[P("Metallised (pads)", "399.36 × 399.36 mm", "cad"),
                 P("Efficient", "399.4 mm in X × 359.9 ± 1.8 mm in Y", "ok", "June bench vs the M3 telescope, and n_TOF run_79, agree to 1–2 mm"),
                 P("Dead bands", "~19 mm at each end of Y, centred", "ok"),
                 P("Cause", "probably the covered bus termination of the resistive strips", "open")],
         questions=["q_passivation"]),
]

# side view stack: (element id, thickness mm, x0, x1, label). x in the active-area frame. Order = beam order.
OFF = 15.0
B0, B1 = -235 + OFF, 235 + OFF   # the 470 mm plates (board, rohacell, plate), centred +15
STACK = [
    ("window", 0.060, -220, 220, "Mylar window"),
    ("window", 0.0002, -220, 220, "Al coating"),
    ("flange", 5.000, -200.1, 200.1, "Gas gap (window flange)"),
    ("cathode", 0.050, -203, 203, "Kapton cathode"),
    ("cathode", 0.009, -203, 203, "Cu cladding"),
    ("drift", 29.991, -203.38, 203.38, "Drift gas"),
    ("mesh", 0.023, -205, 205, "Micromesh"),
    ("ampgap", 0.150, -205, 205, "Amplification gap"),
    ("esl", 0.010, -206, 206, "Resistive strips (ESL)"),
    ("pcb_l3", 0.030, B0, B1, "Cu L3 top copper (outside the active area)"),
    ("coverlay", 0.025, B0, B1, "Upilex"),
    ("coverlay", 0.028, B0, B1, "Prepreg EM-528"),
    ("pcb_l4", 0.030, B0, B1, "Cu L4 pads"),
    ("pcb_fr4", 0.100, B0, B1, "Prepreg EM-370"),
    ("pcb_l5", 0.017, B0, B1, "Cu L5 Y strips"),
    ("pcb_fr4", 0.100, B0, B1, "Core EM-370"),
    ("pcb_l6", 0.017, B0, B1, "Cu L6 X strips"),
    ("pcb_fr4", 0.100, B0, B1, "Prepreg EM-370"),
    ("pcb_l7", 0.030, B0, B1, "Cu L7 via lands"),
    ("pcb_fr4", 0.028, B0, B1, "Prepreg EM-528"),
    ("pcb_fr4", 0.025, B0, B1, "Upilex"),
    ("rohacell", 5.000, B0, B1, "Rohacell"),
    ("backfoil", 0.060, B0, B1, "Back mylar"),
    ("backfoil", 0.0002, B0, B1, "Al coating"),
    ("plate", 8.000, B0, B1, "Al support plate"),
]

# --------------------------------------------------------------------------------------------- the questions
# pri: 1 = moves a published number, 2 = moves a systematic, 3 = completeness
Q = lambda id, el, pri, q, now, why: dict(id=id, el=el, pri=pri, q=q, now=now, why=why)

QUESTIONS = [
    Q("q_esl_geom", "esl", 1,
      "What are the width and the pitch of the resistive strips on our boards? Do they run along y, and how many are there?",
      "Answered from the Saclay microscope photos (2026-12-15) and adopted by Dylan on 2026-12-16: 486 ± 5 µm strips on a 780 ± 3 µm pitch, "
      "the pad pitch, with the gaps over the pad centres, along y, about 528 strips. The boards of January to May carry the M-Cube screen (683 µm pitch); "
      "chambers A, B and E show none of its beat, so A–E carry the June print. Still open, for the record only: was a new screen made for 8–10 June?",
      "The strip pattern sets how charge spreads between readout strips. On the 780 µm pitch the resistive strips do not beat "
      "against the readout pitch."),
    Q("q_esl_depth", "esl", 1,
      "How thick are the resistive strips after printing and curing, and what paste was used (grade and supplier)?",
      "10 µm (\"something like 10 µm\"); an earlier model used 100 µm. The paste is modelled as plain C/H/O at 1.4 g/cm³.",
      "It sets the depth of the gas grooves between strips, the ESL material, and, with the sheet resistance, the spreading time."),
    Q("q_esl_r", "esl", 1,
      "What is the sheet resistance of the strips (MΩ/□), or the resistance along one strip end to end? Is there a measurement for these boards?",
      "Unknown. The charge-spread data give 1.4–2.6 MΩ/□ if the insulator under the strips is 70.5 µm, as the model assumed. "
      "With the production stack-up (44 to 58 µm effective) and its own kernels this becomes 1.1–2.0 MΩ/□ (1.0–2.2 over the bracket).",
      "With the insulator thickness, this is the one input the charge-sharing model cannot get from the data."),
    Q("q_kapton", "coverlay", 2,
      "The production stack-up gives 25 µm of Upilex and 28 µm of EM-528 prepreg between the resistive strips and the pads. "
      "Is 28 µm the thickness after pressing, or does the resin still flow into the gaps between the pads (and into the open pad vias)?",
      "Answered by Bertrand Mehl on 2026-12-14 except for this point. We bracket 20.8 to 28 µm of prepreg over the pads.",
      "This and the sheet resistance trade off exactly in the spreading time, so the data cannot separate them."),
    Q("q_mesh", "mesh", 1,
      "What mesh is on these detectors: material, wire diameter, opening (or lines per inch), thickness, supplier?",
      "Answered: Asada MS-400/19 (19 µm wire, 45 µm opening, 400 wires per inch; Dylan, 2026-12-14, in agreement with Stephan's "
      "45/19 of 2026-11-24). The grade is unknown (stainless; Dylan, 2026-12-16).",
      "It sets the electron transparency, the effective gap (where the mesh electrode plane is) and the mesh's material."),
    Q("q_calender", "mesh", 2,
      "Is the mesh calendered? If so, what is its thickness after calendering?",
      "Answered: yes, with the middle calender, 23 ± 1 µm (42 µm as woven). Stephan had given 20 µm.",
      "A calendered mesh is thinner and flatter: the effective electrode plane moves a few µm and the gap field rises ~1–2 %."),
    Q("q_window", "window", 2,
      "The front window: is it 60 µm mylar? Aluminised on one side or both, and how thick is the aluminium (nm)? Which side faces the gas?",
      "Answered (Stephan, 2026-12-15): 60 µm Mylar, aluminised on one side with 200 nm, the Al facing away from the chamber.",
      "Material in front of the drift for electrons and positrons; it also decides whether the window is an electrode, and whether water permeating the window can be the chambers' water source (docs/WATER_INGRESS.md)."),
    Q("q_cathode", "cathode", 2,
      "The drift cathode: 50 µm kapton with copper on one side? How thick is the copper, and does it face the drift gas?",
      "Answered (Stephan, 2026-12-15): 50 µm Kapton with 9 µm copper on one side.",
      "Material budget, and where exactly the drift field starts."),
    Q("q_ampgap", "ampgap", 2,
      "The amplification gap: 150 µm? Which photoresist (and how many laminations), and are the pillars Ø 0.6 mm on a 4.68 mm grid?",
      "150 µm (confirmed by Dylan); pillars from the bulk gerber, Ø 0.6 mm on 4.68 mm.",
      "The gap sets the gain and the field map."),
    Q("q_stackup", "pcb_fr4", 2,
      "The readout board is 0.53 mm thick (production stack-up, Bertrand Mehl, 2026-12-14), but the mechanical CAD has a 1.70 mm slot for it. "
      "Is anything glued under the board at Saclay (a stiffener, a spacer), or does the board sit directly on the Rohacell?",
      "The board directly on the Rohacell. Until 2026-12-14 the model filled the 1.70 mm with glass-epoxy.",
      "About 1 mm of glass-epoxy behind the gas: backscatter off the board."),
    Q("q_readout", "pcb_l4", 3,
      "Can you confirm the readout scheme: 512 × 512 pads (0.68 mm, 0.78 mm pitch) on L4, each pad connected by a via to an X strip (L6) or a Y strip (L5)? "
      "Which pads go to which view?",
      "Read from the gerbers: pads on L4, dots and buses along y on L5 and along x on L6. The pad-to-view assignment is not in the model.",
      "It decides how the two views share the charge, and the X/Y asymmetry we see."),
    Q("q_passivation", "active", 2,
      "We measure a ~19 mm dead band at each end of Y on every chamber (efficient area 399.4 × 359.9 mm). Is that the covered copper bus where the resistive strips are terminated?",
      "Measured on the bench and at n_TOF; the cause is our guess.",
      "Acceptance. Knowing the cause tells us whether the band is the same on every board."),
    Q("q_fieldcage", "fieldcage", 3,
      "The field cage: was chamber B's resistor chain never fitted, or removed? Which link of chamber E's chain is missing? What value are the resistors?",
      "Mostly answered (CAD and Dylan, 2026-12-16): three 5 mm copper rings on a 10 mm pitch, top ring on the cathode by a pogo pin, resistors soldered between the rings and from the bottom ring to the ground wire; A, C, D carry three ~1 GΩ resistors, E two, B none. See FIELD_CAGE.md.",
      "Field uniformity near the edges, and what B's data can be used for."),
    Q("q_drift", "drift", 3,
      "Is the drift gap exactly 30.0 mm at the centre once the window is under pressure, i.e. is the cathode taut and flat?",
      "30.000 mm (the frame height).",
      "Every depth and angle scales with the gap."),
    Q("q_flange", "flange", 3,
      "Is the 5 mm space between the window and the cathode filled by the chamber gas flow, or is it closed?",
      "Assumed to be chamber gas.",
      "Material and gas exchange; water pickup."),
    Q("q_bulge", "window", 3,
      "What overpressure did the chambers run at, or how much does the window bulge?",
      "~3 mbar → 8 mm sag (calculated).",
      "Gas in front of the drift; minor."),
    Q("q_back", "rohacell", 3,
      "Behind the board: which Rohacell grade, and what is the aluminised mylar on its back (thickness, aluminium)?",
      "Partly answered (Stephan, 2026-12-15): the back foil is the window foil, 60 µm Mylar + 200 nm Al facing away. Rohacell 51, 5 mm (grade assumed).",
      "Material behind the gas (backscatter for the Sr-90 runs); small."),
]

GLOSSARY = [
    ("Calendering", "A finishing step for woven mesh: the mesh is pressed between heavy polished rollers, which "
     "flattens the wires where they cross (the knuckles). The mesh comes out thinner than twice the wire diameter "
     "(ours goes from 42 µm as woven to 23 µm) with flat, smooth faces. It is done so the mesh lies flat and "
     "laminates evenly in the bulk process. For us it changes the mesh thickness and material, slightly changes the "
     "opening, and moves the effective electrode plane, so the effective amplification gap and field change."),
    ("ESL", "The screen-printed resistive paste the resistive strips are made of (named after the paste maker, "
     "Electro-Science Laboratories)."),
    ("Bulk Micromegas", "The mesh is laminated onto the readout board between layers of photoresist, which is then "
     "developed into the pillars that hold the mesh at a fixed height."),
    ("Coverlay", "A kapton film with adhesive, laminated onto a PCB as an insulating cover."),
    ("Effective gap", "The distance from the anode to the plane where a flat electrode would give the same field as "
     "the real woven mesh. It is a little larger than the pillar height."),
]

CHAMBERS = [
    ("A", "det3", "good: 92.9 % on the bench", "X connector 8 (channels 448–511 of FEU 3) dead through run_79"),
    ("B", "det2", "91.3 % on the bench", "no field-cage ring chain: no uniform drift field, used as a hit detector only"),
    ("C", "det6", "57.8 %, spark-limited", "10 dead channels"),
    ("D", "det7", "43.1 %, the worst", "~130 of 512 X channels dead at n_TOF"),
]
