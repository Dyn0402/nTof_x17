# ear2_room: frame, part format and evidence rules

The 3D model of the n_TOF EAR2 room as it was during the MX17 campaign (29 June to 10 August 2026). Its purpose is
the **material budget around the detectors for the background analysis**.

## Frame (mm), the same as `COORDINATES.md`
- +y is the beam direction, up. +x is north. +z is east. The frame is right-handed.
- The origin is the station centre (the nominal capsule position), on the beam axis. It is 19.685 m above the
  centre of the spallation target (28 Dec 2026, resonances of Br and Al, `rerun/ntof/holistic3/roles/flight/`), so a FLUKA/transport height L maps to
  y = (L - 19.685) * 1000. The floor is at 18.17 +- 0.04 m, the capsule in the beam at 19.65 +- 0.03 m. The 19.5 m of the code is a time-of-flight length.
- Arms: A at +z (east), B at -x (south), C at -z (west), D at +x (north).
- Dates are ISO (2026-07-14). Photo names carry **UTC**; local time at CERN was UTC+2.

## Part format: `parts/<source>.json` is a list of objects
```
{"id": "unique_snake_case", "name": "what it is", "group": "room|beamline|shielding_floor|shielding_wall|structure|detector|readout|services|furniture",
 "shape": "box|cyl|tube|cone|prism|path",
 box:   "size": [dx, dy, dz]
 cyl:   "r": r, "h": h                      (axis along local y)
 tube:  "r_in", "r_out", "h"                (axis along local y)
 cone:  "r1" (bottom), "r2" (top), "h", optional "r1_in","r2_in"
 prism: "poly": [[x,z],...], "h": h         (polygon in the x-z plane, extruded from y=0 to y=h in the local frame)
        optional "holes": [[[x,z],...], ...]
 path:  "pts": [[x,y,z], ...], "r": r, optional "r_in"   (hose, cable bundle; the scans treat it as solid, so give an effective density; pos = [0,0,0])
 "pos": [x, y, z]     centre of the shape (prism: the local origin)
 "rot": [rx, ry, rz]  degrees, applied as intrinsic XYZ (three.js Euler 'XYZ'); optional
 "material": "Pb|PE|PE_B5|PE_Li|Fe|SS|Al|concrete|...", "density": g/cm3 or null,
 "date_from": "2026-..-..", "date_to": "2026-..-..",    omit if always there
 "confidence": "measured|drawing|fluka|photo|guess",
 "size_err_mm": number or null, "pos_err_mm": number or null,
 "source": "file, photo name(s) or URL", "note": "optional"}
```
## Evidence rules
- Never invent a number. A size read off a photo is "photo" with an error and the scale reference used. A standard
  size assumed because the object looks like one (e.g. a 50 x 100 x 200 lead brick) is "guess", with that said in "note".
- Say what contradicts what. Do not average two sources silently.
- Material identified by colour or wrapping only is an inference: say so.

## Review layers: `changes/<name>.json`
`{"drop": [ids], "set": {id: {field: value}}, "add": [parts], "why": {id: "reason"}}`, applied in the order of `"changes"` in `edits.json`,
on top of `parts/*.json`. Dylan's own corrections (`edits.json`) come last and win.
