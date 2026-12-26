"""Materials of the EAR2 room model: density (g/cm3), radiation length X0 (g/cm2, PDG), colour, label.

Mixtures without a PDG entry (PE_B5, PE_Li, FR4, steel balls ...) carry X0 of the closest entry; the label says so.
"""
MAT = {
    # key: (label, density, X0 g/cm2, colour)
    "Pb": ("lead", 11.35, 6.37, "#5f6470"),
    "PE": ("polyethylene", 0.94, 44.77, "#1fae7a"),
    "PE_B5": ("borated polyethylene", 0.95, 44.8, "#128a5e"),
    "PE_Li": ("lithiated polyethylene", 0.95, 44.8, "#74c9a0"),
    "Fe": ("iron", 7.87, 13.84, "#8a4b3a"),
    "SS": ("stainless steel", 8.0, 13.8, "#9aa7b5"),
    "steel": ("steel", 7.85, 13.84, "#7e8791"),
    "Al": ("aluminium", 2.70, 24.01, "#c3cad1"),
    "Cu": ("copper", 8.96, 12.86, "#b8703c"),
    "concrete": ("concrete", 2.35, 26.57, "#cfc6b4"),
    "soil": ("soil", 1.9, 26.5, "#a58a64"),
    "air": ("air", 0.0012, 36.62, "#dfefff"),
    "vacuum": ("vacuum", 0.0, 1.0, "#ffffff"),
    "plastic_scint": ("plastic scintillator", 1.032, 43.79, "#6fb7f2"),
    "liquid_scint": ("liquid scintillator", 0.87, 43.8, "#f0c95a"),
    "FR4": ("circuit board (FR4)", 1.85, 32.0, "#2f7d4f"),
    "plastic": ("plastic", 1.1, 42.0, "#35383d"),
    "PLA": ("3D-printed plastic", 1.24, 41.0, "#2b2d31"),
    "carbon_fibre": ("carbon fibre", 1.5, 42.0, "#33373c"),
    "glass": ("glass", 2.3, 27.0, "#a9cfd8"),
    "mylar": ("Mylar", 1.4, 39.95, "#e3e7ec"),
    "gas_Ar": ("Ar/isobutane gas", 0.0017, 20.5, "#bcd8ff"),
    "He3": ("helium-3 gas", 0.05, 71.0, "#ff9f6b"),
    "wood": ("wood", 0.6, 42.0, "#b98d56"),
    "water": ("water", 1.0, 36.08, "#7bbcf0"),
    "mixed": ("mixed (electronics, cables)", None, 20.0, "#4a6fa5"),
}
