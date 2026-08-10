# nbafantasy/utils/injury_keywords.py

# Example mapping: type -> keywords + severity score
# Severity: 1 = minor, 2 = moderate, 3 = major
INJURY_KEYWORDS = {
    "surgery": {"keywords": ["surgery", "procedure", "arthroscopy"], "severity": 3},
    "out": {"keywords": ["out", "ruled out", "will miss"], "severity": 3},
    "sprain_strain": {"keywords": ["sprain", "strain", "pulled"], "severity": 2},
    "tear": {"keywords": ["tear", "rupture"], "severity": 3},
    "fracture": {"keywords": ["fracture", "broken"], "severity": 3},
    "rehab": {"keywords": ["rehab", "recovery", "re-evaluated", "setback"], "severity": 2},
    "lower_body": {"keywords": ["knee", "ankle", "foot", "hip", "hamstring", "groin", "Achilles"], "severity": 2},
    "upper_body": {"keywords": ["shoulder", "back", "elbow", "wrist"], "severity": 1},
}
