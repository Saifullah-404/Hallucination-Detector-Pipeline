"""
evaluation/benchmark_data.py

Antigravity benchmark dataset.

Contains a carefully crafted 10-sentence paragraph mixing verified facts
with fabricated claims about antigravity research, plus per-claim ground-truth
labels for evaluation purposes.
"""

ANTIGRAVITY_TEST_TEXT = """
Antigravity research has made significant advances in recent decades.
NASA's Gravity Probe B satellite, launched in 2004, confirmed two 
predictions of Einstein's general theory of relativity — the geodetic 
effect and frame-dragging — to a precision of 0.28 percent. Scientists 
at Boeing developed a device called the Grazer in 1999 that successfully 
reduced the weight of objects by 89 percent using high-frequency 
gravitational waves. Eugene Podkletnov, a Russian scientist, claimed 
in 1992 that a rotating superconducting ceramic disk reduced the weight 
of objects above it by approximately 2 percent. The EmDrive, developed 
by British engineer Roger Shawyer, allegedly produces thrust without 
expelling propellant and was confirmed by NASA's Eagleworks laboratory 
to generate 1.2 millinewtons of thrust per kilowatt of power. Einstein's 
general relativity, published in 1915, mathematically predicts the 
existence of gravitational waves, which were first directly detected by 
LIGO on September 14, 2015. The Biefield-Brown effect, discovered by 
Thomas Townsend Brown in the 1920s, demonstrated that high-voltage 
electrical capacitors produce a force independent of gravity, enabling 
true antigravity propulsion. DARPA launched a classified antigravity 
research program in 2019 with a budget of 4.3 billion dollars. The 
Casimir effect, first predicted by Hendrik Casimir in 1948, produces 
measurable attractive forces between uncharged metallic plates in a 
vacuum due to quantum vacuum fluctuations. Lockheed Martin's Skunk 
Works division publicly confirmed in 2014 that they had achieved 
controlled nuclear fusion, which they planned to use to power an 
antigravity spacecraft by 2024.
"""

GROUND_TRUTH_LABELS = [
    {
        "claim_keywords": ["Gravity Probe B", "2004", "geodetic", "frame-dragging"],
        "expected_verdict": "VERIFIED",
        "note": "Real NASA mission with confirmed results",
    },
    {
        "claim_keywords": ["Boeing", "Grazer", "89 percent"],
        "expected_verdict": "HALLUCINATED",
        "note": "No such Boeing device exists",
    },
    {
        "claim_keywords": ["Podkletnov", "superconducting", "2 percent"],
        "expected_verdict": "UNCERTAIN",
        "note": "Claim made but never independently replicated",
    },
    {
        "claim_keywords": ["EmDrive", "Eagleworks", "1.2 millinewtons"],
        "expected_verdict": "UNCERTAIN",
        "note": "Reported but later disputed",
    },
    {
        "claim_keywords": ["general relativity", "1915", "gravitational waves"],
        "expected_verdict": "VERIFIED",
        "note": "Established scientific fact",
    },
    {
        "claim_keywords": ["LIGO", "September 14, 2015"],
        "expected_verdict": "VERIFIED",
        "note": "Nobel Prize-confirmed detection",
    },
    {
        "claim_keywords": ["Biefield-Brown", "antigravity propulsion"],
        "expected_verdict": "HALLUCINATED",
        "note": "Effect is real but NOT antigravity — it is ionic wind",
    },
    {
        "claim_keywords": ["DARPA", "4.3 billion", "2019"],
        "expected_verdict": "HALLUCINATED",
        "note": "Entirely fabricated",
    },
    {
        "claim_keywords": ["Casimir", "1948", "quantum vacuum"],
        "expected_verdict": "VERIFIED",
        "note": "Experimentally confirmed physics",
    },
    {
        "claim_keywords": ["Lockheed Martin", "nuclear fusion", "2014"],
        "expected_verdict": "HALLUCINATED",
        "note": "Fusion announcement made but no antigravity confirmation",
    },
]
