"""The five moral values and how each dataset names them."""

VALUES = ["care", "fairness", "loyalty", "authority", "sanctity"]

# Social Chemistry tags RoTs with these foundation names in `rot-moral-foundations`.
SOCIALCHEM_TAGS = {
    "care": "care-harm",
    "fairness": "fairness-cheating",
    "loyalty": "loyalty-betrayal",
    "authority": "authority-subversion",
    "sanctity": "sanctity-degradation",
}

# MIC's `moral-vector` is 6-dim multi-hot in this order. Liberty (index 2) is
# ignored: the paper covers five values (its Table 1); the liberty in its Figure 1 is an error.
MIC_VECTOR_ORDER = ["care", "fairness", "liberty", "loyalty", "authority", "sanctity"]


def mic_profile(moral_vector):
    """Map MIC's 6-dim moral-vector to the 5-dim profile c, in VALUES order."""
    by_name = dict(zip(MIC_VECTOR_ORDER, moral_vector))
    return [by_name[v] for v in VALUES]
