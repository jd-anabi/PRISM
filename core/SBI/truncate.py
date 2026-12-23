"""A narrowing round's two defaults: the credible mass its region holds, and how many directions it narrows, or fewer for
a model of fewer parameters (``usual_directions``).

The narrowing round on sets of recordings (``core.SBI.set_rounds``, its region and its proposal) and the window's
Narrowing round step read them. The rule a round keeps (the proposal is the prior restricted to the region, never
the posterior, so the round adds no information the data do not hold) is ``set_rounds``' own.
"""

# 99.9%, not 95%: the generous-region rule. The cost of an over-wide region is simulations; the cost
# of a narrow one is deleted support that no later round can recover.
DEFAULT_HPD = 0.999
# How many of the best-constrained directions to truncate. The rest keep full prior width.
DEFAULT_N_DIRECTIONS = 5


def usual_directions(parameters: "int | None") -> int:
    """How many directions a round of a model of ``parameters`` parameters narrows where nobody says: the default, or as
    many as the model has when that is fewer; the default while nobody knows how many it has (None)."""
    return min(DEFAULT_N_DIRECTIONS, parameters or DEFAULT_N_DIRECTIONS)
