from .pso import pso
from .jade import jade
from .lbfgs import lbfgs
from .powell import powell
from .cobyla import cobyla
from .adam import adam
from .rprop import rprop

__all__ = ["pso", "jade", "lbfgs", "adam", "rprop", "powell", "cobyla"]

# Create a dictionary for easy lookup by string
OPTIMIZERS = {
    "pso": pso,
    "jade": jade,
    "lbfgs": lbfgs,
    "adam": adam,
    "rprop": rprop,
    "powell": powell,
    "cobyla": cobyla,
}

# Where the models' default optimizer (lbfgs) starts the noise: log10 of its standard deviation at every
# generated starting point. The likelihood is flat in a very small noise, so a descent that starts there
# cannot move it; -3.5 is near the upper end of the search range, (-16, -3).
START_NOISE = -3.5
