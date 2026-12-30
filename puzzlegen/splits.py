"""Which families are trained on and which only measure generalisation."""
from .registry import EXTRA_FAMILIES, SEEN_FAMILIES

# Never used for training, in any run. Accuracy on these stands in for the hidden "unseen" split.
HELD_OUT = ["culprit", "selection", "grid_robot", "matrix", "coins", "jugs"]
TRAIN_EXTRA = [f for f in EXTRA_FAMILIES if f not in HELD_OUT]
SEEN = list(SEEN_FAMILIES)
