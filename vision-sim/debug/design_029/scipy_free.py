"""Normal cdf without scipy (the venv has none)."""
import numpy as np
from math import sqrt
_erf = np.vectorize(__import__('math').erf)


def norm_cdf(z):
    return 0.5 * (1 + _erf(np.asarray(z, float) / sqrt(2)))
