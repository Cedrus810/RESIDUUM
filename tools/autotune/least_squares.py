"""Shared by fit.py and fit_host.py."""
import itertools

import numpy as np


def fit(columns, y):
    """Best nonnegative solution: least squares over every subset of the columns."""
    best = None
    for r in range(1, len(columns) + 1):
        for use in itertools.combinations(range(len(columns)), r):
            f = np.stack([columns[i] / y for i in use], 1)
            c, *_ = np.linalg.lstsq(f, np.ones(len(y)), rcond=None)
            error = float(np.sum((f @ c - 1) ** 2))
            if (c >= 0).all() and (best is None or error < best[0]):
                full = np.zeros(len(columns))
                full[list(use)] = c
                best = (error, full)
    return best[1]
