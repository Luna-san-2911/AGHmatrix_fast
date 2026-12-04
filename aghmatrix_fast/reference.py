"""Independent dense CPU oracle for small validation fixtures, not the production path."""
import numpy as np


def normalize(c):
    trace = float(np.trace(c))
    if c.shape[0] < 2 or not np.isfinite(trace) or trace <= 0:
        raise ValueError("VanRaden requires at least two samples and positive total variance")
    return c * ((c.shape[0] - 1) / trace)


def dense_vanraden(dosage):
    """Input shape: markers x samples, with NaN for missing values."""
    x = np.asarray(dosage, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] < 2:
        raise ValueError("Expected markers x samples, with at least two samples")
    valid = ~np.isnan(x)
    count = valid.sum(axis=1)
    mu = np.divide(np.nansum(x, axis=1), count, out=np.zeros(len(x)),
                   where=count != 0)
    z = np.where(valid, x - mu[:, None], 0.0)
    return normalize(z.T @ z)
