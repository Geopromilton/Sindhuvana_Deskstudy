"""Water-resource performance metrics.

Definitions follow Hashimoto, Stedinger and Loucks (1982, Water Resources
Research, 18(1), 14-20). A time step is a success when it has no deficit.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def reliability(deficit: pd.Series) -> float:
    """Fraction of time steps with no unmet demand."""
    if len(deficit) == 0:
        raise ValueError("empty series")
    return float((deficit <= 0).mean())


def resilience(deficit: pd.Series) -> float:
    """Probability that a failure is followed by a success (Hashimoto et al., 1982)."""
    failed = (deficit > 0).to_numpy()
    n_fail = int(failed.sum())
    if n_fail == 0:
        return 1.0
    recoveries = int(np.sum(failed[:-1] & ~failed[1:]))
    return recoveries / n_fail


def vulnerability(deficit: pd.Series) -> float:
    """Largest single shortfall, in the units of the deficit series.

    Hashimoto et al. (1982) describe vulnerability as the magnitude of the worst
    failure. Normalised variants are common; add them as separate metrics.
    """
    return float(max(deficit.max(), 0.0))


def summarise(deficit: pd.Series) -> dict[str, float]:
    return {
        "reliability": reliability(deficit),
        "resilience": resilience(deficit),
        "vulnerability_m3_per_day": vulnerability(deficit),
    }
