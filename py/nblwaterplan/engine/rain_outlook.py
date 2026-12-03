"""Rainfall outlook for the years ahead, built from the 125-year daily record.

Daily rain cannot be forecast years in advance, so the outlook is a set of plausible futures: whole calendar years are drawn at
random (with replacement) from the record, which keeps the real daily and seasonal pattern of each year. Many such futures are
drawn with a fixed seed, so the same question always gets the same answer. Each future is a decade (or any number of years)
with its own mean annual rainfall. The dry, expected and wet cases are the 10th, 50th and 90th percentile of those means. A
chosen annual rainfall picks the future nearest to it and scales its daily rain to match exactly.

Years are drawn independently. Real rainfall has some memory between years (wet spells and dry spells), so a run of dry years
is a little rarer here than in the record. The record's own wettest and driest years are all available to the draw.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

N_FUTURES = 2000
SEED = 2026
MIN_SCALE, MAX_SCALE = 0.4, 2.5


@dataclass(frozen=True)
class History:
    annual_mm: pd.Series                 # calendar-year totals, index = year
    by_year: dict[int, np.ndarray]       # 365 daily values per year (29 Feb added to 28 Feb)

    @property
    def mean_mm(self) -> float:
        return float(self.annual_mm.mean())


def load_history(series: pd.Series) -> History:
    """series: daily rain (mm) indexed by date, whole calendar years."""
    by_year: dict[int, np.ndarray] = {}
    for year, s in series.groupby(series.index.year):
        v = s.to_numpy(float).copy()
        if len(v) == 366:                # fold 29 Feb into 28 Feb so every year has 365 days
            v[58] += v[59]
            v = np.delete(v, 59)
        if len(v) == 365:
            by_year[int(year)] = v
    annual = pd.Series({y: float(v.sum()) for y, v in by_year.items()}).sort_index()
    return History(annual_mm=annual, by_year=by_year)


def _futures(h: History, years: int) -> tuple[np.ndarray, np.ndarray]:
    """Indices of the drawn historical years, shape (N_FUTURES, years), and each future's mean annual rain."""
    rng = np.random.default_rng(SEED)
    keys = np.array(sorted(h.by_year))
    draw = rng.integers(0, len(keys), size=(N_FUTURES, years))
    means = h.annual_mm.reindex(keys).to_numpy()[draw].mean(axis=1)
    return keys[draw], means


def percentiles(h: History, years: int) -> dict[str, float]:
    _, means = _futures(h, years)
    return {f"p{p}": float(np.percentile(means, p)) for p in (1, 5, 10, 25, 50, 75, 90, 95, 99)}


def trend(h: History) -> dict[str, float]:
    """Straight-line trend of annual rain over the record, in mm per decade, and how much of the year-to-year variation it explains."""
    x = h.annual_mm.index.to_numpy(float)
    y = h.annual_mm.to_numpy(float)
    slope, intercept = np.polyfit(x, y, 1)
    r2 = float(np.corrcoef(x, y)[0, 1] ** 2)
    return {"mm_per_decade": float(slope * 10), "r_squared": r2}


def outlook(h: History, start_year: int, years: int, target_mm_per_year: float | None = None) -> tuple[pd.Series, dict]:
    """Daily rain for start_year .. start_year + years - 1 and a description of the future that was used."""
    keys, means = _futures(h, years)
    target = float(np.percentile(means, 50)) if target_mm_per_year is None else float(target_mm_per_year)
    pick = int(np.argmin(np.abs(means - target)))
    scale = 1.0
    if target_mm_per_year is not None and means[pick] > 0:
        scale = target / float(means[pick])
        if not MIN_SCALE <= scale <= MAX_SCALE:
            raise ValueError(
                f"{target:.0f} mm a year is too far from the record to scale to ({np.percentile(means, 1):.0f} to "
                f"{np.percentile(means, 99):.0f} mm a year covers 98 % of the futures drawn for {years} years)"
            )
    frames = []
    for j, hist_year in enumerate(keys[pick]):
        year = start_year + j
        idx = pd.date_range(f"{year}-01-01", f"{year}-12-31", freq="D")
        v = h.by_year[int(hist_year)] * scale
        if len(idx) == 366:              # leap year: no rain is invented, 29 Feb is dry
            v = np.insert(v, 59, 0.0)
        frames.append(pd.Series(v, index=idx))
    out = pd.concat(frames).rename("rain_mm")
    out.index.name = "date"
    info = {
        "mean_mm_per_year": float(out.groupby(out.index.year).sum().mean()),
        "annual_mm": {int(y): round(float(v), 1) for y, v in out.groupby(out.index.year).sum().items()},
        "drawn_record_years": [int(y) for y in keys[pick]],
        "scale": round(scale, 4),
        "percentile_of_target": float(100 * np.mean(means <= target)),
    }
    return out, info
