# -*- coding: utf-8 -*-
"""
m7f_drought.py - Risk calendar and drought balance (NBL-AquaTwin v1.12.0)
=========================================================================
Questions answered, from the daily IMD rainfall record of the site (1901-2025):
  1. Risk calendar: in which months do heavy storms fall, how much of the reservoir must be kept empty in each month,
     and how early must the draw-down start?
  2. Drought balance: for the flats, the greenery and the fountain, how much of the water comes from rain on the lease
     and treated wastewater, how much must come from wells or an outside supply, in an average and in a dry year,
     and how much storage (roof tanks) helps?

The balance runs one day at a time over the whole record:
  rain -> runoff (roof, tar road, green ground by SCS curve number with 5-day antecedent rain) -> roof tank (if any) -> reservoir
  -> potable-quality use (from roof tank, then reservoir, then outside supply)
  -> non-potable use (flushing, irrigation, fountain: from treated wastewater first, then reservoir, then outside supply)
  -> evaporation from the reservoir -> draw-down to the recharge wells when the level is above the seasonal limit.
Water the reservoir cannot hold (above its volume) is counted as leaving the lease.
Everything here is an assumption from the planner inputs; none is calibrated.  Wastewater treatment, first-flush diversion
and routing inside a day are not modelled.
"""
import math

import numpy as np
import pandas as pd

try:
    from . import m7e_storm as E
except ImportError:                                  # imported as a plain module in tests
    import m7e_storm as E

_CACHE = {}
ROOF_LOSS_MM = 1.0                                   # first mm of each rain day wets the roof and the road (day-by-day views only; see m7e ROOF_LOSS_NOTE)
RAIN_POINTS = [20.0, 35.0, 50.0, 70.0, 90.0, 110.0, 125.0, 135.0, 150.0, 175.0, 200.0, 250.0]

PAR_DEFAULT = {
    "flats": 141.0, "persons": 5.0, "lpcd": 135.0, "flush_lpcd": 45.0, "recover": 0.72,
    "planted_m2": 10000.0, "kc": 0.55, "irr_eff": 0.85, "fountain_m2": 100.0, "fountain_mm_d": 10.0,
    "et0": [4.0, 4.8, 5.6, 6.0, 5.8, 4.5, 4.0, 4.0, 4.0, 3.6, 3.3, 3.4],
    "tank_m3": 0.0, "wells_m3d": 116.8, "policy": "strict", "sm_cap_mm": 50.0,
}
PERSONS_LIST = (2.0, 3.0, 4.0, 5.0, 6.0)           # v1.17.7: household sizes shown in the demand tables (2 and 3 added to 4, 5, 6)
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def roof_tanks(NZ, par=None):
    """Roof tank chambers used by the daily runs (v1.17.8): [[usable m3, share of roof, chained, monthly usable share or None, kind], ...] from the Net Zero inputs.
    An explicit par['tank_m3'] above zero overrides them with one tank on the whole roof (checks, API)."""
    t = float((par or {}).get("tank_m3") or 0.0)
    if t > 0:
        return [[t, 1.0, False, None, "M"]]
    return [[c["cap"], c["share"], c["chain"], c["cf"], c["kind"]] for c in E.roof_chambers(NZ)]


def _norm_tank(tank):
    if isinstance(tank, (list, tuple)):
        out = []
        for t in tank:
            if len(t) == 2:
                if t[0] > 0 and t[1] > 0:
                    out.append([float(t[0]), float(t[1]), False, None, "M"])
            elif t[0] > 0:
                out.append([float(t[0]), float(t[1]), bool(t[2]), t[3], t[4]])
        return out
    return [[float(tank), 1.0, False, None, "M"]] if tank and tank > 0 else []


def _scale_tank(tk, T):
    """The same chambers scaled to a total usable volume T (sensitivity tables)."""
    tk = _norm_tank(tk)
    if T <= 0:
        return []
    tot = sum(t[0] for t in tk)
    return [[t[0] * T / tot] + t[1:] for t in tk] if tot > 0 else [[float(T), 1.0, False, None, "M"]]


def _capm(tk):
    return [[t[0] * (t[3][m] if t[3] else 1.0) for m in range(12)] for t in tk]


def _roof_fill(tk, tv, capm, m, r_roof):
    """Roof runoff of one day into the chambers; returns what overflows to the reservoir. A chained chamber takes the overflow of the one before it."""
    ov = carry = used = 0.0
    for j in range(len(tk)):
        if tk[j][2]:
            inflow = carry
        else:
            ov += carry
            inflow = r_roof * tk[j][1]
            used += tk[j][1]
        a = min(max(tk[j][0] - tv[j], 0.0), inflow)      # rain may fill a chamber to its full size; the storm-season cut (capm) limits only the pure-water top-up
        tv[j] += a
        carry = inflow - a
    return ov + carry + r_roof * max(1.0 - used, 0.0)


def _draw(tv, tp, need, idx):
    """Draw from the chambers listed in idx, in that order; tp is the pure-water part of each chamber. Returns (taken, pure part of it)."""
    t = p = 0.0
    for j in idx:
        if need <= 1e-15:
            break
        d = min(tv[j], need)
        if d > 0:
            pj = tp[j] * d / tv[j]
            tp[j] -= pj
            p += pj
            tv[j] -= d
            need -= d
            t += d
    return t, p


def roof_tank_info(NZ, par=None):
    tk = roof_tanks(NZ, par)
    roofA = float(NZ["roof_m2"])
    af = min(max(float(NZ.get("rt_flats_roof_m2") or 0.0), 0.0), roofA)
    over = float((par or {}).get("tank_m3") or 0.0) > 0
    nb = float(NZ.get("rt_nb") or 0.0)
    a_, b_, f_ = float(NZ.get("rt_a_m3") or 0.0), float(NZ.get("rt_b_m3") or 0.0), float(NZ.get("rt_f_m3") or 0.0)
    p_ = par or {}
    flush_d = float(p_.get("persons", 5.0)) * float(p_.get("flats", 141.0)) * float(p_.get("flush_lpcd", 45.0)) / 1000.0
    return {"override": over, "nb": nb, "a_m3": a_, "b_m3": b_, "f_m3": f_, "a_total_m3": a_ * nb, "b_total_m3": b_ * nb, "flush_total_m3": f_ * nb,
            "flush_days": (f_ * nb / flush_d) if flush_d > 0 else None, "amen_m3": float(NZ.get("rt_amen_m3") or 0.0), "amen_on": float(NZ.get("rt_amen_on", 1.0)) > 0.5,
            "flats_roof_m2": af, "amen_roof_m2": max(roofA - af, 0.0), "roof_m2": roofA, "free_pct": min(max(float(NZ.get("rt_free_pct") or 0.0), 0.0), 100.0),
            "storm_from": int(NZ.get("rt_storm_from") or 9), "storm_to": int(NZ.get("rt_storm_to") or 11), "topup": float(NZ.get("rt_topup", 1.0)) >= 0.5,
            "usable_m3": float(sum(t[0] for t in tk)), "storm_free_m3": float(sum(c["free"] for c in E.roof_chambers(NZ))) if not over else 0.0,
            "tanks": [{"kind": t[4], "usable_m3": t[0], "roof_share": t[1]} for t in tk]}


def load_daily(path):
    """Daily rainfall (mm) of the site: first numeric column after the date (bilinear value at the site)."""
    import os
    key = (str(path), os.path.getmtime(path))
    if key not in _CACHE:
        df = pd.read_csv(path, parse_dates=["date"]).set_index("date")
        col = "rf_bilinear_mm" if "rf_bilinear_mm" in df.columns else df.columns[0]
        s = df[col].astype(float).fillna(0.0)
        _CACHE.clear()
        _CACHE[key] = s
    return _CACHE[key]


def _scs(P, cn):
    S = 25400.0 / cn - 254.0
    Ia = 0.2 * S
    return np.where(P > Ia, (P - Ia) ** 2 / (P - Ia + S), 0.0)


def _cn_adj(cn, amc):
    return {"I": 4.2 * cn / (10 - 0.058 * cn), "II": cn, "III": 23 * cn / (10 + 0.13 * cn)}[amc]


def month_stats(s):
    """Risk calendar statistics from the daily series."""
    yrs = s.index.year
    ny = len(set(yrs))
    tot = s.groupby([yrs, s.index.month]).sum().unstack()
    mx = s.groupby([yrs, s.index.month]).max().unstack()
    ann = s.groupby(yrs).sum()
    rows = []
    for m in range(1, 13):
        x = mx[m]
        rows.append({"month": MONTHS[m - 1], "m": m, "mean_mm": float(tot[m].mean()), "share_pct": float(100 * tot[m].mean() / ann.mean()),
                     "yrs_ge25": int((x >= 25).sum()), "yrs_ge50": int((x >= 50).sum()), "yrs_ge645": int((x >= 64.5).sum()), "yrs_ge90": int((x >= 90).sum()),
                     "max_day_mm": float(x.max()), "max_day_year": int(x.idxmax()), "p90_monthly_max_mm": float(x.quantile(0.9)),
                     "days_ge645": int(((s >= 64.5) & (s.index.month == m)).sum())})
    n50 = (s >= 50).groupby(yrs).sum()
    n645 = (s >= 64.5).groupby(yrs).sum()

    def longest(x):
        best = cur = 0
        for v in (x < 2.5).values:
            cur = cur + 1 if v else 0
            best = max(best, cur)
        return best
    def _sp(L):
        L = np.array(L)
        return {"median": int(np.median(L)), "p90": int(np.percentile(L, 90)), "max": int(L.max()), "ge30_pct": float(100 * np.mean(L >= 30)), "ge45_pct": float(100 * np.mean(L >= 45)),
                "ge60_pct": float(100 * np.mean(L >= 60)), "ge90_pct": float(100 * np.mean(L >= 90))}
    # Whole year (v1.17.3): the dry season runs about December to April, so a spell is followed straight across 31 December and counted in the year it ends.
    dry = (s.values < 2.5)
    last_year = {}
    cur = 0
    for i in range(len(dry)):
        if dry[i]:
            cur += 1
        if (not dry[i] or i == len(dry) - 1) and cur:
            y_end = int(s.index[i].year if dry[i] else s.index[i - 1].year)
            last_year[y_end] = max(last_year.get(y_end, 0), cur)
            cur = 0
        elif not dry[i]:
            cur = 0
    spells = {"Whole year": _sp([last_year.get(int(y), 0) for y in sorted(set(yrs))])}
    for nm, (a, b) in {"Jun-Nov": (6, 11), "Jun-Sep": (6, 9), "Oct-Dec": (10, 12)}.items():
        spells[nm] = _sp([longest(s[(yrs == y) & (s.index.month >= a) & (s.index.month <= b)]) for y in sorted(set(yrs))])
    a = ann.loc[:s.index.year.max()]
    return {"rows": rows, "years": ny, "first_year": int(yrs.min()), "last_year": int(yrs.max()), "annual_mean_mm": float(a.mean()), "annual_sd_mm": float(a.std()),
            "annual_p10_mm": float(a.quantile(.1)), "annual_p20_mm": float(a.quantile(.2)), "annual_median_mm": float(a.median()), "annual_min_mm": float(a.min()), "annual_min_year": int(a.idxmin()),
            "annual_max_mm": float(a.max()), "annual_max_year": int(a.idxmax()), "days_ge50_per_year": float(n50.mean()), "yrs_with_ge1_ge50_pct": float(100 * (n50 >= 1).mean()), "yrs_with_ge2_ge50_pct": float(100 * (n50 >= 2).mean()),
            "yrs_with_ge645_pct": float(100 * (n645 >= 1).mean()), "annual_series": {int(k): float(v) for k, v in a.items()}, "spells": spells}


def need_curve(NZ):
    """Reservoir volume needed (wet ground, 1 % spill, the volume-storm length) for a range of one-day rains: from the plan engine."""
    xs, ys = [0.0], [0.0]
    for mm in RAIN_POINTS:
        n = E.pond_needed(E._nz_P(NZ, mm, NZ.get("dur_vol_h", 24.0), "III", NZ["reservoir_m3"]))
        xs.append(mm)
        ys.append(float(n) if n else float(ys[-1]) * 1.3)
    return xs, ys


def caps_by_month(policy, stats, curve, res):
    if policy == "none":
        return [float(res)] * 12
    key = "max_day_mm" if policy == "strict" else "p90_monthly_max_mm"
    need = np.interp([r[key] for r in stats["rows"]], *curve)
    return [float(max(res - min(n, res), 0.0)) for n in need]


def runoff_arrays(s, NZ):
    """Daily runoff (m3) from roof, tar road and green ground; non-roof runoff scaled by the share led to the reservoir."""
    lease, roofA = float(NZ["lease_m2"]), float(NZ["roof_m2"])
    roadA = min(float(NZ["road_w_m"]) * float(NZ["road_len_m"]), max(lease - roofA, 0.0))
    greenA = max(lease - roofA - roadA, 0.0)
    P = s.values
    ant = pd.Series(P).shift(1).rolling(5).sum().fillna(0).values
    q = np.zeros_like(P)
    cn = float(NZ["open_cn"])
    for amc, m in (("I", ant < 36), ("II", (ant >= 36) & (ant < 53)), ("III", ant >= 53)):
        q[m] = _scs(P[m], _cn_adj(cn, amc))
    cap = float(NZ.get("capture_frac", 1.0))
    roof = float(NZ["roof_c"]) * np.maximum(P - ROOF_LOSS_MM, 0) * roofA / 1000.0
    road = cap * float(NZ["paved_c"]) * np.maximum(P - ROOF_LOSS_MM, 0) * roadA / 1000.0
    green = cap * q * greenA / 1000.0
    return roof, road, green, (P - q), greenA


def irrigation(inf_mm, mo, par):
    """Irrigation need of the planted area (m3/d): soil-water bucket, crop use = crop factor x reference evaporation."""
    n = len(inf_mm)
    irr = [0.0] * n
    sm = 25.0
    cap = float(par["sm_cap_mm"])
    et = [float(par["kc"]) * float(x) for x in par["et0"]]
    A, eff = float(par["planted_m2"]), float(par["irr_eff"])
    for i in range(n):
        sm += float(inf_mm[i]) - et[mo[i]]
        if sm < 0:
            irr[i] = (-sm) * A / 1000.0 / eff
            sm = 0.0
        elif sm > cap:
            sm = cap
    return irr


class Site:
    """Daily inputs prepared once for a set of runs."""

    def __init__(self, s, NZ, par):
        self.s, self.NZ, self.par = s, NZ, par
        self.idx = s.index
        self.n = len(s)
        self.yi = (s.index.year - s.index.year.min()).tolist()
        self.ny = int(s.index.year.max() - s.index.year.min() + 1)
        self.y0 = int(s.index.year.min())
        self.mo = (s.index.month - 1).tolist()
        self.P = s.values.tolist()
        self.dec1 = {i for i, d in enumerate(s.index) if d.month == 12 and d.day == 1}
        roof, road, green, inf, greenA = runoff_arrays(s, NZ)
        self.roof, self.road, self.green = roof.tolist(), road.tolist(), green.tolist()
        self.runoff_year = {"roof": np.bincount(self.yi, weights=roof), "road": np.bincount(self.yi, weights=road), "green": np.bincount(self.yi, weights=green)}
        self.irr = irrigation(inf.tolist(), self.mo, par)
        ext = pd.date_range(s.index[-1] + pd.Timedelta(days=1), periods=70)
        self.mo_ext = self.mo + (ext.month - 1).tolist()


def run(site, persons, tank, W, caps, par, res, res_area, evap_mm_d):
    n, ny = site.n, site.ny
    capd = np.array([caps[m] for m in site.mo_ext], dtype=float)
    capeff = capd[:n].copy()
    for k in range(1, 46):
        capeff = np.minimum(capeff, capd[k:k + n] + k * W)
    capeff = capeff.tolist()
    people = persons * par["flats"]
    pot_d = people * (par["lpcd"] - par["flush_lpcd"]) / 1000.0
    flush_d = people * par["flush_lpcd"] / 1000.0
    rec_d = people * par["lpcd"] * par["recover"] / 1000.0
    fount_d = par["fountain_m2"] * par["fountain_mm_d"] / 1000.0
    A = {k: [0.0] * ny for k in ("pot_dem", "sup_pot", "np_dem", "sup_np", "spill", "rech", "surplus", "surplus_wet", "evap", "irr", "from_rain")}
    mon = {k: [0.0] * 12 for k in ("pot_dem", "from_rain", "sup_pot", "np_dem", "recycled_used", "surplus", "irr", "evap", "level", "days")}
    flag = [False] * n
    V = 0.0
    tk = _norm_tank(tank)
    nt = len(tk)
    tv = [0.0] * nt
    tp = [0.0] * nt
    capm = _capm(tk)
    iN, iR = [j for j in range(nt) if tk[j][4] != "A"], [j for j in range(nt) if tk[j][4] == "A"]
    tcap = sum(t[0] for t in tk)
    hv = []
    mon["hv"] = hv
    yi, mo, Pd = site.yi, site.mo, site.P
    roof, road, green, irr = site.roof, site.road, site.green, site.irr
    for i in range(n):
        y, m = yi[i], mo[i]
        r_roof, r_oth = roof[i], road[i] + green[i]
        if nt and Pd[i] >= 64.5 and i >= 730:
            hv.append((Pd[i], tcap - sum(tv)))               # free space in the roof tanks when a heavy-rain day begins
        ov = _roof_fill(tk, tv, capm, m, r_roof)
        V += ov + r_oth
        if V > res:
            A["spill"][y] += V - res
            V = res
        pot = pot_d
        if nt:
            pot -= _draw(tv, tp, pot, iN)[0]
        r = min(V, pot)
        V -= r
        pot -= r
        if nt and pot > 1e-15:
            pot -= _draw(tv, tp, pot, iR)[0]
        got = pot_d - pot
        A["pot_dem"][y] += pot_d
        A["from_rain"][y] += got
        mon["pot_dem"][m] += pot_d
        mon["from_rain"][m] += got
        if pot > 1e-9:
            A["sup_pot"][y] += pot
            mon["sup_pot"][m] += pot
            flag[i] = True
        npd = flush_d + fount_d + irr[i]
        A["np_dem"][y] += npd
        A["irr"][y] += irr[i]
        mon["np_dem"][m] += npd
        mon["irr"][m] += irr[i]
        rc = min(rec_d, npd)
        sur = rec_d - rc
        A["surplus"][y] += sur
        mon["surplus"][m] += sur
        mon["recycled_used"][m] += rc
        if 5 <= m <= 10:
            A["surplus_wet"][y] += sur
        npd -= rc
        r = min(V, npd)
        V -= r
        npd -= r
        A["sup_np"][y] += npd
        ev = min(evap_mm_d * res_area * E.evap_area_frac(V / res) / 1000.0, V) if res > 0 else 0.0
        V -= ev
        A["evap"][y] += ev
        mon["evap"][m] += ev
        ex = V - capeff[i]
        if ex > 0:
            d = min(ex, W)
            V -= d
            A["rech"][y] += d
        mon["level"][m] += V
        mon["days"][m] += 1
    return A, mon, flag


def _longest(flag):
    best = cur = 0
    for x in flag:
        cur = cur + 1 if x else 0
        best = max(best, cur)
    return best


def _summ(A, flag, site, skip=2):
    sl = slice(skip, None)
    pot = np.array(A["pot_dem"][sl])
    sp = np.array(A["sup_pot"][sl])
    sw = np.array(A["spill"][sl])
    out = {k: float(np.mean(v[sl])) for k, v in A.items()}
    out.update({"sup_pot_p50": float(np.median(sp)), "sup_pot_p90": float(np.percentile(sp, 90)), "sup_pot_max": float(sp.max()), "sup_pot_max_year": int(site.y0 + skip + int(np.argmax(sp))),
                "share_met_by_rain": float(1.0 - sp.mean() / pot.mean()) if pot.mean() > 0 else 0.0, "years_with_supplement_pct": float(100 * np.mean(sp > 1)),
                "years_with_spill": int(np.sum(sw > 1)), "years_counted": int(len(sw)), "spill_in_spill_years": float(sw[sw > 1].mean()) if np.any(sw > 1) else 0.0,
                "longest_supplement_run_d": int(_longest(flag)), "supplement_days_per_year": float(sum(flag) / site.ny)})
    return out


def empty_months_note(caps, stats, res, policy):
    """Plain-language note on the months in which the level rule keeps the reservoir (almost) empty."""
    em = [i for i, c in enumerate(caps) if c <= 0.05 * res]
    if not em:
        return None
    share = 100.0 * sum(stats["rows"][i]["mean_mm"] for i in em) / stats["annual_mean_mm"]
    names = ", ".join(MONTHS[i] for i in em)
    return (f"Under the {policy} level rule the reservoir is kept empty in {names}, the months that bring {share:.0f} % of the year's rain. "
            "Water caught in those months is drawn down to the recharge wells to keep the space free, so it is not carried into the dry season. "
            "This follows from the rule: the largest day on record in those months is more than an empty reservoir can hold. "
            "The moderate rule (1-in-10-year month) keeps water in those months but lets water leave the lease in more years. Which rule to adopt is an open decision for the hydrogeologist.")


def triggers(NZ, curve, W, res):
    """What the forecast can still do: free space needed for each IMD rain class against what the wells release in 48 h."""
    rows = []
    dmm = float(NZ.get("design_mm") or round(E.gev_level(E.DESIGN_T)))
    for lab, mm, txt in (("Heavy, lower end", 64.5, "Clear the drains and inlets; the level should already be at or below the limit; open all wells."),
                         ("Heavy, upper end", 115.5, "The reservoir must be nearly empty; open all wells and stop topping up from roof tanks."),
                         (f"Design storm (100-year, GEV)", dmm, "The reservoir must be empty when it starts; open all wells, stop topping up from roof tanks, clear every inlet."),
                         ("Very heavy, 24 h", 150.0, f"Beyond the {dmm:g} mm design: the reservoir cannot hold this even if empty; expect water to leave the lease."),
                         ("Extremely heavy", 204.5, "Stress storm: well beyond the reservoir; protect buildings and the road; the plan cannot hold it.")):
        need = float(np.interp(mm, *curve))
        rows.append({"class": lab, "rain_mm": mm, "return_period_yr": E.return_period_years(mm), "free_space_m3": min(need, res), "short_m3": max(need - res, 0.0), "highest_level_m3": max(res - need, 0.0),
                     "released_48h_m3": 2.0 * float(W), "level_ok_with_48h_m3": max(res - need, 0.0) + 2.0 * float(W), "action": txt})
    return rows


def _heavy_free(hv, tcap):
    """How empty the roof tanks are when a heavy-rain day begins (from the daily run, start-up years left out)."""
    out = {"tank_usable_m3": float(tcap)}
    for thr in (64.5, 90.0):
        f = np.array([x[1] for x in hv if x[0] >= thr], dtype=float)
        k = "ge%g" % thr
        if len(f) == 0 or tcap <= 0:
            out[k] = {"n": int(len(f)), "mean_free_m3": 0.0, "mean_free_pct": 0.0, "p10_free_pct": 0.0, "p90_free_pct": 0.0, "share_days_over_half_free_pct": 0.0}
        else:
            out[k] = {"n": int(len(f)), "mean_free_m3": float(f.mean()), "mean_free_pct": float(100 * f.mean() / tcap), "p10_free_pct": float(100 * np.percentile(f, 10) / tcap),
                      "p90_free_pct": float(100 * np.percentile(f, 90) / tcap), "share_days_over_half_free_pct": float(100 * np.mean(f >= 0.5 * tcap))}
    return out


def drought_plan(daily_path, NZ, par_in=None):
    """Full result for the Studio. NZ: the net zero plan inputs (lease, roof, road, coefficients, reservoir...). par_in: overrides of PAR_DEFAULT."""
    par = {**PAR_DEFAULT, **{k: v for k, v in (par_in or {}).items() if v is not None}}
    s = load_daily(daily_path)
    st = month_stats(s)
    res = float(NZ["reservoir_m3"])
    res_area = res / float(NZ["reservoir_depth_m"])
    evap = float(NZ.get("evap_mm_d", 4.5))
    curve = need_curve(NZ)
    site = Site(s, NZ, par)
    W = float(par["wells_m3d"])
    pol = par["policy"]
    caps = {p: caps_by_month(p, st, curve, res) for p in ("strict", "moderate", "none")}
    tk = roof_tanks(NZ, par)
    A, mon, flag = run(site, float(par["persons"]), tk, W, caps[pol], par, res, res_area, evap)
    cen = _summ(A, flag, site)
    rti = roof_tank_info(NZ, par)
    hv = mon.pop("hv", [])
    rti["heavy_days"] = _heavy_free(hv, sum(t[0] for t in tk))
    yrs = [site.y0 + i for i in range(site.ny)]
    rain_year = st["annual_series"]
    runoff_year = (site.runoff_year["roof"] + site.runoff_year["road"] + site.runoff_year["green"])
    tot = {"mean": float(runoff_year.mean()), "roof": float(site.runoff_year["roof"].mean()), "road": float(site.runoff_year["road"].mean()), "green": float(site.runoff_year["green"].mean()),
           "p10": float(np.percentile(runoff_year, 10)), "p20": float(np.percentile(runoff_year, 20)), "min": float(runoff_year.min()), "min_year": int(site.y0 + int(np.argmin(runoff_year))),
           "rain_on_lease": float(np.mean([rain_year[y] for y in yrs]) / 1000.0 * NZ["lease_m2"])}
    # calendar rows
    cal = []
    cm = caps[pol]
    for i, r in enumerate(st["rows"]):
        nxt = cm[(i + 1) % 12]
        band = "high" if r["max_day_mm"] >= 90 else ("moderate" if r["max_day_mm"] >= 50 else "low")
        drop = max(cm[i] - nxt, 0.0)
        lead = int(math.ceil(drop / W)) if W > 0 and drop > 0 else 0
        cal.append({**r, "risk": band, "free_space_m3": res - cm[i], "highest_level_m3": cm[i], "moderate_level_m3": caps["moderate"][i],
                    "drop_to_next_m3": drop, "lead_days_for_next": min(lead, 999)})
    mm = []
    for m in range(12):
        d = max(mon["days"][m], 1)
        k = site.ny
        mm.append({"month": MONTHS[m], "pot_dem": mon["pot_dem"][m] / k, "from_rain": mon["from_rain"][m] / k, "sup_pot": mon["sup_pot"][m] / k, "np_dem": mon["np_dem"][m] / k,
                   "recycled_used": mon["recycled_used"][m] / k, "surplus": mon["surplus"][m] / k, "irr": mon["irr"][m] / k, "evap": mon["evap"][m] / k, "level_mean": mon["level"][m] / d})
    ann = []
    for i, y in enumerate(yrs):
        ann.append({"year": y, "rain_mm": rain_year.get(y), "runoff_m3": float(runoff_year[i]), "pot_dem": A["pot_dem"][i], "from_rain": A["from_rain"][i], "sup_pot": A["sup_pot"][i],
                    "spill": A["spill"][i], "rech": A["rech"][i], "surplus": A["surplus"][i], "irr": A["irr"][i], "np_sup": A["sup_np"][i]})
    # sensitivity: people per flat x roof tank
    sens = []
    tot_t = sum(t[0] for t in tk)
    Tlist = sorted(set([0.0, 2000.0, 5000.0, 10000.0] + ([round(tot_t, 1)] if tot_t > 0 else [])))
    for p in PERSONS_LIST:
        for T in Tlist:
            a, _, f = run(site, p, _scale_tank(tk, T), W, caps[pol], par, res, res_area, evap)
            r = _summ(a, f, site)
            sens.append({"persons": p, "people": p * par["flats"], "tank_m3": T, "potable_demand": r["pot_dem"], "sup_mean": r["sup_pot"], "sup_p90": r["sup_pot_p90"], "sup_max": r["sup_pot_max"],
                         "share_met": r["share_met_by_rain"], "spill_mean": r["spill"], "years_with_spill": r["years_with_spill"], "surplus_mean": r["surplus"], "surplus_wet": r["surplus_wet"], "rech_mean": r["rech"]})
    pols = []
    for p in ("strict", "moderate", "none"):
        a, _, f = run(site, float(par["persons"]), tk, W, caps[p], par, res, res_area, evap)
        r = _summ(a, f, site)
        pols.append({"policy": p, "levels": caps[p], "sup_mean": r["sup_pot"], "share_met": r["share_met_by_rain"], "spill_mean": r["spill"], "years_with_spill": r["years_with_spill"], "years": r["years_counted"], "rech_mean": r["rech"]})
    people = float(par["persons"]) * par["flats"]
    demand = {"people": people, "domestic_m3d": people * par["lpcd"] / 1000.0, "flush_m3d": people * par["flush_lpcd"] / 1000.0, "potable_m3d": people * (par["lpcd"] - par["flush_lpcd"]) / 1000.0,
              "potable_m3y": people * (par["lpcd"] - par["flush_lpcd"]) * 365 / 1000.0, "recycled_m3d": people * par["lpcd"] * par["recover"] / 1000.0,
              "irrigation_m3y": cen["irr"], "fountain_m3d": par["fountain_m2"] * par["fountain_mm_d"] / 1000.0}
    driest = sorted([a for a in ann if a["rain_mm"] is not None and a["year"] >= site.y0 + 2], key=lambda a: a["rain_mm"])[:5]
    trig = triggers(NZ, curve, W, res)
    notes = ["Every number comes from the 125-year IMD daily record and the planner assumptions; nothing is calibrated on site. The daily grid understates short intense rain.",
             "The risk calendar and the free-space rule use the observed record directly (largest day of each month, 1-in-10-year month). Return periods of the forecast classes and the design storm come from the GEV fit of the annual maximum days (100-year day about 135 mm); Gumbel was rejected for this record.",
             "Potable-quality water from the reservoir needs treatment; the model does not include treatment or its losses.",
             "Treated wastewater is assumed to be 80 % of domestic use with 90 % recovery (72 % of the daily use); it is used first for flushing, irrigation and the fountain.",
             "Water above the reservoir volume is counted as leaving the lease. The two first years of the record are dropped as a start-up period.",
             "Water drawn down to the recharge wells to keep the free space is not counted as supply: the earlier M7d runs show little retention in an open aquifer.",
             "Monthly reference evaporation, crop factor, planted area, fountain size and persons per flat are assumptions to be replaced with measured or design values.",
             "Well yield and sustainable abstraction are not tested: the outside-supply figure is a requirement, not a promise that the wells can deliver it.",
             E.ROOF_LOSS_NOTE]
    emn = empty_months_note(caps[pol], st, res, pol)
    if emn:
        notes.insert(0, emn)
    return {"calendar": cal, "empty_months_note": emn, "roof_loss_mm": ROOF_LOSS_MM, "stats": {k: v for k, v in st.items() if k not in ("rows", "annual_series")}, "central": cen, "monthly": mm, "annual": ann, "sensitivity": sens, "policies": pols,
            "demand": demand, "supply": tot, "triggers": trig, "driest": driest, "notes": notes, "reservoir_m3": res, "wells_m3d": W, "roof_tank": rti,
            "curve": {"rain_mm": curve[0], "need_m3": curve[1]}, "inputs": {**par, "reservoir_m3": res, "policy": pol, "tank_total_m3": rti["usable_m3"]}}


# =====================================================================================================================
# v1.13.0  Closed loop: treated wastewater taken through UF, reverse osmosis and UV (NEWater-type water) for all uses,
#          with borewells as a source that has a pumping capacity and a draft check.
# =====================================================================================================================
LOOP_DEFAULT = {
    "dc_lpcd": 10.0,          # drinking and cooking water, litres per person per day (the share that is swallowed)
    "ro_recovery": 0.75,      # share of the membrane feed that becomes pure water; the rest is concentrate
    "treated_tank_m3": 2000.0,  # store for treated wastewater ahead of the membrane plant (carries water between days)
    "bw_m3d": 129.6,          # borewell pumping capacity, m3/d = number x yield x hours (set from those three; placeholder: no test pumping yet)
    "pure_drink": True,       # pure water may be used for drinking and cooking
    "conc_to_c": False,       # v1.18.0: the concentrate has no use on the lease; it is taken away by tanker
    "rch_frac": 0.10,         # share of rain on the open ground that recharges the aquifer (placeholder)
    # v1.16.0
    "hq_all": True,           # v1.18.0: one grade only. Every use takes pure (filtered) water; the concentrate and sludge leave by tanker
    "bw_ro": True,            # borewell water also passes reverse osmosis (deep Aquifer II water often has fluoride and nitrate above limits)
    "n_bw": 3.0,              # number of borewells (the site may need 3 or more)
    "bw_yield_m3h": 3.6,      # yield of one deep borewell: about 1 L/s = 3.6 m3/h (regional deep-borewell reports; not measured on site)
    "bw_hours": 12.0,         # pumping hours per day (placeholder)
    # v1.17.0
    "net_evap_mm_y": 1000.0,  # net evaporation of a concentrate pond, mm a year (placeholder; pond area = concentrate / this)
    "use_rain": True,         # stage switches used only for the three-stage plan: False = rain is not used as a source
    "use_ww": True,           # False = wastewater is not reused (borewells only)
    # v1.17.5
    "pure_topup": True,       # v1.17.8: treated wastewater with no use is turned into pure water for chambers A and B (set from the Net zero roof tank inputs)
    # v1.18.0: tanker account for the waste stream (RO concentrate plus sludge) and phased occupancy (placeholders; may change)
    "tanker_m3": 5.0,         # tanker size, m3 (small 4-6, medium 8-10, large 12-20)
    "hold_days": 2.0,         # days of waste the holding tank must keep if a tanker does not come
    "trip_cost": 2000.0,      # rupees per trip (Bengaluru 5-6 kL: 1,500-2,500; 8-10 kL: 2,500-4,000; 12+ kL: 4,500-8,000+)
    "sludge_lpcd": 0.3,       # thickened sludge from the wastewater plant, litres per person per day (placeholder)
    "phases": [{"year": 1, "occ": 0.2, "built": 0.2, "planted": 0.2}, {"year": 2, "occ": 0.4, "built": 0.4, "planted": 0.4}, {"year": 3, "occ": 0.6, "built": 0.6, "planted": 0.6},
               {"year": 4, "occ": 0.8, "built": 0.8, "planted": 0.8}, {"year": 5, "occ": 1.0, "built": 1.0, "planted": 1.0}],
    "conc_irr_share": 0.0,    # share of the irrigation water that may be concentrate (0 = none: fresh-water plants and trees get no concentrate); flushing takes concentrate first; the fountain never does
}


def _loop_par(lp_in):
    lp = {**LOOP_DEFAULT, **{k: v for k, v in (lp_in or {}).items() if v is not None}}
    for k in ("dc_lpcd", "treated_tank_m3", "bw_m3d", "n_bw", "bw_yield_m3h", "bw_hours"):
        lp[k] = float(lp[k])
    lp["hq_all"], lp["bw_ro"] = bool(lp["hq_all"]), bool(lp["bw_ro"])
    lp["use_rain"], lp["use_ww"] = bool(lp["use_rain"]), bool(lp["use_ww"])
    lp["pure_topup"] = bool(lp["pure_topup"])
    lp["net_evap_mm_y"] = float(lp["net_evap_mm_y"])
    lp["bw_m3d"] = lp["n_bw"] * lp["bw_yield_m3h"] * lp["bw_hours"]          # capacity = number x yield x hours
    lp["ro_recovery"] = float(lp["ro_recovery"])
    lp["rch_frac"] = float(lp["rch_frac"])
    lp["pure_drink"] = bool(lp["pure_drink"])
    lp["conc_to_c"] = bool(lp["conc_to_c"])
    lp["conc_irr_share"] = min(max(float(lp["conc_irr_share"]), 0.0), 1.0)
    lp["hq_all"], lp["conc_to_c"], lp["conc_irr_share"] = True, False, 0.0           # v1.18.0: one grade, no use for the concentrate
    for k in ("tanker_m3", "hold_days", "trip_cost", "sludge_lpcd"):
        lp[k] = max(float(lp[k]), 0.0)
    lp["tanker_m3"] = max(lp["tanker_m3"], 0.5)
    ph = []
    for i, x in enumerate(lp.get("phases") or []):
        occ = min(max(float(x.get("occ", 1.0)), 0.0), 1.0)
        ph.append({"year": int(x.get("year", i + 1)), "occ": occ, "built": min(max(float(x.get("built", occ)), 0.0), 1.0), "planted": min(max(float(x.get("planted", occ)), 0.0), 1.0)})
    lp["phases"] = ph or [{"year": 1, "occ": 1.0, "built": 1.0, "planted": 1.0}]
    return lp


_LA = ("ab_dem", "from_rain", "from_pure", "from_bw", "from_out", "c_dem", "c_conc", "c_tert", "c_rain", "c_bw", "c_out", "tert_in", "ro_feed", "pure", "conc",
       "tert_over", "conc_extra", "spill", "rech", "evap", "irr", "bw_tot", "out_tot", "cc_f", "cc_i", "topup")


def run_loop(site, persons, tank, W, caps, par, res, res_area, evap_mm_d, lp):
    n, ny = site.n, site.ny
    capd = np.array([caps[m] for m in site.mo_ext], dtype=float)
    capeff = capd[:n].copy()
    for k in range(1, 46):
        capeff = np.minimum(capeff, capd[k:k + n] + k * W)
    capeff = capeff.tolist()
    people = persons * par["flats"]
    ab_d = people * (par["lpcd"] - par["flush_lpcd"]) / 1000.0
    dA = min(people * lp["dc_lpcd"] / 1000.0, ab_d)
    dB = ab_d - dA
    flush_d = people * par["flush_lpcd"] / 1000.0
    fount_d = par["fountain_m2"] * par["fountain_mm_d"] / 1000.0
    Qt = people * par["lpcd"] * par["recover"] / 1000.0
    Tcap, r, bwcap = lp["treated_tank_m3"], max(min(lp["ro_recovery"], 0.99), 0.3), lp["bw_m3d"]
    pure_drink, conc_to_c = lp["pure_drink"], lp["conc_to_c"]
    conc_irr = min(max(float(lp.get("conc_irr_share", 0.0)), 0.0), 1.0)
    hq, bw_ro = bool(lp.get("hq_all")), bool(lp.get("bw_ro", True))
    use_rain, use_ww = bool(lp.get("use_rain", True)), bool(lp.get("use_ww", True))
    A = {k: [0.0] * ny for k in _LA}
    mon = {k: [0.0] * 12 for k in ("ab_dem", "from_rain", "from_pure", "from_bw", "from_out", "c_dem", "c_conc", "c_tert", "c_rain", "c_bw", "c_out", "tert_over", "conc_extra", "level", "days", "bw_tot", "conc", "irr")}
    flag_out = [False] * n
    bw_day, feed_day = [0.0] * n, [0.0] * n
    V = Ts = 0.0
    tk = _norm_tank(tank)
    nt = len(tk)
    tv = [0.0] * nt
    tp = [0.0] * nt
    capm = _capm(tk)
    iN, iR = [j for j in range(nt) if tk[j][4] != "A"], [j for j in range(nt) if tk[j][4] == "A"]
    topup = bool(lp.get("pure_topup", True)) and any(t[4] in ("A", "B") for t in tk)
    dec1 = site.dec1
    mon["dec1"] = []
    mon["cday"] = [0.0] * n                  # v1.18.0: concentrate with no use, each day (goes to the tanker account)
    yi, mo = site.yi, site.mo
    roof, road, green, irr = site.roof, site.road, site.green, site.irr
    for i in range(n):
        y, m = yi[i], mo[i]
        r_roof, r_oth = roof[i], road[i] + green[i]
        ov = _roof_fill(tk, tv, capm, m, r_roof)
        V += ov + r_oth
        if V > res:
            A["spill"][y] += V - res
            V = res
        Ts += Qt
        A["tert_in"][y] += Qt
        bw_av = bwcap
        if not hq:
            # drinking-quality and bathing/washing water: rain first, then pure water, then borewell (through reverse osmosis when bw_ro), then outside supply
            remA, remB = dA, dB
            need = remA + remB
            t, pt = _draw(tv, tp, need, iN) if (use_rain and nt) else (0.0, 0.0)
            need -= t
            rr = min(V, need) if use_rain else 0.0
            V -= rr
            need -= rr
            t2, pt2 = _draw(tv, tp, need, iR) if (use_rain and nt) else (0.0, 0.0)
            need -= t2
            pt += pt2
            used_all = remA + remB - need
            gA = min(remA, used_all)
            remA -= gA
            remB -= used_all - gA
            used_rain = used_all - pt
            pure_need = remB + (remA if pure_drink else 0.0)
            feed = min(Ts, pure_need / r) if (pure_need > 1e-12 and use_ww) else 0.0
            pure = feed * r
            conc = feed - pure
            Ts -= feed
            if pure_drink:
                uA = min(remA, pure)
                remA -= uA
                pure -= uA
            uB = min(remB, pure)
            remB -= uB
            pure -= uB
            used_pure = feed * r - pure + pt
            rem = remA + remB
            if bw_ro:
                raw_a = min(rem / r, bw_av) if rem > 1e-12 else 0.0
                bq = raw_a * r
                cbw = raw_a - bq
            else:
                raw_a = bq = min(rem, bw_av)
                cbw = 0.0
            bw_av -= raw_a
            rem -= bq
            out_ab = rem
            # flushing, irrigation, fountain: concentrate (flushing first, then the allowed share of irrigation; never the fountain),
            # then treated wastewater, reservoir, borewell, outside supply
            conc_av = conc + cbw
            Cd = flush_d + fount_d + irr[i]
            c = Cd
            if conc_to_c:
                ccf = min(conc_av, flush_d)
                cci = min(conc_av - ccf, conc_irr * irr[i])
            else:
                ccf = cci = 0.0
            cc = ccf + cci
            c -= cc
            cx = conc_av - cc
            ct = min(Ts, c) if use_ww else 0.0
            Ts -= ct
            c -= ct
            cr = min(V, c) if use_rain else 0.0
            V -= cr
            c -= cr
            cb = min(c, bw_av)
            bw_av -= cb
            c -= cb
            co = c
        else:
            # v1.16.0 high-quality standard: every use (flats, flushing, fountain, irrigation) gets water that has passed ultrafiltration/UV (rain)
            # or the membranes (wastewater, borewell). Priority: rain, pure water from wastewater, borewell water through reverse osmosis, outside supply.
            D = ab_d + flush_d + fount_d + irr[i]
            need = D
            t, pt = _draw(tv, tp, need, iN) if (use_rain and nt) else (0.0, 0.0)
            need -= t
            rr = min(V, need) if use_rain else 0.0
            V -= rr
            need -= rr
            t2, pt2 = _draw(tv, tp, need, iR) if (use_rain and nt) else (0.0, 0.0)
            need -= t2
            pt += pt2
            used_rain = D - need - pt
            feed = min(Ts, need / r) if (need > 1e-12 and use_ww) else 0.0
            pure_ww = feed * r
            conc = feed - pure_ww
            Ts -= feed
            need -= pure_ww
            if bw_ro:
                raw = min(need / r, bw_av) if need > 1e-12 else 0.0
                pbw = raw * r
                cbw = raw - pbw
            else:
                raw = min(max(need, 0.0), bw_av)
                pbw, cbw = raw, 0.0
            bw_av -= raw
            need -= pbw
            used_pure, bq, cb = pure_ww + pt, pbw, 0.0
            out_ab = max(need, 0.0)
            Cd, cc, ct, cr, co = flush_d + fount_d + irr[i], 0.0, 0.0, 0.0, 0.0
            ccf = cci = 0.0
            cx = conc + cbw                       # all concentrate has no use under the high-quality standard
            pure_tot, conc_tot, feed_tot, bwt = pure_ww + pbw, conc + cbw, feed + raw, raw
        if not hq:
            pure_tot, conc_tot, feed_tot, bwt = feed * r + (bq if bw_ro else 0.0), conc + cbw, feed + raw_a, raw_a + cb
        top_pure = 0.0
        if topup:
            # pure-water top-up (v1.17.8): treated wastewater that would otherwise have no use (treated tank full) goes through the membranes into chamber A, then B
            avail = Ts - Tcap
            if avail > 1e-9:
                space = sum(max(capm[j][m] - tv[j], 0.0) for j in range(nt) if tk[j][4] in ("A", "B"))
                if space > 1e-9:
                    top_feed = min(avail, space / r)
                    top_pure = top_feed * r
                    top_conc = top_feed - top_pure
                    Ts -= top_feed
                    rest = top_pure
                    for kind in ("A", "B"):
                        for j in range(nt):
                            if tk[j][4] == kind and rest > 1e-12:
                                a = min(max(capm[j][m] - tv[j], 0.0), rest)
                                tv[j] += a
                                tp[j] += a
                                rest -= a
                    u = 0.0
                    if not hq:
                        u = min(top_conc, ct)           # the extra concentrate replaces treated wastewater in flushing today
                        Ts += u
                        ct -= u
                        ccf += u
                        cc += u
                    cx += top_conc - u
                    pure_tot += top_pure
                    conc_tot += top_conc
                    feed_tot += top_feed
        ev = min(evap_mm_d * res_area * E.evap_area_frac(V / res) / 1000.0, V) if res > 0 else 0.0
        V -= ev
        ex = V - capeff[i]
        if ex > 0:
            d = min(ex, W)
            V -= d
            A["rech"][y] += d
        over = max(Ts - Tcap, 0.0)
        Ts -= over
        for key, val in (("ab_dem", ab_d), ("from_rain", used_rain), ("from_pure", used_pure), ("from_bw", bq), ("from_out", out_ab), ("c_dem", Cd), ("c_conc", cc), ("c_tert", ct), ("c_rain", cr),
                         ("c_bw", cb), ("c_out", co), ("cc_f", ccf), ("cc_i", cci), ("ro_feed", feed_tot), ("pure", pure_tot), ("conc", conc_tot), ("tert_over", over), ("conc_extra", cx), ("evap", ev), ("irr", irr[i]),
                         ("bw_tot", bwt), ("out_tot", out_ab + co), ("topup", top_pure)):
            A[key][y] += val
            if key in mon and y >= 2:                 # v1.17.1: monthly figures use the counted years only (the first two are start-up)
                mon[key][m] += val
        if y >= 2:
            mon["level"][m] += V
            mon["days"][m] += 1
            if i in dec1:
                mon["dec1"].append(sum(tv))
        if out_ab + co > 1e-9:
            flag_out[i] = True
        bw_day[i] = bwt
        feed_day[i] = feed_tot
        mon["cday"][i] = cx
    return A, mon, flag_out, bw_day, feed_day


def _lsumm(A, flag, site, bw_day, feed_day, skip=2):
    sl = slice(skip, None)
    out = {k: float(np.mean(v[sl])) for k, v in A.items()}
    ot = np.array(A["out_tot"][sl])
    bt = np.array(A["bw_tot"][sl])
    sw = np.array(A["spill"][sl])
    fd = np.array(feed_day[int(skip * 365.25):])
    bd = np.array(bw_day[int(skip * 365.25):])
    out.update({"out_p90": float(np.percentile(ot, 90)), "out_max": float(ot.max()), "ext_max_year": int(site.y0 + skip + int(np.argmax(ot + bt))), "years_with_out": float(100 * np.mean(ot > 1)),
                "bw_p90": float(np.percentile(bt, 90)), "bw_max": float(bt.max()), "ext_tot": float(np.mean(ot + bt)), "ext_p90": float(np.percentile(ot + bt, 90)), "ext_max": float((ot + bt).max()),
                "years_with_spill": int(np.sum(sw > 1)), "years_counted": int(len(sw)), "longest_out_run_d": int(_longest(flag)), "feed_max_d": float(fd.max()), "feed_p95_d": float(np.percentile(fd[fd > 0], 95)) if (fd > 0).any() else 0.0,
                "bw_max_d": float(bd.max()), "bw_days_pct": float(100 * np.mean(bd > 1e-9)), "bw_cap_days_pct": float(100 * np.mean(bd >= 0.999 * max(bd.max(), 1e-9))) if bd.max() > 0 else 0.0})
    return out


def _spell_sim(par, lp, res_dec, tank, days, irr_d, hq):
    """One dry spell with no rain at all, day by day, with the same order of use as run_loop (v1.17.5). Stored rain is the reservoir at its
    December level plus the roof tank, the treated-water tank is full at the start, demand is the same every day.
    Returns the borewell water pumped and the outside supply needed on each day."""
    r = max(min(lp["ro_recovery"], 0.99), 0.3)
    people = float(par["persons"]) * par["flats"]
    ab_d = people * (par["lpcd"] - par["flush_lpcd"]) / 1000.0
    dA = min(people * lp["dc_lpcd"] / 1000.0, ab_d)
    dB = ab_d - dA
    flush_d = people * par["flush_lpcd"] / 1000.0
    fount_d = par["fountain_m2"] * par["fountain_mm_d"] / 1000.0
    Qt = people * par["lpcd"] * par["recover"] / 1000.0
    Tcap, bwcap = float(lp["treated_tank_m3"]), float(lp["bw_m3d"])
    bw_ro, pure_drink, conc_to_c = bool(lp["bw_ro"]), bool(lp["pure_drink"]), bool(lp["conc_to_c"])
    cshare = min(max(float(lp.get("conc_irr_share", 0.0)), 0.0), 1.0)
    V, tank_v, Ts = float(res_dec), float(tank), Tcap
    pumped, outside, conc_unused = [], [], []
    for _ in range(int(days)):
        Ts += Qt
        bw_av = bwcap
        if hq:
            need = ab_d + flush_d + fount_d + irr_d
            t = min(tank_v, need)
            tank_v -= t
            need -= t
            rr = min(V, need)
            V -= rr
            need -= rr
            feed = min(Ts, need / r) if need > 1e-12 else 0.0
            Ts -= feed
            need -= feed * r
            if bw_ro:
                raw = min(need / r, bw_av) if need > 1e-12 else 0.0
                need -= raw * r
            else:
                raw = min(max(need, 0.0), bw_av)
                need -= raw
            pumped.append(raw)
            outside.append(max(need, 0.0))
            conc_unused.append(feed * (1 - r) + (raw * (1 - r) if bw_ro else 0.0))
        else:
            remA, remB = dA, dB
            need = remA + remB
            t = min(tank_v, need)
            tank_v -= t
            need -= t
            rr = min(V, need)
            V -= rr
            need -= rr
            used_rain = remA + remB - need
            gA = min(remA, used_rain)
            remA -= gA
            remB -= used_rain - gA
            pure_need = remB + (remA if pure_drink else 0.0)
            feed = min(Ts, pure_need / r) if pure_need > 1e-12 else 0.0
            pure = feed * r
            conc = feed - pure
            Ts -= feed
            if pure_drink:
                uA = min(remA, pure)
                remA -= uA
                pure -= uA
            uB = min(remB, pure)
            remB -= uB
            pure -= uB
            rem = remA + remB
            if bw_ro:
                raw_a = min(rem / r, bw_av) if rem > 1e-12 else 0.0
                bq = raw_a * r
                cbw = raw_a - bq
            else:
                raw_a = bq = min(rem, bw_av)
                cbw = 0.0
            bw_av -= raw_a
            rem -= bq
            conc_av = conc + cbw
            c = flush_d + fount_d + irr_d
            if conc_to_c:
                ccf = min(conc_av, flush_d)
                cci = min(conc_av - ccf, cshare * irr_d)
            else:
                ccf = cci = 0.0
            c -= ccf + cci
            ct = min(Ts, c)
            Ts -= ct
            c -= ct
            cr = min(V, c)
            V -= cr
            c -= cr
            cb = min(c, bw_av)
            c -= cb
            pumped.append(raw_a + cb)
            outside.append(rem + c)
            conc_unused.append(conc_av - ccf - cci)
        Ts = min(Ts, Tcap)
    return pumped, outside, conc_unused


def _spell_check(st, caps, par, lp, plants, tank, hq=True):
    """Dry-spell check (v1.17.4, run day by day from v1.17.5 for either grade). A spell with no rain at all, for the whole-year spell lengths of the
    rain record (median year, 1 year in 10, longest). Order of use follows the daily model: stored rain first (reservoir at its December level plus the
    roof tank), then treated wastewater (its daily flow, plus the treated tank full at the start), then borewell water."""
    r = max(min(lp["ro_recovery"], 0.99), 0.3)
    people = float(par["persons"]) * par["flats"]
    ww_pure_d = people * par["lpcd"] * par["recover"] / 1000.0 * r
    res_dec = float(caps[11])
    store0 = res_dec + float(tank)
    tank_pure = float(lp["treated_tank_m3"]) * r
    cap_d = float(lp["bw_m3d"])
    per_bw = float(lp["bw_yield_m3h"]) * float(lp["bw_hours"])
    flat_d = people * par["lpcd"] / 1000.0
    fount_d = par["fountain_m2"] * par["fountain_mm_d"] / 1000.0
    sp = st["spells"]["Whole year"]
    spells = [("Median year", int(sp["median"])), ("1 year in 10", int(sp["p90"])), ("Longest on record", int(sp["max"]))]
    levels = [("average day", plants["demand_mean_m3d"]), ("peak day, every day", plants["demand_max_m3d"])]
    rows = []
    for lab, days in spells:
        for lv, dem in levels:
            pumped, outside, cun = _spell_sim(par, lp, res_dec, tank, days, dem - flat_d - fount_d, hq)
            top = max(pumped) if pumped else 0.0
            saved = sum((top - x) / top for x in pumped) if top > 1e-9 else float(days)
            zero = 0
            for x in pumped:
                if x > 1e-9:
                    break
                zero += 1
            tot, short = sum(pumped), sum(outside)
            rows.append({"spell": lab, "days": days, "level": lv, "demand_m3d": dem, "before_bw": saved, "zero_days": zero, "run_days": float(days) - saved, "pumped_m3d": top,
                         "pumped_total_m3": tot, "borewells_needed": int(np.ceil(top / per_bw - 1e-9)) if per_bw > 0 else None, "spare_m3d": cap_d - top,
                         "min_yield_m3h": top / max(float(lp["n_bw"]) * float(lp["bw_hours"]), 1e-9), "short_total_m3": short, "ok": short < 1e-6 and top <= cap_d + 1e-9,
                         "conc_unused_total_m3": sum(cun)})
    return {"hq_all": hq, "rows": rows, "store0_m3": store0, "reservoir_dec_m3": res_dec, "roof_tank_m3": float(tank), "ww_pure_m3d": ww_pure_d, "treated_tank_pure_m3": tank_pure, "bw_cap_m3d": cap_d, "n_bw": float(lp["n_bw"]),
            "yield_m3h": float(lp["bw_yield_m3h"]), "hours": float(lp["bw_hours"]), "ro_recovery": r, "per_bw_m3d": per_bw}


def tanker_account(cday, people, lp, site, par, skip=2):
    """v1.18.0: the waste stream that leaves the lease by tanker each day = reverse-osmosis concentrate with no use (plus the concentrate from borewell
    water and from the pure-water top-up) plus thickened sludge from the wastewater plant. Counted years only (the first two are start-up)."""
    k0 = int(skip * 365.25)
    c = np.array(cday[k0:], dtype=float)
    sl_d = people * float(lp["sludge_lpcd"]) / 1000.0
    v = c + sl_d
    ny = max(len(v) / 365.25, 1e-9)
    size = float(lp["tanker_m3"])

    def trips(sz):
        return float(np.sum(np.ceil(np.maximum(v, 0.0) / sz - 1e-9)))
    tr = trips(size)
    sizes = []
    for lab, sz, cost in (("Small tanker (4 to 6 kL), 5 kL", 5.0, 2000.0), ("Medium tanker (8 to 10 kL), 9 kL", 9.0, 3250.0), ("Large tanker (12 to 20 kL), 16 kL", 16.0, 6250.0)):
        t_ = trips(sz) / ny
        sizes.append({"label": lab, "size_m3": sz, "trips_y": t_, "trips_mean_d": t_ / 365.25, "cost_per_trip": cost, "cost_y": t_ * cost, "cost_per_m3": cost * t_ / max(float(v.sum()) / ny, 1e-9)})
    return {"conc_m3y": float(c.sum()) / ny, "sludge_m3y": sl_d * 365.25, "total_m3y": float(v.sum()) / ny, "mean_m3d": float(v.mean()), "p95_m3d": float(np.percentile(v, 95)), "max_m3d": float(v.max()),
            "conc_mean_m3d": float(c.mean()), "sludge_m3d": sl_d, "tanker_m3": size, "trips_y": tr / ny, "trips_mean_d": tr / ny / 365.25, "trips_max_d": float(np.ceil(v.max() / size - 1e-9)),
            "trip_cost": float(lp["trip_cost"]), "cost_y": tr / ny * float(lp["trip_cost"]), "cost_per_m3": float(lp["trip_cost"]) * tr / max(float(v.sum()), 1e-9),
            "hold_days": float(lp["hold_days"]), "hold_tank_m3": float(lp["hold_days"]) * float(v.max()), "sizes": sizes}


def phase_runs(s, NZ, par, lp, persons, tank, W, caps, res, res_area, evap, st, rech, ne_m, per_bw):
    """v1.18.0: the same closed-loop run for each year of the build-up (share of the flats occupied and of the planting in place). Roofs, roads, reservoir and
    roof tanks are kept at full build (safe side for storms); only the people and the planting change. Plant sizes (membranes, borewells) are as set."""
    rows = []
    for ph in lp["phases"]:
        par2 = {**par, "flats": par["flats"] * ph["occ"], "planted_m2": par["planted_m2"] * ph["planted"]}
        site2 = Site(s, NZ, par2)
        A2, mon2, f2, b2, d2 = run_loop(site2, persons, tank, W, caps, par2, res, res_area, evap, {**lp, "hq_all": True})
        r2 = _lsumm(A2, f2, site2, b2, d2)
        people = persons * par2["flats"]
        tk2 = tanker_account(mon2["cday"], people, lp, site2, par2)
        sp = np.array(A2["spill"][2:])
        rows.append({"year": ph["year"], "occ": ph["occ"], "planted": ph["planted"], "people": people, "demand_m3d": people * par["lpcd"] / 1000.0, "wastewater_m3d": people * par["lpcd"] * par["recover"] / 1000.0,
                     "ext_tot": r2["ext_tot"], "pumped": r2["bw_tot"], "pumped_max": r2["bw_max"], "peak_day": r2["bw_max_d"], "n_bw_peak": int(np.ceil(r2["bw_max_d"] / per_bw - 1e-9)) if per_bw > 0 else None,
                     "pure": r2["pure"], "conc_made": r2["conc"], "tert_over": r2["tert_over"], "from_rain": r2["from_rain"] + r2["c_rain"], "irr": r2["irr"],
                     "spill": r2["spill"], "spill_p90": float(np.percentile(sp, 90)), "spill_max": float(sp.max()), "years_with_spill": r2["years_with_spill"], "years_counted": r2["years_counted"],
                     "recharge_wells": r2["rech"], "tanker_mean_d": tk2["mean_m3d"], "tanker_max_d": tk2["max_m3d"], "tanker_m3y": tk2["total_m3y"], "trips_y": tk2["trips_y"], "trips_mean_d": tk2["trips_mean_d"],
                     "cost_y": tk2["cost_y"], "hold_tank_m3": tk2["hold_tank_m3"], "tank_dec1": float(np.mean(mon2["dec1"])) if mon2.get("dec1") else None})
    return {"rows": rows, "note": "Same rainfall record and same roofs, roads, reservoir and roof tanks (full build, safe side for storms); only the people and the planting change by year."}


def loop_plan(daily_path, NZ, par_in=None, lp_in=None):
    """Closed-loop result: open-loop reference, closed loop with pure water for all uses, closed loop without pure water for drinking,
    sensitivities, borewell draft check, membrane plant sizes."""
    par = {**PAR_DEFAULT, **{k: v for k, v in (par_in or {}).items() if v is not None}}
    lp = _loop_par(lp_in)
    s = load_daily(daily_path)
    st = month_stats(s)
    res = float(NZ["reservoir_m3"])
    res_area = res / float(NZ["reservoir_depth_m"])
    evap = float(NZ.get("evap_mm_d", 4.5))
    curve = need_curve(NZ)
    site = Site(s, NZ, par)
    W = float(par["wells_m3d"])
    caps = caps_by_month(par["policy"], st, curve, res)
    persons, tank = float(par["persons"]), roof_tanks(NZ, par)
    tank_tot = float(sum(t[0] for t in tank))
    lp["pure_topup"] = bool(lp["pure_topup"]) and float(NZ.get("rt_topup", 1.0)) >= 0.5

    def go(p=persons, T=tank, **ov):
        l2 = {**lp, **ov}
        A, mon, flag, bwd, fd = run_loop(site, p, T, W, caps, par, res, res_area, evap, l2)
        return _lsumm(A, flag, site, bwd, fd), A, mon

    # open loop (v1.12 model): everything beyond rain and treated wastewater for flushing comes from wells or outside
    Ao, _, fo = run(site, persons, tank, W, caps, par, res, res_area, evap)
    so = _summ(Ao, fo, site)
    open_row = {"label": "Open loop (treated water only for flushing, irrigation and fountain)", "ext_tot": so["sup_pot"] + so["sup_np"], "ext_p90": so["sup_pot_p90"], "ext_max": so["sup_pot_max"],
                "pure": 0.0, "surplus": so["surplus"], "conc_extra": 0.0, "years_with_spill": so["years_with_spill"], "rain_used": so["from_rain"]}
    cen, A, mon = go()
    scen = [open_row]
    scen.append({"label": "Closed loop, pure water for every use (one grade); concentrate and sludge leave by tanker", "ext_tot": cen["ext_tot"], "ext_p90": cen["ext_p90"], "ext_max": cen["ext_max"], "pure": cen["pure"],
                 "surplus": cen["tert_over"], "conc_extra": cen["conc_extra"], "years_with_spill": cen["years_with_spill"], "rain_used": cen["from_rain"] + cen["c_rain"]})
    sens = []
    for p in PERSONS_LIST:
        for Tt in (0.0, 2000.0, 5000.0):
            r_, _, _ = go(p=p, treated_tank_m3=Tt)
            sens.append({"group": "people_treated_tank", "persons": p, "people": p * par["flats"], "treated_tank_m3": Tt, "ext_tot": r_["ext_tot"], "ext_p90": r_["ext_p90"], "ext_max": r_["ext_max"], "out_tot": r_["out_tot"],
                         "bw_tot": r_["bw_tot"], "tert_over": r_["tert_over"], "conc_extra": r_["conc_extra"], "pure": r_["pure"], "ro_feed_max": r_["feed_max_d"]})
    for rr_ in (0.65, 0.75, 0.85):
        r_, _, _ = go(ro_recovery=rr_)
        sens.append({"group": "ro_recovery", "ro_recovery": rr_, "ext_tot": r_["ext_tot"], "ext_p90": r_["ext_p90"], "ext_max": r_["ext_max"], "out_tot": r_["out_tot"], "bw_tot": r_["bw_tot"], "tert_over": r_["tert_over"], "conc_extra": r_["conc_extra"], "pure": r_["pure"], "ro_feed_max": r_["feed_max_d"]})
    for T in sorted(set([0.0, 2000.0, 5000.0] + ([round(tank_tot, 1)] if tank_tot > 0 else []))):
        r_, _, _ = go(T=_scale_tank(tank, T))
        sens.append({"group": "roof_tank", "tank_m3": T, "ext_tot": r_["ext_tot"], "ext_p90": r_["ext_p90"], "ext_max": r_["ext_max"], "out_tot": r_["out_tot"], "bw_tot": r_["bw_tot"], "tert_over": r_["tert_over"], "conc_extra": r_["conc_extra"], "years_with_spill": r_["years_with_spill"], "pure": r_["pure"], "ro_feed_max": r_["feed_max_d"]})
    by_, bh_ = lp["bw_yield_m3h"], lp["bw_hours"]
    for nb in (1.0, 2.0, 3.0, 4.0, 5.0, 6.0):
        r_, _, _ = go(n_bw=nb, bw_m3d=nb * by_ * bh_)
        sens.append({"group": "borewell", "n_bw": nb, "bw_m3d": nb * by_ * bh_, "ext_tot": r_["ext_tot"], "ext_p90": r_["ext_p90"], "ext_max": r_["ext_max"], "out_tot": r_["out_tot"], "bw_tot": r_["bw_tot"], "out_p90": r_["out_p90"], "out_max": r_["out_max"], "longest_out_run_d": r_["longest_out_run_d"]})
    for hh in (8.0, 12.0, 16.0, 24.0):
        r_, _, _ = go(bw_hours=hh, bw_m3d=lp["n_bw"] * by_ * hh)
        sens.append({"group": "bw_hours", "bw_hours": hh, "bw_m3d": lp["n_bw"] * by_ * hh, "ext_tot": r_["ext_tot"], "bw_tot": r_["bw_tot"], "out_tot": r_["out_tot"], "out_max": r_["out_max"], "longest_out_run_d": r_["longest_out_run_d"], "bw_max_d": r_["bw_max_d"]})
    for yy in (1.8, 3.6, 7.2):
        r_, _, _ = go(bw_yield_m3h=yy, bw_m3d=lp["n_bw"] * yy * bh_)
        sens.append({"group": "bw_yield", "bw_yield_m3h": yy, "bw_m3d": lp["n_bw"] * yy * bh_, "ext_tot": r_["ext_tot"], "bw_tot": r_["bw_tot"], "out_tot": r_["out_tot"], "out_max": r_["out_max"], "longest_out_run_d": r_["longest_out_run_d"], "bw_max_d": r_["bw_max_d"]})
    for ro_ in (True, False):
        r_, _, _ = go(bw_ro=ro_)
        sens.append({"group": "bw_ro", "bw_ro": ro_, "ext_tot": r_["ext_tot"], "bw_tot": r_["bw_tot"], "out_tot": r_["out_tot"], "conc_extra": r_["conc_extra"], "ro_feed_max": r_["feed_max_d"], "pure": r_["pure"]})
    levers = []
    for lab, ov in (("Treated water 85 % of use (better collection and membrane bioreactor recovery)", {"recover": 0.85}),
                    ("Planted area halved (native, low-water planting)", {"planted_m2": par["planted_m2"] / 2.0}),
                    ("Use cut by 20 % (low-flow fixtures and metering)", {"lpcd": par["lpcd"] * 0.8, "flush_lpcd": par["flush_lpcd"] * 0.8}),
                    ("All three together", {"recover": 0.85, "planted_m2": par["planted_m2"] / 2.0, "lpcd": par["lpcd"] * 0.8, "flush_lpcd": par["flush_lpcd"] * 0.8})):
        par2 = {**par, **ov}
        site2 = Site(s, NZ, par2)
        A2, _, f2, b2, d2 = run_loop(site2, persons, tank, W, caps, par2, res, res_area, evap, lp)
        r2 = _lsumm(A2, f2, site2, b2, d2)
        levers.append({"label": lab, "ext_tot": r2["ext_tot"], "ext_p90": r2["ext_p90"], "ext_max": r2["ext_max"], "bw_max_d": r2["bw_max_d"], "tert_over": r2["tert_over"], "conc_extra": r2["conc_extra"]})
    yrs = [site.y0 + i for i in range(site.ny)]
    ann = [{"year": y, **{k: A[k][i] for k in ("ab_dem", "from_rain", "from_pure", "from_bw", "from_out", "c_dem", "c_conc", "c_tert", "c_rain", "c_bw", "c_out", "tert_over", "conc_extra", "spill", "bw_tot", "out_tot", "ro_feed", "pure")}} for i, y in enumerate(yrs)]
    mm = []
    k = site.ny - 2
    for m in range(12):
        d = max(mon["days"][m], 1)
        mm.append({"month": MONTHS[m], **{kk: mon[kk][m] / k for kk in ("ab_dem", "from_rain", "from_pure", "from_bw", "from_out", "c_dem", "c_conc", "c_tert", "c_rain", "c_bw", "c_out", "tert_over", "conc_extra", "bw_tot", "conc", "irr")}, "level_mean": mon["level"][m] / d,
                   "rain_mm": st["rows"][m]["mean_mm"], "days": mon["days"][m] / k})
    greenA = max(float(NZ["lease_m2"]) - float(NZ["roof_m2"]) - min(float(NZ["road_w_m"]) * float(NZ["road_len_m"]), max(float(NZ["lease_m2"]) - float(NZ["roof_m2"]), 0.0)), 0.0)
    rain_mean = st["annual_mean_mm"]
    rech = lp["rch_frac"] * rain_mean / 1000.0 * greenA
    people = persons * par["flats"]
    dom = people * par["lpcd"] / 1000.0
    ff = 1.0 / max(lp["ro_recovery"], 0.3)
    _flat_d, _fount_d = people * par["lpcd"] / 1000.0, par["fountain_m2"] * par["fountain_mm_d"] / 1000.0
    _irr = np.array(site.irr[int(2 * 365.25):], dtype=float)
    plants = {"demand_wet_m3d": _flat_d + _fount_d, "demand_mean_m3d": _flat_d + _fount_d + float(_irr.mean()), "demand_max_m3d": _flat_d + _fount_d + float(_irr.max()), "people": people, "domestic_m3d": dom, "stp_inflow_m3d": dom * 0.8, "tertiary_m3d": people * par["lpcd"] * par["recover"] / 1000.0, "ro_feed_mean_m3d": cen["ro_feed"] / 365.0,
              "ro_feed_max_m3d": cen["feed_max_d"], "ro_feed_p95_m3d": cen["feed_p95_d"], "pure_mean_m3d": cen["pure"] / 365.0, "conc_mean_m3d": cen["conc"] / 365.0, "bw_max_m3d": cen["bw_max_d"],
              "pure_demand_m3d": (dom if lp["hq_all"] else people * (par["lpcd"] - par["flush_lpcd"]) / 1000.0), "ro_factor": ff, "hq_all": lp["hq_all"], "bw_ro": lp["bw_ro"]}
    gw = {"rch_frac": lp["rch_frac"], "pervious_m2": greenA, "recharge_m3y": rech, "draft_mean_m3y": cen["bw_tot"], "draft_p90_m3y": cen["bw_p90"], "draft_max_m3y": cen["bw_max"],
          "draft_to_recharge": cen["bw_tot"] / rech if rech > 0 else None, "bw_max_m3d": cen["bw_max_d"], "bw_days_pct": cen["bw_days_pct"], "n_bw": lp["n_bw"], "bw_cap_m3d": lp["bw_m3d"], "per_bw_max_m3d": cen["bw_max_d"] / max(lp["n_bw"], 1.0),
          "recharge_wells_m3y": cen["rech"], "recharge_total_m3y": rech + cen["rech"], "net_draw_m3y": cen["bw_tot"] - rech - cen["rech"], "draft_to_recharge_total": cen["bw_tot"] / (rech + cen["rech"]) if (rech + cen["rech"]) > 0 else None}
    lease_m2 = float(NZ["lease_m2"])
    ne_m = max(lp["net_evap_mm_y"], 1e-6) / 1000.0
    per_bw = by_ * bh_
    stages = []
    for lab, ov in (("Stage 1: borewells only", {"use_rain": False, "use_ww": False}),
                    ("Stage 2: add wastewater reuse", {"use_rain": False, "use_ww": True}),
                    ("Stage 3: add rain reuse (full plan)", {"use_rain": True, "use_ww": True})):
        r_, _, _ = go(bw_m3d=1.0e6, **ov)          # borewell capacity not limited here: the result is what the borewells would have to supply
        pk, av = r_["bw_max_d"], r_["bw_tot"] / 365.25
        stages.append({"label": lab, "bw_tot": r_["bw_tot"], "bw_mean_d": av, "bw_max_d": pk, "bw_p90": r_["bw_p90"], "bw_max": r_["bw_max"], "conc_extra": r_["conc_extra"],
                       "rech_wells": r_["rech"], "net_draw": r_["bw_tot"] - rech - r_["rech"], "draft_to_open_ground": r_["bw_tot"] / rech if rech > 0 else None,
                       "draft_to_recharge": r_["bw_tot"] / (rech + r_["rech"]) if (rech + r_["rech"]) > 0 else None,
                       "n_peak": int(np.ceil(pk / per_bw - 1e-9)) if per_bw > 0 else None, "n_avg": int(np.ceil(av / per_bw - 1e-9)) if per_bw > 0 else None,
                       "pond_m2": r_["conc_extra"] / ne_m, "pond_pct": 100.0 * r_["conc_extra"] / ne_m / lease_m2 if lease_m2 > 0 else None})
    pond = {"conc_extra_m3y": cen["conc_extra"], "net_evap_mm_y": lp["net_evap_mm_y"], "area_m2": cen["conc_extra"] / ne_m if cen["conc_extra"] > 0 else 0.0,
            "lease_m2": lease_m2, "pct_of_lease": 100.0 * cen["conc_extra"] / ne_m / lease_m2 if lease_m2 > 0 and cen["conc_extra"] > 0 else 0.0, "per_borewell_m3d": per_bw}
    _, _, mon1 = go(hq_all=True)

    def tank0(mo_):
        return float(np.mean(mo_["dec1"])) if mo_.get("dec1") else tank_tot
    spell_by = {"one": _spell_check(st, caps, par, lp, plants, tank0(mon1), True)}
    spell_by["one"]["roof_tank_full_m3"] = tank_tot
    spell_by["one"]["roof_tank_dec1_p10_m3"] = float(np.percentile(mon1["dec1"], 10)) if mon1.get("dec1") else tank_tot
    spell_check = spell_by["one"]
    flush_y = people * par["flush_lpcd"] / 1000.0 * 365.25

    def gmet(hq):
        r_, _, _ = go(hq_all=hq)
        put = rech + r_["rech"]
        pk = r_["bw_max_d"]
        return {"hq_all": hq, "pumped": r_["bw_tot"], "pumped_p90": r_["bw_p90"], "pumped_max": r_["bw_max"], "pumped_max_year": r_["ext_max_year"], "peak_day": pk,
                "n_bw_peak": int(np.ceil(pk / per_bw - 1e-9)) if per_bw > 0 else None, "feed_max": r_["feed_max_d"], "pure": r_["pure"], "conc_made": r_["conc"],
                "conc_flush": r_["cc_f"], "conc_irr": r_["cc_i"], "conc_extra": r_["conc_extra"], "pond_m2": r_["conc_extra"] / ne_m,
                "pond_pct": 100.0 * r_["conc_extra"] / ne_m / lease_m2 if lease_m2 > 0 else None, "put_back": put, "net_draw": r_["bw_tot"] - put,
                "ratio": r_["bw_tot"] / put if put > 0 else None, "flush": flush_y, "irr": r_["irr"], "irr_conc": r_["cc_i"], "irr_fresh": r_["irr"] - r_["cc_i"],
                "rain": r_["from_rain"] + r_["c_rain"], "pure_ww": r_["from_pure"], "tert_used": r_["c_tert"], "bw_delivered": r_["from_bw"] + r_["c_bw"],
                "spill": r_["spill"], "years_with_spill": r_["years_with_spill"], "tert_over": r_["tert_over"], "out_tot": r_["out_tot"], "out_max": r_["out_max"]}

    # v1.17.8: what the chamber rules do (same lease, three ways of running the flat-building chambers)
    chamber_cmp = []
    for lab, nzov, tu in (("Chamber B usable all year: no storm-season rule, no top-up", {"rt_free_pct": 0.0}, False),
                          ("Storm-season rule on chamber B, no top-up", {}, False),
                          ("Storm-season rule on chamber B, with pure-water top-up", {}, True)):
        N2 = {**NZ, **nzov}
        caps2 = caps_by_month(par["policy"], st, need_curve(N2), res)          # the storm credit of chamber B also lowers the free space the reservoir must keep
        A_, mo_c, fl_, bw_, fd_ = run_loop(site, persons, roof_tanks(N2, par), W, caps2, par, res, res_area, evap, {**lp, "pure_topup": tu})
        r_ = _lsumm(A_, fl_, site, bw_, fd_)
        sc_ = _spell_check(st, caps2, par, lp, plants, float(np.mean(mo_c["dec1"])) if mo_c.get("dec1") else tank_tot, bool(lp["hq_all"]))["rows"]
        chamber_cmp.append({"label": lab, "storm_free_m3": float(sum(x["free"] for x in E.roof_chambers(N2))), "pumped": r_["bw_tot"], "pumped_p90": r_["bw_p90"], "pumped_max": r_["bw_max"],
                            "years_with_spill": r_["years_with_spill"], "reservoir_dec_m3": float(caps2[11]), "net_draw": r_["bw_tot"] - rech - r_["rech"], "topup_pure": r_["topup"], "tank_dec1": float(np.mean(mo_c["dec1"])) if mo_c.get("dec1") else tank_tot,
                            "spell130_total": sc_[3]["pumped_total_m3"], "spell178_total": sc_[5]["pumped_total_m3"], "peak_day": r_["bw_max_d"]})
    # v1.17.7: demand and supply by household size (tanks, plant and borewell capacity as set; only the number of people changes)
    by_p = []
    irr_mean, irr_max = float(_irr.mean()), float(_irr.max())
    for pp in PERSONS_LIST:
        ppl = pp * par["flats"]
        par_p = {**par, "persons": pp}
        pl_p = {"demand_mean_m3d": ppl * par["lpcd"] / 1000.0 + _fount_d + irr_mean, "demand_max_m3d": ppl * par["lpcd"] / 1000.0 + _fount_d + irr_max}
        row = {"persons": pp, "people": ppl, "domestic_m3d": ppl * par["lpcd"] / 1000.0, "drinking_m3d": ppl * (par["lpcd"] - par["flush_lpcd"]) / 1000.0, "flush_m3d": ppl * par["flush_lpcd"] / 1000.0,
               "wastewater_m3d": ppl * par["lpcd"] * par["recover"] / 1000.0}
        for hq_, kk in ((True, "one"),):
            r_, _, mo_p = go(p=pp, hq_all=hq_)
            sc = _spell_check(st, caps, par_p, lp, pl_p, tank0(mo_p), hq_)["rows"]
            s130, s178 = sc[3], sc[5]
            row[kk] = {"pumped": r_["bw_tot"], "pumped_p90": r_["bw_p90"], "pumped_max": r_["bw_max"], "peak_day": r_["bw_max_d"], "n_bw_peak": int(np.ceil(r_["bw_max_d"] / per_bw - 1e-9)) if per_bw > 0 else None,
                       "pure": r_["pure"], "conc_made": r_["conc"], "conc_extra": r_["conc_extra"], "pond_m2": r_["conc_extra"] / ne_m, "net_draw": r_["bw_tot"] - rech - r_["rech"], "feed_max": r_["feed_max_d"],
                       "tert_over": r_["tert_over"], "years_with_spill": r_["years_with_spill"], "spell130_total": s130["pumped_total_m3"], "spell130_peak_d": s130["pumped_m3d"], "spell130_nbw": s130["borewells_needed"],
                       "spell178_total": s178["pumped_total_m3"], "spell178_peak_d": s178["pumped_m3d"], "spell178_nbw": s178["borewells_needed"]}
        by_p.append(row)
    grades = {"one": gmet(True), "active": "one"}
    tk = tanker_account(mon1["cday"], people, lp, site, par)
    ph = phase_runs(s, NZ, par, lp, persons, tank, W, caps, res, res_area, evap, st, rech, ne_m, per_bw)
    notes = ["Household size (v1.17.7): the table by household size changes only the number of people per flat (2 to 6). The roof tanks (2,592 m3), the treated-water tank, the membrane plant and the borewells are kept as set, so a smaller household leaves them larger than needed; the 648 m3 tank per flat building is 30 days of drinking-quality water at 5 persons per flat and lasts longer at 2 or 3.",
             "Build-up years (v1.18.0): the lease fills over five years (default 20 % more flats occupied each year). Each year is run through the same 125-year rain record. Early on there are few people, so little water is used, the reservoir and roof tanks stay fuller, and treated wastewater and storm water are more likely to be left over; the tanker waste and the borewell pumping grow with occupancy.",
             "Roof tank chambers (v1.17.8): each flat building has chamber A (pure water, the reserve) and chamber B (swing); the roof of the flat buildings fills A first (it is kept full), then B; the amenity tank fills from the amenity roof. Water for drinking and bathing is drawn from B first, then the amenity tank, then the reservoir, and chamber A last (it is the reserve). In the storm season (default September to November) chamber B is kept for storms: it is used first and is not topped up with pure water, so it is low when the heavy storms come; the space is the storm credit of the Net zero view. In the daily run it can still catch rain in the season, so the credit is not always whole: the heavy-rain-day table shows how much of the space is really free (about 63 % of all tank space on days of 64.5 mm or more, in the default case). The pure-water top-up fills the chambers outside the season and so raises the number of years in which water leaves the lease. With the pure-water top-up switch on, treated wastewater that would otherwise have no use (treated tank full) is passed through the membranes into A and then B. The dry-spell check starts with the roof tanks at their average content on 1 December from the daily run, not full. Overhead tanks, the flush chamber (it does not change the water balance, only shows its days of storage), the amenity building's own demand and first-flush loss are not modelled.",
             "Closed loop: wastewater collected in the flats (80 % of use) goes through biological treatment with ultrafiltration (membrane bioreactor), then reverse osmosis and UV. 72 % of the domestic use is taken as the flow reaching the membrane plant; the remaining 28 % is use losses, sludge and treatment losses.",
             "Reverse osmosis recovery is an assumption (75 %); the 25 % concentrate has no use on the lease (v1.18.0) and, with the sludge, leaves every day by tanker. Placeholders: tanker size, cost per trip and sludge per person. Disposal (information, may change): no dumping on land, drains or water bodies; reuse on site first (CPCB); reject from fresh or borewell water under about 2,100 mg/L TDS goes by tanker to a BWSSB terminal sewage treatment plant; high-TDS or industrial reject goes to a CETP or ZLD facility in KSPCB-authorised tankers; keep it in a separate tank labelled \"RO Reject Water - Non-Potable\".",
             "Priority each day (one grade, v1.18.0): every use takes pure water. Rain first (roof tank chambers, then reservoir), then pure water from the wastewater, then borewell water through reverse osmosis (when that switch is on), then outside supply.",
             "Borewell pumping capacity is a placeholder; there is no test pumping yet. The draft check compares the borewell water with the water the lease puts back: an assumed share (10 %) of rain on the open ground that soaks in, plus the water the reservoir sends down the recharge wells (v1.17.2; before this the recharge-well water was left out). The open-ground share is not measured.",
             "Not yet linked to the other tabs (v1.17.2): the Net Zero 'water used from the reservoir' figure is typed in by hand; the Closed Loop run gives the number to use. Build-up (v1.18.0): the table by year changes only the people and the planting; roofs, roads, reservoir and roof tanks stay at full build, which is the safe side for storms. The MODFLOW run (M7) still assumes full demand from year 1.",
             "Singapore's NEWater is mostly used for industry and cooling and added to reservoirs in small, dry-season amounts before conventional treatment; direct supply of pure water for drinking in a housing project has no settled approval route in India. The option is shown separately so its value is visible.",
             "Pure water from reverse osmosis has almost no minerals: remineralise (calcium, magnesium, alkalinity) and hold it in a tank with continuous monitoring before it enters the supply.",
             "High-quality standard (v1.16.0, default): every litre used on the lease (flats, flushing, fountain, irrigation) must be high quality. Each day: rain (roof tank, reservoir; assumed treated by ultrafiltration and UV to the same standard, no loss), then pure water from the wastewater membranes, then borewell water passed through reverse osmosis, then outside supply. Nothing is given a lower-grade use, so all reverse osmosis concentrate (25 % of the membrane feed, from wastewater and from borewell water) has no use and must be kept on the lease (evaporation pond or other outlet) for net zero.",
             "Borewell water: 3 borewells of about 1 L/s (3.6 m3/h) each, pumped 12 h/d, are a temporary placeholder taken from regional deep-borewell reports for Malur and Kolar (isolated deep fractures at 380 to 487 m yield 1 L/s or less; most ordinary bores 0.5 to 20 m3/h at 100 to 300 m). The block is over-exploited (stage about 179 to 180 %, water table below 80 m) and deep (Aquifer II) water often has fluoride and nitrate above the limits, so borewell water is passed through reverse osmosis. Test pumping and a water-quality test of the first borewell replace these figures.",
             "Three-stage plan (v1.17.0): stage 1 pumps all the water from borewells; stage 2 adds the reuse of wastewater; stage 3 adds the reuse of rain. Borewell capacity is not limited in these three runs, so they show what the borewells would have to supply. Borewells needed = peak pumping day divided by what one borewell gives in a day (yield x pumping hours), rounded up. Pond area = concentrate divided by the net evaporation of the pond; the net evaporation is a placeholder until measured on site.",
             "All numbers come from the 125-year IMD daily record and planner assumptions; none is calibrated on site.",
             E.ROOF_LOSS_NOTE]
    emn = empty_months_note(caps, st, res, par["policy"])
    if emn:
        notes.insert(0, emn)
    return {"central": cen, "empty_months_note": emn, "roof_loss_mm": ROOF_LOSS_MM, "scenarios": scen, "sensitivity": sens, "levers": levers, "annual": ann, "monthly": mm, "plants": plants, "groundwater": gw, "pond": pond, "stages": stages, "spell_check": spell_check, "spell_by_grade": spell_by, "grades": grades, "by_persons": by_p, "chamber_cmp": chamber_cmp, "loop_inputs": lp, "tanker": tk, "phases": ph, "notes": notes, "roof_tank": roof_tank_info(NZ, par),
            "inputs": {**par, "reservoir_m3": res, "tank_total_m3": tank_tot}, "years_counted": cen["years_counted"]}
