"""Sindhuvana Engine Lab: drives copies of NBL-WaterPlan (closed_loop, rain_outlook, metrics) and NBL-AquaTwin
(m7e storm, m7f drought) on the Sindhuvana inputs of desk study v5.0. Runs in the browser (Pyodide) or in CPython.
Every input not set by the user is the desk-study value; borewell yields and runoff coefficients are PROVISIONAL."""
import json
import numpy as np
import pandas as pd
from aquatwin import m7e_storm as E, m7f_drought as F
from nblwaterplan.engine import closed_loop as CL, rain_outlook as RO
from nblwaterplan.analysis import metrics as MT

WELLS = [  # recharge-well set (PROVISIONAL, Darcy intakes), as in the desk study
    {"id": "S1", "tier": "shallow", "intake_m3d": 14.3728, "structure": "shaft"},
    {"id": "S2", "tier": "shallow", "intake_m3d": 14.3728, "structure": "shaft"},
    {"id": "M1", "tier": "moderate", "intake_m3d": 18.6611, "structure": "borewell"},
    {"id": "M2", "tier": "moderate", "intake_m3d": 18.6611, "structure": "borewell"},
    {"id": "D1", "tier": "deep", "intake_m3d": 30.9752, "structure": "borewell"}]
W_M3D = sum(w["intake_m3d"] for w in WELLS)
HARD = 36422.0 - 8250.0 - 12000.0
FLATS = 468
S = None; G = None; NZ = None; ST = None; CURVE = None; SITES = {}; IDX = None; YRS = None; ANN = None


def setup(csv_path, curve_path=None):
    """Load the daily rain series and fit the storms once. need_curve (storage to keep free against daily rain) is the slowest
    AquaTwin step; it depends only on the site layout, so the website loads it precomputed by the same function (curve_path)."""
    global S, G, NZ, ST, CURVE, IDX, YRS, ANN
    S = pd.read_csv(csv_path, parse_dates=["date"]).set_index("date")["rain"].astype(float).fillna(0.0)
    IDX = S.index; YRS = IDX.year.values; ANN = S.groupby(YRS).sum()
    G = E.fit_gev_lmom(S.groupby(S.index.year).max().values)["gev"]
    NZ = {"lease_m2": 42506.0, "roof_m2": 8250.0, "roof_c": 0.95, "road_w_m": 9.0, "road_len_m": HARD / 9.0, "paved_c": 0.9,
          "open_cn": 78.0, "capture_frac": 1.0, "tc_min": 40.0, "peak_frac": 0.4, "evap_mm_d": 0.0, "dur_vol_h": 24.0, "dur_peak_h": 6.0,
          "reservoir_m3": 8000.0, "reservoir_depth_m": 3.0, "demand_m3d": 0.0, "design_mm": round(float(E.gev_level(100, G))),
          "rt_nb": 0.0, "rt_a_m3": 0.0, "rt_b_m3": 0.0, "rt_f_m3": 0.0, "rt_flats_roof_m2": 7650.0, "rt_amen_m3": 0.0, "rt_amen_on": 0.0,
          "rt_free_pct": 100.0, "rt_storm_from": 9.0, "rt_storm_to": 11.0, "rt_topup": 1.0, "wells": WELLS}
    ST = F.month_stats(S)
    if curve_path:
        with open(curve_path) as f:
            cv = json.load(f)
        CURVE = (list(cv["mm"]), list(cv["m3"]))
    else:
        CURVE = F.need_curve(NZ)
    return json.dumps({"years": [int(YRS[0]), int(YRS[-1])], "days": int(len(S)), "p100": round(float(E.gev_level(100, G)), 1)})


def _site(planted):
    key = round(planted)
    if key not in SITES:
        par = {**F.PAR_DEFAULT, "flats": float(FLATS), "persons": 4.0, "lpcd": 135.0, "recover": 0.85, "planted_m2": float(planted),
               "fountain_m2": 0.0, "fountain_mm_d": 0.0, "wells_m3d": W_M3D, "policy": "strict"}
        SITES[key] = F.Site(S, NZ, par)
    return SITES[key]


def _limit(site, reservoir):
    caps = F.caps_by_month("strict", ST, CURVE, reservoir)
    capd = np.array([caps[m] for m in site.mo_ext]); n = site.n
    lim = capd[:n].copy()
    for k in range(1, 46):
        lim = np.minimum(lim, capd[k:k + n] + k * W_M3D)
    return lim, caps


def run_waterplan(cfg_json):
    c = json.loads(cfg_json)
    case = c.get("case", "B"); persons = float(c.get("persons", 4)); lpcd = float(c.get("lpcd", 135))
    nw = int(c.get("wells", 3)); lps = float(c.get("yield_lps", 1.5)); hours = float(c.get("hours", 12))
    res = max(float(c.get("reservoir", 8000)), 1.0); ro = float(c.get("ro", 0.75)); planted = float(c.get("planted", 12000))
    site = _site(planted); n = site.n
    roof = np.array(site.roof); other = np.array(site.road) + np.array(site.green); irr = np.array(site.irr); mon = np.array(site.mo)
    people = FLATS * persons
    dom = np.full(n, people * lpcd / 1000.0); comm = np.full(n, 5.0)
    demand = dom + comm + irr; ww = (dom + comm) * 0.85
    bw_cap = nw * lps * 3.6 * hours
    out = {"case": case, "people": int(people), "demand_kld": round(float(demand.mean()), 1), "bw_cap_m3d": round(bw_cap, 1)}
    if case == "A":
        fresh = people * (lpcd - 45.0) / 1000.0 + 5.0; nonpot = people * 45.0 / 1000.0 + irr
        stp = ww * 0.95
        bw = np.minimum(np.full(n, fresh), bw_cap * ro); unmet = fresh - bw
        reuse = np.minimum(stp, nonpot); short = nonpot - reuse
        un = unmet + short
        d = {"rain_used": np.zeros(n), "reuse_used": reuse, "borewell_used": bw, "unmet": un, "concentrate": bw / ro - bw,
             "pumped": bw / ro, "recharge": roof, "spill": np.zeros(n)}
        storage = None
    else:
        lim, caps = _limit(site, res)
        chambers = ()
        if case == "C":
            nz = dict(NZ, rt_nb=4, rt_a_m3=500.0, rt_b_m3=500.0)
            chambers = tuple(CL.Chamber(k["kind"], k["cap"], k["share"], k["chain"], tuple(k["cf"]) if k["cf"] else None) for k in E.roof_chambers(nz))
        inp = CL.LoopInputs(month=mon, roof_runoff=roof, other_runoff=other, demand=demand, wastewater=ww, level_limit=lim)
        par = CL.LoopParams(chambers=chambers, reservoir_m3=res, reservoir_depth_m=3.0, evap_mm_per_day=0.0, recharge_wells_m3_per_day=W_M3D,
                            treated_tank_m3=2000.0, ro_recovery=ro, borewell_m3_per_day=bw_cap)
        r = CL.simulate(inp, par)
        d = {k: np.asarray(r.daily[k]) for k in ("rain_used", "reuse_used", "borewell_used", "unmet", "concentrate", "pumped", "recharge", "spill")}
        storage = np.asarray(r.daily["reservoir_storage"])
    un = pd.Series(d["unmet"], index=IDX)
    out.update(reliability=round(MT.reliability(un), 4), resilience=round(MT.resilience(un), 3), vulnerability=round(MT.vulnerability(un), 1),
               mean={k: round(float(np.mean(v)), 1) for k, v in d.items()})
    byy = un.groupby(YRS).sum()
    out["unmet_year"] = [round(float(v), 0) for v in byy.values]
    out["unmet_p90"] = round(float(byy.quantile(0.9)), 0); out["unmet_max"] = round(float(byy.max()), 0)
    out["worst_year"] = int(byy.idxmax()) if byy.max() > 0 else None
    out["rain_year"] = [round(float(v), 0) for v in ANN.values]
    if storage is not None:
        sub = (IDX >= "1981-01-01") & (IDX < "1985-01-01")
        out["storage_8184"] = [round(float(v), 0) for v in storage[sub][::3]]
    return json.dumps(out)


def run_storm(cfg_json):
    c = json.loads(cfg_json)
    T = float(c.get("T", 100)); amc = c.get("amc", "III"); dur = float(c.get("dur", 24)); res = float(c.get("reservoir", 8000))
    mm = float(E.gev_level(T, G))
    P = E._nz_P(NZ, mm, dur, amc, res)
    pond = E.pond_needed(P)
    caps = F.caps_by_month("strict", ST, CURVE, res)
    levels = {str(t): round(float(E.gev_level(t, G)), 1) for t in (2, 5, 10, 25, 50, 100, 200)}
    cal = [{"month": r["month"], "mean_mm": round(r["mean_mm"], 1), "max_day_mm": round(r["max_day_mm"], 1), "max_day_year": int(r["max_day_year"]),
            "keep_free": round(res - caps[k], 0)} for k, r in enumerate(ST["rows"])]
    return json.dumps({"T": T, "mm": round(mm, 1), "pond_m3": round(float(pond), 0) if pond is not None else None, "levels": levels, "calendar": cal,
                       "point_mm": round(mm * 1.2, 1)})


def run_outlook(cfg_json):
    """Next-decade rain futures (WaterPlan rain_outlook): dry (p10), expected (p50) and wet (p90) decades."""
    h = RO.load_history(S)
    pc = RO.percentiles(h, 10)
    out = {"percentiles": {k: round(float(v), 0) for k, v in pc.items()}, "futures": {}}
    for lab, q in (("dry", "p10"), ("expected", "p50"), ("wet", "p90")):
        ser, info = RO.outlook(h, 2027, 10, pc[q])
        out["futures"][lab] = {"mean": round(float(info["mean_mm_per_year"]), 0), "annual": [round(float(v), 0) for v in info["annual_mm"]]}
    return json.dumps(out)
