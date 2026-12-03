# -*- coding: utf-8 -*-
"""
m7e_storm.py - M7e Storm response planner (NBL-AquaTwin v1.10)
==============================================================
Question answered: "A heavy storm is forecast (IMD class or a depth in mm). How much water reaches the
storage pond, when, how should the pond and the recharge wells be operated, how big must the pond be,
how much must be emptied before the storm, and what then happens to the water that goes underground?"

This module is plain Python (no MODFLOW) and runs in a fraction of a second, so the Studio can recalculate
while the hydrogeologist changes a number.  It does NOT replace M7d: M7d says what the ground does with
injected water over years; M7e says how much water arrives, how the pond buffers it and how fast the wells can take it.
The two are joined only by reading the saved M7d central-case results (held in dry rock, delay, retained, near-site).

Steps (every number is an assumption from the register storm_assumptions_vN.yaml unless it is a site fact):
  1. Storm      depth (mm) over a duration (h); triangular intensity, peak at a chosen share of the duration.
  2. Runoff     roof: coefficient x rain.  Hard surfaces: coefficient x (rain - 1 mm).  Open ground: SCS curve number
                (initial abstraction 0.2 S, antecedent wetness I/II/III).  Non-roof runoff is delayed by one linear reservoir
                (lag = 0.6 x time of concentration) and only a share (capture) is led to the pond.
  3. Pond       volume balance every 5 minutes: + inflow - evaporation - use (demand) - well intake - spill.
  4. Wells      each well takes water at its intake limit (m3/d, from K x contact area x gradient as in M7d, or typed in).
                Wells open at pond levels set by the operating rule (shallow first / deep first / all together / custom).
  5. After      sizing (pond volume for <= 1 % spill), empty space needed before the storm, lead time to get it,
                and what happens underground (M7d central results).
Not included on purpose: water quality, clogging of the wells, first-flush diversion, pond seepage (pond assumed lined),
hourly rain records (none exist), a full catchment layout (needs the site plan).
"""
import math
import re

import numpy as np
import pandas as pd

from . import common as C

SUGG = "suggested, not yours yet"
PLACEHOLDER = "placeholder - replace when site plan is ready"
TIERS = ["shallow", "moderate", "deep"]
TIER_NAME = {"shallow": "Shallow", "moderate": "Moderate", "deep": "Deep"}
TIER_CB = {"shallow": "CB1", "moderate": "CB2", "deep": "CB3"}          # which M7d tier each well class stands for (deep may be CB4)
TIER_DEPTH = {"CB1": "0-20 m", "CB2": "20-60 m", "CB3": "60-175 m", "CB4": "175-250 m"}

# IMD 24-hour rainfall classes (mm) and the site's own return levels (design note 29 Oct 2026, IMD 0.25 deg grid 1901-2025)
IMD_CLASSES = [
    {"id": "heavy", "label": "Heavy (64.5-115.5 mm)", "mm": 90.0},
    {"id": "site100", "label": "Site 100-year, 1 day (GEV)", "mm": 135.0},
    {"id": "record", "label": "Site record 1 day (11 Sep 1981)", "mm": 149.0},
    {"id": "veryheavy", "label": "Very heavy (115.6-204.4 mm)", "mm": 160.0},
    {"id": "extreme", "label": "Extremely heavy (above 204.4 mm)", "mm": 250.0},
]

SRKEYS = ["sr_store_radius_m", "sr_paved_frac", "sr_paved_c", "sr_open_cn", "sr_capture_frac", "sr_tc_min", "sr_peak_frac",
          "sr_pond_m3", "sr_pond_depth_m", "sr_evap_mm_d", "sr_demand_m3d", "sr_roof_m2", "sr_road_w_m", "sr_road_len_m", "sr_roof_c",
          "sr_shaft_d_m", "sr_shaft_depth_m", "sr_bore_d_m", "sr_inj_head_m"]

EVENT_DEFAULTS = {"source": "storm", "volume_m3": 1000.0, "buffer_mode": "ample", "rain_mm": 100.0, "duration_h": 6.0, "amc": "II", "pond_start_frac": 0.0, "policy": "shallow_first",
                  "demand_on": False, "demand_start_h": None, "horizon_days": 60.0,
                  "open_at": None, "order": None, "deep_cb": "CB3", "moderate_cb": "CB2"}
POLICIES = {
    "all":           {"label": "All wells together", "open_at": {"shallow": 0.0, "moderate": 0.0, "deep": 0.0}, "order": ["shallow", "moderate", "deep"],
                      "text": "Every well takes water at its limit from the first litre. The buffer empties fastest."},
    "shallow_first": {"label": "Shallow first, deeper wells open as the buffer fills", "open_at": {"shallow": 0.0, "moderate": 0.4, "deep": 0.7}, "order": ["shallow", "moderate", "deep"],
                      "text": "Shallow wells always work; moderate wells open when the buffer is 40 % full; the deep well opens at 70 %. Keeps the deep well for the largest storms. Slower: wells close again as the buffer empties."},
    "deep_first":    {"label": "Deep first, shallower wells open as the buffer fills", "open_at": {"deep": 0.0, "moderate": 0.4, "shallow": 0.7}, "order": ["deep", "moderate", "shallow"],
                      "text": "The deep well works first (water arrives at the water table soon, little dry-rock delay); moderate at 40 %, shallow at 70 %."},
    "moderate_first": {"label": "Moderate first, others as the buffer fills", "open_at": {"moderate": 0.0, "shallow": 0.4, "deep": 0.7}, "order": ["moderate", "shallow", "deep"],
                       "text": "Moderate wells (usually the highest intake) work first; shallow at 40 %, deep at 70 %."},
    "custom":        {"label": "Custom opening levels", "open_at": {"shallow": 0.0, "moderate": 0.4, "deep": 0.7}, "order": ["shallow", "moderate", "deep"],
                      "text": "You set the buffer level (share of full) at which each well class opens."},
}


# --------------------------------------------------------------------------------------
# Register (separate file, same pattern as the cloudburst register: read-only, new version per edit)
# --------------------------------------------------------------------------------------
def initial_sr_register():
    def e(i, key, par, lo, ce, hi, unit, dist, basis, test, infl, placeholder=False):
        return {"id": f"SR{i:02d}", "key": key, "type": "placeholder" if placeholder else "assumption", "parameter": par,
                "low": lo, "central": ce, "high": hi, "unit": unit, "distribution": dist, "basis": basis,
                "source": "storm response planner, 31 Oct 2026", "modules": "M7e",
                "status": PLACEHOLDER if placeholder else SUGG, "field_measurement_to_test": test,
                "spatial_applicability": "whole lease; pond and wells at the planned positions", "expected_influence": infl}
    ent = [
        e(1, "sr_paved_frac", "share of the lease that is paved or hard-standing (the 40 ft tar road), roofs excluded", 0.056, 0.084, 0.112, "-", "triangular",
          "derived from the hydrogeologist's land cover (2 Nov 2026): one 40 ft (12.19 m) tar road; length 200 / 300 / 400 m is a PLACEHOLDER; lease 43,476 m2. Since v1.13.1 the storm views compute it from road width x road length (SR13 x SR14) unless you type a value here",
          "site plan (road length, any other hard-standing)", "runoff volume and peak", True),
        e(2, "sr_paved_c", "runoff coefficient of the tar road (applied to the rain after the first 1 mm of wetting)", 0.85, 0.90, 0.95, "-", "triangular",
          "standard tables give 0.70-0.95 for asphalt; the NRCS curve number for paved streets is 98, which sheds 0.94-0.95 of a 100-150 mm storm; 0.90 allows for cracks, gravel shoulders and ponding",
          "site plan, surface survey, a gauged storm on the road", "runoff volume"),
        e(3, "sr_open_cn", "SCS curve number of open ground at average wetness (AMC II)", 70.0, 78.0, 86.0, "-", "triangular",
          "assumption for red weathered soil with scrub / sparse grass / permaculture beds (hydrologic soil group C); not measured",
          "infiltration test (double ring), soil survey, rainfall-runoff record from a gauged storm", "runoff from open ground (the largest area)"),
        e(4, "sr_capture_frac", "share of non-roof runoff that can be led to the pond by gravity", 0.60, 1.00, 1.00, "-", "triangular",
          "net zero plan (D-038, 2 Nov 2026): all land runoff is led to the reservoir; lower values only test a partial drain layout. Confirm with the site plan and contour layout (only land that drains toward the reservoir can be captured)",
          "site plan with contours, drain layout", "water that reaches the pond", True),
        e(5, "sr_tc_min", "time of concentration of the catchment (rain on the farthest point to the pond)", 15.0, 40.0, 90.0, "min", "triangular",
          "assumption for a 4 ha gently sloping lease; replace with the drain layout", "drain layout, a gauged storm", "peak inflow, not the volume"),
        e(6, "sr_peak_frac", "position of the rain peak inside the storm (share of the duration)", 0.20, 0.40, 0.60, "-", "triangular",
          "assumption: triangular storm, peak about 40 % in; real cloudbursts are often front loaded; no hourly record exists", "local rain gauge with logger", "peak inflow"),
        e(7, "sr_pond_m3", "storage pond volume (usable, up to the spillway)", 2000.0, 5000.0, 6400.0, "m3", "triangular",
          "net zero plan default reservoir (D-044, hydrogeologist 3 Nov 2026): 5,000 m3 holds the 135 mm GEV 100-year day on wet ground even when it falls as a 1 h burst (about 4,900 m3; 4,776 m3 for a 24 h storm); PLACEHOLDER until the reservoir design is ready; the planner also shows the volume that is needed", "pond design", "spill during the storm", True),
        e(8, "sr_pond_depth_m", "mean depth of the pond when full (sets surface area for evaporation)", 2.0, 3.0, 4.0, "m", "triangular",
          "PLACEHOLDER until the pond design is ready; pond assumed lined (no seepage)", "pond design", "evaporation loss (small)", True),
        e(9, "sr_evap_mm_d", "open-water evaporation", 3.0, 4.5, 6.0, "mm/d", "triangular",
          "assumption for the Kolar plateau (pan evaporation about 4-6 mm/d in dry months, less in the monsoon)", "pan or nearby IMD station", "slow loss from the pond"),
        e(11, "sr_store_radius_m", "radius of the rock around each recharge well that is counted as its storage zone", 25.0, 50.0, 100.0, "m", "triangular",
          "assumption: how far injected water is expected to spread before it is no longer 'near the well'; M7d checks 200 m; not measured",
          "injection test with observation wells, water-level monitoring around the well", "the pore space that can hold the water near the well"),
        e(10, "sr_demand_m3d", "water use that can be taken from the pond (drinking-quality use after treatment)", 50.8, 63.5, 76.1, "m3/d", "triangular",
          "141 flats x 4 / 5 / 6 persons x 90 L per person per day (135 L/d less 45 L/d flushing); flushing, irrigation and the fountain come from treated wastewater, as in the risk calendar and drought view (2 Nov 2026); "
          "replaces the earlier 43 m3/d for 96 residents", "meter readings", "water that is used instead of recharged"),
        e(12, "sr_roof_m2", "roof area of all buildings", 13620.0, 13620.0, 13620.0, "m2", "fixed",
          "stated by the hydrogeologist, 2 Nov 2026 (13,620 m2 of buildings, roof top)", "site plan (roof areas by building)", "roof runoff, the largest clean source"),
        e(13, "sr_road_w_m", "width of the main tar road", 12.19, 12.19, 12.19, "m", "fixed",
          "stated by the hydrogeologist, 2 Nov 2026 (40 ft)", "site plan", "hard-surface runoff"),
        e(14, "sr_road_len_m", "length of the main tar road", 200.0, 300.0, 400.0, "m", "triangular",
          "PLACEHOLDER: length not yet given; lease is about 320 m long", "site plan", "hard-surface runoff", True),
        e(15, "sr_roof_c", "runoff coefficient of the roofs (applied to the rain)", 0.90, 0.95, 0.98, "-", "triangular",
          "hard roofs (sheet, tile, concrete): standard tables give 0.75-0.95 and the NRCS curve number for roofs is 98, which sheds 0.94-0.95 of a 100-150 mm storm; the lower end is for rough or flat roofs and the first flush",
          "roof metering during a storm, roof material survey", "roof runoff, the largest clean source"),
    ]
    ent += [
        e(16, "sr_shaft_d_m", "diameter of the shallow recharge structure (shaft or pit)", 0.6, 1.0, 1.5, "m", "triangular",
          "typical recharge shaft or pit (CGWB artificial-recharge practice); v1.15.0: the contact area of each well now comes from its geometry instead of one 40 m2 for all tiers",
          "structure design", "contact area and intake of the shallow wells", True),
        e(17, "sr_shaft_depth_m", "depth of the shallow recharge structure (open to the saprolite)", 3.0, 15.0, 20.0, "m", "triangular",
          "a pit is about 2-3 m deep, a recharge shaft up to the base of the saprolite (20 m); open length cannot exceed the 0-20 m tier",
          "structure design, trial pit log", "contact area and intake of the shallow wells", True),
        e(18, "sr_bore_d_m", "diameter of the recharge borewells (moderate and deep tiers)", 0.15, 0.165, 0.20, "m", "triangular",
          "6.5 inch (0.165 m) drilled borewell; cased through the tiers above, open (uncased) over the whole thickness of its own tier",
          "drilling log, casing record", "contact area and intake of the borewells", True),
        e(19, "sr_inj_head_m", "head built up in a recharge borewell above the surrounding water level (used only with the injection-well rule)", 3.0, 10.0, 30.0, "m", "triangular",
          "assumption; gravity feed from the reservoir; the injection-well rule (Thiem) assumes the open section is below the water table",
          "injection test with a pressure logger", "intake of the borewells with the injection-well rule"),
    ]
    for x in ent:
        if x["key"] in ("sr_roof_m2", "sr_road_w_m"):
            x["status"] = "stated by the hydrogeologist, 2 Nov 2026"
    return {"site": None, "version": 1, "created": C.now(),
            "status": "storm response register v1 - suggested values (31 Oct 2026); land cover from the hydrogeologist added 2 Nov 2026; capture, pond and use aligned with the net zero plan and the 141 flats on 3 Nov 2026 (v1.13.1); nothing here is tested on site",
            "approval": "suggested by Claude; to be reviewed and approved by the hydrogeologist", "entries": ent}


def sr_values(entries, which="central"):
    return {e["key"]: float(e[which]) for e in entries if e.get("key") in SRKEYS}


# --------------------------------------------------------------------------------------
# Inputs derived from the other registers
# --------------------------------------------------------------------------------------
# v1.15.0: the contact area of each recharge well comes from its geometry and tier (it was one 40 m2 for every tier)
TIER_RANGE = {"CB1": (0.0, 20.0), "CB2": (20.0, 60.0), "CB3": (60.0, 175.0), "CB4": (175.0, 250.0)}
WELL_DESIGN_DEFAULT = {"shallow_type": "shaft", "sr_shaft_d_m": 1.0, "sr_shaft_depth_m": 15.0, "sr_bore_d_m": 0.165,
                       "bore_method": "darcy", "sr_inj_head_m": 10.0, "sr_store_radius_m": 50.0}
STRUCT_NAME = {"shaft": "recharge shaft", "pit": "recharge pit", "borewell": "recharge borewell"}


def well_design(*sources):
    """Merge well-design settings (later sources win); unknown keys are ignored."""
    d = dict(WELL_DESIGN_DEFAULT)
    for src in sources:
        for k, v in (src or {}).items():
            if k in d and v not in (None, ""):
                d[k] = v if k in ("shallow_type", "bore_method") else float(v)
    if d["shallow_type"] not in ("shaft", "pit"):
        d["shallow_type"] = "shaft"
    if d["bore_method"] not in ("darcy", "injection"):
        d["bore_method"] = "darcy"
    return d


def well_geometry(cb, design):
    """Structure, diameter, open length inside the tier and contact area (wall + floor) of one recharge well of tier cb."""
    top, bot = TIER_RANGE[cb]
    if cb == "CB1":
        dd = float(design["sr_shaft_d_m"])
        L = min(max(float(design["sr_shaft_depth_m"]), 0.1), bot - top)
        typ = design["shallow_type"]
        floor = math.pi * dd * dd / 4.0
    else:
        dd = float(design["sr_bore_d_m"])
        L = bot - top                                                 # cased above its tier, open over the whole tier
        typ = "borewell"
        floor = 0.0                                                   # negligible for a borewell
    return {"structure": typ, "d_m": dd, "open_m": L, "open_from_m": top, "open_to_m": top + L, "area_m2": math.pi * dd * L + floor}


def well_intake(K, geom, design, grad):
    """Intake (m3/d) of one well. Pits, shafts and (by default) borewells: Darcy, K x contact area x gradient (the cloudburst-model rule).
    Borewells with bore_method = 'injection': steady injection well (Thiem), 2 pi K L dh / ln(R / r)."""
    if geom["structure"] == "borewell" and design.get("bore_method") == "injection":
        r = max(geom["d_m"] / 2.0, 0.01)
        R = max(float(design.get("sr_store_radius_m", 50.0)), 2.0 * r)
        return 2.0 * math.pi * K * geom["open_m"] * float(design["sr_inj_head_m"]) / math.log(R / r), "injection well (Thiem)"
    return K * geom["area_m2"] * grad, "Darcy (K x area x gradient)"


def default_wells(main_reg, cb_reg, counts=None, deep_cb="CB3", moderate_cb="CB2", design=None):
    """Default intake of one well of each class (central values). K per tier: CB1 saprolite; CB2 fissured; CB3 geometric mean
    of fissured and fractured (layers 3-4); CB4 fractured. Contact area from the well geometry (v1.15.0).
    main_reg / cb_reg: {key: central value}; design: see well_design()."""
    counts = counts or {"shallow": 2, "moderate": 2, "deep": 1}
    design = well_design(design)
    Ks, Kfi, Kfr = main_reg.get("K_saprolite", 0.1), main_reg.get("K_fissured", 0.3), main_reg.get("K_fractured", 0.1)
    K = {"CB1": Ks, "CB2": Kfi, "CB3": math.sqrt(Kfi * Kfr), "CB4": Kfr}
    grad = cb_reg.get("cb_gradient", 3.0)
    cbmap = {"shallow": "CB1", "moderate": moderate_cb, "deep": deep_cb}
    wells = []
    for t in TIERS:
        for i in range(int(counts.get(t, 0))):
            cb = cbmap[t]
            g = well_geometry(cb, design)
            q, rule = well_intake(K[cb], g, design, grad)
            wells.append({"id": f"{TIER_NAME[t][0]}{i + 1}", "tier": t, "cb": cb, "K": K[cb], "intake_m3d": q, "rule": rule, **g})
    return wells


def rz_well_sets(run_dir, rz_csv, cb_reg, design=None):
    """Intake of the recharge-zone well sets, recomputed with the well geometry (v1.15.0).
    The rock K at each point and tier is read back from the saved M7d central runs (intake limit of 2 wells / (2 x contact area x gradient)
    of the cloudburst register); each point is a well at the tier it was found for (deep trio: all at 60-175 m)."""
    import pandas as _pd
    p = run_dir / "outputs" / "M7d" / "M7d_tier_effects.csv"
    if not p.exists() or not rz_csv.exists():
        return None
    design = well_design(design)
    d = _pd.read_csv(p)
    d = d[d["set"].astype(str) == "CENTRAL"].drop_duplicates(["inj_site", "structure", "scenario"])
    rz = _pd.read_csv(rz_csv)
    tier_of = {r["Site"]: str(r["Tiers_found"]).split(",")[0].strip() for _, r in rz.iterrows()}
    A0, grad = float(cb_reg.get("cb_contact_m2", 40.0)), float(cb_reg.get("cb_gradient", 3.0))
    sets = [("Deep trio (RZ-11, 12, 13)", [("RZ-11", "CB3"), ("RZ-12", "CB3"), ("RZ-13", "CB3")]),
            ("West edge (RZ-13, 7, 8, 3)", [(x, tier_of.get(x, "CB2")) for x in ("RZ-13", "RZ-7", "RZ-8", "RZ-3")]),
            ("West edge + deep trio", [(x, tier_of.get(x, "CB2")) for x in ("RZ-13", "RZ-7", "RZ-8", "RZ-3")] + [("RZ-11", "CB3"), ("RZ-12", "CB3")])]
    out = []
    for lab, pts in sets:
        for rd in ("I-POS", "I-NEU", "I-NEG"):
            tot, ok = 0.0, True
            for site, cb in pts:
                q = d[(d.inj_site == site) & (d.scenario == cb) & (d.structure == "zoned_" + rd)]
                if not len(q):
                    ok = False
                    break
                K = float(q["intake_limit_m3_per_d"].iloc[0]) / (2.0 * A0 * grad)
                tot += well_intake(K, well_geometry(cb, design), design, grad)[0]
            if ok:
                out.append({"label": lab + ", reading " + rd, "m3d": round(tot, 1), "points": [f"{s} {TIER_DEPTH[c]}" for s, c in pts]})
    return out


def evap_area_frac(f):
    """Share of the full water surface at fill f (0-1). Same rule in every view (v1.13.1): water surface = stored volume / full depth,
    so evaporation depends on the water held, not on the buffer size (needed for the 'ample' buffer, which is sized from a very large test buffer)."""
    return min(max(float(f), 0.0), 1.0)


ROOF_LOSS_NOTE = ("Roof wetting: the one-storm sizing (net zero plan, one storm, season of storms) applies the roof coefficient to all the rain, with no wetting loss - "
                  "the safe side for sizing the reservoir. The day-by-day views (risk calendar and drought, closed loop) take the first 1 mm of each rain day off the roof "
                  "and the road before the coefficient - the safe side for supply. Over the 125-year record this gives about 13 % less roof water a year than no wetting loss.")


def _scs_cum(P, cn):
    S = 25400.0 / cn - 254.0
    ia = 0.2 * S
    x = np.maximum(P - ia, 0.0)
    return np.where(P > ia, x * x / (x + S), 0.0), S, ia


def cn_for_amc(cn2, amc):
    cn2 = float(cn2)
    if amc == "I":
        return 4.2 * cn2 / (10.0 - 0.058 * cn2)
    if amc == "III":
        return 23.0 * cn2 / (10.0 + 0.13 * cn2)
    return cn2


# --------------------------------------------------------------------------------------
# The calculation
# --------------------------------------------------------------------------------------
def _policy(ev):
    p = POLICIES.get(ev.get("policy") or "shallow_first", POLICIES["shallow_first"])
    open_at = dict(p["open_at"])
    if ev.get("open_at"):
        open_at.update({k: float(v) for k, v in ev["open_at"].items() if k in TIERS})
    order = list(ev.get("order") or p["order"])
    return open_at, order


def roof_chambers(NZ):
    """Roof tank chambers from the Net Zero inputs (v1.17.8). Flat buildings: rt_nb buildings, each with chamber A (pure water, always held as the reserve)
    and chamber B (swing: pure water in the dry season, roof rain in the monsoon, kept empty in the storm season). Both take the runoff of the flat roofs,
    B first and A when B is full. Amenity building: one tank on its own roof (rt_amen_m3, joined to the supply when rt_amen_on).
    Returns [{kind, cap, share, chain, cf, free}]: cap = usable m3 (all buildings); share = share of the whole roof that drains to it (0 when it is fed by the
    overflow of the chamber before it); cf = share of the capacity usable in each month (12 values; chamber B is cut by rt_free_pct in the storm season rt_storm_from to rt_storm_to);
    free = space kept empty for a storm in the storm season (m3)."""
    roofA = float(NZ.get("roof_m2") or 0.0)
    if roofA <= 0:
        return []
    nb = max(float(NZ.get("rt_nb") or 0.0), 0.0)
    va, vb = max(float(NZ.get("rt_a_m3") or 0.0), 0.0) * nb, max(float(NZ.get("rt_b_m3") or 0.0), 0.0) * nb
    vm = max(float(NZ.get("rt_amen_m3") or 0.0), 0.0)
    on = float(NZ.get("rt_amen_on", 1.0)) > 0.5
    fr = min(max(float(NZ.get("rt_free_pct") or 0.0), 0.0), 100.0) / 100.0
    m1, m2 = int(NZ.get("rt_storm_from") or 9), int(NZ.get("rt_storm_to") or 11)

    def seas(m):
        return (m1 <= m <= m2) if m1 <= m2 else (m >= m1 or m <= m2)
    cfB = [(1.0 - fr) if seas(m) else 1.0 for m in range(1, 13)]
    af = min(max(float(NZ.get("rt_flats_roof_m2") or 0.0), 0.0), roofA)
    aa = roofA - af
    out = []
    if af > 0 and (va + vb) > 0:
        if va > 0:
            out.append({"kind": "A", "cap": va, "share": af / roofA, "chain": False, "cf": None, "free": 0.0})
        if vb > 0:
            out.append({"kind": "B", "cap": vb, "share": (0.0 if va > 0 else af / roofA), "chain": va > 0, "cf": cfB, "free": vb * fr})
    if on and vm > 0 and aa > 0:
        out.append({"kind": "M", "cap": vm, "share": aa / roofA, "chain": False, "cf": None, "free": 0.0})
    return out


def roof_tank_list(NZ):
    """Storm view: [[usable m3 all year, share of the roof, space free at storm start m3]] for the flat roofs and the amenity roof."""
    ch = roof_chambers(NZ)
    out = []
    fl = [c for c in ch if c["kind"] in ("A", "B")]
    if fl:
        out.append([sum(c["cap"] for c in fl), sum(c["share"] for c in fl), sum(c["free"] for c in fl)])
    for c in ch:
        if c["kind"] == "M":
            out.append([c["cap"], c["share"], c["free"]])
    return out


def _roof_tank_absorb(roof_in, tanks):
    """Roof runoff per step after the free space of the roof tanks has filled (each tank takes the runoff of its own roof first). Returns (m3 per step, m3 held in the tanks)."""
    out = np.zeros_like(roof_in)
    held_tot, used = 0.0, 0.0
    for t in tanks:
        free, share = float(t[2]), float(t[1])
        part = roof_in * share
        used += share
        cum = np.cumsum(part)
        held = np.minimum(cum, free)
        out += np.diff(np.concatenate([[0.0], cum - held]))
        held_tot += float(held[-1])
    out += roof_in * max(1.0 - used, 0.0)
    return out, held_tot


def plan(P, dt_min=5.0, detail=True):
    """P = dict with: event (rain_mm, duration_h, amc, pond_start_frac, policy, demand_on, ...), catchment (lease_m2, roof_m2, roof_c,
    paved_frac, paved_c, open_cn, capture_frac, tc_min, peak_frac), pond (pond_m3, depth_m, evap_mm_d), wells [...], demand_m3d."""
    ev = dict(EVENT_DEFAULTS)
    ev.update(P.get("event", {}))
    ca, po, wells = P["catchment"], P["pond"], [dict(w) for w in P["wells"]]
    dem = float(P.get("demand_m3d", 0.0)) if ev.get("demand_on", True) else 0.0
    T, rain = float(ev["duration_h"]), float(ev["rain_mm"])
    hor = float(ev["horizon_days"])
    dtd = dt_min / 1440.0
    n = int(round(hor * 1440.0 / dt_min))
    t_h = (np.arange(n) + 1) * dt_min / 60.0                       # end of each step (h)
    a = min(max(float(ca.get("peak_frac", 0.4)), 0.05), 0.95)
    x = np.clip(t_h / T, 0.0, 1.0)
    cdf = np.where(x <= a, x * x / a, 1.0 - (1.0 - x) ** 2 / (1.0 - a))
    Pc = rain * cdf                                                  # cumulative rain (mm)
    dP = np.diff(np.concatenate([[0.0], Pc]))
    # runoff depths (mm) per surface, cumulative then incremental
    lease, roof_m2 = float(ca["lease_m2"]), float(ca["roof_m2"])
    paved_m2 = float(ca["paved_frac"]) * lease
    open_m2 = max(lease - roof_m2 - paved_m2, 0.0)
    cn = cn_for_amc(ca["open_cn"], ev["amc"])
    Qo, Smm, Ia = _scs_cum(Pc, cn)
    Qp = float(ca["paved_c"]) * np.maximum(Pc - 1.0, 0.0)
    Qr = float(ca["roof_c"]) * Pc
    dQo, dQp, dQr = [np.diff(np.concatenate([[0.0], q])) for q in (Qo, Qp, Qr)]
    roof_in = dQr * roof_m2 / 1000.0                                 # m3 per step, no lag
    land_gen = (dQp * paved_m2 + dQo * open_m2) / 1000.0              # generated on land (m3 per step)
    cap = float(ca["capture_frac"])
    k_min = max(0.6 * float(ca["tc_min"]), dt_min)
    land_in = np.zeros(n)
    res = 0.0
    kf = 1.0 - math.exp(-dt_min / k_min)
    for i in range(n):                                                # one linear reservoir
        res += land_gen[i]
        o = res * kf
        res -= o
        land_in[i] = o
    land_in *= cap
    land_lost = float(land_gen.sum() * (1 - cap))
    if ev.get("source") == "volume":                                   # water delivered by another source (stream, spring, overflow, tanker): typed volume spread over the duration
        vol = max(float(ev.get("volume_m3", 0.0)), 0.0)
        nst = max(int(round(T * 60.0 / dt_min)), 1)
        inflow = np.zeros(n)
        inflow[:min(nst, n)] = vol / min(nst, n)
        roof_in, land_gen, land_lost = np.zeros(n), np.zeros(n), 0.0
        dP = np.zeros(n)
        Qo = np.zeros(n)
    else:
        roof_to_pond, tank_held = _roof_tank_absorb(roof_in, ca.get("roof_tanks") or []) if ca.get("roof_tanks") else (roof_in, 0.0)
        inflow = roof_to_pond + land_in
    tank_held = locals().get("tank_held", 0.0)
    # pond and wells
    Vp = float(po["pond_m3"])
    depth = max(float(po.get("depth_m", 3.0)), 0.5)
    A_full = Vp / depth
    evap_d = float(po.get("evap_mm_d", 4.5)) / 1000.0
    S = float(ev["pond_start_frac"]) * Vp
    S0 = S
    open_at, order = _policy(ev)
    rank = {t: i for i, t in enumerate(order)}
    wi = sorted(range(len(wells)), key=lambda i: (rank.get(wells[i]["tier"], 9), i))
    caps = np.array([float(w["intake_m3d"]) * dtd for w in wells])
    thr = np.array([open_at.get(w["tier"], 0.0) for w in wells])
    is_open = np.zeros(len(wells), bool)
    d_start = float(ev["demand_start_h"]) if ev.get("demand_start_h") is not None else T
    Sser, spill, used, evap_s = np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n)
    wsum = np.zeros((n, max(len(wells), 1)))
    for i in range(n):
        Sa = S + inflow[i]
        f = Sa / Vp if Vp > 0 else 0.0
        for j in range(len(wells)):
            if not is_open[j]:
                if Sa > 1e-9 and f >= thr[j] - 1e-12:
                    is_open[j] = True
            elif (thr[j] > 0 and f < 0.5 * thr[j]) or Sa <= 1e-9:
                is_open[j] = False
        ev_i = min(Sa, evap_d * A_full * evap_area_frac(f) * dtd)
        Sa -= ev_i
        use_i = min(Sa, dem * dtd) if (t_h[i] > d_start and dem > 0) else 0.0
        Sa -= use_i
        for j in wi:
            if is_open[j] and Sa > 0:
                tk = min(caps[j], Sa)
                wsum[i, j] = tk
                Sa -= tk
        if Sa > Vp:
            spill[i] = Sa - Vp
            Sa = Vp
        S = Sa
        Sser[i], used[i], evap_s[i] = S, use_i, ev_i
    tot_in = float(inflow.sum())
    W = wsum.sum(axis=0) if len(wells) else np.zeros(0)
    resid = S0 + tot_in - (S + spill.sum() + used.sum() + evap_s.sum() + W.sum())
    by_tier = {t: float(sum(W[j] for j, w in enumerate(wells) if w["tier"] == t)) for t in TIERS}
    t_end_storm = T
    full_idx = np.where(Sser >= 0.999 * Vp)[0] if Vp > 0 else []
    post = t_h > t_end_storm
    empty_idx = np.where(post & (Sser <= 0.01 * Vp + 1e-6))[0]
    peak_i = int(np.argmax(inflow))
    hr_depth = 0.0
    step_h = int(round(60.0 / dt_min))
    if len(dP) >= step_h:
        cs = np.concatenate([[0.0], np.cumsum(dP)])
        hr_depth = float(np.max(cs[step_h:] - cs[:-step_h]))
    out = {
        "inputs": {"event": ev, "catchment": ca, "pond": po, "wells": wells, "demand_m3d": dem, "open_at": open_at, "order": order, "cn_used": cn, "S_mm": Smm, "Ia_mm": Ia,
                   "areas_m2": {"lease": lease, "roof": roof_m2, "paved": paved_m2, "open": open_m2}},
        "summary": {
            "source": ev.get("source", "storm"), "rain_mm": rain, "rain_on_lease_m3": rain * lease / 1000.0, "peak_1h_mm": hr_depth,
            "return_period_yr": (return_period_years(rain) if ev.get("source", "storm") == "storm" and T <= 24.0 else None),
            "runoff_generated_m3": float(land_gen.sum() + roof_in.sum()), "roof_runoff_m3": float(roof_in.sum()), "roof_tank_held_m3": float(tank_held),
            "land_runoff_m3": float(land_gen.sum()), "land_not_captured_m3": land_lost, "to_pond_m3": tot_in,
            "runoff_depth_open_mm": float(Qo[-1]), "peak_inflow_m3h": float(inflow[peak_i] * 60.0 / dt_min), "time_peak_h": float(t_h[peak_i]),
            "pond_m3": Vp, "pond_start_m3": S0, "pond_peak_m3": float(Sser.max()),
            "time_full_h": float(t_h[full_idx[0]]) if len(full_idx) else None,
            "spill_m3": float(spill.sum()), "spill_pct": float(100 * spill.sum() / tot_in) if tot_in > 0 else 0.0,
            "spill_start_h": float(t_h[np.where(spill > 1e-9)[0][0]]) if (spill > 1e-9).any() else None,
            "used_m3": float(used.sum()), "evap_m3": float(evap_s.sum()), "wells_m3": float(W.sum()), "pond_end_m3": float(S),
            "pond_empty_day": float(t_h[empty_idx[0]] / 24.0) if len(empty_idx) else None,
            "wells_by_tier_m3": by_tier, "intake_total_m3d": float(sum(w["intake_m3d"] for w in wells)),
            "balance_residual_m3": float(resid), "balance_residual_pct": float(100 * abs(resid) / max(tot_in + S0, 1e-9)),
        },
        "wells": [{**w, "taken_m3": float(W[j]), "share_pct": float(100 * W[j] / W.sum()) if W.sum() > 0 else 0.0} for j, w in enumerate(wells)],
    }
    if detail:
        T_end = min(hor * 24.0, 96.0)
        idx = []
        for i in range(n):
            th = t_h[i]
            keep = (th <= T + 6.0 and th <= 96.0 and (i + 1) % int(round(15.0 / dt_min)) == 0) or \
                   (th > T + 6.0 and th <= 168.0 and (i + 1) % int(round(180.0 / dt_min)) == 0) or \
                   (th > 168.0 and (i + 1) % int(round(720.0 / dt_min)) == 0)
            if keep or i == n - 1:
                idx.append(i)
        idx = np.array(idx)
        prev = np.concatenate([[-1], idx[:-1]])

        def agg(v):                                                   # sum of v over each output interval
            cs = np.concatenate([[0.0], np.cumsum(v)])
            return cs[idx + 1] - cs[prev + 1]
        hrs = (idx - prev) * dt_min / 60.0
        cw = {t: np.cumsum(sum((wsum[:, j] for j, w in enumerate(wells) if w["tier"] == t), np.zeros(n))) for t in TIERS}
        out["series"] = {
            "t_h": t_h[idx].tolist(), "rain_mm_h": (agg(dP) / hrs).tolist(), "inflow_m3_h": (agg(inflow) / hrs).tolist(),
            "pond_m3": Sser[idx].tolist(), "spill_cum_m3": np.cumsum(spill)[idx].tolist(), "used_cum_m3": np.cumsum(used)[idx].tolist(),
            "wells_cum_m3": {t: cw[t][idx].tolist() for t in TIERS},
            "wells_rate_m3_h": {t: (agg(sum((wsum[:, j] for j, w in enumerate(wells) if w["tier"] == t), np.zeros(n))) / hrs).tolist() for t in TIERS},
        }
    return out


# --------------------------------------------------------------------------------------
# Season: several storms in a row (the buffer and wells carry over from one storm to the next)
# --------------------------------------------------------------------------------------
def amc_from_antecedent(mm5):
    """Antecedent moisture class from the rain in the 5 days before the storm (growing-season limits, SCS): < 35.6 mm dry (I), 35.6-53.3 average (II), > 53.3 wet (III)."""
    return "I" if mm5 < 35.6 else ("II" if mm5 <= 53.3 else "III")


def _one_storm(ca, st, amc, dt_min, n):
    """Inflow (m3 per step) of one storm that starts at t = 0 (same steps as plan())."""
    T = float(st["duration_h"])
    t_h = (np.arange(n) + 1) * dt_min / 60.0
    if st.get("source") == "volume":
        vol, nst = max(float(st.get("volume_m3", 0.0)), 0.0), max(int(round(T * 60.0 / dt_min)), 1)
        f = np.zeros(n)
        f[:min(nst, n)] = vol / min(nst, n)
        return f, {"gen": 0.0, "roof": 0.0, "lost": 0.0, "rain_m3": 0.0}
    rain = float(st["rain_mm"])
    a = min(max(float(ca.get("peak_frac", 0.4)), 0.05), 0.95)
    x = np.clip(t_h / T, 0.0, 1.0)
    Pc = rain * np.where(x <= a, x * x / a, 1.0 - (1.0 - x) ** 2 / (1.0 - a))
    lease, roof_m2 = float(ca["lease_m2"]), float(ca["roof_m2"])
    paved_m2 = float(ca["paved_frac"]) * lease
    open_m2 = max(lease - roof_m2 - paved_m2, 0.0)
    Qo = _scs_cum(Pc, cn_for_amc(ca["open_cn"], amc))[0]
    Qp = float(ca["paved_c"]) * np.maximum(Pc - 1.0, 0.0)
    Qr = float(ca["roof_c"]) * Pc
    dQo, dQp, dQr = [np.diff(np.concatenate([[0.0], q])) for q in (Qo, Qp, Qr)]
    roof_in = dQr * roof_m2 / 1000.0
    land_gen = (dQp * paved_m2 + dQo * open_m2) / 1000.0
    k_min = max(0.6 * float(ca["tc_min"]), dt_min)
    kf = 1.0 - math.exp(-dt_min / k_min)
    land_in, res = np.zeros(n), 0.0
    for i in range(n):
        res += land_gen[i]
        o = res * kf
        res -= o
        land_in[i] = o
    cap = float(ca["capture_frac"])
    return roof_in + cap * land_in, {"gen": float(land_gen.sum() + roof_in.sum()), "roof": float(roof_in.sum()), "lost": float(land_gen.sum() * (1 - cap)),
                                     "rain_m3": rain * lease / 1000.0}


def season(P, storms, dt_min=10.0, after_days=30.0, detail=True):
    """Run several storms through the same buffer and wells.
    storms: list of {day (start, days from the first), rain_mm or volume_m3, duration_h, source ('storm'|'volume'), amc ('auto'|'I'|'II'|'III')}.
    The ground wetness of each storm is taken from the rain of the previous 5 days (if there was a storm in them), else the event's starting wetness, unless it is set. Use of buffer water starts when the first storm has ended."""
    ev = dict(EVENT_DEFAULTS)
    ev.update(P.get("event", {}))
    ca, po, wells = P["catchment"], P["pond"], [dict(w) for w in P["wells"]]
    dem = float(P.get("demand_m3d", 0.0)) if ev.get("demand_on", False) else 0.0
    st = sorted([dict(x) for x in storms], key=lambda x: float(x["day"]))
    if not st:
        raise ValueError("Add at least one storm.")
    if len(st) > 12:
        raise ValueError("Up to 12 storms in one sequence.")
    dtd = dt_min / 1440.0
    last_end = max(float(x["day"]) + float(x["duration_h"]) / 24.0 for x in st)
    hor = last_end + float(after_days)
    if hor > 200:
        raise ValueError("The sequence may last up to 200 days including the days after the last storm.")
    n = int(round(hor * 1440.0 / dt_min))
    inflow = np.zeros(n)
    rows = []
    for k, x in enumerate(st):
        d0 = float(x["day"])
        if d0 < 0:
            raise ValueError("Storm days must be zero or later.")
        prior = sum(float(y.get("rain_mm", 0.0)) for y in st[:k] if y.get("source", "storm") == "storm" and 0 < d0 - float(y["day"]) <= 5.0)
        near = any(0 < d0 - float(y["day"]) <= 5.0 for y in st[:k])
        # ground wetness: as typed; else from the rain of the previous 5 days; with no storm in those 5 days, the starting wetness of the event
        amc = x.get("amc") if x.get("amc") in ("I", "II", "III") else (amc_from_antecedent(prior) if near else ev.get("amc", "II"))
        f, info = _one_storm(ca, x, amc, dt_min, n)
        sh = int(round(d0 * 1440.0 / dt_min))
        if sh < n:
            inflow[sh:] += f[:n - sh]
        rows.append({"k": k + 1, "day": d0, "source": x.get("source", "storm"), "rain_mm": float(x.get("rain_mm", 0.0)),
                     "return_period_yr": (return_period_years(float(x.get("rain_mm", 0.0))) if x.get("source", "storm") == "storm" and float(x["duration_h"]) <= 24.0 and float(x.get("rain_mm", 0.0)) > 0 else None), "volume_m3": float(x.get("volume_m3", 0.0)) if x.get("source") == "volume" else None,
                     "duration_h": float(x["duration_h"]), "amc": amc, "prior5_mm": prior, "runoff_m3": info["gen"], "not_captured_m3": info["lost"], "arrives_m3": float(f.sum()), "_sh": sh})
    Vp = float(po["pond_m3"])
    depth = max(float(po.get("depth_m", 3.0)), 0.5)
    A_full, evap_d = Vp / depth, float(po.get("evap_mm_d", 4.5)) / 1000.0
    S = float(ev["pond_start_frac"]) * Vp
    S0 = S
    open_at, order = _policy(ev)
    rank = {t: i for i, t in enumerate(order)}
    wi = sorted(range(len(wells)), key=lambda i: (rank.get(wells[i]["tier"], 9), i))
    caps = np.array([float(w["intake_m3d"]) * dtd for w in wells])
    thr = np.array([open_at.get(w["tier"], 0.0) for w in wells])
    is_open = np.zeros(len(wells), bool)
    d_start = float(st[0]["day"]) * 24.0 + float(st[0]["duration_h"])
    t_h = (np.arange(n) + 1) * dt_min / 60.0
    Sser, spill, used, evap_s = np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n)
    wsum = np.zeros((n, max(len(wells), 1)))
    for i in range(n):
        Sa = S + inflow[i]
        f = Sa / Vp if Vp > 0 else 0.0
        for j in range(len(wells)):
            if not is_open[j]:
                if Sa > 1e-9 and f >= thr[j] - 1e-12:
                    is_open[j] = True
            elif (thr[j] > 0 and f < 0.5 * thr[j]) or Sa <= 1e-9:
                is_open[j] = False
        ev_i = min(Sa, evap_d * A_full * evap_area_frac(f) * dtd)
        Sa -= ev_i
        use_i = min(Sa, dem * dtd) if (t_h[i] > d_start and dem > 0) else 0.0
        Sa -= use_i
        for j in wi:
            if is_open[j] and Sa > 0:
                tk = min(caps[j], Sa)
                wsum[i, j] = tk
                Sa -= tk
        if Sa > Vp:
            spill[i] = Sa - Vp
            Sa = Vp
        S = Sa
        Sser[i], used[i], evap_s[i] = S, use_i, ev_i
    tier_w = {t: sum((wsum[:, j] for j, w in enumerate(wells) if w["tier"] == t), np.zeros(n)) for t in TIERS}
    W = wsum.sum()
    resid = S0 + inflow.sum() - (S + spill.sum() + used.sum() + evap_s.sum() + W)
    # per storm: from its start to the start of the next storm (the last one: to the end)
    bounds = [r["_sh"] for r in rows] + [n]
    for k, r in enumerate(rows):
        a0, a1 = bounds[k], bounds[k + 1]
        sl = slice(a0, a1)
        r["buffer_at_start_m3"] = float(Sser[a0 - 1]) if a0 > 0 else S0
        r["buffer_peak_m3"] = float(Sser[sl].max()) if a1 > a0 else r["buffer_at_start_m3"]
        r["buffer_at_end_m3"] = float(Sser[a1 - 1]) if a1 > a0 else r["buffer_at_start_m3"]
        r["spill_m3"] = float(spill[sl].sum())
        r["spill_pct"] = 100.0 * r["spill_m3"] / r["arrives_m3"] if r["arrives_m3"] > 0 else 0.0
        r["used_m3"] = float(used[sl].sum())
        for t in TIERS:
            r[f"{t}_m3"] = float(tier_w[t][sl].sum())
        r["wells_m3"] = sum(r[f"{t}_m3"] for t in TIERS)
        r["gap_days"] = (bounds[k + 1] - a0) * dt_min / 1440.0 if k + 1 < len(rows) else None
        emp = np.where(Sser[sl] <= 0.01 * Vp + 1e-6)[0] if a1 > a0 else []
        after = [e for e in emp if t_h[a0 + e] > (r["day"] * 24.0 + r["duration_h"])]
        r["empty_after_days"] = float((t_h[a0 + after[0]] - r["day"] * 24.0) / 24.0) if len(after) else None
        del r["_sh"]
    empt = np.where((t_h > last_end * 24.0) & (Sser <= 0.01 * Vp + 1e-6))[0]
    tot_in = float(inflow.sum())
    by_tier = {t: float(tier_w[t].sum()) for t in TIERS}
    out = {"storms": rows, "inputs": {"event": ev, "wells": wells, "demand_m3d": dem, "pond_m3": Vp, "open_at": open_at, "order": order, "horizon_days": hor},
           "summary": {"to_buffer_m3": tot_in, "spill_m3": float(spill.sum()), "spill_pct": float(100 * spill.sum() / tot_in) if tot_in > 0 else 0.0, "used_m3": float(used.sum()),
                       "evap_m3": float(evap_s.sum()), "wells_m3": float(W), "wells_by_tier_m3": by_tier, "buffer_peak_m3": float(Sser.max()), "buffer_end_m3": float(S), "buffer_start_m3": S0,
                       "empty_day": float(t_h[empt[0]] / 24.0) if len(empt) else None, "last_storm_end_day": last_end, "intake_total_m3d": float(sum(w["intake_m3d"] for w in wells)),
                       "balance_residual_m3": float(resid), "balance_residual_pct": float(100 * abs(resid) / max(tot_in + S0, 1e-9))}}
    if detail:
        step = max(int(round(120.0 / dt_min)), 1)                    # every 2 h
        idx = np.unique(np.concatenate([np.arange(step - 1, n, step), [n - 1]]))
        cw = {t: np.cumsum(tier_w[t]) for t in TIERS}
        out["series"] = {"t_day": (t_h[idx] / 24.0).tolist(), "pond_m3": Sser[idx].tolist(), "inflow_m3_h": (inflow[idx] * 60.0 / dt_min).tolist(),
                         "spill_cum_m3": np.cumsum(spill)[idx].tolist(), "used_cum_m3": np.cumsum(used)[idx].tolist(), "wells_cum_m3": {t: cw[t][idx].tolist() for t in TIERS}}
    return out


def season_buffer(P, storms, mode):
    """Buffer set-up for a sequence: 'none' = 1 m3, 'ample' = big enough to hold the whole sequence (peak level x 1.02), 'finite' = as given."""
    Q = {**P, "pond": dict(P["pond"]), "event": dict(P["event"])}
    if mode == "none":
        Q["pond"]["pond_m3"] = 1.0
        Q["event"]["pond_start_frac"] = 0.0
    elif mode == "ample":
        big = {**Q, "pond": {**Q["pond"], "pond_m3": 1e9}, "event": {**Q["event"], "pond_start_frac": 0.0}}
        Q["pond"]["pond_m3"] = max(season(big, storms, detail=False)["summary"]["buffer_peak_m3"] * 1.02, 1.0)
        Q["event"]["pond_start_frac"] = 0.0
    return Q


def _spill_pct(P, **over):
    Q = {**P, "pond": {**P["pond"], **over.get("pond", {})}, "event": {**P["event"], **over.get("event", {})}}
    return plan(Q, dt_min=10.0, detail=False)["summary"]


def pond_sweep(P, n=24):
    """Spill and time-to-empty against pond volume for this storm and these wells."""
    base = _spill_pct(P)
    top = max(base["to_pond_m3"] * 1.25, 100.0)
    vols = np.linspace(top / n, top, n)
    rows = []
    for v in vols:
        s = _spill_pct(P, pond={"pond_m3": float(v)})
        rows.append({"pond_m3": float(v), "spill_pct": s["spill_pct"], "spill_m3": s["spill_m3"], "empty_day": s["pond_empty_day"], "peak_m3": s["pond_peak_m3"]})
    return rows


def pond_needed(P, target_pct=1.0):
    """Smallest pond volume with spill <= target_pct of the water that reaches the pond (starting at the pond's start fill)."""
    lo, hi = 1.0, max(_spill_pct(P)["to_pond_m3"] * 1.5, 50.0)
    if _spill_pct(P, pond={"pond_m3": hi})["spill_pct"] > target_pct:
        return None
    for _ in range(26):
        mid = 0.5 * (lo + hi)
        if _spill_pct(P, pond={"pond_m3": mid})["spill_pct"] <= target_pct:
            hi = mid
        else:
            lo = mid
    return float(hi)


def max_start_fill(P, target_pct=0.5):
    """Highest starting fill (share of the pond) that still gives spill <= target_pct. None if even an empty pond spills more."""
    if _spill_pct(P, event={"pond_start_frac": 0.0})["spill_pct"] > target_pct:
        return None
    if _spill_pct(P, event={"pond_start_frac": 1.0})["spill_pct"] <= target_pct:
        return 1.0
    lo, hi = 0.0, 1.0
    for _ in range(22):
        mid = 0.5 * (lo + hi)
        if _spill_pct(P, event={"pond_start_frac": mid})["spill_pct"] <= target_pct:
            lo = mid
        else:
            hi = mid
    return float(lo)


def _dem(P):
    return float(P.get("demand_m3d", 0.0)) if P.get("event", {}).get("demand_on", False) else 0.0


def pre_release(P, current_frac, lead_h):
    """What to do after the forecast: the pond is at current_frac of its volume, the storm starts in lead_h hours.
    Pre-release uses every well at its limit plus the use (demand)."""
    Vp = float(P["pond"]["pond_m3"])
    rate = float(sum(w["intake_m3d"] for w in P["wells"])) + _dem(P)        # m3/d
    ok = max_start_fill(P)
    S_now = current_frac * Vp
    S_at = max(S_now - rate * lead_h / 24.0, 0.0)
    sp = _spill_pct(P, event={"pond_start_frac": S_at / Vp if Vp > 0 else 0.0})
    res = {"max_start_frac": ok, "release_rate_m3d": rate, "current_m3": S_now, "at_storm_m3": S_at, "at_storm_frac": S_at / Vp if Vp > 0 else 0.0,
           "spill_m3": sp["spill_m3"], "spill_pct": sp["spill_pct"]}
    if ok is None:
        res.update(need_empty_m3=Vp, need_release_m3=S_now, lead_needed_h=(S_now / rate * 24.0 if rate > 0 else None),
                   note="Even an empty pond spills under this storm: use a larger pond, a higher capture or open wells earlier.")
    else:
        allowed = ok * Vp
        need = max(S_now - allowed, 0.0)
        res.update(need_empty_m3=Vp - allowed, need_release_m3=need, lead_needed_h=(need / rate * 24.0 if rate > 0 else None), note="")
    return res


def rule_table(P, current_frac=None):
    """One row per rain class: what arrives, peak, pond needed, highest safe starting fill, lead time to get there from a full pond."""
    rows = []
    rate = float(sum(w["intake_m3d"] for w in P["wells"])) + _dem(P)
    for c in IMD_CLASSES:
        Q = {**P, "event": {**P["event"], "rain_mm": c["mm"], "pond_start_frac": 0.0, "source": "storm"}}
        mode = P["event"].get("buffer_mode", "ample")
        Qb = resolve_buffer(Q) if mode in ("ample", "none") else Q
        s = plan(Qb, dt_min=10.0, detail=False)["summary"]
        need = pond_needed({**Q, "event": {**Q["event"], "buffer_mode": "finite"}})
        ok = max_start_fill(Q) if mode == "finite" else None
        Vp = float(Qb["pond"]["pond_m3"])
        rows.append({"id": c["id"], "label": c["label"], "rain_mm": c["mm"], "return_period_yr": return_period_years(c["mm"]), "return_period_gumbel_yr": return_period_gumbel(c["mm"]), "to_pond_m3": s["to_pond_m3"], "peak_inflow_m3h": s["peak_inflow_m3h"],
                     "spill_empty_pct": s["spill_pct"], "pond_needed_m3": need, "buffer_peak_m3": s["pond_peak_m3"], "max_start_frac": ok,
                     "release_from_full_m3": (None if ok is None else (1 - ok) * Vp),
                     "lead_from_full_h": (None if ok is None or rate <= 0 else (1 - ok) * Vp / rate * 24.0),
                     "days_to_empty": s["pond_empty_day"]})
    return rows


# --------------------------------------------------------------------------------------
# What happens underground: join with the saved M7d central results
# --------------------------------------------------------------------------------------
FATE_COLS = ["held_unsat_pct", "to_aquifer_pct", "mean_delay_d", "intake_limit_m3_per_d", "V_runoff_m3", "boundary_loss_1y_pct"] + \
            [f"{m}_{h}_pct" for m in ("retained", "near_site") for h in ("0.25y", "0.5y", "1y", "2y", "5y", "10y")]


def load_m7d_fate(run_dir, structure="layered"):
    """{tier: {boundary: {metric: value}}} from the central-case rows of M7d_tier_effects.csv (None if the file is missing)."""
    p = run_dir / "outputs" / "M7d" / "M7d_tier_effects.csv"
    if not p.exists():
        return None
    d = pd.read_csv(p)
    d = d[d["set"].astype(str).str.upper().str.startswith("CENTRAL")]
    if "structure" in d and structure in set(d["structure"]):
        d = d[d["structure"] == structure]
    elif "structure" in d and len(d):
        structure = str(d["structure"].iloc[0])
        d = d[d["structure"] == structure]
    if "inj_site" in d:                                              # first listed site (the default is site A)
        d = d[d["inj_site"] == d["inj_site"].iloc[0]] if len(d) else d
    out = {}
    for _, r in d.iterrows():
        tier = str(r["scenario"])
        if tier not in TIER_DEPTH:
            continue
        b = str(r["boundary"]) if "boundary" in d and pd.notna(r.get("boundary")) else "all"
        out.setdefault(tier, {})[b] = {c: (None if c not in d or pd.isna(r[c]) else float(r[c])) for c in FATE_COLS}
    return {"structure": structure, "tiers": out}


def underground(result, fate, main_reg=None, radius_m=50.0):
    """Per well class: water injected (m3) and, with the M7d central percentages, the share held in dry rock, reaching the water table,
    and still stored (open / closed boundary) at 0.5 and 1 year. Scaled linearly from the M7d run (about 160 m3) - a stated limit."""
    fate = fate or {"tiers": {}}
    rows = []
    for t in TIERS:
        inj = result["summary"]["wells_by_tier_m3"].get(t, 0.0)
        nw = sum(1 for w in result["inputs"]["wells"] if w["tier"] == t)
        cb = next((w["cb"] for w in result["inputs"]["wells"] if w["tier"] == t), TIER_CB[t])
        f = fate["tiers"].get(cb)
        if not f:
            sp = tier_space_m(cb, main_reg) * math.pi * radius_m ** 2 * nw if main_reg is not None else None
            rows.append({"tier": t, "cb": cb, "depth": TIER_DEPTH.get(cb, ""), "injected_m3": inj, "available": False, "n_wells": nw, "space_m3": sp,
                         "space_used_pct": (100.0 * inj / sp) if sp else None})
            continue
        row = {"tier": t, "cb": cb, "depth": TIER_DEPTH[cb], "injected_m3": inj, "available": True, "n_wells": nw}
        if main_reg is not None:
            row["space_m3"] = tier_space_m(cb, main_reg) * math.pi * radius_m ** 2 * nw
            row["space_used_pct"] = 100.0 * inj / row["space_m3"] if row["space_m3"] > 0 else None
        any_b = next(iter(f.values()))
        row["held_pct"] = any_b["held_unsat_pct"]
        row["to_aquifer_pct"] = any_b["to_aquifer_pct"]
        row["delay_d"] = any_b["mean_delay_d"]
        for b, key in (("B1_GHB", "open"), ("B2_closed", "closed")):
            if b in f:
                row[f"reuse_{key}_y"] = reuse_time(f[b])
                for h in ("0.25y", "0.5y", "1y", "2y"):
                    v = f[b].get(f"retained_{h}_pct")
                    row[f"stored_{key}_{h}_pct"] = v
                    row[f"stored_{key}_{h}_m3"] = None if v is None else inj * v / 100.0
                v = f[b].get("near_site_1y_pct")
                row[f"near_{key}_1y_pct"] = v
                row[f"near_{key}_1y_m3"] = None if v is None else inj * v / 100.0
        rows.append(row)
    return rows


def resolve_buffer(P):
    """Buffer modes: 'none' = water goes straight to the wells (1 m3 only, everything the wells cannot take at once spills);
    'ample' = a buffer big enough to hold all of it (size reported as 'buffer needed'); 'finite' = the volume given."""
    mode = P["event"].get("buffer_mode", "ample")
    Q = {**P, "pond": dict(P["pond"])}
    if mode == "none":
        Q["pond"]["pond_m3"] = 1.0
        Q["event"] = {**P["event"], "pond_start_frac": 0.0}
    elif mode == "ample":
        big = {**P, "pond": {**P["pond"], "pond_m3": 1e9}, "event": {**P["event"], "pond_start_frac": 0.0}}
        tot = plan(big, dt_min=10.0, detail=False)["summary"]
        Q["pond"]["pond_m3"] = max(tot["pond_peak_m3"] * 1.02, 1.0)
        Q["event"] = {**P["event"], "pond_start_frac": 0.0}
    return Q


# storage space of the rock around each well: pore space that could take water = sum(Sy x layer thickness) x area x number of wells
TIER_LAYER_UNITS = {"CB1": [("saprolite", 20.0)], "CB2": [("fissured", 40.0)], "CB3": [("fissured", 40.0), ("fractured", 75.0)], "CB4": [("fractured", 75.0)]}


def tier_space_m(cb, main_reg):
    """Drainable pore space per m2 of ground (m of water) in the depth range of a tier, from the register Sy."""
    return sum(main_reg.get(f"Sy_{u}", {"saprolite": 0.02, "fissured": 0.006, "fractured": 0.001}.get(u, 0.001)) * th for u, th in TIER_LAYER_UNITS[cb])


def reuse_time(f, injected_pct=None):
    """When has the water near the well fallen to half of its highest value, so that the same space can take a new batch?
    f = {'0.25y': near_site %, ...}. Returns years (or None if it never falls within the listed times, or no peak)."""
    ts = [(0.25, "0.25y"), (0.5, "0.5y"), (1.0, "1y"), (2.0, "2y"), (5.0, "5y"), (10.0, "10y")]
    vals = [(t, f.get(f"near_site_{k}_pct")) for t, k in ts]
    vals = [(t, v) for t, v in vals if v is not None]
    if not vals:
        return None
    pk = max(v for _, v in vals)
    if pk <= 0.5:
        return 0.0                                                  # almost nothing stays near the well, the space is free again at once
    ip = [i for i, (_, v) in enumerate(vals) if v == pk][0]
    for t, v in vals[ip:]:
        if v <= 0.5 * pk:
            return t
    return None


def season_underground(res, fate, main_reg=None, radius_m=50.0):
    """How full is the pore space around each tier's wells during the sequence, with two bounds:
    (a) 'no recovery' - every m3 injected stays in the space for the whole sequence (safe side);
    (b) 'with drainage' - the part that reaches the water table (M7d 'to aquifer' %) leaves the space with a first-order delay equal to the M7d mean delay;
        the part held in dry rock (M7d 'held' %) stays. Indicative only: the saved M7d run reads out first at 3 months, so it cannot show the days-to-weeks recovery."""
    ser = res.get("series")
    if not ser:
        return []
    t = np.array(ser["t_day"])
    dt = np.diff(np.concatenate([[0.0], t]))
    fate = fate or {"tiers": {}}
    out = []
    for tier in TIERS:
        ws = [w for w in res["inputs"]["wells"] if w["tier"] == tier]
        if not ws:
            continue
        cb = ws[0]["cb"]
        cum = np.array(ser["wells_cum_m3"][tier])
        inc = np.diff(np.concatenate([[0.0], cum]))
        space = tier_space_m(cb, main_reg) * math.pi * radius_m ** 2 * len(ws) if main_reg is not None else None
        f = fate["tiers"].get(cb)
        any_b = next(iter(f.values())) if f else None
        held_f = (any_b["held_unsat_pct"] or 0.0) / 100.0 if any_b else None
        aq_f = (any_b["to_aquifer_pct"] or 0.0) / 100.0 if any_b else None
        tau = any_b["mean_delay_d"] if any_b else None
        drain = None
        if any_b is not None:
            held, mob, drain = 0.0, 0.0, np.zeros(len(t))
            for i in range(len(t)):
                held += held_f * inc[i]
                mob += aq_f * inc[i]
                if tau and tau > 0:
                    mob *= math.exp(-dt[i] / tau)
                else:
                    mob = 0.0
                drain[i] = held + mob
        row = {"tier": tier, "cb": cb, "depth": TIER_DEPTH.get(cb, ""), "n_wells": len(ws), "space_m3": space, "injected_m3": float(cum[-1]), "delay_d": tau,
               "held_pct": None if held_f is None else 100 * held_f, "to_aquifer_pct": None if aq_f is None else 100 * aq_f,
               "t_day": ser["t_day"], "cum_m3": cum.tolist(), "drain_m3": None if drain is None else drain.tolist()}
        if space:
            row["fill_none_pct"] = (100.0 * cum / space).tolist()
            row["fill_none_peak_pct"] = float(100.0 * cum.max() / space)
            if drain is not None:
                row["fill_drain_pct"] = (100.0 * drain / space).tolist()
                row["fill_drain_peak_pct"] = float(100.0 * drain.max() / space)
        out.append(row)
    return out


def season_tier_at(rows_ug, day):
    """Fill (%) at a given day for each tier: {tier: (none, drain)}."""
    d = {}
    for r in rows_ug:
        t = np.array(r["t_day"])
        i = int(min(np.searchsorted(t, day, side="left"), len(t) - 1))
        a = r["fill_none_pct"][i] if r.get("fill_none_pct") else None
        b = r["fill_drain_pct"][i] if r.get("fill_drain_pct") else None
        d[r["tier"]] = (a, b)
    return d


def compare_policies(P, fate=None):
    """Run every operating rule for the same storm and report spill, time to empty, water by tier and what reaches the water table."""
    rows = []
    for k, pol in POLICIES.items():
        if k == "custom":
            continue
        Q = {**P, "event": {**P["event"], "policy": k, "open_at": None, "order": None}}
        r = plan(Q, dt_min=10.0, detail=False)
        s = r["summary"]
        row = {"policy": k, "label": pol["label"], "spill_pct": s["spill_pct"], "spill_m3": s["spill_m3"], "empty_day": s["pond_empty_day"],
               "used_m3": s["used_m3"], **{f"{t}_m3": s["wells_by_tier_m3"][t] for t in TIERS}}
        u = underground(r, fate) if fate else None
        if u:
            row["to_water_table_m3"] = sum(x["injected_m3"] * (x.get("to_aquifer_pct") or 0) / 100.0 for x in u if x.get("available"))
            for key in ("open", "closed"):
                row[f"stored_{key}_1y_m3"] = sum((x.get(f"stored_{key}_1y_m3") or 0) for x in u if x.get("available"))
        rows.append(row)
    return rows


def export_xlsx(path, bundle):
    """bundle: dict of pandas-ready tables. Written with openpyxl (one sheet per table, simple header style)."""
    from openpyxl.styles import Font, PatternFill
    with pd.ExcelWriter(path, engine="openpyxl") as xw:
        for name, df in bundle.items():
            df = df if isinstance(df, pd.DataFrame) else pd.DataFrame(df)
            df.to_excel(xw, sheet_name=name[:31], index=False)
            ws = xw.sheets[name[:31]]
            for c in ws[1]:
                c.font = Font(bold=True, color="FFFFFF")
                c.fill = PatternFill("solid", fgColor="17433F")
            for col in ws.columns:
                w = max(len(str(c.value)) if c.value is not None else 0 for c in col[:60])
                ws.column_dimensions[col[0].column_letter].width = min(max(10, w + 2), 70)
    return path


# --------------------------------------------------------------------------------------
# Net zero discharge plan (v1.11.0): every cubic metre of rain on the lease accounted for
# --------------------------------------------------------------------------------------
# v1.14.0 (D-043): design storms from the GEV distribution fitted by L-moments (Hosking 1990) to the 125 annual maximum days.
# Gumbel (EV1, GEV with shape 0) was tested and rejected for this record (likelihood ratio p = 0.03; L-skewness 0.259 against 0.170 for Gumbel);
# it is kept only for comparison with standard practice.
GEV = {"k": -0.13448, "u": 45.839, "a": 14.0159, "xi": 0.13448, "years": 125, "first_year": 1901, "last_year": 2025, "record_mm": 148.6, "record_year": 1981,
       "method": "GEV, L-moments (Hosking 1990)",
       "note": "IMD 0.25 deg grid, 1901-2025, annual maximum 1-day rain; 10/25/50/100/200-yr = 83/102/118/135/154 mm"}
GUMBEL = {"mu": 46.7, "beta": 17.02, "years": 125, "record_mm": 148.6,
          "note": "comparison only (rejected for this record): 10/25/50/100-yr = 85/101/113/125 mm"}
DESIGN_T = 100.0


def fit_gev_lmom(x):
    """GEV parameters (Hosking k, location u, scale a; xi = -k) from annual maxima by L-moments, plus a method-of-moments Gumbel for comparison."""
    from math import gamma, sqrt, pi
    x = np.sort(np.asarray(x, float))
    n = len(x)
    i = np.arange(1, n + 1)
    b0 = x.mean()
    b1 = np.sum((i - 1) / (n - 1) * x) / n
    b2 = np.sum((i - 1) * (i - 2) / ((n - 1) * (n - 2)) * x) / n
    l1, l2, l3 = b0, 2 * b1 - b0, 6 * b2 - 6 * b1 + b0
    t3 = l3 / l2
    c = 2.0 / (3.0 + t3) - math.log(2) / math.log(3)
    k = 7.859 * c + 2.9554 * c * c
    a = l2 * k / ((1 - 2 ** (-k)) * gamma(1 + k))
    u = l1 - a * (1 - gamma(1 + k)) / k
    beta = sqrt(6) * x.std(ddof=1) / pi
    return {"gev": {"k": float(k), "u": float(u), "a": float(a), "xi": float(-k), "lskew": float(t3)},
            "gumbel": {"mu": float(x.mean() - 0.5772 * beta), "beta": float(beta)}, "n": n, "max": float(x.max())}


def gev_level(T, g=None):
    """Rain (mm) of return period T years (annual maximum 1 day)."""
    g = g or GEV
    F = 1.0 - 1.0 / float(T)
    return float(g["u"] + g["a"] / g["k"] * (1.0 - (-math.log(F)) ** g["k"]))


def gumbel_level(T, g=GUMBEL):
    return float(g["mu"] - g["beta"] * math.log(-math.log(1.0 - 1.0 / float(T))))


def return_period_gumbel(mm, g=GUMBEL):
    y = (float(mm) - g["mu"]) / g["beta"]
    p = 1.0 - math.exp(-math.exp(-y))
    return float("inf") if p <= 0 else 1.0 / p


def extremes_table(Ts=(2, 5, 10, 25, 50, 100, 200, 500)):
    return [{"T_yr": T, "gev_mm": gev_level(T), "gumbel_mm": gumbel_level(T)} for T in Ts]


def imd_class(mm):
    mm = float(mm)
    if mm < 15.6:
        return "Light"
    if mm < 64.5:
        return "Moderate to rather heavy"
    if mm <= 115.5:
        return "Heavy"
    if mm <= 204.4:
        return "Very heavy"
    return "Extremely heavy"


def return_period_years(mm, g=None):
    """Return period (years) of a 1-day rain from the GEV fit (v1.14.0; was Gumbel)."""
    g = g or GEV
    z = 1.0 - g["k"] * (float(mm) - g["u"]) / g["a"]
    if z <= 0:
        return float("inf") if g["k"] > 0 else 1.0
    p = 1.0 - math.exp(-z ** (1.0 / g["k"]))
    return float("inf") if p <= 0 else 1.0 / p


def _surface_budget(NZ, rain_mm, amc):
    """Rain, runoff and the part held on site, for roof, road and open ground (m3)."""
    lease, roof = float(NZ["lease_m2"]), float(NZ["roof_m2"])
    road = min(float(NZ["road_w_m"]) * float(NZ["road_len_m"]), max(lease - roof, 0.0))
    opn = max(lease - roof - road, 0.0)
    Pm = np.array([float(rain_mm)])
    q_roof = float(NZ["roof_c"]) * rain_mm
    q_road = float(NZ["paved_c"]) * max(rain_mm - 1.0, 0.0)
    cn = cn_for_amc(NZ["open_cn"], amc)
    q_open = float(_scs_cum(Pm, cn)[0][0])
    rows = []
    for name, a, q in (("Roof", roof, q_roof), ("Tar road", road, q_road), ("Green ground and permeable paths", opn, q_open)):
        rain = a * rain_mm / 1000.0
        ro = a * q / 1000.0
        rows.append({"surface": name, "area_m2": a, "rain_m3": rain, "runoff_m3": ro, "held_on_site_m3": rain - ro, "runoff_depth_mm": q, "runoff_pct": (100.0 * q / rain_mm) if rain_mm else 0.0})
    return rows, {"road_m2": road, "open_m2": opn, "cn_used": cn}


def _nz_P(NZ, rain_mm, dur_h, amc, pond_m3):
    ca = {"lease_m2": NZ["lease_m2"], "roof_m2": NZ["roof_m2"], "roof_c": NZ["roof_c"],
          "paved_frac": min(float(NZ["road_w_m"]) * float(NZ["road_len_m"]), max(float(NZ["lease_m2"]) - float(NZ["roof_m2"]), 0.0)) / float(NZ["lease_m2"]),
          "paved_c": NZ["paved_c"], "open_cn": NZ["open_cn"], "capture_frac": NZ["capture_frac"], "tc_min": NZ["tc_min"], "peak_frac": NZ["peak_frac"],
          "roof_tanks": roof_tank_list(NZ)}
    ev = {**EVENT_DEFAULTS, "rain_mm": float(rain_mm), "duration_h": float(dur_h), "amc": amc, "buffer_mode": "finite", "pond_start_frac": 0.0,
          "horizon_days": float(NZ.get("horizon_days", 60.0))}
    return {"event": ev, "catchment": ca, "pond": {"pond_m3": float(pond_m3), "depth_m": float(NZ["reservoir_depth_m"]), "evap_mm_d": float(NZ["evap_mm_d"])},
            "wells": NZ["wells"], "demand_m3d": 0.0}


def netzero(NZ):
    """Net zero discharge check for a list of storms and the two wetness cases.
    NZ: lease_m2, roof_m2, roof_c, road_w_m, road_len_m, paved_c, open_cn, capture_frac, tc_min, peak_frac, evap_mm_d,
        storms [{label, rain_mm}], dur_vol_h (storm length used for volumes, 24), dur_peak_h (6, for the peak flow), amcs ['II','III'],
        reservoir_m3, reservoir_depth_m, demand_m3d, intakes [{label, m3d}], wells (for the plan engine),
        design_mm (storm used for the lever table), horizon_days.
    Returns dict: rows (storm x wetness), levers, land, inputs, notes."""
    lease = float(NZ["lease_m2"])
    res_m3 = float(NZ["reservoir_m3"])
    res_d = float(NZ["reservoir_depth_m"])
    dem = float(NZ.get("demand_m3d") or 0.0)
    cap = float(NZ["capture_frac"])
    rows = []
    for st in NZ["storms"]:
        mm = float(st["rain_mm"])
        dvol = float(st.get("dur_h") or NZ.get("dur_vol_h", 24.0))
        multi = dvol > 24.0 + 1e-9
        dpk = dvol if multi else NZ.get("dur_peak_h", 6.0)
        for amc in NZ.get("amcs", ["II", "III"]):
            sb, ld = _surface_budget(NZ, mm, amc)
            rain_t = sum(x["rain_m3"] for x in sb)
            ro_roof, ro_land = sb[0]["runoff_m3"], sb[1]["runoff_m3"] + sb[2]["runoff_m3"]
            held = sum(x["held_on_site_m3"] for x in sb)
            rtk = roof_tank_list(NZ)
            tank_held = sum(min(t[2], ro_roof * t[1]) for t in rtk)          # roof water that fills the free space of the tanks before anything reaches the reservoir
            captured = ro_roof - tank_held + cap * ro_land
            uncaptured = (1.0 - cap) * ro_land
            Pv = _nz_P(NZ, mm, dvol, amc, res_m3)
            need = pond_needed(Pv)                                              # reservoir space for 1 % spill, storm of the volume duration
            fin = plan(Pv, dt_min=10.0, detail=False)["summary"]                # with the chosen reservoir
            Pp = _nz_P(NZ, mm, dpk, amc, 1e9)
            pk = plan(Pp, dt_min=10.0, detail=False)["summary"]
            spill = fin["spill_m3"]
            discharge = spill + uncaptured                                     # no overflow basin: whatever the reservoir cannot hold would leave the lease
            held_res = max(fin["pond_peak_m3"] - 0.0, 0.0)
            content = min(held_res, res_m3)
            clear = []
            for it in NZ.get("intakes", []):
                rate = float(it["m3d"]) + dem
                clear.append({"label": it["label"], "intake_m3d": float(it["m3d"]), "days": (content / rate) if rate > 0 else None})
            ndays = dvol / 24.0
            rows.append({"label": st.get("label") or f"{mm:g} mm", "rain_mm": mm, "dur_h": dvol, "multi_day": multi, "peak_dur_h": float(dpk),
                         "imd_class": (f"{ndays:g}-day total (about {mm / ndays:.0f} mm a day; 24 h classes do not apply)" if multi else imd_class(mm)),
                         "return_period_yr": (None if multi else return_period_years(mm)),
                         "return_period_gumbel_yr": (None if multi else return_period_gumbel(mm)),
                         "amc": amc, "cn_used": ld["cn_used"], "rain_m3": rain_t, "surfaces": sb, "runoff_m3": ro_roof + ro_land, "runoff_coeff": (ro_roof + ro_land) / rain_t if rain_t else 0.0,
                         "held_on_site_m3": held, "roof_tank_free_m3": sum(t[2] for t in rtk), "roof_tank_held_m3": tank_held, "captured_m3": captured, "uncaptured_m3": uncaptured, "reservoir_needed_m3": need,
                         "reservoir_needed_area_m2": (need / res_d) if need else None, "peak_inflow_m3h": pk["peak_inflow_m3h"],
                         "reservoir_content_m3": content, "beyond_reservoir_m3": spill, "evap_m3": fin["evap_m3"], "wells_m3": fin["wells_m3"],
                         "discharge_m3": discharge, "holds": bool(spill <= 0.01 * max(fin["to_pond_m3"], 1.0) and uncaptured <= 0.5),
                         "reservoir_short_m3": (max(need - res_m3, 0.0) if need else None),
                         "reservoir_ok": spill <= 0.01 * max(fin["to_pond_m3"], 1.0), "clearing": clear,
                         "balance_check_m3": rain_t - held - (ro_roof + ro_land), "engine_balance_residual_m3": fin["balance_residual_m3"]})
    # levers on the design storm: reservoir needed against open-ground curve number and share captured
    dmm = float(NZ.get("design_mm") or round(gev_level(DESIGN_T)))
    levers = []
    for amc in NZ.get("amcs", ["II", "III"]):
        for cn in (70.0, float(NZ["open_cn"]), 86.0):
            N2 = {**NZ, "open_cn": cn}
            levers.append({"lever": "open-ground curve number", "value": cn, "amc": amc, "rain_mm": dmm,
                           "reservoir_needed_m3": pond_needed(_nz_P(N2, dmm, NZ.get("dur_vol_h", 24.0), amc, res_m3))})
        for cp in (0.6, 0.8, 1.0):
            N2 = {**NZ, "capture_frac": cp}
            sb, ld = _surface_budget(N2, dmm, amc)
            ro_land = sb[1]["runoff_m3"] + sb[2]["runoff_m3"]
            levers.append({"lever": "share of land runoff led to the reservoir", "value": cp, "amc": amc, "rain_mm": dmm,
                           "reservoir_needed_m3": pond_needed(_nz_P(N2, dmm, NZ.get("dur_vol_h", 24.0), amc, res_m3)),
                           "leaves_lease_m3": (1.0 - cp) * ro_land})
    if roof_chambers(NZ):
        for amc in NZ.get("amcs", ["II", "III"]):
            for fp in (0.0, 25.0, 50.0, 100.0):
                N2 = {**NZ, "rt_free_pct": fp}
                sb2, _ = _surface_budget(N2, dmm, amc)
                held2 = sum(min(t[2], sb2[0]["runoff_m3"] * t[1]) for t in roof_tank_list(N2))
                levers.append({"lever": "chamber B kept empty in the storm season (% of its volume)", "value": fp, "amc": amc, "rain_mm": dmm,
                               "reservoir_needed_m3": pond_needed(_nz_P(N2, dmm, NZ.get("dur_vol_h", 24.0), amc, res_m3)), "roof_tank_held_m3": held2})
    sb0, ld0 = _surface_budget(NZ, 100.0, "II")
    land = {"lease_m2": lease, "roof_m2": float(NZ["roof_m2"]), "road_m2": ld0["road_m2"], "open_m2": ld0["open_m2"],
            "roof_pct": 100.0 * float(NZ["roof_m2"]) / lease, "road_pct": 100.0 * ld0["road_m2"] / lease, "open_pct": 100.0 * ld0["open_m2"] / lease,
            "reservoir_m3": res_m3, "reservoir_area_m2": res_m3 / res_d if res_d > 0 else None, "reservoir_pct_of_lease": 100.0 * (res_m3 / res_d) / lease if res_d > 0 else None,}
    notes = ["A 24 h storm sets the reservoir volume (the wells take very little during a storm); a 6 h storm sets the peak inflow for inlet and drains.",
             "Return periods come from the GEV distribution fitted by L-moments to the 125 annual maximum days of the IMD 0.25 deg grid (shape 0.13, a heavier tail than Gumbel); the 100-year day is 135 mm. Gumbel was tested and rejected for this record (p = 0.03) and is shown in brackets only for comparison. Above about 125 years the values are extrapolations (the record day is 148.6 mm, 1981) and are a guide only; the daily grid also understates point rain.",
             "Water held on the roof, road and green ground does not leave the lease: it wets surfaces, evaporates, is used by plants or soaks in.",
             "There is no overflow basin: water the reservoir cannot hold would leave the lease. Net zero is judged as a spill of 1 % or less of the water that reaches the reservoir; the exact volume is in the table.",
             "Runoff coefficients: roof 0.95 and tar road 0.90 (after 1 mm wetting), both standard values for hard surfaces; green ground uses the SCS curve number, so its share changes with the storm (about 2 % at 20 mm, 47 % at 100 mm).",
             "A storm given as several days (for example the 212 mm three-day total of October 1991) is spread over its own length: the wells work through it, its peak inflow is for that length, and it has no return period on the 1-day Gumbel curve.",
             "Roof tanks (v1.17.8): the flat buildings have chamber A (pure water, the reserve, filled first and used last) and chamber B (swing, used first). Chamber B is kept empty in the storm season (default September to November, set in the inputs) by using it first from the month before and not refilling it; the space it leaves fills first with the runoff of the flat roofs, so only the rest reaches the reservoir. The credit holds only for a storm inside the storm season and only if the operating rule is kept; the default keeps all of chamber B empty (100 %). Whether the chambers really are low on heavy-rain days is shown in the Risk calendar and drought view.",
             ROOF_LOSS_NOTE,
             "Open-ground curve number and road length are placeholders until measured."]
    return {"rows": rows, "levers": levers, "land": land, "inputs": {k: v for k, v in NZ.items() if k != "wells"}, "notes": notes, "gumbel": GUMBEL, "gev": GEV, "extremes": extremes_table(), "design_T": DESIGN_T}
