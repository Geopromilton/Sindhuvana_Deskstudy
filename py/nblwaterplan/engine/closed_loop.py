"""Daily closed-loop water balance for a site where every drop is treated before use.

Port of the one-grade closed loop in NBL-AquaTwin v1.18.0 (core/aquatwin/m7f_drought.py, run_loop,
high-quality standard). The two engines give the same numbers on the same inputs (tests/test_closed_loop.py).

Each day, in this order:
  1. Roof runoff fills the roof chambers; what they cannot hold overflows to the reservoir.
     Green-ground runoff (and road runoff, where the site collects it) goes to the reservoir. The reservoir spills above its size.
  2. Demand (flats, fountain, irrigation) is met with water of one grade. The order of use is
       roof chambers B and the amenity tank -> reservoir -> chamber A (the reserve) ->
       treated wastewater through the membranes (reverse osmosis) -> borewell water through reverse osmosis ->
       outside supply (whatever is still short).
     Rain is treated by ultrafiltration and UV with no reject (an assumption carried over from AquaTwin).
  3. Treated wastewater that would overflow its tank tops up chambers A and B with pure water outside the storm season.
  4. The reservoir loses water by evaporation (none when it is closed) and is drawn down to the recharge wells when it is
     above the level limit.
Reject water (reverse osmosis concentrate) has no use on the site and leaves by tanker.
Nothing here is calibrated: borewell yield, recovery, tank sizes and demand are placeholders until field data replace them.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

EPS = 1e-12


@dataclass(frozen=True)
class Chamber:
    """One roof tank. kind: A pure-water reserve, B swing chamber, M amenity tank."""

    kind: str
    cap_m3: float                       # usable volume
    share: float                        # share of the whole roof that drains to it (0 when chained)
    chain: bool = False                 # takes the overflow of the chamber before it
    monthly_share: tuple[float, ...] | None = None   # share of the capacity usable for top-up, January to December


@dataclass(frozen=True)
class LoopParams:
    chambers: tuple[Chamber, ...]
    reservoir_m3: float
    reservoir_depth_m: float
    evap_mm_per_day: float
    recharge_wells_m3_per_day: float    # draw-down rate to the recharge wells
    treated_tank_m3: float              # treated wastewater held ahead of the membranes
    ro_recovery: float                  # product share of membrane feed (wastewater and borewell)
    borewell_m3_per_day: float          # pumping capacity (raw water)
    borewell_through_ro: bool = True
    pure_topup: bool = True

    def scaled(self, storage_multiplier: float) -> LoopParams:
        k = storage_multiplier
        return LoopParams(
            chambers=tuple(
                Chamber(c.kind, c.cap_m3 * k, c.share, c.chain, c.monthly_share) for c in self.chambers
            ),
            reservoir_m3=self.reservoir_m3 * k,
            reservoir_depth_m=self.reservoir_depth_m,
            evap_mm_per_day=self.evap_mm_per_day,
            recharge_wells_m3_per_day=self.recharge_wells_m3_per_day,
            treated_tank_m3=self.treated_tank_m3 * k,
            ro_recovery=self.ro_recovery,
            borewell_m3_per_day=self.borewell_m3_per_day,
            borewell_through_ro=self.borewell_through_ro,
            pure_topup=self.pure_topup,
        )


@dataclass(frozen=True)
class LoopInputs:
    month: np.ndarray            # 0 to 11
    roof_runoff: np.ndarray      # m3/day
    other_runoff: np.ndarray     # road and green ground, m3/day
    demand: np.ndarray           # flats + fountain + irrigation, m3/day
    wastewater: np.ndarray       # returned to the plant, m3/day
    level_limit: np.ndarray      # highest reservoir content allowed that day, m3


@dataclass
class LoopResult:
    daily: dict[str, np.ndarray] = field(default_factory=dict)
    totals: dict[str, float] = field(default_factory=dict)


def simulate(inp: LoopInputs, par: LoopParams) -> LoopResult:
    n = len(inp.roof_runoff)
    r = min(max(par.ro_recovery, 0.3), 0.99)
    res = par.reservoir_m3
    res_area = res / par.reservoir_depth_m if par.reservoir_depth_m > 0 else 0.0
    tank_cap = par.treated_tank_m3
    ch = par.chambers
    nc = len(ch)
    caps = [c.cap_m3 for c in ch]
    capm = [[c.cap_m3 * (c.monthly_share[m] if c.monthly_share else 1.0) for m in range(12)] for c in ch]
    swing_first = [j for j in range(nc) if ch[j].kind != "A"]
    reserve = [j for j in range(nc) if ch[j].kind == "A"]
    topup_idx = [j for k in ("A", "B") for j in range(nc) if ch[j].kind == k]
    topup_on = par.pure_topup and bool(topup_idx)

    tv = [0.0] * nc          # water in each chamber
    tp = [0.0] * nc          # pure-water part of it
    V = 0.0                  # reservoir
    Ts = 0.0                 # treated wastewater tank

    out = {k: np.zeros(n) for k in (
        "roof_storage", "reservoir_storage", "treated_storage", "unmet", "pumped", "concentrate",
        "rain_used", "reuse_used", "borewell_used", "spill", "recharge", "evaporation", "wastewater_overflow", "topup_pure")}

    def draw(need: float, idx: list[int]) -> tuple[float, float]:
        taken = pure = 0.0
        for j in idx:
            if need <= 1e-15:
                break
            d = min(tv[j], need)
            if d > 0:
                pj = tp[j] * d / tv[j]
                tp[j] -= pj
                pure += pj
                tv[j] -= d
                need -= d
                taken += d
        return taken, pure

    for i in range(n):
        m = int(inp.month[i])
        rr_roof = float(inp.roof_runoff[i])

        # 1. roof chambers, then the reservoir
        overflow = carry = used_share = 0.0
        for j in range(nc):
            if ch[j].chain:
                inflow = carry
            else:
                overflow += carry
                inflow = rr_roof * ch[j].share
                used_share += ch[j].share
            a = min(max(caps[j] - tv[j], 0.0), inflow)
            tv[j] += a
            carry = inflow - a
        overflow += carry + rr_roof * max(1.0 - used_share, 0.0)
        V += overflow + float(inp.other_runoff[i])
        if V > res:
            out["spill"][i] = V - res
            V = res
        Ts += float(inp.wastewater[i])
        bw_av = par.borewell_m3_per_day

        # 2. demand, one grade
        D = float(inp.demand[i])
        need = D
        t, pt = draw(need, swing_first)
        need -= t
        from_res = min(V, need)
        V -= from_res
        need -= from_res
        t2, pt2 = draw(need, reserve)
        need -= t2
        pt += pt2
        rain_used = D - need - pt

        feed = min(Ts, need / r) if need > EPS else 0.0
        pure_ww = feed * r
        conc = feed - pure_ww
        Ts -= feed
        need -= pure_ww

        if par.borewell_through_ro:
            raw = min(need / r, bw_av) if need > EPS else 0.0
            pure_bw = raw * r
            conc_bw = raw - pure_bw
        else:
            raw = min(max(need, 0.0), bw_av)
            pure_bw, conc_bw = raw, 0.0
        need -= pure_bw
        unmet = max(need, 0.0)
        concentrate = conc + conc_bw

        # 3. pure-water top-up of chambers A and B from treated wastewater that would overflow
        top_pure = 0.0
        if topup_on:
            avail = Ts - tank_cap
            if avail > 1e-9:
                space = sum(max(capm[j][m] - tv[j], 0.0) for j in topup_idx)
                if space > 1e-9:
                    top_feed = min(avail, space / r)
                    top_pure = top_feed * r
                    concentrate += top_feed - top_pure
                    Ts -= top_feed
                    rest = top_pure
                    for j in topup_idx:
                        if rest <= 1e-12:
                            break
                        a = min(max(capm[j][m] - tv[j], 0.0), rest)
                        tv[j] += a
                        tp[j] += a
                        rest -= a

        # 4. evaporation and draw-down
        ev = min(par.evap_mm_per_day * res_area * min(max(V / res, 0.0), 1.0) / 1000.0, V) if res > 0 else 0.0
        V -= ev
        excess = V - float(inp.level_limit[i])
        if excess > 0:
            d = min(excess, par.recharge_wells_m3_per_day)
            V -= d
            out["recharge"][i] = d
        over = max(Ts - tank_cap, 0.0)
        Ts -= over

        out["roof_storage"][i] = sum(tv)
        out["reservoir_storage"][i] = V
        out["treated_storage"][i] = Ts
        out["unmet"][i] = unmet
        out["pumped"][i] = raw
        out["concentrate"][i] = concentrate
        out["rain_used"][i] = rain_used
        out["reuse_used"][i] = pure_ww + pt
        out["borewell_used"][i] = pure_bw
        out["evaporation"][i] = ev
        out["wastewater_overflow"][i] = over
        out["topup_pure"][i] = top_pure

    return LoopResult(daily=out)
