# Sindhuvana Water Story

Interactive website built from the **Sindhuvana Water Planning Desk Study v5.0** (Nature Based Living, December 2026).

It tells how water at the 468-home Sindhuvana campus (Sidlaghatta Taluk, Karnataka) is caught, stored, reused and returned to the ground, using 125 years of daily IMD rainfall (1901–2025), India-WRIS well records and geology, CGWB data and Google Earth Engine satellite analyses.

## Pages
Each top-menu item opens its own page (hash links such as `#reservoir`), starting from an Overview dashboard.

## What is on the site
- Site, land use and irrigation change (Landsat 1995–2025, Dynamic World)
- 125 years of annual rainfall
- **Reservoir simulator**: runs the daily storage balance over 1901–2025 in the browser (volume, draft, storm reserve)
- Case A and Case B water loops
- Borewell yields from India-WRIS and a wells-needed tool
- 100-year storm reserve calendar and the 30 m water-body inventory
- Evidence and provisional register
- **Engine lab (Phase 2)**: NBL-WaterPlan (`closed_loop`, `rain_outlook`, `metrics`) and NBL-AquaTwin (`m7e_storm`, `m7f_drought`) run in the browser through Pyodide: supply cases A/B/C, storms and the monthly risk calendar, next-decade rain futures

## Run locally
The page loads its data with `fetch`, so serve the folder instead of opening the file directly:

```bash
python -m http.server 8000
# then open http://localhost:8000
```

## Files
| Path | Content |
|---|---|
| `index.html` | The page (HTML, CSS and JavaScript in one file) |
| `data/site.json` | Rainfall, satellite, yield, reservoir and water-body data |
| `data/inflow.json` | Daily collectable runoff 1901–2025 (m³/day) for the simulator |
| `data/rain_daily.csv` | IMD daily rain at the site, 1901–2025 (engine input) |
| `data/need_curve.json` | AquaTwin storage-need curve for this layout (precomputed with `m7f_drought.need_curve`) |
| `py/` | Copies of the NBL engines, a small `aquatwin/common.py` shim, and `sv_lab.py`, which drives them |
| `img/` | Parcel image, indicative siting, lineament map and the overview concept image |

This is a desk study before field work. Values change with season, rain year and test results; items marked *Provisional* are confirmed in Phase 1.
