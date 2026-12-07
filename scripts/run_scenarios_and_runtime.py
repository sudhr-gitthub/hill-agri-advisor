"""Generate scenario_report.md (4 locations) and measure module runtimes in runtime.json."""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

import config
from src.services.advisory import run_advisory


def main() -> int:
    scenarios = [
        ("coimbatore", {"N": 80, "P": 45, "K": 40, "ph": 6.7, "slope_deg": 2.0}),
        ("coonoor", {"N": 95, "P": 55, "K": 85, "ph": 5.4, "slope_deg": 16.0}),
        ("ooty", {"N": 100, "P": 110, "K": 110, "ph": 5.8, "slope_deg": 18.0}),
        ("kodaikanal", {"N": 90, "P": 65, "K": 80, "ph": 5.9, "slope_deg": 14.0}),
    ]

    lines = [
        "# Scenario Demonstration Report (Coimbatore, Coonoor, Ooty, Kodaikanal)",
        "",
    ]
    for loc_id, kw in scenarios:
        adv = run_advisory(location_id=loc_id, **kw)
        p = adv["plot"]
        f = adv["fertilizer"]
        lines.append(
            f"## {p['location_name']} ({p['elevation_m']} m, {p['slope_deg']} deg {p['slope_class']})"
        )
        lines.append(f"- **Soil Input:** N={kw['N']}, P={kw['P']}, K={kw['K']}, pH={kw['ph']}")
        lines.append(
            f"- **Weather Source:** {adv['data_quality']['weather_source']} "
            f"(stale={adv['data_quality']['weather_stale']}), "
            f"7-day mean temp={adv['weather']['mean_temp_c']} C, "
            f"7-day rain={adv['weather']['rain_7d_mm']} mm"
        )
        lines.append(f"- **Top 3 Crops:** {[(c['crop'], c['probability']) for c in adv['crop']['top3']]}")
        lines.append(
            f"- **Irrigation:** {adv['irrigation']['minutes']} min ({adv['irrigation']['water_mm']} mm, "
            f"{adv['irrigation']['bursts']} burst(s)) — {adv['irrigation']['reason']}"
        )
        lines.append(
            f"- **Fertilizer:** N={f['dose_N_kg_ha']}, P2O5={f['dose_P2O5_kg_ha']}, "
            f"K2O={f['dose_K2O_kg_ha']} kg/ha (Urea={f['urea_kg_ha']}, SSP={f['ssp_kg_ha']}, "
            f"MOP={f['mop_kg_ha']} kg/ha, {f['split_applications']} splits)"
        )
        lines.append(f"- **Alerts ({len(adv['alerts'])}):** {[a['title'] for a in adv['alerts']]}")
        lines.append("- **SHAP Plain-Words Explanation:**")
        for s in adv["explanation"]["sentences"]:
            lines.append(f"  - {s}")
        lines.append("")

    lines.append("## Why Recommendations Differ Across Locations")
    lines.append(
        "Coimbatore (431 m, gentle 2 deg slope) receives warmer plain-land temperatures and a 1-split "
        "fertilizer schedule with low erosion risk."
    )
    lines.append(
        "By contrast, Coonoor (1830 m), Kodaikanal (2085 m), and Ooty (2236 m) experience cooler "
        "elevation-downscaled temperatures and steeper slopes (14-18 deg), shifting crop probabilities "
        "toward cool/hill crops and triggering 2-split fertilizer schedules."
    )
    lines.append(
        "On steep plots or under heavy rain forecasts, the advisory splits irrigation into shorter bursts "
        "or skips irrigation completely to prevent nutrient leaching and topsoil erosion."
    )

    scen_path = config.RESULTS_DIR / "scenario_report.md"
    scen_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Saved {scen_path}")

    runtimes: dict[str, float] = {}
    for name, cmd in [
        ("eda", [sys.executable, "-m", "src.data.eda"]),
        ("rain_model", [sys.executable, "-m", "src.models.rain_model"]),
        ("location_check", [sys.executable, "-m", "src.models.location_check"]),
        ("terrain_effect", [sys.executable, "-m", "src.models.terrain_effect"]),
        ("verify_suite", [sys.executable, "scripts/verify.py"]),
    ]:
        t0 = time.perf_counter()
        subprocess.run(cmd, check=True, capture_output=True)
        runtimes[f"{name}_sec"] = round(time.perf_counter() - t0, 2)

    rt_path = config.RESULTS_DIR / "runtime.json"
    rt_path.write_text(json.dumps(runtimes, indent=2), encoding="utf-8")
    print(f"Saved {rt_path}: {runtimes}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
