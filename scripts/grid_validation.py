# ECGR 3120 project | Geovany Linares
"""Mesh and interface checks for the finite-volume electrode model.

Run from the project folder with python scripts/grid_validation.py.
All solves run serially. The sampled proxy-volume differences are a numerical
sensitivity measure. They do not define a statistical or clinical interval.
"""
import json
from unittest.mock import patch

import numpy as np

from _bootstrap import ROOT
from emlab import conduction, steering
from emlab.geometry import AblationSettings, Catheter, seating_depth


def metrics(settings, check_power=False):
    result = conduction.solve(settings)
    row = {
        "resistance_ohm": float(result["impedance"]),
        "myocardium_power_fraction": float(result["fraction_myocardium"]),
        "proxy_volume_mm3": float(result["lesion_volume"] * 1e9),
    }

    if check_power:
        grid, sigma, potential = result["grid"], result["sigma"], result["v"]
        radial, axial = conduction.face_conductances(sigma, grid)
        radial_drop = potential[:-1] - potential[1:]
        axial_drop = potential[:, :-1] - potential[:, 1:]
        metal = conduction.electrode_mask(grid, settings).astype(float)
        source_current = float(
            (radial * radial_drop * (metal[:-1] - metal[1:])).sum()
            + (axial * axial_drop * (metal[:, :-1] - metal[:, 1:])).sum()
        )
        full_face_power = float((radial * radial_drop**2).sum() + (axial * axial_drop**2).sum())
        row.update(
            full_face_power_W=full_face_power,
            tissue_cell_power_W=float(result["power"]),
            source_flux_current_A=source_current,
            network_balance_relative_error=abs(settings.voltage * source_current / full_face_power - 1),
            tissue_cell_to_full_face_power=float(result["power"]) / full_face_power,
        )
    return row


def interface_checks():
    base = AblationSettings()
    exact_r = float(conduction.analytic_resistance(base))
    exact_split = base.sigma_myocardium / (base.sigma_myocardium + base.sigma_blood)
    rows = []
    for n in (6, 12, 18, 24):
        settings = AblationSettings(cells_per_tip_radius=n)
        row = metrics(settings, check_power=True)
        row.update(cells_per_radius=n, spacing_mm=1e3 * settings.cell_size,
                   resistance_error_percent=100 * (row["resistance_ohm"] / exact_r - 1),
                   power_split_error_percentage_points=100 * (row["myocardium_power_fraction"] - exact_split))
        rows.append(row)
    r6, r12, _, r24 = [row["resistance_ohm"] for row in rows]
    richardson = 2 * r24 - r12
    return {
        "closed_form_ohm": exact_r, "closed_form_myocardium_fraction": exact_split,
        "meshes": rows,
        "order_from_exact_6_to_12": float(np.log2(abs((r6 - exact_r) / (r12 - exact_r)))),
        "order_from_exact_12_to_24": float(np.log2(abs((r12 - exact_r) / (r24 - exact_r)))),
        "first_order_extrapolated_ohm": richardson,
        "extrapolated_error_percent": 100 * (richardson / exact_r - 1),
    }


def arithmetic_mean(a, b):
    return (a + b) / 2.0


def averaging_comparison():
    rows = []
    # Change only the face averaging rule for an entire solve, including the
    # power reconstruction, and restore it before computing the next case.
    for depth_mm in (2.0, 0.75):
        settings = AblationSettings(depth=depth_mm / 1000, cells_per_tip_radius=12)
        harmonic = metrics(settings)
        with patch.object(conduction, "harmonic_mean", arithmetic_mean):
            arithmetic = metrics(settings)
        rows.append({"depth_mm": depth_mm, "harmonic": harmonic, "arithmetic": arithmetic})
    return rows


def steering_mesh_study():
    catheter = Catheter()
    rows = []
    for field_mt in (40, 80, 160):
        for command_deg in (15, 30, 45, 60, 75):
            command = np.deg2rad(command_deg)
            achieved = steering.equilibrium_tilt(command, field_mt / 1000, catheter)
            depth = float(seating_depth(command - achieved))
            proxy = {}
            for n in (12, 24):
                result = metrics(AblationSettings(depth=depth, cells_per_tip_radius=n))
                proxy[str(n)] = result["proxy_volume_mm3"]
            rows.append({
                "field_mT": field_mt, "command_deg": command_deg,
                "achieved_tilt_deg": float(np.rad2deg(achieved)),
                "depth_mm": depth * 1000, "proxy_volume_mm3_by_cells_per_radius": proxy,
                "fine_minus_baseline_mm3": proxy["24"] - proxy["12"],
            })
    summaries = []
    for field_mt in (40, 80, 160):
        values = [row for row in rows if row["field_mT"] == field_mt]
        largest_change = max(abs(row["fine_minus_baseline_mm3"]) for row in values)
        baseline_min = min(row["proxy_volume_mm3_by_cells_per_radius"]["12"] for row in values)
        fine_min = min(row["proxy_volume_mm3_by_cells_per_radius"]["24"] for row in values)
        summaries.append({
            "field_mT": field_mt, "minimum_baseline_proxy_mm3": baseline_min,
            "minimum_fine_proxy_mm3": fine_min,
            "largest_absolute_mesh_change_mm3": largest_change,
            "baseline_minimum_less_mesh_change_mm3": baseline_min - largest_change,
        })
    return {"cases": rows, "by_field": summaries}


def main():
    results = {
        "centered_interface": interface_checks(),
        "arithmetic_vs_harmonic_12_cells": averaging_comparison(),
        "steering_mesh_study": steering_mesh_study(),
    }
    path = ROOT / "results" / "grid_validation.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Validation data written to {path.relative_to(ROOT)}")
    print("Centered resistance (ohm)")
    for row in results["centered_interface"]["meshes"]:
        print(f"  {row['cells_per_radius']:2d} cells/radius   {row['resistance_ohm']:.5f}")
    for field in results["steering_mesh_study"]["by_field"]:
        print(f"  {field['field_mT']:3d} mT   baseline minimum {field['minimum_baseline_proxy_mm3']:.2f} mm^3"
              f"   largest mesh change {field['largest_absolute_mesh_change_mm3']:.2f} mm^3")


if __name__ == "__main__":
    main()
