# ECGR 3120 project | Geovany Linares
"""Reproduce the coil-budget validation and cross-section trade in the report."""

import json
from dataclasses import replace

import numpy as np
from scipy.integrate import quad

from _bootstrap import ROOT
from emlab import constants as C
from emlab import thermal as th
from emlab.geometry import CoilPair


def continuous_loop_attraction(coil):
    """Azimuthal quadrature of the axial Lorentz force on two exact circular loops.

    Integrating over the common rotation contributes 2*pi. The remaining
    angle is the difference between the two current elements' azimuths.
    """
    a, d = coil.radius, coil.separation

    def angular_factor(phi):
        distance_sq = d**2 + 2 * a**2 * (1 - np.cos(phi))
        return np.cos(phi) / distance_sq**1.5

    integral, _ = quad(angular_factor, 0, 2 * np.pi, epsabs=1e-11)
    return 0.5 * C.MU0 * coil.ampere_turns**2 * d * a**2 * integral


def main():
    coil = CoilPair()
    force = th.force_between_coils(coil)
    reference = continuous_loop_attraction(coil)
    half_current = replace(coil, current=coil.current / 2)
    exercise = th.wire_resistance(50, np.pi * 0.02**2)
    target_rise = 30.0  # illustrative engineering specification, K
    gauge_trade = []
    for area_mm2 in (50, 100, coil.wire_area * 1e6, 250):
        variant = replace(coil, wire_area=area_mm2 * 1e-6)
        loss = th.coil_dissipation(variant)
        gauge_trade.append({
            "copper_area_mm2": area_mm2,
            "current_density_A_per_mm2": th.current_density(variant) / 1e6,
            "power_per_coil_W": loss,
            "still_air_rise_K": th.temperature_rise(variant),
            "h_for_target_rise_W_per_m2_K": loss / (target_rise * th.convective_area(variant)),
        })

    values = {
        "wire_length_m": coil.wire_length,
        "resistance_per_coil_ohm": th.coil_resistance(coil),
        "convective_area_per_coil_m2": th.convective_area(coil),
        "cooling_example_target_rise_K": target_rise,
        "ulaby_4_14_computed_ohm": exercise,
        "ulaby_4_14_printed_ohm": 6.9e-4,
        "ulaby_4_14_relative_difference": abs(exercise / 6.9e-4 - 1),
        "parallel_wire_force_N_per_m": th.force_per_length_parallel_wires(1, 1, 1),
        "polygon_loop_attraction_N": force,
        "continuous_loop_attraction_N": reference,
        "attraction_relative_error": abs(force / reference - 1),
        "force_ratio_200A_to_100A": force / th.force_between_coils(half_current),
        "power_ratio_200A_to_100A": th.coil_dissipation(coil) / th.coil_dissipation(half_current),
        "gauge_trade_at_baseline_current": gauge_trade,
    }
    dest = ROOT / "results" / "budget_validation.json"
    dest.parent.mkdir(exist_ok=True)
    dest.write_text(json.dumps(values, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(dest)


if __name__ == "__main__":
    main()
