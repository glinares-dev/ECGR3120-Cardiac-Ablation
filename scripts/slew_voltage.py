# ECGR 3120 project | Geovany Linares
"""Bonus: estimate winding inductance and end-of-ramp voltage in the course model.

Run from the project root with: python scripts/slew_voltage.py
"""

import json

import numpy as np
from scipy.integrate import quad

from _bootstrap import ROOT
from emlab import constants as C
from emlab.geometry import CoilPair
from emlab.magnetostatics import on_axis_pair_bz
from emlab.thermal import coil_resistance, force_between_coils


def winding_inductance(coil, fill_fraction=1.0):
    """Wheeler's multilayer approximation. Inputs in SI, output in H.

    Eq. (1), H. A. Wheeler, "Simple Inductance Formulas for Radio Coils,"
    Proc. IRE 16 (1928), pp. 1398–1400. The empirical coefficient assumes
    inches for radius, axial winding length and radial winding depth, and
    microhenries for inductance. Use the same square pack assumed in M3.
    """
    inches_to_m = 0.0254
    side_m = np.sqrt(coil.turns * coil.wire_area / fill_fraction)
    radius_in = coil.radius / inches_to_m
    side_in = side_m / inches_to_m
    denominator = 6 * radius_in + 9 * side_in + 10 * side_in
    return 1e-6 * 0.8 * radius_in**2 * coil.turns**2 / denominator


def mutual_inductance(coil, separation):
    """Neumann integral for equally oriented coaxial filament bundles, in H.

    The two azimuthal integrals reduce by rotational symmetry to a single
    integral over the angle between two current elements.
    """
    r = coil.radius

    def angular_factor(phi):
        distance = np.sqrt(separation**2 + 2 * r**2 * (1 - np.cos(phi)))
        return np.cos(phi) / distance

    integral, _ = quad(angular_factor, 0, 2 * np.pi, epsabs=1e-11)
    return 0.5 * C.MU0 * coil.turns**2 * r**2 * integral


def main():
    coil = CoilPair()
    rise_time = 0.100
    self_l = winding_inductance(coil)
    lower_fill_l = winding_inductance(coil, 0.75)
    mutual_m = mutual_inductance(coil, coil.separation)
    resistance = coil_resistance(coil)
    series_l = 2 * (self_l + mutual_m)
    baseline_field = float(on_axis_pair_bz(0.0, coil))

    # The magnetic-coenergy derivative provides an independent check against M3.
    delta = 1e-5
    m_minus = mutual_inductance(coil, coil.separation - delta)
    m_plus = mutual_inductance(coil, coil.separation + delta)
    attractive_force = -coil.current**2 * (m_plus - m_minus) / (2 * delta)
    direct_force = force_between_coils(coil)

    ramps = []
    for target_mt in (40, 80, 160):
        end_current = coil.current * target_mt * 1e-3 / baseline_field
        rate = end_current / rise_time
        ramp_term = series_l * rate
        resistive_term = 2 * resistance * end_current
        ramps.append({
            "target_field_mT": target_mt,
            "end_current_A": end_current,
            "current_rate_A_per_s": rate,
            "peak_isolated_coil_voltage_V": self_l * rate + resistance * end_current,
            "pair_inductive_voltage_V": ramp_term,
            "pair_end_resistive_voltage_V": resistive_term,
            "series_aiding_pair_peak_voltage_V": ramp_term + resistive_term,
            "pair_peak_voltage_V_at_assumed_75_percent_fill": (
                2 * (lower_fill_l + mutual_m) * rate + resistive_term
            ),
            "per_coil_peak_with_other_coil_ramping_V": (ramp_term + resistive_term) / 2,
            "series_pair_end_magnetic_energy_J": 0.5 * series_l * end_current**2,
        })

    output = {
        "ramp_duration_s": rise_time,
        "mean_radius_m": coil.radius,
        "square_pack_side_m_at_unit_fill": np.sqrt(coil.turns * coil.wire_area),
        "single_coil_dc_resistance_ohm": resistance,
        "wheeler_single_coil_inductance_H": self_l,
        "single_coil_inductance_H_at_assumed_75_percent_fill": lower_fill_l,
        "square_pack_side_m_at_assumed_75_percent_fill": np.sqrt(coil.turns * coil.wire_area / 0.75),
        "mutual_inductance_H": mutual_m,
        "series_aiding_pair_inductance_H": series_l,
        "coenergy_check_force_N": attractive_force,
        "lorentz_force_N": direct_force,
        "coenergy_lorentz_relative_difference": abs(attractive_force / direct_force - 1),
        "ramps_from_zero": ramps,
        "assumptions": "Air core. Ideal linear ramps. Square winding pack. Pair mutual inductance uses thin mean-radius loops. Copper resistance fixed. Leads, eddy currents and supply losses omitted.",
    }
    dest = ROOT / "results" / "slew_voltage.json"
    dest.parent.mkdir(exist_ok=True)
    dest.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    for row in ramps:
        print(f"{row['target_field_mT']:3d} mT: {row['end_current_A']:.2f} A, "
              f"{row['series_aiding_pair_peak_voltage_V']:.2f} V across the pair")
    print(dest)


if __name__ == "__main__":
    main()
