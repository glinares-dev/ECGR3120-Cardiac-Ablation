# ECGR 3120 project | Geovany Linares
"""Reproduce the convergence and torque-design numbers used in the report."""

import json

import numpy as np

from _bootstrap import ROOT
from emlab import magnetostatics as ms
from emlab import steering as st
from emlab.geometry import Catheter, CoilPair


def main():
    coil, catheter = CoilPair(), Catheter()
    z = np.linspace(-0.12, 0.12, 241)
    points = np.column_stack((np.zeros_like(z), np.zeros_like(z), z))
    reference = ms.on_axis_loop_bz(z, coil.radius, coil.current, coil.turns)
    probe = np.argmin(np.abs(z - 0.1))
    convergence = []
    for n_seg in (24, 48, 96, 192, 384, 768):
        mid, vec = ms.loop_segments(coil.radius, n_seg=n_seg)
        field = ms.biot_savart(points, mid, vec, coil.ampere_turns)
        error = np.abs(field[:, 2] / reference - 1)
        convergence.append({
            "segments": n_seg,
            "max_relative_error_percent": 100 * float(np.max(error)),
            "relative_error_at_z_100mm_percent": 100 * float(error[probe]),
        })

    b0 = float(ms.on_axis_pair_bz(0.0, coil))
    b0_numeric = float(ms.coil_pair_field([0, 0, 0], coil, n_seg=720)[0, 2])
    cube = ms.working_volume_points(0.05, 7)
    cube_field = ms.coil_pair_field(cube, coil, n_seg=400)
    cube_mag = np.linalg.norm(cube_field, axis=1)
    axis = np.linspace(-0.05, 0.05, 101)
    axial_span = ms.uniformity(ms.on_axis_pair_bz(axis, coil), b0)
    coil_span = ms.uniformity(ms.on_axis_loop_bz(axis, coil.radius, coil.ampere_turns),
                              ms.on_axis_loop_bz(0, coil.radius, coil.ampere_turns))

    # Verify the vector torque, not just its absolute value.
    tilt = 0.5
    mid, vec, current = st.equivalent_loop(catheter.magnet, tilt, n_seg=720)
    b_test = np.array([0.0, 0.0, 0.0796])
    torque = st.torque_on_loop(mid, vec, current, b_test)
    direction = (np.sin(tilt), 0.0, np.cos(tilt))
    theory = np.cross(st.moment_vector(catheter.magnet, direction), b_test)
    torque_error = np.linalg.norm(torque - theory) / np.linalg.norm(theory)

    # Invert the equilibrium for a specified working point in the classroom model.
    command, goal = np.deg2rad([60, 40])
    sine_error = np.sin(command - goal)
    moment, stiffness = catheter.magnet.moment_magnitude, catheter.shaft_stiffness
    required_b = stiffness * goal / (moment * sine_error)
    required_k = moment * b0 * sine_error / goal
    required_m = stiffness * goal / (b0 * sine_error)

    data = {
        "M1": {
            "centre_numeric_mT_720_segments": 1e3 * b0_numeric,
            "centre_analytic_mT": 1e3 * b0,
            "centre_relative_error_percent": 100 * abs(b0_numeric / b0 - 1),
            "analytic_axis_span_percent_50mm_inclusive": 100 * float(axial_span),
            "single_coil_axis_span_percent_50mm_inclusive": 100 * float(coil_span),
            "cube_span_percent_7x7x7": 100 * float(ms.uniformity(cube_mag, b0)),
            "cube_min_max_mT": [1e3 * float(cube_mag.min()), 1e3 * float(cube_mag.max())],
            "cube_max_angular_deviation_deg": float(np.rad2deg(
                np.max(np.arctan2(np.linalg.norm(cube_field[:, :2], axis=1), cube_field[:, 2])))),
            "convergence_range_m": [-0.12, 0.12],
            "convergence_axial_samples": len(z),
            "convergence": convergence,
        },
        "M2": {
            "uniform_field_force_norm_N": float(np.linalg.norm(st.force_on_loop(mid, vec, current, b_test))),
            "loop_y_torque_mNm": 1e3 * float(torque[1]),
            "dipole_y_torque_mNm": 1e3 * float(theory[1]),
            "torque_vector_relative_error_percent": 100 * float(torque_error),
            "baseline_tilt_deg_at_60deg_command": float(np.rad2deg(st.equilibrium_tilt(command, b0, catheter))),
            "target_deg_at_60deg_command": 40.0,
            "required_field_mT_at_original_stiffness": 1e3 * float(required_b),
            "required_stiffness_mNm_per_rad_at_baseline_field": 1e3 * float(required_k),
            "required_magnet_mAm2_at_baseline_field_and_stiffness": 1e3 * float(required_m),
            "required_magnet_volume_ratio_at_same_magnetisation": float(required_m / moment),
        },
    }
    output = ROOT / "results" / "field_validation.json"
    output.parent.mkdir(exist_ok=True)
    output.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
