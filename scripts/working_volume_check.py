# ECGR 3120 project | Geovany Linares
"""Check the recommendation at the weakest sampled navigation field and adverse angle."""
import json
import numpy as np
from _bootstrap import ROOT
from emlab import magnetostatics as ms, conduction as cd, steering
from emlab.geometry import CoilPair, Catheter, AblationSettings, seating_depth


def main():
    coil = CoilPair()
    pts = ms.working_volume_points(0.050, 7)
    vectors = ms.coil_pair_field(pts, coil, n_seg=720)
    center = ms.on_axis_pair_bz(0.0, coil)
    minimum_ratio = float(np.linalg.norm(vectors, axis=1).min() / center)
    angle_bias = float(np.max(np.arctan2(np.linalg.norm(vectors[:, :2], axis=1), vectors[:, 2])))
    rows = []
    for command_deg in [15, 30, 45, 60, 75]:
        command = np.deg2rad(command_deg)
        actual_angle = steering.equilibrium_tilt(command - angle_bias, .160 * minimum_ratio, Catheter())
        depth = float(seating_depth(command - actual_angle))
        r = cd.solve(AblationSettings(depth=depth))
        rows.append(dict(command_deg=command_deg, reached_deg=float(np.rad2deg(actual_angle)),
                         depth_mm=depth * 1e3, proxy_mm3=r["lesion_volume"] * 1e9))
    data = dict(min_field_ratio=minimum_ratio, adverse_direction_offset_deg=float(np.rad2deg(angle_bias)),
                assumed_center_field_mT=160.0, sample_side_length=7, cases=rows)
    dest = ROOT / 'results' / 'working_volume.json'
    dest.parent.mkdir(exist_ok=True)
    dest.write_text(json.dumps(data, indent=2) + '\n', encoding='utf-8')
    print(f"Weakest magnitude {160 * minimum_ratio:.3f} mT; largest sampled direction offset {np.rad2deg(angle_bias):.5f} deg")
    for row in rows:
        print(f"{row['command_deg']:2d} deg: depth {row['depth_mm']:.4f} mm; proxy {row['proxy_mm3']:.2f} mm^3")


if __name__ == "__main__":
    main()
