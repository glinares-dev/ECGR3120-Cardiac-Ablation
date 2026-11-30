# ECGR 3120 project | Geovany Linares
"""Render the grid-refinement and field-decision figures used in the report."""

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from _bootstrap import FIGDIR, ROOT
from emlab import conduction, thermal
from emlab.geometry import AblationSettings, CoilPair


INK = "#20323C"
BLUE = "#184C76"
GREEN = "#007568"
ORANGE = "#9B4A18"
GRID = "#DFE5E6"


def refinement_figure(study):
    mesh = sorted(study["meshes"], key=lambda row: row["spacing_mm"])
    spacing = np.array([row["spacing_mm"] for row in mesh])
    resistance = np.array([row["resistance_ohm"] for row in mesh])
    errors = [row["resistance_error_percent"] for row in mesh]
    exact = study["closed_form_ohm"]
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.85), layout="constrained")
    left, right = axes
    left.axhline(exact, ls=(0, (3, 2)), lw=1.5, color=GREEN)
    left.text(0.335, exact - 0.36, f"Analytic {exact:.2f} Ω", ha="right", va="top",
              color=GREEN, fontsize=9)
    left.plot(spacing, resistance, "o-", color=BLUE, lw=1.7, ms=5)
    left.set_ylim(59.2, 71.4)
    left.set_ylabel("Impedance (Ω)")
    right.plot(spacing, errors, "o-", color=BLUE, lw=1.7, ms=5)
    for h, error in zip(spacing, errors):
        offset = (-1, 6)
        right.annotate(f"{error:.2f}%", (h, error), xytext=offset,
                       textcoords="offset points", ha="center", fontsize=8.1)
    right.set_ylim(0, 17.5)
    right.set_ylabel("Relative error (%)")
    for ax in axes:
        ax.set_xlim(0.06, 0.36)
        ax.set_xticks([0.08, 0.16, 0.24, 0.32])
        ax.set_xlabel("Cell width h (mm)")
        ax.grid(axis="y", color=GRID, lw=0.7)
        ax.set_axisbelow(True)
    fig.savefig(FIGDIR / "grid_refinement.png", dpi=260)
    plt.close(fig)


def design_figure(study):
    rows = sorted(study["by_field"], key=lambda row: row["field_mT"])
    target = 320
    fig = plt.figure(figsize=(7.1, 2.85))
    fig.subplots_adjust(left=0.12, right=0.98, bottom=0.23, top=0.80, wspace=0.09)
    axes = fig.subplots(1, 2, gridspec_kw={"width_ratios": [2.65, 1.13]})
    plot, costs = axes
    plot.axvline(target, ls=(0, (4, 2)), lw=1.4, color=ORANGE)
    plot.text(target, 1.06, f"Target {target} mm³", transform=plot.get_xaxis_transform(),
              ha="center", color=ORANGE, fontsize=9)
    positions = np.arange(len(rows))[::-1]
    for y, row in zip(positions, rows):
        minimum = row["minimum_baseline_proxy_mm3"]
        error = row["largest_absolute_mesh_change_mm3"]
        color = GREEN if minimum - error >= target else BLUE
        plot.errorbar(minimum, y, xerr=error, fmt="o", color=color, capsize=4,
                      markersize=6, lw=1.8)
        plot.annotate(f"{minimum:.1f}", (minimum, y), xytext=(0, 6),
                      textcoords="offset points", ha="center", va="bottom",
                      fontsize=8.5, color=color)
        # Match the supplied M5 driver's rounded centre-field calibration.
        coil = CoilPair(current=CoilPair().current * row["field_mT"] / 79.6)
        power = thermal.coil_dissipation(coil) / 1000
        force = thermal.force_between_coils(coil, n_seg=240)
        costs.text(0.26, y, f"{power:.2f} kW", va="center", ha="center", fontsize=10)
        costs.text(0.78, y, f"{force:,.0f} N", va="center", ha="center", fontsize=10)
    costs.text(0.26, 1.06, "Loss / coil", transform=costs.transAxes,
               ha="center", fontsize=9, weight="bold")
    costs.text(0.78, 1.06, "Axial load", transform=costs.transAxes,
               ha="center", fontsize=9, weight="bold")
    costs.set_xlim(0, 1)
    costs.set_axis_off()
    for ax in axes:
        ax.set_ylim(-0.5, 2.52)
    plot.set_xlim(236, 366)
    plot.set_xticks([240, 270, 300, 330, 360])
    plot.set_yticks(positions, [f"{row['field_mT']} mT" for row in rows])
    plot.set_xlabel("Minimum proxy volume across five commands (mm³)")
    plot.grid(axis="x", color=GRID, lw=0.7)
    plot.set_axisbelow(True)
    fig.text(0.12, 0.025, "Bars show the largest 12-to-24-cell mesh change at each field.",
             color=INK, fontsize=8.5)
    fig.savefig(FIGDIR / "design_comparison.png", dpi=260)
    plt.close(fig)


def tissue_figure():
    depths_mm = np.linspace(0, 4, 17)
    resistance, tissue_share, volume = [], [], []
    for depth_mm in depths_mm:
        settings = AblationSettings(depth=depth_mm / 1000, cells_per_tip_radius=12)
        output = conduction.solve(settings)
        resistance.append(output["impedance"])
        tissue_share.append(100 * output["fraction_myocardium"])
        volume.append(1e9 * output["lesion_volume"])
        if depth_mm == 2:
            grid = output["grid"]
            density = conduction.power_density(output["v"], output["sigma"], grid, settings)
            metal = conduction.electrode_mask(grid, settings)
            r_mm = 1000 * grid["r"]
            z_mm = 1000 * grid["z"]
            r_mask, z_mask = r_mm < 8, np.abs(z_mm) < 8
            tissue_density = np.ma.masked_where(metal, density)[np.ix_(r_mask, z_mask)]
            plotted_density = np.ma.concatenate([tissue_density[::-1], tissue_density]).T
            signed_r = np.concatenate([-r_mm[r_mask][::-1], r_mm[r_mask]])
            plotted_z = z_mm[z_mask]

    fig, axes = plt.subplots(2, 2, figsize=(7.3, 4.15), layout="constrained")
    fig.get_layout_engine().set(w_pad=0.04, h_pad=0.02, hspace=0.10, wspace=0.09)
    map_ax, imp_ax, share_ax, vol_ax = axes.flat
    im = map_ax.pcolormesh(signed_r, plotted_z, np.ma.log10(plotted_density),
                           vmin=4, vmax=8, shading="auto", cmap="Blues")
    map_ax.axhline(0, lw=0.9, color=ORANGE, ls="--")
    map_ax.add_patch(plt.Circle((0, 0), 2, facecolor="white", edgecolor=INK, lw=0.8))
    map_ax.set_aspect("equal")
    map_ax.set_xticks([-6, 0, 6])
    map_ax.set_yticks([-6, 0, 6])
    map_ax.set_ylabel("z (mm)")
    map_ax.set_xlabel("Lateral position (mm)")
    map_ax.text(-7.3, 5.7, "Blood", fontsize=7.5, color=INK)
    map_ax.text(-7.3, -6.7, "Tissue", fontsize=7.5, color=INK)
    bar = fig.colorbar(im, ax=map_ax, shrink=0.8, ticks=[4, 6, 8], pad=0.02)
    bar.ax.set_yticklabels(["10⁴", "10⁶", "10⁸"])
    bar.ax.set_ylabel("W/m³", fontsize=8)
    bar.ax.tick_params(labelsize=7.8)
    map_ax.set_title("Power density at 2 mm depth", fontsize=9.1)
    for ax, values, ylabel, color in (
        (imp_ax, resistance, "Impedance (Ω)", BLUE),
        (share_ax, tissue_share, "Power in tissue (%)", ORANGE),
        (vol_ax, volume, "Proxy volume (mm³)", GREEN),
    ):
        ax.plot(depths_mm, values, ".-", color=color, ms=4.0, lw=1.6)
        ax.set_xlabel("Contact depth (mm)")
        ax.set_ylabel(ylabel)
        ax.set_xticks(np.arange(5))
        ax.grid(axis="y", lw=0.65, color=GRID)
        ax.set_axisbelow(True)
    fig.savefig(FIGDIR / "tissue_report.png", dpi=260)
    plt.close(fig)


def main():
    data = json.loads((ROOT / "results" / "grid_validation.json").read_text(encoding="utf-8"))
    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 9.5,
                         "axes.labelsize": 9.5, "xtick.labelsize": 8.5,
                         "ytick.labelsize": 8.5, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.edgecolor": "#8B979C",
                         "text.color": INK, "axes.labelcolor": INK}):
        refinement_figure(data["centered_interface"])
        design_figure(data["steering_mesh_study"])
        tissue_figure()


if __name__ == "__main__":
    main()
