# ECGR 3120 project | Geovany Linares
"""Milestone 1. Magnetic field of the filamentary navigation coils in SI units."""

import numpy as np

from . import constants as C
from .geometry import CoilPair


def loop_segments(radius, centre_z=0.0, n_seg=400):
    """Return the midpoints and directed chords of a circular loop in the xy plane."""
    phi = np.linspace(0.0, 2 * np.pi, n_seg + 1)
    nodes = np.column_stack((radius * np.cos(phi), radius * np.sin(phi),
                             np.full_like(phi, centre_z)))
    nodes[-1] = nodes[0]  # Close the polygon exactly.
    return (nodes[:-1] + nodes[1:]) * 0.5, np.diff(nodes, axis=0)


def biot_savart(points, seg_mid, seg_vec, current):
    """Sum midpoint contributions dl x R / |R|^3 at each observation point (T).

    The filament model has no field value on the conductor. As in the starter
    warm-up, the contribution at a coincident segment midpoint is omitted.
    """
    points = np.atleast_2d(np.asarray(points, dtype=float))
    seg_mid = np.asarray(seg_mid, dtype=float)
    field = np.empty_like(points)
    # Keep the full field map within laptop memory while vectorising every
    # segment in each sum. No Python loop is needed over the wire segments.
    batch_size = max(1, 200_000 // len(seg_mid))
    for start in range(0, len(points), batch_size):
        batch = slice(start, start + batch_size)
        displacement = points[batch, None, :] - seg_mid
        distance = np.linalg.norm(displacement, axis=-1)
        distance[distance < 1e-12] = np.inf
        field[batch] = np.einsum("nsi,ns->ni", np.cross(seg_vec, displacement),
                                 distance ** -3)
    return C.MU0 * current / (4 * np.pi) * field


def coil_pair_field(points, coil: CoilPair = None, n_seg=400):
    """Superpose two coils, each carrying N times the per-turn current."""
    if coil is None:
        coil = CoilPair()
    total = np.zeros((len(np.atleast_2d(points)), 3))
    for centre in coil.centres:
        mid, vec = loop_segments(coil.radius, centre, n_seg)
        total += biot_savart(points, mid, vec, coil.ampere_turns)
    return total


def on_axis_loop_bz(z, radius, current, turns=1):
    """Axial field of one ideal loop using Ulaby Eq. (5.34), in tesla."""
    z = np.asarray(z, dtype=float)
    return C.MU0 * turns * current * radius**2 / (2 * (radius**2 + z**2)**1.5)


def on_axis_pair_bz(z, coil: CoilPair = None):
    """Superpose the closed-form axial field of the two coils, in tesla."""
    if coil is None:
        coil = CoilPair()
    z = np.asarray(z, dtype=float)
    return sum(on_axis_loop_bz(z - centre, coil.radius, coil.current, coil.turns)
               for centre in coil.centres)


def uniformity(field_magnitudes, reference=None):
    """Return the peak-to-peak field span divided by a reference or by the mean."""
    field_magnitudes = np.asarray(field_magnitudes, dtype=float)
    if reference is None:
        reference = np.mean(field_magnitudes)
    return np.ptp(field_magnitudes) / reference


def working_volume_points(half_width=0.050, n=7):
    """Sample the entire working cube including its faces (+/- half_width m)."""
    axis = np.linspace(-half_width, half_width, n)
    grids = np.meshgrid(axis, axis, axis, indexing="ij")
    return np.column_stack([grid.ravel() for grid in grids])
