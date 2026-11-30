# ECGR 3120 project | Geovany Linares
"""Milestone 3. Electrical dissipation, cooling and mounting loads for the coil pair.

All dimensions are in SI units. Resistance and heat are per coil. The force
is the axial load on one coil from the other, positive for attraction.
"""

import numpy as np

from . import constants as C
from .geometry import CoilPair
from .magnetostatics import biot_savart, loop_segments


def wire_resistance(length, area, sigma=C.SIGMA_COPPER):
    """Resistance of a uniform conductor, R = length / (conductivity * area)."""
    return length / (sigma * area)


def coil_resistance(coil: CoilPair = None, sigma=C.SIGMA_COPPER):
    """DC resistance in ohms for all turns of one series winding."""
    if coil is None:
        coil = CoilPair()
    return wire_resistance(coil.wire_length, coil.wire_area, sigma)


def coil_dissipation(coil: CoilPair = None, sigma=C.SIGMA_COPPER):
    """Joule loss in watts in one winding at its per-turn current."""
    if coil is None:
        coil = CoilPair()
    return coil.current**2 * coil_resistance(coil, sigma)


def current_density(coil: CoilPair = None):
    """Average conductor current density, in A/m²."""
    if coil is None:
        coil = CoilPair()
    return coil.current / coil.wire_area


def force_between_coils(coil: CoilPair = None, n_seg=720):
    """Integrate NI dl × B around the upper coil. Return attraction in newtons."""
    if coil is None:
        coil = CoilPair()
    lower_z, upper_z = coil.centres
    lower_mid, lower_dl = loop_segments(coil.radius, lower_z, n_seg)
    upper_mid, upper_dl = loop_segments(coil.radius, upper_z, n_seg)
    field_at_upper = biot_savart(upper_mid, lower_mid, lower_dl, coil.ampere_turns)
    force = coil.ampere_turns * np.sum(np.cross(upper_dl, field_at_upper), axis=0)
    return float(-force[2])


def force_per_length_parallel_wires(current_1, current_2, separation):
    """Attraction per unit length for ideal long parallel wires (N/m)."""
    return C.MU0 * current_1 * current_2 / (2 * np.pi * separation)


def convective_area(coil: CoilPair = None):
    """External area of the square-section toroidal winding bundle, in m²."""
    if coil is None:
        coil = CoilPair()
    bundle_side = np.sqrt(coil.turns * coil.wire_area)
    return 2 * np.pi * coil.radius * 4 * bundle_side


def temperature_rise(coil: CoilPair = None, h=C.H_FREE_CONVECTION):
    """Lumped steady temperature rise P/(h A) in kelvin at constant resistance."""
    if coil is None:
        coil = CoilPair()
    return coil_dissipation(coil) / (h * convective_area(coil))
