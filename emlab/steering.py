# ECGR 3120 project | Geovany Linares
"""Milestone 2. Distributed loop force, torque, and shaft equilibrium in SI units."""

import numpy as np
from scipy.optimize import brentq

from .geometry import Catheter, TipMagnet
from .magnetostatics import loop_segments


def moment_vector(magnet: TipMagnet = None, direction=(0.0, 0.0, 1.0)):
    """Return m = M V n in A m² along the specified direction."""
    if magnet is None:
        magnet = TipMagnet()
    direction = np.asarray(direction, dtype=float)
    norm = np.linalg.norm(direction)
    if norm == 0:
        raise ValueError("The magnet direction must be nonzero.")
    return magnet.moment_magnitude * direction / norm


def equivalent_loop(magnet: TipMagnet = None, tilt=0.0, n_seg=180):
    """Represent a cylindrical magnet by a tilted loop carrying I_eq = M L."""
    if magnet is None:
        magnet = TipMagnet()
    mid, vec = loop_segments(magnet.radius, n_seg=n_seg)
    cosine, sine = np.cos(tilt), np.sin(tilt)
    rotation = np.array([[cosine, 0, sine], [0, 1, 0], [-sine, 0, cosine]])
    return mid @ rotation.T, vec @ rotation.T, magnet.magnetisation * magnet.length


def force_on_loop(seg_mid, seg_vec, current, b_field):
    """Integrate I dl x B around a closed loop for a uniform or callable field."""
    field = b_field(seg_mid) if callable(b_field) else b_field
    return current * np.sum(np.cross(seg_vec, field), axis=0)


def torque_on_loop(seg_mid, seg_vec, current, b_field, origin=(0.0, 0.0, 0.0)):
    """Integrate r x (I dl x B) about the specified origin, in N m."""
    field = b_field(seg_mid) if callable(b_field) else b_field
    segment_forces = current * np.cross(seg_vec, field)
    lever_arms = np.asarray(seg_mid) - np.asarray(origin)
    return np.sum(np.cross(lever_arms, segment_forces), axis=0)


def equilibrium_tilt(commanded, b_magnitude, catheter: Catheter = None):
    """Find the equilibrium bend (rad) for the supplied nonnegative command."""
    if commanded <= 0:
        return 0.0
    if catheter is None:
        catheter = Catheter()
    magnetic_torque_scale = catheter.magnet.moment_magnitude * b_magnitude

    def torque_residual(theta):
        return (catheter.shaft_stiffness * theta
                - magnetic_torque_scale * np.sin(commanded - theta))

    return float(brentq(torque_residual, 0.0, commanded, xtol=1e-12))


def angle_error(commanded, b_magnitude, catheter: Catheter = None):
    """Return commanded minus achieved angle in radians."""
    return commanded - equilibrium_tilt(commanded, b_magnitude, catheter)
