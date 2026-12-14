"""Neutron bead form factors from coherent scattering lengths.

Mirrors the X-ray pipeline in `formfactor.py`: the same united-atom groups,
geometry and Debye rotamer average, but each group's weight is a q-independent
scattering length instead of an atomic form factor. Amplitudes are in fm.

Labile hydrogens (on N, O, S) carry the mean scattering length of a site that is
deuterated with probability `u`. pripps stores each bead at u = 0, ½ and 1 and
interpolates F² between them (`exchange_amplitude`), so `u` here is
one of those three, except when measuring that interpolation's error.
"""

import numpy as np

from formfactor import cSAXSparameters
from mapping_aas import pdb_map

# Bound coherent scattering lengths (fm).
# Sears 1992, Neutron News 3:26, https://doi.org/10.1080/10448639208218770
B_COH = {
    "H": -3.7390,
    "D": 6.671,
    "C": 6.6460,
    "N": 9.36,
    "O": 5.803,
    "S": 2.847,
    "SE": 7.970,
    "FE": 9.45,
}

# Heavy atom whose scattering length sets each group's.
HEAVY_ATOM = {
    "C": "C",
    "CH": "C",
    "CH2": "C",
    "CH3": "C",
    "Csp2H": "C",
    "CaromH": "C",
    "N": "N",
    "NH": "N",
    "NH2": "N",
    "NH3": "N",
    "NIV": "N",
    "NHIV": "N",
    "NH2IV": "N",
    "NH3IV": "N",
    "O": "O",
    "O_": "O",
    "Ocarbox": "O",
    "OalcH": "O",
    "OacidH": "O",
    "H2O": "O",
    "S": "S",
    "SH": "S",
    "SE": "SE",
    "FE": "FE",
}

# Groups whose hydrogens exchange with solvent.
LABILE = frozenset({"NH", "NH2", "NH3", "NHIV", "NH2IV", "NH3IV", "OalcH", "OacidH", "SH", "H2O"})

_SAXS = cSAXSparameters()


def hydrogen_length(u):
    """Mean scattering length of an H site deuterated with probability u."""
    return (1.0 - u) * B_COH["H"] + u * B_COH["D"]


def group_hydrogens(group):
    """(number of H, X–H distance in Å) of a united-atom group."""
    p = _SAXS.fj[group]
    return p.h, p.rh


def group_length(group, u):
    """Scattering length of a group at q = 0 (fm)."""
    n, _ = group_hydrogens(group)
    b_h = hydrogen_length(u) if group in LABILE else B_COH["H"]
    return B_COH[HEAVY_ATOM[group]] + n * b_h


def group_amplitude(q, group, u):
    """Orientation-averaged group amplitude, signed by its q = 0 value.

    Same form as `cSAXSparameters.getGroupFormFactor`, with all H placed at one
    distance from the heavy atom. Pepsi-SANS signs it the same way.
    """
    q = np.asarray(q, dtype=float)
    n, rh = group_hydrogens(group)
    b_x = B_COH[HEAVY_ATOM[group]]
    if n == 0:
        return np.full_like(q, b_x)
    b_h = hydrogen_length(u) if group in LABILE else B_COH["H"]
    sinc = np.sinc(q * rh / np.pi)
    squared = b_x**2 + (n * b_h) ** 2 + 2 * n * b_x * b_h * sinc
    return np.sign(b_x + n * b_h) * np.sqrt(np.maximum(squared, 0.0))


def excluded_amplitude(q, group):
    """Displaced-solvent amplitude per unit solvent density (Å³).

    `cSAXSparameters.getDummyAtomsFactorCorr0` with density 1, so that pripps can
    scale it by the scattering-length density of any H2O/D2O mixture.
    """
    q = np.asarray(q, dtype=float)
    v = _SAXS.fj[group].dsv
    s2 = (q / (2 * np.pi)) ** 2
    return v * np.exp(-np.pi * s2 * v ** (2.0 / 3.0))


def bead_amplitude(q, weights, coords, sign):
    """Single-bead amplitude for each conformation, signed by `sign`.

    `weights` has shape (..., n_q, n_atoms) and `coords` (n_conf, n_atoms, 3); the
    result has shape (..., n_q, n_conf). Leading axes share one sinc table per q.
    The sign is explicit because neutron beads, unlike X-ray ones, may have a
    negative total scattering length; pass that of the bead at q = 0.
    """
    q = np.asarray(q, dtype=float)
    weights = np.asarray(weights, dtype=float)
    sign = np.asarray(sign, dtype=float)
    dist = np.sqrt(np.sum((coords[:, :, None, :] - coords[:, None, :, :]) ** 2, axis=-1))
    out = np.empty(weights.shape[:-1] + (len(coords),))
    for i, qi in enumerate(q):
        w = weights[..., i, :]
        pair = np.einsum("...i,...j,cij->...c", w, w, np.sinc(qi * dist / np.pi))
        out[..., i, :] = np.sign(sign)[..., None] * np.sqrt(np.maximum(pair, 0.0))
    return out


def exchange_amplitude(f_h, f_m, f_d, u):
    """Bead amplitude at labile deuteration u, from the beads at u = 0, ½ and 1.

    F² of a bead is close to quadratic in u, F is not (linear interpolation of F
    is up to 9 % off for LYS), so F² is Lagrange-interpolated through the three
    points. The sign at each q is that of the linear mix (1−u)·f_h + u·f_d: it is
    Σb(u) at q = 0 and keeps F continuous in u where the mix crosses zero (F² ≈ 0
    there). pripps evaluates this model.
    """
    l_h = 2 * (u - 0.5) * (u - 1)
    l_m = -4 * u * (u - 1)
    l_d = 2 * u * (u - 0.5)
    squared = l_h * np.square(f_h) + l_m * np.square(f_m) + l_d * np.square(f_d)
    return np.sign((1 - u) * f_h + u * f_d) * np.sqrt(np.maximum(squared, 0.0))


def residue_groups(restype3):
    """United-atom groups of an interior residue: backbone plus side chain.

    Only for the sequence-level checks (labile counts, match point); the bead
    fits use the groups of the pyrosetta pose.
    """
    backbone = [
        pdb_map.mapping.get(f"{restype3}.{a}", g) for a, g in (("N", "NH"), ("CA", "CH"), ("C", "C"), ("O", "O"))
    ]
    side = [
        g
        for k, g in pdb_map.mapping.items()
        if k.startswith(restype3 + ".") and k.split(".")[1] not in ("N", "CA", "C", "O") and k not in _ALT_NAMES
    ]
    return backbone + side


# Aliases in `pdb_map` (ILE.CD, MET.S) that duplicate another key; skipped so they count once.
_ALT_NAMES = frozenset({"ILE.CD", "MET.S"})


def labile_count(groups):
    """Number of exchangeable hydrogens in a list of groups."""
    return sum(group_hydrogens(g)[0] for g in groups if g in LABILE)


def total_length(groups, u):
    """Sum of group scattering lengths (fm)."""
    return sum(group_length(g, u) for g in groups)


def total_volume(groups):
    """Sum of displaced-solvent volumes (Å³)."""
    return sum(_SAXS.fj[g].dsv for g in groups)


# Molecular volume of water (Å³), the same as pripps' WATER_MOLECULAR_VOLUME.
WATER_VOLUME = 29.9


def solvent_density(x_d2o):
    """Scattering-length density of an H2O/D2O mixture (fm/Å³)."""
    b_water = 2 * hydrogen_length(x_d2o) + B_COH["O"]
    return b_water / WATER_VOLUME


def match_point(groups, exchange):
    """D2O fraction where the beads' total length equals the displaced solvent's.

    Labile H deuterate with probability `exchange · x`, as in pripps.
    """
    b0 = total_length(groups, 0.0)
    db = labile_count(groups) * (B_COH["D"] - B_COH["H"]) * exchange
    v = total_volume(groups)
    rho_h = solvent_density(0.0)
    return (b0 - v * rho_h) / (v * (solvent_density(1.0) - rho_h) - db)


def fit_poly6(q, y, sigma=None):
    """Coefficients a0..a6 of a sextic with a0 = y(0) and a1 = 0.

    Linear weighted least squares, so the result is deterministic. `q[0]` must
    be 0; the remaining points carry weights 1/sigma.
    """
    q = np.asarray(q, dtype=float)
    y = np.asarray(y, dtype=float)
    if q[0] != 0.0:
        raise ValueError("q[0] must be 0")
    w = np.ones(len(q) - 1) if sigma is None else 1.0 / np.asarray(sigma, dtype=float)[1:]
    if not np.all(np.isfinite(w)) or np.any(w <= 0):
        raise ValueError("sigma must be positive and finite")
    a0 = y[0]
    design = np.column_stack([q[1:] ** k for k in range(2, 7)])
    free, *_ = np.linalg.lstsq(design * w[:, None], (y[1:] - a0) * w, rcond=None)
    return np.array([a0, 0.0, *free])
