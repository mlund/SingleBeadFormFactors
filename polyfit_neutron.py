"""Neutron bead polynomials for pripps (issue #26), plus X-ray heme beads.

Writes, under form-factors/:
- poly_amino_acid_neutron.yaml: residues, HEM, HEP and H2O, `radiation: neutron`.
  Beads with labile H store u = 0, ½ and 1 as `!Exchange`;
  `excluded_solvent` is per unit solvent density (Å³), scaled in pripps.
- neutron_interp_error.csv: per bead, the worst error of pripps' interpolation in u
  (fitted polynomials, `neutron.exchange_amplitude`) against the exact pipeline at
  U_CHECK, and of the polynomial fit itself; both relative to max |Σb|.
- heme_xray.yaml, heme_xray_combined.yaml: X-ray HEM/HEP entries for
  pripps' poly_amino_acid.yaml and poly_amino_acid_combined.yaml.

Run: uv run python polyfit_neutron.py
"""

import csv
from pathlib import Path

import numpy as np

import heme
import neutron as nt
from formfactor import cSAXSparameters
from mapping_aas import amino_acid_radii, map_pyrosetta_atom_names

OUT = Path(__file__).resolve().parent / "form-factors"
XRAY_SOLVENT_DENSITY = cSAXSparameters.MEAN_ELECTRON_DENSITY

# pripps evaluates the polynomials on QRANGE; fit there, with q = 0 first.
QRANGE = (0.0, 0.75)
QFIT = np.linspace(*QRANGE, 51)
# Stored deuterations, then those used only to check the interpolation; 0.378 is
# φ·x_D at the literature protein match point, 0.9 · 0.42 (Jacrot 1976).
U_STORED = (0.0, 0.5, 1.0)
U_CHECK = (0.25, 0.378, 0.75)

_SAXS = cSAXSparameters()


def residue_conformations(restype, db):
    """Groups, coordinates (n_conf, n_atoms, 3) and weights of a residue's rotamers."""
    from rotamer_library import all_atom_coordinates_from_restype, restype_1to3

    coords, names, _, probs = all_atom_coordinates_from_restype(restype, db)
    groups = map_pyrosetta_atom_names(names, restype_1to3[restype])
    groups[4] = None  # OXT: interior residue, as in polyfit.py
    keep = [i for i, g in enumerate(groups) if g is not None]
    return [groups[i] for i in keep], coords[:, keep], probs / probs.sum()


def neutron_curves(groups, coords, probs, q):
    """Rotamer-averaged amplitudes at U_STORED + U_CHECK, then the excluded one, each with its rotamer std."""
    us = U_STORED + U_CHECK
    weights = [np.array([nt.group_amplitude(q, g, u) for g in groups]).T for u in us]
    weights.append(np.array([nt.excluded_amplitude(q, g) for g in groups]).T)
    signs = [nt.total_length(groups, u) for u in us] + [1.0]
    f = nt.bead_amplitude(q, np.array(weights), coords, signs)  # (n_u + 1, n_q, n_conf)
    return f @ probs, f.std(axis=-1)


def xray_curves(groups, coords, probs, q):
    """Rotamer-averaged X-ray vacuum, excluded (ρ = 0.334) and combined amplitudes."""
    vac = np.array([[_SAXS.getFormFactor(qi, g) for g in groups] for qi in q])
    excl = XRAY_SOLVENT_DENSITY * np.array([nt.excluded_amplitude(q, g) for g in groups]).T
    weights = np.array([vac, excl, vac - excl])
    signs = [1.0, 1.0, np.sum(weights[2, 0])]
    f = nt.bead_amplitude(q, weights, coords, signs)
    return f @ probs, f.std(axis=-1)


def fit(q, y, sigma, a0):
    """poly6 anchored at a0; weighted by the rotamer spread when it is resolved."""
    y = np.array(y, dtype=float)
    y[0] = a0
    resolved = np.all(sigma[1:] > 1e-9 * max(abs(a0), 1.0))
    return nt.fit_poly6(q, y, sigma if resolved else None)


def poly(coeff, q):
    return sum(c * q**i for i, c in enumerate(coeff))


def fmt_float(x):
    """Float text with 15 significant digits, with `.0` added so YAML reads it as a float."""
    text = f"{float(x):.15g}"
    return text if any(c in text for c in ".en") else text + ".0"


def fmt_poly(coeff, indent):
    pad = " " * indent
    body = "\n".join(f"{pad}      {fmt_float(c)}," for c in coeff)
    return f"!Polynomial {{\n{pad}  qrange: [{QRANGE[0]}, {QRANGE[1]}],\n{pad}  coeff:\n{pad}    [\n{body}\n{pad}    ],\n{pad}}}"


def fmt_bead(name, radius, formfactor, excluded=None):
    lines = [f"{name}:", "  {", f"    radius: {radius},", f"    formfactor:\n      {formfactor},"]
    if excluded is not None:
        lines.append(f"    excluded_solvent:\n      {fmt_poly(excluded, 6)},")
    lines.append("  }")
    return "\n".join(lines)


def fmt_exchange(h, m, d):
    return f"!Exchange {{\n        h: {fmt_poly(h, 8)},\n        m: {fmt_poly(m, 8)},\n        d: {fmt_poly(d, 8)},\n      }}"


def sphere_radius(groups):
    return round(float(np.cbrt(3 * nt.total_volume(groups) / (4 * np.pi))), 3)


def neutron_bead(name, groups, coords, probs, radius, report):
    avg, std = neutron_curves(groups, coords, probs, QFIT)
    totals = [nt.total_length(groups, u) for u in U_STORED]
    h, m, d = (fit(QFIT, avg[i], std[i], totals[i]) for i in range(3))
    excl = fit(QFIT, avg[-1], std[-1], nt.total_volume(groups))
    scale = max(abs(t) for t in totals)
    stored = [poly(c, QFIT) for c in (h, m, d)]
    interp_error = max(
        np.max(np.abs(nt.exchange_amplitude(*stored, u) - avg[3 + i])) for i, u in enumerate(U_CHECK)
    )
    fit_error = max(np.max(np.abs(stored[i] - avg[i])) for i in range(3))
    report.append(
        {
            "bead": name,
            "b_h": totals[0],
            "b_d": totals[2],
            "max_rel_error": float(interp_error / scale),
            "max_fit_error": float(fit_error / scale),
        }
    )
    ff = fmt_exchange(h, m, d) if nt.labile_count(groups) > 0 else fmt_poly(h, 6)
    return fmt_bead(name, radius, ff, excl)


def water_bead():
    h, m, d = (2 * nt.hydrogen_length(u) + nt.B_COH["O"] for u in U_STORED)
    return (
        "# Solvent water: fully exchanged with the bulk, so u = x_D.\n"
        "H2O:\n  {\n    radius: 1.92757,\n"
        f"    formfactor:\n      !Exchange {{ by: Solvent, h: !Constant {fmt_float(h)}, m: !Constant {fmt_float(m)}, d: !Constant {fmt_float(d)} }},\n"
        "  }"
    )


HEADER = """#
# Neutron residue beads (SANS), generated by SingleBeadFormFactors/polyfit_neutron.py.
#
# Amplitudes are coherent scattering lengths in fm (Sears 1992,
# https://doi.org/10.1080/10448639208218770), with the united-atom groups,
# rotamer averaging and poly6 shape of the X-ray beads in poly_amino_acid.yaml.
#
# `!Exchange { h, m, d }` holds a bead with its labile H (on N, O, S) deuterated
# with probability u = 0, ½ and 1. At u = exchange · x_D, pripps interpolates F²
# quadratically through the three and signs it by Σb(u); see neutron.py.
# `excluded_solvent` is per unit solvent density (Å³); pripps scales it by the
# scattering-length density of the H2O/D2O mixture.
#
# HEM is the Fe-porphyrin core and HEP one propionate (carboxylate), from the
# ideal coordinates of the wwPDB CCD entry HEM.
#
radiation: neutron
"""


def main():
    import pyrosetta as pr

    from rotamer_library import load_rotamor_library, restype_1to3

    pr.init("-mute all")
    db = load_rotamor_library("dunbrack-rotamer/dunbrack-rotamer/original")
    report, entries = [], []
    for restype, restype3 in restype_1to3.items():
        print(f"> {restype3}", flush=True)
        groups, coords, probs = residue_conformations(restype, db)
        entries.append(neutron_bead(restype3, groups, coords, probs, amino_acid_radii[restype3], report))

    xray, combined = [], []
    seen = set()
    for name, groups, coords in heme.beads():
        if name in seen:  # heme.beads() lists HEP twice; emit each name once
            continue
        seen.add(name)
        coords, probs = coords[None], np.ones(1)
        radius = sphere_radius(groups)
        entries.append(neutron_bead(name, groups, coords, probs, radius, report))
        avg, std = xray_curves(groups, coords, probs, QFIT)
        electrons = round(heme.electrons(groups))
        volume = nt.total_volume(groups)
        vac = fit(QFIT, avg[0], std[0], electrons)
        excl = fit(QFIT, avg[1], std[1], XRAY_SOLVENT_DENSITY * volume)
        comb = fit(QFIT, avg[2], std[2], electrons - XRAY_SOLVENT_DENSITY * volume)
        xray.append(fmt_bead(name, radius, fmt_poly(vac, 6), excl))
        combined.append(fmt_bead(name, radius, fmt_poly(comb, 6)))
    entries.append(water_bead())

    (OUT / "poly_amino_acid_neutron.yaml").write_text(HEADER + "\n" + "\n".join(entries) + "\n")
    xray_note = "# Heme: Fe-porphyrin core (HEM) and propionate (HEP), wwPDB CCD HEM ideal coordinates.\n"
    (OUT / "heme_xray.yaml").write_text(xray_note + "\n".join(xray) + "\n")
    (OUT / "heme_xray_combined.yaml").write_text(xray_note + "\n".join(combined) + "\n")
    with open(OUT / "neutron_interp_error.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(report[0]))
        writer.writeheader()
        writer.writerows(report)
    worst = max(report, key=lambda r: r["max_rel_error"])
    print(f"worst interpolation error: {worst['bead']} {worst['max_rel_error']:.2e}")


if __name__ == "__main__":
    main()
