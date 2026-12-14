"""All-atom neutron Debye reference for the pripps bead model (issue #26, S8).

Each heavy atom is its united-atom group, with the group amplitude and
displaced-solvent Gaussian from `neutron.py`, so the reference shares the
scattering lengths and labile rules of the beads but not the single-bead
averaging. Compares I(q) against `pripps debye --radiation neutron
--excluded per-kind` on the residue-bead structure of the same protein.
`--xray` runs the same comparison for the X-ray beads, as the baseline error
of the single-bead approximation.

    uv run python allatom_debye.py PDB XYZ PRIPPS_BIN [--exchange 0.9] [--xray]
"""

import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

from mapping_aas import map_pyrosetta_atom_names
from neutron import _SAXS, excluded_amplitude, group_amplitude, solvent_density

ASSETS = Path(__file__).resolve().parent.parent / "pripps/assets"
NEUTRON_ASSET = ASSETS / "poly_amino_acid_neutron.yaml"
XRAY_ASSET = ASSETS / "poly_amino_acid.yaml"


def read_groups(pdb):
    """(groups, coords) of protein heavy atoms; first altloc, no H."""
    residues = {}
    for line in open(pdb):
        if not line.startswith("ATOM") or line[16] not in " A":
            continue
        name, element = line[12:16].strip(), line[76:78].strip()
        if element in ("H", "D"):
            continue
        key = (line[21], int(line[22:26]), line[17:20])
        xyz = [float(line[30:38]), float(line[38:46]), float(line[46:54])]
        residues.setdefault(key, []).append((name, xyz))
    groups, coords = [], []
    for (_, _, res), atoms in residues.items():
        mapped = map_pyrosetta_atom_names([a for a, _ in atoms], res)
        if len(mapped) != len(atoms):
            sys.exit(f"unmapped atom in {res}: {[a for a, _ in atoms]}")
        groups += mapped
        coords += [xyz for _, xyz in atoms]
    return groups, np.array(coords)


def xray_group_amplitude(q, group):
    f = _SAXS.fj[group]
    return np.array([_SAXS.getGroupFormFactor2(qi, 1.0, f, 0.0, f) for qi in q])


def allatom_intensity(groups, coords, q, x_d2o, exchange, xray=False):
    """Debye I(q) of vacuum minus displaced-solvent group amplitudes."""
    kinds = sorted(set(groups))
    index = np.array([kinds.index(g) for g in groups])
    if xray:
        rho = _SAXS.MEAN_ELECTRON_DENSITY
        amp = np.array([xray_group_amplitude(q, g) - rho * excluded_amplitude(q, g) for g in kinds])
    else:
        u = exchange * x_d2o
        rho = solvent_density(x_d2o)
        amp = np.array([group_amplitude(q, g, u) - rho * excluded_amplitude(q, g) for g in kinds])
    dist = np.sqrt(np.sum((coords[:, None] - coords[None]) ** 2, axis=-1))
    out = np.empty(len(q))
    for i, qi in enumerate(q):
        a = amp[index, i]
        out[i] = a @ np.sinc(qi * dist / np.pi) @ a
    return out


def pripps_intensity(binary, xyz, x_d2o, exchange, qmax, nq, xray=False):
    # The table is a top-level flag; the X-ray density is a `debye` flag.
    if xray:
        top = ["-a", XRAY_ASSET]
        sub = ["--bulk-electron-density", str(_SAXS.MEAN_ELECTRON_DENSITY)]
    else:
        top = ["-a", NEUTRON_ASSET, "--radiation", "neutron", "--d2o", str(x_d2o), "--exchange", str(exchange)]
        sub = []
    with tempfile.TemporaryDirectory() as tmp:
        csv = Path(tmp) / "i.csv"
        subprocess.run(
            [binary, *top, "-i", xyz, "-o", csv,
             "debye", "--qmax", str(qmax), "--nq", str(nq), "--excluded", "per-kind", *sub],
            check=True, capture_output=True,
        )  # fmt: skip
        data = np.loadtxt(csv, delimiter=",", skiprows=1)
    return data[:, 0], data[:, 1]


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("pdb")
    p.add_argument("xyz")
    p.add_argument("pripps")
    p.add_argument("--exchange", type=float, default=0.9)
    p.add_argument("--qmax", type=float, default=0.5)
    p.add_argument("--nq", type=int, default=26)
    p.add_argument("--xray", action="store_true")
    p.add_argument("--out", default=None)
    args = p.parse_args()
    out = args.out or f"form-factors/allatom_vs_pripps_4lzt_{'xray' if args.xray else 'neutron'}.csv"

    groups, coords = read_groups(args.pdb)
    print(f"{len(groups)} heavy atoms")
    rows = []
    for x in (0.0,) if args.xray else (0.0, 0.42, 1.0):
        q, bead = pripps_intensity(args.pripps, args.xyz, x, args.exchange, args.qmax, args.nq, args.xray)
        ref = allatom_intensity(groups, coords, q, x, args.exchange, args.xray)
        rel = bead / ref - 1
        rows += [(x, qi, r, b, e) for qi, r, b, e in zip(q, ref, bead, rel)]
        print(f"x_D={x:4.2f}  I0_ref={ref[0]:.4e}  I0_bead={bead[0]:.4e}  "
              f"rel(q=0)={rel[0]:+.3%}  max|rel| q<=0.2: {np.abs(rel[q <= 0.2]).max():.2%}  "
              f"q<={args.qmax}: {np.abs(rel).max():.2%}")  # fmt: skip
    np.savetxt(out, rows, delimiter=",", header="x_d2o,q,allatom,bead,rel_err", comments="")


if __name__ == "__main__":
    main()
