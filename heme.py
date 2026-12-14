"""Heme beads: the Fe-porphyrin core (HEM) and its two propionates (HEP).

Groups and ideal coordinates come from the wwPDB Chemical Component Dictionary
entry HEM (cofactors/HEM.cif). Propionates are carboxylates, like Asp/Glu under
the noRes mapping, so their charge is counted on HEP and the core is neutral.
There is one fixed conformation, so no rotamer averaging.
"""

from pathlib import Path

import numpy as np

import neutron as nt
from formfactor import cSAXSparameters

CIF = Path(__file__).resolve().parent / "cofactors" / "HEM.cif"

# CCD atom name → united-atom group.
GROUP = {
    "FE": "FE",
    **{n: "N" for n in ("NA", "NB", "NC", "ND")},
    **{n: "CaromH" for n in ("CHA", "CHB", "CHC", "CHD")},
    **{f"C{i}{r}": "C" for i in range(1, 5) for r in "ABCD"},
    **{f"CM{r}": "CH3" for r in "ABCD"},
    "CAB": "Csp2H",
    "CAC": "Csp2H",
    "CBB": "CH2",
    "CBC": "CH2",  # vinyl =CH2; no sp2 CH2 group exists
}
# Rings A and D each carry a propionate; names follow the CCD.
PROPIONATE = {r: {f"CA{r}": "CH2", f"CB{r}": "CH2", f"CG{r}": "C", f"O1{r}": "O_", f"O2{r}": "O"} for r in "AD"}

_SAXS = cSAXSparameters()


def read_atoms(path=CIF):
    """Heavy-atom names and ideal coordinates (Å) of the CCD entry."""
    names, xyz = [], []
    with open(path) as f:
        for line in f:
            cols = line.split()
            if len(cols) == 21 and cols[0] == "HEM" and cols[3] != "H":
                names.append(cols[1])
                xyz.append([float(c) for c in cols[15:18]])
    return names, np.array(xyz)


def beads():
    """(name, groups, coords) for HEM and both HEP beads."""
    names, xyz = read_atoms()
    index = {n: i for i, n in enumerate(names)}
    expected = set(GROUP) | {a for p in PROPIONATE.values() for a in p}
    if set(names) != expected:
        raise ValueError(f"unexpected HEM atoms: {sorted(set(names) ^ expected)}")
    out = [("HEM", list(GROUP.values()), xyz[[index[a] for a in GROUP]])]
    for atoms in PROPIONATE.values():
        out.append(("HEP", list(atoms.values()), xyz[[index[a] for a in atoms]]))
    return out


def split_groups():
    """Groups of the core and of each propionate."""
    b = beads()
    return b[0][1], [g for _, g, _ in b[1:]]


def electrons(groups):
    """X-ray f(0) summed over groups."""
    return sum(_SAXS.getFormFactor(0.0, g) for g in groups)


def total_length(u=0.0):
    """Neutron scattering length of the whole heme (fm)."""
    core, props = split_groups()
    return nt.total_length(core, u) + sum(nt.total_length(p, u) for p in props)
