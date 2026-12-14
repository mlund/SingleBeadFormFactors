"""Checks of the neutron bead generator (pripps issue #26, invariant I12)."""

import csv
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import heme  # noqa: E402
import neutron as nt  # noqa: E402
from rotamer_library import restypes3  # noqa: E402

NEUTRON_YAML = ROOT / "form-factors" / "poly_amino_acid_neutron.yaml"
INTERP_REPORT = ROOT / "form-factors" / "neutron_interp_error.csv"

# Exchangeable H per interior residue at neutral pH: backbone amide (none on
# Pro) plus side-chain OH, NH, SH; Asp/Glu ionized, His neutral (HE2).
# Conventional counts, cf. Jacrot 1976, https://doi.org/10.1088/0034-4885/39/10/001
LABILE_H = {
    "ALA": 1,
    "ARG": 6,
    "ASN": 3,
    "ASP": 1,
    "CYS": 2,
    "GLN": 3,
    "GLU": 1,
    "GLY": 1,
    "HIS": 2,
    "ILE": 1,
    "LEU": 1,
    "LYS": 4,
    "MET": 1,
    "PHE": 1,
    "PRO": 0,
    "SER": 2,
    "THR": 2,
    "TRP": 2,
    "TYR": 2,
    "VAL": 1,
}

# Hen egg-white lysozyme (UniProt P00698, mature chain).
LYSOZYME = "KVFGRCELAAAMKRHGLDNYRGYSLGNWVCAAKFESNFNTQATNRNTDGSTDYGILQINSRWWCNDGRTPGSRNLCNIPCSALLSSDITASVNCAKKIVSDGNGMNAWVAWRNRCKGTDVQAWIRGCRL"
ONE_TO_THREE = {
    "A": "ALA",
    "R": "ARG",
    "N": "ASN",
    "D": "ASP",
    "C": "CYS",
    "Q": "GLN",
    "E": "GLU",
    "G": "GLY",
    "H": "HIS",
    "I": "ILE",
    "L": "LEU",
    "K": "LYS",
    "M": "MET",
    "F": "PHE",
    "P": "PRO",
    "S": "SER",
    "T": "THR",
    "W": "TRP",
    "Y": "TYR",
    "V": "VAL",
}


class _TaggedLoader(yaml.SafeLoader):
    pass


_TaggedLoader.add_multi_constructor(
    "!", lambda loader, tag, node: {"tag": "!" + tag, **loader.construct_mapping(node, deep=True)}
)


def load_beads(path):
    with open(path) as f:
        return yaml.load(f, Loader=_TaggedLoader)


def poly(coeff, q):
    return sum(c * np.asarray(q) ** i for i, c in enumerate(coeff))


# --- scattering lengths and solvent ---------------------------------------


def test_water_scattering_length_densities():
    # -0.56 and 6.40 × 1e-6 Å⁻², i.e. -0.056 and 0.640 fm/Å³
    assert nt.solvent_density(0.0) == pytest.approx(-0.0560, abs=5e-4)
    assert nt.solvent_density(1.0) == pytest.approx(0.6403, abs=5e-4)
    assert nt.solvent_density(0.5) == pytest.approx(0.5 * (nt.solvent_density(0.0) + nt.solvent_density(1.0)))


@pytest.mark.parametrize("restype3", restypes3)
def test_labile_counts_match_standard_table(restype3):
    assert nt.labile_count(nt.residue_groups(restype3)) == LABILE_H[restype3]


@pytest.mark.parametrize("group", sorted(nt.HEAVY_ATOM))
@pytest.mark.parametrize("u", [0.0, 0.5, 1.0])
def test_group_amplitude_at_zero_q_is_scattering_length(group, u):
    assert nt.group_amplitude(0.0, group, u) == pytest.approx(nt.group_length(group, u))


def test_non_labile_group_ignores_deuteration():
    assert nt.group_length("CH3", 0.0) == nt.group_length("CH3", 1.0)
    assert nt.group_length("NH3IV", 1.0) - nt.group_length("NH3IV", 0.0) == pytest.approx(
        3 * (nt.B_COH["D"] - nt.B_COH["H"])
    )


def test_bead_amplitude_is_signed_by_total_length():
    rng = np.random.default_rng(1)
    coords = rng.normal(size=(4, 5, 3))
    weights = np.tile([-4.0, 1.0, -2.0, 0.5, 1.0], (3, 1))
    f = nt.bead_amplitude([0.0, 0.3, 0.6], weights, coords, weights[0].sum())
    assert f.shape == (3, 4)
    np.testing.assert_allclose(f[0], weights[0].sum())
    assert np.all(f <= 0.0)


def test_bead_amplitude_of_single_atom_is_its_length():
    coords = np.zeros((2, 1, 3))
    f = nt.bead_amplitude([0.0, 1.0], [[2.5], [2.5]], coords, 1.0)
    np.testing.assert_allclose(f, 2.5)


def test_bead_amplitude_broadcasts_weight_sets():
    rng = np.random.default_rng(2)
    coords = rng.normal(size=(3, 4, 3))
    q = [0.0, 0.5]
    sets = rng.normal(size=(2, 2, 4))
    both = nt.bead_amplitude(q, sets, coords, [1.0, -1.0])
    np.testing.assert_allclose(both[0], nt.bead_amplitude(q, sets[0], coords, 1.0))
    np.testing.assert_allclose(both[1], nt.bead_amplitude(q, sets[1], coords, -1.0))


def test_exchange_amplitude_reproduces_its_three_points():
    f_h, f_m, f_d = np.array([-2.0, 3.0]), np.array([4.0, 5.0]), np.array([9.0, 7.0])
    np.testing.assert_allclose(nt.exchange_amplitude(f_h, f_m, f_d, 0.0), f_h)
    np.testing.assert_allclose(nt.exchange_amplitude(f_h, f_m, f_d, 0.5), f_m)
    np.testing.assert_allclose(nt.exchange_amplitude(f_h, f_m, f_d, 1.0), f_d)


def test_exchange_amplitude_is_continuous_where_the_mix_changes_sign():
    """The linear mix of f_h = −2.5 and f_d = 0.5 vanishes at u = 5/6."""
    f_h, f_m, f_d = -2.5, -1.0, 0.5
    below, above = (nt.exchange_amplitude(f_h, f_m, f_d, 5 / 6 + du) for du in (-1e-6, 1e-6))
    assert abs(below - above) < 1e-2


def test_exchange_amplitude_is_exact_for_a_point_scatterer():
    """A single site's |b(u)|² is quadratic in u, so the model is exact for it."""
    b = lambda u: nt.group_length("NH3IV", u)  # noqa: E731
    for u in np.linspace(0.0, 1.0, 11):
        assert nt.exchange_amplitude(b(0.0), b(0.5), b(1.0), u) == pytest.approx(b(u))


def test_poly6_fit_fixes_constant_and_slope():
    q = np.linspace(0.0, 0.75, 31)
    y = 5.0 - 3.0 * q**2 + 0.7 * q**3
    coeff = nt.fit_poly6(q, y)
    assert coeff[0] == 5.0 and coeff[1] == 0.0
    np.testing.assert_allclose(poly(coeff, q), y, atol=1e-9)


# --- protein contrast ------------------------------------------------------


def test_lysozyme_match_point_near_42_percent():
    assert len(LYSOZYME) == 129
    groups = [g for aa in LYSOZYME for g in nt.residue_groups(ONE_TO_THREE[aa])]
    x = nt.match_point(groups, exchange=0.9)
    assert 0.38 < x < 0.46


# --- heme ------------------------------------------------------------------


def test_heme_and_two_propionates_hold_322_electrons():
    core, propionates = heme.split_groups()
    # Cromer–Mann f(0) is ~0.003 e low per atom; beads are anchored at integers.
    assert heme.electrons(core) == pytest.approx(244, abs=0.2)
    assert all(heme.electrons(p) == pytest.approx(39, abs=0.05) for p in propionates)
    assert round(heme.electrons(core)) + sum(round(heme.electrons(p)) for p in propionates) == 322
    assert len(propionates) == 2


def test_heme_has_no_labile_hydrogen():
    core, propionates = heme.split_groups()
    assert nt.labile_count(core) == 0
    assert all(nt.labile_count(p) == 0 for p in propionates)


# --- generated table -------------------------------------------------------


@pytest.fixture(scope="module")
def beads():
    if not NEUTRON_YAML.exists():
        pytest.skip("run polyfit_neutron.py first")
    return load_beads(NEUTRON_YAML)


def _endpoints(spec):
    if spec["tag"] == "!Exchange":
        return spec["h"], spec["m"], spec["d"]
    return spec, spec, spec


def test_table_declares_neutron(beads):
    assert beads["radiation"] == "neutron"


@pytest.mark.parametrize("restype3", restypes3)
def test_residue_polynomials_are_anchored(beads, restype3):
    bead = beads[restype3]
    groups = nt.residue_groups(restype3)
    assert (bead["formfactor"]["tag"] == "!Exchange") == (nt.labile_count(groups) > 0)
    for spec, u in zip(_endpoints(bead["formfactor"]), (0.0, 0.5, 1.0)):
        assert spec["coeff"][1] == 0.0
        assert spec["coeff"][0] == pytest.approx(nt.total_length(groups, u), abs=1e-9)
    excl = bead["excluded_solvent"]["coeff"]
    assert excl[1] == 0.0
    assert excl[0] == pytest.approx(nt.total_volume(groups), abs=1e-9)


def test_endpoints_share_qrange(beads):
    for name, bead in beads.items():
        if isinstance(bead, dict) and bead["formfactor"]["tag"] == "!Exchange":
            h, m, d = _endpoints(bead["formfactor"])
            assert h["tag"] == m["tag"] == d["tag"], name
            assert h.get("qrange") == m.get("qrange") == d.get("qrange"), name


def test_water_exchanges_with_solvent(beads):
    ff = beads["H2O"]["formfactor"]
    assert ff["by"] == "Solvent"
    assert ff["h"]["value"] == pytest.approx(2 * nt.B_COH["H"] + nt.B_COH["O"])
    assert ff["m"]["value"] == pytest.approx(2 * nt.hydrogen_length(0.5) + nt.B_COH["O"])
    assert ff["d"]["value"] == pytest.approx(2 * nt.B_COH["D"] + nt.B_COH["O"])


def test_heme_beads_present(beads):
    assert beads["HEM"]["formfactor"]["coeff"][0] + 2 * beads["HEP"]["formfactor"]["coeff"][0] == pytest.approx(
        heme.total_length()
    )


def test_excluded_matches_xray_table_per_unit_density(beads):
    """Same geometry as the X-ray excluded solvent, only without ρ = 0.334 e/Å³."""
    with open(ROOT / "form-factors" / "poly_excl.csv") as f:
        rows = list(csv.DictReader(f))
    q = np.linspace(0.0, 0.75, 16)
    for restype3 in restypes3:
        # X-ray table is fitted on q ∈ {0} ∪ [0.75, 2], so it is off by up to ~3 % (LYS) here.
        if restype3 == "PRO":  # X-ray table counts an H on the Pro N
            continue
        xray = [float(r["Value"]) for r in rows if r["Restype"] == restype3]
        unit = beads[restype3]["excluded_solvent"]["coeff"]
        scale = abs(xray[0])
        np.testing.assert_allclose(0.334 * poly(unit, q), poly(xray, q), atol=0.04 * scale, err_msg=restype3)


def test_interpolation_error_is_small():
    """Fitted beads through `exchange_amplitude` against the exact pipeline at intermediate u."""
    if not INTERP_REPORT.exists():
        pytest.skip("run polyfit_neutron.py first")
    with open(INTERP_REPORT) as f:
        worst = max(float(r["max_rel_error"]) for r in csv.DictReader(f))
    assert worst < 0.01
