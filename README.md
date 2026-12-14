# SingleBeadFormFactors

SingleBeadFormFactors contains scripts for building single-bead SAXS form-factor approximations for amino acids and Martini coarse-grained beads. The main workflow samples amino-acid conformations from the Dunbrack rotamer library, computes all-atom form factors, averages over rotamer probabilities, and fits sixth-degree polynomial coefficients that can be used later in scattering calculations.

## Repository layout

```text

├── formfactor.py                 # SAXS form-factor parameters, residue form-factor math, polynomial fits
├── rotamer_library.py            # Dunbrack rotamer loading and PyRosetta coordinate generation
├── mapping_aas.py                # PyRosetta/PDB atom names to SAXS groups and Martini beads
├── polyfit.py                    # Fits one single-bead form-factor polynomial per amino acid
├── polyfit_martini.py            # Fits one single bead polynomial per Martini bead.
├── polynomial_aa_fit.py          # Script version of the single-residue exploratory fit
├── polynomial_aa_fit.ipynb       # Notebook version with plots and explanation
├── histogram_aas/                # Rotamer-distribution histogram workflow and CSV outputs
├── martini3001/                  # Martini 3.0.0/3.0.1 residue atom-to-bead mapping files
├── dunbrack-rotamer/             # Dunbrack rotamer-library data used as input
├── form-factors/                 # Directoary with form factors and covariance data
├── pyproject.toml                # Python dependencies and uv configuration
└── uv.lock                       # Locked dependency versions
```

## Environment

Create and update the project environment with `uv`:

```bash
uv sync
```

Run scripts from the repository root so local imports and relative data paths resolve correctly:

```bash
uv run --no-sync python <script>.py
```

For notebooks, install a kernel for this environment:

```bash
uv run --no-sync python -m ipykernel install --user --name singlebeadsaxs --display-name "Python (SingleBeadSAXS)"
```

PyRosetta is installed from the Rosetta Commons quarterly serialized release mirror configured in `pyproject.toml`. The wheel is large, so the first `uv sync` can take a while.

Check the Python code with Ruff:

```bash
uv run --no-sync ruff check .
```

## Core workflow

The main fitting scripts follow this sequence:

1. Initialize PyRosetta with `pr.init()`.
2. Load the Dunbrack backbone-dependent rotamer library with `load_rotamor_library`.
3. For each residue, build a one-residue PyRosetta pose and set phi, psi, and chi angles from each rotamer entry.
4. Convert PyRosetta atom names to the SAXS atom/group names used in `cSAXSparameters`.
5. Remove atoms mapped to `None`, usually hydrogens or intentionally excluded atoms.
6. Compute atom form factors for a q-grid, including excluded-solvent correction.
7. Compute a residue or bead form factor for every rotamer from the interatomic distances.
8. Average by Dunbrack probabilities and estimate rotamer spread.
9. Fit sixth-degree polynomial coefficients.
10. Write coefficients, covariance matrices, plots, or histogram summaries.

## Main modules

### `formfactor.py`

This is the numerical core of the repository.

- `cSAXSparameters` stores atomic and atom-group form-factor parameters.
- `getFormFactor` evaluates raw atom/group form factors.
- `getDummyAtomsFactor*` methods implement excluded-solvent dummy-atom corrections.
- `computeFormFactors` returns atom form factors with the excluded-solvent contribution removed.
- `computeWaterFormFactor` returns the water form factor.
- `getAAFormFactor` combines atom form factors and coordinates into a residue/bead form factor using pairwise distances and the Debye-style sine term.
- `calculate_distogram` builds pairwise distance matrices.
- `getAAFormFactor_fast` is a vectorized residue form-factor helper.
- `poly6d_fixed`, `poly6d_fixed_forced`, `poly6d_fixed_v2`, and `poly6d_fixed_weighted` fit sixth-degree polynomials with constraints such as `a1 = 0` and optionally fixed `a0`.
- `Poly6Fit` wraps polynomial coefficients, covariance, and coefficient standard errors.

### `rotamer_library.py`

This module bridges the Dunbrack library and PyRosetta coordinates.

- `restypes`, `restype_1to3`, and `restypes3` define the amino-acid order and one-letter/three-letter mappings.
- `chi_angles_mask` declares how many chi angles are used for each residue.
- `load_rotamor_library` reads `*.bbdep.rotamers.lib` files into pandas data frames.
- `names_from_pose` and `coords_from_pose` extract atom names, elements, and coordinates from a PyRosetta pose.
- `all_atom_coordinates_from_restype` builds coordinates for all rotamers of a residue and returns coordinates, atom names, elements, and rotamer probabilities.

### `mapping_aas.py`

This module translates between atom naming systems.

- `Group.Type` lists supported SAXS atom/group categories.
- `mapping_amino` builds PDB atom-name mappings, residue-specific mappings, and generic element mappings.
- `Params(noRes=True)` controls how resonance-sensitive atoms such as carboxylate oxygens and guanidinium nitrogens are mapped.
- `map_pyrosetta_atom_names` maps PyRosetta atom names for a residue into the group names consumed by `cSAXSparameters`.
- `read_mapping_martini`, `get_res_map_martini`, and `map_pyrosetta_martini_names` read Martini mapping files and assign atoms to coarse-grained beads.
- `amino_acid_radii` stores simple amino-acid radius values used as reference data.

## Fitting scripts

### `polyfit.py`

Fits one single-bead polynomial for each of the 20 standard amino acids.

Outputs:

- `poly_atomic.csv`: rows of `Restype`, `Coefficient Index`, and fitted coefficient value.
- `poly_covariance_at.csv`: flattened covariance matrix per residue.

### `polyfit_martini.py`

Fits polynomial coefficients for each Martini bead in each amino acid.

The script reads `martini3001/*.charmm36.map`, groups PyRosetta atoms by Martini bead, computes bead-level form factors over all sampled rotamers, and writes:

- `poly_martini_atev.csv`: rows of `Restype`, `Bead`, `Coefficient Index`, and coefficient value.

### `polynomial_aa_fit.py` and `polynomial_aa_fit.ipynb`

These are exploratory single-residue versions of the amino-acid fitting workflow. The current residue is Histidine (`restype = 'H'`).

They compute per-rotamer form factors, fit a polynomial for each rotamer and for the probability-weighted mean, then plot the mean fitted curve with a shaded min/max rotamer range.

## Histogram workflow

### `histogram_aas/histogram_generate.py`

This script generates histogram data. For each amino acid and for q values `[0.05, 0.1, 0.25, 0.5, 0.75, 2.0]`, it computes the rotamer form-factor distribution and writes:

- `histogram_aas/histogram_data.csv`: residue, q value, standard deviation, and variance.
- `histogram_aas/histogram_bins.csv`: residue, q value, bin edge, and weighted bin count.

### `histogram_aas/data_residues.ipynb`

This notebook reads the histogram CSVs, builds standard-deviation and variance tables, emits LaTeX tables, and plots residue histograms for a chosen q value.

## Data and generated files

- `dunbrack-rotamer/` contains rotamer-library input files and the Dunbrack license/description files.
- `martini3001/` contains one Martini mapping file per amino acid plus modifications.
- 'form-factors/' contains the form factors and covariance generated
- `histogram_aas/*.csv` are generated histogram summaries but are currently tracked.

## License

Original project materials are licensed under the Creative Commons Attribution 4.0 International Public License (`CC-BY-4.0`); see `LICENSE`.

Bundled third-party data and mapping files are not covered by the project `CC-BY-4.0` license and retain their upstream terms and notices:

- `dunbrack-rotamer/dunbrack-rotamer/original/ExtendedOpt1-5/*.lib`: 2010 Backbone-Dependent Rotamer Library files by Maxim V. Shapovalov and Roland L. Dunbrack Jr. See `dunbrack-rotamer/dunbrack-rotamer/original/ExtendedOpt1-5/AcademicLicenseBBDep2010.txt` and `dunbrack-rotamer/dunbrack-rotamer/original/ExtendedOpt1-5/Description.txt`. Reference: Shapovalov, M.S. and Dunbrack, R.L. Jr. (2011). A smoothed backbone-dependent rotamer library for proteins derived from adaptive kernel density estimates and regressions. `Structure`, 19, 844-858.
- `martini3001/*.charmm36.map` and `martini3001/modifications.mapping`: Martini 3.0.0/3.0.1 residue atom-to-bead mapping files. The `.charmm36.map` files include copyright notices for the University of Groningen and Apache License 2.0 headers.

## Generate form factors

Generate all amino-acid bead coefficients:

```bash
uv run --no-sync python polyfit.py
```

Generate Martini bead coefficients:

```bash
uv run --no-sync python polyfit_martini.py
```

Generate neutron (SANS) bead coefficients for pripps, plus X-ray heme beads:

```bash
uv run python polyfit_neutron.py
uv run pytest
```

This writes `form-factors/poly_amino_acid_neutron.yaml`, `heme_xray*.yaml` and `neutron_interp_error.csv`.
Neutron beads use coherent scattering lengths (Sears 1992, https://doi.org/10.1080/10448639208218770) in place of X-ray form factors (`neutron.py`).
Beads with exchangeable H are stored at labile deuteration u = 0, ½ and 1, and pripps interpolates F² quadratically in u.
Excluded solvent is stored per unit solvent density.
The heme core (HEM) and propionate (HEP) come from the ideal coordinates of the wwPDB CCD entry HEM (`cofactors/HEM.cif`, `heme.py`).
These beads are fitted on q ∈ [0, 0.75] Å⁻¹, the range pripps evaluates.
