# SingleBeadSAXS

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

Some scripts also depend on external files outside this environment. The Dunbrack rotamer library and `../testing-pepsi/Pepsi-SAXS` binary are present on this machine, but `validate.py` currently points to `../Pepsi-python/6z6u.pdb`, which is not present, and looks for `single_beads_ff.csv` in the repository root while the tracked file is under `form-factors/`.
