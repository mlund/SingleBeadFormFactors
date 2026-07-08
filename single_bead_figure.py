import matplotlib
import numpy as np
import matplotlib.pyplot as plt
matplotlib.use("Agg")

from rotamer_library import load_rotamor_library, all_atom_coordinates_from_restype, restype_1to3 
from mapping_aas import map_pyrosetta_atom_names
from formfactor import cSAXSparameters, poly6d_fixed

import pyrosetta as pr # noqa: E402


def first_derivative_at_q0_fixed(poly_fit, q_values):
    coeffs = np.asarray(poly_fit.keywords["coeffs"], dtype=float)
    q_values = np.asarray(q_values, dtype=float)
    derivative = np.zeros_like(q_values, dtype=float)

    for power, coeff in enumerate(coeffs[1:], start=1):
        derivative += power * coeff * q_values ** (power - 1)

    return np.where(np.isclose(q_values, 0.0), 0.0, derivative)


pr.init()

libpath = 'dunbrack-rotamer/dunbrack-rotamer/original'
db = load_rotamor_library(libpath)


restype3 = restype_1to3['P']
print("\n > Calculating bead form factor for %s ..."%restype3)
        
all_coordinates, atom_names, elements, probs = all_atom_coordinates_from_restype('P', db)
n_rotamer = len(all_coordinates)
print("Number of rotamers found in Dunbrack lib: %i"%n_rotamer)
print(atom_names, restype3)

virtual_atom_indices = [i for i, element in enumerate(elements) if element.strip() == "X"]
if virtual_atom_indices:
    skipped_atom_names = [atom_names[i].strip() for i in virtual_atom_indices]
    print("Skipping PyRosetta virtual atoms: %s"%", ".join(skipped_atom_names))

real_atom_indices = [i for i, element in enumerate(elements) if element.strip() != "X"]
atom_names = [atom_names[i] for i in real_atom_indices]
all_coordinates = all_coordinates[:, real_atom_indices]

atom_names_mapped = map_pyrosetta_atom_names(atom_names, restype3)
        # let's remove the hydrogens from the coordinates

atom_names_mapped[4] = None
non_hydrogen_indices = [i for i, n in enumerate(atom_names_mapped) if n is not None]
all_coordinates_non_hydrogen = all_coordinates[:,non_hydrogen_indices]
        
atom_names_mapped_non_hydrogen = [n for i, n in enumerate(atom_names_mapped) if i in non_hydrogen_indices]
print(atom_names_mapped_non_hydrogen)
atom_names_mapped_non_hydrogen = atom_names_mapped_non_hydrogen[5:]
all_coordinates_non_hydrogen = all_coordinates_non_hydrogen[:,5:]
print(atom_names_mapped_non_hydrogen)
qfits = np.linspace(0.75, 2, 20)
qfits = np.insert(qfits, 0, 0.0)
#print((np.sqrt(np.sum((coords[..., None, :] - coords[..., None, :, :]) ** 2, axis=-1))[...,None]*qfits))
saxs_params = cSAXSparameters()
FF = np.array([saxs_params.computeFormFactors(atom_names_mapped_non_hydrogen, q) for q in qfits]).T
      
F_avg = np.zeros((len(qfits)))
for i, q in enumerate(qfits): 
    F = saxs_params.getAAFormFactor(q, FF[:,i], all_coordinates_non_hydrogen)
    F_avg[i] = np.sum(F * probs)
        
poly_coeffs = poly6d_fixed(qfits, F_avg)

fig, ax = plt.subplots()


testq = np.linspace(0.0, 2, 100)

test2 = np.asarray(poly_coeffs(x=testq))
first_derivative = first_derivative_at_q0_fixed(poly_coeffs, testq)
ax.plot(testq, test2,color= "gray", label="Fitted polynomial")
ax.plot(testq[0], test2[0], 'rx', label = "Fitting constraint", markersize=8)
qall = np.linspace(0.0, 2, 100) #q values to see how the original form factors look like
FFall = np.array([saxs_params.computeFormFactors(atom_names_mapped_non_hydrogen, q) for q in qall]).T

# Tangent line for derivative constraint
q0 = testq[0]
F0 = test2[0]
dF0 = first_derivative[0]

q_tangent = np.linspace(q0-0.1, q0+0.1, 50)
F_tangent = F0 + dF0 * (q_tangent - q0)

ax.plot(
    q_tangent,
    F_tangent,
    color="black",
    linestyle=":",
    linewidth=2,
    label=r"Derivative constraint at $q=0$",
)


F_avg_all = np.zeros((len(qall)))
for i, q in enumerate(qall): 
    F = saxs_params.getAAFormFactor(q, FFall[:,i], all_coordinates_non_hydrogen)
    F_avg_all[i] = np.sum(F * probs)

ax.set_xlabel(r"$q$ ($\mathrm{\AA}^{-1})$")
ax.set_ylabel(r"$F(q)$ (e)")
#plt.title("Form Factor for Proline")
ax.plot(qall, abs(F_avg_all), color= "orange", linestyle='--', label="Uncorrected")
#ax.plot(testq[0], first_derivative[0], 'kx', label="Derivative constraint", markersize=8)
ax.plot(qfits[1:], abs(F_avg)[1:], 'b*', label = "Values used for polynomial fit", markersize= 8)
ax.legend()
fig.tight_layout()
fig.savefig("pro_formfactor.pdf", dpi=300)
        
    
