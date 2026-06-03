import pyrosetta as pr
import numpy as np
from rotamer_library import load_rotamor_library, all_atom_coordinates_from_restype, restype_1to3 
from mapping_aas import map_pyrosetta_atom_names
from formfactor import cSAXSparameters, poly6d_fixed, poly6d_fixed_v2, poly6d_fixed_forced, poly6d_fixed_weighted
import matplotlib.pyplot as plt
pr.init()

libpath = '/home/isabel/Documents/Pepsi-SAXs_articles/dunbrack-rotamer/dunbrack-rotamer/original'
db = load_rotamor_library(libpath)




restype = 'H'
restype3 = restype_1to3[restype]
print("\n > Calculating bead form factor for %s ..."%restype3)
            
all_coordinates, atom_names, elements, probs = all_atom_coordinates_from_restype(restype, db)
n_rotamer = len(all_coordinates)
print("Number of rotamers found in Dunbrack lib: %i"%n_rotamer)
print(atom_names, restype3)
            
atom_names_mapped = map_pyrosetta_atom_names(atom_names, restype3)
            # let's remove the hydrogrens from the coordinates
            
atom_names_mapped[4] = None
non_hydrogen_indices = [i for i, n in enumerate(atom_names_mapped) if n is not None]
all_coordinates_non_hydrogen = all_coordinates[:,non_hydrogen_indices]

atom_names_mapped_non_hydrogen = [n for i, n in enumerate(atom_names_mapped) if i in non_hydrogen_indices]
qfits = np.linspace(0.75, 2, 50)
qfits = np.insert(qfits, 0, 0.0)
            #print((np.sqrt(np.sum((coords[..., None, :] - coords[..., None, :, :]) ** 2, axis=-1))[...,None]*qfits))
saxs_params = cSAXSparameters()
FF = np.array([saxs_params.computeFormFactors(atom_names_mapped_non_hydrogen, q) for q in qfits]).T
F_avg_matrix = np.zeros((len(qfits), len(all_coordinates_non_hydrogen)))
F_mean = np.zeros((len(qfits)))
for i, q in enumerate(qfits):
        F = saxs_params.getAAFormFactor(q, FF[:, i], all_coordinates_non_hydrogen)
        F_avg_matrix[i, :] = F
        F_mean[i] = np.sum(F * probs)
        
def poly_func(coeffs, x):
        return sum(c * x**i for i, c in enumerate(coeffs))
qrange = np.linspace(0, 0.5, 101)


plt.figure(figsize=(8, 5))

# Precompute polynomial coefficients for all coordinates in the loop
poly_coeffs_list = [poly6d_fixed(qfits, F_avg_matrix[:, j]) for j in range(len(all_coordinates_non_hydrogen[:5000]))]
all_poly_funcs = [poly_func(poly_coeffs.keywords['coeffs'], qrange) for poly_coeffs in poly_coeffs_list]

# Compute the minimum and maximum values for the shaded area
all_poly_funcs = np.array(all_poly_funcs)
poly_min = np.min(all_poly_funcs, axis=0)
poly_max = np.max(all_poly_funcs, axis=0)

poly_mean = poly6d_fixed(qfits, F_mean)

plt.plot(qrange, poly_func(poly_mean.keywords['coeffs'], qrange), label = 'Best fit')
# Plot the shaded area
plt.fill_between(qrange, poly_min, poly_max, color='gray', alpha=0.5)

# Plot all precomputed polynomials
#for poly_coeffs in poly_coeffs_list:
#    plt.plot(qrange, poly_func(poly_coeffs.keywords['coeffs'], qrange))
plt.ylabel("F(q)", fontsize=20)
plt.xlabel(r'q ($Å^{-1}$)', fontsize=20)
plt.gca().yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f'{int(x)}'))
plt.tick_params(axis='both', which='major', labelsize=18)

plt.title("Form Factor distribution for Histidine", fontsize=22)
plt.legend(fontsize=18)
plt.show()

#poly_coeffs_v2 = poly6d_fixed_v2(qfits, F_avg)

        