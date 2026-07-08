import pyrosetta as pr
import numpy as np
from rotamer_library import load_rotamor_library, all_atom_coordinates_from_restype, restype_1to3 
from mapping_aas import map_pyrosetta_atom_names
from formfactor import cSAXSparameters, poly6d_fixed, poly6d_fixed_weighted
import tqdm
import csv

pr.init()

libpath = 'dunbrack-rotamer/dunbrack-rotamer/original'
db = load_rotamor_library(libpath)


with open('poly_at2.csv', 'w', newline='') as csvfile:
    writer = csv.writer(csvfile)
    writer.writerow(['Restype', 'Coefficient Index', 'Value'])
    with open('poly_covariance_excl.csv', 'w', newline='') as covfile:
        cov_writer = csv.writer(covfile)
        for restype in tqdm.tqdm(restype_1to3.keys()):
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
            
            F_avg = np.zeros((len(qfits)))
            sigma = np.zeros((len(qfits)))
            for i, q in enumerate(qfits): 
                F = saxs_params.getAAFormFactor(q, FF[:,i], all_coordinates_non_hydrogen)
                sigma[i]  = np.std(F)
                F_avg[i] = np.sum(F * probs)
            
            poly_coeffs = poly6d_fixed(qfits, F_avg)
            #F_avg[0] = np.ceil(F_avg[0]) # Use when fitting pure atomistic form factors to a polynomial to get exact number of electrons at q=0.0
            print("Coefficient 0", F_avg[0])
            
            if restype3 in ("ALA", "GLY"):
                poly_coeffs_v2 = poly6d_fixed(qfits, F_avg)
                #cov_writer.writerow([restype3] + poly_coeffs_v2.cov.flatten().tolist())
                coeffs = poly_coeffs_v2.keywords['coeffs'] #poly_coeffs_v2.coeffs # #
                for i, coeff in enumerate(coeffs):
                        writer.writerow([restype3, i, coeff])
            else:
                f, coeffs, cov, result = poly6d_fixed_weighted(qfits, F_avg, sigma, y0=F_avg[0])
            #print(poly_coeffs_v2.coeffs)
            #print(poly_coeffs_v2.cov)
            #polynomial = Polynomial.fit(qfits, F_avg, 6)
            #coeffs = polynomial.convert().coef
            # Save covariance matrix to a CSV file
                cov_writer.writerow([restype3] + cov.flatten().tolist())
            
                # Save poly_coeffs to a CSV fil
                #coeffs = poly_coeffs_v2.coeffs #poly_coeffs_v2.keywords['coeffs'] #
                for i, coeff in enumerate(coeffs):
                        writer.writerow([restype3, i, coeff])
        