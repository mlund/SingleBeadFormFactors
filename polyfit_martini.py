import pyrosetta as pr
import numpy as np
from rotamer_library import load_rotamor_library, all_atom_coordinates_from_restype, restype_1to3 
from mapping_aas import map_pyrosetta_atom_names, map_pyrosetta_martini_names, get_res_map_martini
from formfactor import cSAXSparameters, poly6d_fixed, poly6d_fixed_weighted
import tqdm
import csv

#from numpy.polynomial import Polynomial

pr.init()

libpath = 'dunbrack-rotamer/dunbrack-rotamer/original'
db = load_rotamor_library(libpath)
martini_mapping_path = './martini3001/'

with open('poly_martini_atomic.csv', 'w', newline='') as csvfile:
    writer = csv.writer(csvfile)
    writer.writerow(['Restype', 'Bead', 'Coefficient Index', 'Value'])

    for restype in tqdm.tqdm(restype_1to3.keys()):
        restype3 = restype_1to3[restype]
        martini_mapping = get_res_map_martini(martini_mapping_path, remove_hydrogens = True)
        print("\n > Calculating bead form factor for %s ..."%restype3)
        
        all_coordinates, atom_names, elements, probs = all_atom_coordinates_from_restype(restype, db)
        n_rotamer = len(all_coordinates)    
        print("Number of rotamers found in Dunbrack lib: %i"%n_rotamer)
  
        
        atom_names_mapped = map_pyrosetta_atom_names(atom_names, restype3)
        # let's remove the hydrogrens from the coordinates
       
        martini_mapped = map_pyrosetta_martini_names(atom_names, restype3, martini_mapping)
     
        beads = list(set(sum([i for i in martini_mapped if i is not None], [])))
        n_beads = len(beads)
        beads_idx = [[i for i,m in enumerate(martini_mapped) if m is not None and b in m ] for b in beads]
      
        print(martini_mapped, atom_names_mapped)
        
        #atom_names_mapped[4] = None
        #non_hydrogen_indices = [i for i, n in enumerate(atom_names_mapped) if n is not None]
       # all_coordinates_non_hydrogen = all_coordinates[:,non_hydrogen_indices]
        
        #atom_names_mapped_non_hydrogen = [n for i, n in enumerate(atom_names_mapped) if i in non_hydrogen_indices]
        
        qfits = np.linspace(0.75, 2, 50)
        qfits = np.insert(qfits, 0, 0.0)
        #print((np.sqrt(np.sum((coords[..., None, :] - coords[..., None, :, :]) ** 2, axis=-1))[...,None]*qfits))
        saxs_params = cSAXSparameters()
        for bi, bead in enumerate(beads):
            print([atom_names_mapped[i] for i in beads_idx[bi]])
            FF = np.array([saxs_params.computeFormFactors([atom_names_mapped[i] for i in beads_idx[bi]], q) for q in qfits]).T
        
            F_avg = np.zeros((len(qfits)))
            sigma = np.zeros((len(qfits)))
            for i, q in enumerate(qfits): 
                F = saxs_params.getAAFormFactor(q, FF[:,i], all_coordinates[:, beads_idx[bi]])
                # Save F values in a histogram
                sigma[i]  = np.std(F)
                F_avg[i] = np.sum(F * probs)
           
            #poly_coeffs = poly6d_fixed(qfits, F_avg)
            #F_avg[0] = np.ceil(F_avg[0]). #Use when fitting pure atomistic form factors to a polynomial to get exact number of electrons at q=0.0
            print("Coefficient 0", F_avg[0])
            #poly_coeffs_v2 = poly6d_fixed_forced(qfits, F_avg, F_avg[0])
            #polynomial = Polynomial.fit(qfits, F_avg, 6)
            #coeffs = polynomial.convert().coef
            if np.any(sigma <= 0):
                poly_coeffs_v2 = poly6d_fixed(qfits, F_avg)
                #cov_writer.writerow([restype3] + poly_coeffs_v2.cov.flatten().tolist())
                coeffs = poly_coeffs_v2.keywords['coeffs'] #
            else:
                f, coeffs, cov, result = poly6d_fixed_weighted(qfits, F_avg, sigma, y0=F_avg[0])
            
            # Save poly_coeffs to a CSV fil
            #coeffs = poly_coeffs_v2.keywords['coeffs']
            for i, coeff in enumerate(coeffs):
                    writer.writerow([restype3, bead, i, coeff])
        