import pyrosetta as pr
import numpy as np
from rotamer_library import load_rotamor_library, all_atom_coordinates_from_restype, restype_1to3 
from mapping_aas import map_pyrosetta_atom_names
from formfactor import cSAXSparameters, poly6d_fixed
import tqdm
import csv
from matplotlib.backends.backend_pdf import PdfPages
import matplotlib.pyplot as plt

pr.init()

libpath = '/home/isabel/Documents/Pepsi-SAXs_articles/dunbrack-rotamer/dunbrack-rotamer/original'
db = load_rotamor_library(libpath)


with open('histogram_data.csv', 'w', newline='') as csvfile:
    writer = csv.writer(csvfile)
    #writer.writerow(['Restype', 'Coefficient Index', 'Value'])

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
        qfits = np.array([0.05, 0.1, 0.25, 0.5, 0.75, 2])

        #print((np.sqrt(np.sum((coords[..., None, :] - coords[..., None, :, :]) ** 2, axis=-1))[...,None]*qfits))
        saxs_params = cSAXSparameters()
        FF = np.array([saxs_params.computeFormFactors(atom_names_mapped_non_hydrogen, q) for q in qfits]).T
        
        
            
        for i, q in enumerate(qfits): 
                F = saxs_params.getAAFormFactor(q, FF[:,i], all_coordinates_non_hydrogen)
                if np.isscalar(F): #if q=0
                    hist = np.histogram(F, bins = 10, density = False)
                else:
                    hist = np.histogram(F, bins = 10, density = False, weights = probs)
                std_dev = np.std(F)
                variance = np.var(F)
                writer.writerow([restype3, q, std_dev, variance])
                with open('histogram_bins.csv', 'a', newline='') as binfile:
                    bin_writer = csv.writer(binfile)
                    for bin_edge, count in zip(hist[1], hist[0]):
                        bin_writer.writerow([restype3, q, bin_edge, count])
                
                
      

        # Save histogram data to a CSV file
        #with open(f'{restype3}_histogram_data.csv', 'w', newline='') as csvfile:
        #    writer = csv.writer(csvfile)
        #    writer.writerow(['Bin Edges', 'Counts'])
        #    for bin_edge, count in zip(hist[1], hist[0]):
        #        writer.writerow([bin_edge, count])

            # Plot and save the histogram
            # Save all histograms for the current residue type to a single PDF file
            
              
                
                       
           
            #plt.figure()
            #plt.bar(hist[1][:-1], hist[0], width=np.diff(hist[1]), align='edge', edgecolor='black')
            #plt.title(f'Histogram for {restype3} at q={q}')
            #plt.xlabel('Form Factor')
            #plt.ylabel('Frequency')
            #plt.savefig(f'{restype3}_histogram_q{q}.pdf')
            #plt.close()
       
        #for i, coeff in enumerate(coeffs):
        #        writer.writerow([restype3, i, coeff])