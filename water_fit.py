#water_fit.py
"""
Author: Isabel Vinterbladh
This script calculates the form factor for water (H2O) and fits it to a 6th degree polynomial.
The coefficients of the polynomial are then saved to a CSV file.


"""
import numpy as np
from formfactor import cSAXSparameters, poly6d_fixed
import csv



with open('waterff.csv', 'w', newline='') as csvfile:
    writer = csv.writer(csvfile)
    writer.writerow(['Restype', 'Coefficient Index', 'Value'])
    
    print("\n > Calculating form factor for %s ..."%'H2O')

    qfits = np.linspace(0.75, 2, 50)
    qfits = np.insert(qfits, 0, 0.0)
    saxs_params = cSAXSparameters()
    FF = np.array([saxs_params.computeWaterFormFactor(q) for q in qfits]).T
        
    poly_coeffs = poly6d_fixed(qfits, FF)
        
    # Save poly_coeffs to a CSV fil
    coeffs = poly_coeffs.keywords['coeffs']
    for i, coeff in enumerate(coeffs):
        writer.writerow(['H2O', i, coeff])
    