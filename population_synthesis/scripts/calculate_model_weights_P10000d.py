'''
Same as calculate_model_weights.py, but for solar metallicity only and with
the period distribution extended to 10,000 d (sampled up to 50,000 d).
Stored as 'extended_IMF_P10000d'.
'''
from posydon.popsyn.synthetic_population import TransientPopulation

from wr_population.paths import population_file

metallicity = 1.0
print(f"Processing metallicity Z={metallicity} Zsun")

trans = TransientPopulation(str(population_file(metallicity)), 'all')

population_properties = {
    'binary_fraction_scheme': 'const',
    'binary_fraction_const': 1.0,
    'primary_mass_scheme': 'Kroupa2001',
    'primary_mass_min': 0.01,
    'primary_mass_max': 150.0,
    'secondary_mass_scheme': 'flat_mass_ratio',
    'secondary_mass_min': 0.01,
    'secondary_mass_max': 150.0,
    'orbital_scheme': 'period',
    'orbital_period_scheme': 'power_law',
    'orbital_period_min': 0.75,
    'orbital_period_max': 10000.0,
    'power_law_slope': 0.0,
    'q_min': 0.0,
    'q_max': 1.0,
}
print('calculating model weights for each binary in the population...')

trans.calculate_model_weights(population_parameters=population_properties,
                              model_weights_identifier='extended_IMF_P10000d')
