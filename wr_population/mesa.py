"""Read the MESA binary reruns of the Case A/B example models."""
from pathlib import Path

import numpy as np
import pandas as pd

from .paths import MESA_RERUNS_DIR

# run folder name of each metallicity (in units of Zsun)
MODEL_PREFIX = {1.0: 'Zsun', 0.45: '045Zsun', 0.1: '01Zsun'}


def read_mesa_history(path):
    """Read a MESA history.data / binary_history.data file into a DataFrame."""
    return pd.read_csv(path, sep=r'\s+', skiprows=5)


def run_dir(metallicity, case, variation, base_dir=MESA_RERUNS_DIR):
    """Folder of one run, e.g. run_dir(0.45, 'B', 'asc10'); variation 'original' is the grid run."""
    return Path(base_dir) / f'{MODEL_PREFIX[metallicity]}_case{case}' / variation


def load_run(metallicity, case, variation, base_dir=MESA_RERUNS_DIR):
    """Binary history and both star histories of one run, matched on model number.

    Returns a DataFrame with the binary_history columns plus the star columns
    prefixed 'S1_' and 'S2_'.
    """
    d = run_dir(metallicity, case, variation, base_dir)
    binary = read_mesa_history(d / 'binary_history.data')
    out = binary
    for star in (1, 2):
        h = read_mesa_history(d / f'LOGS{star}' / 'history.data')
        # a retry can repeat a model number; keep the last written row
        h = h.drop_duplicates('model_number', keep='last').add_prefix(f'S{star}_')
        out = out.merge(h, left_on='model_number', right_on=f'S{star}_model_number', how='inner')
    return out.drop_duplicates('model_number', keep='last').reset_index(drop=True)


def add_wind_columns(run, core_h_burning_h1=1e-2):
    """Add each star's wind optical depth and WR sub-type flags, as in the population analysis.

    The optical depth uses the star's total mass-loss rate (lg_mstar_dot_i), like S1_lg_mdot in
    the population extraction. WR flags follow `classify_WR` (tau > 1.5); core-H burning
    (center_h1 > core_h_burning_h1) is excluded from WNL, as the population does via star_state.
    Steps in which the star overflows its Roche lobe are never WR: there the total mass-loss rate
    includes the transferred mass. The population selection does not apply this cut.
    Adds S{i}_tau, S{i}_WNL, S{i}_WNE, S{i}_WC and S{i}_WR.
    """
    from .classification import classify_WR
    from .optical_depth import optical_depth_calculation
    for i in (1, 2):
        s = f'S{i}_'
        tau = optical_depth_calculation(M=run[f'star_{i}_mass'].values, R=10**run[s + 'log_R'].values,
                                        L=10**run[s + 'log_L'].values,
                                        Mdot=10**run[f'lg_mstar_dot_{i}'].values,
                                        surface_H=run[s + 'surface_h1'].values,
                                        surface_He=run[s + 'surface_he4'].values,
                                        Teff=10**run[s + 'log_Teff'].values)
        run[s + 'tau'] = tau
        WNL, WNE, WC = classify_WR({'surface_H': run[s + 'surface_h1'].values,
                                    'surface_He': run[s + 'surface_he4'].values,
                                    'optical_depth': tau}, exclude_H_burning=False)
        WNL &= run[s + 'center_h1'].values <= core_h_burning_h1
        detached = run[f'rl_relative_overflow_{i}'].values <= 0
        WNL, WNE, WC = WNL & detached, WNE & detached, WC & detached
        run[s + 'WNL'], run[s + 'WNE'], run[s + 'WC'] = WNL, WNE, WC
        run[s + 'WR'] = WNL | WNE | WC
    return run


def wr_duration(run, star=1, subtype='WR'):
    """Time (yr) star `star` spends as WR (or a sub-type: WNL, WNE, WC)."""
    dt = np.gradient(run['age'].values)
    return float(np.sum(dt[run[f'S{star}_{subtype}'].values]))


def end_of_mass_transfer(run, star=1):
    """Index of the last model in which star `star` overflows its Roche lobe."""
    rlof = np.where(run[f'rl_relative_overflow_{star}'] > 0)[0]
    return int(rlof[-1]) if len(rlof) else None
