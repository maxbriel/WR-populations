"""Hydrogen mass left in the donor against its Roche-lobe radius at detachment.

One point per stable-MT HMS-HMS model at M1 = 44.8 Msun (all q and initial periods), from the
cache written by HPC_high_detail_grids/stripping_depth_vs_period.ipynb. Detachment is the last
step with rl_relative_overflow_1 > -0.01. Runs whose last RLOF ends on the main sequence are
left out. Stars mark the example models of the paper (q = 0.8; P = 10 and 373 d).

Usage: python RL_vs_MH_detachment.py [path to q_sweep_M44.8.pkl]
"""
import pickle
import sys

import matplotlib.pyplot as plt
import numpy as np
from cmap import Colormap
from matplotlib.lines import Line2D

from wr_population.paths import DATA_DIR, EXTRA_FIGURE_DIR
from wr_population.plotting import use_posydon_style

use_posydon_style()
cache = sys.argv[1] if len(sys.argv) > 1 else DATA_DIR / 'detailed_models' / 'q_sweep_M44.8.pkl'
with open(cache, 'rb') as f:
    models = pickle.load(f)['models']

vibrant = Colormap('tol:vibrant')(np.linspace(0, 1, 7))
COLOR = {'A': vibrant[0], 'B': vibrant[4]}
PANELS = [('1e+00', r'$Z_\odot$'), ('4.5e-01', r'$0.45\,Z_\odot$'), ('1e-01', r'$0.1\,Z_\odot$')]
EXAMPLES = {'A': 10.0, 'B': 372.7594}

fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.6), sharex=True, sharey=True)
for ax, (Z, title) in zip(axes, PANELS):
    for (Zk, q, P), m in models.items():
        if Zk != Z:
            continue
        bh, h1 = m['binary_history'], m['history1']
        rlof = np.where(bh['rl_relative_overflow_1'] > -0.01)[0]
        if len(rlof) == 0 or h1['center_h1'][rlof[-1]] > 0.01:
            continue
        i = rlof[-1]
        case = 'A' if ('case_A' in m['mt_history'] or 'during_MS' in m['mt_history']) else 'B'
        RL = 10**h1['log_R'][i] / (1 + bh['rl_relative_overflow_1'][i])
        MH = h1['total_mass_h1'][i]
        example = np.isclose(q, 0.8, atol=0.01) and np.isclose(P, EXAMPLES[case], rtol=0.01)
        if example:
            ax.plot(RL, MH, '*', ms=10, color=COLOR[case], mec='black', mew=0.7, zorder=10)
            print(f'{Z} Case {case}: R_RL = {RL:.0f} Rsun, M_H = {MH:.2f} Msun')
        else:
            ax.plot(RL, MH, 'o', ms=3, color=COLOR[case], alpha=0.5, mew=0, zorder=5)
    ax.set_title(title)
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xlabel(r'$R_\mathrm{RL}$ at detachment $[R_\odot]$')
axes[0].set_ylabel(r'$M_\mathrm{H}$ at detachment $[M_\odot]$')
axes[0].legend(handles=[Line2D([], [], color=COLOR['A'], marker='o', ls='none', ms=4, label='Case A'),
                        Line2D([], [], color=COLOR['B'], marker='o', ls='none', ms=4, label='Case B'),
                        Line2D([], [], color='white', mec='black', marker='*', ls='none', ms=8,
                               label='Example models')], loc='upper left')
plt.subplots_adjust(wspace=0.05)
for ext in ('pdf', 'png'):
    plt.savefig(EXTRA_FIGURE_DIR / ext / f'RL_vs_MH_detachment.{ext}', dpi=300, bbox_inches='tight')
