"""Wind mass-loss rate of the donor against time for the Case A/B example models.

Figures made (columns: Zsun, 0.45 Zsun, 0.1 Zsun):
  wind_prescription_evolution      rows: Case B, Case A (original grid runs)
  wind_prescription_evolution_MS   rows: the Case B runs with altered main-sequence winds; the
                                   dashed line is the original run

The background shows the wind prescription the model used, from the criteria of the POSYDON wind
routine (see `prescription`). The MESA history column current_wind_prescription is not used: in the
Case A source it is one variable shared by both stars, so it can hold that of the companion.
Between 8 and 12 kK MESA blends the cool and hot winds; the dominant one is shown.
The rate is the wind only, without the mass transferred to the companion. Black bars at the top mark
Roche-lobe overflow; the thick yellow line is the WR phase (as in add_wind_columns).

Usage: python wind_prescription_evolution.py [folder of the MESA reruns]
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from wr_population.mesa import add_wind_columns, load_run
from wr_population.paths import EXTRA_FIGURE_DIR, MESA_RERUNS_DIR
from wr_population.plotting import WR_HIGHLIGHT, use_posydon_style

use_posydon_style()
base = Path(sys.argv[1]) if len(sys.argv) > 1 else MESA_RERUNS_DIR

ALTERED_MS = 7  # number used in the wind routine of the altered runs
PRESCRIPTIONS = {ALTERED_MS: ('Altered main-sequence wind', '#dcc9a3'),
                 1: ('Vink et al. (2001)', '#9ecae1'),
                 3: ('de Jager et al. (1988)', '#c9b3dc'),
                 6: ('LBV', '#f4a08a'),
                 2: (r'Nugis \& Lamers (2000)', '#b5dfb0')}
Z_LABELS = {1.0: r'$Z_\odot$', 0.45: r'$0.45\,Z_\odot$', 0.1: r'$0.1\,Z_\odot$'}
MS_RUNS = {'MSBjorklund23': r'Bj\"orklund et al. (2023)', 'MSKrticka25': r'Krti\v{c}ka et al. (2025)',
           'MSVS21': r'Vink \& Sander (2021)', 'MSVink0.33': r'Vink et al. (2001) / 3'}
WR_STYLE = {**WR_HIGHLIGHT, 'alpha': 0.9}


def prescription(d, altered_ms=False):
    """Active wind of the donor, numbered as in the wind routine."""
    L, R, T = (10**d[f'S1_log_{x}'].values for x in ('L', 'R', 'Teff'))
    X = d['S1_surface_h1'].values
    hot = np.where(altered_ms & (d['S1_center_h1'].values > 1e-6), ALTERED_MS, 1)
    flag = np.where(T <= 1.05e4, 3, np.where(X < 0.4, 2, hot))
    lbv = (L > 6e5) & (1e-5 * R * np.sqrt(L) > 1) & (X >= 0.1)  # Humphreys-Davidson limit
    return np.where(lbv, 6, flag)


def plot_figure(rows, name, xlim, ylim, height, top, reference=False):
    """rows: list of (case, run folder, row label). reference: also draw the original run (dashed)."""
    fig, axes = plt.subplots(len(rows), 3, figsize=(180 / 25.4, height), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.075, right=0.99, top=top, bottom=0.4 / height, hspace=0.07, wspace=0.04)
    used = set()
    for row, (case, run, label) in zip(axes, rows):
        for ax, Z in zip(row, Z_LABELS):
            d = add_wind_columns(load_run(Z, case, run, base_dir=base))
            t, mdot = d['age'].values / 1e6, d['lg_wind_mdot_1'].values
            flag = prescription(d, altered_ms=run.startswith('MS'))
            rlof = d['rl_relative_overflow_1'].values > -0.01
            dt, post = np.gradient(t) * 1e3, np.arange(len(d)) > np.flatnonzero(rlof)[-1]
            used |= {k for k in np.unique(flag) if dt[(flag == k) & (t > xlim[0])].sum() > 1}

            # each model covers the interval up to the midpoints with its neighbours
            edges = np.concatenate([[t[0]], 0.5 * (t[1:] + t[:-1]), [t[-1]]])
            change = np.flatnonzero(np.diff(flag)) + 1
            for a, b in zip(np.r_[0, change], np.r_[change, len(flag)]):
                ax.axvspan(edges[a], edges[b], color=PRESCRIPTIONS[flag[a]][1], lw=0, zorder=0)
            ax.plot(t, np.where(d['S1_WR'], mdot, np.nan), zorder=2, **WR_STYLE)
            ax.plot(t, mdot, color='black', lw=1.0, zorder=3)
            if reference:
                o = load_run(Z, case, 'original', base_dir=base)
                ax.plot(o['age'] / 1e6, o['lg_wind_mdot_1'], color='0.35', lw=0.8, ls=(0, (3, 1.5)), zorder=2.5)
            ax.fill_between(t, 0.96, 1.0, where=rlof, color='black', lw=0.8,
                            transform=ax.get_xaxis_transform(), zorder=4)
            ax.text(0.03, 0.06, f'{label}, {Z_LABELS[Z]}', transform=ax.transAxes,
                    fontsize=7 if reference else None)
            tams = np.argmax(d['S1_center_h1'].values < 1e-6)
            print(f'{name} | {label}, {Z} | M_TAMS {d.star_1_mass[tams]:.1f} | after detachment [kyr / Msun]: '
                  + ', '.join(f'{PRESCRIPTIONS[k][0]} {dt[post & (flag == k)].sum():.0f} / '
                              f'{np.sum((10**mdot * dt * 1e3)[post & (flag == k)]):.2f}' for k in PRESCRIPTIONS))
    axes[0, 0].set_xlim(*xlim)
    axes[0, 0].set_ylim(*ylim)
    for ax in axes[-1]:
        ax.set_xlabel('Time [Myr]')
    fig.supylabel(r'$\log_{10}(\dot{M}_\mathrm{wind}\,/\,M_\odot\,\mathrm{yr}^{-1})$', x=0.005,
                  fontsize=plt.rcParams['axes.labelsize'])
    handles = [Patch(facecolor=c, label=n) for k, (n, c) in PRESCRIPTIONS.items() if k in used]
    handles += [Line2D([], [], label='WR phase', **WR_STYLE), Patch(facecolor='black', label='RLOF')]
    if reference:
        handles.append(Line2D([], [], color='0.35', lw=0.8, ls=(0, (3, 1.5)), label='Default'))
    fig.legend(handles=handles, loc='upper center', ncol=len(handles), bbox_to_anchor=(0.53, 1.0),
               columnspacing=1.0 if reference else 1.5, handlelength=1.4, fontsize=6.5 if reference else 8)
    for ext in ('pdf', 'png'):
        fig.savefig(EXTRA_FIGURE_DIR / ext / f'{name}.{ext}', dpi=300)
    plt.close(fig)


plot_figure([('B', 'original', 'Case-B'), ('A', 'original', 'Case-A')], 'wind_prescription_evolution',
            xlim=(4.62, 5.24), ylim=(-7.4, -3.4), height=3.7, top=0.91)
plot_figure([('B', run, label) for run, label in MS_RUNS.items()], 'wind_prescription_evolution_MS',
            xlim=(4.3, 5.24), ylim=(-8.0, -3.4), height=6.3, top=0.95, reference=True)
