"""Evolution of the Case A/B example models (MESA reruns) compared with the original grid run.

Each figure shows the donor only, one column per metallicity; rows: mass and He core, radius and
orbital separation, wind optical depth, surface hydrogen. Colour marks the variation; the He core is dashed.
Style follows Case_A_WR_evolution_Zsun_045Zsun_01Zsun. Each model's WR
phase (classify_WR, tau > 1.5, not during RLOF) is highlighted in yellow around its lines.

Figures made:
  Case_B_semiconvection_evolution   alpha_sc = 0.01, 0.1 (grid), 1, 10, 100; mass, optical depth and
                                    surface hydrogen (single A&A column)
  Case_{A,B}_winds_evolution        grid vs Sander & Vink (2020) and X_H switch at 0.6, 0.2, 0
  Case_AB_winds_evolution           both cases in one figure for the paper: mass, optical depth and
                                    surface hydrogen after the main sequence; no X_H <= 0 run, which
                                    gives the same result as X_H < 0.2. Case A and B side by side,
                                    or above each other in the version ending on _stacked
  Case_B_MS_winds_evolution         grid (Vink+01) vs other main-sequence winds
  Case_B_MS_winds_postMS_evolution  the same winds, also applied after the main sequence (X_H >= 0.4), in the
                                    style of Case_AB_winds_evolution (single A&A column)
  Case_B_contact_vs_Kolb_evolution  grid (contact -> Kolb at TAMS) vs contact throughout
                                    (mass and radius rows only, single A&A column)

Usage: python mesa_reruns_evolution.py [semiconvection winds_A winds_B winds_AB stacked MS_winds MS_winds_postMS contact]
(default: the figures in the paper; add stacked to winds_AB for the version above each other).
Figures that are not in the paper are saved in not_in_paper/extra_figures.
"""
import sys

import matplotlib.pyplot as plt
import numpy as np
from cmap import Colormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MultipleLocator

from wr_population.mesa import add_wind_columns, load_run, wr_duration
from wr_population.paths import EXTRA_FIGURE_DIR, FIGURE_DIR
from wr_population.plotting import CORE_STYLE, WR_HIGHLIGHT, use_posydon_style

Z_LABELS = {1.0: r'$Z_\odot$', 0.45: r'$0.45\,Z_\odot$ (LMC)', 0.1: r'$0.1\,Z_\odot$'}
AGE_MIN = {'A': 4.0, 'B': 4.5}  # Myr; mass transfer starts at 4.3-4.6 (A) and 4.7-4.8 (B) Myr
LW = 1.5
TAU_WR = 1.5  # optical depth threshold of classify_WR
SEPARATION_STYLE = dict(lw=0.9, alpha=0.5)
AA_FULL_WIDTH = 180 / 25.4  # inch; full text width of A&A
AA_COLUMN_WIDTH = 88 / 25.4  # inch; single column of A&A
TOL = Colormap('tol:vibrant')(np.linspace(0, 1, 7))  # as in Case_A_SMT_example_models.ipynb

PAPER_FIGURES = ('Case_B_semiconvection_evolution', 'Case_AB_winds_evolution',
                 'Case_B_MS_winds_postMS_evolution', 'Case_B_contact_vs_Kolb_evolution')


def figure_dir(name):
    """Folder of a figure: the paper figures, or the ones that are not in the paper."""
    return FIGURE_DIR if name in PAPER_FIGURES else EXTRA_FIGURE_DIR


def plot_evolution(case, variations, colours, metallicities=(1.0, 0.45, 0.1), name=None,
                   model_legend=((3, -1), {}), n_rows=4, figsize=(AA_FULL_WIDTH, 4.3), margins=None,
                   legends=(((0, -1), {}), ((1, -1), {}), ((3, -2), {})), legend_options=None,
                   xlim=None, rlof_label='RLOF'):
    """Donor mass + He core, radius + separation, wind optical depth and surface hydrogen, one
    column per metallicity. Style of Case_A_WR_evolution_Zsun_045Zsun_01Zsun.

    variations: dict {run folder name: legend label}; the RLOF phase of 'original' is shaded.
    colours: one colour per variation.
    model_legend: (row, column) of the panel with the variations legend, and legend options.
    n_rows: number of rows to show, from the top (2: mass and radius only).
    margins: subplots_adjust options that replace the full-width defaults.
    legends: the same for the mass, radius and WR phase/RLOF legends.
    legend_options: legend options for all legends.
    xlim: time range in Myr, instead of AGE_MIN to 5.25.
    rlof_label: legend label of the shaded RLOF phase.
    """
    runs = {(Z, v): add_wind_columns(load_run(Z, case, v)) for Z in metallicities for v in variations}
    reference = 'original'
    fig, axes = plt.subplots(n_rows, len(metallicities), figsize=figsize, sharex=True,
                             sharey='row', squeeze=False)
    fig.subplots_adjust(**{**dict(left=0.085, right=0.99, top=0.985, bottom=0.095, hspace=0.06,
                                  wspace=0.04), **(margins or {})})

    for j, Z in enumerate(metallicities):
        ax_m, ax_r = axes[:2, j]
        for k, v in enumerate(variations):
            r = runs[(Z, v)]
            age = r['age'] / 1e6
            core = r['S1_he_core_mass']  # 0 before a core exists, so it rises from the bottom
            separation = r['binary_separation']
            for ax, y, style in ((ax_m, core, CORE_STYLE), (ax_r, separation, SEPARATION_STYLE)):
                ax.plot(age, y, color=colours[k], **style)
            for ax, y in zip(axes[:, j], (r['star_1_mass'], 10**r['S1_log_R'], r['S1_tau'],
                                          r['S1_surface_h1'])):
                ax.plot(age, y, color=colours[k], lw=LW)
                ax.plot(age, y.where(r['S1_WR']), zorder=1, **WR_HIGHLIGHT)
        r = runs[(Z, reference)]
        for ax in axes[:, j]:
            ax.fill_between(r['age'] / 1e6, 0, 1, where=r['rl_relative_overflow_1'] > -0.01,
                            transform=ax.get_xaxis_transform(), color=TOL[2], alpha=0.3,
                            edgecolor=None, zorder=0)
        ax_m.text(0.97, 0.78, Z_LABELS[Z].replace(' (LMC)', ''), transform=ax_m.transAxes, ha='right')
        axes[-1, j].set_xlabel('Time [Myr]')

    axes[0, 0].set_xlim(xlim or (AGE_MIN[case], 5.25))
    if figsize[0] < AA_FULL_WIDTH:  # keeps the time labels of narrow panels apart
        axes[0, 0].xaxis.set_major_locator(MultipleLocator(0.2))
    axes[0, 0].set_ylim(10, 50)
    axes[1, 0].set_yscale('log')
    if n_rows > 2:
        axes[2, 0].set_yscale('log')
        axes[2, 0].set_ylim(1e-3, 1e2)
        for ax in axes[2]:
            ax.axhline(TAU_WR, color='k', lw=0.6, ls=':', zorder=1)
    if n_rows > 3:
        axes[3, 0].set_ylim(0, 0.8)
    for ax, label in zip(axes[:, 0], (r'Mass [$M_\odot$]', r'$R,\ a$ [$R_\odot$]', r'$\tau$', r'$\mathrm{X}_H$')):
        ax.set_ylabel(label)
    fig.align_ylabels(axes[:, 0])

    def legend(placement, handles):
        panel, options = placement
        axes[panel].legend(handles=handles, **{**dict(loc='lower left', fontsize=7, handlelength=2.0,
                                             labelspacing=0.25, handletextpad=0.5, borderaxespad=0.3),
                                      **(legend_options or {}), **options})

    main, core, sep = (dict(color='k', **style) for style in (dict(lw=LW), CORE_STYLE, SEPARATION_STYLE))
    legend(legends[0], [Line2D([], [], label=r'$M_1$', **main),
                        Line2D([], [], label=r'$M_{1,\mathrm{He\, core}}$', **core)])
    legend(legends[1], [Line2D([], [], label=r'$R_1$', **main),
                        Line2D([], [], label=r'$a$', **sep)])
    legend(legends[2], [Line2D([], [], label='WR phase', **WR_HIGHLIGHT),
                        Patch(color=TOL[2], alpha=0.3, lw=0, label=rlof_label)])
    legend(model_legend, [Line2D([], [], lw=LW, label=label, color=color)
                          for label, color in zip(variations.values(), colours)])
    if name:
        with plt.rc_context({'savefig.bbox': 'standard'}):  # no tight bbox: keeps the exact A&A width
            for ext in ('pdf', 'png'):
                fig.savefig(figure_dir(name) / ext / f'{name}.{ext}', dpi=300)
    return fig, runs


def wind_flicker(run, min_flips, window=2e4):
    """Steps where the donor's wind keeps jumping by more than a factor 2 (at least min_flips times in
    `window` yr), e.g. the LBV wind at the Humphreys-Davidson limit or Vink+01 at a bistability jump."""
    age = run['age'].values
    detached = run['rl_relative_overflow_1'].values <= 0
    jump = np.abs(np.diff(run['lg_mstar_dot_1'].values, prepend=np.nan)) > np.log10(2)
    t = age[jump & detached]
    n = np.searchsorted(t, age + window / 2) - np.searchsorted(t, age - window / 2)
    return (n >= min_flips) & detached


def plot_winds_combined(variations, styles, side_by_side=True, xlim=(4.66, 5.26),
                        metallicities=(1.0, 0.45, 0.1), name='Case_AB_winds_evolution',
                        blocks=(('Case-A', 'A', ''), ('Case-B', 'B', '')), rlof_label='RLOF', legend_options=None,
                        thin_flicker=None):
    """One or two blocks of panels: donor mass + He core, wind optical depth and surface hydrogen.

    variations: dict {run folder name: legend label}; the RLOF phase of the first is shaded.
    styles: one dict of line options per variation.
    side_by_side: first block left and second right (3 x 6 panels), else above each other (6 x 3).
    blocks: (title, case, suffix) of each block; a single block gives a single-column figure
        without title; the suffix is added to the run folder names
        of all variations but 'original'.
    rlof_label: legend label of the shaded RLOF phase.
    legend_options: replaces the default legend options.
    thin_flicker: draw the optical depth thin and transparent where the wind flickers
        (wind_flicker with this min_flips).
    """
    n = len(metallicities)
    single = len(blocks) == 1
    fig = plt.figure(figsize=(AA_COLUMN_WIDTH, 3.6) if single else (AA_FULL_WIDTH, 3.45 if side_by_side else 5.6))
    if single:
        outer = fig.add_gridspec(1, 1, left=0.15, right=0.985, top=0.985, bottom=0.225)
    elif side_by_side:
        outer = fig.add_gridspec(1, 2, left=0.072, right=0.995, top=0.94, bottom=0.175, wspace=0.03)
    else:
        outer = fig.add_gridspec(2, 1, left=0.085, right=0.99, top=0.99, bottom=0.105, hspace=0.07)
    axes = {}
    for b in range(len(blocks)):
        grid = outer[b].subgridspec(3, n, hspace=0.06, wspace=0.06 if side_by_side else 0.04)
        for i in range(3):
            for j in range(n):
                axes[b, i, j] = fig.add_subplot(grid[i, j], sharex=axes.get((0, 0, 0)),
                                                sharey=axes.get((0, i, 0)))
    for b, (title, case, suffix) in enumerate(blocks):
        for j, Z in enumerate(metallicities):
            ax_m, ax_tau, ax_h = panels = [axes[b, i, j] for i in range(3)]
            for k, (v, style) in enumerate(zip(variations, styles)):
                run = add_wind_columns(load_run(Z, case, v if v == 'original' else v + suffix))
                age = run['age'] / 1e6
                ax_m.plot(age, run['S1_he_core_mass'], color=style['color'], **CORE_STYLE)
                for ax, y in zip(panels, (run['star_1_mass'], run['S1_tau'], run['S1_surface_h1'])):
                    line = {'zorder': 2 + 0.1 * k, 'lw': LW, **style}
                    flicker = wind_flicker(run, thin_flicker) if thin_flicker and ax is ax_tau else np.zeros(len(run), bool)
                    ax.plot(age, y.mask(flicker), **line)
                    if flicker.any():
                        ax.plot(age, y.where(flicker), **{**line, 'lw': 0.25, 'alpha': 0.35})
                    ax.plot(age, y.where(run['S1_WR']), zorder=1, **WR_HIGHLIGHT)
                if k == 0:
                    for ax in panels:
                        ax.fill_between(age, 0, 1, where=run['rl_relative_overflow_1'] > -0.01,
                                        transform=ax.get_xaxis_transform(), color=TOL[2], alpha=0.3,
                                        edgecolor=None, zorder=0)
            ax_tau.axhline(TAU_WR, color='k', lw=0.6, ls=':', zorder=1)
            Z_label = Z_LABELS[Z].replace(' (LMC)', '')
            ax_m.text(0.96, 0.8, Z_label if side_by_side else f'{title}, {Z_label}',
                      transform=ax_m.transAxes, ha='right', fontsize=8)
        if side_by_side and not single:
            axes[b, 0, n // 2].set_title(title, fontsize=9, pad=3)
    first = axes[0, 0, 0]
    first.set_xlim(*xlim)
    first.xaxis.set_major_locator(MultipleLocator(0.2))
    first.set_ylim(10, 45)
    axes[0, 1, 0].set_yscale('log')
    axes[0, 1, 0].set_ylim(4e-3, 3e2)
    axes[0, 1, 0].set_yticks([1e-2, 1e0, 1e2])
    first.set_yticks([10, 20, 30, 40])
    axes[0, 2, 0].set_ylim(0, 0.8)
    axes[0, 2, 0].set_yticks([0, 0.2, 0.4, 0.6])
    for (b, i, j), ax in axes.items():
        left = j == 0 and (b == 0 or not side_by_side)
        bottom = i == 2 and (b == 1 or side_by_side)
        ax.tick_params(labelbottom=bottom, labelleft=left)
        if side_by_side:
            ax.tick_params(labelsize=7)
        if left:
            ax.set_ylabel((r'Mass [$M_\odot$]', r'$\tau$', r'$\mathrm{X}_H$')[i], fontsize=9 if side_by_side else None)
        if bottom:
            ax.set_xlabel('Time [Myr]', fontsize=8 if side_by_side else None)
    fig.align_ylabels([ax for (b, i, j), ax in axes.items() if j == 0 and (b == 0 or not side_by_side)])

    handles = [Line2D([], [], label=label, **{'lw': LW, **style}) for label, style in zip(variations.values(), styles)]
    handles += [Line2D([], [], color='k', lw=LW, label=r'$M_1$'),
                Line2D([], [], color='k', label=r'$M_{1,\mathrm{He\, core}}$', **CORE_STYLE),
                Line2D([], [], label='WR phase', **WR_HIGHLIGHT), Patch(color=TOL[2], alpha=0.3, lw=0, label=rlof_label)]
    fig.legend(handles=handles, loc='lower center', bbox_to_anchor=(0.5, 0.0),
               **{**dict(ncol=len(handles), fontsize=6.5, handlelength=1.4, columnspacing=0.8, handletextpad=0.4, borderaxespad=0.2),
                  **(legend_options or {})})
    with plt.rc_context({'savefig.bbox': 'standard'}):  # no tight bbox: keeps the exact A&A width
        for ext in ('pdf', 'png'):
            fig.savefig(figure_dir(name) / ext / f'{name}.{ext}', dpi=300)
    return fig


def wr_table(runs):
    """Print the donor's WR duration (total and per sub-type) in kyr."""
    print(f"{'Z':5s} {'run':13s} |   WR   WNL   WNE    WC  [kyr]")
    for (Z, v), r in runs.items():
        d = [wr_duration(r, 1, t) / 1e3 for t in ('WR', 'WNL', 'WNE', 'WC')]
        print(f"{Z:<5} {v:13s} | {d[0]:5.0f} {d[1]:5.0f} {d[2]:5.0f} {d[3]:5.0f}")


def ms_table(runs):
    """Print the donor's TAMS mass, first RLOF, and the mass lost before and after it."""
    print(f"{'Z':5s} {'run':13s} | TAMS: age  M1 | RLOF: age  M1     P | end: M1    M2     P  [Myr, Msun, d]")
    for (Z, v), r in runs.items():
        t = np.where(r['S1_center_h1'] < 1e-6)[0][0]
        o = np.where(r['rl_relative_overflow_1'] > 0)[0][0]
        cells = [(r['age'][k] / 1e6, r['star_1_mass'][k], r['star_2_mass'][k], r['period_days'][k])
                 for k in (t, o, len(r) - 1)]
        print(f"{Z:<5} {v:13s} | {cells[0][0]:6.3f} {cells[0][1]:6.2f} | {cells[1][0]:6.3f} {cells[1][1]:6.2f} "
              f"{cells[1][3]:6.0f} | {cells[2][1]:6.2f} {cells[2][2]:6.2f} {cells[2][3]:6.0f}")


def hydrogen_table(runs, variations):
    """Print the donor's envelope and hydrogen mass after its last RLOF and at the end of the run."""
    print(f"{'Z':5s} {'run':13s} | after RLOF: M_env  M_H   X_s | end: M1     M_env  M_H   X_s")
    for (Z, v), r in runs.items():
        rows = []
        rlof = np.where(r['rl_relative_overflow_1'] > 0)[0]
        for k in (min(rlof[-1] + 1, len(r) - 1), len(r) - 1):
            env = r['star_1_mass'][k] - r['S1_he_core_mass'][k]
            rows.append((r['star_1_mass'][k], env, r['S1_total_mass_h1'][k], r['S1_surface_h1'][k]))
        (_, e0, h0, x0), (m1, e1, h1, x1) = rows
        print(f"{Z:<5} {v:13s} |        {e0:5.2f} {h0:5.2f} {x0:5.2f} |      {m1:6.2f} {e1:5.2f} {h1:5.2f} {x1:5.2f}")


if __name__ == '__main__':
    use_posydon_style()
    todo = sys.argv[1:] or ['semiconvection', 'winds_AB', 'MS_winds_postMS', 'contact']
    # line styles and legend of the single-column figures made with plot_winds_combined
    single_column_styles = [dict(color=TOL[0], lw=2), dict(color='0.55', lw=1.2),
                            dict(color=TOL[1], ls=(0, (3, 1.5)), lw=1), dict(color=TOL[5], lw=1.2),
                            dict(color='#117733', lw=1)]
    single_column_legend = dict(ncol=3, fontsize=6.5, handlelength=1.6, columnspacing=1.2, labelspacing=0.3)
    semiconvection = {'asc0.01': r'$\alpha_\mathrm{sc}=0.01$', 'original': r'$\alpha_\mathrm{sc}=0.1$', 'asc1': r'$\alpha_\mathrm{sc}=1$',
                      'asc10': r'$\alpha_\mathrm{sc}=10$', 'asc100': r'$\alpha_\mathrm{sc}=100$'}
    if 'semiconvection' in todo:
        # default first: its RLOF phase is shaded
        models = {v: semiconvection[v] + (' (default)' if v == 'original' else '')
                  for v in ('original', 'asc0.01', 'asc1', 'asc10', 'asc100')}
        plot_winds_combined(models, single_column_styles, name='Case_B_semiconvection_evolution',
                            blocks=(('Case-B', 'B', ''),), thin_flicker=4,
                            legend_options=single_column_legend)
        runs = {(Z, v): add_wind_columns(load_run(Z, 'B', v)) for Z in Z_LABELS for v in semiconvection}
        print('--- Case B semi-convection'); hydrogen_table(runs, semiconvection); wr_table(runs)

    winds = {'original': r'N\&L, $X_\mathrm{H}<0.4$', 'SV2020': r'S\&V20, $X_\mathrm{H}<0.4$',
             'XH0.6': r'N\&L, $X_\mathrm{H}<0.6$', 'XH0.2': r'N\&L, $X_\mathrm{H}<0.2$',
             'XH0': r'N\&L, $X_\mathrm{H}\leq0$'}
    for case in [c for c in 'AB' if f'winds_{c}' in todo]:
        _, runs = plot_evolution(case, winds, [TOL[0], TOL[5], TOL[1], 'k', '0.55'], name=f'Case_{case}_winds_evolution',
                                 model_legend=((2, 0), dict(ncol=2, fontsize=6, columnspacing=0.6,
                                                            labelspacing=0.1, borderaxespad=0.1)))
        print(f'--- Case {case} winds'); hydrogen_table(runs, winds); wr_table(runs)

    if 'winds_AB' in todo:
        models = {v: winds[v] + (' (default)' if v == 'original' else '')
                  for v in ('original', 'SV2020', 'XH0.6', 'XH0.2')}
        styles = [dict(color=TOL[0], lw=2.2), dict(color=TOL[5]), dict(color=TOL[1], ls=(0, (3, 1.5)), lw=1.2),
                  dict(color='0.35')]
        plot_winds_combined(models, styles)
        if 'stacked' in todo:
            plot_winds_combined(models, styles, side_by_side=False, name='Case_AB_winds_evolution_stacked')

    ms_winds = {'original': 'Vink+01', 'MSVink0.33': r'Vink+01 $/\,3$', 'MSVS21': r'V\&S21',
                'MSKrticka25': r'Krti\v{c}ka+25', 'MSBjorklund23': r'Bj\"orklund+23'}
    if 'MS_winds' in todo:
        _, runs = plot_evolution('B', ms_winds, [TOL[0], '0.55', TOL[1], TOL[5], 'k'],
                                 name='Case_B_MS_winds_evolution', xlim=(4.3, 5.3),
                                 rlof_label='RLOF (Vink+01)',  # the other winds shift it in time
                                 model_legend=((3, -1), dict(ncol=2, fontsize=6, columnspacing=0.6,
                                                             labelspacing=0.1, borderaxespad=0.1)))
        print('--- Case B main-sequence winds'); hydrogen_table(runs, ms_winds); wr_table(runs)
        ms_table(runs)

    if 'MS_winds_postMS' in todo:
        models = {**ms_winds, 'original': 'Vink+01 (default)'}
        plot_winds_combined(models, single_column_styles, name='Case_B_MS_winds_postMS_evolution',
                            xlim=(4.54, 5.28), blocks=(('Case-B', 'B', '_postMS'),), thin_flicker=20,
                            rlof_label='RLOF (default)', legend_options=single_column_legend)

    mt = {'original': 'Kolb after TAMS (grid)', 'contact': 'contact throughout'}
    if 'contact' in todo:
        below_label = dict(loc='upper right', bbox_to_anchor=(1, 0.77))  # under the metallicity
        _, runs = plot_evolution('B', mt, [TOL[0], TOL[5]], metallicities=(0.45, 0.1),
                                 name='Case_B_contact_vs_Kolb_evolution',
                                 model_legend=((1, 1), {}), n_rows=2, figsize=(AA_COLUMN_WIDTH, 2.7),
                                 margins=dict(left=0.15, right=0.985, top=0.98, bottom=0.145),
                                 legends=(((0, 1), below_label), ((1, 0), {}), ((0, 0), below_label)),
                                 legend_options=dict(fontsize=6, handlelength=1.5))
        print('--- Case B contact vs Kolb'); hydrogen_table(runs, mt); wr_table(runs)
