"""Period distribution of the 0.2 Zsun WR binaries with the default and the Xu et al. (2025) selection.

Compares the default WR selection (tau > 1.5) with the luminosity selection of Xu et al. (2025),
log L/Lsun > 5.6 without an optical-depth cut (limit from Shenar et al. 2020). The other criteria
of classify_WR are kept (X_H <= 0.5, no core-H burning WNL). Curves are scaled to the number of WR
stars in the default selection.

Usage: python SMC_luminosity_selection.py
"""
import matplotlib.pyplot as plt
import numpy as np
from posydon.popsyn.distributions import PowerLawPeriod
from scipy.stats import gaussian_kde

from wr_population.classification import classify_WR, make_binary_mask
from wr_population.io import SMC_binary_periods, load_metallicity
from wr_population.paths import FIGURE_DIR
from wr_population.plotting import METALLICITY_COLOURS, plot_period_histogram, use_posydon_style

METALLICITY = 0.2
LOG_L_MIN = 5.6
AA_COLUMN_WIDTH = 88 / 25.4  # inch
LOG_P_RANGE = (-1.0, 6.0)


def wr_selections(d):
    """Boolean masks (binaries only) of the default and luminosity WR selections for a `load_metallicity` dict."""
    binary = make_binary_mask(d)
    default = np.any(classify_WR(d), axis=0)
    no_tau_cut = np.any(classify_WR({**d, 'optical_depth': np.full(len(d['L']), np.inf)}), axis=0)
    luminous = no_tau_cut & (np.log10(d['L']) > LOG_L_MIN)
    return binary & default, binary & luminous


def plot_period_selections(period, weights, selections):
    """KDE of log10(P) for the (default, luminous) selections."""
    fig, ax = plt.subplots(figsize=(AA_COLUMN_WIDTH, 2.6))
    fig.subplots_adjust(left=0.135, right=0.985, top=0.98, bottom=0.32)
    x = np.linspace(*LOG_P_RANGE, 1000)
    ax.plot(10**x, PowerLawPeriod(p_min=0.75, p_max=6000.0, slope=0.0).pdf(10**x), ':', color='black',
            lw=2, alpha=0.3, label='ZAMS distribution')
    plot_period_histogram(ax, SMC_binary_periods(), n_bins=40, log_p_range=LOG_P_RANGE, scale=0.1,
                          label='Observations')

    styles = [dict(color='black', ls='--', alpha=0.8, label=r'$\tau>1.5$ (default)'),
              dict(color=METALLICITY_COLOURS[METALLICITY],
                   label=rf'$\log L/L_\odot>{LOG_L_MIN}$ (Xu+25)')]
    total = weights[selections[0]].sum()
    for mask, style in zip(selections, styles):
        kde = gaussian_kde(np.log10(period[mask]), weights=weights[mask], bw_method=0.1)
        ax.plot(10**x, kde(x) * weights[mask].sum() / total, lw=2, **style)
        wide = weights[mask & (period > 100)].sum()
        print(f"{style['label']}: N = {weights[mask].sum() / total:.2f}, "
              f"P > 100 d: {wide / weights[mask].sum():.3f}")

    ax.set_xlabel(r'$\log_{10}(P/\mathrm{days})$')
    ax.set_xscale('log')
    ax.set_xlim(1e-1, 5e5)
    ax.set_xticks([0.1, 1, 10, 100, 1000, 10000, 100000])
    ax.set_xticklabels(['-1', '0', '1', '2', '3', '4', '5'])
    ax.set_ylim(0, 0.6)
    ax.set_ylabel('PDF')
    ax.text(0.97, 0.88, r'$0.2Z_\odot$ (SMC)', transform=ax.transAxes, ha='right')
    ax.legend(bbox_to_anchor=(-0.05, -0.24), loc='upper left', ncol=2, columnspacing=1.0)
    return fig


if __name__ == '__main__':
    use_posydon_style()
    data = load_metallicity(METALLICITY)
    fig = plot_period_selections(data['period'], data['weight'] * data['model_weight'], wr_selections(data))
    with plt.rc_context({'savefig.bbox': 'standard'}):  # no tight bbox: keeps the exact A&A width
        for ext in ('pdf', 'png'):
            fig.savefig(FIGURE_DIR / ext / f'SMC_luminosity_selection.{ext}', dpi=300)
