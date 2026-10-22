"""Generate the figure and both paper tables as CSV files."""

import csv
import json

from .models import ALGORITHMS

NAMES = {
    'Perm': 'Regular-Prange',
    'Rep': 'Regular-BJMM',
    'QPrange': 'regular-QPrange',
    'QBJMM': 'regular-QBJMM',
}
LEGEND_NAMES = {**NAMES, 'Perm': 'Regular-Prange (ES24)', 'Rep': 'Regular-BJMM (ES24)'}
COLORS = {'Perm': '#4a5568', 'Rep': '#a55313', 'QPrange': '#2563a6', 'QBJMM': '#00846a'}


def run(data_dir, output_dir):
    # Import only when rendering, after the entry point sets a writable cache.
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    data = json.loads((data_dir/'worst_case.json').read_text())
    maxima = json.loads((data_dir/'maxima.json').read_text())
    rounded = json.loads((data_dir/'rounding.json').read_text())
    figures, tables = output_dir/'figures', output_dir/'tables'
    figures.mkdir(parents=True, exist_ok=True)
    tables.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11, 'pdf.fonttype': 42,
                         'axes.spines.top': False, 'axes.spines.right': False,
                         'axes.unicode_minus': False})
    fig, ax = plt.subplots(figsize=(7.1, 4.5))
    for algorithm in ALGORITHMS:
        points = {r['kappa']: r['algorithms'][algorithm]['time'] for r in data['rows']}
        peak = maxima[algorithm]
        points.update({p['kappa']: p['time'] for p in peak['rate_evaluations']})
        points[peak['kappa']] = peak['time']
        ax.plot(sorted(points), [points[k] for k in sorted(points)], color=COLORS[algorithm],
                lw=1.7, ls='--' if algorithm in ['Perm', 'QPrange'] else '-',
                label=LEGEND_NAMES[algorithm])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, .135)
    ax.set_xticks([0, .2, .4, .6, .8, 1])
    ax.grid(axis='y', alpha=.18)
    ax.legend(frameon=False, loc='upper left', fontsize=9)
    ax.set_xlabel(r'Code rate $\kappa=k/n$')
    ax.set_ylabel(r'Time exponent $c_T$ in $T=2^{c_Tn+o(n)}$')
    fig.tight_layout(pad=.8)
    fig.savefig(figures/'worst_case_en.pdf', bbox_inches='tight',
                metadata={'CreationDate': None, 'ModDate': None})
    fig.savefig(figures/'worst_case_en.png', dpi=200, bbox_inches='tight')
    plt.close(fig)

    rounding = {row['algorithm']: row for row in rounded['rows']}

    for name, header, rows in [
        ('maxima.csv', ['algorithm', 'kappa', 'omega', 'time', 'space'],
         [[NAMES[a]]+[maxima[a][k] for k in ['kappa', 'omega', 'time', 'memory']]
          for a in ALGORITHMS]),
        ('rounding.csv', ['algorithm', 'b', 'before', 'integer_b', 'integer_b_and_v'],
         [[NAMES[a], rounding[a]['b'], rounding[a]['original_time'],
           rounding[a]['continuous_at_rounded_weight']['time'], rounding[a]['rounded']['time']]
          for a in ALGORITHMS]),
    ]:
        with (tables/name).open('w', newline='', encoding='utf-8') as stream:
            writer = csv.writer(stream)
            writer.writerow(header)
            writer.writerows(rows)

