"""Plot the gap of our full method over each ablated variant.

For every metric X, dataset, and label-ratio config this computes

    gap = X_PCAD_full - X_ablated

where ``X_PCAD_full`` is our full method, read from results.xlsx (the same
spreadsheet plot_results.py parses), and ``X_ablated`` is an ablated variant
read from a sweep CSV (perf-class-new-setting.csv). Each ablation zeroes one of
the four loss-component weights ``coeff = [sad, pred, dir, cluster]``:

    [0, 4.8, 5, 1.7] -> w/o SAD       [1, 4.8, 0, 1.7] -> w/o Dir
    [1, 0, 5, 1.7]   -> w/o Pred      [1, 4.8, 5, 0]   -> w/o Cluster

A positive bar means the full method beats the ablated variant (the ablated
component helps); a negative bar means removing it helped.

The figure stacks both settings in one plot: one row per metric (detection
metrics first, then classification), one column per dataset. Within each subplot
the x-axis lists the ablations -- separated by dashed lines -- and bars are
grouped by config (the config set depends on the metric's setting).

Usage:
    python src/visualization/plot_ablation.py
"""
import argparse
import ast
import math
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch

from plot_results import CONFIG_BLOCKS, XLSX_PATH, load_results

CONFIG_COLORS = ['#0072B2', '#E69F00', '#009E73', '#D55E00', '#CC79A7']

# Default ablation CSV (sits at the repo root alongside the scripts dir).
CSV_PATH = os.path.join(
    os.path.dirname(__file__), '..', '..', 'perf-class-new-setting.csv')

# Our full method, as named in results.xlsx.
FULL_METHOD = 'PCAD_full'

# coeff index -> human-readable loss component (coeff = [sad, pred, dir, cluster]).
COMPONENT_NAMES = ['SAD', 'Pred', 'Cont', 'Cluster']

# Metrics per setting; rows of the combined figure are detection then classification.
DETECTION_METRICS = ['test_auc', 'bin_f1', 'bin_acc', 'bin_recall', 'mcc']
CLASSIFICATION_METRICS = ['f1_macro', 'f1_weighted', 'mh_acc', 'mh_recall']

# Which label-ratio tuple [rp, rko, rkn] each spreadsheet column block stands for.
# Mirrors plot_results.CONFIG_BLOCKS / the per-block headers and lets us line up
# an xlsx block with the matching CSV ``ratios`` row.
BLOCK_RATIOS = {
    0: (0.01, 0.0, 0.01),
    1: (0.05, 0.05, 0.05),
    2: (0.05, 0.1, 0.1),
    3: (0.01, 0.01, 0.01),
}

# Stable color per config block, so blocks shared across settings (1, 2) keep the
# same hue and the two distinct first scenarios (0 vs 3) are told apart.
BLOCK_COLORS = {b: CONFIG_COLORS[i % len(CONFIG_COLORS)] for i, b in enumerate([0, 1, 2, 3])}

# A few metrics carry a prettier name in the spreadsheet than in the CSV.
XLSX_TO_CSV_METRIC = {
    'P_aff (UAff)': 'p_aff',
    'R_aff (NAff)': 'r_aff',
    'F_aff': 'f_aff',
}

# The spreadsheet uses short display names; the CSV uses the raw dataset ids.
# Anything not listed here is assumed to match on both sides (e.g. ALFA, Pegasus).
XLSX_TO_CSV_DATASET = {
    'Spoofing multi': 'spoofing_multi_profile',
    'Spoofing-wind': 'spoofing_wind',
    'PegAnomaly': 'Pegasus',
}


def ablation_label(coeff):
    """Return e.g. 'w/o SAD' for the single zeroed component, or None if full."""
    zeros = [i for i, v in enumerate(coeff) if float(v) == 0.0]
    if len(zeros) == 1:
        return f'w/o {COMPONENT_NAMES[zeros[0]]}'
    return None  # no (or multiple) zeros -> not a single-component ablation


def load_ablations(csv_path):
    """Parse the sweep CSV into ablations[label][dataset][ratios] = {metric: value}.

    ``ratios`` is a normalized (rp, rko, rkn) float tuple. Returns the table and
    the ordered list of ablation labels found.
    """
    df = pd.read_csv(csv_path)
    ablations = {}
    order = []
    for _, row in df.iterrows():
        coeff = ast.literal_eval(str(row['coeff']))
        label = ablation_label(coeff)
        if label is None:
            continue
        if label not in ablations:
            ablations[label] = {}
            order.append(label)
        dataset = str(row['dataset'])
        ratios = tuple(float(x) for x in ast.literal_eval(str(row['ratios'])))
        metrics = {c: row[c] for c in df.columns
                   if c not in ('name', 'sweep', 'dataset', 'seed', 'coeff', 'ratios')}
        ablations[label].setdefault(dataset, {})[ratios] = metrics
    if not order:
        raise ValueError(f'No single-component ablations found in {csv_path}')
    return ablations, order


def _ablated_value(ablations, label, dataset, cfg, metric):
    ratios = BLOCK_RATIOS[cfg]
    csv_dataset = XLSX_TO_CSV_DATASET.get(dataset, dataset)
    by_ratio = ablations.get(label, {}).get(csv_dataset)
    if by_ratio is None or ratios not in by_ratio:
        raise ValueError(
            f'CSV missing run: ablation={label}, dataset={csv_dataset}, '
            f'ratios={ratios} (config block {cfg})')
    csv_metric = XLSX_TO_CSV_METRIC.get(metric, metric)
    if csv_metric not in by_ratio[ratios]:
        raise ValueError(f'CSV has no metric column "{csv_metric}" (for "{metric}")')
    return float(by_ratio[ratios][csv_metric])


def compute_gaps(results, ablations, datasets, metrics, ablation_order, metric_blocks):
    """gaps[metric][dataset][cfg][ablation] = full - ablated.

    ``metric_blocks[metric]`` gives the config blocks to use for that metric.
    """
    gaps = {}
    for metric in metrics:
        gaps[metric] = {}
        for dataset in datasets:
            gaps[metric][dataset] = {}
            for cfg in metric_blocks[metric]:
                ours, _ = results[dataset][cfg].get(FULL_METHOD, {}).get(
                    metric, (float('nan'), float('nan')))
                if math.isnan(ours):
                    raise ValueError(
                        f'results.xlsx missing {FULL_METHOD}: dataset={dataset}, '
                        f'metric={metric}, config={cfg}')
                gaps[metric][dataset][cfg] = {}
                for label in ablation_order:
                    ablated = _ablated_value(ablations, label, dataset, cfg, metric)
                    if math.isnan(ablated):
                        raise ValueError(
                            f'CSV value is NaN: ablation={label}, dataset={dataset}, '
                            f'metric={metric}, config={cfg}')
                    gaps[metric][dataset][cfg][label] = ours - ablated
    return gaps


def print_average_gaps(gaps, datasets, metrics, ablation_order, metric_blocks,
                       config_labels):
    """Print the gap averaged over the (four) datasets."""
    print(f'\nGap (full - ablated) averaged over {len(datasets)} datasets '
          f'[{", ".join(datasets)}]:\n')
    for metric in metrics:
        config_blocks = metric_blocks[metric]
        print(f'{metric}:')
        for label in ablation_order:
            per_cfg = []
            for cfg in config_blocks:
                vals = [gaps[metric][d][cfg][label] for d in datasets]
                per_cfg.append(sum(vals) / len(vals))
            cfg_str = '  '.join(
                f'{config_labels[cfg]}: {avg:+.4f}'
                for cfg, avg in zip(config_blocks, per_cfg))
            overall = sum(per_cfg) / len(per_cfg)
            print(f'  {label:<12} {overall:+.4f}   ({cfg_str})')
        print()


def plot_gaps(gaps, datasets, metrics, ablation_order, config_labels, metric_blocks,
              save_dir, row_height=1.7, show=True, save=True):
    n_rows = len(metrics)
    n_cols = len(datasets)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(4 * n_cols, row_height * n_rows),
                             squeeze=False)
    x = np.arange(len(ablation_order))

    for r, metric in enumerate(metrics):
        config_blocks = metric_blocks[metric]
        n_cfg = len(config_blocks)
        bar_w = 0.8 / n_cfg
        offsets = (np.arange(n_cfg) - (n_cfg - 1) / 2) * bar_w

        # Shared y-range for the whole row (per metric), with a small margin.
        vals_all = [gaps[metric][d][cfg][label]
                    for d in datasets
                    for cfg in config_blocks for label in ablation_order]
        lo, hi = min(vals_all + [0.0]), max(vals_all + [0.0])
        pad = 0.05 * (hi - lo) if hi > lo else 1.0
        ylim = (lo - pad, hi + pad)

        for c, dataset in enumerate(datasets):
            ax = axes[r][c]
            for i, cfg in enumerate(config_blocks):
                vals = [gaps[metric][dataset][cfg][label] for label in ablation_order]
                ax.bar(x + offsets[i], vals, width=bar_w, color=BLOCK_COLORS[cfg],
                       edgecolor='black', linewidth=0.5, label=config_labels[cfg])
            ax.axhline(0, color='black', linewidth=1.0)
            # Dashed separators between the ablations on the x-axis.
            for xv in x[:-1]:
                ax.axvline(xv + 0.5, color='0.6', linestyle='--', linewidth=0.8)
            ax.set_ylim(ylim)
            ax.set_xlim(x[0] - 0.5, x[-1] + 0.5)
            ax.set_xticks(x)
            if r == n_rows - 1:
                ax.set_xticklabels(ablation_order, rotation=45, ha='right')
            else:
                ax.set_xticklabels([])
            if r == 0:
                ax.set_title(dataset)
            if c == 0:
                ax.set_ylabel(metric)
            ax.grid(axis='y', color='0.85', linewidth=0.8)
            ax.set_axisbelow(True)
            ax.spines[['top', 'right']].set_visible(False)

    # Legend covering every config block that appears across both settings.
    seen, handles = [], []
    for metric in metrics:
        for cfg in metric_blocks[metric]:
            lbl = config_labels[cfg]
            if lbl not in seen:
                seen.append(lbl)
                handles.append(Patch(facecolor=BLOCK_COLORS[cfg], edgecolor='black', label=lbl))
    fig.legend(handles, seen, loc='upper center', bbox_to_anchor=(0.5, 1.01),
               ncol=len(seen), frameon=False)
    fig.tight_layout()

    if save:
        os.makedirs(save_dir, exist_ok=True)
        out_path = os.path.join(save_dir, 'ablation_gap_combined.pdf')
        fig.savefig(out_path, bbox_inches='tight')
        print(f'Saved figure to {out_path}')
    if show:
        plt.show()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--xlsx', default=XLSX_PATH, help='Path to results.xlsx (our full method)')
    parser.add_argument('--csv', default=CSV_PATH, help='Path to the ablation sweep CSV')
    parser.add_argument('--save-dir', default='./figures', help='Directory to save the figure')
    parser.add_argument('--row-height', type=float, default=1.7,
                        help='Height (inches) per metric row; lower = shorter figure')
    parser.add_argument('--no-show', action='store_true', help='Only save the figure, do not open a window')
    parser.add_argument('--no-save', action='store_true', help='Only show the figure, do not save it to disk')
    args = parser.parse_args()

    # Combined metric list (detection rows first, then classification) and the
    # config blocks each metric uses.
    metrics = DETECTION_METRICS + CLASSIFICATION_METRICS
    metric_blocks = {m: CONFIG_BLOCKS['detection'] for m in DETECTION_METRICS}
    metric_blocks.update({m: CONFIG_BLOCKS['classification'] for m in CLASSIFICATION_METRICS})

    results, datasets, all_methods, config_labels = load_results(args.xlsx)
    if FULL_METHOD not in all_methods:
        parser.error(f'"{FULL_METHOD}" not found in {args.xlsx}. Methods: {all_methods}')

    needed_blocks = sorted({b for blocks in metric_blocks.values() for b in blocks})
    missing = [b for b in needed_blocks if b >= len(config_labels) or config_labels[b] is None]
    if missing:
        parser.error(
            f'Need column block(s) {missing}, but the spreadsheet only has '
            f'{len(config_labels)} block(s).')

    ablations, ablation_order = load_ablations(args.csv)

    print(f'Full method: {FULL_METHOD} (from {os.path.basename(args.xlsx)})')
    print(f'Ablations:   {ablation_order} (from {os.path.basename(args.csv)})')
    print(f'Datasets:    {datasets}')

    gaps = compute_gaps(results, ablations, datasets, metrics, ablation_order, metric_blocks)
    print_average_gaps(gaps, datasets, metrics, ablation_order, metric_blocks, config_labels)
    plot_gaps(gaps, datasets, metrics, ablation_order, config_labels, metric_blocks,
              args.save_dir, row_height=args.row_height,
              show=not args.no_show, save=not args.no_save)
