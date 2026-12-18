#!/usr/bin/env python

__date__ = '2026-12-17'
__version__ = '0.0.1'

# Marker genes for the final subclusters of one cell type, plus a dotplot of the most
# informative ones.
#
# Runs downstream of 006a-qc_clusters_keras.py, which picks the optimum leiden resolution and
# writes results/{tissue}/objects/adata_clusters_post_clusterQC.h5ad with the final labels in
# obs['leiden'].
#
# IMPORTANT - the "None" case. 006a writes the literal string "None" into optim_resolution.txt
# when no resolution had every cluster above MCC_thresh, i.e. the cell type does not subcluster
# reproducibly. There are no clusters worth finding markers for, so this script writes its
# outputs as empty-but-valid and stops. It deliberately does NOT fall back to a "best
# available" resolution: reporting markers for clusters we just declared irreproducible would
# be exactly the false impression that None exists to avoid.
#
# Expression comes from the FULL gene space (adata_unfilt_log1p_cp10k.h5ad), not from the
# post-QC object, which is cut down to the 3000 HVGs used for clustering. Markers restricted
# to the genes that defined the clustering would be circular and would miss most of the
# interpretable ones.

import argparse
import os
import sys
import textwrap

import numpy as np
import pandas as pd
import scipy.sparse as sp

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import scanpy as sc


# Column order for both marker tables, so the "skipped" stubs match the real thing.
MARKER_COLUMNS = [
    "tissue", "cluster", "gene", "ENS", "rank", "score", "log2fc",
    "pval", "pval_adj", "pct_in", "pct_out", "pct_diff",
    "mean_in", "mean_out", "n_cells_cluster", "n_cells_rest",
]


def natural_key(label):
    """Sort CD4_CM_2 before CD4_CM_10. Plain sorted() puts '10' first, which reads badly
    on the dotplot once a cell type has more than nine subclusters."""
    import re
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r'(\d+)', str(label))]


def read_optim_resolution(path):
    """Return the optimum resolution as a float, or None if 006a recorded no passing one."""
    with open(path) as fh:
        raw = fh.read().strip()
    if raw == "" or raw.lower() == "none":
        return None
    return float(raw)


def write_empty_outputs(status_msg, options):
    """Write valid-but-empty outputs so the rule completes without implying a result."""
    print(f"SKIPPING marker genes for {options.tissue}: {status_msg}")
    empty = pd.DataFrame(columns=MARKER_COLUMNS)
    empty.to_csv(options.out_all, sep="\t", index=False, compression="gzip")
    empty.to_csv(options.out_filtered, sep="\t", index=False, compression="gzip")
    with open(options.out_status, "w") as fh:
        fh.write(f"skipped\t{options.tissue}\t{status_msg}\n")
    # A placeholder panel, so an empty figure is never mistaken for "no markers found".
    fig, ax = plt.subplots(figsize=(9, 3.5))
    ax.axis("off")
    ax.text(0.5, 0.5,
            f"{options.tissue}\n\nNO DOTPLOT\n\n" + textwrap.fill(status_msg, 72),
            ha="center", va="center", fontsize=12)
    fig.savefig(options.out_dotplot, bbox_inches="tight", dpi=150)
    plt.close(fig)


def pct_expressing(X, mask):
    """Fraction of cells in `mask` with a non-zero value, per gene."""
    sub = X[mask]
    if sp.issparse(sub):
        return np.asarray((sub > 0).sum(axis=0)).ravel() / max(sub.shape[0], 1)
    return (sub > 0).sum(axis=0) / max(sub.shape[0], 1)


def mean_expression(X, mask):
    sub = X[mask]
    if sp.issparse(sub):
        return np.asarray(sub.mean(axis=0)).ravel()
    return np.asarray(sub.mean(axis=0)).ravel()


def filter_markers(all_markers, options):
    """Apply the standard marker filters and rank what survives, within each cluster."""
    keep = (
        (all_markers["pval_adj"] < options.max_pval_adj) &
        (all_markers["log2fc"] >= options.min_log2fc) &
        (all_markers["pct_in"] >= options.min_pct_in) &
        (all_markers["pct_out"] <= options.max_pct_out) &
        (all_markers["pct_diff"] >= options.min_pct_diff)
    )
    sort_col = "score" if options.rank_by == "score" else "log2fc"
    filtered = all_markers[keep].copy()
    filtered = filtered.sort_values(["cluster", sort_col], ascending=[True, False])
    filtered["rank_filtered"] = filtered.groupby("cluster").cumcount() + 1
    return filtered, sort_col


def select_plot_groups(filtered, kept, options, sort_col):
    """Top markers per cluster for the dotplot, each gene assigned to one cluster only.

    A gene can be a significant marker for several clusters. Showing it once per cluster
    makes the plot wide and the group brackets meaningless, so it is kept only for the
    cluster where it scores highest.
    """
    top = filtered[filtered["rank_filtered"] <= options.top_n]
    best = top.sort_values(sort_col, ascending=False).drop_duplicates("gene")
    plot_groups = {}
    for grp in kept:
        genes = (best[best["cluster"] == grp]
                 .sort_values(sort_col, ascending=False)["gene"].tolist())
        if genes:
            plot_groups[grp] = genes
    return plot_groups


def main():
    parser = argparse.ArgumentParser(
        description="Marker genes and dotplot for the final subclusters of one cell type.")
    parser.add_argument('-t', '--tissue', dest='tissue', required=True,
                        help='Cell type / tissue wildcard.')
    parser.add_argument('-orf', '--optim_resolution_f', dest='optim_resolution_f', required=True,
                        help='results/{tissue}/tables/optim_resolution.txt')
    parser.add_argument('-ch', '--cluster_h5', dest='cluster_h5', required=True,
                        help='adata_clusters_post_clusterQC.h5ad - source of the final labels.')
    parser.add_argument('-fh', '--full_h5', dest='full_h5', required=True,
                        help='adata_unfilt_log1p_cp10k.h5ad - full gene space expression.')
    parser.add_argument('-cc', '--cluster_col', dest='cluster_col', default='leiden',
                        help='obs column holding the final cluster labels. Default: leiden')
    parser.add_argument('-l', '--layer', dest='layer', default='log1p_cp10k',
                        help='Layer of --full_h5 to test on. Default: log1p_cp10k')
    parser.add_argument('-m', '--method', dest='method', default='wilcoxon',
                        help='scanpy rank_genes_groups method. Default: wilcoxon')
    # Marker filtering
    parser.add_argument('--max_pval_adj', dest='max_pval_adj', type=float, default=0.05)
    parser.add_argument('--min_log2fc', dest='min_log2fc', type=float, default=0.5)
    parser.add_argument('--min_pct_in', dest='min_pct_in', type=float, default=0.25,
                        help='Min fraction of cells IN the cluster expressing. Default: 0.25')
    parser.add_argument('--max_pct_out', dest='max_pct_out', type=float, default=0.6,
                        help='Max fraction of all OTHER cells expressing. Default: 0.6')
    parser.add_argument('--min_pct_diff', dest='min_pct_diff', type=float, default=0.1,
                        help='Min (pct_in - pct_out). Specificity. Default: 0.1')
    parser.add_argument('--top_n', dest='top_n', type=int, default=5,
                        help='Markers per cluster to plot. Default: 5')
    parser.add_argument('--rank_by', dest='rank_by', default='score',
                        choices=['score', 'log2fc'],
                        help='Order markers within a cluster by this. Default: score')
    # Gene / cluster universe
    parser.add_argument('--min_cells_gene', dest='min_cells_gene', type=int, default=10,
                        help='Drop genes detected in fewer cells than this. Default: 10')
    parser.add_argument('--min_cells_cluster', dest='min_cells_cluster', type=int, default=10,
                        help='Drop clusters smaller than this from the test. Default: 10')
    parser.add_argument('--keep_mito_ribo', dest='keep_mito_ribo', action='store_true',
                        help='Keep mitochondrial and ribosomal genes (dropped by default).')
    parser.add_argument('--standard_scale', dest='standard_scale', default='var',
                        choices=['var', 'group', 'none'],
                        help="Dotplot colour scaling. Default: var (0-1 per gene)")
    # Outputs
    parser.add_argument('--out_all', dest='out_all', required=True)
    parser.add_argument('--out_filtered', dest='out_filtered', required=True)
    parser.add_argument('--out_dotplot', dest='out_dotplot', required=True)
    parser.add_argument('--out_status', dest='out_status', required=True)

    options = parser.parse_args()
    for f in (options.out_all, options.out_filtered, options.out_dotplot, options.out_status):
        os.makedirs(os.path.dirname(f), exist_ok=True)

    # ---------------------------------------------------------------- optimum resolution
    use_res = read_optim_resolution(options.optim_resolution_f)
    if use_res is None:
        write_empty_outputs(
            "optim_resolution.txt is None - no resolution had all clusters above the MCC "
            "threshold, so there is no reproducible subclustering to find markers for.",
            options)
        return
    print(f"Optimum resolution for {options.tissue}: {use_res}")

    # ---------------------------------------------------------------- cluster labels
    clusters = sc.read_h5ad(options.cluster_h5, backed='r').obs[options.cluster_col]
    clusters = clusters.astype(str)
    counts = clusters.value_counts()
    print(f"{len(counts)} clusters, sizes:\n{counts.to_string()}")

    too_small = counts[counts < options.min_cells_cluster].index.tolist()
    if too_small:
        print(f"Dropping clusters with < {options.min_cells_cluster} cells: {too_small}")
        clusters = clusters[~clusters.isin(too_small)]

    kept = sorted(clusters.unique(), key=natural_key)
    if len(kept) < 2:
        write_empty_outputs(
            f"only {len(kept)} cluster(s) with >= {options.min_cells_cluster} cells at "
            f"resolution {use_res}; marker genes need at least two groups to compare.",
            options)
        return

    # ---------------------------------------------------------------- expression
    print(f"Reading full gene space: {options.full_h5}")
    adata = sc.read_h5ad(options.full_h5)
    adata.var_names_make_unique()
    adata = adata[adata.obs.index.isin(clusters.index)].copy()
    if options.layer in adata.layers:
        adata.X = adata.layers[options.layer]
    else:
        raise ValueError(f"--layer {options.layer} not in {list(adata.layers)}")
    for lay in list(adata.layers):
        del adata.layers[lay]   # X already holds what we need; free the rest
    adata.obs[options.cluster_col] = clusters.reindex(adata.obs.index).astype('category')
    print(f"Testing on {adata.shape[0]} cells x {adata.shape[1]} genes")

    # Gene universe: drop the barely-detected, and (by default) mito/ribo, which dominate
    # marker lists without saying anything about cell identity.
    sc.pp.filter_genes(adata, min_cells=options.min_cells_gene)
    if not options.keep_mito_ribo:
        flags = [c for c in ("gene_group__mito_transcript", "gene_group__mito_protein",
                             "gene_group__ribo_protein", "gene_group__ribo_rna")
                 if c in adata.var.columns]
        if flags:
            drop = np.zeros(adata.shape[1], dtype=bool)
            for c in flags:
                drop |= adata.var[c].values.astype(bool)
            print(f"Dropping {int(drop.sum())} mito/ribo genes ({', '.join(flags)})")
            adata = adata[:, ~drop].copy()
    print(f"After gene filtering: {adata.shape[1]} genes")

    # ---------------------------------------------------------------- rank genes
    print(f"rank_genes_groups: method={options.method}")
    sc.tl.rank_genes_groups(adata, groupby=options.cluster_col, method=options.method)

    X = adata.X
    labels = adata.obs[options.cluster_col].values
    ens_map = adata.var['ENS'].to_dict() if 'ENS' in adata.var.columns else {}

    frames = []
    for grp in kept:
        df = sc.get.rank_genes_groups_df(adata, group=grp)
        df = df.rename(columns={"names": "gene", "logfoldchanges": "log2fc",
                                "pvals": "pval", "pvals_adj": "pval_adj",
                                "scores": "score"})
        mask_in = (labels == grp)
        mask_out = ~mask_in
        pin = pd.Series(pct_expressing(X, mask_in), index=adata.var_names)
        pout = pd.Series(pct_expressing(X, mask_out), index=adata.var_names)
        min_ = pd.Series(mean_expression(X, mask_in), index=adata.var_names)
        mout = pd.Series(mean_expression(X, mask_out), index=adata.var_names)
        df["tissue"] = options.tissue
        df["cluster"] = grp
        df["ENS"] = df["gene"].map(ens_map)
        df["pct_in"] = df["gene"].map(pin)
        df["pct_out"] = df["gene"].map(pout)
        df["pct_diff"] = df["pct_in"] - df["pct_out"]
        df["mean_in"] = df["gene"].map(min_)
        df["mean_out"] = df["gene"].map(mout)
        df["n_cells_cluster"] = int(mask_in.sum())
        df["n_cells_rest"] = int(mask_out.sum())
        df["rank"] = np.arange(1, len(df) + 1)
        frames.append(df[MARKER_COLUMNS])

    all_markers = pd.concat(frames, ignore_index=True)
    all_markers.to_csv(options.out_all, sep="\t", index=False, compression="gzip")
    print(f"Wrote {len(all_markers)} gene x cluster rows to {options.out_all}")

    # ---------------------------------------------------------------- filter
    filtered, sort_col = filter_markers(all_markers, options)
    filtered.to_csv(options.out_filtered, sep="\t", index=False, compression="gzip")
    n_per = filtered.groupby("cluster").size()
    print(f"Markers passing filters per cluster:\n{n_per.to_string()}")

    if filtered.empty:
        write_empty_outputs(
            f"no genes passed the marker filters (padj<{options.max_pval_adj}, "
            f"log2fc>={options.min_log2fc}, pct_in>={options.min_pct_in}, "
            f"pct_out<={options.max_pct_out}, pct_diff>={options.min_pct_diff}).",
            options)
        return

    # ---------------------------------------------------------------- dotplot
    # One gene is shown once only: assign it to the cluster where it ranks highest, so the
    # dotplot stays readable and the group brackets mean something.
    plot_groups = select_plot_groups(filtered, kept, options, sort_col)
    n_genes = sum(len(g) for g in plot_groups.values())
    print(f"Plotting {n_genes} unique genes across {len(plot_groups)} clusters")

    std = None if options.standard_scale == "none" else options.standard_scale
    sc.pl.dotplot(
        adata, var_names=plot_groups, groupby=options.cluster_col,
        standard_scale=std, show=False,
        figsize=(max(6.0, 0.32 * n_genes), max(3.0, 0.45 * len(kept) + 1.5)),
    )
    fig = plt.gcf()
    fig.savefig(options.out_dotplot, bbox_inches="tight", dpi=200)
    plt.close(fig)
    print(f"Saved dotplot to {options.out_dotplot}")

    with open(options.out_status, "w") as fh:
        fh.write(f"ok\t{options.tissue}\tresolution={use_res}\tclusters={len(kept)}\t"
                 f"markers_passing={len(filtered)}\tgenes_plotted={n_genes}\n")


if __name__ == '__main__':
    main()
