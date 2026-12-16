#!/usr/bin/env python

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency


def load_and_format_obs(h5ad, nonmerged_wetlab_meta, qc_metrics):
    """Load obs from h5ad, add derived covariates, parse dates, compute pool-median QC metrics.

    Returns
    -------
    obs : DataFrame
        Cell-level metadata with all derived columns added.
    poolcount : DataFrame
        Per-pool sample counts (convoluted_samplename, num_samples_in_pool).
    test_collection_to_wetlab : DataFrame
        Per-sample date and transit-time table for distribution plots.
    """
    from h5py import File
    from anndata.experimental import read_elem

    f2 = File(h5ad, 'r')
    obs = read_elem(f2['obs'])

    # Pool counts from wetlab metadata
    wetlab_meta = pd.read_csv(nonmerged_wetlab_meta)
    wetlab_meta = wetlab_meta[~(wetlab_meta['Sequencing_ID'] == "Not_sequenced")]
    wetlab_meta = wetlab_meta[~(wetlab_meta['Sequencing_ID'].isna())]
    wetlab_meta['pool_participant'] = (
        wetlab_meta['Sequencing_ID'].astype(str) + "_" +
        wetlab_meta['Participant_Study_ID'].astype(str)
    )
    wetlab_meta = wetlab_meta.rename(columns={'Sequencing_ID': 'convoluted_samplename'})
    poolcount = (
        wetlab_meta[['convoluted_samplename', 'pool_participant']]
        .groupby('convoluted_samplename').nunique()
        .reset_index()
    )
    poolcount.columns = ['convoluted_samplename', 'num_samples_in_pool']
    obs = obs.merge(poolcount, on='convoluted_samplename', how='left')

    # Cell counts per sample
    cellcount = (
        obs[['convoluted_samplename', 'pool_participant']]
        .groupby('pool_participant').size()
        .reset_index()
    )
    cellcount.columns = ['pool_participant', 'num_cells_in_sample']
    obs = obs.merge(cellcount, on='pool_participant', how='left')

    # Proportion of each category per sample
    celltype_counts = (
        obs[['pool_participant', 'IBDverse_eqtl:Category']]
        .groupby(['pool_participant', 'IBDverse_eqtl:Category']).size()
        .reset_index()
    )
    celltype_counts.columns = ['pool_participant', 'IBDverse_eqtl:Category', 'count']
    total_counts = obs[['pool_participant']].groupby('pool_participant').size().reset_index()
    total_counts.columns = ['pool_participant', 'total_count']
    celltype_counts = celltype_counts.merge(total_counts, on='pool_participant', how='left')
    celltype_counts['proportion'] = celltype_counts['count'] / celltype_counts['total_count']
    celltype_counts_add = (
        celltype_counts[['pool_participant', 'IBDverse_eqtl:Category', 'proportion']]
        .pivot(index='pool_participant', columns='IBDverse_eqtl:Category', values='proportion')
        .reset_index()
    )
    obs = obs.merge(celltype_counts_add, on='pool_participant', how='left')

    # Manual corrections for known date typos
    obs['meta-Date_of_receipt_at_Laboratory_.yyyy.mm.dd.'] = obs['meta-Date_of_receipt_at_Laboratory_.yyyy.mm.dd.'].astype('string')
    _receipt_col = 'meta-Date_of_receipt_at_Laboratory_.yyyy.mm.dd.'
    _corrections = [
        ({"convoluted_samplename": "IBD-RESPONSE13764153", "participant_id": "CAM0046"}, "2023-04-13"),
        ({"convoluted_samplename": "IBD-RESPONSE14552622", "participant_id": "OXF0006"}, "2023-11-08"),
        ({"convoluted_samplename": "IBD-RESPONSE15443671"}, "2025-01-16"),
    ]
    for filters, corrected_date in _corrections:
        mask = pd.Series(True, index=obs.index)
        for col, val in filters.items():
            mask &= obs[col] == val
        obs.loc[mask, _receipt_col] = corrected_date

    # Parse mixed date formats (YYYY-MM-DD and DD-MM-YYYY)
    date_cols = [_receipt_col, 'meta-Date_of_shipment', 'meta-Sample_Collection']
    for col in date_cols:
        obs[col] = (
            obs[col]
            .astype('string')
            .str.strip()
            .str.replace('/', '-', regex=False)
            .str.replace(' ', '', regex=False)
        )
        parsed_ymd = pd.to_datetime(obs[col], format="%Y-%m-%d", errors='coerce')
        parsed_dmy = pd.to_datetime(obs[col], format="%d-%m-%Y", errors='coerce')
        obs[col] = parsed_ymd.fillna(parsed_dmy)
    for col in date_cols:
        obs[col] = pd.to_datetime(obs[col].astype('string'), errors='coerce')

    # Derived transit-time columns
    obs['collection_to_wetlab'] = (obs[_receipt_col] - obs['meta-Sample_Collection']).dt.days
    obs['shipment_to_wetlab'] = (obs[_receipt_col] - obs['meta-Date_of_shipment']).dt.days

    # Month of sample collection and distance from summer solstice (June)
    _sc_month = obs['meta-Sample_Collection'].dt.month
    obs['month_sample_collection'] = obs['meta-Sample_Collection'].dt.month_name()
    obs['months_from_solstice'] = np.minimum((_sc_month - 6) % 12, (6 - _sc_month) % 12)

    test_collection_to_wetlab = obs[[
        'convoluted_samplename', 'participant_id',
        'meta-Date_of_shipment', 'meta-date_blood_sent_sanger',
        'meta-Sample_Collection', 'meta-blood_date_collected',
        'meta-Sender', _receipt_col,
        'collection_to_wetlab', 'shipment_to_wetlab',
    ]].drop_duplicates().reset_index(drop=True)

    # Site: first 3 characters of the participant ID (part after the '_' in pool_participant)
    obs['site'] = obs['pool_participant'].str.split('_').str[1].str[:3]

    # Pool-median QC metrics
    for metric in qc_metrics:
        if metric + '-pool_median' not in obs.columns:
            print(f"... calculating {metric} pool median")
            temp = obs[[metric, 'convoluted_samplename']].groupby('convoluted_samplename').median().reset_index()
            temp.columns = ['convoluted_samplename', metric + '-pool_median']
            obs = obs.merge(temp, on='convoluted_samplename', how='left')

    return obs, poolcount, test_collection_to_wetlab


def build_ca(df, label, group_col):
    ca_local = df[[group_col, label]].groupby([group_col, label]).size().reset_index()
    ca_local.columns = [group_col, label, 'count']
    total_cells = df[[group_col]].groupby(group_col).size().reset_index()
    total_cells.columns = [group_col, 'total_cells']
    ca_local = ca_local.merge(total_cells, on=group_col, how='left')
    ca_local['proportion'] = ca_local['count'] / ca_local['total_cells']
    # small pseudocount to avoid log(0)
    eps = 1e-6
    prop_pivot = ca_local.pivot_table(index=group_col, columns=label, values='proportion', aggfunc='sum', fill_value=0)
    prop_pivot = prop_pivot.clip(lower=eps)
    log_prop = np.log(prop_pivot)
    clr_pivot = log_prop.subtract(log_prop.mean(axis=1), axis=0)
    clr_long = clr_pivot.reset_index().melt(id_vars=group_col, var_name=label, value_name='proportion_clr')
    ca_local = ca_local.merge(clr_long, on=[group_col, label], how='left')
    return ca_local


def _is_categorical(series):
    if pd.api.types.is_bool_dtype(series) or pd.api.types.is_categorical_dtype(series):
        return True
    if pd.api.types.is_object_dtype(series):
        # object columns that parse as numeric (e.g. BMI read from CSV) are continuous
        coerced = pd.to_numeric(series, errors='coerce')
        return coerced.isna().all() or coerced.isna().sum() > series.isna().sum()
    return False


def _r2_for_predictor(y, x, categorical=False, use_omega2=True):
    mask = np.isfinite(y) & pd.notna(x)
    if mask.sum() < 3:
        return np.nan
    y = y[mask]
    x = x[mask]
    n = len(y)
    if categorical:
        groups = [y[x == lvl] for lvl in pd.unique(x) if np.sum(x == lvl) > 0]
        k = len(groups)
        if k < 2 or n <= k:
            return np.nan
        grand_mean = np.mean(y)
        ss_total = np.sum((y - grand_mean) ** 2)
        if ss_total == 0:
            return np.nan
        ss_between = np.sum([len(g) * (np.mean(g) - grand_mean) ** 2 for g in groups])
        if use_omega2:
            # omega-squared: penalises for number of levels k, making variables comparable
            ms_within = (ss_total - ss_between) / (n - k)
            return (ss_between - (k - 1) * ms_within) / (ss_total + ms_within)
        # eta-squared (standard, biased upward with more levels)
        return ss_between / ss_total
    x = pd.to_numeric(x, errors='coerce').to_numpy(dtype=float)
    if np.std(x) == 0 or n < 3:
        return np.nan
    r2 = np.corrcoef(y, x)[0, 1] ** 2
    if use_omega2:
        # adjusted R^2: consistent penalty for 1 df
        return 1.0 - (1.0 - r2) * (n - 1) / (n - 2)
    return r2


def _weighted_r2(pc_meta_df, predictor, evr, pc_cols=None, use_omega2=True):
    if pc_cols is None:
        pc_cols = [col for col in pc_meta_df.columns if col.startswith('PC') and col[2:].isdigit()]

    x = pc_meta_df[predictor]
    categorical = _is_categorical(x)
    r2s = []
    for pc in pc_cols:
        if pc in pc_meta_df.columns:
            y = pc_meta_df[pc].to_numpy(dtype=float)
            r2s.append(_r2_for_predictor(y, x, categorical=categorical, use_omega2=use_omega2))
        else:
            break
    r2s = np.array(r2s, dtype=float)
    valid = np.isfinite(r2s)
    if valid.sum() == 0:
        return np.nan
    w = evr[:len(r2s)][valid]
    w = w / w.sum()
    return np.sum(r2s[valid] * w)


def permutation_pvalue(pc_meta_df, predictor, evr, n_perm=1000, seed=1, pc_cols=None, use_omega2=True):
    rng = np.random.default_rng(seed)
    obs_stat = _weighted_r2(pc_meta_df, predictor, evr, pc_cols=pc_cols, use_omega2=use_omega2)
    if not np.isfinite(obs_stat):
        return np.nan, np.nan
    if pc_cols is None:
        pc_cols = [col for col in pc_meta_df.columns if col.startswith('PC') and col[2:].isdigit()]
    x_series = pc_meta_df[predictor]
    categorical = _is_categorical(x_series)
    pc_arrs = [pc_meta_df[pc].to_numpy(dtype=float) for pc in pc_cols if pc in pc_meta_df.columns]
    if not pc_arrs:
        return np.nan, np.nan
    Y = np.column_stack(pc_arrs)
    x = x_series.to_numpy()
    valid = np.isfinite(Y).all(axis=1) & pd.notna(x)
    if valid.sum() < 3:
        return np.nan, np.nan
    Y, x = Y[valid], x[valid]
    n = len(x)
    w = evr[:Y.shape[1]].copy()
    w /= w.sum()
    if categorical:
        levels = np.unique(x)
        k = len(levels)
        y_means = Y.mean(axis=0)
        ss_total = np.sum((Y - y_means) ** 2, axis=0)
        def _perm_stat(x_perm):
            ss_between = np.zeros(Y.shape[1])
            for lvl in levels:
                mask = x_perm == lvl
                n_k = mask.sum()
                if n_k == 0:
                    continue
                ss_between += n_k * (Y[mask].mean(axis=0) - y_means) ** 2
            if use_omega2:
                ms_within = np.where(ss_total > 0, (ss_total - ss_between) / (n - k), np.nan)
                stat = np.where(
                    (ss_total > 0) & (ss_total + ms_within > 0),
                    (ss_between - (k - 1) * ms_within) / (ss_total + ms_within),
                    np.nan,
                )
            else:
                stat = np.where(ss_total > 0, ss_between / ss_total, np.nan)
            fv = np.isfinite(stat)
            return np.dot(stat[fv], w[fv]) / w[fv].sum() if fv.any() else np.nan
        perm_stats = np.array([_perm_stat(rng.permutation(x)) for _ in range(n_perm)])
    else:
        x_f = x.astype(float)
        Y_c = Y - Y.mean(axis=0)
        x_c = x_f - x_f.mean()
        norm_x_sq = np.dot(x_c, x_c)
        if norm_x_sq == 0:
            return obs_stat, 1.0
        norms_y_sq = np.einsum('ij,ij->j', Y_c, Y_c)
        perm_mat = rng.permuted(np.tile(np.arange(n), (n_perm, 1)), axis=1)
        x_perms = x_c[perm_mat]
        dots = x_perms @ Y_c
        r2_perms = dots ** 2 / (norms_y_sq * norm_x_sq)
        if use_omega2:
            r2_perms = 1.0 - (1.0 - r2_perms) * (n - 1) / (n - 2)
        perm_stats = r2_perms @ w
    p = (np.sum(perm_stats >= obs_stat) + 1) / (n_perm + 1)
    return obs_stat, p


def _sig_stars(p):
    if pd.isna(p):
        return ""
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return ""


def pseudobulk_by_label(adata, groupby='pool_participant', label='Celltypist:IBDverse_eqtl:predicted_labels',
                        min_cells=5, min_samples=30, layer='log1p_cp10k', method='mean', min_samples_per_gene=0.0, nhvgs=None):
    """
    Pseudobulk expression by label (cell type) and sample.

    For each cell type (label), aggregate expression across cells from the same sample (groupby),
    then filter for cell types with sufficient samples.

    Parameters
    ----------
    adata : AnnData
        Annotated data object
    groupby : str
        Column in adata.obs to group by (e.g., sample ID)
    label : str
        Column in adata.obs containing cell type labels
    min_cells : int
        Minimum number of cells required per groupby-label combination
    min_samples : int
        Minimum number of samples required per label to be included in output
    layer : str
        Layer to use for expression data
    method : str
        Aggregation method ('mean' or 'sum')
    min_samples_per_gene : float
        Minimum proportion of samples (0-1) in which a gene must be expressed (>0) to be retained.
        If 0.0, no filtering is applied.
    nhvgs : int, float, or None
        Number of highly variable genes to select based on variance.
        If int: select top N genes by variance
        If float (0-1): select top proportion of genes (e.g., 0.2 for top 20%)
        If None: no HVG filtering is applied
        Applied after min_samples_per_gene filtering.

    Returns
    -------
    dict
        Dictionary where keys are label values and values are DataFrames
        with genes as columns and samples (groupby values) as rows.
        Only includes labels with at least min_samples samples.
        Genes are filtered to those expressed in at least min_samples_per_gene proportion of samples.
    """
    # Get expression matrix from specified layer
    if layer in adata.layers:
        print(f"..Using layer '{layer}' for expression data")
        expr = adata.layers[layer]
    else:
        raise ValueError(f"Layer '{layer}' not found in adata.layers")

    # Convert to dense if sparse
    if hasattr(expr, 'toarray'):
        expr = expr.toarray()

    # Get metadata
    obs = adata.obs.copy()
    obs['_cell_idx'] = np.arange(len(obs))

    # Get unique labels
    labels = obs[label].dropna().unique()

    pseudobulk_dict = {}

    for lab in labels:
        print(f"....Processing label: {lab}")
        # Subset to cells with this label
        mask = obs[label] == lab
        obs_sub = obs[mask].copy()
        expr_sub = expr[mask, :]

        # Count cells per sample
        cell_counts = obs_sub.groupby(groupby).size()

        # Filter samples with enough cells
        valid_samples = cell_counts[cell_counts >= min_cells].index

        if len(valid_samples) < min_samples:
            continue

        # Filter to valid samples
        obs_sub = obs_sub[obs_sub[groupby].isin(valid_samples)]
        expr_sub = expr[obs_sub['_cell_idx'].values, :]

        # Pseudobulk: aggregate by sample
        sample_ids = obs_sub[groupby].values
        unique_samples = np.unique(sample_ids)

        pseudobulk_expr = np.zeros((len(unique_samples), expr_sub.shape[1]))

        for i, samp in enumerate(unique_samples):
            samp_mask = sample_ids == samp
            if method == 'mean':
                pseudobulk_expr[i, :] = expr_sub[samp_mask, :].mean(axis=0)
            elif method == 'sum':
                pseudobulk_expr[i, :] = expr_sub[samp_mask, :].sum(axis=0)
            else:
                raise ValueError(f"Unknown method: {method}")

        # Create DataFrame
        pseudobulk_df = pd.DataFrame(
            pseudobulk_expr,
            index=unique_samples,
            columns=adata.var_names
        )

        # Filter genes by minimum proportion of samples
        if min_samples_per_gene > 0:
            n_samples = len(unique_samples)
            min_sample_count = int(np.ceil(min_samples_per_gene * n_samples))
            genes_expressed = (pseudobulk_df > 0).sum(axis=0) >= min_sample_count
            pseudobulk_df = pseudobulk_df.loc[:, genes_expressed]
            n_genes_kept = genes_expressed.sum()
            n_genes_total = len(genes_expressed)
            print(f"......Kept {n_genes_kept}/{n_genes_total} genes expressed in >={min_samples_per_gene:.1%} of samples")

        # Filter for highly variable genes by variance
        if nhvgs is not None:
            n_genes_before_hvg = pseudobulk_df.shape[1]
            gene_vars = pseudobulk_df.var(axis=0)

            if isinstance(nhvgs, float) and 0 < nhvgs < 1:
                n_to_select = int(np.ceil(nhvgs * len(gene_vars)))
            elif isinstance(nhvgs, int) and nhvgs > 0:
                n_to_select = min(nhvgs, len(gene_vars))
            else:
                raise ValueError(f"nhvgs must be a positive int or float between 0 and 1, got {nhvgs}")

            top_var_genes = gene_vars.nlargest(n_to_select).index
            pseudobulk_df = pseudobulk_df[top_var_genes]
            print(f"......Selected {n_to_select}/{n_genes_before_hvg} highly variable genes by variance")

        pseudobulk_dict[lab] = pseudobulk_df

    return pseudobulk_dict


def pca_on_expression(expr_df, scale=True):
    """
    Perform PCA on expression matrix (samples x genes).

    Parameters
    ----------
    expr_df : DataFrame
        Expression matrix with samples as rows and genes as columns
    scale : bool
        Whether to scale features (genes) to unit variance

    Returns
    -------
    tuple
        (pc_scores DataFrame, explained_variance_ratio array)
    """
    X = expr_df.to_numpy()

    # Center the data
    X_centered = X - X.mean(axis=0, keepdims=True)

    # Scale if requested
    if scale:
        std = X.std(axis=0, keepdims=True)
        std[std == 0] = 1  # avoid division by zero
        X_centered = X_centered / std

    # SVD
    U, S, Vt = np.linalg.svd(X_centered, full_matrices=False)
    scores = U * S
    explained_variance = (S ** 2) / (X.shape[0] - 1)
    explained_variance_ratio = explained_variance / explained_variance.sum()

    # Create PC scores DataFrame
    n_pcs = scores.shape[1]
    pcs = [f'PC{i+1}' for i in range(n_pcs)]
    pc_scores = pd.DataFrame(scores, index=expr_df.index, columns=pcs).reset_index()

    return pc_scores, explained_variance_ratio


def _detect_knee(evr):
    pc_idx = np.arange(1, len(evr) + 1)
    x1, y1 = pc_idx[0], evr[0]
    x2, y2 = pc_idx[-1], evr[-1]
    denom = np.hypot(y2 - y1, x2 - x1)
    if denom == 0:
        return len(evr) - 1
    distances = np.abs((y2 - y1) * pc_idx - (x2 - x1) * evr + x2 * y1 - y2 * x1) / denom
    return int(np.argmax(distances))


def pca_variance_explained(
    matrix,
    meta_df,
    meta_cols,
    group_col,
    use_knee=True,
    scale=False,
    n_perm=1000,
    seed=1,
):
    """
    Run PCA on matrix, then test how much variance each predictor in meta_cols explains.

    Parameters
    ----------
    matrix : DataFrame (samples x features)
        Row index must contain sample IDs matching group_col in meta_df.
    meta_df : DataFrame
        Metadata table with a column named group_col and columns in meta_cols.
    meta_cols : list of str
        Predictor columns to test.
    group_col : str
        Column used to join pc_scores with meta_df.
    use_knee : bool
        Restrict analysis to PCs up to the scree-plot knee (default True).
    scale : bool
        Scale features to unit variance before PCA (default False).
    n_perm : int
        Number of permutations for p-value estimation.
    seed : int
        Random seed for permutations.

    Returns
    -------
    results_df : DataFrame
        One row per predictor with weighted_omega2, weighted_r2, p_value_perm,
        p_value_perm_bonf, n_perm.
    pc_scores : DataFrame
        PC score matrix with group_col as the first column.
    evr : ndarray
        Explained variance ratio per PC.
    knee_idx : int
        0-based index of the knee PC (last PC used when use_knee=True).
    """
    pc_scores, evr = pca_on_expression(matrix, scale=scale)

    # pca_on_expression names the index column after the index name; fall back to 'index'
    if group_col not in pc_scores.columns and 'index' in pc_scores.columns:
        pc_scores = pc_scores.rename(columns={'index': group_col})

    pcs = [c for c in pc_scores.columns if c.startswith('PC') and c[2:].isdigit()]

    knee_idx = _detect_knee(evr) if (use_knee and len(evr) >= 3) else len(evr) - 1
    pc_cols = pcs[:knee_idx + 1]
    print(f"Using {len(pc_cols)} PCs up to knee (PC{knee_idx + 1})" if use_knee else f"Using all {len(pc_cols)} PCs")

    pc_meta = pc_scores.merge(meta_df, on=group_col, how='left')

    results = []
    for predictor in meta_cols:
        print(f"... testing {predictor}")
        omega2_stat, p_val = permutation_pvalue(pc_meta, predictor, evr, n_perm=n_perm, seed=seed, pc_cols=pc_cols, use_omega2=True)
        r2_stat, _ = permutation_pvalue(pc_meta, predictor, evr, n_perm=n_perm, seed=seed, pc_cols=pc_cols, use_omega2=False)
        results.append({
            'predictor': predictor,
            'weighted_omega2': omega2_stat,
            'weighted_r2': r2_stat,
            'p_value_perm': p_val,
            'n_perm': n_perm,
        })

    results_df = pd.DataFrame(results).sort_values('p_value_perm')
    if results_df.shape[0] > 0:
        results_df['p_value_perm_bonf'] = np.minimum(results_df['p_value_perm'] * len(results_df), 1.0)

    return results_df, pc_scores, evr, knee_idx


def _cramers_v(a, b):
    """Bias-corrected Cramér's V for two categorical Series (Bergsma 2013).

    Returns a value in [0, 1] where 0 = no association, 1 = perfect association.
    Negative intermediate values are clipped to 0, so the result is always >= 0.
    Returns np.nan if the table is degenerate (fewer than 2 levels in either variable).
    """
    tab = pd.crosstab(a, b)
    if tab.shape[0] < 2 or tab.shape[1] < 2:
        return np.nan
    chi2 = chi2_contingency(tab, correction=False)[0]
    n = tab.values.sum()
    r, c = tab.shape
    phi2 = chi2 / n
    # bias correction
    phi2_corr = max(0.0, phi2 - (r - 1) * (c - 1) / (n - 1))
    r_corr = r - (r - 1) ** 2 / (n - 1)
    c_corr = c - (c - 1) ** 2 / (n - 1)
    denom = min(r_corr - 1, c_corr - 1)
    if denom <= 0:
        return np.nan
    return float(np.sqrt(phi2_corr / denom))


def variance_explained_by_covariates(
    df,
    query_col,
    predictor_cols,
    use_omega2=True,
    n_perm=1000,
    seed=1,
):
    """
    For a single query covariate, compute how much variance it shares with each predictor.

    If query is continuous:
        predictor continuous  → adjusted R² (or R²)
        predictor categorical → omega² / eta² of (query ~ predictor groups)
    If query is categorical:
        predictor continuous  → omega² / eta² of (predictor ~ query groups)
        predictor categorical → bias-corrected Cramér's V (Bergsma 2013)

    In both mixed-type cases the ANOVA is always run with the continuous variable
    as the response and the categorical variable as the grouping factor.

    Parameters
    ----------
    df : DataFrame
        One row per sample; must contain query_col and all predictor_cols.
    query_col : str
        The covariate whose variance is being explained.
    predictor_cols : list of str
        Candidate explanatory covariates (query_col is automatically excluded).
    use_omega2 : bool
        True → omega² / adjusted R² (penalised); False → eta² / R² (raw).
    n_perm : int
        Permutations for p-value estimation.
    seed : int
        Random seed.

    Returns
    -------
    DataFrame with columns: predictor, predictor_type, effect_size,
        p_value_perm, p_value_perm_bonf, n_perm.
    """
    rng = np.random.default_rng(seed)
    query_is_cat = _is_categorical(df[query_col])

    results = []
    for pred in predictor_cols:
        if pred == query_col:
            continue

        pred_is_cat = _is_categorical(df[pred])

        mask = pd.notna(df[query_col]) & pd.notna(df[pred])
        if mask.sum() < 3:
            continue
        sub = df[mask].reset_index(drop=True)

        if query_is_cat and pred_is_cat:
            # Bias-corrected Cramér's V — no continuous response, permute one column
            obs_stat = _cramers_v(sub[query_col], sub[pred])
            if not np.isfinite(obs_stat):
                results.append({'predictor': pred, 'predictor_type': 'categorical',
                                'effect_size': np.nan, 'p_value_perm': np.nan, 'n_perm': n_perm})
                continue
            pred_arr = sub[pred].to_numpy()
            perm_stats = np.array([
                _cramers_v(sub[query_col], pd.Series(rng.permutation(pred_arr)))
                for _ in range(n_perm)
            ], dtype=float)
            valid = perm_stats[np.isfinite(perm_stats)]
            p_val = (np.sum(valid >= obs_stat) + 1) / (len(valid) + 1) if len(valid) else np.nan
            results.append({'predictor': pred, 'predictor_type': 'categorical',
                            'effect_size': obs_stat, 'p_value_perm': p_val, 'n_perm': n_perm})
            continue

        if query_is_cat:
            # ANOVA: predictor (continuous response) ~ query (groups)
            y = pd.to_numeric(sub[pred], errors='coerce').to_numpy(dtype=float)
            x = sub[query_col]
            categorical = True
            pred_type = 'continuous'
        else:
            # regression or ANOVA: query (response) ~ predictor
            y = pd.to_numeric(sub[query_col], errors='coerce').to_numpy(dtype=float)
            x = sub[pred]
            categorical = pred_is_cat
            pred_type = 'categorical' if pred_is_cat else 'continuous'

        fin = np.isfinite(y)
        y, x = y[fin], x[fin]
        if len(y) < 3:
            continue

        obs_stat = _r2_for_predictor(y, x, categorical=categorical, use_omega2=use_omega2)

        if not np.isfinite(obs_stat):
            results.append({'predictor': pred, 'predictor_type': pred_type,
                            'effect_size': np.nan, 'p_value_perm': np.nan, 'n_perm': n_perm})
            continue

        x_arr = x.to_numpy() if hasattr(x, 'to_numpy') else np.array(x)
        perm_stats = np.array([
            _r2_for_predictor(y, pd.Series(rng.permutation(x_arr)),
                              categorical=categorical, use_omega2=use_omega2)
            for _ in range(n_perm)
        ], dtype=float)
        valid = perm_stats[np.isfinite(perm_stats)]
        p_val = (np.sum(valid >= obs_stat) + 1) / (len(valid) + 1) if len(valid) else np.nan

        results.append({'predictor': pred, 'predictor_type': pred_type,
                        'effect_size': obs_stat, 'p_value_perm': p_val, 'n_perm': n_perm})

    results_df = pd.DataFrame(results).sort_values('effect_size', ascending=False)
    if results_df.shape[0] > 0:
        results_df['p_value_perm_bonf'] = np.minimum(results_df['p_value_perm'] * len(results_df), 1.0)
    return results_df
