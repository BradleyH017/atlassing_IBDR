# Bradley December 2026
# Options
library(dplyr)
library(ggplot2)
resdir = "results"
inputf = list.files(resdir, pattern = "base-model_report.tsv", full.names = TRUE, recursive = TRUE)
mcc_thresh = 0.75
mincells_per_donor = 5
mindonors_per_ct = 30
outdir="results/all"
dir.create(outdir, showWarnings = FALSE, recursive = TRUE)

# Define functions
load_testres = function(f) {
    parts = unlist(strsplit(f, "/"))
    ct = parts[2]
    tab = read.delim(f)
    tab$celltype = ct
    return(tab)
}

load_optimal_res = function(celltype, res){
    # res is character(0) (or NA) when no resolution passed the threshold
    has_res = length(res) == 1 && !is.na(res)
    print(paste0("Loading optimal result for celltype:", celltype, ". res=", if (has_res) res else "none"))
    if(has_res){
        file = paste0("results/", celltype, "/tables/clustering_array/leiden_", res, "/clusters.csv")
        temp = read.csv(file, col.names=c("cell", "cluster"))
        temp$subcluster = paste0(celltype, "-", temp$cluster)
    } else {
        file = paste0("results/", celltype, "/tables/clustering_array/leiden_0.1/clusters.csv")
        temp = read.csv(file, col.names=c("cell", "cluster"))
        temp$cluster = 0
        temp$subcluster = celltype
    }
    temp$celltype = celltype
    return(temp)
}

# Load all test results
all_res = do.call(rbind, lapply(inputf, load_testres))

# Filter for the largest res where all cell-types pass threshold
best_res = all_res %>% 
    filter(is_cluster == "True") %>%
    group_by(celltype, resolution) %>%
    mutate(pass_thresh = all(MCC >= mcc_thresh)) %>%
    filter(pass_thresh) %>%
    group_by(celltype) %>%
    mutate(is_max_res = resolution == max(resolution)) %>%
    filter(is_max_res) %>%
    ungroup()

# Load optimal clustering results for each cell type
celltype_mapping = do.call(rbind, lapply(unique(all_res$celltype), function(ct){
    res = unique(best_res$resolution[best_res$celltype == ct]) %>% as.character()
    load_optimal_res(ct, res)
}))

# Count how many are eqtl mappable
celltype_mapping = celltype_mapping %>% 
    mutate(
        donor = unlist(strsplit(cell, "\\-"))[c(F,F,F,T)]
    ) %>% 
    ungroup()

orig_mappable = celltype_mapping %>% 
    group_by(celltype, donor) %>%
    summarise(n_cells = n(), .groups = "drop") %>%
    filter(n_cells >= mincells_per_donor) %>% 
    group_by(celltype) %>%
    summarise(n_donors = n(), .groups = "drop") %>% 
    mutate(is_mappable = n_donors > mindonors_per_ct)

new_mappable = celltype_mapping %>% 
    group_by(subcluster, donor) %>%
    summarise(n_cells = n(), .groups = "drop") %>%
    filter(n_cells >= mincells_per_donor) %>% 
    group_by(subcluster) %>%
    summarise(n_donors = n(), .groups = "drop") %>% 
    mutate(is_mappable = n_donors > mindonors_per_ct) %>% 
    mutate(celltype = sub("\\_.*", "", subcluster)) %>% 
    select(celltype, subcluster, n_donors, is_mappable)


# Plot n donors / mappability for original celltypes (left) and subclusters (right), with arrows from parent to child
# Subclusters are stacked grouped by parent celltype, and each celltype sits at the middle of its subclusters, so arrows never cross
parent_map = celltype_mapping %>% distinct(subcluster, celltype)
sub_df = new_mappable %>%
    select(-celltype) %>%
    left_join(parent_map, by = "subcluster") %>%
    arrange(celltype, subcluster) %>%
    mutate(y = rev(seq_len(n())))

ct_df = orig_mappable %>%
    inner_join(sub_df %>% group_by(celltype) %>% summarise(y = mean(y), .groups = "drop"), by = "celltype")

# Proportion of each original celltype's cells that fall in each subcluster
prop_df = celltype_mapping %>%
    count(celltype, subcluster, name = "n_cells") %>%
    group_by(celltype) %>%
    mutate(prop_cells = n_cells / sum(n_cells)) %>%
    ungroup() %>%
    select(celltype, subcluster, prop_cells)

arrow_df = sub_df %>%
    select(celltype, subcluster, y_sub = y) %>%
    left_join(ct_df %>% select(celltype, y_ct = y), by = "celltype") %>%
    left_join(prop_df, by = c("celltype", "subcluster"))

map_cols = c("TRUE" = "forestgreen", "FALSE" = "darkorange2")
p2 = ggplot() +
    geom_segment(data = arrow_df, aes(x = 1.05, xend = 1.95, y = y_ct, yend = y_sub, linewidth = prop_cells),
                 arrow = arrow(length = unit(0.1, "cm")), colour = "grey40") +
    geom_point(data = ct_df, aes(x = 1, y = y, size = n_donors, colour = is_mappable)) +
    geom_point(data = sub_df, aes(x = 2, y = y, size = n_donors, colour = is_mappable)) +
    geom_text(data = ct_df, aes(x = 0.93, y = y, label = celltype), hjust = 1, size = 3) +
    geom_text(data = sub_df, aes(x = 2.07, y = y, label = subcluster), hjust = 0, size = 3) +
    scale_colour_manual(values = map_cols, name = paste0("eQTL mappable\n(>=", mindonors_per_ct, " donors,\n>=", mincells_per_donor, " cells)")) +
    scale_size_area(max_size = 8, name = "n donors") +
    scale_linewidth_continuous(range = c(0.15, 3), limits = c(0, 1), name = "Proportion of\ncelltype cells") +
    scale_x_continuous(limits = c(0, 3), breaks = c(1, 2), labels = c("Original celltype (CT1)", "Subcluster (CT2)")) +
    theme_void() +
    theme(axis.text.x = element_text(face = "bold", margin = margin(t = 5)),
          plot.margin = margin(t = 15, r = 25, b = 20, l = 15))

ggsave(paste0(outdir, "/celltype_to_subcluster_mappable.pdf"), p2, width = 10, height = max(6, nrow(sub_df) * 0.3))


print(paste0("In total, we go from ", nrow(ct_df), " original celltypes to ", nrow(sub_df), " subclusters, of which ", sum(sub_df$is_mappable), " are mappable."))