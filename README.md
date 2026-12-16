# Dynamic, multi-tissue QC and clustering
### Author: Bradley Harris
This repo contains code and workflows to run the multi-round atlassing of the entire IBDverse single cell dataset --> https://www.medrxiv.org/content/10.1101/2025.06.24.25330216v1.
All executables and custom scripts are present within the `bin` directory

### Installation

If using Sanger farm. No downloads or installs are required. 
Otherwise, singularity image can be downloaded from dockerhub:
```
export SINGULARITY_CACHEDIR=$PWD/.singularity_cache
mkdir -p "$SINGULARITY_CACHEDIR"
singularity pull docker://bh18/atlassing:33
```
- Then adjust the singularity paths in `workflows
/*.smk` to the location of the downloaded image.

# Context
This pipeline has been adjusted from the original (https://github.com/andersonlab/atlassing.git) in order to test the subclustering of cell-types in IBD-R

## 1. Run the second round of the pipeline only
Prep the input files according to mrVI filtering (https://github.com/BradleyH017/mrVI).
Then run: 
```bash
bsub -M 2000 -a "memlimit=True" -R "select[mem>2000] rusage[mem=2000] span[hosts=1]" -o sm_logs/snakemake_master-%J-output.log -e sm_logs/snakemake_master-%J-error.log -q oversubscribed -J "snakemake_master_R2" < submit_snakemake_cluster_in_lineage-002.sh 
```
This will embed, cluster at a range of resolutions, and then test their reproducibility.

## 2. Summarise
