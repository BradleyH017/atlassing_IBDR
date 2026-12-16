#!/bin/bash
#BSUB -o sm_logs/snakemake_master-%J-output.log
#BSUB -e sm_logs/snakemake_master-%J-error.log 
#BSUB -q oversubscribed
#BSUB -G team152
#BSUB -n 1
#BSUB -M 10000
#BSUB -a "memlimit=True"
#BSUB -R "select[mem>10000] rusage[mem=10000] span[hosts=1]"
#BSUB -J 1

## Getting LSF snakemake config:
# mamba install -c conda-forge cookiecutter
# profile_dir="${HOME}/.config/snakemake"
# mkdir -p "$profile_dir"
## use cookiecutter to create the profile in the config directory
# template="gh:Snakemake-Profiles/lsf"
# cookiecutter --output-dir "$profile_dir" "$template"
# LSF_UNIT_FOR_LIMITS=2 (MB)
# UNKWN_behaviour=2 (kill)
# ZOMBI_behaviour=2 (kill)
# latency wait = 5
# use_conda = y
# use singularity = n
# restart_times = 0
# print shell commands = y
# jobs 500
# default mem = 1024
# default cluster logdir = ./ (tissues_combined/sm_logs)
# default queue = normal
# default project = ""
# max_status_checks_per_second = 10
# max_jobs_per_second = 10
# max_status_checks = 1
# wait_between_tries = 1
# jobscript timeout 10
# profile_name = sanger-brad2

# Define some params
config_var=configs/config_subcluster_within_celltype.yaml # Using the within lineage config (for round 2 analysis)
worfklow_prefix="R2_"
group="team152"
workdir=${PWD}

# Load snakemake and singulatiry
module load HGI/common/snakemake/7
module load ISG/singularity/3.11.4
which singularity

# For the CUDA libraries for GPU
export SINGULARITYENV_LD_LIBRARY_PATH=$LD_LIBRARY_PATH:/opt/software/__spack_path_placeholder__/__spack_path_placeholder__/__spack_path_placeholder__/__spack_path_placeholder__/__spac/linux-ubuntu22.04-x86_64_v3/gcc-11.4.0/cuda-11.8.0-vw5pdvpi33mowuxd7w3zgmrbfejiqxqb/targets/x86_64-linux/lib

# Modify the name of the results directory (from the previous run) - so that we can create a new directory for this run
#if [ ! -d "results_round1" ]; then
#    mv results results_round1
#    mv sm_logs sm_logs_round1   
#    mkdir -p sm_logs 
#fi

# Copy config to results
mkdir -p results
cp $config_var results/

# Build dag
snakemake -j 20000 \
    --latency-wait 90 \
    --use-envmodules \
    --rerun-incomplete \
    --keep-going \
    --directory ${workdir} \
    --configfile ${config_var} \
    --use-singularity \
    --singularity-args "-B /lustre,/software" \
    --keep-going \
    --restart-times 0 \
    --snakefile workflows/Snakefile_cluster_within_lineage-002.smk \
    --dag | dot -Tpng > dags/dag_cluster_within.png

# Execute script (updating config params to use optimum model params)
snakemake -j 20000 \
    --latency-wait 90 \
    --use-envmodules \
    --rerun-incomplete \
    --keep-going \
    --directory ${workdir} \
    --configfile ${config_var} \
    --use-singularity \
    --singularity-args "-B /lustre,/software" \
    --keep-going \
    --restart-times 1 \
    --snakefile workflows/Snakefile_cluster_within_lineage-002.smk

# NOTE: Have adjusted to run original model to test
# Add the following to overwrite with optimum params
# --config optimise_run_params=False sparsity_l1__activity=0.01 sparsity_l1__bias=0.0001 sparsity_l1__kernel=0.0001 sparsity_l2__activity=0.0001 sparsity_l2__bias=0.01 sparsity_l2__kernel=0.01 \


# bsub -M 2000 -a "memlimit=True" -R "select[mem>2000] rusage[mem=2000] span[hosts=1]" -o sm_logs/snakemake_master-%J-output.log -e sm_logs/snakemake_master-%J-error.log -q oversubscribed -J "snakemake_master_R2" < submit_snakemake_cluster_in_lineage-002.sh 

