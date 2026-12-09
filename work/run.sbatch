#!/bin/bash -l
#SBATCH --partition=standard
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=60G
#SBATCH --time=08:00:00
#SBATCH --output=work/slurm-%x-%A_%a.log
set -euo pipefail
module load pyspark/4.2.0-py3.14
export TAXI_PROJECT="$SLURM_SUBMIT_DIR"
export PYSPARK_PYTHON="$PYSPARK_ROOT/bin/python"
export SPARK_LOCAL_IP=127.0.0.1
export SPARK_LOCAL_DIRS="${SLURM_TMPDIR:-${TMPDIR:-/tmp}/nyc-taxi-${USER}}/spark-$SLURM_JOB_ID"
export MPLCONFIGDIR="$SPARK_LOCAL_DIRS/matplotlib"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
mkdir -p "$SPARK_LOCAL_DIRS"
models=(LR RF GBT)
mode=${1:-train}
if [[ "$mode" == train ]]; then mode=${models[$SLURM_ARRAY_TASK_ID]}; fi
echo "Starting $mode on $(hostname) at $(date -Is) using $SLURM_CPUS_PER_TASK CPUs"
"$PYSPARK_ROOT/bin/spark-submit" --master "local[$SLURM_CPUS_PER_TASK]" --driver-memory 42g \
    --conf spark.ui.enabled=false --conf spark.ui.showConsoleProgress=false \
    --conf spark.sql.shuffle.partitions=72 --conf spark.sql.files.maxPartitionBytes=33554432 \
    --conf spark.sql.warehouse.dir="$SPARK_LOCAL_DIRS/warehouse" \
    work/experiment.py "$mode"
