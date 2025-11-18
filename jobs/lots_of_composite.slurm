#!/bin/bash
#SBATCH --partition=short-serial
#SBATCH --job-name=composite_job
#SBATCH --output=composite_job_%A_%a.out
#SBATCH --error=composite_job_%A_%a.err
#SBATCH --array=0-24
#SBATCH --time=04:00:00
#SBATCH --mem=64G

COMPOSITE_YEAR=2018

# Load the required modules
module purge
module load jasmin-sci
module load jaspy/3.11/r20240508
source $HOME/venv_contrails/bin/activate

# Define the command to be executed
COMMAND="python array_composite.py"
# Extract the year, month, and C values from the SLURM array task ID
YEAR=$((SLURM_ARRAY_TASK_ID / 2 / 12 + COMPOSITE_YEAR))
MONTH=$((SLURM_ARRAY_TASK_ID / 2 % 12 + 1))
C=$((SLURM_ARRAY_TASK_ID % 2))

# Execute the command
$COMMAND $YEAR $MONTH $C