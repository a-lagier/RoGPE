#!/bin/bash
#SBATCH --account=def-coama74
#SBATCH --time=02:00:00
#SBATCH --gres=gpu:1 # request a GPU
#SBATCH --mem-per-cpu=32G
#SBATCH --output=molbace_rwse_rogpe.out
#SBATCH --cpus-per-task=1

module load python/3.10 cuda scipy-stack
source ./env/bin/activate

python main.py --repeat 5 --cfg configs/GPS/ogbg-molbace-GPS+RWSE+RoGPE.yaml  wandb.use False accelerator "cuda" seed 10 dataset.dir ./datasets

echo "Finish job"
