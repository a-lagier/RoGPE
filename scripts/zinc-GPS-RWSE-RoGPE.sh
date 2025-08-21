#!/bin/bash
#SBATCH --account=def-coama74
#SBATCH --time=70:00:00
#SBATCH --gres=gpu:1 # request a GPU
#SBATCH --mem-per-cpu=32G
#SBATCH --output=zinc_rwse_rogpe.out
#SBATCH --cpus-per-task=1

module load python/3.10 cuda scipy-stack
source ./env/bin/activate

python main.py --repeat 4 --cfg configs/GPS/zinc-GPS+RWSE+RoGPE.yaml  wandb.use False accelerator "cuda" seed 10 dataset.dir ./datasets

echo "Finish job"
