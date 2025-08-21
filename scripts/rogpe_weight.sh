#!/bin/bash
#SBATCH --account=def-coama74
#SBATCH --time=06:00:00
#SBATCH --gres=gpu:1 # request a GPU
#SBATCH --mem-per-cpu=32G
#SBATCH --output=rogpe_weight.out
#SBATCH --cpus-per-task=1

module load python/3.10 cuda scipy-stack
source ./env/bin/activate

python main.py --repeat 4 --cfg configs/GPS/rogpe_aggregate_range-molbace.yaml wandb.use False posenc_RoGPE.gamma.gamma_weight "binary_ego_network" seed 0 dataset.dir ./datasets/ accelerator "cuda"
python main.py --repeat 4 --cfg configs/GPS/rogpe_aggregate_range-molbace.yaml wandb.use False posenc_RoGPE.gamma.gamma_weight "normalized_adjacency" seed 0 dataset.dir ./datasets/ accelerator "cuda"
python main.py --repeat 4 --cfg configs/GPS/rogpe_aggregate_range-molbace.yaml wandb.use False posenc_RoGPE.gamma.gamma_weight "laplacian" seed 0 dataset.dir ./datasets/ accelerator "cuda"

echo "Finish job"
