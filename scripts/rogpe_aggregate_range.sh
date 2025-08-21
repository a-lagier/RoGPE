#!/bin/bash
#SBATCH --account=def-coama74
#SBATCH --time=20:00:00
#SBATCH --gres=gpu:1 # request a GPU
#SBATCH --mem-per-cpu=32G
#SBATCH --output=rogpe_aggregate_range.out
#SBATCH --cpus-per-task=1

module load python/3.10 cuda scipy-stack
source ./env/bin/activate

python main.py --repeat 4 --cfg configs/GPS/rogpe_aggregate_range-molbace.yaml wandb.use False posenc_RoGPE.gamma.gamma_range 1 seed 10 dataset.dir ./datasets/ accelerator "cuda"
python main.py --repeat 4 --cfg configs/GPS/rogpe_aggregate_range-molbace.yaml wandb.use False posenc_RoGPE.gamma.gamma_range 2 seed 10 dataset.dir ./datasets/ accelerator "cuda"
python main.py --repeat 4 --cfg configs/GPS/rogpe_aggregate_range-molbace.yaml wandb.use False posenc_RoGPE.gamma.gamma_range 3 seed 10 dataset.dir ./datasets/ accelerator "cuda"
python main.py --repeat 4 --cfg configs/GPS/rogpe_aggregate_range-molbace.yaml wandb.use False posenc_RoGPE.gamma.gamma_range 4 seed 10 dataset.dir ./datasets/ accelerator "cuda"
python main.py --repeat 4 --cfg configs/GPS/rogpe_aggregate_range-molbace.yaml wandb.use False posenc_RoGPE.gamma.gamma_range 5 seed 10 dataset.dir ./datasets/ accelerator "cuda"
python main.py --repeat 4 --cfg configs/GPS/rogpe_aggregate_range-molbace.yaml wandb.use False posenc_RoGPE.gamma.gamma_range 7 seed 10 dataset.dir ./datasets/ accelerator "cuda"
python main.py --repeat 4 --cfg configs/GPS/rogpe_aggregate_range-molbace.yaml wandb.use False posenc_RoGPE.gamma.gamma_range 10 seed 10 dataset.dir ./datasets/ accelerator "cuda"
python main.py --repeat 4 --cfg configs/GPS/rogpe_aggregate_range-molbace.yaml wandb.use False posenc_RoGPE.gamma.gamma_range 12 seed 10 dataset.dir ./datasets/ accelerator "cuda"
python main.py --repeat 4 --cfg configs/GPS/rogpe_aggregate_range-molbace.yaml wandb.use False posenc_RoGPE.gamma.gamma_range 15 seed 10 dataset.dir ./datasets/ accelerator "cuda"
python main.py --repeat 4 --cfg configs/GPS/rogpe_aggregate_range-molbace.yaml wandb.use False posenc_RoGPE.gamma.gamma_range 18 seed 10 dataset.dir ./datasets/ accelerator "cuda"
python main.py --repeat 4 --cfg configs/GPS/rogpe_aggregate_range-molbace.yaml wandb.use False posenc_RoGPE.gamma.gamma_range 20 seed 10 dataset.dir ./datasets/ accelerator "cuda"

echo "Finish job"
