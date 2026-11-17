#!/bin/bash
set -e

source "$HOME/miniforge3/etc/profile.d/conda.sh"
conda activate kitchen
export LD_LIBRARY_PATH="${LD_LIBRARY_PATH}:/usr/lib/x86_64-linux-gnu"

source "$HOME/mihomo/proxy.sh"
proxy 17890

export CUDA_VISIBLE_DEVICES=0,1
export MUJOCO_EGL_DEVICE_ID=0

accelerate launch \
  --num_processes 2 \
  --multi_gpu \
  --main_process_port 29501 \
  train.py \
  --config-name=train_diffusion_image_accelerate_workspace \
  task=kitchen_image \
  exp_name=dit-cov_rel-demo50 \
  training.seed=10
