#!/bin/bash
set -x

export HTTP_PROXY="http://172.17.0.1:7890"
export HTTPS_PROXY="http://172.17.0.1:7890"

export CUDA_VISIBLE_DEVICES=6,7
export NCCL_P2P_DISABLE=1
export HF_HUB_OFFLINE=1

TRAIN_PATH="/workspace/Code/verl-agent/trpo_dataset/data/alfworld/sft_train_400.parquet"
TEST_PATH="/workspace/Code/verl-agent/trpo_dataset/data/alfworld/sft_test_200.parquet"

PROJECT_NAME='alfworld-sft-qwen-2.5-1.5B'
EXPERIMENT_NAME='alfworld-sft-exp1-400x1'
CHECKPOINT_PATH="/workspace/model/checkpoints/${PROJECT_NAME}/${EXPERIMENT_NAME}"


# Shift the arguments so $@ refers to the rest
shift 2

torchrun --standalone --nnodes=1 --nproc_per_node=2 \
     -m verl.trainer.fsdp_sft_trainer \
    data.train_files=$TRAIN_PATH \
    data.val_files=$TEST_PATH \
    data.train_batch_size=256 \
    data.max_length=2048 \
    data.prompt_key=question \
    data.response_key=answer \
    data.prompt_dict_keys=[] \
    +data.response_dict_keys=[] \
    data.micro_batch_size_per_gpu=4 \
    model.partial_pretrain=Qwen/Qwen2.5-1.5B-Instruct \
    trainer.default_local_dir=$CHECKPOINT_PATH \
    trainer.project_name=$PROJECT_NAME \
    trainer.experiment_name=$EXPERIMENT_NAME \
    trainer.total_epochs=1 \
    trainer.logger=['console','wandb'] \
    trainer.default_hdfs_dir=null $@ \
    ulysses_sequence_parallel_size=2 \
    use_remove_padding=true