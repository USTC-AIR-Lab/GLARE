set -x
ENGINE=${1:-vllm}
export VLLM_ATTENTION_BACKEND=XFORMERS

export HTTP_PROXY="http://172.17.0.1:7890"
export HTTPS_PROXY="http://172.17.0.1:7890"

export CUDA_VISIBLE_DEVICES=6,7
export NCCL_P2P_DISABLE=1
export HF_HUB_OFFLINE=1

num_cpus_per_env_worker=0.1 # The CPU resource allocated for each environment worker. If you want to use less CPU resources, you can decrease this value.

GPU_NUM=2
PROJECT_NAME='verl_agent_alfworld_qwen2.5_1.5B'
EXPERIMENT_NAME='trpov2_exp03_n4_h2'
CHECKPOINT_PATH="/workspace/model/checkpoints/${PROJECT_NAME}/${EXPERIMENT_NAME}"
LTL_LOG="/workspace/Code/verl-agent/trpo_dataset/ltl_logs/${PROJECT_NAME}/${EXPERIMENT_NAME}"

train_data_size=16
val_data_size=128
group_size=4

# We only use data preparation to indicate the modality and the data size.
python3 -m examples.data_preprocess.prepare \
    --mode 'text' \
    --train_data_size $train_data_size \
    --val_data_size $val_data_size

python3 -m verl.trainer.main_ppo \
    algorithm.adv_estimator=trpo \
    +algorithm.trpo.ltl_penalty=-1.0 \
    +algorithm.trpo.ltl_reward=2.0 \
    +algorithm.trpo.ltl_trend_reward=0.5 \
    +algorithm.trpo.llm_client_name='sglang1' \
    +algorithm.trpo.ltl_beta=1 \
    +algorithm.trpo.add_ltl_to_reward_in_norm=True \
    +algorithm.trpo.ltl_log_dir=$LTL_LOG \
    +algorithm.trpo.use_rewritten_obs=True \
    +algorithm.trpo.rewrite_llm_alias='sglang1' \
    data.train_files=$HOME/data/verl-agent/text/train.parquet \
    data.val_files=$HOME/data/verl-agent/text/test.parquet \
    data.train_batch_size=$train_data_size \
    data.val_batch_size=$val_data_size \
    data.max_prompt_length=2048 \
    data.max_response_length=512 \
    data.filter_overlong_prompts=True \
    data.truncation='error' \
    data.return_raw_chat=True \
    actor_rollout_ref.model.path=Qwen/Qwen2.5-1.5B-Instruct \
    actor_rollout_ref.actor.optim.lr=1e-6 \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.actor.ppo_mini_batch_size=256 \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=8 \
    actor_rollout_ref.actor.use_kl_loss=True \
    actor_rollout_ref.actor.kl_loss_coef=0.01 \
    actor_rollout_ref.actor.kl_loss_type=low_var_kl \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.actor.fsdp_config.param_offload=False \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=False \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=32 \
    actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
    actor_rollout_ref.rollout.name=$ENGINE \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.3 \
    actor_rollout_ref.rollout.enable_chunked_prefill=False \
    actor_rollout_ref.rollout.enforce_eager=False \
    actor_rollout_ref.rollout.free_cache_engine=False \
    actor_rollout_ref.rollout.val_kwargs.temperature=0.4 \
    actor_rollout_ref.rollout.val_kwargs.do_sample=True \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=32 \
    actor_rollout_ref.ref.fsdp_config.param_offload=True \
    actor_rollout_ref.actor.use_invalid_action_penalty=True \
    actor_rollout_ref.actor.invalid_action_penalty_coef=1 \
    algorithm.use_kl_in_reward=False \
    ray_init.num_cpus=64 \
    env.env_name=alfworld/AlfredTWEnv \
    env.seed=1 \
    env.max_steps=50 \
    env.rollout.n=$group_size \
    env.resources_per_worker.num_cpus=$num_cpus_per_env_worker \
    env.history_length=2 \
    trainer.critic_warmup=0 \
    trainer.logger=['console','wandb'] \
    trainer.project_name=$PROJECT_NAME \
    trainer.experiment_name=$EXPERIMENT_NAME \
    trainer.default_local_dir=$CHECKPOINT_PATH \
    trainer.n_gpus_per_node=$GPU_NUM \
    trainer.nnodes=1 \
    trainer.save_freq=15 \
    trainer.max_actor_ckpt_to_keep=3 \
    trainer.test_freq=5 \
    trainer.total_epochs=150 \
    trainer.val_before_train=False \
    trainer.val_only=False $@
