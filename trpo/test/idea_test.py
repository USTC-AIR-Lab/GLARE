"""
This script is designed to test and compare different reward marking strategies
on a captured batch of trajectories from a TRPO run.

It follows a clean, batch-centric workflow:
1.  Load a debug batch of trajectories.
2.  Optionally, generate a `DataProto` object for a real expert trajectory.
3.  Optionally, inject this expert trajectory into the main batch.
4.  Call reward-marking functions (e.g., from `core_ablation` or `core_trpo`)
    which operate directly on the unified batch.
5.  Print and compare the rewards assigned by each strategy.

Usage:
    Set the `EXPERT_TRIAL_PATH` variable in the script's configuration section to point
    to a high-level task directory (e.g., '/path/to/alfworld/json_2.1.1/train/pick_clean_then_place_in_recep-Glass-None-SinkBasin-1').
    Then run:
    python -m trpo.test.idea_test
"""
import os
import torch
import re
import asyncio
import argparse
import random
import time
from pathlib import Path
from transformers import AutoTokenizer, PreTrainedTokenizer
from collections import defaultdict
from huggingface_hub import snapshot_download
import numpy as np
import ray

# Ensure project modules are importable
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../../')))

from trpo import core_trpo, core_reward
from verl import DataProto
from verl.utils import hf_tokenizer
from trpo.env.alfworld_manager import AlfworldRayManager

from trpo.trace_utils import convert_dialogue_to_dataproto, load_dialogues_from_jsonl, generate_expert_datapoint, reconstruct_readable_traces

# --- Configuration ---
# 1. Debug Batch (Optional)
DEBUG_BATCH = False
DEBUG_BATCH_PATH = "/workspace/Code/verl-agent/trpo_dataset/trpo_debug_batch_qwen2.5_1.5B.pt"
TARGET_UID = "01f401f5-59eb-40f4-9a7b-2f0ab48ca88a"

# 2. Logged Data Injection (Optional)
INJECT_LOGGED_DATA = True
LOGGED_DATA_DIR = "/workspace/Code/verl-agent/trpo_dataset/json/alfworld_prompt_agent_trace/20251216_152022/"
# LOGGED_DATA_DIR = "/workspace/Code/verl-agent/trpo_dataset/json/alfworld_prompt_agent_trace/20260110_061621/"

LOGGED_DATA_FILE = None # Set this to a specific filename (e.g., "put_two_creditcard_in_armchair_.jsonl") to load only that file.
NUM_SAMPLED_FILES = 10 # If LOGGED_DATA_FILE is None, sample this many files from LOGGED_DATA_DIR.

# 3. Expert Trace Injection (Optional)
INJECT_EXPERT_TRACE = False
EXPERT_TRIAL_PATH = "/root/.cache/alfworld/json_2.1.1/train/pick_and_place_simple-Watch-None-CoffeeTable-201"

# General Config
LLM_CLIENT_NAME = "sglang1" #"sglang1" 

# --- Experiment 1: Core Reward Ablation Config ---
RUN_ABLATION = False
ABLATION_MODE = "trace" # 'trace', 'group', 'step'
ABLATION_POS_REWARD = 2.0
ABLATION_NEG_REWARD = -1.0
ABLATION_TREND_REWARD = 0.5
ABLATION_LOG_DIR = "./test_logs_ablation"

# --- Experiment 2: TRPO LTL Config ---
RUN_TRPO = True
TRPO_POS_REWARD = 2.0
TRPO_NEG_REWARD = -1.0
TRPO_TREND_REWARD = 0.5
TRPO_BETA = 1.0
TRPO_LOG_DIR = "./test_logs_trpo"
TRPO_USE_REWRITTEN_OBS = True  # Enable to test without state anchoring
TRPO_REWRITE_LLM_ALIAS = "sglang1"
# --- End Configuration ---

def print_rewards_and_advantages(batch_data: DataProto, tokenizer: PreTrainedTokenizer, advantages: torch.Tensor, title: str, reward_key: str = 'ltl_rewards'):
    print(f"\n{title}:")
    
    dense_rewards = batch_data.batch[reward_key]
    episode_rewards = batch_data.non_tensor_batch['episode_rewards']
    
    # Use standard reconstruction
    traces = reconstruct_readable_traces(batch_data, tokenizer)
    
    # Build lookup: batch_index -> (obs, act)
    step_lookup = {}
    for uid, data in traces.items():
        for step in data['trace']:
            step_lookup[step['batch_index']] = (step['observation'], step['action'])

    all_details_by_traj = defaultdict(list)

    for i in range(len(batch_data)):
        dense_r = dense_rewards[i].item()
        ep_reward = episode_rewards[i].item()
        total_r = dense_r + ep_reward
        turn_advantage = advantages[i][0].item()
        
        observation, action = step_lookup.get(i, ("OBS_MISS", "nothing"))
        
        # Truncate for table
        obs_disp = (observation[:57] + "...") if len(observation) > 60 else observation
        act_disp = (action[:27] + "...") if len(action) > 30 else action
        act_disp = act_disp.replace("\n"," ")

        traj_uid = batch_data.non_tensor_batch['traj_uid'][i]
        traj_items_for_uid = [j for j, tuid in enumerate(batch_data.non_tensor_batch['traj_uid']) if tuid == traj_uid]
        step_num_in_traj = traj_items_for_uid.index(i) + 1

        all_details_by_traj[traj_uid].append(
            f"| {step_num_in_traj:<4} | {obs_disp:<60} | {act_disp:<30} | {dense_r:<8.2f} | {ep_reward:<8.2f} | {total_r:<8.2f} | {turn_advantage:<8.2f} |"
        )
    
    if all_details_by_traj:
        header = f"| {'Step':<4} | {'Observation':<60} | {'Action':<30} | {'DenseRwd':<8} | {'EpRwd':<8} | {'TotalRwd':<8} | {'Adv':<8} |"
        sep = "-" * len(header)
        
        for traj_uid, details in sorted(all_details_by_traj.items()):
            print(f"\nTrajectory (uid: {traj_uid}):")
            print(sep)
            print(header)
            print(sep)
            for detail in details:
                print(detail)
            print(sep)
    else:
        print("  - No rewards or advantages were assigned.")


async def main():
    final_batch = None
    ref_batch_for_shape = None # To hold a reference for tensor shapes/dtypes if needed

    # 1. Load Debug Batch (if configured)
    if DEBUG_BATCH and os.path.exists(DEBUG_BATCH_PATH):
        print(f"\n--- Loading Debug Batch from {DEBUG_BATCH_PATH} ---")
        try:
            debug_info = torch.load(DEBUG_BATCH_PATH, weights_only=False)
            full_batch = debug_info['batch']
            
            # --- UID Filtering Logic ---
            if TARGET_UID:
                print(f"Filtering batch for TARGET_UID: {TARGET_UID}")
                indices_to_keep = [i for i, uid in enumerate(full_batch.non_tensor_batch['uid']) if uid == TARGET_UID]
                if not indices_to_keep:
                    print(f"Warning: UID {TARGET_UID} not found in the debug batch. Skipping debug batch.")
                    work_batch = None
                else:
                    work_batch = full_batch[indices_to_keep]
                    print(f"Filtered batch now contains {len(work_batch)} steps for the target UID.")
            else:
                first_uid = full_batch.non_tensor_batch['uid'][0]
                print(f"No TARGET_UID specified. Analyzing the first group found: {first_uid}")
                indices_to_keep = [i for i, uid in enumerate(full_batch.non_tensor_batch['uid']) if uid == first_uid]
                work_batch = full_batch[indices_to_keep]

            if work_batch is not None:
                # Cleanup keys
                tensor_keys = ['prompts','responses']
                non_tensor_keys = ['uid', 'traj_uid', 'episode_rewards']
                work_batch.batch = work_batch.batch.exclude(*[k for k in work_batch.batch.keys() if k not in tensor_keys])
                work_batch.non_tensor_batch = {k: v for k, v in work_batch.non_tensor_batch.items() if k in non_tensor_keys}
                
                final_batch = work_batch
                ref_batch_for_shape = work_batch # Use this as reference
                
                # Tokenizer setup from debug info if available
                if 'tokenizer_path' in debug_info:
                     tokenizer_path = snapshot_download(debug_info['tokenizer_path'], local_files_only=True)
                     tokenizer = hf_tokenizer(tokenizer_path, local_files_only=True)
                else:
                     # Fallback or ensure tokenizer is loaded elsewhere
                     pass 

        except Exception as e:
            print(f"Error loading debug batch: {e}")
    else:
        print("\n--- Skipping Debug Batch (Not configured or not found) ---")

    # Ensure we have a tokenizer. If not loaded from debug batch, load a default one.
    if 'tokenizer' not in locals():
         # Replace with your default tokenizer path if debug batch is skipped
         default_tokenizer_path = "Qwen/Qwen2.5-7B-Instruct" 
         print(f"Loading default tokenizer: {default_tokenizer_path}")
         try:
             tokenizer = hf_tokenizer(default_tokenizer_path)
         except:
             print("Failed to load default tokenizer. Please ensure network access or correct path.")
             return

    try:
        # 2. Inject Logged Data (if configured)
        if INJECT_LOGGED_DATA:
            files_to_load = []
            
            # Determine which files to load
            if LOGGED_DATA_FILE:
                # Specific file mode
                full_path = os.path.join(LOGGED_DATA_DIR, LOGGED_DATA_FILE)
                if os.path.exists(full_path):
                    files_to_load.append(full_path)
                else:
                     print(f"Warning: LOGGED_DATA_FILE not found: {full_path}")
            elif LOGGED_DATA_DIR and os.path.isdir(LOGGED_DATA_DIR):
                # Directory sampling mode
                try:
                    all_files = [os.path.join(LOGGED_DATA_DIR, f) for f in os.listdir(LOGGED_DATA_DIR) if f.endswith('.jsonl')]
                    if all_files:
                        count = min(len(all_files), NUM_SAMPLED_FILES)
                        files_to_load = random.sample(all_files, count)
                        print(f"Sampled {count} files from {LOGGED_DATA_DIR}")
                    else:
                        print(f"Warning: No .jsonl files found in {LOGGED_DATA_DIR}")
                except Exception as e:
                    print(f"Error accessing LOGGED_DATA_DIR: {e}")
            else:
                 print(f"Warning: LOGGED_DATA_DIR not valid: {LOGGED_DATA_DIR}")

            # Load and Process Files
            for i, file_path in enumerate(files_to_load):
                print(f"\nLoading Logged Data from {file_path[-50:]}")
                try:
                    logged_batch = await load_dialogues_from_jsonl(file_path, tokenizer, ref_batch_for_shape)
                    
                    if logged_batch:
                        # Assign UIDs
                        if len(files_to_load) > 1:
                            group_uid = f"group_sampled_{i:03d}"
                            print(f"Assigning UID '{group_uid}' to this file's data.")
                        else:
                            group_uid = "group_test_unified_001"
                            print(f"Assigning Unified UID '{group_uid}' (Single file mode).")
                        
                        batch_size = len(logged_batch)
                        new_uids = np.array([group_uid] * batch_size, dtype=object)
                        logged_batch.non_tensor_batch['uid'] = new_uids
                        
                        print(f"Loaded {len(logged_batch)} steps.")

                        if final_batch is None:
                            final_batch = logged_batch
                            ref_batch_for_shape = logged_batch
                        else:
                            final_batch = DataProto.concat([final_batch, logged_batch])
                            print(f"Concatenated. Current batch size: {len(final_batch)}")
                except Exception as e:
                    print(f"Error loading file {file_path}: {e}")

        # 3. Inject Expert Trace (if configured)
        if INJECT_EXPERT_TRACE:
            if not EXPERT_TRIAL_PATH:
                 print("Warning: EXPERT_TRIAL_PATH not set. Skipping expert injection.")
            else:
                try:
                    expert_task_path = Path(EXPERT_TRIAL_PATH)
                    available_trials = [
                        trial_dir for trial_dir in expert_task_path.glob("trial_*")
                        if (trial_dir / "game.tw-pddl").exists()
                    ]
                    if not available_trials:
                        print(f"Warning: No 'trial_*' found in {expert_task_path}. Skipping.")
                    else:
                        expert_trial_path = random.choice(available_trials)
                        print(f"\n--- Injecting Expert Trace from {expert_trial_path} ---")
                        
                        expert_datapoint = await generate_expert_datapoint(str(expert_trial_path), tokenizer, ref_batch_for_shape)
                        
                        if expert_datapoint:
                            if final_batch is None:
                                final_batch = expert_datapoint
                                ref_batch_for_shape = expert_datapoint
                            else:
                                final_batch = DataProto.concat([final_batch, expert_datapoint])
                                print(f"Concatenated. Current batch size: {len(final_batch)}")
                except Exception as e:
                    print(f"Error injecting expert trace: {e}")

        # Final Check
        if final_batch is None:
            print("\nError: No data loaded! Please enable at least one data source (Debug Batch, Logged Data, or Expert Trace).")
            return

        print(f"\n--- Final Batch Ready: {len(final_batch)} steps ---")
        
        start_time = time.time()
        
        # --- Experiment 1: Core Reward (Ablation) ---
        if RUN_ABLATION:
            print(f"\n\n--- Experiment 1: Core Reward Ablation (Mode: {ABLATION_MODE}) ---")
            
            # Using core_reward.apply_llm_reward
            batch_with_llm_rewards = await core_reward.apply_llm_reward(
                final_batch, 
                tokenizer, 
                mode=ABLATION_MODE,
                pos_reward=ABLATION_POS_REWARD,
                neg_reward=ABLATION_NEG_REWARD, 
                trend_reward=ABLATION_TREND_REWARD,
                llm_client_name=LLM_CLIENT_NAME,
                log_dir=ABLATION_LOG_DIR,
                num_examine=1,
            )
            
            # Compute Advantages
            response_mask = (batch_with_llm_rewards.batch['responses'] != tokenizer.pad_token_id).float()
            
            advantages, _ = core_reward.compute_reward_outcome_advantage(
                token_level_rewards=batch_with_llm_rewards.batch['token_level_scores'], 
                llm_rewards=batch_with_llm_rewards.batch['llm_rewards'],
                response_mask=response_mask,
                index=batch_with_llm_rewards.non_tensor_batch['uid'],
                traj_index=batch_with_llm_rewards.non_tensor_batch['traj_uid'],
                norm_adv_by_std_in_grpo=True,
            )
            
            execution_time = time.time() - start_time
            print(f"Execution Time: {execution_time:.2f} s")
            
            if 'metrics' in batch_with_llm_rewards.meta_info:
                print("\n[Ablation Metrics]:")
                for k, v in batch_with_llm_rewards.meta_info['metrics'].items():
                    print(f"  - {k}: {v}")

            print_rewards_and_advantages(batch_with_llm_rewards, tokenizer, advantages, f"[LLM Rewards ({ABLATION_MODE})]", reward_key='llm_rewards')
            start_time = time.time()

        # --- Experiment 2: TRPO LTL Marking (Optional) ---
        if RUN_TRPO:
            print("\n\n--- Experiment 2: TRPO LTL Constraint Marking ---")
            if TRPO_USE_REWRITTEN_OBS:
                print(f"[Config] Using rewritten observations (LLM: {TRPO_REWRITE_LLM_ALIAS}) - State anchoring disabled")
            else:
                print("[Config] Using original observations - State anchoring enabled")
            import importlib
            importlib.reload(core_trpo) 

            batch_with_ltl_rewards = await core_trpo.apply_ltl_penalty(
                final_batch,
                tokenizer,
                penalty=TRPO_NEG_REWARD,
                reward=TRPO_POS_REWARD,
                trend_reward=TRPO_TREND_REWARD,
                verbose=True,
                llm_client_name=LLM_CLIENT_NAME,
                num_examine=1,
                log_dir=TRPO_LOG_DIR,
                use_rewritten_obs=TRPO_USE_REWRITTEN_OBS,
                rewrite_llm_alias=TRPO_REWRITE_LLM_ALIAS,
            )

            # Compute Advantages
            response_mask = (batch_with_ltl_rewards.batch['responses'] != tokenizer.pad_token_id).float()
            advantages, _ = core_trpo.compute_trpo_outcome_advantage(
                token_level_rewards=batch_with_ltl_rewards.batch['token_level_scores'], 
                ltl_rewards=batch_with_ltl_rewards.batch['ltl_rewards'],
                response_mask=response_mask,
                index=batch_with_ltl_rewards.non_tensor_batch['uid'], 
                traj_index=batch_with_ltl_rewards.non_tensor_batch['traj_uid'], 
                ltl_beta=TRPO_BETA, 
            )

            execution_time = time.time() - start_time
            print(f"Execution Time: {execution_time:.2f} s")

            if 'metrics' in batch_with_ltl_rewards.meta_info:
                print("\n[TRPO LTL Metrics]:")
                for k, v in batch_with_ltl_rewards.meta_info['metrics'].items():
                    print(f"  - {k}: {v}")

            print_rewards_and_advantages(batch_with_ltl_rewards, tokenizer, advantages, "[LTL Marked Rewards]", reward_key='ltl_rewards')

        print("\n\n--- Experiment Finished ---")
    finally:
        if ray.is_initialized():
            ray.shutdown()

if __name__ == "__main__":
    asyncio.run(main())
