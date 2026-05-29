import os
import torch
from transformers import AutoTokenizer
from collections import defaultdict
import numpy as np
from huggingface_hub import snapshot_download
import re
# Ensure core_trpo is importable
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from trpo import core_trpo
from verl import DataProto # Assuming DataProto is directly importable or in a known path
from verl.utils import hf_tokenizer

# --- Configuration ---
DEBUG_BATCH_PATH = "/workspace/Code/verl-agent/trpo_dataset/trpo_debug_batch_qwen2.5-7B.pt"
# --- End Configuration ---

def print_debug_info(batch: DataProto, tokenizer, hide_think: bool = True):
    """
    Prints detailed debugging information for the LTL TRPO process.
    This function is adapted from the Debugging Logic in ray_trainer.py.
    """
    print("\n--- LTL Debugging Info (from trpo_debugger.py) ---")
    
    uid_to_indices = defaultdict(list)
    for i, uid in enumerate(batch.non_tensor_batch['uid']):
        # if uid == "02f36bda-9aee-4368-a269-7e10149d8228":#mug coffe
        #     uid_to_indices[uid].append(i)
        # if uid =="9a406630-690b-441c-87c8-c87773c696ba":#put a clean plate in diningtable
        #     uid_to_indices[uid].append(i)
        if uid == "01f401f5-59eb-40f4-9a7b-2f0ab48ca88a":#put a watch in coffeetable.
            uid_to_indices[uid].append(i)
        # if uid == "e6270efe-480d-4c99-b4e6-c49006f76572":#put some mug on dresser
        #     uid_to_indices[uid].append(i)

    for uid, indices in uid_to_indices.items():
        # --- Outer group info (LTL formula is the same for the group) ---
        first_item_index = indices[0]
        prompt_str = tokenizer.decode(batch[first_item_index].batch['prompts'], skip_special_tokens=True)
        ltl_formula = batch.non_tensor_batch['ltl_formulas'][first_item_index]
        used_aps = batch.non_tensor_batch['used_ap_lists'][first_item_index]

        print(f"\n--- Prompt Group UID: {uid} ---")
        print(f"[Initial Prompt]: {prompt_str}")
        print(f"[Generated LTL]: {ltl_formula}")
        print(f"[Used APs]: {', '.join(used_aps) if used_aps else 'None'}")
        
        # --- Trajectory-specific info ---
        group_steps = batch[indices]
        traj_to_step_indices = defaultdict(list)
        for i, traj_uid in enumerate(group_steps.non_tensor_batch['traj_uid']):
            traj_to_step_indices[traj_uid].append(indices[i]) # Store original batch indices

        traj_counter = 0
        for traj_uid, step_indices_in_batch in traj_to_step_indices.items():
            traj_counter += 1
            print(f"\n  --- Trajectory {traj_counter} (traj_uid: {traj_uid}) ---")
            
            # Print each step of the trajectory
            for step_num, step_index in enumerate(step_indices_in_batch):
                response_str = tokenizer.decode(batch[step_index].batch['responses'], skip_special_tokens=True)
                
                if hide_think:
                    response_str = re.sub(r"<think>.*?</think>\s*", "", response_str, flags=re.DOTALL).strip()

                # Get the step-level penalty for this specific step
                ltl_penalty = batch.batch['ltl_rewards'][step_index].item()
                penalty_info = f"Penalty: {ltl_penalty}" if ltl_penalty != 0 else "No penalty" 

                print(f"    [Step {step_num+1} | {penalty_info}]: {response_str}")

            # The episode reward is the same for all steps of a trajectory
            final_episode_reward = batch.non_tensor_batch['episode_rewards'][step_indices_in_batch[-1]]
            print(f"  [Final Episode Reward]: {final_episode_reward}")

    print("--- End LTL Debugging ---\
")

def print_data(batch: DataProto, tokenizer):
    uid_to_indices = defaultdict(list)
    for i, uid in enumerate(batch.non_tensor_batch['uid']):
        uid_to_indices[uid].append(i)

    for uid, indices in uid_to_indices.items():
        # --- Outer group info (LTL formula is the same for the group) ---
        first_item_index = indices[2]
        prompt_str = tokenizer.decode(batch[first_item_index].batch['prompts'], skip_special_tokens=True)
        print(f"\n--- Prompt Group UID: {uid} ---")
        print(f"[Initial Prompt]: {prompt_str}")
        return

def main():
    # --- Control Flag ---
    HIDE_THINK_IN_OUTPUT = True

    if not os.path.exists(DEBUG_BATCH_PATH):
        print(f"Error: Debug batch file not found at {DEBUG_BATCH_PATH}")
        print("Please run the main training script with CAPTURE_TRPO_BATCH=1 to generate it.")
        return

    print(f"Loading debug batch from {DEBUG_BATCH_PATH}...")
    debug_info = torch.load(DEBUG_BATCH_PATH, weights_only=False)
    batch = debug_info['batch']
    
    # tokenizer_path = snapshot_download(debug_info['tokenizer_path'], local_files_only=True)
    # print(f"Loading tokenizer from {tokenizer_path}...")
    # tokenizer = hf_tokenizer(tokenizer_path, local_files_only=True)

    #'prompts', 'input_ids', 'response_mask', 'rollout_log_probs', 'responses', 'attention_mask', 'position_ids'
    print(batch.batch.keys())
    print(batch.non_tensor_batch.keys())
    # print("index:",batch.non_tensor_batch["index"][35:45])
    # print("data_source:",batch.non_tensor_batch["index"][35:45])
    # print("input_ids",batch.batch["input_ids"].shape)
    # print("response_mask",batch.batch["response_mask"].shape)
    # print("rollout_log_probs",batch.batch["rollout_log_probs"].shape)
    # print("responses",batch.batch["responses"].shape)
    # print("attention_mask",batch.batch["attention_mask"].shape)
    # print("position_ids",batch.batch["position_ids"].shape)

    # print_data(batch, tokenizer)

    # print("Running core_trpo.generate_ltl_for_batch...")
    # # Note: llm_client_name is hardcoded here for debugging.
    # # In a real scenario, you might want to pass it from a config or mock it.
    # batch = core_trpo.generate_ltl_for_batch(batch, tokenizer, llm_client_name="deepseek")

    # print("Running core_trpo.apply_ltl_penalty...")
    # # Note: penalty value is hardcoded here for debugging.
    # # In a real scenario, you might want to pass it from a config.
    # batch = core_trpo.apply_ltl_penalty(batch, tokenizer, penalty=-1.0)

    # print_debug_info(batch, tokenizer, hide_think=HIDE_THINK_IN_OUTPUT)

if __name__ == "__main__":
    main()
