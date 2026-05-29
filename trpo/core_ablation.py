"""
This file encapsulates the logic for an ablation study where an LLM is asked
to directly assign step-level penalties, as opposed to the main LTL-based
rewarding mechanism in core_trpo.py.

It provides a single interface, `apply_direct_llm_penalty`, which takes a batch
and an expert trace, and returns the batch augmented with direct LLM rewards.
"""
import json
import re
import asyncio
from collections import defaultdict
import torch
import numpy as np

from verl import DataProto
from trpo.llm_client_factory import get_async_client
from trpo.trace_utils import reconstruct_readable_traces

from trpo.prompt.alfworld import SYSTEM_DIRECT_PROMPT, INPUT_DIRECT_PROMPT

async def _generate_penalty_for_group(goal: str, successful_traces: list, failed_traces: list, client):
    """
    Generates rewards/penalties for a single group of trajectories (one task instance).
    """
    def format_traces(trace_list, label_prefix):
        formatted = []
        for i, t in enumerate(trace_list):
            steps = []
            for j, s in enumerate(t['trace']):
                obs = s['observation'].replace('\n', ' ')
                steps.append(f"  - Step {j+1}: Obs: {obs} Act: {s['action']}")
            formatted.append(f"{label_prefix}_{i+1} (uid: {t['uid']}):\n" + "\n".join(steps))
        return "\n\n".join(formatted) if formatted else f"No {label_prefix} traces."

    all_traces = successful_traces + failed_traces
    if not all_traces:
        return {}

    prompt = INPUT_DIRECT_PROMPT.format(
        goal=goal,
        traces_str=format_traces(all_traces, "trajectory")
    )
    
    try:
        resp = await client.chat.completions.create(
            messages=[
                {"role": "system", "content": SYSTEM_DIRECT_PROMPT},
                {"role": "user", "content": prompt}
            ],
            temperature=1.0
        )
        llm_response = resp.choices[0].message.content
        print(llm_response)
        json_start_idx = llm_response.rfind("```json")
        if json_start_idx != -1:
            json_end_idx = llm_response.find("```", json_start_idx + 7) # +7 for len("```json")
            if json_end_idx != -1:
                json_content = llm_response[json_start_idx + 7:json_end_idx].strip()
                return json.loads(json_content)
            else:
                print("Warning: Invalid json format (missing closing ```). Returning empty for this group.")
                return {}
        else:
            print("Warning: Invalid json format (missing ```json). Returning empty for this group.")
            return {}
    except Exception as e:
        print(f"Error during API LLM call for group: {e}")
        return {}

async def apply_direct_llm_penalty(
    batch: DataProto, 
    tokenizer, 
    penalty: float = -1.0, 
    reward_val: float = 0.2,
    client_name: str = "deepseek"
) -> DataProto:
    """
    Analyzes a batch of trajectories, groups them by task (uid), identifies expert vs. failed traces,
    asks an LLM to directly assign penalties in parallel, and adds them to the batch.
    """
    # 1. Initialize Client
    client = get_async_client(client_name)

    # 2. Reconstruct Traces
    if "uid" not in batch.non_tensor_batch:
        raise ValueError("Batch does not contain 'uid' for grouping trajectories.")
        
    all_reconstructed_traces = reconstruct_readable_traces(batch, tokenizer)
    
    # 3. Group by Task UID
    uid_to_indices = defaultdict(list)
    for i, uid in enumerate(batch.non_tensor_batch["uid"]):
        uid_to_indices[uid].append(i)

    # 4. Prepare Parallel Tasks
    async def _run_async_tasks():
        tasks = []
        
        # Concurrency Control
        MAX_CONCURRENT_REQUESTS = 10
        semaphore = asyncio.Semaphore(MAX_CONCURRENT_REQUESTS)

        async def sem_task(coro):
            async with semaphore:
                return await coro

        task_metadata = [] # To map results back to batch indices

        for uid, indices in uid_to_indices.items():
            group_traj_uids = set(batch[indices].non_tensor_batch["traj_uid"])
            
            if not group_traj_uids:
                continue
                
            first_traj_uid = next(iter(group_traj_uids))
            goal = all_reconstructed_traces[first_traj_uid]["goal"]
            
            successful_traces = []
            failed_traces = []
            
            for traj_uid in group_traj_uids:
                reconstructed_data = all_reconstructed_traces[traj_uid]
                trace_to_append = {
                    "uid": traj_uid,
                    "trace": reconstructed_data["trace"],
                }
                if reconstructed_data["success"]:
                    successful_traces.append(trace_to_append)
                else:
                    failed_traces.append(trace_to_append)
            
            # Create task for this group
            tasks.append(
                sem_task(_generate_penalty_for_group(
                    goal, successful_traces, failed_traces, client
                ))
            )
            # Store metadata needed to apply results
            task_metadata.append({
                'indices': indices, # Batch indices belonging to this group
                'group_traj_uids': group_traj_uids # Traj UIDs in this group
            })
            
        results = await asyncio.gather(*tasks)
        return results, task_metadata

    print("Sending requests to LLM for direct penalty marking (Group-wise Parallel)...")
    group_penalties_list, task_metadata_list = await _run_async_tasks()
    
    # 5. Apply Penalties to Batch
    # Aligning with core_trpo structure for compatibility with compute_trpo_outcome_advantage
    device = batch.batch['responses'].device
    ltl_neg_rewards = torch.zeros(len(batch), dtype=torch.float32, device=device)
    ltl_pos_rewards = torch.zeros(len(batch), dtype=torch.float32, device=device)
    
    for penalties_data, metadata in zip(group_penalties_list, task_metadata_list):
        if not penalties_data:
            continue
            
        group_indices = metadata['indices']
        
        # Build a map for this group: traj_uid -> list of batch indices
        traj_uid_to_batch_indices = defaultdict(list)
        # We need to scan the batch indices for this group to map them to traj_uids
        # Since 'indices' are global batch indices, we can look up traj_uid from batch
        for idx in group_indices:
            t_uid = batch.non_tensor_batch['traj_uid'][idx]
            traj_uid_to_batch_indices[t_uid].append(idx)
            
        # Ensure indices are sorted to correspond to step 1, 2, 3...
        for t_uid in traj_uid_to_batch_indices:
            traj_uid_to_batch_indices[t_uid].sort()

        # Apply rewards/penalties from LLM analysis
        for traj_key, analysis_info in penalties_data.items():
            uid = analysis_info.get('uid')
            reward_steps = analysis_info.get('reward_steps', [])
            penalty_steps = analysis_info.get('penalty_steps', [])
            
            if not uid: continue
            if uid not in traj_uid_to_batch_indices: continue

            batch_indices_for_traj = traj_uid_to_batch_indices[uid]
            
            # Apply Positive Rewards (reward_val)
            for step_num in reward_steps:
                if 1 <= step_num <= len(batch_indices_for_traj):
                    idx = batch_indices_for_traj[step_num - 1]
                    ltl_pos_rewards[idx] = reward_val
            
            # Apply Negative Penalties (penalty)
            for step_num in penalty_steps:
                if 1 <= step_num <= len(batch_indices_for_traj):
                    idx = batch_indices_for_traj[step_num - 1]
                    ltl_neg_rewards[idx] = penalty

    batch.batch['ltl_neg_rewards'] = ltl_neg_rewards
    batch.batch['ltl_pos_rewards'] = ltl_pos_rewards
    batch.batch['ltl_rewards'] = ltl_neg_rewards + ltl_pos_rewards
    
    # Also remove the old key if it exists to avoid confusion
    if 'direct_llm_rewards' in batch.batch:
        del batch.batch['direct_llm_rewards']
        
    return batch