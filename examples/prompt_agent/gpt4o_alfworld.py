import json
import os
import numpy as np
import time
import logging
from datetime import datetime
from omegaconf import OmegaConf
from agent_system.environments.env_manager import *
from openai import OpenAI

def build_env(env_name, env_num=1, group_n=1, seed=1):
    if env_name == "alfworld":
        # Test AlfWorldEnvironmentManager
        from agent_system.environments.env_package.alfworld import alfworld_projection
        from agent_system.environments.env_package.alfworld import build_alfworld_envs
        alf_config_path = os.path.join(os.path.dirname(__file__), '../../agent_system/environments/env_package/alfworld/configs/config_tw.yaml')
        env_kwargs = {
            'eval_dataset': "train", # 'eval_in_distribution' or 'eval_out_of_distribution'
        }
        resources_per_worker = {"num_cpus": 0.05, "num_gpus": 0.0}
        # env_num here represents the number of unique tasks (prompts)
        # group_n represents the number of rollouts per task
        # We pass the calculated seed to ensure we start from the correct task index
        envs = build_alfworld_envs(alf_config_path, seed=seed, env_num=env_num, group_n=group_n, is_train=False, env_kwargs=env_kwargs, resources_per_worker=resources_per_worker)
        # === 关键修改：构建一个 Mock Config ===
        # AlfWorldEnvironmentManager 需要访问 config.env.history_length
        mock_config = OmegaConf.create({
            'env': {
                'history_length': 20,  # 你希望包含多少轮历史信息？1 是合理值
                'env_name': 'alfworld/AlfredThorEnv' # 顺便把名字也放进去
            }
        })
        env_manager = AlfWorldEnvironmentManager(envs, alfworld_projection, mock_config)
    else:
        raise ValueError(f"Unsupported environment name: {env_name}")
    
    return env_manager

import asyncio
import sys

# Ensure the project root is in sys.path to import from trpo
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../')))

from trpo.llm_client_factory import get_async_client

class Agent:
    def __init__(self, client_alias="sglang1",max_concurrent=300):
        """
        Initializes the agent using the central LLM client factory.
        
        Args:
            client_alias (str): The alias/section name in config.ini to use for connection details.
        """
        try:
            # This returns an AsyncLLMClientWrapper which automatically handles the model name
            self.client = get_async_client(client_alias, max_concurrent)
            logging.info(f"Agent initialized with client alias: {client_alias} (Model: {self.client.model_name})")
        except Exception as e:
            logging.error(f"Failed to initialize LLM client with alias '{client_alias}': {e}")
            raise e
        
    async def get_action_async(self, obs):
        try:
            # The wrapper automatically injects the 'model' parameter from config
            response = await self.client.chat.completions.create(
                messages=[
                    {
                        "role": "user", 
                        "content": obs
                    }
                ],
                temperature=1,
                max_tokens=8192,
            )
            # print(response)
            action = response.choices[0].message.content.strip()
        except Exception as e:
            logging.error(f"GPT API Error: {e}")
            action = "look" # Fallback action
        return action

async def main():
    # -------- Setup Directories --------
    timestamp_str = datetime.now().strftime('%Y%m%d_%H%M%S')
    base_output_dir = os.path.join(
        os.path.dirname(__file__),
        "/workspace/Code/verl-agent/trpo_dataset/json/alfworld_prompt_agent_trace"
    )
    # Create a timestamped subdirectory for this run
    run_dir = os.path.join(base_output_dir, timestamp_str)
    os.makedirs(run_dir, exist_ok=True)

    # -------- logging ----------
    log_fp = os.path.join(run_dir, "run.log")
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(message)s",
        handlers=[logging.FileHandler(log_fp, encoding="utf-8"), logging.StreamHandler()],
    )

    # Suppress noisy logs
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("openai").setLevel(logging.WARNING)

    # -------- Parameters ----------
    max_steps = 50
    # GRPO-style Configuration
    start_task_idx = 0  # <--- NEW: Start sampling from this task index (0-based)
    n_unique_tasks =20  # How many UNIQUE tasks to run in this batch
    n_rollouts = 8      # How many parallel trajectories per task

    # Total number of parallel environments = tasks * rollouts
    total_env_num = n_unique_tasks * n_rollouts

    env_name = "alfworld" 

    # Keywords for 6 subtasks
    TASKS = [
        "pick_and_place",
        "pick_two_obj_and_place",
        "look_at_obj_in_light",
        "pick_heat_then_place_in_recep",
        "pick_cool_then_place_in_recep",
        "pick_clean_then_place_in_recep",
    ]
    # -------- Environment and agent setup ----------
    # Calculate base seed. Assuming default seed was 1.
    # If start_task_idx=0, seed=1. If start_task_idx=10, seed=11.
    base_seed = 1 + start_task_idx
    logging.info(f"Initializing environments... Start Task Index: {start_task_idx} (Seed: {base_seed})")
    env_manager = build_env(env_name, env_num=n_unique_tasks, group_n=n_rollouts, seed=base_seed)
    agent = Agent()
    # Accumulated statistics
    task_success_cnt = defaultdict(int)
    task_total_cnt = defaultdict(int)

    # ======================= Main Loop =======================
    logging.info(f"\n========== Start generation (Tasks: {n_unique_tasks}, Rollouts per task: {n_rollouts}) ==========")
    start_time = time.time()
    kwargs = {}
    obs, infos = env_manager.reset(kwargs)
    env_dones = [False] * total_env_num

    # Extract Task Names for file naming
    env_task_names = []

    for i in range(total_env_num):
        obs_text = obs["text"][i]
        prefix = "Your task is to: "
        if prefix in obs_text:
            start_idx = obs_text.find(prefix) + len(prefix)
            end_idx = obs_text.find("\n", start_idx)
            if end_idx == -1: end_idx = len(obs_text)
            raw_task = obs_text[start_idx:end_idx].strip()
        else:
            raw_task = f"unknown_task_{i}"

        safe_task_name = "".join([c if c.isalnum() else "_" for c in raw_task])
        safe_task_name = safe_task_name[:100]
        env_task_names.append(safe_task_name)

    unique_task_names = sorted(list(set(env_task_names)))
    logging.info(f"Unique tasks in this batch: {len(unique_task_names)}")
    for t_name in unique_task_names:
        logging.info(f"  - {t_name}")

    # Initialize structured dialogue storage for each environment
    env_dialogues = [[] for _ in range(total_env_num)]

    # Initial User Turn
    for i in range(total_env_num):
        initial_content = {
            "observation": obs["text"][i],
            "admissible_commands": infos[i].get("admissible_commands", [])
        }
        env_dialogues[i].append({
            "role": "user", 
            "content": json.dumps(initial_content)
        })

    # Statistics for single round
    overall_success_this_round = np.zeros(total_env_num, dtype=bool)
    task_success_cnt = defaultdict(int)
    task_total_cnt = defaultdict(int)

    for step_idx in range(max_steps):
        logging.info(f"Step {step_idx}; Dones ({np.array(env_dones).sum().item()}/{total_env_num}); SR {overall_success_this_round.mean().item():.2%}")

        # --- Async Action Generation ---
        # Create tasks for all active environments
        gpt_tasks = []
        active_indices = []

        for i in range(total_env_num):
            if not env_dones[i]:
                current_obs = obs["text"][i]
                gpt_tasks.append(agent.get_action_async(current_obs))
                active_indices.append(i)
        
        # Await all GPT calls in parallel
        if gpt_tasks:
            gpt_responses = await asyncio.gather(*gpt_tasks)
        else:
            gpt_responses = []

        # Re-assemble the full actions list (including "None" for done envs)
        actions = ["None"] * total_env_num
        for idx, action in zip(active_indices, gpt_responses):
            actions[idx] = action
            
            # Record Assistant Turn
            env_dialogues[idx].append({
                "role": "assistant",
                "content": action
            })

        # Log first active action for debugging
        first_active = next((a for i, a in enumerate(actions) if not env_dones[i]), None)
        if first_active:
                logging.info(f"  Sample Action: {first_active[:70].replace(chr(10), ' ')}...")


        # --- Environment stepping ---
        obs, rewards, dones, infos = env_manager.step(actions)

        # --- Record Tool/Environment Turn & Determine endings ---
        for i in range(total_env_num):
            if env_dones[i]:
                continue
            
            # Record Tool Turn (Environment Feedback)
            if not dones[i]:
                tool_content = {
                    "observation": obs["text"][i],
                    "admissible_commands": infos[i].get("admissible_commands", [])
                }
                env_dialogues[i].append({
                    "role": "tool",
                    "content": json.dumps(tool_content)
                })

            if dones[i]:
                env_dones[i] = True
                won = bool(infos[i].get("won", False))
                overall_success_this_round[i] = won
                
                # Add finished marker
                env_dialogues[i].append({
                    "role": "assistant", 
                    "content": "I am finished."
                })

                # Parse task type
                gamefile = infos[i].get("extra.gamefile", "")
                matched = False
                for task in TASKS:
                    if task in gamefile:
                        task_total_cnt[task] += 1
                        if won:
                            task_success_cnt[task] += 1
                        matched = True
                        break
                if not matched:
                    # Unrecognized tasks are also counted in total
                    task_total_cnt["other"] += 1
                    if won:
                        task_success_cnt["other"] += 1

        if all(env_dones):
            logging.info("All environments finished early!")
            break

    # -------- Save Dialogues to separate JSONL files per task --------
    for env_idx, dialogue in enumerate(env_dialogues):
        task_name = env_task_names[env_idx]
        trace_file = os.path.join(run_dir, f"{task_name}.jsonl")
        
        # We wrap each dialogue in a dict with metadata
        trace_entry = {
            "env_idx": env_idx,
            "task_name": task_name,
            "success": bool(overall_success_this_round[env_idx]),
            "dialogue": dialogue
        }
        
        with open(trace_file, 'a', encoding='utf-8') as f:
            f.write(json.dumps(trace_entry, ensure_ascii=False) + "\n")
            
    logging.info(f"Saved traces to task-specific files in {run_dir}")

    # -------- Detailed Reporting --------
    round_success_rate = overall_success_this_round.mean()
    logging.info(f"Overall success: {round_success_rate:.4f}")

    # 1. Broad Categories
    logging.info("--- Category Success Rates ---")
    for task in TASKS + ["other"]:
        if task_total_cnt.get(task, 0) > 0:
            rate = task_success_cnt[task] / task_total_cnt[task]
            logging.info(
                f"    {task:<35s}: {rate:.4f} "
                f"({task_success_cnt[task]}/{task_total_cnt[task]})"
            )

    # 2. Specific Task Names
    logging.info("--- Specific Task Success Rates ---")
    
    # Aggregate stats per unique task name
    specific_task_stats = defaultdict(lambda: {"total": 0, "won": 0})
    for i in range(total_env_num):
        t_name = env_task_names[i]
        specific_task_stats[t_name]["total"] += 1
        if overall_success_this_round[i]:
            specific_task_stats[t_name]["won"] += 1
            
    for t_name in sorted(specific_task_stats.keys()):
        stats = specific_task_stats[t_name]
        rate = stats["won"] / stats["total"]
        logging.info(
            f"    {t_name:<60s}: {rate:.4f} "
            f"({stats['won']}/{stats['total']})"
        )

    logging.info(
        f"Time elapsed: {time.time() - start_time:.2f}s\n"
    )

    # ======================= Final Summary =======================
    logging.info("=============== Final Summary ===============")
    logging.info(
        f"Envs: {total_env_num}"
    )

if __name__ == "__main__":
    asyncio.run(main())
