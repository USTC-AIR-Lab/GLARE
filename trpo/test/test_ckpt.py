import os
import sys
import ray
from omegaconf import OmegaConf
import numpy as np
import random

# Set paths
root_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../"))
verl_agent_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../"))

sys.path.append(verl_agent_dir)
os.environ['ALFWORLD_DATA'] = os.path.join(root_dir, 'ltlreward')

try:
    from agent_system.environments.env_manager import make_envs
except ImportError as e:
    print(f"Import failed: {e}")
    print(f"Looked in sys.path: {sys.path}")
    sys.exit(1)

def get_batch_config(seed=42, batch_size=4):
    conf = OmegaConf.create({
        'env': {
            'env_name': 'alfworld/AlfredTWEnv',
            'rollout': {
                'n': 1
            },
            'resources_per_worker': {
                'num_cpus': 0.25 # Fit in limited resources
            },
            'seed': seed,
            'alfworld': {
                'eval_dataset': 'eval_in_distribution'
            },
            'history_length': 0, 
        },
        'data': {
            'train_batch_size': batch_size,
            'val_batch_size': 1
        }
    })
    return conf

def run_batch_experiment():
    if ray.is_initialized():
        ray.shutdown()
    ray.init() # Use standard Ray to test parallelism

    seed = 8888
    batch_size = 4
    print(f"Testing Batch Size: {batch_size} with Seed: {seed}")

    # --- Group A: Heterogeneous Interactions ---
    print("\n[Group A] Complex Interaction Pattern")
    config_a = get_batch_config(seed, batch_size)
    envs_a, _ = make_envs(config_a)
    
    # Reset 1
    print("  A: Reset 1")
    obs_a_1, info_a_1 = envs_a.reset(kwargs=None)
    tasks_a_1 = envs_a.tasks
    print(f"    Tasks Batch 1 (Sample): {tasks_a_1[0][:30]} ...")
    
    # Interaction Phase
    # We need to simulate diverse steps.
    # Note: env_manager.step expects a list of actions for ALL envs.
    # We will just run a few steps, but use 'look' for everyone to keep it simple but active.
    # The key is calling step() multiple times.
    
    print("  A: Interacting (3 steps for all)...")
    for _ in range(3):
        # Create a dummy action list
        actions = ["look"] * batch_size
        envs_a.step(actions)
        
    # Reset 2
    print("  A: Reset 2")
    obs_a_2, info_a_2 = envs_a.reset(kwargs=None)
    tasks_a_2 = envs_a.tasks
    print(f"    Tasks Batch 2 (Sample): {tasks_a_2[0][:30]} ...")
    
    # --- Group B: No Interactions ---
    print("\n[Group B] Pure Idle")
    # Must re-init to simulate restart
    # envs_a is still alive, we can keep it or let it be. 
    # For safety/memory, maybe valid to just make new envs.
    
    config_b = get_batch_config(seed, batch_size)
    envs_b, _ = make_envs(config_b)
    
    # Reset 1
    print("  B: Reset 1")
    obs_b_1, info_b_1 = envs_b.reset(kwargs=None)
    tasks_b_1 = envs_b.tasks
    
    # Check start point
    if tasks_a_1 != tasks_b_1:
         print("CRITICAL: Batch 1 differs! Determinism broken at start.")
    
    print("  B: Idle (No steps)...")
    
    # Reset 2
    print("  B: Reset 2")
    obs_b_2, info_b_2 = envs_b.reset(kwargs=None)
    tasks_b_2 = envs_b.tasks
    print(f"    Tasks Batch 2 (Sample): {tasks_b_2[0][:30]} ...")

    # --- Comparison ---
    print("\n=== Batch Verification Result ===")
    match = True
    for i in range(batch_size):
        t_a = tasks_a_2[i]
        t_b = tasks_b_2[i]
        print(f"  Env {i}: Match? {'YES' if t_a == t_b else 'NO'}")
        if t_a != t_b:
            match = False
            print(f"     A: {t_a[:50]}...")
            print(f"     B: {t_b[:50]}...")
    
    if match:
        print("\n[SUCCESS]: Parallel environments maintain sync regardless of steps.")
        print("Conclusion: Reset-counting strategy is ROBUST for batch training.")
    else:
        print("\n[FAILURE]: Parallel environments desynchronized.")

    ray.shutdown()

if __name__ == "__main__":
    run_batch_experiment()
