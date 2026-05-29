# Copyright 2025 Nanyang Technological University (NTU), Singapore
# and the verl-agent team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
Rule-Based Observation Noise Injection.

This module provides deterministic, random perturbations to observations
by appending meaningless sentences and non-existent objects.
Designed to eliminate state anchoring advantages without LLM costs.

Key features:
- Fast: No LLM calls, pure Python operations
- Controllable: Configurable noise intensity and random seed
- Effective: Same obs -> different outputs (true randomness)
"""

import random
import re
from typing import List, Dict, Any, Optional


# =============================================================================
# 1. NOISE COMPONENTS LIBRARY
# =============================================================================

# Meaningless sentences that don't affect task understanding
# These are observations that don't change the world state
MEANINGLESS_SENTENCES = [
    "The room temperature feels comfortable.",
    "You hear a faint humming sound from somewhere.",
    "A gentle breeze passes through.",
    "The lighting remains steady.",
    "You notice the floor is clean.",
    "The ceiling looks ordinary.",
    "There is a slight echo in the room.",
    "You smell something neutral in the air.",
    "The atmosphere is quiet.",
    "Shadows shift slightly on the wall.",
]

# Non-existent objects that won't be in AlfWorld
# Format: "object_name id" to match AlfWorld's naming convention
FAKE_OBJECTS = [
    "unicorn 1",
    "magic wand 2",
    "treasure chest 1",
    "crystal ball 1",
    "golden key 3",
    "ancient scroll 2",
    "phoenix feather 1",
    "dragon scale 4",
    "mystery orb 2",
    "enchanted book 1",
    "invisible cloak 1",
    "time crystal 3",
    "star fragment 2",
    "moonstone 1",
    "comet tail 1",
]

# Location phrases for fake objects
LOCATION_PHRASES = [
    "in the corner",
    "on the floor nearby",
    "on a shelf you hadn't noticed",
    "behind you",
    "to your left",
    "to your right",
    "in the shadows",
    "on the ceiling somehow",
]


# =============================================================================
# 2. CORE NOISE FUNCTIONS
# =============================================================================

def generate_noise_segment(seed: Optional[int] = None) -> str:
    """
    Generate a random noise segment combining:
    - 1 meaningless sentence
    - 1 fake object with random location

    Args:
        seed: Optional random seed for reproducibility

    Returns:
        A noise string to append to observation
    """
    rng = random.Random(seed) if seed is not None else random

    # Pick components
    sentence = rng.choice(MEANINGLESS_SENTENCES)
    obj = rng.choice(FAKE_OBJECTS)
    loc = rng.choice(LOCATION_PHRASES)

    # Construct noise
    noise = f" {sentence} You also notice {obj} {loc}."

    return noise


def add_noise_to_observation(
    obs: str,
    noise_intensity: float = 1.0,
    seed: Optional[int] = None
) -> str:
    """
    Add rule-based noise to a single observation.

    Args:
        obs: Original observation
        noise_intensity: 0.0-1.0, controls probability of adding noise
        seed: Optional seed for reproducibility

    Returns:
        Noisy observation
    """
    # Skip invalid observations
    if not obs or obs in {'Nothing happens.', 'OBS_NOT_FOUND', ''}:
        return obs

    # Determine if we add noise based on intensity
    rng = random.Random(seed) if seed is not None else random
    if rng.random() > noise_intensity:
        return obs

    # Generate and append noise
    noise = generate_noise_segment(seed=seed)
    return obs + noise


# =============================================================================
# 3. HIGH-LEVEL WRAPPERS (for GLARE and GiGPO)
# =============================================================================

def add_noise_to_traces(
    traces_map: Dict[str, Any],
    noise_intensity: float = 1.0,
    seed: Optional[int] = None,
    verbose: bool = False
) -> Dict[str, Any]:
    """
    Add rule-based noise to all observations in traces_map.
    Modifies in-place and returns the modified dict.

    Args:
        traces_map: Output of reconstruct_readable_traces()
        noise_intensity: Probability of adding noise to each observation (0.0-1.0)
        seed: Random seed for reproducibility. If None, uses true randomness
        verbose: Print statistics

    Returns:
        Modified traces_map
    """
    total_obs = 0
    modified_obs = 0
    skipped_obs = 0

    # Use a counter as part of seed to ensure different noise per observation
    counter = 0

    for traj_uid, traj_data in traces_map.items():
        for step in traj_data.get('trace', []):
            obs = step.get('observation', '').strip()
            total_obs += 1

            # Skip invalid
            if obs in {'Nothing happens.', 'OBS_NOT_FOUND', ''}:
                skipped_obs += 1
                continue

            # Generate unique seed per observation if base seed provided
            obs_seed = (seed + counter) if seed is not None else None
            counter += 1

            # Add noise
            new_obs = add_noise_to_observation(obs, noise_intensity, seed=obs_seed)
            step['observation'] = new_obs

            if new_obs != obs:
                modified_obs += 1

    if verbose:
        print(f"[RuleNoise] Processed {total_obs} observations.")
        print(f"[RuleNoise] Modified: {modified_obs}, Skipped: {skipped_obs}")

        # Diversity check
        all_obs = []
        for traj_data in traces_map.values():
            for step in traj_data.get('trace', []):
                obs = step.get('observation', '')
                if obs and obs not in {'Nothing happens.', 'OBS_NOT_FOUND'}:
                    all_obs.append(obs)

        unique_count = len(set(all_obs))
        print(f"[RuleNoise] Diversity: {unique_count}/{len(all_obs)} unique ({100*unique_count/len(all_obs):.1f}%)")

    return traces_map


def add_noise_to_batch(
    batch,
    tokenizer,
    noise_intensity: float = 1.0,
    seed: Optional[int] = None,
    verbose: bool = False
):
    """
    Add rule-based noise to observations in a DataProto batch.
    Stores result in batch.non_tensor_batch['noisy_obs'].

    Args:
        batch: DataProto batch
        tokenizer: Tokenizer for decoding
        noise_intensity: Probability of adding noise
        seed: Random seed
        verbose: Print stats

    Returns:
        Modified batch
    """
    # Decode prompts to extract observations
    all_prompts_str = tokenizer.batch_decode(batch.batch['prompts'], skip_special_tokens=True)

    obs_list = []
    obs_start_tag = "is:"
    obs_end_tag = "\nYour"

    for prompt_str in all_prompts_str:
        observation = "OBS_NOT_FOUND"
        obs_start = prompt_str.find(obs_start_tag)
        if obs_start != -1:
            obs_end = prompt_str.find(obs_end_tag, obs_start + len(obs_start_tag))
            if obs_end != -1:
                observation = prompt_str[obs_start + len(obs_start_tag):obs_end].strip()
        obs_list.append(observation)

    # Add noise to each observation with unique seed
    noisy_obs_list = []
    for i, obs in enumerate(obs_list):
        obs_seed = (seed + i) if seed is not None else None
        noisy_obs = add_noise_to_observation(obs, noise_intensity, seed=obs_seed)
        noisy_obs_list.append(noisy_obs)

    # Store in batch
    import numpy as np
    batch.non_tensor_batch['noisy_obs'] = np.array(noisy_obs_list, dtype=object)

    if verbose:
        modified = sum(1 for orig, new in zip(obs_list, noisy_obs_list) if orig != new)
        unique_before = len(set(obs_list))
        unique_after = len(set(noisy_obs_list))
        print(f"[RuleNoise] Batch: {modified}/{len(obs_list)} modified")
        print(f"[RuleNoise] Diversity: {unique_before} -> {unique_after} unique")

    return batch


# =============================================================================
# 4. BACKWARD COMPATIBILITY
# =============================================================================

def rewrite_traces_for_glare_rule_based(
    traces_map: Dict[str, Any],
    seed: Optional[int] = None,
    verbose: bool = False
) -> Dict[str, Any]:
    """
    Drop-in replacement for rewrite_traces_for_glare using rule-based noise.
    Uses noise_intensity=1.0 (always add noise) for maximum diversity.
    """
    return add_noise_to_traces(
        traces_map,
        noise_intensity=1.0,
        seed=seed,
        verbose=verbose
    )
