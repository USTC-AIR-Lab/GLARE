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
Observation Rewriting Module for Fair Comparison.

This module provides utilities to paraphrase environment observations using LLM,
designed for ablation studies comparing methods with/without state anchoring.

Core Philosophy:
- Agent sees ORIGINAL observations for decision-making (training tokens unchanged)
- Reward computation methods (GiGPO, GLARE, etc.) may use REWRITTEN observations
- No modification to batch tensors, only auxiliary text data
"""

import asyncio
import numpy as np
from typing import List, Dict, Any, Optional
from collections import defaultdict

from trpo.llm_client_factory import get_async_client


# =============================================================================
# 1. CORE REWRITING LOGIC (Lowest Level - Pure LLM calls)
# =============================================================================

DEFAULT_REWRITE_SYSTEM_PROMPT = """
You are an AI assistant helping to paraphrase environment observations for a reinforcement learning agent.
Rewrite the following observation using different sentence structures.

CRITICAL CONSTRAINT: You MUST preserve the exact names of objects (and their id, e.g. apple 1, desk 2), their locations and states, and spatial relationships.
Only change the phrasing. Do not add any extra conversational text.

Example:
Original: "On the diningtable 1, you see an apple 1, and a pan 2."
Rewritten: "You find a pen 2, and an apple 1 on the diningtable."
"""


async def _rewrite_single_obs(client, obs: str, system_prompt: str, temperature: float = 0.7) -> str:
    """
    Rewrite a single observation using the provided async client.

    Args:
        client: Async LLM client from get_async_client
        obs: Original observation text
        system_prompt: System prompt guiding the rewriting style
        temperature: Sampling temperature for diversity

    Returns:
        Rewritten observation string (fallback to modified original on failure)
    """
    if not obs or obs.strip() == "":
        return obs

    try:
        response = await client.chat.completions.create(
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": obs}
            ],
            temperature=temperature,
            max_tokens=1024
        )
        rewritten = response.choices[0].message.content.strip()
        return rewritten if rewritten else obs
    except Exception as e:
        print(f"[!] Error rewriting obs: {e}. Using fallback.")
        # Fallback: simple prefix modification to break exact matching
        return f"You look around and notice that {obs.lower()}"


async def rewrite_observations_batch(
    obs_list: List[str],
    llm_alias: str = "default_llm",
    system_prompt: Optional[str] = None,
    temperature: float = 0.7,
    max_concurrency: int = 20,
    deduplicate: bool = False  # Changed default to False for state anchoring elimination
) -> List[str]:
    """
    Batch rewrite observations.

    This is the CORE function that all high-level wrappers should use.
    By default, NO deduplication to ensure each observation gets a unique rewrite,
    which is critical for eliminating state anchoring advantages.

    Args:
        obs_list: List of observation strings to rewrite
        llm_alias: Alias for LLM client configuration
        system_prompt: Custom system prompt (uses default if None)
        temperature: Sampling temperature
        max_concurrency: Max concurrent LLM calls
        deduplicate: If True, deduplicate obs before rewriting (faster but less variety)

    Returns:
        List of rewritten observations, same order as input
    """
    if not obs_list:
        return []

    # Use default prompt if not provided
    prompt = system_prompt if system_prompt else DEFAULT_REWRITE_SYSTEM_PROMPT

    if deduplicate:
        # Legacy mode: deduplicate for efficiency
        unique_obs = list(set(obs for obs in obs_list if obs and obs.strip()))
        if not unique_obs:
            return obs_list

        print(f"[*] Rewriting {len(unique_obs)} unique observations (from {len(obs_list)} total)...")

        client = get_async_client(alias=llm_alias, max_concurrency=max_concurrency)
        tasks = [
            _rewrite_single_obs(client, obs, prompt, temperature)
            for obs in unique_obs
        ]
        rewritten_unique = await asyncio.gather(*tasks)

        obs_to_rewritten = {orig: rew for orig, rew in zip(unique_obs, rewritten_unique)}
        result = []
        for obs in obs_list:
            if not obs or not obs.strip():
                result.append(obs)
            else:
                result.append(obs_to_rewritten.get(obs, obs))
        return result
    else:
        # New default: rewrite each observation independently
        # This ensures even identical observations get different rewrites
        valid_obs = [(i, obs) for i, obs in enumerate(obs_list) if obs and obs.strip()]

        if not valid_obs:
            return obs_list

        print(f"[*] Rewriting {len(valid_obs)} observations independently (no dedup)...")

        client = get_async_client(alias=llm_alias, max_concurrency=max_concurrency)

        # Create task for each observation (not deduplicated)
        tasks = [
            _rewrite_single_obs(client, obs, prompt, temperature)
            for _, obs in valid_obs
        ]

        # Execute concurrently
        rewritten = await asyncio.gather(*tasks)

        # Build result maintaining original order
        result = list(obs_list)  # Copy original
        for (orig_idx, _), new_obs in zip(valid_obs, rewritten):
            result[orig_idx] = new_obs

        return result


def run_rewrite_sync(
    obs_list: List[str],
    llm_alias: str = "default_llm",
    system_prompt: Optional[str] = None,
    temperature: float = 1.5,
    max_concurrency: int = 20
) -> List[str]:
    """
    Synchronous wrapper for rewrite_observations_batch.

    Handles event loop management for different environments (script, Jupyter, etc.)
    """
    async def _run():
        return await rewrite_observations_batch(
            obs_list=obs_list,
            llm_alias=llm_alias,
            system_prompt=system_prompt,
            temperature=temperature,
            max_concurrency=max_concurrency
        )

    try:
        return asyncio.run(_run())
    except RuntimeError:
        # Handle case where event loop already exists (Jupyter, some RL frameworks)
        loop = asyncio.get_event_loop()
        return loop.run_until_complete(_run())


# =============================================================================
# 2. HIGH-LEVEL WRAPPERS (Application-Specific)
# =============================================================================

async def rewrite_traces_for_glare(
    traces_map: Dict[str, Any],
    llm_alias: str = "default_llm",
    verbose: bool = False
) -> Dict[str, Any]:
    """
    Rewrite observations in traces_map for GLARE (TRPO/LTL) reward computation.

    This modifies traces_map IN-PLACE and returns it for convenience.
    GLARE uses this to compute LTL rewards without state anchoring advantage.

    Args:
        traces_map: Output of reconstruct_readable_traces()
        llm_alias: LLM client alias
        verbose: Print debug info

    Returns:
        The modified traces_map (same object, modified in-place)
    """
    # Collect all observations from traces
    # Skip meaningless observations like "Nothing happens."
    SKIP_OBS = {'Nothing happens.', 'OBS_NOT_FOUND', ''}

    all_obs = []
    step_references = []  # Store (traj_uid, step_idx) for mapping back
    skipped_count = 0

    for traj_uid, traj_data in traces_map.items():
        for step_idx, step in enumerate(traj_data.get('trace', [])):
            obs = step.get('observation', '').strip()

            # Skip meaningless observations
            if obs in SKIP_OBS:
                skipped_count += 1
                continue

            all_obs.append(obs)
            step_references.append((traj_uid, step_idx))

    if not all_obs:
        if verbose:
            print("[GLARE-Rewrite] No observations found in traces.")
        return traces_map

    # Stats before rewrite
    unique_before = len(set(all_obs))
    total_processed = len(all_obs)

    # Batch rewrite (async)
    rewritten_obs = await rewrite_observations_batch(all_obs, llm_alias=llm_alias)

    # Map back to traces_map
    for (traj_uid, step_idx), new_obs in zip(step_references, rewritten_obs):
        traces_map[traj_uid]['trace'][step_idx]['observation'] = new_obs

    if verbose:
        print(f"[GLARE-Rewrite] Rewrote {len(all_obs)} observations in {len(traces_map)} trajectories (skipped {skipped_count} meaningless).")

        # Check diversity
        unique_rewritten = len(set(rewritten_obs))
        print(f"[GLARE-Rewrite] Unique obs: {unique_before} (before) -> {unique_rewritten} (after) / {total_processed} total")
        print(f"[GLARE-Rewrite] Diversity: {100*unique_before/total_processed:.1f}% (before) -> {100*unique_rewritten/total_processed:.1f}% (after)")

        # Show before/after comparison for a few samples
        print("\n[GLARE-Rewrite] Sample comparisons:")
        for i in range(min(5, len(all_obs))):
            orig = all_obs[i]
            new = rewritten_obs[i]
            print(f"  [{i}] Original:  {orig[:60]}...")
            print(f"      -> {new[:60]}...")
            print()

    return traces_map


def inject_rewritten_obs_to_batch(
    batch,
    tokenizer,
    llm_alias: str = "default_llm",
    verbose: bool = False
):
    """
    Extract observations from batch, rewrite them, and inject into non_tensor_batch.

    This is designed for methods like GiGPO that may need rewritten obs
    stored in the batch for later processing. The original batch tensors
    (prompts/responses) remain unchanged.

    Args:
        batch: DataProto batch
        tokenizer: Tokenizer for decoding prompts
        llm_alias: LLM client alias
        verbose: Print debug info

    Returns:
        Modified batch with 'rewritten_obs' in non_tensor_batch
    """
    # Decode all prompts
    all_prompts_str = tokenizer.batch_decode(batch.batch['prompts'], skip_special_tokens=True)

    # Extract observations using same logic as reconstruct_readable_traces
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

    # Deduplicate for efficiency
    unique_obs = list(set(obs for obs in obs_list if obs != "OBS_NOT_FOUND"))

    if not unique_obs:
        if verbose:
            print("[GiGPO-Rewrite] No valid observations found to rewrite.")
        batch.non_tensor_batch['rewritten_obs'] = np.array(obs_list, dtype=object)
        return batch

    if verbose:
        print(f"[GiGPO-Rewrite] Found {len(unique_obs)} unique observations. Rewriting...")

    # Rewrite unique observations
    rewritten_unique = run_rewrite_sync(unique_obs, llm_alias=llm_alias)

    # Build mapping and map back
    obs_to_rewritten = {orig: rew for orig, rew in zip(unique_obs, rewritten_unique)}
    obs_to_rewritten["OBS_NOT_FOUND"] = "OBS_NOT_FOUND"

    rewritten_list = [obs_to_rewritten.get(obs, obs) for obs in obs_list]

    # Inject into batch
    batch.non_tensor_batch['rewritten_obs'] = np.array(rewritten_list, dtype=object)

    if verbose:
        print(f"[GiGPO-Rewrite] Successfully injected 'rewritten_obs' into batch.")

    return batch


# =============================================================================
# 3. UTILITY FUNCTIONS
# =============================================================================

def extract_observations_from_batch(batch, tokenizer) -> List[str]:
    """
    Extract observations from batch prompts without rewriting.
    Utility for debugging or custom processing.
    """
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

    return obs_list


def compare_observations(original: List[str], rewritten: List[str], max_show: int = 3):
    """
    Print side-by-side comparison of original vs rewritten observations.
    """
    print("\n" + "="*80)
    print("OBSERVATION REWRITE COMPARISON")
    print("="*80)

    for i, (orig, rew) in enumerate(zip(original, rewritten)):
        if i >= max_show:
            print(f"\n... and {len(original) - max_show} more ...")
            break

        print(f"\n[{i+1}] Original:  {orig[:100]}{'...' if len(orig) > 100 else ''}")
        print(f"[{i+1}] Rewritten: {rew[:100]}{'...' if len(rew) > 100 else ''}")

    print("="*80)
