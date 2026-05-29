"""
Spacy-based Atomic Proposition (AP) Extractor.
Extracts APs from observations and actions using NLP rules.
"""
import re
import numpy as np
import spacy
from verl import DataProto

lp = None

def _load_spacy():
    global nlp
    if nlp is None:
        try:
            nlp = spacy.load("en_core_web_sm")
        except OSError:
            print("Spacy en_core_web_sm not found. Downloading...")
            spacy.cli.download("en_core_web_sm")
            nlp = spacy.load("en_core_web_sm")

def spacy_extract_aps_from_batch(batch: DataProto, reconstructed_traces: dict) -> DataProto:
    """
    Extracts Atomic Propositions (APs) for each step by using the clean,
    pre-reconstructed trace data, avoiding redundant token decoding and parsing.
    """
    _load_spacy()

    step_aps = np.empty(len(batch), dtype=object)

    # Iterate through the structured, readable traces
    for traj_uid, reconstructed_data in reconstructed_traces.items():
        for step_data in reconstructed_data["trace"]:
            batch_index = step_data["batch_index"]
            action_str = step_data["action"]
            obs_str = step_data["observation"]

            current_step_aps = set()

            # 1. Action APs (from clean action string)
            if action_str == "ACTION_NOT_FOUND":
                action_ap = "nothing"
            else:
                action_ap = re.sub(r"_\d+", "", action_str.strip().replace(" ", "_"))
            current_step_aps.add(action_ap)

            # 2. Observation APs (from clean observation string)
            if obs_str != "OBS_NOT_FOUND":
                # --- Pre-processing / Cleaning ---
                # Remove TextWorld welcome banner
                clean_obs = re.sub(r"-= Welcome to TextWorld, ALFRED! =\s*", "", obs_str)
                # Remove leading/trailing whitespace and punctuation
                clean_obs = clean_obs.strip().strip(".\n")
                
                doc = nlp(clean_obs)
                for token in doc:
                    if token.pos_ == "NOUN" and token.is_alpha and not token.is_stop and len(token.lemma_) > 1:
                        obs_ap = f"obs_{{token.lemma_.lower()}}"
                        current_step_aps.add(obs_ap)

            # Store the result at the correct original batch index
            step_aps[batch_index] = current_step_aps

    # Ensure all steps have an entry, even if empty
    for i in range(len(step_aps)):
        if step_aps[i] is None:
            step_aps[i] = set()

    batch.non_tensor_batch["step_aps"] = step_aps
    return batch
