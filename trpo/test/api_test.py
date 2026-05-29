import asyncio
import sys
import os
import json
import re

# Add project root to sys.path to allow imports
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../../')))

from trpo.llm_client_factory import get_async_client
from trpo.aps.llm_extract_aps import MODEL_ALIAS
from trpo.prompt.alfworld import SYSTEM_AP_PROMPT,INPUT_AP_PROMPT
from trpo.trace_utils import sample_and_extract_sft_pair

async def run_streaming_api_test(model_alias: str = MODEL_ALIAS):
    """
    Runs a single LLM API call for AP extraction and prints the output in a streaming fashion.
    """
    print(f"--- Running Streaming API Test with Model: {model_alias} ---")
    
    # Initialize LLM Client
    client = get_async_client(model_alias)

    # --- Sample Input (dynamically extracted) ---
    observation, action, goal = sample_and_extract_sft_pair()
    if observation is None or action is None or goal is None:
        print("Failed to extract SFT pair. Exiting.")
        return

    content = INPUT_AP_PROMPT.format(
        obs=observation)

    print(f"\nSending request to LLM with System Prompt and User Content:\n")
    print(f"System Prompt:\n{SYSTEM_AP_PROMPT[:200]}...\n") # Print first 200 chars for brevity
    print(f"User Content:\n{content}\n")
    print("-" * 50)
    print("LLM Streaming Output:")
    print("-" * 50)

    try:
        # Use stream=True for streaming output
        stream = await client.chat.completions.create(
            messages=[{"role": "system", "content": SYSTEM_AP_PROMPT}, 
                      {"role": "user", "content": content}],
            response_format={"type": "json_object"}, # Expecting JSON object
            temperature=1.0, # Use low temperature for deterministic output
            stream=True
        )

        full_response_content = ""
        async for chunk in stream:
            if chunk.choices and chunk.choices[0].delta.content:
                part = chunk.choices[0].delta.content
                full_response_content += part
                sys.stdout.write(part) # Print part of the response
                sys.stdout.flush() # Flush to ensure immediate display
        
        print("\n" + "-" * 50)
        print("LLM Streaming Finished.")
        print("-" * 50)

        # Optional: Parse and validate the full JSON response
        # try:
        #     parsed_json = json.loads(full_response_content)
        #     print("\nParsed JSON:")
        #     print(json.dumps(parsed_json, indent=2, ensure_ascii=False))
        # except json.JSONDecodeError as e:
        #     print(f"\nError parsing final JSON response: {e}")
        #     print(f"Full response content: {full_response_content}")

    except Exception as e:
        print(f"\nAn error occurred during the API call: {e}")

if __name__ == "__main__":
    asyncio.run(run_streaming_api_test())
