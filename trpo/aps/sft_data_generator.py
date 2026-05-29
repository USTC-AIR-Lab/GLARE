import json
import time
import re
import concurrent.futures
from tqdm import tqdm
from typing import List, Dict

# 尝试导入你的采样工具
try:
    from .trace_utils import sample_and_extract_sft_pair
except ImportError:
    # Mock 数据：如果没有环境，用这个测试脚本逻辑
    import random
    def sample_and_extract_sft_pair():
        obs_templates = [
            "The microwave 1 is open. In it, you see nothing.",
            "You see a bread 1, a burger 1, and a tomato 1 on the diningtable 1.",
            "You see a cabinet 1. It is closed."
        ]
        act_templates = [
            "move bread 1 to microwave 1",
            "open cabinet 1",
            "take burger 1 from diningtable 1"
        ]
        return random.choice(obs_templates), random.choice(act_templates)

# ================= 配置区 =================
target_total_samples = 1000  # 我们想要多少条训练数据
batch_size = 10              # 每次给 LLM 喂多少条数据 (Batch Packing)
max_workers = 5              # 并发线程数
output_file = "sft_train_data.jsonl"

# 定义 System Prompt (包含 Few-Shot)
# 这里的核心是让 LLM 输出严格的 JSON 列表
SYSTEM_PROMPT = """### Output Format Rules:
1. Return a JSON list of strings.
2. Use **snake_case** only. No parentheses `()`, no spaces.
3. Replace spaces in object IDs with underscores (e.g., "bread 1" -> "bread_1").
4. Structure: `predicate_subject` or `predicate_subject_object`.

### Predicate Schema:
- **Existence**: `visible_{item}`
- **States**: `open_{item}`, `closed_{item}`, `toggled_on_{item}`, `empty_{item}`
- **Relations**: `on_{item}_{location}`, `inside_{item}_{container}`
- **Actions**: `move_to_{item}_{location}`, `take_from_{item}_{location}`, `go_to_{location}`

### Examples:
Input: "The microwave 1 is open. You see nothing inside."
Output: ["open_microwave_1", "empty_microwave_1"]

Input: "Put the bread 1 on the diningtable 1."
Output: ["move_to_bread_1_diningtable_1"]SSS
"""


# ================= LLM 调用封装 =================
def call_llm_api(text_batch: List[str]) -> List[List[str]]:
    """
    这里替换为你真实的 LLM 调用代码 (OpenAI / DeepSeek / vLLM)
    要求模型必须返回 JSON 格式。
    """
    # 构造 Prompt
    user_content = json.dumps(text_batch, ensure_ascii=False)
    
    # --- 伪代码示例 (你需要替换为 requests 或 openai 库) ---
    # response = client.chat.completions.create(
    #     model="deepseek-chat", # or gpt-4o
    #     messages=[
    #         {"role": "system", "content": SYSTEM_PROMPT},
    #         {"role": "user", "content": f"Input Batch:\n{user_content}\nOutput Batch:"}
    #     ],
    #     response_format={"type": "json_object"} # 强制 JSON
    # )
    # return json.loads(response.choices[0].message.content)
    # ----------------------------------------------------

    # --- 为了演示脚本运行，我写一个 Mock 返回逻辑 (实际运行时请删除) ---
    time.sleep(1) # 模拟网络延迟
    mock_results = []
    for text in text_batch:
        text_lower = text.lower()
        res = []
        # 简单的 Mock 逻辑，模拟 LLM 的智能
        if "open" in text_lower and "microwave" in text_lower:
            res.append("open(microwave)")
        if "nothing" in text_lower:
            res.append("empty(microwave)")
        if "move" in text_lower:
            # 提取 move x to y 的粗糙模拟
            res.append("move_to(item, location)") 
        if "you see" in text_lower:
            res.append("visible(item)")
            res.append("on(item, location)")
        mock_results.append(res)
    return mock_results
    # ----------------------------------------------------------------

# ================= 核心处理逻辑 =================

def process_batch(batch_inputs: List[str]):
    """处理单个 Batch 的线程函数"""
    try:
        # 调用 LLM
        batch_outputs = call_llm_api(batch_inputs)
        
        # 简单校验：输入输出长度必须一致
        if len(batch_outputs) != len(batch_inputs):
            print(f"Error: Mismatched length. In: {len(batch_inputs)}, Out: {len(batch_outputs)}")
            return []
            
        # 组合成训练数据对
        valid_pairs = []
        for inp, out in zip(batch_inputs, batch_outputs):
            # 转换为字符串形式的列表，方便后续微调读取
            # Input: "The microwave is open"
            # Output: "['open(microwave)']"
            valid_pairs.append({
                "instruction": "Extract Atomic Propositions (APs) from the text.",
                "input": inp,
                "output": str(out) # 将列表转为字符串保存
            })
        return valid_pairs
        
    except Exception as e:
        print(f"Batch processing failed: {e}")
        return []

def main():
    print(f"🚀 Starting Data Synthesis. Target: {target_total_samples} samples.")
    print(f"📦 Batch Size: {batch_size}, Threads: {max_workers}")
    
    # 1. 采集原始数据
    raw_texts = []
    print("Collecting raw samples from environment...")
    # 为了防止重复，我们可以用 set 过滤，或者采集多一点
    collected_hashes = set()
    
    pbar = tqdm(total=target_total_samples)
    while len(raw_texts) < target_total_samples:
        obs, act = sample_and_extract_sft_pair()
        
        # 将 Obs 和 Act 视为独立的文本处理
        # 这样效率最高，因为 Parser 不关心它是 Obs 还是 Act
        for text in [obs, act]:
            if text and text not in collected_hashes:
                raw_texts.append(text)
                collected_hashes.add(text)
                pbar.update(1)
                if len(raw_texts) >= target_total_samples:
                    break
    pbar.close()
    
    print(f"Collected {len(raw_texts)} unique texts. Starting LLM labeling...")

    # 2. 分块 (Batching)
    batches = [raw_texts[i : i + batch_size] for i in range(0, len(raw_texts), batch_size)]
    
    final_dataset = []
    
    # 3. 并发处理
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
        # 提交所有任务
        futures = [executor.submit(process_batch, batch) for batch in batches]
        
        # 获取结果
        for future in tqdm(concurrent.futures.as_completed(futures), total=len(batches), desc="LLM Processing"):
            result = future.result()
            final_dataset.extend(result)

    # 4. 保存文件
    print(f"💾 Saving {len(final_dataset)} samples to {output_file}...")
    with open(output_file, 'w', encoding='utf-8') as f:
        for item in final_dataset:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
            
    print("✅ Done! Data ready for fine-tuning.")

if __name__ == "__main__":
    main()
    # print(f"System Prompt:\n{SYSTEM_PROMPT}")
