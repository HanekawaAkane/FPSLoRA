import os
import contextlib
import re
from typing import List
from tqdm import tqdm
import fire
import torch
import datasets
from transformers import GenerationConfig
import json
import csv
from peft import set_peft_model_state_dict
import numpy as np
import random

model_type = 'qwen'  # 设置为qwen类型
datasets.utils.logging.set_verbosity_error()
device_map = "auto"
max_new_token: int = 512  # GSM8K需要更长的生成长度
verbose: bool = False

# 设置随机数种子
def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True

setup_seed(1)

# GSM8K答案提取函数
def extract_answer_gsm8k(completion: str):
    """从GSM8K模型的输出中提取最终答案"""
    # 尝试匹配 #### 格式的答案
    match = re.search(r"#### (\-?[0-9\.\,]+)", completion)
    if match:
        try:
            return float(match.group(1).replace(",", ""))
        except:
            pass
    
    # 如果没有找到####格式，尝试提取最后一个数字
    numbers = re.findall(r"-?\d+\.?\d*", completion)
    if numbers:
        try:
            return float(numbers[-1])
        except:
            pass
    
    return None

def gsm8k_evaluation(model, tokenizer, prompter, dev_data_path):
    """针对GSM8K数据集的评估函数"""
    correct_count = 0
    total_count = 0
    
    with open(dev_data_path, 'r', encoding='utf-8') as f:
        test_set = json.load(f)
    
    # 为Qwen模型设置生成配置
    sampling = GenerationConfig(
        do_sample=False,
        max_new_tokens=512,
        pad_token_id=tokenizer.eos_token_id,
    )

    # 获取模型设备
    try:
        model_device = next(model.parameters()).device
    except Exception:
        model_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    amp_ctx = torch.autocast("cuda") if model_device.type == "cuda" else contextlib.nullcontext()

    for data_point in tqdm(test_set):
        total_count += 1
        
        # 获取问题和答案
        question = data_point["question"]
        ground_truth_answer = data_point["answer_only"]  # 使用answer_only字段作为正确答案
        
        # 生成提示 - 使用GSM8K特定的提示格式
        test_prompt = f"Question: {question}\nLet's think step by step:\n"

        with amp_ctx:
            inputs = tokenizer(test_prompt, return_tensors="pt")
            input_ids = inputs["input_ids"].to(model_device)
            attention_mask = inputs["attention_mask"].to(model_device)
            
            with torch.no_grad():
                generation_output = model.generate(
                    input_ids=input_ids,
                    generation_config=sampling,
                    attention_mask=attention_mask,
                    return_dict_in_generate=True,
                    output_scores=True,
                    max_new_tokens=512,
                    pad_token_id=tokenizer.eos_token_id,
                    do_sample=False,
                    num_beams=1,
                )
            
            generation_output_decoded = tokenizer.decode(generation_output.sequences[0])
            # 提取生成的部分（去掉输入部分）
            ans = generation_output_decoded[len(test_prompt):].strip()
            
            if verbose:
                print('-------------------')
                print(f"问题: {question}")
                print(f"正确答案: {ground_truth_answer}")
                print(f"模型回答: {ans}")
            
            # 提取模型答案
            predicted_answer = extract_answer_gsm8k(ans)
            
            # 检查答案是否正确
            if predicted_answer is not None:
                try:
                    ground_truth = float(ground_truth_answer)
                    if abs(predicted_answer - ground_truth) < 1e-6:  # 允许小的浮点误差
                        correct_count += 1
                except:
                    pass

    accuracy = correct_count / total_count if total_count > 0 else 0
    print(f'GSM8K 准确率: {accuracy:.4f} ({correct_count}/{total_count})')
    
    # 保存结果
    result = {
        "dataset": "GSM8K",
        "accuracy": accuracy,
        "correct_count": correct_count,
        "total_count": total_count
    }
    
    output_file = os.path.join(os.path.dirname(dev_data_path), 'gsm8k_evaluation_result.json')
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(result, f, indent=4, ensure_ascii=False)
    
    return accuracy

def evaluate_model(model, tokenizer, prompter, dev_data_path):
    """GSM8K评估接口"""
    return gsm8k_evaluation(model, tokenizer, prompter, dev_data_path)

if __name__ == "__main__":
    fire.Fire(gsm8k_evaluation)
