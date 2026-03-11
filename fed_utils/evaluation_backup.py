import os
import contextlib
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

model_type = 'llama'
datasets.utils.logging.set_verbosity_error()
device_map = "auto"
max_new_token: int = 32
verbose: bool = False

# 设置随机数种子
def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True

setup_seed(1)

def global_evaluation(model, tokenizer, prompter, dev_data_path):
    data_class =  ['abstract_algebra', 'anatomy', 'astronomy', 'business_ethics', 'clinical_knowledge', 'college_biology', 'college_chemistry', 'college_computer_science', 'college_mathematics', 'college_medicine', 'college_physics', 'computer_security', 'conceptual_physics', 'econometrics', 'electrical_engineering', 'elementary_mathematics', 'formal_logic', 'global_facts', 'high_school_biology', 'high_school_chemistry', 'high_school_computer_science', 'high_school_european_history', 'high_school_geography', 'high_school_government_and_politics', 'high_school_macroeconomics', 'high_school_mathematics', 'high_school_microeconomics', 'high_school_physics', 'high_school_psychology', 'high_school_statistics', 'high_school_us_history', 'high_school_world_history', 'human_aging', 'human_sexuality', 'international_law', 'jurisprudence', 'logical_fallacies', 'machine_learning', 'management', 'marketing', 'medical_genetics', 'miscellaneous', 'moral_disputes', 'moral_scenarios', 'nutrition', 'philosophy', 'prehistory', 'professional_accounting', 'professional_law', 'professional_medicine', 'professional_psychology', 'public_relations', 'security_studies', 'sociology', 'us_foreign_policy', 'virology', 'world_religions']
    right_count_dict = dict.fromkeys(data_class, 0)
    total_count_dict = dict.fromkeys(data_class, 0)
    acc_count_dict = dict.fromkeys(data_class, 0)
    with open(dev_data_path, 'r') as f:
        test_set = json.load(f)
    count = 0

    if model_type == 'llama':
        sampling = GenerationConfig(
            do_sample=False,  # Use greedy decoding to avoid beam search issues
            max_new_tokens=max_new_token,
            pad_token_id=tokenizer.eos_token_id,
        )

    if model_type == 'gpt2':
        sampling = GenerationConfig(
            bos_token_id = 50256,
            eos_token_id = 50256,
            _from_model_config = True,
        )

    # Infer device of the model (robust for sharded models like Qwen)
    try:
        model_device = next(model.parameters()).device
    except Exception:
        model_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if hasattr(model, "transformer") and hasattr(model.transformer, "wte"):
        try:
            model_device = model.transformer.wte.weight.device
        except Exception:
            pass

    amp_ctx = torch.autocast("cuda") if model_device.type == "cuda" else contextlib.nullcontext()

    for data_point in tqdm(test_set):
        count += 1
        target = data_point["output"]
        class_test_set = data_point["class"]
        
        tgt_ans_idx = target.replace('The answer is: ','').split('. ')[0]
        tgt_ans = target.replace('The answer is: ','').split('. ')[1]

        test_prompt = prompter.generate_prompt(
            data_point["instruction"],
            data_point["input"],
            'The answer is: ',
        )

        with amp_ctx:
            inputs = tokenizer(test_prompt, return_tensors="pt")
            input = inputs["input_ids"].to(model_device)
            attention_mask = inputs["attention_mask"].to(model_device)
            with torch.no_grad():
                generation_output = model.generate(
                    input_ids=input,
                    generation_config=sampling,
                    attention_mask=attention_mask,
                    return_dict_in_generate=True,
                    output_scores=True,
                    max_new_tokens=max_new_token,
                    pad_token_id=tokenizer.eos_token_id,
                    do_sample=False,  # Ensure greedy decoding
                    num_beams=1,  # Disable beam search
                )
            generation_output_decoded = tokenizer.decode(generation_output.sequences[0])
            split = prompter.template["response_split"]
            ans = generation_output_decoded.split(split)[-1].strip()
            if verbose:
                print('-------------------')
                print(test_prompt)
                print(tgt_ans)
                print(tgt_ans_idx)
                print(ans)
            if tgt_ans_idx+'.' in ans or tgt_ans in ans:
                right_count_dict[class_test_set] += 1
            total_count_dict[class_test_set] += 1

    mean_acc = 0.

    for key in acc_count_dict.keys():
        if total_count_dict[key] > 0:
            tmp = right_count_dict[key] / total_count_dict[key]
        else:
            tmp = 0
        mean_acc += tmp
        acc_count_dict[key] = tmp
        print(f"{key} 类别的准确率: {tmp}")

    mean_acc /= len(acc_count_dict.keys())
    print('========== 整体准确率 ==========')
    print(mean_acc)

    result = {
        "class_accuracies": acc_count_dict,
        "overall_accuracy": mean_acc
    }

    # 保存结果到 JSON 文件
    output_file = os.path.join(os.path.dirname(dev_data_path), 'rerevaluation_result.json')
    with open(output_file, 'w') as f:
        json.dump(result, f, indent=4)

    return mean_acc