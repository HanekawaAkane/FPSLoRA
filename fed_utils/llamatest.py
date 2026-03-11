import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

# 模型路径，如果你使用的是 Hugging Face 上的模型，可以直接写仓库名
model_path = "/media/h3c/users/yanji/federal-LLM/tinyllama"

# 加载分词器
tokenizer = AutoTokenizer.from_pretrained(model_path)

# 加载模型
model = AutoModelForCausalLM.from_pretrained(
    model_path,
    torch_dtype=torch.float16,  # 使用 float16 类型以减少内存使用
    device_map="auto"  # 自动将模型分配到可用的设备上
)

# 示例输入文本
input_text = "How are you."

# 对输入文本进行分词，开启填充和截断
input_ids = tokenizer(input_text, return_tensors="pt", truncation=True).input_ids.to(model.device)

# 生成输出
output = model.generate(input_ids, max_new_tokens=50, do_sample=True, temperature=0.7)

# 将输出的 ID 转换为文本
output_text = tokenizer.decode(output[0], skip_special_tokens=True)
print("输入文本:", input_text)
print("生成的文本:", output_text)
    