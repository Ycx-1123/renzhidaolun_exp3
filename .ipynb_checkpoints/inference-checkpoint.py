import os, torch, json
import pandas as pd
from transformers import AutoModelForCausalLM, AutoTokenizer

model_path = "/mnt/workspace/09024106/downloads/openPangu-1B"
print("正在加载原生基座模型...")

tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=False, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(
    model_path,
    trust_remote_code=True,
    torch_dtype=torch.bfloat16,
    device_map="npu" if hasattr(torch, 'npu') else "cpu"
)
model.eval()

data_path = '/mnt/workspace/09024106/downloads/test-00000-of-00001.parquet'
df = pd.read_parquet(data_path).head(500)
output_file = '/mnt/workspace/09024106/results/fast_test_results.jsonl'
os.makedirs(os.path.dirname(output_file), exist_ok=True)

print("开始极速验证...")
with open(output_file, 'w', encoding='utf-8') as fout:
    for index, row in df.iterrows():
        # 极简提示词
        prompt = f"文本：{text}\n情感："
        inputs = tokenizer([prompt], return_tensors="pt").to(model.device)
        
        with torch.no_grad():
            # 删掉 eos_token_id，避免校验报错，max_new_tokens=2 足够让它只输出“正面”或“负面”
            outputs = model.generate(**inputs, max_new_tokens=2, do_sample=False)
            
        response = tokenizer.decode(outputs[0][inputs.input_ids.shape[1]:], skip_special_tokens=True).strip()
        fout.write(json.dumps({"prompt": text, "label": int(row["label"]), "response": response}, ensure_ascii=False) + '\n')
        
        if (index + 1) % 50 == 0: print(f"已处理 {index + 1} / 500 条...")

print(f"跑完了！结果保存在 {output_file}")
