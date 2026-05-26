import pandas as pd
import json
import os

# 绝对路径，不会出错
df = pd.read_parquet('/mnt/workspace/09024106/downloads/train-00000-of-00001.parquet')
os.makedirs('data', exist_ok=True)

with open('data/train_imdb.jsonl', 'w', encoding='utf-8') as f:
    for _, row in df.iterrows():
        label = "正面" if row["label"] == 1 else "负面"
        sample = {
            "meta_prompt": [],
            "data": [
                {"role": "user", "content": f"请判断以下文本的情感类别:{row['text']}"},
                {"role": "assistant", "content": label}
            ]
        }
        f.write(json.dumps(sample, ensure_ascii=False) + '\n')
