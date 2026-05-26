import json

input_path = "/mnt/workspace/09024106/results/test_imdb_results.jsonl"
total = 0
correct = 0

print("正在进行最终清洗与评测...")

with open(input_path, "r", encoding="utf-8") as f:
    for line in f:
        if not line.strip(): continue
        entry = json.loads(line)
        
        # 字段名已校准为 'gt'
        gt = int(entry["gt"])
        resp = entry["response"]
        
        # 清洗逻辑：从响应中提取第一个出现的正面/负面关键词
        pred = -1
        if "正面" in resp:
            pred = 1
        elif "负面" in resp:
            pred = 0
        
        # 只有解析出有效预测才统计
        if pred != -1:
            total += 1
            if pred == gt:
                correct += 1

if total > 0:
    acc = (correct / total) * 100
    print("==========================")
    print(f"样本总数: {total}")
    print(f"预测正确: {correct}")
    print(f"最终准确率: {acc:.2f}%")
    print("==========================")
else:
    print("错误：未解析到有效标签，请检查 response 内容格式。")
