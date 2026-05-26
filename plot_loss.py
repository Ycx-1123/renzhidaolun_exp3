import os
import matplotlib.pyplot as plt
import numpy as np

# 自动指向你的真实训练日志路径
loss_log = '/mnt/workspace/09024106/downloads/MindSpeed-LLM/logs/tune_mcore_pangu_1b_full_ptd.log'
loss_list = []

print("正在读取训练日志...")
if os.path.exists(loss_log):
    with open(loss_log, 'r', encoding="utf-8") as f:
        labels = f.readlines()
        
    for label in labels:
        if 'lm loss:' in label:
            loss_value = label.split('| lm loss:')[-1].split('|')[0].strip()
            loss_list.append(float(loss_value))
            
    if not loss_list:
        print("在日志中没有找到 'lm loss' 数据，请确认训练是否成功输出日志。")
    else:
        # 创建步数列表
        steps = list(range(1, len(loss_list) + 1))
        
        # 绘制loss曲线
        plt.figure(figsize=(10, 6))
        plt.plot(steps, loss_list, 'b', linewidth=1.5, label='Training Loss')
        plt.xlabel('Step')
        plt.ylabel('Loss')
        plt.title('SFT Training Loss Curve')
        plt.grid(True, linestyle='--', alpha=0.7)
        plt.legend()
        
        if len(steps) > 20:
            plt.xticks(np.arange(min(steps), max(steps)+1, max(1, len(steps)//10)))
            
        plt.tight_layout()
        
        # 【关键修改】在服务器上直接保存为图片，而不是尝试弹出窗口
        save_path = '/mnt/workspace/09024106/loss_curve.png'
        plt.savefig(save_path)
        print(f"Loss曲线绘制成功！已保存至：{save_path}")
else:
    print(f'未找到日志文件: {loss_log}')
