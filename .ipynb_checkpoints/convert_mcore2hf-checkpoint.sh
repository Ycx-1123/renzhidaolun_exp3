export PYTHONPATH=/mnt/workspace/09024106/downloads/Megatron-LM:/mnt/workspace/09024106/downloads/MindSpeed:/mnt/workspace/09024106/downloads/MindSpeed-LLM:$PYTHONPATH
cd /mnt/workspace/09024106/downloads/MindSpeed-LLM

python convert_ckpt.py \
    --model-type GPT \
    --load-model-type mg \
    --save-model-type hf \
    --load-dir /mnt/workspace/09024106/sft_output \
    --save-dir /mnt/workspace/09024106/downloads/openPangu-1B \
    --target-tensor-parallel-size 1 \
    --target-pipeline-parallel-size 1 \
    --add-qkv-bias \
    --use-mcore-models

mkdir -p /mnt/workspace/09024106/downloads/openPangu-1B/mg2hf
cp /mnt/workspace/09024106/downloads/openPangu-1B/tokenizer* /mnt/workspace/09024106/downloads/openPangu-1B/mg2hf/
cp /mnt/workspace/09024106/downloads/openPangu-1B/tokenization_*.py /mnt/workspace/09024106/downloads/openPangu-1B/mg2hf/
echo "权重已成功转回 HF 格式并放置在 mg2hf 目录下！"
