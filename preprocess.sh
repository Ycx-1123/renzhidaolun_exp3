#!/bin/bash
export PYTHONPATH=/mnt/workspace/09024106/downloads/MindSpeed-LLM:$PYTHONPATH
cd /mnt/workspace/09024106/downloads/MindSpeed-LLM

python preprocess_data.py \
  --input /mnt/workspace/09024106/data \
  --tokenizer-name-or-path /mnt/workspace/09024106/downloads/openPangu-1B \
  --output-prefix /mnt/workspace/09024106/cache/sft \
  --workers 4 \
  --tokenizer-type PretrainedFromHF \
  --handler-name PanguInstructionHandler \
  --seq-length 8192 \
  --pack
