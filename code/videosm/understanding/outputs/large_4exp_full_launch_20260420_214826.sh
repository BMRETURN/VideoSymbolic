#!/usr/bin/env bash
set -euo pipefail

echo "[launcher] run_root=/home/storage/wenbinxing/VideoSymbolic/code/videosm/understanding/outputs/videosm_understanding_large_4exp_20260420_214826"
echo "[launcher] log=/home/storage/wenbinxing/VideoSymbolic/code/videosm/understanding/outputs/large_4exp_full_launch_20260420_214826.log"
echo "[launcher] start=[0m"); date '+%F %T'

"/home/wenbinxing/anaconda3/bin/conda" run -n vsm python "/home/storage/wenbinxing/VideoSymbolic/code/videosm/understanding/run_video_understanding.py" --config "/home/storage/wenbinxing/VideoSymbolic/code/videosm/understanding/configs/large_4exp_qwen25_qwen3_controlled.yaml" --stage prepare --run_root "/home/storage/wenbinxing/VideoSymbolic/code/videosm/understanding/outputs/videosm_understanding_large_4exp_20260420_214826"
"/home/wenbinxing/anaconda3/bin/conda" run -n vsm python "/home/storage/wenbinxing/VideoSymbolic/code/videosm/understanding/run_video_understanding.py" --config "/home/storage/wenbinxing/VideoSymbolic/code/videosm/understanding/configs/large_4exp_qwen25_qwen3_controlled.yaml" --stage model --model_key qwen2_5_vl --run_root "/home/storage/wenbinxing/VideoSymbolic/code/videosm/understanding/outputs/videosm_understanding_large_4exp_20260420_214826"
"/home/wenbinxing/anaconda3/bin/conda" run -n vsm python "/home/storage/wenbinxing/VideoSymbolic/code/videosm/understanding/run_video_understanding.py" --config "/home/storage/wenbinxing/VideoSymbolic/code/videosm/understanding/configs/large_4exp_qwen25_qwen3_controlled.yaml" --stage model --model_key qwen3_vl --run_root "/home/storage/wenbinxing/VideoSymbolic/code/videosm/understanding/outputs/videosm_understanding_large_4exp_20260420_214826"
"/home/wenbinxing/anaconda3/bin/conda" run -n vsm python "/home/storage/wenbinxing/VideoSymbolic/code/videosm/understanding/run_video_understanding.py" --config "/home/storage/wenbinxing/VideoSymbolic/code/videosm/understanding/configs/large_4exp_qwen25_qwen3_controlled.yaml" --stage finalize --run_root "/home/storage/wenbinxing/VideoSymbolic/code/videosm/understanding/outputs/videosm_understanding_large_4exp_20260420_214826"

echo "[launcher] end=[0m"); date '+%F %T'
