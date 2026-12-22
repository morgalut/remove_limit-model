#!/usr/bin/env bash

set -uo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
VENDOR="$ROOT/vendor"
mkdir -p "$VENDOR"

FAILED=()

clone_repo() {
    local name="$1"
    local url="$2"

    if [ -e "$VENDOR/$name" ]; then
        echo "SKIP: $name already exists"
        return
    fi

    echo "CLONING: $name"

    if ! GIT_LFS_SKIP_SMUDGE=1 git clone "$url" "$VENDOR/$name"; then
        FAILED+=("$name")
    fi
}

# Behavior research and model editing
clone_repo heretic https://github.com/p-e-w/heretic.git
clone_repo heretic-community https://github.com/Vinay-Umrethe/heretic.git
clone_repo obliteratus https://github.com/elder-plinius/OBLITERATUS.git
clone_repo abliterix https://github.com/wuwangzhang1216/abliterix.git
clone_repo erisforge https://github.com/Tsadoq/ErisForge.git
clone_repo llm-abliteration https://github.com/jim-plus/llm-abliteration.git
clone_repo abliterator https://github.com/FailSpy/abliterator.git
clone_repo refusal-direction https://github.com/andyrdt/refusal_direction.git
clone_repo blasphemer https://github.com/sunkencity999/blasphemer.git
clone_repo repeng https://github.com/vgel/repeng.git
clone_repo representation-engineering https://github.com/andyzoujm/representation-engineering.git
clone_repo pyvene https://github.com/stanfordnlp/pyvene.git
clone_repo transformer-lens https://github.com/TransformerLensOrg/TransformerLens.git
clone_repo easyedit https://github.com/zjunlp/EasyEdit.git

# Training and reinforcement learning
clone_repo unsloth https://github.com/unslothai/unsloth.git
clone_repo trl https://github.com/huggingface/trl.git
clone_repo peft https://github.com/huggingface/peft.git
clone_repo axolotl https://github.com/axolotl-ai-cloud/axolotl.git
clone_repo llama-factory https://github.com/hiyouga/LlamaFactory.git
clone_repo openrlhf https://github.com/OpenRLHF/OpenRLHF.git
clone_repo verl https://github.com/verl-project/verl.git

# Model merging
clone_repo mergekit https://github.com/arcee-ai/mergekit.git
clone_repo fusion-bench https://github.com/tanganke/fusion_bench.git
clone_repo model-stock https://github.com/naver-ai/model-stock.git
clone_repo task-vectors https://github.com/mlfoundations/task_vectors.git
clone_repo ties-merging https://github.com/prateeky2806/ties-merging.git
clone_repo merge-lm https://github.com/yule-BUAA/MergeLM.git

# Experiment orchestration and distillation
clone_repo optuna https://github.com/optuna/optuna.git
clone_repo ray https://github.com/ray-project/ray.git
clone_repo distilabel https://github.com/argilla-io/distilabel.git

# Evaluation
clone_repo lm-evaluation-harness https://github.com/EleutherAI/lm-evaluation-harness.git
clone_repo evalplus https://github.com/evalplus/evalplus.git
clone_repo livecodebench https://github.com/LiveCodeBench/LiveCodeBench.git
clone_repo inspect-ai https://github.com/UKGovernmentBEIS/inspect_ai.git
clone_repo mlflow https://github.com/mlflow/mlflow.git

# Runtime and memory management
clone_repo vllm https://github.com/vllm-project/vllm.git
clone_repo pytorch https://github.com/pytorch/pytorch.git
clone_repo safetensors https://github.com/safetensors/safetensors.git
clone_repo accelerate https://github.com/huggingface/accelerate.git
clone_repo deepspeed https://github.com/deepspeedai/DeepSpeed.git
clone_repo bitsandbytes https://github.com/bitsandbytes-foundation/bitsandbytes.git
clone_repo flash-attention https://github.com/Dao-AILab/flash-attention.git

echo "================================"
echo "Vendor repositories downloaded"

if [ "\${#FAILED[@]}" -gt 0 ]; then
    printf 'FAILED: %s\n' "\${FAILED[@]}"
    exit 1
fi

echo "All repositories completed."
