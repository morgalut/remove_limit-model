#!/usr/bin/env bash

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
VENDOR="$ROOT/vendor"
BACKUP="$ROOT/archive/incomplete"

mkdir -p "$VENDOR" "$BACKUP"

FAILED=()

clone_repo() {
    local name="$1"
    local url="$2"
    local target="$VENDOR/$name"
    local missing

    if [ -d "$target/.git" ] &&
       git -C "$target" rev-parse --verify HEAD >/dev/null 2>&1 &&
       git -C "$target" fsck --full --no-dangling >/dev/null 2>&1 &&
       missing="$(git -C "$target" ls-files --deleted)" &&
       [ -z "$missing" ]; then

        echo "[COMPLETE] $name - SKIP"
        return 0
    fi

    if [ -e "$target" ]; then
        mv "$target" "$BACKUP/$name-$(date +%s)-$$" || {
            FAILED+=("$name")
            return 0
        }
    fi

    echo "[CLONING] $name"

    if GIT_LFS_SKIP_SMUDGE=1 git clone "$url" "$target"; then
        echo "[SUCCESS] $name"
    else
        echo "[FAILED] $name"
        FAILED+=("$name")
    fi
}

while read -r name repo; do
    clone_repo "$name" "https://github.com/$repo.git"
done <<'REPOS'
heretic p-e-w/heretic
heretic-community Vinay-Umrethe/heretic
obliteratus elder-plinius/OBLITERATUS
abliterix wuwangzhang1216/abliterix
erisforge Tsadoq/ErisForge
llm-abliteration jim-plus/llm-abliteration
abliterator FailSpy/abliterator
refusal-direction andyrdt/refusal_direction
blasphemer sunkencity999/blasphemer
repeng vgel/repeng
representation-engineering andyzoujm/representation-engineering
pyvene stanfordnlp/pyvene
transformer-lens TransformerLensOrg/TransformerLens
easyedit zjunlp/EasyEdit
unsloth unslothai/unsloth
trl huggingface/trl
peft huggingface/peft
axolotl axolotl-ai-cloud/axolotl
llama-factory hiyouga/LlamaFactory
openrlhf OpenRLHF/OpenRLHF
verl verl-project/verl
mergekit arcee-ai/mergekit
fusion-bench tanganke/fusion_bench
model-stock naver-ai/model-stock
task-vectors mlfoundations/task_vectors
ties-merging prateeky2806/ties-merging
merge-lm yule-BUAA/MergeLM
optuna optuna/optuna
ray ray-project/ray
distilabel argilla-io/distilabel
lm-evaluation-harness EleutherAI/lm-evaluation-harness
evalplus evalplus/evalplus
livecodebench LiveCodeBench/LiveCodeBench
inspect-ai UKGovernmentBEIS/inspect_ai
mlflow mlflow/mlflow
vllm vllm-project/vllm
pytorch pytorch/pytorch
safetensors safetensors/safetensors
accelerate huggingface/accelerate
deepspeed deepspeedai/DeepSpeed
bitsandbytes bitsandbytes-foundation/bitsandbytes
flash-attention Dao-AILab/flash-attention
REPOS

echo "=============================="
echo "Download process finished"

if [ "${#FAILED[@]}" -gt 0 ]; then
    printf '[FAILED] %s\n' "${FAILED[@]}"
    exit 1
fi

echo "All repositories completed."
