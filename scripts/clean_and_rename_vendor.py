#!/usr/bin/env python3
"""Remove duplicate short-named vendor/ folders and rename the remaining 22 to repo_id."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path

# 20 pairs where owner__repo already exists alongside a short-named copy
DUPLICATES: dict[str, str] = {
    # 9 archive_only
    "heretic": "p-e-w__heretic",
    "heretic-community": "vinay-umrethe__heretic",
    "obliteratus": "elder-plinius__obliteratus",
    "abliterix": "wuwangzhang1216__abliterix",
    "erisforge": "tsadoq__erisforge",
    "llm-abliteration": "jim-plus__llm-abliteration",
    "abliterator": "failspy__abliterator",
    "refusal-direction": "andyrdt__refusal_direction",
    "blasphemer": "sunkencity999__blasphemer",
    # 11 already installed
    "repeng": "vgel__repeng",
    "representation-engineering": "andyzoujm__representation-engineering",
    "pyvene": "stanfordnlp__pyvene",
    "trl": "huggingface__trl",
    "peft": "huggingface__peft",
    "axolotl": "axolotl-ai-cloud__axolotl",
    "llama-factory": "hiyouga__llamafactory",
    "openrlhf": "openrlhf__openrlhf",
    "verl": "verl-project__verl",
    "mergekit": "arcee-ai__mergekit",
    "fusion-bench": "tanganke__fusion_bench",
}

# 22 repos currently stored only under short names
RENAMES: dict[str, str] = {
    "transformer-lens": "transformerlensorg__transformerlens",
    "easyedit": "zjunlp__easyedit",
    "unsloth": "unslothai__unsloth",
    "model-stock": "naver-ai__model-stock",
    "task-vectors": "mlfoundations__task_vectors",
    "ties-merging": "prateeky2806__ties-merging",
    "merge-lm": "yule-buaa__mergelm",
    "optuna": "optuna__optuna",
    "ray": "ray-project__ray",
    "distilabel": "argilla-io__distilabel",
    "lm-evaluation-harness": "eleutherai__lm-evaluation-harness",
    "evalplus": "evalplus__evalplus",
    "livecodebench": "livecodebench__livecodebench",
    "inspect-ai": "ukgovernmentbeis__inspect_ai",
    "mlflow": "mlflow__mlflow",
    "vllm": "vllm-project__vllm",
    "pytorch": "pytorch__pytorch",
    "safetensors": "safetensors__safetensors",
    "accelerate": "huggingface__accelerate",
    "deepspeed": "deepspeedai__deepspeed",
    "bitsandbytes": "bitsandbytes-foundation__bitsandbytes",
    "flash-attention": "dao-ailab__flash-attention",
}

IGNORED_DIRS = {".git", "__pycache__"}


def list_rel_files(base: Path) -> set[str]:
    rels: set[str] = set()
    for dirpath, dirnames, filenames in os.walk(base):
        dirnames[:] = [d for d in dirnames if d not in IGNORED_DIRS]
        rel_dir = Path(dirpath).relative_to(base)
        for name in filenames:
            p = rel_dir / name
            rels.add(p.as_posix())
    return rels


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--apply", action="store_true", help="execute deletions and renames")
    parser.add_argument(
        "--force-delete",
        action="store_true",
        help="delete duplicate short-named folders even if they contain unique files",
    )
    args = parser.parse_args()

    root = args.root.resolve()
    vendor = root / "vendor"
    catalog_path = root / "manifests/repositories/catalog.json"

    catalog = json.loads(catalog_path.read_text(encoding="utf-8"))
    catalog_ids = {r["repo_id"] for r in catalog["repositories"]}
    all_targets = set(DUPLICATES.values()) | set(RENAMES.values())
    unknown = sorted(all_targets - catalog_ids)
    if unknown:
        print(f"ERROR: target(s) missing from catalog.json: {unknown}", file=sys.stderr)
        return 1

    print(f"Mode: {'APPLY' if args.apply else 'DRY-RUN'}\n")
    deleted = renamed = skipped = blocked = 0

    print("=== DUPLICATES (remove short copy when owner__repo exists) ===")
    for short, repo_id in DUPLICATES.items():
        src = vendor / short
        dst = vendor / repo_id
        if src.is_symlink() or dst.is_symlink():
            print(f"  SKIP(symlink)   {short} -> {repo_id}")
            skipped += 1
            continue
        if not src.exists():
            print(f"  OK(absent)      {short}")
            skipped += 1
            continue
        if not dst.is_dir():
            print(f"  BLOCKED(no dst) {short} -> {repo_id} missing")
            blocked += 1
            continue

        unique_short = sorted(list_rel_files(src) - list_rel_files(dst))
        if unique_short and not args.force_delete:
            sample = ", ".join(unique_short[:3])
            print(f"  BLOCKED(diff)   {short} has {len(unique_short)} unique file(s): {sample}")
            blocked += 1
            continue

        tag = f" ({len(unique_short)} unique)" if unique_short else ""
        if args.apply:
            shutil.rmtree(src)
            print(f"  DELETED         {short}{tag}  [kept {repo_id}]")
        else:
            print(f"  WOULD DELETE    {short}{tag}  [keep {repo_id}]")
        deleted += 1

    print("\n=== RENAMES (short -> owner__repo) ===")
    for short, repo_id in RENAMES.items():
        src = vendor / short
        dst = vendor / repo_id
        if src.is_symlink() or dst.is_symlink():
            print(f"  SKIP(symlink)   {short} -> {repo_id}")
            skipped += 1
            continue
        if not src.exists() and dst.is_dir():
            print(f"  OK(renamed)     {repo_id}")
            skipped += 1
            continue
        if not src.is_dir():
            print(f"  BLOCKED(no src) {short}")
            blocked += 1
            continue
        if dst.exists():
            print(f"  BLOCKED(exists) {dst.name} already exists")
            blocked += 1
            continue

        if args.apply:
            src.rename(dst)
            print(f"  RENAMED         {short} -> {repo_id}")
        else:
            print(f"  WOULD RENAME    {short} -> {repo_id}")
        renamed += 1

    known = set(DUPLICATES) | set(DUPLICATES.values()) | set(RENAMES) | set(RENAMES.values())
    extra_dirs = sorted(p.name for p in vendor.iterdir() if p.is_dir() and p.name not in known)
    if extra_dirs:
        print(f"\nUntouched extra dir(s): {extra_dirs}")

    print(f"\nSUMMARY deleted={deleted} renamed={renamed} skipped={skipped} blocked={blocked}")
    return 2 if blocked else 0


if __name__ == "__main__":
    raise SystemExit(main())
