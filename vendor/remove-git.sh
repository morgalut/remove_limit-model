#!/usr/bin/env bash
set -euo pipefail

# Use the folder passed as an argument, or default to the current folder (.)
TARGET_DIR="${1:-.}"

# Verify the folder exists
if [[ ! -d "$TARGET_DIR" ]]; then
  echo "Error: Folder '$TARGET_DIR' does not exist." >&2
  exit 1
fi

echo "Searching for .git folders inside: $TARGET_DIR"

# Find all .git directories (works even if paths have spaces or are hidden)
git_dirs=()
while IFS= read -r -d '' dir; do
  git_dirs+=("$dir")
done < <(find "$TARGET_DIR" -type d -name ".git" -prune -print0)

# Exit if none found
if [[ ${#git_dirs[@]} -eq 0 ]]; then
  echo "No .git folders found."
  exit 0
fi

# Show everything that will be deleted
echo "Found ${#git_dirs[@]} .git folder(s):"
printf '  %s\n' "${git_dirs[@]}"
echo

# Confirm before deleting
read -r -p "Delete all of the above .git folders? (y/N): " confirm
if [[ ! "$confirm" =~ ^[Yy]$ ]]; then
  echo "Canceled. Nothing was deleted."
  exit 0
fi

# Remove each .git folder
for dir in "${git_dirs[@]}"; do
  rm -rf -- "$dir"
  echo "Deleted: $dir"
done

echo "Done."