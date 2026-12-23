#!/usr/bin/env bash
set -eo pipefail

DRY_RUN=false
TARGET_DIR=""

for arg in "$@"; do
  case "$arg" in
    --dry-run|-n)
      DRY_RUN=true
      ;;
    *)
      if [[ -z "$TARGET_DIR" ]]; then
        TARGET_DIR="$arg"
      else
        echo "Error: unexpected argument: $arg" >&2
        exit 1
      fi
      ;;
  esac
done

if [[ -z "$TARGET_DIR" ]]; then
  read -r -p "Enter target folder path: " TARGET_DIR
fi

# Strip accidental surrounding quotes and expand leading '~'
TARGET_DIR="${TARGET_DIR%\"}"
TARGET_DIR="${TARGET_DIR#\"}"
TARGET_DIR="${TARGET_DIR%\'}"
TARGET_DIR="${TARGET_DIR#\'}"
if [[ "$TARGET_DIR" == "~" ]]; then
  TARGET_DIR="$HOME"
elif [[ "$TARGET_DIR" == "~/"* ]]; then
  TARGET_DIR="$HOME/${TARGET_DIR#\~/}"
fi

if [[ ! -d "$TARGET_DIR" ]]; then
  echo "Error: folder not found: $TARGET_DIR" >&2
  exit 1
fi

# Find license files recursively, skipping .git directories
FILES=()
while IFS= read -r -d '' file; do
  FILES+=("$file")
done < <(
  find "$TARGET_DIR" \
    -name ".git" -type d -prune -o \
    -type f \( \
      -iname "license" -o \
      -iname "license.*" -o \
      -iname "license-*" -o \
      -iname "licence" -o \
      -iname "licence.*" -o \
      -iname "licence-*" \
    \) -print0
)

if [[ ${#FILES[@]} -eq 0 ]]; then
  echo "No license files found in: $TARGET_DIR"
  exit 0
fi

echo "Found ${#FILES[@]} license file(s):"
printf '  %s\n' "${FILES[@]}"
echo

if [[ "$DRY_RUN" == true ]]; then
  echo "Dry run complete. No files were deleted."
  exit 0
fi

read -r -p "Delete these ${#FILES[@]} file(s)? [y/N]: " CONFIRM
case "$CONFIRM" in
  [yY]|[yY][eE][sS])
    for file in "${FILES[@]}"; do
      rm -f -- "$file"
    done
    echo "Deleted ${#FILES[@]} file(s)."
    ;;
  *)
    echo "Canceled. No files were deleted."
    ;;
esac