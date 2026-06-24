#!/usr/bin/env bash
# Hydrate compiled artifacts from the vllm Docker image into the patched
# source tree at patch/vllm/vllm/, so we can bind-mount the whole package
# over /usr/local/lib/python3.12/dist-packages/vllm without losing the .so
# extensions, _version.py, vllm_flash_attn, etc.
#
# Idempotent: skips the copy if patch/vllm/vllm/_C.so is already present.
# Re-run by passing FORCE=1.
set -euo pipefail

IMAGE="${VLLM_IMAGE:-vllm/vllm-openai:latest}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VLLM_SRC="${VLLM_SRC:-${SCRIPT_DIR}/patch/vllm/vllm}"

if [[ ! -d "${VLLM_SRC}" ]]; then
  echo "error: VLLM_SRC=${VLLM_SRC} does not exist" >&2
  exit 1
fi

SENTINEL="${VLLM_SRC}/_C.abi3.so"
# _C is shipped as either _C.so or _C.abi3.so depending on the build; check both.
if [[ "${FORCE:-0}" != "1" ]] && (compgen -G "${VLLM_SRC}/_C*.so" >/dev/null); then
  echo "vllm runtime artifacts already present in ${VLLM_SRC} (skip; FORCE=1 to re-copy)"
  exit 0
fi

echo "Copying compiled vllm artifacts from ${IMAGE} -> ${VLLM_SRC} ..."
docker run --rm --entrypoint bash "${IMAGE}" -c '
  set -euo pipefail
  cd /usr/local/lib/python3.12/dist-packages/vllm
  # Compiled extensions, version stub, and the flash-attn vendored package
  # are the bits we lose by bind-mounting the whole vllm dir.
  paths=()
  while IFS= read -r f; do paths+=("$f"); done < <(find . -name "*.so")
  [[ -f _version.py ]] && paths+=("_version.py")
  [[ -d vllm_flash_attn ]] && paths+=("vllm_flash_attn")
  tar cf - "${paths[@]}"
' | tar xvf - -C "${VLLM_SRC}"

echo "Done."
