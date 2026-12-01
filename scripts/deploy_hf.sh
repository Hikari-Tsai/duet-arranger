#!/usr/bin/env bash
# Upload the model and the static Space to Hugging Face (needs `hf auth login`).
#   bash scripts/deploy_hf.sh
set -euo pipefail
cd "$(dirname "$0")/.."
MODEL=aaatmy/duet-arranger
SPACE=aaatmy/duet-arranger
hf repo create "$MODEL" --repo-type model --exist-ok
hf upload "$MODEL" web/model/chorus.onnx chorus.onnx --repo-type model
hf upload "$MODEL" web/model/config.json config.json --repo-type model
hf upload "$MODEL" hf/model/README.md README.md --repo-type model
hf repo create "$SPACE" --repo-type space --space-sdk static --exist-ok
hf upload "$SPACE" web . --repo-type space
hf upload "$SPACE" hf/space/README.md README.md --repo-type space
