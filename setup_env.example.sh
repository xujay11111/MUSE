#!/usr/bin/env bash

# Copy this file to setup_env.local.sh and edit it for your machine.
# Never commit setup_env.local.sh or real API keys to git.

# External dataset & asset roots (Tier 2 / Tier 3)
export MUSE_DATA_ROOT="/path/to/datasets"
export MUSE_ASSET_ROOT="/path/to/assets"
export MUSE_METADATA_ROOT="./metadata"
export MUSE_OUTPUT_ROOT="./outputs"

export PTH_3DFUTURE_ASSETS="${MUSE_ASSET_ROOT}/3D-FUTURE-model"
export OBJATHOR_ASSETS_BASE_DIR="${MUSE_ASSET_ROOT}/objathor-assets"
export HOLODECK_DATASET_ROOT="${MUSE_ASSET_ROOT}/holodeck/2023_09_23"
export MUSE_HOLODECK_MATERIALS_DIR="${HOLODECK_DATASET_ROOT}/materials"

# OpenAI-compatible VLM/LLM endpoint (Tier 2 / Tier 3)
export OPENAI_API_PROVIDER="openai"
export OPENAI_BASE_URL="https://api.openai.com/v1"
export OPENAI_API_KEY="YOUR_API_KEY_HERE"
export OPENAI_MODEL="gpt-4o"

# Optional Blender executable for photorealistic rendering
export BLENDER_EXECUTABLE=""
