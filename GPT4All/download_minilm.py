#!/usr/bin/env python3
import os
from huggingface_hub import snapshot_download

# Where to store the model locally
local_dir = "./models/all-MiniLM-L6-v2"

print("📥 Downloading sentence-transformers/all-MiniLM-L6-v2 ...")
snapshot_download(
    repo_id="sentence-transformers/all-MiniLM-L6-v2",
    local_dir=local_dir,
    local_dir_use_symlinks=False  # ensure full copy, not symlinks
)

print(f"✅ Model saved to {os.path.abspath(local_dir)}")
print("You can now load it in your code with:")
print(f'  model_name="{local_dir}"')