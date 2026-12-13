"""Deploy the app to a Hugging Face Docker Space.

HF_TOKEN=hf_... [CIE_GROQ_API_KEY=gsk_...] python scripts/deploy_hf_space.py <user>/contract-intelligence-engine
"""

import os
import sys
from pathlib import Path

from huggingface_hub import HfApi

REPO = Path(__file__).resolve().parent.parent
GITHUB = "https://github.com/Irfanfaizal368/contract-intelligence-engine"
SPACE_README = f"""---
title: Contract Intelligence Engine
emoji: 📄
colorFrom: blue
colorTo: gray
sdk: docker
app_port: 7860
pinned: false
license: mit
short_description: Cited contract Q&A and risk reports, verified quotes
---

Live demo of [Contract Intelligence Engine]({GITHUB}). Ask a question about a sample contract or
generate a risk report and click a finding to inspect its source. Uploads and deletion are disabled.
Questions may be sent to Groq; do not enter confidential information. Run locally for uploads.
"""


def main(space_id: str) -> None:
    api = HfApi(token=os.environ["HF_TOKEN"])
    api.create_repo(space_id, repo_type="space", space_sdk="docker", exist_ok=True, private=False)
    for key, value in {
        "PORT": "7860",
        "CIE_SAMPLES_ONLY": "true",
        "CIE_RATE_LIMIT_PER_MIN": "10",
        "CIE_TRUST_PROXY": "true",
    }.items():
        api.add_space_variable(space_id, key, value)
    if os.environ.get("CIE_GROQ_API_KEY"):
        api.add_space_secret(space_id, "CIE_GROQ_API_KEY", os.environ["CIE_GROQ_API_KEY"])
    api.upload_folder(
        repo_id=space_id,
        repo_type="space",
        folder_path=REPO,
        allow_patterns=["Dockerfile", "requirements.txt", "cie/**", "samples/**"],
        ignore_patterns=["**/__pycache__/**"],
        commit_message="Deploy from GitHub",
    )
    api.upload_file(
        path_or_fileobj=SPACE_README.encode(), path_in_repo="README.md", repo_id=space_id, repo_type="space"
    )
    print(f"https://huggingface.co/spaces/{space_id}")


if __name__ == "__main__":
    main(sys.argv[1])
