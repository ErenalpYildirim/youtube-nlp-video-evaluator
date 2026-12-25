"""Upload locally fine-tuned Transformer models to Hugging Face Hub."""

from __future__ import annotations

import os
import sys
from pathlib import Path

from huggingface_hub import HfApi

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"

MODELS_TO_UPLOAD = [
    (
        MODELS_DIR / "xlmr_multilingual_finetuned",
        "youtube-sentiment-xlmr-en-tr",
    ),
    (
        MODELS_DIR / "distilroberta_finetuned",
        "youtube-sentiment-distilroberta-en",
    ),
]


def main() -> None:
    token = (os.getenv("HF_TOKEN") or "").strip()
    if not token:
        print("ERROR: Please set HF_TOKEN first, e.g.:")
        print('  $env:HF_TOKEN="hf_your_write_token_here"')
        print("  .\\.venv\\Scripts\\python.exe training\\upload_to_hf.py")
        sys.exit(1)

    api = HfApi(token=token)
    username = api.whoami()["name"]
    print(f"Authenticated on Hugging Face as: {username}")

    uploaded_repos: list[str] = []
    for local_dir, repo_slug in MODELS_TO_UPLOAD:
        if not local_dir.exists():
            print(f"Skipping missing directory: {local_dir}")
            continue

        repo_id = f"{username}/{repo_slug}"
        print(f"\nUploading {local_dir.name} -> https://huggingface.co/{repo_id} ...")
        api.create_repo(repo_id=repo_id, repo_type="model", exist_ok=True, private=False)
        api.upload_folder(
            folder_path=str(local_dir),
            repo_id=repo_id,
            repo_type="model",
            commit_message=f"Upload fine-tuned {repo_slug} checkpoint",
        )
        uploaded_repos.append(repo_id)
        print(f"Done: https://huggingface.co/{repo_id}")

    print("\n=== Upload Complete ===")
    for r in uploaded_repos:
        print(f"  - {r}")
    print("\nShare your Hugging Face username so src/nlp_engine.py can auto-download these repos!")


if __name__ == "__main__":
    main()
