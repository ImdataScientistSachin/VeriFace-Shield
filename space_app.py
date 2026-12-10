"""Hugging Face Spaces entrypoint: verifies weights and starts FastAPI on port 7860."""

from __future__ import annotations

import os
import subprocess
import sys

import uvicorn

from veriface.cli import check_environment


def main() -> None:
    os.environ.setdefault(
        "VERIFACE_FRAME_ANCESTORS",
        "https://huggingface.co https://*.huggingface.co",
    )
    ok, _ = check_environment(verify_weights=True)
    if not ok:
        subprocess.run([sys.executable, "-m", "models.download_weights"], check=True)
        ok, messages = check_environment(verify_weights=True)
        if not ok:
            raise RuntimeError(f"Model weight verification failed: {messages}")

    port = int(os.environ.get("PORT", "7860"))
    uvicorn.run("app.server:app", host="0.0.0.0", port=port, workers=1)


if __name__ == "__main__":
    main()
