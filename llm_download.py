from pathlib import Path
from huggingface_hub import hf_hub_download


def ensure_local_model(
    repo_id: str = "bartowski/Llama-3.2-1B-Instruct-GGUF",
    filename: str = "Llama-3.2-1B-Instruct-Q4_K_M.gguf",
    target_dir: str | Path = "./llama_models",
) -> Path:
    """Return the local path to the GGUF model, downloading it only if missing."""
    folder = Path(target_dir)
    model_path = folder / filename

    if model_path.is_file() and model_path.stat().st_size > 0:
        print(f"Model already exists locally: {model_path.resolve()}")
        return model_path

    folder.mkdir(parents=True, exist_ok=True)
    print(f"Model not found locally. Downloading {filename}...")

    saved_path = hf_hub_download(
        repo_id=repo_id,
        filename=filename,
        local_dir=folder,
    )
    resolved_path = Path(saved_path)
    print(f"Saved offline model to: {resolved_path.resolve()}")
    return resolved_path


# Usage:
LOCAL_MODEL_PATH = ensure_local_model()
