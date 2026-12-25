from huggingface_hub import snapshot_download

from app.config import MODEL_ID, MODEL_REVISION


def main():
    path = snapshot_download(
        MODEL_ID,
        revision=MODEL_REVISION,
        allow_patterns=["config.json", "model.safetensors", "tokenizer_config.json", "vocab.txt"],
    )
    print(f"Model ready at {path}")


if __name__ == "__main__":
    main()
