"""Explicit, optional offline asset preparation. Never imported by the simulator."""
import concurrent.futures
import hashlib
from pathlib import Path
import shutil
import urllib.request

DEST = Path(__file__).resolve().with_name("smol")
BASE = ("https://huggingface.co/HuggingFaceTB/SmolVLM-256M-Instruct/resolve/"
        "d039ab0d4b9311b617e8ffec1d06c8464364aeb3/")
FILES = {
    "onnx/decoder_model_merged_q4.onnx": "e3fd81130e30715580cf148398e48e2925b6219bff75e17d2a77add35a363f65",
    "onnx/embed_tokens_int8.onnx": "4b919b829fe2bf225e42431230c56891116f0149e5170e36c99bcc0cfae0d2ef",
    "onnx/vision_encoder_q4.onnx": "95814e6629ec465e7cf98a44edcee67abc06d41faa0d1acc410cf8a956cab488",
    "tokenizer.json": "5ece781dc8d2b2f3e2f289ca0ae50b17cfc27dd27bfe7971bb8241e0b964331a",
    "tokenizer_config.json": "8a68fb58021bc3df79d70f3d5fa79d2e709083872be1f6965cc9bcd12f3ba66a",
    "config.json": "b70fb4bfde88df9eeebc9d8ff523733b8bf70d6c9b06c610325960e06ae9db52",
    "processor_config.json": "e7bff42da73ae9eec9042ef20e066e11f1ee20f025358ff79131e3c0fb549b46",
    "preprocessor_config.json": "6cb6e36d6fcb88ca1502c4a26750715dc3e7dedddc9a8f17b27d8d167d1457e7",
    "chat_template.json": "12462caec000542ca1bb73cd0ba25aaf320d90335fc46731fa6a8355ea34bd26",
    "README.md": "0b687c656b2587d84cb85003825746f8b3a08497dff4ed51b54b1090719fa512"
}


def digest(file):
    with file.open('rb') as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def get(name):
    path = DEST / Path(name).name
    if path.is_file() and FILES[name] and digest(path) == FILES[name]:
        return
    partial = path.with_suffix(path.suffix + ".part")
    try:
        with urllib.request.urlopen(BASE + name, timeout=70) as response, partial.open("wb") as stream:
            shutil.copyfileobj(response, stream)
        sha = digest(partial)
        if FILES[name] and sha != FILES[name]:
            raise ValueError(f"{name} checksum mismatch")
        partial.replace(path)
        print(name, sha, flush=True)
    except Exception as err:
        partial.unlink(missing_ok=True)
        print(name, str(err), flush=True)
        raise


if __name__ == "__main__":
    DEST.mkdir(exist_ok=True)
    with concurrent.futures.ThreadPoolExecutor(6) as pool:
        list(pool.map(get, FILES))
