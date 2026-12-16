"""Local inference using public ONNX weights pinned to immutable model revisions."""
from functools import lru_cache
import os
import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer
from huggingface_hub import hf_hub_download

MODELS = {
    "clip": ("Xenova/clip-vit-base-patch32", "6b7c523703ae26e39be4b03774966f8571c7f523"),
    "reader": ("Xenova/flan-t5-small", "311454e83bc784267fd7eef5940ee854144abbec"),
}


@lru_cache(None)
def local(key, part):
    repo, revision = MODELS[key]
    path = "tokenizer.json" if part == "tokens" else f"onnx/{part}_model_quantized.onnx"
    path = hf_hub_download(repo, path, revision=revision, token=False)
    if part == "tokens":
        return Tokenizer.from_file(path)
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    return ort.InferenceSession(path, sess_options=opts, providers=["CPUExecutionProvider"])


def unit(x):
    return (x / np.linalg.norm(x)).tolist()


def embed_image(path):
    from PIL import Image, ImageOps
    with Image.open(path) as source:
        crop = ImageOps.fit(source.convert("RGB"), (224, 224), method=Image.Resampling.BICUBIC)
        values = np.asarray(crop, dtype=np.float32) / 255
    pixels = (values - [0.48145466, 0.4578275, 0.40821073]) / [0.26862954, 0.26130258, 0.27577711]
    inputs = {"pixel_values": pixels.transpose(2, 0, 1)[None].astype("float32")}
    return unit(local("clip", "vision").run(["image_embeds"], inputs)[0][0])


def embed_text(text):
    tokens = local("clip", "tokens").encode(text).ids
    if len(tokens) > 77:
        raise ValueError("Use a shorter description")
    inputs = {"input_ids": np.array([tokens], dtype=np.int64)}
    return unit(local("clip", "text").run(["text_embeds"], inputs)[0][0])


def draft(question, evidence):
    if not evidence.strip():
        return "No matching source."
    prompt = f"Answer the question using the context. Question: {question} Context: {evidence}"
    tokenizer = local("reader", "tokens")
    ids = np.array([tokenizer.encode(prompt).ids], dtype=np.int64)
    mask = np.ones_like(ids)
    enc = local("reader", "encoder").run(None, {"input_ids": ids, "attention_mask": mask})[0]
    tokens = [0]
    for _ in range(40):
        scores = local("reader", "decoder").run(["logits"], {
            "encoder_hidden_states": enc, "encoder_attention_mask": mask,
            "input_ids": np.array([tokens], dtype=np.int64)})[0]
        next_token = int(scores[0, -1].argmax())
        if next_token == 1:
            break
        tokens.append(next_token)
    return tokenizer.decode(tokens[1:], skip_special_tokens=True)
