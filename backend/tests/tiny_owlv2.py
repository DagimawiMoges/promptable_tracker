"""A tiny randomly initialised OWLv2 (real architecture, real processor, no download).

Its boxes are meaningless, but it exercises exactly the same transformers code paths
as the real checkpoint, so it catches API changes between transformers versions.
"""
from __future__ import annotations

import string

import torch
from transformers import CLIPTokenizer, Owlv2Config, Owlv2ForObjectDetection, Owlv2ImageProcessor, Owlv2Processor

IMAGE_SIZE = 96
PATCH = 16


def build_tiny_owlv2(seed: int = 0) -> tuple[Owlv2ForObjectDetection, Owlv2Processor]:
    letters = string.ascii_lowercase
    vocab = {"!": 0}
    for ch in letters:
        vocab[ch] = len(vocab)
    for ch in letters:
        vocab[ch + "</w>"] = len(vocab)
    vocab["<|startoftext|>"] = len(vocab)
    vocab["<|endoftext|>"] = len(vocab)  # highest id, like real CLIP (EOS pooling uses argmax)
    tokenizer = CLIPTokenizer(vocab=vocab, merges=[], pad_token="!", model_max_length=32)

    image_processor = Owlv2ImageProcessor(size={"height": IMAGE_SIZE, "width": IMAGE_SIZE})
    processor = Owlv2Processor(image_processor=image_processor, tokenizer=tokenizer)

    small = dict(hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=2)
    config = Owlv2Config(
        text_config=dict(
            vocab_size=len(vocab),
            max_position_embeddings=32,
            bos_token_id=vocab["<|startoftext|>"],
            eos_token_id=vocab["<|endoftext|>"],
            pad_token_id=0,
            **small,
        ),
        vision_config=dict(image_size=IMAGE_SIZE, patch_size=PATCH, **small),
        projection_dim=32,
    )
    torch.manual_seed(seed)
    model = Owlv2ForObjectDetection(config).eval()
    return model, processor
