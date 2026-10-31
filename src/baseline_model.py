import os
from dataclasses import dataclass
from pathlib import Path

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer


DEFAULT_MODEL_NAME = "r1char9/ruT5-base-pls"
MAX_INPUT_TOKENS = 512
MAX_NEW_TOKENS = 256
NUM_BEAMS = 4
NO_REPEAT_NGRAM_SIZE = 3


@dataclass
class Baseline:
    tokenizer: object
    model: object
    device: torch.device
    model_name: str


def load_baseline() -> Baseline:
    """
    Загружает модель и токенизатор.
    По умолчанию использует модель с Hugging Face.
    Переменная SIMPLIFIER_MODEL позволяет указать локальную папку модели.
    """
    model_name = os.environ.get("SIMPLIFIER_MODEL", DEFAULT_MODEL_NAME)

    local_files_only = os.environ.get("HF_HUB_OFFLINE") == "1"

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print(f"Загрузка модели: {model_name}")
    print(f"Устройство: {device}")

    tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        local_files_only=local_files_only,
    )

    model = AutoModelForSeq2SeqLM.from_pretrained(
        model_name,
        local_files_only=local_files_only,
    )

    model = model.to(device)
    model.eval()

    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    return Baseline(
        tokenizer=tokenizer,
        model=model,
        device=device,
        model_name=model_name,
    )


def simplify(text: str, baseline: Baseline) -> dict:
    """
    Упрощает текст и возвращает результат вместе со служебными данными.
    """
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Исходный текст не должен быть пустым.")

    tokenizer = baseline.tokenizer
    model = baseline.model
    device = baseline.device

    # Сначала считаем длину без усечения, чтобы предупредить пользователя.
    original_tokens = tokenizer(
        text,
        add_special_tokens=True,
        truncation=False,
    )["input_ids"]

    was_truncated = len(original_tokens) > MAX_INPUT_TOKENS

    inputs = tokenizer(
        text,
        return_tensors="pt",
        max_length=MAX_INPUT_TOKENS,
        truncation=True,
    )

    inputs = {
        name: tensor.to(device)
        for name, tensor in inputs.items()
    }

    with torch.inference_mode():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=MAX_NEW_TOKENS,
            num_beams=NUM_BEAMS,
            no_repeat_ngram_size=NO_REPEAT_NGRAM_SIZE,
            early_stopping=True,
        )

    result_text = tokenizer.decode(
        output_ids[0],
        skip_special_tokens=True,
    ).strip()

    return {
        "text": result_text,
        "input_tokens": len(original_tokens),
        "was_truncated": was_truncated,
    }