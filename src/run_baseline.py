import json
import platform
from datetime import datetime, timezone
from pathlib import Path

import torch

from src.baseline_model import (
    DEFAULT_MODEL_NAME,
    MAX_INPUT_TOKENS,
    MAX_NEW_TOKENS,
    NUM_BEAMS,
    NO_REPEAT_NGRAM_SIZE,
    load_baseline,
    simplify,
)


ROOT_DIR = Path(__file__).resolve().parent.parent
EXAMPLES_PATH = ROOT_DIR / "data" / "baseline_examples.json"
OUTPUT_PATH = ROOT_DIR / "data" / "baseline_outputs.json"


def main():
    if not EXAMPLES_PATH.exists():
        raise FileNotFoundError(
            f"Не найден файл с примерами: {EXAMPLES_PATH}"
        )

    with EXAMPLES_PATH.open("r", encoding="utf-8") as file:
        examples = json.load(file)

    baseline = load_baseline()

    results = []

    for example in examples:
        print(f"\n{'=' * 70}")
        print(f"Пример №{example['id']}")
        print(f"Категория: {example['category']}")
        print(f"\nИсходный текст:\n{example['text']}")

        prediction = simplify(example["text"], baseline)

        print(f"\nРезультат:\n{prediction['text']}")

        if prediction["was_truncated"]:
            print(
                "ВНИМАНИЕ: входной текст был усечён "
                f"до {MAX_INPUT_TOKENS} токенов."
            )

        results.append(
            {
                "id": example["id"],
                "category": example["category"],
                "source": example["text"],
                "baseline_output": prediction["text"],
                "input_tokens": prediction["input_tokens"],
                "was_truncated": prediction["was_truncated"],
            }
        )

    metadata = {
        "model": baseline.model_name,
        "default_model": DEFAULT_MODEL_NAME,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "device": str(baseline.device),
        "max_input_tokens": MAX_INPUT_TOKENS,
        "max_new_tokens": MAX_NEW_TOKENS,
        "num_beams": NUM_BEAMS,
        "no_repeat_ngram_size": NO_REPEAT_NGRAM_SIZE,
        "examples_count": len(results),
    }

    output = {
        "metadata": metadata,
        "results": results,
    }

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    with OUTPUT_PATH.open("w", encoding="utf-8") as file:
        json.dump(
            output,
            file,
            ensure_ascii=False,
            indent=2,
        )

    print(f"\nРезультаты сохранены: {OUTPUT_PATH}")
    print(f"Обработано примеров: {len(results)}")


if __name__ == "__main__":
    main()