"""
Quantize a model using llm-compressor FP8.

FP8 quantization provides 2x memory reduction with minimal accuracy loss,
optimized for NVIDIA Ada/Hopper GPUs with native FP8 support.
"""

from transformers import AutoTokenizer, AutoModelForCausalLM
from datasets import load_dataset
from llmcompressor.modifiers.quantization import QuantizationModifier
from llmcompressor.transformers import oneshot
import torch


def get_calibration_data(tokenizer, num_samples=512, max_length=2048):
    """Load calibration data."""
    dataset = load_dataset("allenai/c4", "en", split="train", streaming=True)

    samples = []
    for i, example in enumerate(dataset):
        if i >= num_samples:
            break
        text = example["text"]
        tokens = tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=max_length,
            padding=False,
        )
        samples.append(tokens["input_ids"])

    return samples


def main():
    model_id = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
    output_dir = "./TinyLlama-1.1B-FP8"

    print(f"Loading model: {model_id}")

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=torch.float16,
        device_map="auto",
    )

    # Configure FP8 dynamic quantization
    fp8_modifier = QuantizationModifier(
        targets="Linear",
        scheme="FP8_DYNAMIC",  # Dynamic FP8 quantization
        ignore=["lm_head"],
    )

    print("Loading calibration data...")
    calibration_data = get_calibration_data(tokenizer, num_samples=256)

    print("Applying FP8 quantization...")
    oneshot(
        model=model,
        dataset=calibration_data,
        recipe=fp8_modifier,
        output_dir=output_dir,
        overwrite_output_dir=True,
    )

    print(f"Quantized model saved to: {output_dir}")
    print("\nTo run with vLLM:")
    print(f'  vllm serve {output_dir} --quantization fp8')


if __name__ == "__main__":
    main()
