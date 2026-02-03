"""
Quantize a model using llm-compressor GPTQ.

This script demonstrates:
1. Loading a pre-trained model
2. Applying GPTQ quantization with calibration data
3. Saving the quantized model for vLLM inference
"""

from transformers import AutoTokenizer, AutoModelForCausalLM
from datasets import load_dataset
from llmcompressor.modifiers.quantization import GPTQModifier
from llmcompressor.transformers import oneshot
import torch


def get_calibration_data(tokenizer, num_samples=512, max_length=2048):
    """Load calibration data from C4 dataset."""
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
    # Model to quantize
    model_id = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
    output_dir = "./TinyLlama-1.1B-GPTQ-4bit"

    print(f"Loading model: {model_id}")

    # Load model and tokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=torch.float16,
        device_map="auto",
    )

    # Configure GPTQ quantization
    gptq_modifier = GPTQModifier(
        targets="Linear",
        scheme="W4A16",  # 4-bit weights, 16-bit activations
        ignore=["lm_head"],  # Don't quantize output layer
    )

    print("Loading calibration data...")
    calibration_data = get_calibration_data(tokenizer, num_samples=256)

    print("Applying GPTQ quantization...")
    oneshot(
        model=model,
        dataset=calibration_data,
        recipe=gptq_modifier,
        output_dir=output_dir,
        overwrite_output_dir=True,
    )

    print(f"Quantized model saved to: {output_dir}")
    print("\nTo run with vLLM:")
    print(f'  vllm serve {output_dir} --quantization gptq')


if __name__ == "__main__":
    main()
