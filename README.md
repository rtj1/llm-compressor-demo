# LLM Compressor Demo

Demonstration of using [llm-compressor](https://github.com/vllm-project/llm-compressor) for LLM quantization with vLLM integration.

## Overview

llm-compressor is a library for applying compression algorithms to LLMs for optimized deployment with vLLM. This demo shows three quantization methods:

| Method | Script | Use Case |
|--------|--------|----------|
| GPTQ | `quantize_gptq.py` | 4-bit weight quantization for memory-constrained deployments |
| AWQ | `quantize_awq.py` | Activation-aware 4-bit quantization for better accuracy |
| FP8 | `quantize_fp8.py` | 8-bit floating point for NVIDIA Ada/Hopper GPUs |

## Installation

```bash
pip install llmcompressor transformers torch datasets
```

## Usage

### GPTQ Quantization (INT4)
```bash
python quantize_gptq.py
```
- Uses Hessian-based weight quantization
- 4-bit weights with 128-element groups
- Best for: Maximum compression with reasonable accuracy

### AWQ Quantization (INT4)
```bash
python quantize_awq.py
```
- Activation-aware weight quantization
- Protects salient weights based on activation magnitude
- Best for: Better accuracy than GPTQ at same bit-width

### FP8 Quantization
```bash
python quantize_fp8.py
```
- FP8 dynamic quantization
- 2x memory reduction vs FP16
- Best for: NVIDIA Ada/Hopper GPUs with native FP8 support

## Running with vLLM

After quantization, serve the model with vLLM:

```bash
# GPTQ model
vllm serve ./TinyLlama-1.1B-GPTQ --quantization gptq

# AWQ model
vllm serve ./TinyLlama-1.1B-AWQ --quantization awq

# FP8 model
vllm serve ./TinyLlama-1.1B-FP8 --quantization fp8
```

## Model

All scripts use TinyLlama-1.1B for demonstration. To use a different model, modify the `model_id` variable in each script.

## Calibration

- GPTQ/AWQ: 512 samples from C4 dataset
- FP8: 256 samples from C4 dataset

Calibration data is streamed to avoid downloading the full dataset.

## References

- [llm-compressor GitHub](https://github.com/vllm-project/llm-compressor)
- [vLLM Documentation](https://docs.vllm.ai/)
- [GPTQ Paper](https://arxiv.org/abs/2210.17323)
- [AWQ Paper](https://arxiv.org/abs/2306.00978)
