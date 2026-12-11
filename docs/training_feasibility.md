# Fine-tuning feasibility record

## Machine

- CPU: AMD64 Family 23 Model 24 (8 logical CPUs).
- RAM: 6.94 GiB total; 2.11 GiB available when measured.
- CUDA: unavailable; GPU model and GPU memory: none.
- PyTorch: 2.14.0+cpu.
- Base model: NLLB-200 distilled 600M, revision `f8d333a098d19b4fd9a8b18f94170487ad3f821d`.

## Method choice

The 615,073,792-parameter full model in FP32 needs approximately 2.46 GB for weights, 2.46 GB for gradients, and 4.92 GB for AdamW's two moment buffers: about 9.84 GB before activations and runtime overhead. This exceeds installed RAM, so full-model training is not feasible on this machine. No GPU is available to use mixed precision or GPU memory.

The team-approved task permits LoRA if full fine-tuning does not fit. The implementation therefore configures the same LoRA method for E1 and E2: `q_proj` and `v_proj`, rank 8, alpha 16, dropout 0.05, bias `none`, PEFT 0.22.0. The CPU smoke runs used FP32, batch size 2, accumulation 1. The standard config uses batch size 2, accumulation 8, gradient checkpointing and FP16 when CUDA is available.

## Smoke throughput and estimate

| Condition | Smoke pairs | Directional examples | Epochs | Wall time | Trainable params | GPU memory |
|---|---:|---:|---:|---:|---:|---:|
| E1 | 8 | 16 | 1 | 60.5 s including save/manifest | 1,179,648 | 0 |
| E2 | 8 | 16 | 1 | 80.4 s including save/manifest | 1,179,648 | 0 |

Linear extrapolation to 5,000 pairs and 3 epochs gives about 28.5 CPU hours for E1 and 37.4 CPU hours for E2. This is a rough scheduling estimate from eight pairs; the smoke subset is too small to capture full token-length variation, standard validation generation, or full data preparation.

The 1.3B B3 model was not loaded or benchmarked. There is no GPU, and its pretrained weights alone would consume most of this machine's memory before inference activations, so B3 requires a separate GPU feasibility environment.
