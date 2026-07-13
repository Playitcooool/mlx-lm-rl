# Changelog

## Unreleased

- Reject invalid integral controls and non-finite configuration values before
  they can corrupt a training run.
- Add repeat-safe native MLX gradient checkpointing across model layer types.
- Run optimizer forwards in training mode while disabling dropout, enabling
  differentiable Qwen3.5 linear-attention updates without policy drift.
- Report rollout/update/step timing, completion throughput, and native MLX peak
  memory for every training step.
- Expose MLX-LM top-k, min-p, repetition-penalty, and chat-template controls
  while preserving policy-consistent training log probabilities.
- Add deterministic full-dataset reward evaluation without changing training
  state, optimizer state, model mode, or random state.
- Add TRL-style batched rewards with dataset columns, MLX-array results,
  per-function weights, optional `None` values, and reward diagnostics.
- Add DAPO and Dr.GRPO objectives, configurable reward scaling, asymmetric
  clipping, and optional truncated-completion masking.
- Compile microbatch gradients and preserve completion-only logits for verified
  Qwen3/Qwen3.5 models without bypassing custom model logit transforms.
- Reject drifting LoRA references and incomplete training checkpoints.

## 0.1.0 - 2026-07-10

- Add GRPO with clipped policy updates, grouped reward normalization, and
  optional reference-policy KL.
- Add optimized batched generation, shared prompt caches, completion-only logits,
  compiled updates, and completion microbatching.
- Add one-call LoRA setup, chat prompts, adapter export, checkpoints, resume,
  deterministic shuffling and resumed rollouts, prompt truncation, atomic saves,
  and runtime safety controls.
