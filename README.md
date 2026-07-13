# mlx-lm-rl

[![CI](https://github.com/Playitcooool/mlx-lm-rl/actions/workflows/ci.yml/badge.svg)](https://github.com/Playitcooool/mlx-lm-rl/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](https://github.com/Playitcooool/mlx-lm-rl/blob/master/LICENSE)

Reinforcement learning for [`mlx-lm`](https://github.com/ml-explore/mlx-lm),
starting with a memory-efficient Group Relative Policy Optimization trainer.

## Requirements

- Apple Silicon with macOS
- Python 3.10+
- `mlx-lm` 0.31.x

The package is not published to PyPI yet. From a checkout, run:

```sh
uv sync --dev
```

## Quick start

```python
from mlx_lm_rl import GRPOConfig, GRPOTrainer

dataset = [
    {
        "prompt": [{"role": "user", "content": "What is 2 + 2?"}],
        "answer": "4",
    }
]


def exact_answer_reward(completions, answer, **_):
    return [float(expected in completion) for completion, expected in zip(completions, answer)]


trainer = GRPOTrainer.from_pretrained(
    "mlx-community/Qwen3-0.6B-4bit",
    reward_funcs=exact_answer_reward,
    train_dataset=dataset,
    args=GRPOConfig(max_steps=100, num_generations=4),
)
trainer.train()
trainer.save_adapter("adapters")
```

`from_pretrained` loads the model, freezes it, and applies LoRA. Pass a
`LoRAConfig` to change the number of adapted layers, rank, or scale. Dropout is
disabled so rollout and update policy probabilities remain consistent. Rollouts
run in evaluation mode; optimizer forwards switch to training mode so hybrid
models such as Qwen3.5 select their differentiable MLX kernels. The lower-level
constructor remains available for already-loaded or full-tuning models.

Prompts may be strings or chat-message lists. Chat messages are rendered with
the model tokenizer. A reward function whose signature contains `completions`
is called once per rollout batch with `prompts`, `completions`, `completion_ids`,
and every extra dataset column. It returns one `float | None` per completion and
may return an MLX array. The legacy scalar
`(rendered_prompt, completion, dataset_example)` form remains supported.

Multiple reward outputs are summed before advantage normalization. Set
`reward_weights` to change their relative contribution; `None` marks a reward
as not applicable to that completion. History includes each reward's mean/std,
aggregate reward std, zero-variance group fraction, and completion length.

## Objectives

The default `loss_type="dapo"` uses token-level normalization to avoid the
response-length bias of the original GRPO loss. `"grpo"` and `"dr_grpo"` are
also available. Reward scaling accepts `"group"` (default), `"batch"`, or
`"none"`, and `epsilon_high` enables asymmetric clipping.

Set `mask_truncated_completions=True` to exclude completions that hit
`max_completion_length`; every step reports their fraction.

Sampling supports MLX-LM's `top_p`, `top_k`, `min_p`, and repetition penalty.
Tokenizer-specific chat options can be forwarded without replacing the template:

```python
GRPOConfig(
    top_k=40,
    min_p=0.05,
    repetition_penalty=1.1,
    chat_template_kwargs={"enable_thinking": False},
)
```

When repetition penalty is enabled, policy log probabilities are recomputed
without the generation-only processor so the first policy ratio remains one.

## Evaluation

Pass `eval_dataset` to the trainer and call `evaluate()` to score the complete
dataset without optimizer updates:

```python
trainer = GRPOTrainer.from_pretrained(
    "mlx-community/Qwen3-0.6B-4bit",
    reward_funcs=exact_answer_reward,
    train_dataset=dataset,
    eval_dataset=dataset,
)
metrics = trainer.evaluate()
```

Evaluation is deterministically seeded and restores the model mode plus Python
and MLX random state, so it does not change resumed training.

## Memory and speed

The trainer:

- reuses each prompt's KV cache across its completion group;
- projects vocabulary logits only at completion positions for parity-tested
  Qwen3/Qwen3.5 models, with a correctness-first fallback for custom heads;
- compiles full-batch MLX optimizer steps;
- compiles completion microbatch forward/backward passes;
- disables LoRA temporarily for a reference policy without loading a second
  model when `beta > 0`;
- supports exact gradient accumulation across completion microbatches.

Each history row reports completion tokens, rollout tokens/second, rollout and
update time, total step time, and native MLX peak memory. Use those values to
tune the two batch controls instead of guessing.

Increase `batch_size * num_generations` until Metal is well utilized. If memory
is limited, use both controls:

```python
GRPOConfig(
    num_generations=8,
    generation_batch_size=4,  # rollout concurrency
    micro_batch_size=2,       # update concurrency
    gradient_checkpointing=True,
)
```

Gradient checkpointing uses native MLX recomputation across every model layer
type. As in `mlx-lm`, it patches layer classes process-wide, so use one
checkpointing policy per model architecture in a training process.

Long prompts are left-truncated while preserving a BOS token when possible.
Set `truncate_prompts=False` to reject them instead.

## Checkpoints

Save the model, optimizer, configuration, and step together:

```python
trainer.save_checkpoint("checkpoint")

trainer = GRPOTrainer.from_pretrained(
    "mlx-community/Qwen3-0.6B-4bit",
    reward_funcs=exact_answer_reward,
    train_dataset=dataset,
    resume_from="checkpoint",
    max_steps=200,
)
trainer.train()
```

For unattended runs, set `checkpoint_every` and `output_dir`. Adapter directories
contain the standard `adapter_config.json` and `adapters.safetensors` files and
can be loaded by `mlx_lm`.

## Current scope

The current implementation provides GRPO/DAPO/Dr.GRPO objectives with scalar or
batched callable rewards, LoRA or manually prepared models, optional
reference-policy KL, deterministic shuffling, gradient clipping,
checkpoint/resume, and bounded rollout/update memory. Distributed training,
automatic reward-model loading, and multimodal or tool-calling rollouts are not
yet implemented.

## Contributing

See the [contribution guide](https://github.com/Playitcooool/mlx-lm-rl/blob/master/CONTRIBUTING.md)
for the development workflow and required checks.
