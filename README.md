# mlx-lm-rl

Minimal reinforcement learning for [`mlx-lm`](https://github.com/ml-explore/mlx-lm),
starting with Group Relative Policy Optimization (GRPO).

```python
from mlx_lm_rl import GRPOConfig, GRPOTrainer

dataset = [
    {
        "prompt": [{"role": "user", "content": "What is 2 + 2?"}],
        "answer": "4",
    }
]


def exact_answer_reward(prompt, completion, example):
    return float(example["answer"] in completion)


trainer = GRPOTrainer.from_pretrained(
    "mlx-community/Qwen3-0.6B-4bit",
    reward_funcs=exact_answer_reward,
    train_dataset=dataset,
    args=GRPOConfig(max_steps=10, num_generations=4),
)
trainer.train()
trainer.save_adapter()
trainer.save_checkpoint("checkpoint")
```

Prompts may be strings or chat-message lists; chat messages are templated with the
model tokenizer. Set `beta > 0` to enable the GRPO KL penalty. LoRA training uses
the same base model as its memory-efficient reference policy.

The trainer reuses each prompt's KV cache across its generation group, projects
vocabulary logits only for completion positions, and compiles the MLX update step.
For best Metal utilization, raise `batch_size * num_generations` until memory is
nearly full. On smaller-memory machines, set `generation_batch_size` to cap the
number of concurrent completions and `micro_batch_size` to cap update memory.
Long prompts are left-truncated by default; set `truncate_prompts=False` to fail
instead. Set `checkpoint_every` to periodically save under `output_dir`.

Resume with the same one-call interface:

```python
trainer = GRPOTrainer.from_pretrained(
    "mlx-community/Qwen3-0.6B-4bit",
    reward_funcs=exact_answer_reward,
    train_dataset=dataset,
    resume_from="checkpoint",
)
trainer.train()
```
