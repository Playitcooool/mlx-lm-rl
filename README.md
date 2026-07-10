# mlx-lm-rl

Minimal reinforcement learning for [`mlx-lm`](https://github.com/ml-explore/mlx-lm),
starting with Group Relative Policy Optimization (GRPO).

```python
from mlx_lm import load
from mlx_lm.tuner.utils import linear_to_lora_layers
from mlx_lm_rl import GRPOConfig, GRPOTrainer

model, tokenizer = load("mlx-community/Qwen3-0.6B-4bit")
model.freeze()
linear_to_lora_layers(
    model,
    num_layers=8,
    config={"rank": 8, "scale": 20.0, "dropout": 0.0},
)

prompt = tokenizer.apply_chat_template(
    [{"role": "user", "content": "What is 2 + 2?"}],
    add_generation_prompt=True,
    tokenize=False,
)
dataset = [{"prompt": prompt, "answer": "4"}]


def exact_answer_reward(prompt, completion, example):
    return float(example["answer"] in completion)


trainer = GRPOTrainer(
    model=model,
    tokenizer=tokenizer,
    reward_funcs=exact_answer_reward,
    train_dataset=dataset,
    args=GRPOConfig(max_steps=10, num_generations=4),
)
trainer.train()
trainer.save_adapter()
```

Prompts must already contain any chat template required by the model. Set
`beta > 0` and pass a separate frozen `ref_model` to enable the GRPO KL penalty.

The trainer reuses each prompt's KV cache across its generation group, projects
vocabulary logits only for completion positions, and compiles the MLX update step.
For best Metal utilization, raise `batch_size * num_generations` until memory is
nearly full. On smaller-memory machines, set `generation_batch_size` to cap the
number of concurrent completions. Long prompts are left-truncated by default;
set `truncate_prompts=False` to fail instead.
