from __future__ import annotations

import inspect
import json
import math
import random
import statistics
import time
from dataclasses import asdict, dataclass, replace
from functools import partial
from pathlib import Path
from typing import Any, Callable, Literal, Mapping, Sequence

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten, tree_map, tree_unflatten
from mlx_lm import load
from mlx_lm.generate import BatchGenerator
from mlx_lm.models.cache import make_prompt_cache
from mlx_lm.sample_utils import make_logits_processors, make_sampler
from mlx_lm.tuner.trainer import grad_checkpoint
from mlx_lm.tuner.utils import linear_to_lora_layers

RewardFunction = Callable[..., Any]
Example = str | Mapping[str, Any]


@dataclass(frozen=True)
class LoRAConfig:
    num_layers: int = 8
    rank: int = 8
    scale: float = 20.0
    dropout: float = 0.0

    def __post_init__(self) -> None:
        for name, value in {"num_layers": self.num_layers, "rank": self.rank}.items():
            if not isinstance(value, int) or isinstance(value, bool):
                raise TypeError(f"{name} must be an integer")
        for name, value in {"scale": self.scale, "dropout": self.dropout}.items():
            if not isinstance(value, (int, float)) or isinstance(value, bool):
                raise TypeError(f"{name} must be a number")
            if not math.isfinite(value):
                raise ValueError(f"{name} must be finite")
        if self.num_layers < 1:
            raise ValueError("num_layers must be greater than zero")
        if self.rank < 1:
            raise ValueError("rank must be greater than zero")
        if self.scale <= 0:
            raise ValueError("scale must be greater than zero")
        if self.dropout != 0:
            raise ValueError("dropout must be zero for GRPO policy consistency")

    @property
    def parameters(self) -> dict[str, float | int]:
        return {"rank": self.rank, "scale": self.scale, "dropout": self.dropout}


@dataclass(frozen=True)
class GRPOConfig:
    max_steps: int = 100
    batch_size: int = 1
    num_generations: int = 4
    generation_batch_size: int | None = None
    micro_batch_size: int | None = None
    num_iterations: int = 1
    max_completion_length: int = 128
    max_seq_length: int = 2048
    learning_rate: float = 1e-6
    temperature: float = 1.0
    top_p: float = 1.0
    top_k: int = 0
    min_p: float = 0.0
    repetition_penalty: float = 1.0
    repetition_context_size: int = 20
    chat_template_kwargs: dict[str, Any] | None = None
    epsilon: float = 0.2
    epsilon_high: float | None = None
    beta: float = 0.0
    loss_type: Literal["grpo", "dapo", "dr_grpo"] = "dapo"
    scale_rewards: Literal["group", "batch", "none"] | bool = "group"
    mask_truncated_completions: bool = False
    reward_weights: Sequence[float] | None = None
    gradient_checkpointing: bool = False
    max_grad_norm: float = 1.0
    truncate_prompts: bool = True
    shuffle: bool = True
    seed: int = 0
    checkpoint_every: int | None = None
    output_dir: str = "outputs"
    report_every: int = 1

    def __post_init__(self) -> None:
        integers = {
            "max_steps": self.max_steps,
            "batch_size": self.batch_size,
            "num_generations": self.num_generations,
            "generation_batch_size": self.generation_batch_size,
            "micro_batch_size": self.micro_batch_size,
            "num_iterations": self.num_iterations,
            "max_completion_length": self.max_completion_length,
            "max_seq_length": self.max_seq_length,
            "top_k": self.top_k,
            "repetition_context_size": self.repetition_context_size,
            "seed": self.seed,
            "checkpoint_every": self.checkpoint_every,
            "report_every": self.report_every,
        }
        for name, value in integers.items():
            if value is not None and (
                not isinstance(value, int) or isinstance(value, bool)
            ):
                raise TypeError(f"{name} must be an integer")
        for name, value in {
            "learning_rate": self.learning_rate,
            "temperature": self.temperature,
            "top_p": self.top_p,
            "min_p": self.min_p,
            "repetition_penalty": self.repetition_penalty,
            "epsilon": self.epsilon,
            "epsilon_high": self.epsilon_high,
            "beta": self.beta,
            "max_grad_norm": self.max_grad_norm,
        }.items():
            if value is None:
                continue
            if not isinstance(value, (int, float)) or isinstance(value, bool):
                raise TypeError(f"{name} must be a number")
            if not math.isfinite(value):
                raise ValueError(f"{name} must be finite")
        positive = {
            "max_steps": self.max_steps,
            "batch_size": self.batch_size,
            "num_iterations": self.num_iterations,
            "max_completion_length": self.max_completion_length,
            "max_seq_length": self.max_seq_length,
            "learning_rate": self.learning_rate,
            "temperature": self.temperature,
            "max_grad_norm": self.max_grad_norm,
            "report_every": self.report_every,
        }
        for name, value in positive.items():
            if value <= 0:
                raise ValueError(f"{name} must be greater than zero")
        if self.num_generations < 2:
            raise ValueError("num_generations must be at least 2")
        if self.generation_batch_size is not None and self.generation_batch_size < 1:
            raise ValueError("generation_batch_size must be greater than zero")
        if self.micro_batch_size is not None and self.micro_batch_size < 1:
            raise ValueError("micro_batch_size must be greater than zero")
        if self.checkpoint_every is not None and self.checkpoint_every < 1:
            raise ValueError("checkpoint_every must be greater than zero")
        if not 0 < self.top_p <= 1:
            raise ValueError("top_p must be in (0, 1]")
        if self.top_k < 0:
            raise ValueError("top_k must be non-negative")
        if not 0 <= self.min_p <= 1:
            raise ValueError("min_p must be in [0, 1]")
        if self.repetition_penalty <= 0:
            raise ValueError("repetition_penalty must be greater than zero")
        if self.repetition_context_size < 1:
            raise ValueError("repetition_context_size must be greater than zero")
        if self.chat_template_kwargs is not None:
            if not isinstance(self.chat_template_kwargs, dict):
                raise TypeError("chat_template_kwargs must be a dictionary")
            reserved = {"add_generation_prompt", "tokenize"}
            if reserved.intersection(self.chat_template_kwargs):
                raise ValueError(
                    "chat_template_kwargs cannot override add_generation_prompt or tokenize"
                )
        if not 0 <= self.epsilon < 1:
            raise ValueError("epsilon must be in [0, 1)")
        if self.epsilon_high is not None and not 0 <= self.epsilon_high < 1:
            raise ValueError("epsilon_high must be in [0, 1)")
        if self.beta < 0:
            raise ValueError("beta must be non-negative")
        if self.loss_type not in ("grpo", "dapo", "dr_grpo"):
            raise ValueError("loss_type must be 'grpo', 'dapo', or 'dr_grpo'")
        if not isinstance(self.scale_rewards, bool) and self.scale_rewards not in (
            "group",
            "batch",
            "none",
        ):
            raise ValueError("scale_rewards must be 'group', 'batch', 'none', or bool")
        if self.max_completion_length >= self.max_seq_length:
            raise ValueError(
                "max_completion_length must be smaller than max_seq_length"
            )
        if isinstance(self.reward_weights, (str, bytes)):
            raise TypeError("reward_weights must be a sequence of numbers")
        if self.reward_weights is not None:
            if not self.reward_weights:
                raise ValueError("reward_weights must not be empty")
            if not all(math.isfinite(float(weight)) for weight in self.reward_weights):
                raise ValueError("reward_weights must contain finite numbers")


@dataclass
class _RolloutBatch:
    tokens: mx.array
    positions: mx.array
    old_logprobs: mx.array
    ref_logprobs: mx.array
    advantages: mx.array
    mask: mx.array
    completion_counts: mx.array
    rewards: list[float]
    reward_metrics: dict[str, float]
    truncated_fraction: float
    rollout_seconds: float


class GRPOTrainer:
    """Minimal Group Relative Policy Optimization trainer for MLX language models.

    Prompts may be strings or chat-message sequences. Reward functions can use
    the scalar legacy contract or a TRL-style batched ``completions`` parameter.
    """

    def __init__(
        self,
        model: nn.Module,
        tokenizer: Any,
        reward_funcs: RewardFunction | Sequence[RewardFunction],
        train_dataset: Sequence[Example],
        args: GRPOConfig | None = None,
        optimizer: optim.Optimizer | None = None,
        ref_model: nn.Module | None = None,
        lora_config: LoRAConfig | None = None,
        eval_dataset: Sequence[Example] | None = None,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.reward_funcs = (
            [reward_funcs] if callable(reward_funcs) else list(reward_funcs)
        )
        self.train_dataset = train_dataset
        self.eval_dataset = eval_dataset
        self.args = args or GRPOConfig()
        self.optimizer = optimizer or optim.Adam(self.args.learning_rate)
        self.ref_model = ref_model
        self.lora_config = lora_config
        self.step = 0
        self._dataset_orders: dict[int, list[int]] = {}

        if not self.reward_funcs:
            raise ValueError("reward_funcs must contain at least one function")
        if not all(callable(function) for function in self.reward_funcs):
            raise TypeError("every reward function must be callable")
        weights = self.args.reward_weights
        if weights is not None and len(weights) != len(self.reward_funcs):
            raise ValueError("reward_weights must match the number of reward functions")
        self.reward_weights = (
            [1.0] * len(self.reward_funcs)
            if weights is None
            else [float(weight) for weight in weights]
        )
        self._batched_rewards = []
        self._reward_names = []
        name_counts: dict[str, int] = {}
        for function in self.reward_funcs:
            try:
                batched = "completions" in inspect.signature(function).parameters
            except (TypeError, ValueError):
                batched = False
            self._batched_rewards.append(batched)
            base_name = getattr(function, "__name__", type(function).__name__)
            name_counts[base_name] = name_counts.get(base_name, 0) + 1
            suffix = name_counts[base_name]
            self._reward_names.append(
                base_name if suffix == 1 else f"{base_name}_{suffix}"
            )
        if len(self.train_dataset) == 0:
            raise ValueError("train_dataset must not be empty")
        if self.eval_dataset is not None and len(self.eval_dataset) == 0:
            raise ValueError("eval_dataset must not be empty")
        if self.ref_model is self.model:
            raise ValueError("ref_model must be a separate frozen model")
        trainable_parameters = tree_flatten(self.model.trainable_parameters())
        if not trainable_parameters:
            raise ValueError(
                "model has no trainable parameters; enable LoRA or unfreeze layers"
            )
        self._adapter_modules = [
            module
            for _, module in self.model.named_modules()
            if hasattr(module, "lora_a")
            and hasattr(module, "lora_b")
            and hasattr(module, "scale")
        ]
        adapter_only = bool(self._adapter_modules) and all(
            name in ("lora_a", "lora_b") or name.endswith((".lora_a", ".lora_b"))
            for name, _ in trainable_parameters
        )
        if self.args.beta and self.ref_model is None and not adapter_only:
            raise ValueError(
                "ref_model is required for beta > 0 unless every trainable "
                "parameter belongs to LoRA"
            )
        for _, module in self.model.named_modules():
            if isinstance(module, (nn.Dropout, nn.Dropout2d, nn.Dropout3d)):
                module._p_1 = 1
        if self.args.gradient_checkpointing:
            layers = getattr(self.model, "layers", None)
            if not layers:
                raise ValueError("gradient checkpointing requires model.layers")
            # ponytail: MLX checkpointing patches layer classes process-wide;
            # use one checkpointing policy per process until MLX supports instances.
            for layer in layers:
                layer_type = type(layer)
                if not getattr(layer_type, "_mlx_lm_rl_checkpointed", False):
                    grad_checkpoint(layer)
                    layer_type._mlx_lm_rl_checkpointed = True
        mx.random.seed(self.args.seed)
        self._loss_and_grad = nn.value_and_grad(self.model, self._loss)
        self._compile_step()

    @classmethod
    def from_pretrained(
        cls,
        model_id: str,
        *,
        reward_funcs: RewardFunction | Sequence[RewardFunction],
        train_dataset: Sequence[Example],
        eval_dataset: Sequence[Example] | None = None,
        args: GRPOConfig | None = None,
        lora: LoRAConfig | None = None,
        optimizer: optim.Optimizer | None = None,
        resume_from: str | Path | None = None,
        max_steps: int | None = None,
        revision: str | None = None,
        tokenizer_config: dict[str, Any] | None = None,
    ) -> GRPOTrainer:
        resume_path = Path(resume_from) if resume_from is not None else None
        if resume_path is not None:
            adapter_state = resume_path / "adapter_config.json"
            trainer_state = resume_path / "trainer_state.json"
            weights_state = resume_path / "adapters.safetensors"
            optimizer_state = resume_path / "optimizer.safetensors"
            if not all(
                path.exists()
                for path in (trainer_state, weights_state, optimizer_state)
            ):
                raise FileNotFoundError(f"invalid checkpoint directory: {resume_path}")
            saved_trainer = json.loads(trainer_state.read_text(encoding="utf-8"))
            if saved_trainer.get("format_version") != 1:
                raise ValueError("unsupported checkpoint format")
            if lora is None and adapter_state.exists():
                saved = json.loads(adapter_state.read_text(encoding="utf-8"))
                lora = LoRAConfig(
                    num_layers=saved["num_layers"], **saved["lora_parameters"]
                )
            if args is None:
                args = GRPOConfig(**saved_trainer["args"])
        if max_steps is not None:
            args = replace(args or GRPOConfig(), max_steps=max_steps)

        model, tokenizer = load(
            model_id, revision=revision, tokenizer_config=tokenizer_config
        )
        model.freeze()
        lora = lora or LoRAConfig()
        args = args or GRPOConfig()
        mx.random.seed(args.seed)
        effective_lora = replace(
            lora, num_layers=min(lora.num_layers, len(model.layers))
        )
        linear_to_lora_layers(
            model,
            effective_lora.num_layers,
            effective_lora.parameters,
        )
        trainer = cls(
            model,
            tokenizer,
            reward_funcs,
            train_dataset,
            args=args,
            optimizer=optimizer,
            lora_config=effective_lora,
            eval_dataset=eval_dataset,
        )
        if resume_path is not None:
            trainer.load_checkpoint(resume_path)
        return trainer

    def _compile_step(self) -> None:
        self._state = [self.model.state, self.optimizer.state]

        @partial(mx.compile, inputs=self.model.state, outputs=self.model.state)
        def loss_and_grad(
            tokens,
            positions,
            old_logprobs,
            ref_logprobs,
            advantages,
            mask,
            completion_counts,
        ):
            return self._loss_and_grad(
                self.model,
                tokens,
                positions,
                old_logprobs,
                ref_logprobs,
                advantages,
                mask,
                completion_counts,
            )

        @partial(mx.compile, inputs=self._state, outputs=self._state)
        def step(
            tokens,
            positions,
            old_logprobs,
            ref_logprobs,
            advantages,
            mask,
            completion_counts,
        ):
            metrics, gradients = self._loss_and_grad(
                self.model,
                tokens,
                positions,
                old_logprobs,
                ref_logprobs,
                advantages,
                mask,
                completion_counts,
            )
            gradients, grad_norm = optim.clip_grad_norm(
                gradients, self.args.max_grad_norm
            )
            self.optimizer.update(self.model, gradients)
            return (*metrics, grad_norm)

        @partial(mx.compile, inputs=self._state, outputs=self._state)
        def apply_gradients(gradients):
            gradients, grad_norm = optim.clip_grad_norm(
                gradients, self.args.max_grad_norm
            )
            self.optimizer.update(self.model, gradients)
            return grad_norm

        self._step = step
        self._compiled_loss_and_grad = loss_and_grad
        self._apply_gradients = apply_gradients

    def _prompt(self, example: Example) -> str:
        if isinstance(example, str):
            return example
        try:
            prompt = example["prompt"]
        except KeyError as error:
            raise ValueError(
                "dataset mappings must contain a 'prompt' field"
            ) from error
        if isinstance(prompt, str):
            return prompt
        if isinstance(prompt, Sequence):
            rendered = self.tokenizer.apply_chat_template(
                prompt,
                add_generation_prompt=True,
                tokenize=False,
                **(self.args.chat_template_kwargs or {}),
            )
            if isinstance(rendered, str):
                return rendered
        raise TypeError("dataset prompts must be strings or chat message sequences")

    def _eos_token_ids(self) -> list[int]:
        ids = getattr(self.tokenizer, "eos_token_ids", None)
        if ids is not None:
            if isinstance(ids, int):
                return [ids]
            return list(ids)
        token_id = getattr(self.tokenizer, "eos_token_id", None)
        return [] if token_id is None else [token_id]

    def _generate(
        self, prompt_tokens: list[list[int]]
    ) -> tuple[list[list[int]], list[list[mx.array]], list[bool]]:
        sampler = make_sampler(
            temp=self.args.temperature,
            top_p=self.args.top_p,
            top_k=self.args.top_k,
            min_p=self.args.min_p,
        )
        logits_processors = make_logits_processors(
            repetition_penalty=(
                None
                if self.args.repetition_penalty == 1
                else self.args.repetition_penalty
            ),
            repetition_context_size=self.args.repetition_context_size,
        )
        generation_batch_size = min(
            self.args.generation_batch_size or len(prompt_tokens), len(prompt_tokens)
        )
        generator = BatchGenerator(
            self.model,
            sampler=sampler,
            logits_processors=logits_processors,
            stop_tokens=[[token] for token in self._eos_token_ids()],
            max_tokens=self.args.max_completion_length,
            completion_batch_size=generation_batch_size,
            prefill_batch_size=min(8, generation_batch_size),
        )
        completions = [[] for _ in prompt_tokens]
        old_logprobs = [[] for _ in prompt_tokens]
        truncated = [False for _ in prompt_tokens]
        try:
            prefills = {}
            generation_prompts, caches, all_tokens = [], [], []
            cache_states = []
            for prompt in prompt_tokens:
                prefix = prompt[:-1]
                key = tuple(prompt)
                if key not in prefills:
                    cache = make_prompt_cache(self.model)
                    if prefix:
                        inputs = mx.array(prefix, dtype=mx.int32)[None]
                        backbone = self._backbone(self.model)
                        forward = backbone if backbone is not None else self.model
                        forward(inputs, cache=cache)
                        cache_states.extend(item.state for item in cache)
                    prefills[key] = cache
                generation_prompts.append(prompt[-1:])
                caches.append(prefills[key])
                all_tokens.append(list(prefix))

            mx.eval(cache_states)

            uids = generator.insert(
                generation_prompts, caches=caches, all_tokens=all_tokens
            )
            positions = {uid: index for index, uid in enumerate(uids)}
            unfinished = set(uids)
            while unfinished:
                responses = generator.next_generated()
                if not responses:
                    raise RuntimeError(
                        "generation ended before every completion finished"
                    )
                response_logprobs = mx.stack(
                    [response.logprobs for response in responses]
                )
                if self.args.temperature != 1:
                    response_logprobs /= self.args.temperature
                    response_logprobs -= mx.logsumexp(
                        response_logprobs, axis=-1, keepdims=True
                    )
                selected = mx.take_along_axis(
                    response_logprobs,
                    mx.array([response.token for response in responses])[:, None],
                    axis=-1,
                ).squeeze(-1)
                mx.async_eval(selected)
                for response, logprob in zip(responses, selected):
                    index = positions[response.uid]
                    completions[index].append(response.token)
                    old_logprobs[index].append(logprob)
                    if response.finish_reason is not None:
                        truncated[index] = response.finish_reason == "length"
                        unfinished.remove(response.uid)
        finally:
            generator.close()
        return completions, old_logprobs, truncated

    @staticmethod
    def _backbone(model: nn.Module):
        projection_model = getattr(model, "language_model", model)
        backbone = getattr(projection_model, "model", None)
        args = getattr(projection_model, "args", None)
        if backbone is None or not hasattr(args, "tie_word_embeddings"):
            return None
        if args.tie_word_embeddings:
            return backbone if hasattr(backbone.embed_tokens, "as_linear") else None
        return backbone if hasattr(projection_model, "lm_head") else None

    def _selected_logprobs(
        self, model: nn.Module, tokens: mx.array, positions: mx.array
    ) -> mx.array:
        inputs = tokens[:, :-1]
        batch_indices = mx.arange(tokens.shape[0])[:, None]
        # ponytail: only Qwen3 wrappers are parity-tested; widen this fast path
        # when mlx-lm exposes a standard completion-logits hook.
        projection_model = getattr(model, "language_model", model)
        backbone = (
            self._backbone(model)
            if type(model).__module__
            in ("mlx_lm.models.qwen3", "mlx_lm.models.qwen3_5")
            else None
        )
        if backbone is None:
            logits = model(inputs)[batch_indices, positions]
        else:
            hidden = backbone(inputs)[batch_indices, positions]
            if projection_model.args.tie_word_embeddings:
                logits = backbone.embed_tokens.as_linear(hidden)
            else:
                logits = projection_model.lm_head(hidden)
        logits /= self.args.temperature
        targets = tokens[:, 1:][batch_indices, positions]
        selected = mx.take_along_axis(logits, targets[..., None], axis=-1).squeeze(-1)
        return selected - mx.logsumexp(logits, axis=-1)

    def _encode_prompt(self, prompt: str) -> list[int]:
        bos_token = getattr(self.tokenizer, "bos_token", None)
        add_special_tokens = bos_token is None or not prompt.startswith(bos_token)
        return list(
            self.tokenizer.encode(prompt, add_special_tokens=add_special_tokens)
        )

    def _fit_prompt(self, tokens: list[int]) -> list[int]:
        max_length = self.args.max_seq_length - self.args.max_completion_length
        if len(tokens) <= max_length:
            return tokens
        if not self.args.truncate_prompts:
            raise ValueError("a prompt exceeds max_seq_length - max_completion_length")
        bos_token_id = getattr(self.tokenizer, "bos_token_id", None)
        if max_length > 1 and bos_token_id is not None and tokens[0] == bos_token_id:
            return [tokens[0], *tokens[-(max_length - 1) :]]
        return tokens[-max_length:]

    def _score_rewards(
        self,
        prompts: list[str],
        completion_texts: list[str],
        completions: list[list[int]],
        examples: list[Example],
    ) -> tuple[list[float], dict[str, float]]:
        reserved = {"prompt", "prompts", "completions", "completion_ids"}
        keys = sorted(
            {
                key
                for example in examples
                if isinstance(example, Mapping)
                for key in example
                if key not in reserved
            }
        )
        columns = {
            key: [
                example.get(key) if isinstance(example, Mapping) else None
                for example in examples
            ]
            for key in keys
        }
        reward_values: list[list[float | None]] = []
        for function, batched in zip(self.reward_funcs, self._batched_rewards):
            if batched:
                values = function(
                    prompts=prompts,
                    completions=completion_texts,
                    completion_ids=completions,
                    **columns,
                )
                if hasattr(values, "tolist"):
                    values = values.tolist()
                if isinstance(values, (str, bytes)):
                    raise TypeError(
                        "batched reward functions must return one value per completion"
                    )
                try:
                    values = list(values)
                except TypeError as error:
                    raise TypeError(
                        "batched reward functions must return one value per completion"
                    ) from error
            else:
                values = [
                    function(prompt, completion, example)
                    for prompt, completion, example in zip(
                        prompts, completion_texts, examples
                    )
                ]
            if len(values) != len(completion_texts):
                raise ValueError(
                    "batched reward functions must return one value per completion"
                )
            normalized = []
            for value in values:
                if value is None:
                    normalized.append(None)
                    continue
                value = float(value)
                if not math.isfinite(value):
                    raise ValueError(
                        "reward functions must return finite numbers or None"
                    )
                normalized.append(value)
            reward_values.append(normalized)

        rewards = []
        for index, values in enumerate(zip(*reward_values)):
            applicable = [
                weight * value
                for weight, value in zip(self.reward_weights, values)
                if value is not None
            ]
            if not applicable:
                raise ValueError(
                    f"all reward functions returned None for completion {index}"
                )
            rewards.append(sum(applicable))

        metrics = {}
        for name, values in zip(self._reward_names, reward_values):
            applicable = [value for value in values if value is not None]
            if applicable:
                metrics[f"reward/{name}/mean"] = statistics.fmean(applicable)
                metrics[f"reward/{name}/std"] = (
                    statistics.stdev(applicable) if len(applicable) > 1 else 0.0
                )
            else:
                metrics[f"reward/{name}/mean"] = math.nan
                metrics[f"reward/{name}/std"] = math.nan
        metrics["reward_std"] = statistics.stdev(rewards)
        group_size = self.args.num_generations
        metrics["frac_reward_zero_std"] = statistics.fmean(
            statistics.stdev(rewards[start : start + group_size]) == 0
            for start in range(0, len(rewards), group_size)
        )
        metrics["completion_length"] = statistics.fmean(map(len, completions))
        return rewards, metrics

    def _prepare_rollout(self, examples: Sequence[Example]) -> _RolloutBatch:
        prompts: list[str] = []
        encoded_prompts: list[list[int]] = []
        repeated_examples: list[Example] = []
        for example in examples:
            prompt = self._prompt(example)
            tokens = self._fit_prompt(self._encode_prompt(prompt))
            prompts.extend([prompt] * self.args.num_generations)
            encoded_prompts.extend([tokens] * self.args.num_generations)
            repeated_examples.extend([example] * self.args.num_generations)

        if any(not prompt for prompt in encoded_prompts):
            raise ValueError("tokenized prompts must not be empty")

        self.model.eval()
        rollout_start = time.perf_counter()
        completions, completion_logprobs, truncated = self._generate(encoded_prompts)
        rollout_seconds = time.perf_counter() - rollout_start
        completion_texts = [
            self.tokenizer.decode(tokens, skip_special_tokens=True)
            for tokens in completions
        ]
        rewards, reward_metrics = self._score_rewards(
            prompts, completion_texts, completions, repeated_examples
        )

        advantages = []
        group_size = self.args.num_generations
        scale_rewards = self.args.scale_rewards
        if scale_rewards is True:
            scale_rewards = "group"
        elif scale_rewards is False:
            scale_rewards = "none"
        batch_std = statistics.stdev(rewards)
        for start in range(0, len(rewards), group_size):
            group = rewards[start : start + group_size]
            mean = statistics.fmean(group)
            if scale_rewards == "none":
                advantages.extend(reward - mean for reward in group)
                continue
            std = batch_std
            if scale_rewards == "group":
                std = statistics.stdev(group)
            advantages.extend((reward - mean) / (std + 1e-4) for reward in group)

        sequences = [
            prompt + completion
            for prompt, completion in zip(encoded_prompts, completions)
        ]
        max_length = max(map(len, sequences))
        pad_token_id = getattr(self.tokenizer, "pad_token_id", None) or 0
        token_rows = [
            sequence + [pad_token_id] * (max_length - len(sequence))
            for sequence in sequences
        ]
        max_completion_length = max(map(len, completions))
        mask_rows, position_rows, old_logprob_rows = [], [], []
        for prompt, completion, old_logprobs, is_truncated in zip(
            encoded_prompts, completions, completion_logprobs, truncated
        ):
            start = len(prompt) - 1
            padding = max_completion_length - len(completion)
            active = not (self.args.mask_truncated_completions and is_truncated)
            mask_rows.append([float(active)] * len(completion) + [0.0] * padding)
            position_rows.append(
                list(range(start, start + len(completion))) + [0] * padding
            )
            values = mx.stack(old_logprobs)
            old_logprob_rows.append(
                mx.pad(values, [(0, padding)]) if padding else values
            )

        tokens = mx.array(token_rows, dtype=mx.int32)
        positions = mx.array(position_rows, dtype=mx.int32)
        mask = mx.array(mask_rows)
        old_logprobs = mx.stack(old_logprob_rows)
        if self.args.repetition_penalty != 1:
            old_logprobs = mx.stop_gradient(
                self._selected_logprobs(self.model, tokens, positions)
            )
            mx.eval(old_logprobs)
        ref_logprobs = mx.zeros_like(old_logprobs)
        if self.args.beta:
            if self.ref_model is not None:
                self.ref_model.eval()
                ref_logprobs = mx.stop_gradient(
                    self._selected_logprobs(self.ref_model, tokens, positions)
                )
                mx.eval(ref_logprobs)
            else:
                scales = [module.scale for module in self._adapter_modules]
                try:
                    for module in self._adapter_modules:
                        module.scale = 0.0
                    ref_logprobs = mx.stop_gradient(
                        self._selected_logprobs(self.model, tokens, positions)
                    )
                    mx.eval(ref_logprobs)
                finally:
                    for module, scale in zip(self._adapter_modules, scales):
                        module.scale = scale

        return _RolloutBatch(
            tokens=tokens,
            positions=positions,
            old_logprobs=old_logprobs,
            ref_logprobs=ref_logprobs,
            advantages=mx.array(advantages)[:, None],
            mask=mask,
            completion_counts=mx.array([len(completion) for completion in completions]),
            rewards=rewards,
            reward_metrics=reward_metrics,
            truncated_fraction=sum(truncated) / len(truncated),
            rollout_seconds=rollout_seconds,
        )

    def _loss(
        self,
        model: nn.Module,
        tokens: mx.array,
        positions: mx.array,
        old_logprobs: mx.array,
        ref_logprobs: mx.array,
        advantages: mx.array,
        mask: mx.array,
        completion_counts: mx.array,
    ) -> tuple[mx.array, mx.array, mx.array]:
        logprobs = self._selected_logprobs(model, tokens, positions)
        ratio = mx.exp(logprobs - old_logprobs)
        epsilon_high = self.args.epsilon_high
        if epsilon_high is None:
            epsilon_high = self.args.epsilon
        clipped_ratio = mx.clip(ratio, 1 - self.args.epsilon, 1 + epsilon_high)
        surrogate = mx.minimum(ratio * advantages, clipped_ratio * advantages)
        token_loss = -surrogate

        kl = mx.zeros_like(token_loss)
        if self.args.beta:
            log_ratio = ref_logprobs - logprobs
            kl = mx.exp(log_ratio) - log_ratio - 1
            token_loss += self.args.beta * kl

        masked_loss = token_loss * mask
        token_counts = mask.sum(axis=-1)
        if self.args.loss_type == "grpo":
            per_sequence = masked_loss.sum(axis=-1) / mx.maximum(token_counts, 1)
            loss = per_sequence.mean()
        elif self.args.loss_type == "dapo":
            loss = masked_loss.sum() / mx.maximum(completion_counts.sum(), 1)
        else:
            loss = masked_loss.sum() / (
                tokens.shape[0] * self.args.max_completion_length
            )

        active_tokens = mx.maximum(mask.sum(), 1)
        mean_kl = (kl * mask).sum() / active_tokens
        clipped = mx.logical_or(
            mx.logical_and(ratio < 1 - self.args.epsilon, advantages < 0),
            mx.logical_and(ratio > 1 + epsilon_high, advantages > 0),
        )
        clip_fraction = (clipped * mask).sum() / active_tokens
        return loss, mean_kl, clip_fraction

    def _microbatch_step(
        self, batch: _RolloutBatch, micro_batch_size: int
    ) -> tuple[float, float, float, float]:
        total = batch.tokens.shape[0]
        accumulated_gradients = None
        metric_sums = [0.0, 0.0, 0.0]
        arrays = (
            batch.tokens,
            batch.positions,
            batch.old_logprobs,
            batch.ref_logprobs,
            batch.advantages,
            batch.mask,
            batch.completion_counts,
        )
        token_counts = batch.mask.sum(axis=-1)
        mx.eval(token_counts, batch.completion_counts)
        token_counts = token_counts.tolist()
        if self.args.loss_type == "dapo":
            loss_units = batch.completion_counts.tolist()
        else:
            loss_units = [1.0] * total
        loss_unit_total = sum(loss_units)
        token_total = sum(token_counts)
        for start in range(0, total, micro_batch_size):
            end = min(start + micro_batch_size, total)
            loss_weight = sum(loss_units[start:end]) / loss_unit_total
            metric_weight = sum(token_counts[start:end]) / token_total
            metrics, gradients = self._compiled_loss_and_grad(
                *(array[start:end] for array in arrays)
            )
            if accumulated_gradients is None:
                accumulated_gradients = tree_map(
                    lambda gradient: gradient * loss_weight, gradients
                )
            else:
                accumulated_gradients = tree_map(
                    lambda accumulated, gradient: accumulated + gradient * loss_weight,
                    accumulated_gradients,
                    gradients,
                )
            mx.eval(metrics, accumulated_gradients)
            for index, metric in enumerate(metrics):
                weight = loss_weight if index == 0 else metric_weight
                metric_sums[index] += float(metric.item()) * weight

        grad_norm = self._apply_gradients(accumulated_gradients)
        mx.eval(self._state, grad_norm)
        return (*metric_sums, float(grad_norm.item()))

    def _training_step(self, batch: _RolloutBatch) -> tuple[float, float, float, float]:
        if self.args.mask_truncated_completions and batch.truncated_fraction == 1:
            return 0.0, 0.0, 0.0, 0.0
        self.model.train()
        try:
            micro_batch_size = self.args.micro_batch_size
            if (
                micro_batch_size is not None
                and micro_batch_size < batch.tokens.shape[0]
            ):
                return self._microbatch_step(batch, micro_batch_size)

            loss, kl, clip_fraction, grad_norm = self._step(
                batch.tokens,
                batch.positions,
                batch.old_logprobs,
                batch.ref_logprobs,
                batch.advantages,
                batch.mask,
                batch.completion_counts,
            )
            mx.eval(self._state, loss, kl, clip_fraction, grad_norm)
            return tuple(
                float(value.item()) for value in (loss, kl, clip_fraction, grad_norm)
            )
        finally:
            self.model.eval()

    def _dataset_example(self, position: int) -> Example:
        size = len(self.train_dataset)
        epoch, offset = divmod(position, size)
        if epoch not in self._dataset_orders:
            order = list(range(size))
            if self.args.shuffle:
                random.Random(self.args.seed + epoch).shuffle(order)
            self._dataset_orders[epoch] = order
        return self.train_dataset[self._dataset_orders[epoch][offset]]

    def evaluate(
        self, eval_dataset: Sequence[Example] | None = None
    ) -> dict[str, float | int]:
        dataset = eval_dataset if eval_dataset is not None else self.eval_dataset
        if dataset is None:
            raise ValueError("eval_dataset is required")
        if len(dataset) == 0:
            raise ValueError("eval_dataset must not be empty")

        mlx_random_state = [mx.array(state) for state in mx.random.state]
        mx.eval(mlx_random_state)
        python_random_state = random.getstate()
        was_training = self.model.training
        rewards: list[float] = []
        completion_lengths: list[float] = []
        truncated = 0.0
        zero_std_groups = 0.0
        try:
            mx.random.seed(self.args.seed)
            random.seed(self.args.seed)
            for start in range(0, len(dataset), self.args.batch_size):
                examples = [
                    dataset[index]
                    for index in range(
                        start, min(start + self.args.batch_size, len(dataset))
                    )
                ]
                batch = self._prepare_rollout(examples)
                rewards.extend(batch.rewards)
                completion_lengths.extend(batch.completion_counts.tolist())
                truncated += batch.truncated_fraction * len(batch.rewards)
                zero_std_groups += batch.reward_metrics["frac_reward_zero_std"] * len(
                    examples
                )
        finally:
            self.model.train(was_training)
            mx.random.state = mlx_random_state
            random.setstate(python_random_state)

        metrics: dict[str, float | int] = {
            "eval_samples": len(dataset),
            "eval_completions": len(rewards),
            "eval_reward": statistics.fmean(rewards),
            "eval_reward_std": statistics.stdev(rewards),
            "eval_completion_length": statistics.fmean(completion_lengths),
            "eval_truncated_fraction": truncated / len(rewards),
            "eval_frac_reward_zero_std": zero_std_groups / len(dataset),
        }
        print(
            f"Evaluation: reward {metrics['eval_reward']:.4f} ± "
            f"{metrics['eval_reward_std']:.4f}, "
            f"truncated {metrics['eval_truncated_fraction']:.2%}",
            flush=True,
        )
        return metrics

    def train(self) -> list[dict[str, float | int]]:
        history = []
        for step in range(self.step + 1, self.args.max_steps + 1):
            step_start = time.perf_counter()
            mx.reset_peak_memory()
            mx.random.seed((self.args.seed + step - 1) % (2**32))
            start = (step - 1) * self.args.batch_size
            examples = [
                self._dataset_example(start + offset)
                for offset in range(self.args.batch_size)
            ]
            batch = self._prepare_rollout(examples)

            losses, kls, clip_fractions, grad_norms = [], [], [], []
            update_start = time.perf_counter()
            for _ in range(self.args.num_iterations):
                loss, kl, clip_fraction, grad_norm = self._training_step(batch)
                losses.append(loss)
                kls.append(kl)
                clip_fractions.append(clip_fraction)
                grad_norms.append(grad_norm)
            update_seconds = time.perf_counter() - update_start
            completion_tokens = int(batch.completion_counts.sum().item())

            metrics = {
                "step": step,
                "loss": statistics.fmean(losses),
                "reward": statistics.fmean(batch.rewards),
                "kl": statistics.fmean(kls),
                "clip_fraction": statistics.fmean(clip_fractions),
                "grad_norm": statistics.fmean(grad_norms),
                "truncated_fraction": batch.truncated_fraction,
                "completion_tokens": completion_tokens,
                "rollout_seconds": batch.rollout_seconds,
                "rollout_tokens_per_second": (
                    completion_tokens / batch.rollout_seconds
                ),
                "update_seconds": update_seconds,
                "step_seconds": time.perf_counter() - step_start,
                "peak_memory_gb": mx.get_peak_memory() / 1e9,
                **batch.reward_metrics,
            }
            history.append(metrics)
            self.step = step
            if self.args.checkpoint_every and step % self.args.checkpoint_every == 0:
                self.save_checkpoint(
                    Path(self.args.output_dir) / f"checkpoint-{step:07d}"
                )
            if step % self.args.report_every == 0 or step == self.args.max_steps:
                print(
                    f"Step {step}: loss {metrics['loss']:.4f}, "
                    f"reward {metrics['reward']:.4f} ± {metrics['reward_std']:.4f}, "
                    f"kl {metrics['kl']:.4f}, "
                    f"clipped {metrics['clip_fraction']:.2%}, "
                    f"truncated {metrics['truncated_fraction']:.2%}, "
                    f"rollout {metrics['rollout_tokens_per_second']:.1f} tok/s, "
                    f"peak {metrics['peak_memory_gb']:.2f} GB, "
                    f"grad norm {metrics['grad_norm']:.3f}",
                    flush=True,
                )
        return history

    def save_weights(self, path: str | Path = "adapters.safetensors") -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        weights = dict(tree_flatten(self.model.trainable_parameters()))
        self._save_safetensors(path, weights)
        return path

    @staticmethod
    def _save_safetensors(path: Path, arrays: dict[str, mx.array]) -> None:
        temporary = path.with_name(f".{path.name}.tmp.safetensors")
        try:
            mx.save_safetensors(str(temporary), arrays)
            temporary.replace(path)
        finally:
            if temporary.exists():
                temporary.unlink()

    @staticmethod
    def _write_json(path: Path, value: Any) -> None:
        temporary = path.with_name(f".{path.name}.tmp")
        try:
            temporary.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
            temporary.replace(path)
        finally:
            if temporary.exists():
                temporary.unlink()

    def _optimizer_name(self) -> str:
        cls = type(self.optimizer)
        return f"{cls.__module__}.{cls.__qualname__}"

    def save_adapter(self, path: str | Path = "adapters") -> Path:
        if self.lora_config is None:
            raise ValueError(
                "lora_config is required for an mlx_lm-compatible adapter; "
                "use save_weights() for manually prepared models"
            )
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        weights_path = self.save_weights(path / "adapters.safetensors")
        adapter_config = {
            "fine_tune_type": "lora",
            "num_layers": self.lora_config.num_layers,
            "lora_parameters": self.lora_config.parameters,
        }
        self._write_json(path / "adapter_config.json", adapter_config)
        return weights_path

    def save_checkpoint(self, path: str | Path = "checkpoint") -> Path:
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        if self.lora_config is None:
            self.save_weights(path / "adapters.safetensors")
        else:
            self.save_adapter(path)
        self._save_safetensors(
            path / "optimizer.safetensors", dict(tree_flatten(self.optimizer.state))
        )
        state = {
            "format_version": 1,
            "step": self.step,
            "optimizer": self._optimizer_name(),
            "args": asdict(self.args),
        }
        self._write_json(path / "trainer_state.json", state)
        return path

    def load_checkpoint(self, path: str | Path) -> None:
        path = Path(path)
        weights_path = path / "adapters.safetensors"
        state_path = path / "trainer_state.json"
        optimizer_path = path / "optimizer.safetensors"
        if not all(
            file.exists() for file in (weights_path, state_path, optimizer_path)
        ):
            raise FileNotFoundError(f"invalid checkpoint directory: {path}")
        state = json.loads(state_path.read_text(encoding="utf-8"))
        if state.get("format_version") != 1:
            raise ValueError("unsupported checkpoint format")
        if state.get("optimizer") != self._optimizer_name():
            raise ValueError(
                f"checkpoint uses {state.get('optimizer')}, not {self._optimizer_name()}"
            )
        self.model.load_weights(str(weights_path), strict=False)
        self.optimizer.state = tree_unflatten(list(mx.load(optimizer_path).items()))
        mx.eval(self.optimizer.state)
        self.step = int(state["step"])
        self._compile_step()
