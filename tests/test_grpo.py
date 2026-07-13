import math
import random
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten
from mlx_lm.models.gemma2 import Model as Gemma2Model
from mlx_lm.models.gemma2 import ModelArgs as Gemma2ModelArgs
from mlx_lm.models.qwen3 import Model, ModelArgs
from mlx_lm.models.qwen3_5 import Model as Qwen35Model
from mlx_lm.models.qwen3_5 import ModelArgs as Qwen35ModelArgs
from mlx_lm.tuner.utils import linear_to_lora_layers, load_adapters

from mlx_lm_rl import GRPOConfig, GRPOTrainer, LoRAConfig


class _Tokenizer:
    eos_token_ids = [7]
    eos_token_id = 7
    pad_token_id = 0

    def encode(self, text, add_special_tokens=True):
        return [1 + ord(character) % 6 for character in text]

    def decode(self, tokens, skip_special_tokens=True):
        return "".join(str(token) for token in tokens if token != self.eos_token_id)

    def apply_chat_template(
        self, messages, add_generation_prompt=True, tokenize=False, **kwargs
    ):
        self.chat_template_kwargs = kwargs
        return messages[0]["content"]


class _TinyLM(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(8, 4)
        self.dropout = nn.Dropout(0.25)
        self.output = nn.Linear(4, 8)

    def __call__(self, tokens, cache=None):
        return self.output(self.dropout(self.embedding(tokens)))

    def make_cache(self):
        return []


class _CheckpointBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(4, 4)

    def __call__(self, values, cache=None):
        return mx.tanh(self.proj(values))


class _CheckpointLM(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(8, 4)
        self.layers = [_CheckpointBlock()]
        self.output = nn.Linear(4, 8)

    def __call__(self, tokens, cache=None):
        values = self.embedding(tokens)
        for layer in self.layers:
            values = layer(values)
        return self.output(values)

    def make_cache(self):
        return []


def _tiny_qwen(tie_word_embeddings=True):
    return Model(
        ModelArgs(
            model_type="qwen3",
            hidden_size=16,
            num_hidden_layers=1,
            intermediate_size=32,
            num_attention_heads=2,
            rms_norm_eps=1e-6,
            vocab_size=8,
            num_key_value_heads=1,
            max_position_embeddings=16,
            rope_theta=10_000.0,
            head_dim=8,
            tie_word_embeddings=tie_word_embeddings,
        )
    )


def _tiny_gemma2():
    return Gemma2Model(
        Gemma2ModelArgs(
            model_type="gemma2",
            hidden_size=16,
            num_hidden_layers=1,
            intermediate_size=32,
            num_attention_heads=2,
            head_dim=8,
            rms_norm_eps=1e-6,
            vocab_size=8,
            num_key_value_heads=1,
            final_logit_softcapping=0.5,
        )
    )


def _tiny_qwen35(linear_attention=False):
    return Qwen35Model(
        Qwen35ModelArgs(
            model_type="qwen3_5",
            text_config={
                "model_type": "qwen3_5_text",
                "hidden_size": 16,
                "intermediate_size": 32,
                "num_hidden_layers": 2 if linear_attention else 1,
                "num_attention_heads": 2,
                "num_key_value_heads": 1,
                "head_dim": 8,
                "vocab_size": 8,
                "full_attention_interval": 2 if linear_attention else 1,
                "tie_word_embeddings": True,
                "linear_num_value_heads": 2,
                "linear_num_key_heads": 1,
                "linear_key_head_dim": 8,
                "linear_value_head_dim": 8,
                "linear_conv_kernel_dim": 2,
            },
        )
    )


class GRPOTrainerTest(unittest.TestCase):
    def test_config_rejects_invalid_numeric_values(self):
        for kwargs in (
            {"max_steps": 1.5},
            {"batch_size": True},
            {"temperature": math.nan},
            {"learning_rate": math.inf},
            {"beta": math.nan},
            {"max_grad_norm": math.inf},
        ):
            with (
                self.subTest(config=kwargs),
                self.assertRaises((TypeError, ValueError)),
            ):
                GRPOConfig(**kwargs)

        for kwargs in (
            {"num_layers": 1.5},
            {"rank": True},
            {"scale": math.inf},
            {"dropout": math.nan},
        ):
            with self.subTest(lora=kwargs), self.assertRaises((TypeError, ValueError)):
                LoRAConfig(**kwargs)

    def test_completion_only_projection_matches_full_model(self):
        models = {
            "qwen-tied": _tiny_qwen(True),
            "qwen-untied": _tiny_qwen(False),
            "qwen3.5-nested": _tiny_qwen35(),
            "gemma2-softcapped": _tiny_gemma2(),
        }
        for name, model in models.items():
            with self.subTest(model=name):
                trainer = GRPOTrainer(
                    model,
                    _Tokenizer(),
                    lambda *_args: 0.0,
                    ["a"],
                    GRPOConfig(max_steps=1, num_generations=2),
                )
                tokens = mx.array([[1, 2, 3, 4], [2, 3, 4, 5]])
                positions = mx.array([[1, 2], [1, 2]])

                actual = trainer._selected_logprobs(model, tokens, positions)
                logits = model(tokens[:, :-1])
                batch = mx.arange(2)[:, None]
                logits = logits[batch, positions]
                expected = mx.take_along_axis(
                    logits - mx.logsumexp(logits, axis=-1, keepdims=True),
                    tokens[:, 1:][batch, positions][..., None],
                    axis=-1,
                ).squeeze(-1)

                self.assertTrue(bool(mx.allclose(actual, expected).item()))

    def test_qwen35_linear_attention_uses_differentiable_training_path(self):
        model = _tiny_qwen35(linear_attention=True)
        trainer = GRPOTrainer(
            model,
            _Tokenizer(),
            lambda _prompt, completion, _example: sum(map(int, completion)),
            ["a"],
            GRPOConfig(
                max_steps=1,
                num_generations=2,
                max_completion_length=2,
                max_seq_length=8,
            ),
        )
        generated = (
            [[2], [4, 5]],
            [[mx.array(-2.0)], [mx.array(-2.0), mx.array(-2.0)]],
            [False, True],
        )
        with patch.object(trainer, "_generate", return_value=generated):
            metrics = trainer.train()[0]

        self.assertTrue(math.isfinite(metrics["grad_norm"]))
        self.assertGreater(metrics["grad_norm"], 0)
        self.assertFalse(model.training)

    def test_modern_loss_normalizers(self):
        tokens = mx.array([[1, 2, 0, 0, 0], [1, 2, 3, 4, 0]])
        positions = mx.array([[0, 0, 0], [0, 1, 2]])
        zeros = mx.zeros((2, 3))
        advantages = mx.array([[1.0], [3.0]])
        mask = mx.array([[1.0, 0.0, 0.0], [1.0, 1.0, 1.0]])
        expected = {"grpo": -2.0, "dapo": -2.5, "dr_grpo": -1.25}

        for loss_type, expected_loss in expected.items():
            with self.subTest(loss_type=loss_type):
                trainer = GRPOTrainer(
                    _TinyLM(),
                    _Tokenizer(),
                    lambda *_args: 0.0,
                    ["a"],
                    GRPOConfig(
                        max_steps=1,
                        num_generations=2,
                        max_completion_length=4,
                        max_seq_length=8,
                        loss_type=loss_type,
                    ),
                )
                with patch.object(trainer, "_selected_logprobs", return_value=zeros):
                    loss, _, _ = trainer._loss(
                        trainer.model,
                        tokens,
                        positions,
                        zeros,
                        zeros,
                        advantages,
                        mask,
                        mx.array([1.0, 3.0]),
                    )
                self.assertAlmostEqual(float(loss.item()), expected_loss)

    def test_reward_scaling_and_truncation_mask(self):
        trainer = GRPOTrainer(
            _TinyLM(),
            _Tokenizer(),
            lambda _prompt, completion, _example: len(completion),
            ["a"],
            GRPOConfig(
                max_steps=1,
                num_generations=2,
                max_completion_length=2,
                max_seq_length=8,
                scale_rewards=False,
                mask_truncated_completions=True,
            ),
        )
        generated = (
            [[2], [4, 5]],
            [[mx.array(-0.1)], [mx.array(-0.2), mx.array(-0.3)]],
            [False, True],
        )
        with patch.object(trainer, "_generate", return_value=generated):
            batch = trainer._prepare_rollout(["a"])

        self.assertEqual(batch.mask.tolist(), [[1.0, 0.0], [0.0, 0.0]])
        self.assertEqual(batch.completion_counts.tolist(), [1.0, 2.0])
        self.assertEqual(batch.advantages.tolist(), [[-0.5], [0.5]])
        self.assertEqual(batch.truncated_fraction, 0.5)
        with patch.object(
            trainer, "_selected_logprobs", return_value=batch.old_logprobs
        ):
            loss, _, _ = trainer._loss(
                trainer.model,
                batch.tokens,
                batch.positions,
                batch.old_logprobs,
                batch.ref_logprobs,
                batch.advantages,
                batch.mask,
                batch.completion_counts,
            )
        self.assertAlmostEqual(float(loss.item()), 1 / 6)

    def test_batched_rewards_weights_none_and_metrics(self):
        calls = []

        def batched_reward(completions, completion_ids, prompts, answer):
            calls.append((completions, completion_ids, prompts, answer))
            return mx.array([1.0, 2.0])

        def optional_reward(completions, **_):
            return [None, 1.0]

        def length_reward(_prompt, completion, _example):
            return len(completion)

        example = {"prompt": "a", "answer": "2"}
        trainer = GRPOTrainer(
            _TinyLM(),
            _Tokenizer(),
            [batched_reward, optional_reward, length_reward],
            [example],
            GRPOConfig(
                max_steps=1,
                num_generations=2,
                max_completion_length=2,
                max_seq_length=8,
                scale_rewards=False,
                reward_weights=[2.0, 1.0, 0.5],
            ),
        )
        generated = (
            [[2], [4, 5]],
            [[mx.array(-0.1)], [mx.array(-0.2), mx.array(-0.3)]],
            [False, True],
        )
        with patch.object(trainer, "_generate", return_value=generated):
            batch = trainer._prepare_rollout([example])

        self.assertEqual(calls, [(["2", "45"], [[2], [4, 5]], ["a", "a"], ["2", "2"])])
        self.assertEqual(batch.rewards, [2.5, 6.0])
        self.assertEqual(batch.advantages.tolist(), [[-1.75], [1.75]])
        self.assertEqual(batch.reward_metrics["reward/batched_reward/mean"], 1.5)
        self.assertAlmostEqual(
            batch.reward_metrics["reward/batched_reward/std"], math.sqrt(0.5)
        )
        self.assertEqual(batch.reward_metrics["reward/optional_reward/mean"], 1.0)
        self.assertEqual(batch.reward_metrics["reward/optional_reward/std"], 0.0)
        self.assertEqual(batch.reward_metrics["reward/length_reward/mean"], 1.5)
        self.assertAlmostEqual(
            batch.reward_metrics["reward/length_reward/std"], math.sqrt(0.5)
        )
        self.assertAlmostEqual(batch.reward_metrics["reward_std"], math.sqrt(6.125))
        self.assertEqual(batch.reward_metrics["frac_reward_zero_std"], 0.0)
        self.assertEqual(batch.reward_metrics["completion_length"], 1.5)

        with self.assertRaisesRegex(ValueError, "match the number"):
            GRPOTrainer(
                _TinyLM(),
                _Tokenizer(),
                [batched_reward, optional_reward, length_reward],
                [example],
                GRPOConfig(max_steps=1, num_generations=2, reward_weights=[1.0]),
            )

    def test_evaluate_is_deterministic_and_side_effect_free(self):
        def token_reward(completions, completion_ids, **_):
            return mx.array([sum(tokens) for tokens in completion_ids])

        trainer = GRPOTrainer(
            _TinyLM(),
            _Tokenizer(),
            token_reward,
            ["a"],
            GRPOConfig(
                max_steps=1,
                num_generations=2,
                max_completion_length=2,
                max_seq_length=8,
                seed=11,
            ),
            eval_dataset=["b", "c"],
        )
        trainer.train()
        trainer.model.train()

        model_before = [
            (name, mx.array(value))
            for name, value in tree_flatten(trainer.model.parameters())
        ]
        optimizer_before = [
            (name, mx.array(value))
            for name, value in tree_flatten(trainer.optimizer.state)
        ]
        mx.eval([value for _, value in model_before + optimizer_before])
        mx.random.seed(99)
        mlx_random_before = [mx.array(state) for state in mx.random.state]
        mx.eval(mlx_random_before)
        random.seed(99)
        python_random_before = random.getstate()

        first = trainer.evaluate()
        second = trainer.evaluate()

        self.assertEqual(first, second)
        self.assertEqual(first["eval_samples"], 2)
        self.assertEqual(first["eval_completions"], 4)
        self.assertEqual(trainer.step, 1)
        self.assertTrue(trainer.model.training)
        self.assertEqual(random.getstate(), python_random_before)
        for actual, expected in zip(mx.random.state, mlx_random_before):
            self.assertTrue(bool(mx.array_equal(actual, expected).item()))
        for before, after in (
            (model_before, tree_flatten(trainer.model.parameters())),
            (optimizer_before, tree_flatten(trainer.optimizer.state)),
        ):
            for (before_name, before_value), (after_name, after_value) in zip(
                before, after
            ):
                self.assertEqual(before_name, after_name)
                self.assertTrue(bool(mx.array_equal(before_value, after_value).item()))

    def test_sampling_and_chat_controls(self):
        tokenizer = _Tokenizer()
        trainer = GRPOTrainer(
            _TinyLM(),
            tokenizer,
            lambda *_args: 0.0,
            ["a"],
            GRPOConfig(
                max_steps=1,
                num_generations=2,
                max_completion_length=2,
                max_seq_length=8,
                temperature=1.2,
                top_p=0.9,
                top_k=4,
                min_p=0.1,
                repetition_penalty=1.1,
                repetition_context_size=7,
                chat_template_kwargs={"enable_thinking": False},
            ),
        )
        prompt = [{"role": "user", "content": "a"}]
        self.assertEqual(trainer._prompt({"prompt": prompt}), "a")
        self.assertEqual(tokenizer.chat_template_kwargs, {"enable_thinking": False})

        with (
            patch(
                "mlx_lm_rl.grpo.make_sampler",
                return_value=lambda logprobs: mx.argmax(logprobs, axis=-1),
            ) as sampler,
            patch(
                "mlx_lm_rl.grpo.make_logits_processors", return_value=[]
            ) as processors,
        ):
            trainer._generate([[1], [1]])
        sampler.assert_called_once_with(temp=1.2, top_p=0.9, top_k=4, min_p=0.1)
        processors.assert_called_once_with(
            repetition_penalty=1.1, repetition_context_size=7
        )

        generated = (
            [[2], [4, 5]],
            [[mx.array(-9.0)], [mx.array(-9.0), mx.array(-9.0)]],
            [False, True],
        )
        selected = mx.zeros((2, 2))
        with (
            patch.object(trainer, "_generate", return_value=generated),
            patch.object(trainer, "_selected_logprobs", return_value=selected),
        ):
            batch = trainer._prepare_rollout(["a"])
        self.assertEqual(batch.old_logprobs.tolist(), selected.tolist())

        for kwargs in (
            {"top_k": -1},
            {"min_p": 1.1},
            {"repetition_penalty": 0},
            {"repetition_context_size": 0},
            {"chat_template_kwargs": {"tokenize": True}},
        ):
            with (
                self.subTest(kwargs=kwargs),
                self.assertRaises((ValueError, TypeError)),
            ):
                GRPOConfig(**kwargs)

    def test_gradient_checkpointing_matches_regular_update(self):
        initial_weights = list(tree_flatten(_CheckpointLM().parameters()))
        generated = (
            [[2], [2, 3], [4], [4, 5]],
            [
                [mx.array(-2.0)],
                [mx.array(-2.0), mx.array(-2.0)],
                [mx.array(-2.0)],
                [mx.array(-2.0), mx.array(-2.0)],
            ],
            [False] * 4,
        )

        def make_trainer(checkpointing):
            return GRPOTrainer(
                _CheckpointLM().load_weights(initial_weights),
                _Tokenizer(),
                lambda _prompt, completion, _example: sum(map(int, completion)),
                ["a"],
                GRPOConfig(
                    max_steps=1,
                    num_generations=4,
                    max_completion_length=2,
                    max_seq_length=8,
                    gradient_checkpointing=checkpointing,
                ),
                optimizer=optim.SGD(learning_rate=1e-3),
            )

        regular = make_trainer(False)
        with patch.object(regular, "_generate", return_value=generated):
            regular.train()

        checkpointed = make_trainer(True)
        checkpointed_call = _CheckpointBlock.__call__
        with patch.object(checkpointed, "_generate", return_value=generated):
            checkpointed.train()

        for (regular_name, regular_weight), (checkpoint_name, checkpoint_weight) in zip(
            tree_flatten(regular.model.parameters()),
            tree_flatten(checkpointed.model.parameters()),
        ):
            self.assertEqual(regular_name, checkpoint_name)
            self.assertTrue(
                bool(mx.allclose(regular_weight, checkpoint_weight, atol=1e-6).item())
            )

        make_trainer(True)
        self.assertIs(_CheckpointBlock.__call__, checkpointed_call)
        with self.assertRaisesRegex(ValueError, "model.layers"):
            GRPOTrainer(
                _TinyLM(),
                _Tokenizer(),
                lambda *_args: 0.0,
                ["a"],
                GRPOConfig(
                    max_steps=1,
                    num_generations=2,
                    gradient_checkpointing=True,
                ),
            )

    def test_reference_requires_only_lora_trainables(self):
        model = _tiny_qwen()
        model.freeze()
        linear_to_lora_layers(model, 1, {"rank": 2, "scale": 4.0, "dropout": 0.0})
        model.model.norm.unfreeze()

        with self.assertRaisesRegex(ValueError, "every trainable parameter"):
            GRPOTrainer(
                model,
                _Tokenizer(),
                lambda *_args: 0.0,
                ["a"],
                GRPOConfig(max_steps=1, num_generations=2, beta=0.1),
            )

    def test_one_training_step(self):
        mx.random.seed(0)
        model = _TinyLM()
        before = mx.array(model.output.weight)
        mx.eval(before)
        trainer = GRPOTrainer(
            model=model,
            tokenizer=_Tokenizer(),
            reward_funcs=lambda _prompt, completion, _example: sum(
                map(int, completion)
            ),
            train_dataset=["abcdef"],
            args=GRPOConfig(
                max_steps=1,
                num_generations=2,
                generation_batch_size=1,
                num_iterations=2,
                max_completion_length=2,
                max_seq_length=4,
                learning_rate=1e-3,
                max_grad_norm=0.1,
            ),
        )

        history = trainer.train()

        self.assertEqual(len(history), 1)
        self.assertEqual(model.dropout._p_1, 1)
        self.assertTrue(math.isfinite(history[0]["loss"]))
        self.assertTrue(math.isfinite(history[0]["reward"]))
        self.assertTrue(math.isfinite(history[0]["grad_norm"]))
        self.assertGreater(history[0]["completion_tokens"], 0)
        self.assertGreater(history[0]["rollout_seconds"], 0)
        self.assertGreater(history[0]["rollout_tokens_per_second"], 0)
        self.assertGreater(history[0]["update_seconds"], 0)
        self.assertGreaterEqual(history[0]["peak_memory_gb"], 0)
        self.assertAlmostEqual(
            history[0]["rollout_tokens_per_second"],
            history[0]["completion_tokens"] / history[0]["rollout_seconds"],
        )
        self.assertGreater(
            float(mx.max(mx.abs(model.output.weight - before)).item()), 0
        )

    def test_simple_load_and_checkpoint_resume(self):
        dataset = [{"prompt": [{"role": "user", "content": "a"}], "answer": "1"}]
        args = GRPOConfig(
            max_steps=1,
            num_generations=2,
            max_completion_length=2,
            max_seq_length=8,
            beta=0.1,
        )
        lora = LoRAConfig(num_layers=1, rank=2, scale=4.0)
        with patch("mlx_lm_rl.grpo.load", return_value=(_tiny_qwen(), _Tokenizer())):
            trainer = GRPOTrainer.from_pretrained(
                "test-model",
                reward_funcs=lambda _prompt, completion, _example: len(completion),
                train_dataset=dataset,
                args=args,
                lora=lora,
            )
        trainer.train()

        with tempfile.TemporaryDirectory() as directory:
            checkpoint = trainer.save_checkpoint(Path(directory) / "checkpoint")
            self.assertTrue((checkpoint / "adapter_config.json").exists())
            self.assertTrue((checkpoint / "optimizer.safetensors").exists())
            load_adapters(_tiny_qwen(), str(checkpoint))

            with patch(
                "mlx_lm_rl.grpo.load", return_value=(_tiny_qwen(), _Tokenizer())
            ):
                resumed = GRPOTrainer.from_pretrained(
                    "test-model",
                    reward_funcs=lambda *_args: 0.0,
                    train_dataset=dataset,
                    resume_from=checkpoint,
                    max_steps=2,
                )

            self.assertEqual(resumed.step, 1)
            self.assertEqual(resumed.lora_config, lora)
            self.assertEqual(len(resumed.train()), 1)
            self.assertEqual(resumed.step, 2)

            (checkpoint / "optimizer.safetensors").unlink()
            with patch(
                "mlx_lm_rl.grpo.load", return_value=(_tiny_qwen(), _Tokenizer())
            ):
                with self.assertRaises(FileNotFoundError):
                    GRPOTrainer.from_pretrained(
                        "test-model",
                        reward_funcs=lambda *_args: 0.0,
                        train_dataset=dataset,
                        resume_from=checkpoint,
                    )

    def test_microbatch_matches_full_batch_and_checkpoints(self):
        initial = _TinyLM()
        initial_weights = list(tree_flatten(initial.parameters()))

        full_model = _TinyLM().load_weights(initial_weights)
        full = GRPOTrainer(
            full_model,
            _Tokenizer(),
            lambda _prompt, completion, _example: sum(map(int, completion)),
            ["a"],
            GRPOConfig(
                max_steps=1,
                num_generations=4,
                max_completion_length=2,
                max_seq_length=8,
                mask_truncated_completions=True,
            ),
            optimizer=optim.SGD(learning_rate=1e-3),
        )
        generated = (
            [[2], [2, 3], [4], [4, 5]],
            [
                [mx.array(-2.0)],
                [mx.array(-2.0), mx.array(-2.0)],
                [mx.array(-2.0)],
                [mx.array(-2.0), mx.array(-2.0)],
            ],
            [False, True, False, False],
        )
        with patch.object(full, "_generate", return_value=generated):
            full.train()

        with tempfile.TemporaryDirectory() as directory:
            micro_model = _TinyLM().load_weights(initial_weights)
            micro = GRPOTrainer(
                micro_model,
                _Tokenizer(),
                lambda _prompt, completion, _example: sum(map(int, completion)),
                ["a"],
                GRPOConfig(
                    max_steps=1,
                    num_generations=4,
                    micro_batch_size=1,
                    max_completion_length=2,
                    max_seq_length=8,
                    mask_truncated_completions=True,
                    checkpoint_every=1,
                    output_dir=directory,
                ),
                optimizer=optim.SGD(learning_rate=1e-3),
            )
            with patch.object(micro, "_generate", return_value=generated):
                micro.train()

            self.assertTrue(
                (Path(directory) / "checkpoint-0000001" / "trainer_state.json").exists()
            )
            for (full_name, full_weight), (micro_name, micro_weight) in zip(
                tree_flatten(full_model.parameters()),
                tree_flatten(micro_model.parameters()),
            ):
                self.assertEqual(full_name, micro_name)
                self.assertTrue(
                    bool(
                        mx.allclose(
                            full_weight, micro_weight, rtol=1e-4, atol=1e-5
                        ).item()
                    )
                )

    def test_resumed_training_matches_uninterrupted_training(self):
        initial_weights = list(tree_flatten(_TinyLM().parameters()))

        def reward(_prompt, completion, _example):
            return sum(map(int, completion))

        full_model = _TinyLM().load_weights(initial_weights)
        full = GRPOTrainer(
            full_model,
            _Tokenizer(),
            reward,
            ["a"],
            GRPOConfig(
                max_steps=2,
                num_generations=4,
                max_completion_length=2,
                max_seq_length=8,
            ),
        )
        full.train()

        split_model = _TinyLM().load_weights(initial_weights)
        split = GRPOTrainer(
            split_model,
            _Tokenizer(),
            reward,
            ["a"],
            GRPOConfig(
                max_steps=1,
                num_generations=4,
                max_completion_length=2,
                max_seq_length=8,
            ),
        )
        split.train()

        with tempfile.TemporaryDirectory() as directory:
            checkpoint = split.save_checkpoint(directory)
            resumed_model = _TinyLM().load_weights(initial_weights)
            resumed = GRPOTrainer(
                resumed_model,
                _Tokenizer(),
                reward,
                ["a"],
                GRPOConfig(
                    max_steps=2,
                    num_generations=4,
                    max_completion_length=2,
                    max_seq_length=8,
                ),
            )
            resumed.load_checkpoint(checkpoint)
            resumed.train()

        for (full_name, full_weight), (resumed_name, resumed_weight) in zip(
            tree_flatten(full_model.parameters()),
            tree_flatten(resumed_model.parameters()),
        ):
            self.assertEqual(full_name, resumed_name)
            self.assertTrue(
                bool(mx.allclose(full_weight, resumed_weight, rtol=1e-5).item())
            )


if __name__ == "__main__":
    unittest.main()
