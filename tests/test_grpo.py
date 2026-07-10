import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten
from mlx_lm.models.qwen3 import Model, ModelArgs
from mlx_lm.tuner.utils import load_adapters

from mlx_lm_rl import GRPOConfig, GRPOTrainer, LoRAConfig


class _Tokenizer:
    eos_token_ids = [7]
    eos_token_id = 7
    pad_token_id = 0

    def encode(self, text, add_special_tokens=True):
        return [1 + ord(character) % 6 for character in text]

    def decode(self, tokens, skip_special_tokens=True):
        return "".join(str(token) for token in tokens if token != self.eos_token_id)

    def apply_chat_template(self, messages, add_generation_prompt=True, tokenize=False):
        return messages[0]["content"]


class _TinyLM(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(8, 4)
        self.output = nn.Linear(4, 8)

    def __call__(self, tokens, cache=None):
        return self.output(self.embedding(tokens))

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


class GRPOTrainerTest(unittest.TestCase):
    def test_completion_only_projection_matches_full_model(self):
        for tied in (True, False):
            with self.subTest(tied=tied):
                model = _tiny_qwen(tied)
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
        self.assertTrue(math.isfinite(history[0]["loss"]))
        self.assertTrue(math.isfinite(history[0]["reward"]))
        self.assertTrue(math.isfinite(history[0]["grad_norm"]))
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
            ),
            optimizer=optim.SGD(learning_rate=1e-3),
        )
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
                    checkpoint_every=1,
                    output_dir=directory,
                ),
                optimizer=optim.SGD(learning_rate=1e-3),
            )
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
