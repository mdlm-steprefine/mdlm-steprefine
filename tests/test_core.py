"""CPU sanity checks: python -m unittest discover -s tests"""
import contextlib
import importlib.util
import io
import json
import os
import sys
import tempfile
import unittest
from unittest import mock

import torch

import run
from run import build_prompt
from steprefine import StepRefineConfig, generate

_spec = importlib.util.spec_from_file_location(
    "demo", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "examples", "demo.py"))
demo = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(demo)
is_correct = demo.is_correct

VOCAB, HIDDEN, MASK = 20, 8, 19


def toy_model(seed=0):
    g = torch.Generator().manual_seed(seed)
    embedding, head = torch.randn(VOCAB, HIDDEN, generator=g), torch.randn(HIDDEN, VOCAB, generator=g) * 3
    calls = []

    def forward(embeds):
        calls.append(embeds.clone())
        return torch.tanh(embeds + embeds.mean(dim=1, keepdim=True)) @ head

    return forward, embedding, torch.randn(1, 4, HIDDEN, generator=g), calls


class CoreTests(unittest.TestCase):
    def test_baseline_never_refines(self):
        forward, embedding, prompt, calls = toy_model()
        ids, events = generate(forward, embedding, prompt, mask_id=MASK, gen_length=12, steps=6,
                               temperature=0, config=StepRefineConfig(max_refines=0))
        self.assertEqual(ids.shape, (1, 12))
        self.assertEqual((events, len(calls)), ([], 6))

    def test_refinement_adds_forwards_and_respects_forbidden_tokens(self):
        forward, embedding, prompt, calls = toy_model()
        config = StepRefineConfig(window=1, k=0.0, max_rounds=3)
        ids, events = generate(forward, embedding, prompt, mask_id=MASK, gen_length=12, steps=12,
                               temperature=1.0, forbidden_ids=(0, 1), config=config)
        self.assertTrue(events)
        self.assertEqual(len(calls), 12 + sum(e["rounds_done"] for e in events))
        self.assertFalse(any(token in (0, 1, MASK) for token in ids[0].tolist()))
        for event in events:
            self.assertIn(event["stop_reason"], ("converged", "severe_degrade", "max_rounds"))

    def test_same_seed_same_output(self):
        outputs = []
        for _ in range(2):
            forward, embedding, prompt, _ = toy_model()
            torch.manual_seed(7)
            outputs.append(generate(forward, embedding, prompt, mask_id=MASK, gen_length=8, steps=8,
                                    config=StepRefineConfig(window=1, k=0.0)))
        self.assertTrue(torch.equal(outputs[0][0], outputs[1][0]))
        self.assertEqual(outputs[0][1], outputs[1][1])


    def test_invalid_config_is_rejected(self):
        for bad in (dict(window=0), dict(top_p=0.0), dict(entropy_ratio=1.5), dict(max_rounds=0), dict(k=-1.0)):
            with self.assertRaises(ValueError):
                StepRefineConfig(**bad)

    def test_invalid_logits_are_rejected_without_refinement(self):
        _, embedding, prompt, _ = toy_model()
        for value in (float("nan"), float("inf"), float("-inf")):
            def forward(x, value=value):
                return torch.full((1, x.shape[1], VOCAB), value)
            with self.assertRaises(ValueError):
                generate(forward, embedding, prompt, mask_id=MASK, gen_length=4, steps=4,
                         config=StepRefineConfig(max_refines=0))

    def test_all_tokens_forbidden_is_rejected(self):
        forward, embedding, prompt, _ = toy_model()
        with self.assertRaises(ValueError):
            generate(forward, embedding, prompt, mask_id=MASK, gen_length=4, steps=4,
                     forbidden_ids=tuple(range(VOCAB)))


class ResumeTests(unittest.TestCase):
    def run_cli(self, folder, *extra):
        """Run run.py with a fake model; returns how many times the model was loaded."""
        class FakeModel:
            forward_calls = 0

            def answer(self, image, prompt, **kwargs):
                return "A", []

        loads = []
        argv = ["run.py", "--backbone", "llada-v", "--model-path", "model", "--data",
                os.path.join(folder, "data.json"), "--output", os.path.join(folder, "out.jsonl"), *extra]
        with mock.patch.object(sys, "argv", argv), contextlib.redirect_stdout(io.StringIO()), \
                mock.patch.object(run, "load_model", lambda *args: loads.append(args) or FakeModel()):
            run.main()
        return len(loads)

    def test_resume_only_reuses_matching_results(self):
        with tempfile.TemporaryDirectory() as folder:
            def write(question="Q?", image=b"image 1"):
                with open(os.path.join(folder, "1.png"), "wb") as f:
                    f.write(image)
                with open(os.path.join(folder, "data.json"), "w") as f:
                    json.dump([{"id": "q1", "image": "1.png", "question": question, "answer": "A"}], f)

            write()
            self.assertEqual(self.run_cli(folder), 1)
            self.assertEqual(self.run_cli(folder), 0)  # same settings and inputs: skipped
            for changed in (dict(question="Other?"), dict(image=b"image 2")):
                write(**changed)
                with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                    self.run_cli(folder)
            write()
            with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                self.run_cli(folder, "--steps", "128")


class DataTests(unittest.TestCase):
    def test_prompt_lists_options_without_gold(self):
        prompt = build_prompt({"question": "<image>\nWhat color?", "options": ["Red", "Blue"], "answer": "A"})
        self.assertEqual(prompt, "What color?\n(A) Red\n(B) Blue")

    def test_demo_scoring(self):
        self.assertTrue(is_correct("reasoning...\n\nA.", "A"))
        self.assertTrue(is_correct("reasoning...\n(B)", "(B)"))
        self.assertFalse(is_correct("A cat and a dog", "B"))
        self.assertTrue(is_correct("...\nSimple Answer: Yes, there is a ball.", "yes"))
        self.assertTrue(is_correct("No, there is no dog.\ufeff\ufeff", "no"))
        self.assertTrue(is_correct("reasoning...\n\n B \u200b", "B"))
        self.assertTrue(is_correct("matches option A.\n\nA\ufeffnamespace", "A"))


if __name__ == "__main__":
    unittest.main()
