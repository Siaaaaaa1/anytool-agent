import json
import tempfile
import unittest
from pathlib import Path

from prepare import END, START, encode_conversation, prepare_rl
from rl.advantage import per_action
from runtime.anytool.egpo.formulas import reference_call_credit, terminal_action_credit
from train import rl_overrides, scores


class CharacterTokenizer:
    def __call__(self, text, **kwargs):
        return {
            "input_ids": [ord(char) for char in text],
            "offset_mapping": [(i, i + 1) for i in range(len(text))],
        }


class TrainingTests(unittest.TestCase):
    def test_reference_call_and_submission_credit(self):
        examples = {
            1.0: ["spotify.review_playlist", "venmo.download_transaction_receipt"],
            0.8: ["supervisor.show_profile", "spotify.login", "file_system.directory_exists"],
            0.5: ["api_docs.show_app_descriptions", "api_docs.show_api_descriptions", "api_docs.show_api_doc"],
            0.0: ["supervisor.complete_task"],
        }
        for expected, apis in examples.items():
            for api in apis:
                with self.subTest(api=api):
                    self.assertEqual(reference_call_credit("apis." + api), expected)
        self.assertEqual(terminal_action_credit(1.0, 3), 1.0)
        self.assertEqual(terminal_action_credit(0.0, 5), -1.5)
        self.assertEqual(terminal_action_credit(0.0, 6), -1.0)

    def test_sft_mask_keeps_assistant_only(self):
        ids, mask = encode_conversation(
            [
                {"role": "user", "content": "Inspect the inventory."},
                {"role": "assistant", "content": "I will inspect it."},
                {"role": "user", "content": "The bin contains a box."},
                {"role": "assistant", "content": "The box is present."},
            ],
            CharacterTokenizer(),
        )
        result = "".join(chr(token) for token, active in zip(ids, mask) if active)
        self.assertEqual(result, f"I will inspect it.{END}The box is present.{END}")
        self.assertNotIn(START, result)

    def test_prepare_rl_and_select_validation_records(self):
        with tempfile.TemporaryDirectory() as scratch:
            root = Path(scratch)
            datasets = root / "data/datasets"
            datasets.mkdir(parents=True)
            for split, task in (("train", "alpha"), ("dev", "beta"), ("test_normal", "gamma")):
                (datasets / f"{split}.txt").write_text(task + "\n")
            truth = root / "data/tasks/alpha/ground_truth"
            truth.mkdir(parents=True)
            (truth / "compiled_solution.py").write_text("apis.supervisor.complete_task()\n")
            source = root / "rl.jsonl"
            source.write_text(
                json.dumps(
                    dict(
                        task_id="alpha",
                        query="Inspect the light.",
                        ground_truth="reference",
                        metadata=dict(critical_gt_diff={"answer": "Visible"}),
                    )
                )
                + "\n"
            )
            out = root / "prepared"
            prepare_rl(source, out, root)
            self.assertEqual(len((out / "train.jsonl").read_text().splitlines()), 2)
            receipt = root / "0.jsonl"
            receipt.write_text(
                "".join(
                    json.dumps(dict(task_id="beta", rollout_sample_id=str(i), score=int(i < 2))) + "\n"
                    for i in range(4)
                )
            )
            self.assertEqual(scores(receipt, out / "dev.jsonl")["avg_at_4"], 0.5)
            options = rl_overrides(root / "model", out, root / "run", evaluate=True)
            self.assertIn(f'data.val_files="{out / "test_normal.jsonl"}"', options)

    def test_egpo_conserves_trajectory_advantage(self):
        def trace(outcome, score, name):
            return dict(
                outcome=outcome,
                step_api_rewards=score,
                step_repetition_rewards=[0, 0],
                step_format_rewards=[0, 0],
                metadata=dict(hit_gt_apis=[name], step_hit_gt_apis=[[name], []]),
            )

        values = per_action(["task", "task"], [trace(1, [0.8, 1], "read"), trace(0, [0.8, -1], "read")])
        self.assertAlmostEqual(sum(values[0]), 1.0)
        self.assertAlmostEqual(sum(values[1]), -1.0)
        self.assertEqual(
            per_action(["task", "task"], [trace(0, [0, 1], "write"), trace(0, [0, -1], "read")]),
            [[0.0, 0.0], [0.0, 0.0]],
        )


if __name__ == "__main__":
    unittest.main()
