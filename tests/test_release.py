"""Fast checks for the public training, generation and evaluation entry points."""

import io
import json
import re
import sys
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import inputs
import train
from prepare import encode_conversation, prepare_rl
from resources.unpack import FILES, verify_files
from rl.advantage import per_action
from runtime.scripts.datagen import paper_loop as generation

# isort: split
# The generator adds the runtime directory to the module search path.
from agentevolver.module.task_manager._aw_directives import APPWORLD_THINK_DIRECTIVE, rollout_messages
from agentevolver.module.task_manager.datagen.api_catalog import ApiCatalog
from agentevolver.module.task_manager.datagen.llm_verify import parse_reward, verify_task
from agentevolver.module.task_manager.datagen.trajectory_quality import check_appworld_trajectory


class GenerationTests(unittest.TestCase):
    def test_appworld_rollout_and_sft_share_one_directive(self):
        state = [dict(role="system", content="\nTools\n"), dict(role="user", content="Original task")]
        official = rollout_messages(state, None)
        synthetic = rollout_messages(state, "Synthetic task")
        self.assertEqual(official, generation.training_sft_messages(state, "Original task"))
        self.assertEqual(official[0]["content"], "Tools\n" + APPWORLD_THINK_DIRECTIVE.strip())
        self.assertEqual(rollout_messages(official, None), official)
        self.assertEqual(synthetic[0], official[0])
        self.assertEqual(synthetic[1]["content"], "Synthetic task")
        self.assertEqual(official[1]["content"], "Original task")
        self.assertEqual(state[0]["content"], "\nTools\n")
        self.assertEqual(state[1]["content"], "Original task")

    def test_verdict_requires_boolean_flags_and_bounded_integer_score(self):
        client = Mock()
        client.chat_with_retry.return_value = json.dumps(
            dict(solvable="false", unambiguous=True, faithful=True, score=101)
        )
        verdict = verify_task("Task", "code", {}, client=client)
        self.assertFalse(verdict["solvable"])
        self.assertTrue(verdict["faithful"])
        self.assertEqual(verdict["score"], 0)
        self.assertEqual(parse_reward("Reasoning.\n<reward>85</reward>"), 0.85)
        for value in ("nan", "-1", "100.1", "101", "0</reward><reward>99"):
            self.assertEqual(parse_reward(f"<reward>{value}</reward>"), 0)

    def test_reject_invalid_actions_and_comments_claiming_completion(self):
        with TemporaryDirectory() as directory:
            (Path(directory) / "supervisor.json").write_text('{"complete_task": {"method": "POST"}}')
            catalog = ApiCatalog(directory)
        action = "apis.supervisor.complete_task()"

        def check(code):
            return check_appworld_trajectory(
                [{"role": "assistant", "content": f"```python\n{code}\n```"}], catalog=catalog
            )

        self.assertTrue(check(action)["keep"])
        for invalid in (
            "# " + action,
            action + ")",
            action + "\n```\n```python\npass",
            "apis.unknown.x()\n" + action,
        ):
            self.assertFalse(check(invalid)["keep"])

    def test_rejected_demo_skips_reference_and_judge_calls(self):
        strategy = Mock()
        strategy.explore.return_value = [object()]
        with (
            patch.object(generation, "_screen_demo", return_value=(False, {}, [])),
            redirect_stdout(io.StringIO()),
        ):
            self.assertFalse(
                generation._run_expert("appworld", strategy, Mock(), "sample", None, None, None)
            )
        strategy.summarize.assert_not_called()

    def test_concurrent_resume_obeys_limits_and_deduplicates(self):
        key = generation._norm_query("Find my notes!")
        self.assertEqual(key, generation._norm_query("find  my notes"))
        self.addCleanup(generation._release, key)
        with TemporaryDirectory() as directory, ThreadPoolExecutor(max_workers=8) as pool:
            path = Path(directory) / "input.jsonl"
            path.write_text('{"i":-1}\n')
            self.assertEqual(sum(pool.map(generation._claim, [key] * 20)), 1)
            writes = pool.map(lambda i: generation._append(path, {"i": i}, 12), range(64))
            self.assertEqual(sum(writes), 11)
            rows = list(map(json.loads, path.read_text().splitlines()))
            self.assertEqual(len({r["i"] for r in rows}), 12)
            self.assertEqual(generation._count(path), len(rows))


class ReleaseTests(unittest.TestCase):
    def plan(self, *flags):
        stream = io.StringIO()
        with (
            patch.object(
                sys,
                "argv",
                ["train.py", "--appworld-root", "benchmark", "--out", "runs/example", "--dry-run", *flags],
            ),
            redirect_stdout(stream),
        ):
            train.main()
        return stream.getvalue()

    def test_fixed_default_and_explicit_paid_path(self):
        plan = self.plan("--base-model", "model")
        self.assertIn("inputs/sft", plan)
        self.assertIn("inputs/rl/train.jsonl", plan)
        self.assertNotIn("--with-catalog", plan)
        self.assertNotIn("counterexamples", plan)
        self.assertNotIn("paper_loop.py", plan)
        self.assertIn("dev.jsonl", plan)
        self.assertIn("test_normal.jsonl", plan)
        with self.assertRaises(SystemExit), redirect_stderr(io.StringIO()):
            self.plan("--base-model", "model", "--stage", "synthesize")
        fresh = self.plan("--base-model", "model", "--stage", "synthesize", "--regenerate")
        self.assertIn("paper_loop.py", fresh)
        self.assertIn("--with-catalog", fresh)
        self.assertNotIn("torch.distributed.run", fresh)

    def test_existing_checkpoint_bypasses_training(self):
        plan = self.plan("--stage", "evaluate", "--checkpoint", "policy")
        self.assertIn("trainer.val_only=true", plan)
        self.assertIn("test_normal.jsonl", plan)
        self.assertNotIn("torch.distributed.run", plan)
        self.assertNotIn("dev.jsonl", plan)

    def test_no_heldout_sandboxes_or_overlapping_splits(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            data = root / "data"
            (data / "datasets").mkdir(parents=True)
            gt = data / "tasks/a/ground_truth"
            gt.mkdir(parents=True)
            (gt / "solution.py").write_text("pass")
            for split, task in (("train", "a"), ("dev", "b"), ("test_normal", "c")):
                (data / "datasets" / (split + ".txt")).write_text(task)
            source = root / "sample.jsonl"
            source.write_text(json.dumps(dict(task_id="a", metadata=dict(env_sandbox_id="b"))))
            with self.assertRaisesRegex(ValueError, "outside"):
                prepare_rl(source, root / "invalid", root)
            (data / "datasets/dev.txt").write_text("a")
            with self.assertRaisesRegex(ValueError, "disjoint"):
                prepare_rl(source, root / "overlap", root)

    def test_reserved_delimiters_and_inconsistent_actions_fail_early(self):
        with self.assertRaises(ValueError):
            encode_conversation([dict(role="user", content="<|im_end|>")], None)
        with self.assertRaises(ValueError):
            per_action([], [{}])
        with self.assertRaisesRegex(ValueError, "lengths"):
            per_action(
                ["task"],
                [
                    dict(
                        outcome=1,
                        step_api_rewards=[1],
                        step_repetition_rewards=[],
                        step_format_rewards=[0],
                        metadata=dict(hit_gt_apis=[], step_hit_gt_apis=[[]]),
                    )
                ],
            )

    def test_evaluation_rejects_incomplete_or_duplicate_samples(self):
        with TemporaryDirectory() as directory:
            data = Path(directory) / "tasks"
            records = Path(directory) / "results"
            data.write_text(json.dumps({"appworld_task": json.dumps(dict(id="t"))}))
            for ids in (["a", "b", "c"], ["a", "b", "c", "c"]):
                records.write_text(
                    "\n".join(json.dumps(dict(task_id="t", rollout_sample_id=i, score=1)) for i in ids)
                )
                with self.assertRaises(ValueError):
                    train.scores(records, data)

    def test_distribution_has_only_three_data_files(self):
        examples = {p for p in FILES if p.endswith(".jsonl")}
        self.assertEqual(examples, {"sft/train.jsonl", "sft/validation.jsonl", "rl/train.jsonl"})
        other_names = {Path(p).name for p in FILES if p not in examples}
        self.assertEqual(other_names, {"LICENSE", "README_BEFORE_SHARING.md"})
        self.assertNotIn(inputs.BUNDLE.parent, inputs.CATALOG.parents)
        self.assertNotIn(inputs.BUNDLE.parent, inputs.COUNTEREXAMPLES.parents)
        self.assertEqual(inputs.digest(inputs.CATALOG), inputs.CATALOG_SHA256)
        self.assertEqual(inputs.digest(inputs.COUNTEREXAMPLES), inputs.COUNTEREXAMPLES_SHA256)

    def test_local_files_are_checked_on_reuse(self):
        with TemporaryDirectory() as directory:
            folder = Path(directory)
            data = folder / "train.jsonl"
            data.write_text("one record")
            with patch("resources.unpack.FILES", {"train.jsonl": inputs.digest(data)}):
                verify_files(folder)
                extra = folder / "unrelated.json"
                extra.write_text("{}")
                with self.assertRaises(ValueError):
                    verify_files(folder)
                extra.unlink()
                data.write_text("changed")
                with self.assertRaises(ValueError):
                    verify_files(folder)

    def test_bundle_digest_and_matching_instructions(self):
        self.assertEqual(inputs.digest(inputs.BUNDLE), inputs.BUNDLE_SHA256)

        def commands(file):
            return re.findall(r"```bash\n(.*?)```", (train.ROOT / file).read_text(), re.S)

        self.assertTrue(commands("README.md"))
        self.assertEqual(commands("README.md"), commands("README.zh-CN.md"))
        self.assertIn(
            (train.ROOT / "CITATION.bib").read_text().strip(), (train.ROOT / "docs/index.html").read_text()
        )


if __name__ == "__main__":
    unittest.main()
