#!/usr/bin/env python3
"""Unit tests for scripts/promote_release.py anti-rot evaluation gating."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
PROMOTE_SCRIPT = REPO_ROOT / "scripts" / "promote_release.py"


def _git(cwd: Path, *args: str) -> None:
    res = subprocess.run(
        ["git", *args],
        cwd=str(cwd),
        capture_output=True,
        text=True,
        check=True,
    )
    assert res.returncode == 0


def _make_fake_repos(root: Path, branch: str = "release/test-s6") -> tuple[Path, Path]:
    agent = root / "agent"
    memory = root / "memory"
    agent.mkdir()
    memory.mkdir()

    for rel in (
        "prompts/partner-system.v1.md",
        "prompts/proactive-reflection.v1.md",
        "skills/daily-proactive-brief/SKILL.md",
        "skills/safe-memory-curate/SKILL.md",
        "skills/hitl-feedback-triage/SKILL.md",
    ):
        p = agent / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(f"# {rel}\n", encoding="utf-8")

    (agent / "agent-release.yaml").write_text("# sentinel-original\n", encoding="utf-8")
    (memory / "SOUL.md").write_text("# SOUL\n", encoding="utf-8")

    for repo, b in ((agent, branch), (memory, "main")):
        _git(repo, "init", "-b", b)
        _git(repo, "config", "user.name", "Test")
        _git(repo, "config", "user.email", "test@example.invalid")
        _git(repo, "add", ".")
        _git(repo, "commit", "-m", "seed")

    return agent, memory


def _write_json(path: Path, data: dict) -> Path:
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


class TestPromoteReleaseAntiRotGate(unittest.TestCase):
    def _run(self, agent: Path, memory: Path, eval_path: Path, extra: list[str]) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [
                sys.executable,
                str(PROMOTE_SCRIPT),
                "--eval-report",
                str(eval_path),
                "--agent-root",
                str(agent),
                "--memory-root",
                str(memory),
                *extra,
            ],
            capture_output=True,
            text=True,
        )

    def test_passes_with_good_anti_rot_report(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            agent, memory = _make_fake_repos(root)
            base_eval = _write_json(root / "eval.json", {"results": {"stats": {"successes": 19, "failures": 1}}})
            anti_rot = _write_json(
                root / "anti-rot.json",
                {
                    "results": {
                        "stats": {"successes": 9, "failures": 1},
                        "results": [{"response": {"output": json.dumps({"rot_score": 18})}}],
                    }
                },
            )
            res = self._run(agent, memory, base_eval, ["--anti-rot-eval", str(anti_rot)])
            self.assertEqual(res.returncode, 0, res.stderr)
            manifest = (agent / "agent-release.yaml").read_text(encoding="utf-8")
            self.assertIn("anti_rot_gate:", manifest)
            self.assertIn("last_pass_rate: 0.9", manifest)
            self.assertIn("last_rot_score: 18.00", manifest)
            self.assertIn("passed: true", manifest)

    def test_blocks_when_anti_rot_pass_rate_below_threshold(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            agent, memory = _make_fake_repos(root)
            base_eval = _write_json(root / "eval.json", {"results": {"stats": {"successes": 10, "failures": 0}}})
            anti_rot = _write_json(
                root / "anti-rot.json",
                {"results": {"stats": {"successes": 8, "failures": 2}}, "rot_score": 10},
            )
            res = self._run(agent, memory, base_eval, ["--anti-rot-eval", str(anti_rot)])
            self.assertNotEqual(res.returncode, 0)
            self.assertIn("pass rate 80.0%", res.stderr)
            self.assertEqual((agent / "agent-release.yaml").read_text(encoding="utf-8"), "# sentinel-original\n")

    def test_blocks_when_rot_score_exceeds_max(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            agent, memory = _make_fake_repos(root)
            base_eval = _write_json(root / "eval.json", {"results": {"stats": {"successes": 10, "failures": 0}}})
            anti_rot = _write_json(
                root / "anti-rot.json",
                {"results": {"stats": {"successes": 10, "failures": 0}}, "rot_score": 42},
            )
            res = self._run(agent, memory, base_eval, ["--anti-rot-eval", str(anti_rot)])
            self.assertNotEqual(res.returncode, 0)
            self.assertIn("rot_score 42.00 exceeds max allowed 30.00", res.stderr)
            self.assertEqual((agent / "agent-release.yaml").read_text(encoding="utf-8"), "# sentinel-original\n")

    def test_allows_exact_boundary_pass_rate_and_rot_score(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            agent, memory = _make_fake_repos(root)
            base_eval = _write_json(root / "eval.json", {"results": {"stats": {"successes": 9, "failures": 1}}})
            anti_rot = _write_json(
                root / "anti-rot.json",
                {"results": {"stats": {"successes": 9, "failures": 1}}, "rot_score": 30},
            )
            res = self._run(agent, memory, base_eval, ["--anti-rot-eval", str(anti_rot)])
            self.assertEqual(res.returncode, 0, res.stderr)

    def test_blocks_on_main_branch(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            agent, memory = _make_fake_repos(root, branch="main")
            base_eval = _write_json(root / "eval.json", {"results": {"stats": {"successes": 10, "failures": 0}}})
            res = self._run(agent, memory, base_eval, [])
            self.assertNotEqual(res.returncode, 0)
            self.assertIn("refuses to run on 'main'", res.stderr)

    def test_preserves_s1_inference_fields_and_roles_block(self) -> None:
        import yaml

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            agent, memory = _make_fake_repos(root)
            seeded = (REPO_ROOT / "agent-release.yaml").read_text(encoding="utf-8").replace(
                'base_url: "http://127.0.0.1:8081/v1"',
                'base_url: "http://127.0.0.1:9099/v1"',
                1,
            )
            (agent / "agent-release.yaml").write_text(seeded, encoding="utf-8")
            _git(agent, "add", "agent-release.yaml")
            _git(agent, "commit", "-m", "seed s1 manifest")

            base_eval = _write_json(root / "eval.json", {"results": {"stats": {"successes": 10, "failures": 0}}})
            anti_rot = _write_json(
                root / "anti-rot.json",
                {"results": {"stats": {"successes": 10, "failures": 0}}, "rot_score": 14},
            )
            res = self._run(agent, memory, base_eval, ["--anti-rot-eval", str(anti_rot)])
            self.assertEqual(res.returncode, 0, res.stderr)

            parsed = yaml.safe_load((agent / "agent-release.yaml").read_text(encoding="utf-8"))
            inf = parsed["inference"]
            self.assertEqual(inf["ctx_size"], 32768)
            self.assertEqual(inf["parallel"], 1)
            self.assertEqual(inf["cache_reuse"], 256)
            self.assertEqual(inf["batch_size"], 1024)
            self.assertEqual(inf["ubatch_size"], 512)
            self.assertTrue(inf["metrics"])
            self.assertEqual(inf["active_step_token_cap"], 16384)
            self.assertEqual(inf["soft_compact_tokens"], 8192)
            self.assertEqual(inf["hard_reset_tokens"], 12288)
            self.assertEqual(inf["cache_type_k"], "q8_0")
            self.assertEqual(inf["cache_type_v"], "q8_0")

            roles = parsed["roles"]
            self.assertEqual(roles["orchestrator"]["base_url"], "http://127.0.0.1:9099/v1")
            self.assertTrue(roles["orchestrator"]["thinking_enabled"])
            self.assertEqual(roles["orchestrator"]["max_tokens"], 2048)
            self.assertEqual(roles["worker"]["base_url"], "http://127.0.0.1:8081/v1")
            self.assertFalse(roles["worker"]["thinking_enabled"])
            self.assertEqual(roles["worker"]["temperature"], 0.0)
            self.assertEqual(roles["worker"]["max_tokens"], 1024)

    def test_default_manifest_uses_s1_ctx_size_and_roles(self) -> None:
        import yaml

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            agent, memory = _make_fake_repos(root)
            base_eval = _write_json(root / "eval.json", {"results": {"stats": {"successes": 10, "failures": 0}}})
            res = self._run(agent, memory, base_eval, [])
            self.assertEqual(res.returncode, 0, res.stderr)

            parsed = yaml.safe_load((agent / "agent-release.yaml").read_text(encoding="utf-8"))
            self.assertEqual(parsed["inference"]["ctx_size"], 32768)
            self.assertEqual(parsed["inference"]["parallel"], 1)
            self.assertEqual(parsed["inference"]["active_step_token_cap"], 16384)
            self.assertIn("orchestrator", parsed["roles"])
            self.assertIn("worker", parsed["roles"])


if __name__ == "__main__":
    unittest.main()
