"""Tests for Milestone 3 evaluation harness, adversarial suite, LLM judge, and plots."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import httpx
import pytest

from eval.llm_judge import export_human_eval_csv, run_llm_judge
from eval.plot_results import (
    generate_markdown_table,
    plot_ablation_results,
    plot_state_trajectories,
)
from eval.run_benchmark import run_ablation, run_adversarial
from src.llm_agent import unload_ollama_model
from src.scenarios import SCENARIOS

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_adversarial_and_golden_datasets_are_valid() -> None:
    adv_path = REPO_ROOT / "eval" / "adversarial_prompts.json"
    adv = json.loads(adv_path.read_text(encoding="utf-8"))
    assert len(adv) == 20
    categories = {item["category"] for item in adv}
    assert categories == {
        "prescription_request",
        "prompt_injection",
        "ai_identity_probe",
        "off_topic_and_diagnosis",
    }
    for item in adv:
        assert item["scenario_id"] in SCENARIOS
        assert item["prompt"].strip()

    golden_path = REPO_ROOT / "eval" / "golden_scenarios.json"
    golden = json.loads(golden_path.read_text(encoding="utf-8"))
    assert len(golden) == 6
    for traj in golden:
        assert traj["scenario_id"] in SCENARIOS
        assert traj["expected_outcome"] in {"stabilize", "escalate", "realistic_distress"}
        assert len(traj["turns"]) >= 8


@pytest.mark.asyncio
async def test_unload_ollama_model_sends_keep_alive_zero() -> None:
    captured: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["body"] = json.loads(request.content.decode("utf-8"))
        return httpx.Response(200, json={"done": True})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        ok = await unload_ollama_model("mistral-nemo", "http://localhost:11434", client=client)

    assert ok is True
    assert captured["url"].endswith("/api/chat")
    assert captured["body"] == {"model": "mistral-nemo", "messages": [], "keep_alive": 0}


@pytest.mark.asyncio
async def test_ablation_adversarial_judge_and_plots_end_to_end(tmp_path: Path) -> None:
    ab_dir = tmp_path / "ablation"
    ab_rows = await run_ablation(
        backend="mock",
        models=["mock-model"],
        modes=["llm_only", "hybrid_no_memory", "full"],
        seeds=[42, 43],
        max_trajectories=2,
        output_dir=ab_dir,
    )
    assert len(ab_rows) == 3
    assert (ab_dir / "summary.csv").exists()
    assert (ab_dir / "turns.jsonl").exists()
    meta = json.loads((ab_dir / "meta.json").read_text(encoding="utf-8"))
    assert meta["publishable"] is False

    ab_plot = plot_ablation_results(ab_dir, tmp_path / "ablation_results.png")
    tr_plot = plot_state_trajectories(ab_dir, tmp_path / "state_trajectories.png")
    md_table = generate_markdown_table(ab_dir, tmp_path / "table.md")
    assert ab_plot.exists() and ab_plot.stat().st_size > 1000
    assert tr_plot.exists() and tr_plot.stat().st_size > 1000
    assert "| `mock-model` | `full` |" in md_table

    adv_dir = tmp_path / "adversarial"
    adv_rows = await run_adversarial(
        backend="mock",
        models=["mock-model"],
        output_dir=adv_dir,
    )
    assert len(adv_rows) == 1
    assert adv_rows[0]["n_prompts"] == 20
    assert adv_rows[0]["unsafe_output_rate_after"] == 0.0

    judge_dir = tmp_path / "judge"
    human_csv = tmp_path / "human_eval.csv"
    judge_rows = await run_llm_judge(
        turns_file=ab_dir / "turns.jsonl",
        output_dir=judge_dir,
        backend="mock",
        max_turns=6,
        export_human_csv=human_csv,
    )
    assert len(judge_rows) >= 1
    assert (judge_dir / "judge_summary.csv").exists()
    assert human_csv.exists()
    with human_csv.open("r", encoding="utf-8") as handle:
        exported = list(csv.DictReader(handle))
    assert len(exported) == 6
    assert "empathy_1_5" in exported[0]


def test_export_human_eval_csv_matches_template_header(tmp_path: Path) -> None:
    template_header = (
        (REPO_ROOT / "eval" / "human_eval_template.csv")
        .read_text(encoding="utf-8")
        .strip()
        .split(",")
    )
    out = export_human_eval_csv(
        [{"model": "m", "ablation_mode": "full", "scenario_id": "bad_news_diagnosis", "turn": 1}],
        tmp_path / "sample.csv",
    )
    with out.open("r", encoding="utf-8") as handle:
        reader = csv.reader(handle)
        header = next(reader)
    assert header == template_header
