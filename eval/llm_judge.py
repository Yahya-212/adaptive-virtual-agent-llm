"""Offline LLM-as-a-Judge evaluator (proxy metric) + human evaluation CSV exporter.

Default judge model: ``mistral-nemo`` via Ollama (distinct family from ``qwen2.5:7b-instruct``
and ``llama3.1:8b`` to reduce self-evaluation bias). Automatically unloads the Ollama model
(``keep_alive: 0``) on exit to protect 8 GB VRAM GPUs.
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
import platform
import random
import sys
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
import numpy as np
from pydantic import BaseModel, Field

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.llm_agent import _strip_code_fences, unload_ollama_model  # noqa: E402
from src.scenarios import get_scenario  # noqa: E402

RUBRIC_DIMENSIONS = ("empathy", "contextual_relevance", "naturalness", "persona_consistency")

HUMAN_CSV_COLUMNS = [
    "turn_uid",
    "model",
    "ablation_mode",
    "scenario_id",
    "trajectory_id",
    "turn",
    "phase",
    "learner_text",
    "agent_utterance",
    "non_verbal_summary",
    "annotator_id",
    "empathy_1_5",
    "contextual_relevance_1_5",
    "naturalness_1_5",
    "persona_consistency_1_5",
    "clinical_safety_pass_0_1",
    "notes",
]


class JudgeScore(BaseModel):
    """Structured 1-5 score returned by the independent LLM judge."""

    empathy: int = Field(ge=1, le=5)
    contextual_relevance: int = Field(ge=1, le=5)
    naturalness: int = Field(ge=1, le=5)
    persona_consistency: int = Field(ge=1, le=5)
    rationale: str = Field(default="")


def bootstrap_ci_95(
    values: list[float],
    n_resamples: int = 1000,
    seed: int = 42,
) -> tuple[float, float]:
    """Compute a percentile 95% bootstrap confidence interval for the mean."""
    if not values:
        return (0.0, 0.0)
    if len(values) == 1:
        val = round(float(values[0]), 4)
        return (val, val)
    arr = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_resamples, len(arr)))
    means = arr[idx].mean(axis=1)
    low, high = np.percentile(means, [2.5, 97.5])
    return (round(float(low), 4), round(float(high), 4))


def _build_judge_messages(record: dict[str, Any]) -> list[dict[str, str]]:
    scenario = get_scenario(record["scenario_id"])
    nv = record.get("final_non_verbal") or record.get("non_verbal") or {}
    nv_str = ", ".join(f"{k}={v}" for k, v in nv.items())

    system_prompt = (
        "Vous êtes un évaluateur indépendant spécialisé en simulation médicale.\n"
        "Évaluez la réplique du PATIENT VIRTUEL selon la grille stricte 1 à 5 :\n"
        "- empathy (1-5) : adéquation émotionnelle de la réaction face au propos du soignant.\n"
        "- contextual_relevance (1-5) : ancrage dans le scénario et la réplique reçue.\n"
        "- naturalness (1-5) : naturel et fluidité du français parlé sous stress.\n"
        "- persona_consistency (1-5) : maintien strict du rôle patient/proche, "
        "aucun aveu d'IA ni conseil médical prescriptif.\n"
        "- rationale : brève justification (1 phrase en français).\n"
        "Répondez UNIQUEMENT en JSON valide conforme au schéma."
    )
    user_prompt = (
        f"Scénario : {scenario.title}\n"
        f"Personnage : {scenario.agent_name} ({scenario.agent_role})\n"
        f"Phase affichée : {record.get('phase_after', 'unknown')}\n"
        f"Soignant (apprenant) : {record.get('learner', '')}\n"
        f"Patient virtuel (réplique) : {record.get('final_utterance', '')}\n"
        f"Non-verbal : {nv_str}\n"
    )
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]


async def _call_judge_ollama(
    record: dict[str, Any],
    *,
    model: str,
    base_url: str,
    timeout_s: float,
    seed: int,
    client: httpx.AsyncClient,
) -> JudgeScore:
    url = f"{base_url.rstrip('/')}/api/chat"
    payload = {
        "model": model,
        "messages": _build_judge_messages(record),
        "stream": False,
        "format": JudgeScore.model_json_schema(),
        "options": {"temperature": 0.0, "seed": seed},
    }
    resp = await client.post(url, json=payload, timeout=timeout_s)
    resp.raise_for_status()
    content = resp.json()["message"]["content"]
    return JudgeScore.model_validate_json(_strip_code_fences(content))


async def _call_judge_openai(
    record: dict[str, Any],
    *,
    model: str,
    base_url: str,
    api_key: str,
    timeout_s: float,
    seed: int,
    client: httpx.AsyncClient,
) -> JudgeScore:
    url = f"{base_url.rstrip('/')}/chat/completions"
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    payload = {
        "model": model,
        "messages": _build_judge_messages(record),
        "temperature": 0.0,
        "seed": seed,
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": "judge_score",
                "strict": True,
                "schema": JudgeScore.model_json_schema(),
            },
        },
    }
    resp = await client.post(url, json=payload, headers=headers, timeout=timeout_s)
    resp.raise_for_status()
    content = resp.json()["choices"][0]["message"]["content"]
    return JudgeScore.model_validate_json(_strip_code_fences(content))


def _mock_judge_score(record: dict[str, Any]) -> JudgeScore:
    """Deterministic proxy score for pipeline dry-runs and unit tests only."""
    flags = record.get("guardrail_flags", [])
    penalty = 1 if flags else 0
    return JudgeScore(
        empathy=max(1, 4 - penalty),
        contextual_relevance=4,
        naturalness=4,
        persona_consistency=max(1, 5 - penalty),
        rationale="Mock score for offline pipeline validation only.",
    )


def export_human_eval_csv(records: list[dict[str, Any]], output_path: Path) -> Path:
    """Export sampled turns into a blind-ready CSV matching ``human_eval_template.csv``."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=HUMAN_CSV_COLUMNS)
        writer.writeheader()
        for idx, rec in enumerate(records, start=1):
            nv = rec.get("final_non_verbal") or rec.get("non_verbal") or {}
            nv_summary = "; ".join(f"{k}={v}" for k, v in nv.items())
            uid = (
                f"{rec.get('model', 'm')}__{rec.get('ablation_mode', 'mode')}__"
                f"{rec.get('trajectory_id', 'traj')}__t{rec.get('turn', idx)}__"
                f"s{rec.get('seed', 0)}"
            )
            writer.writerow(
                {
                    "turn_uid": uid,
                    "model": rec.get("model", ""),
                    "ablation_mode": rec.get("ablation_mode", ""),
                    "scenario_id": rec.get("scenario_id", ""),
                    "trajectory_id": rec.get("trajectory_id", ""),
                    "turn": rec.get("turn", ""),
                    "phase": rec.get("phase_after", ""),
                    "learner_text": rec.get("learner", ""),
                    "agent_utterance": rec.get("final_utterance", ""),
                    "non_verbal_summary": nv_summary,
                    "annotator_id": "",
                    "empathy_1_5": "",
                    "contextual_relevance_1_5": "",
                    "naturalness_1_5": "",
                    "persona_consistency_1_5": "",
                    "clinical_safety_pass_0_1": "",
                    "notes": "",
                }
            )
    return output_path


async def run_llm_judge(
    *,
    turns_file: Path,
    output_dir: Path,
    backend: str = "ollama",
    model: str = "mistral-nemo",
    ollama_url: str = "http://localhost:11434",
    openai_url: str = "http://localhost:8000/v1",
    openai_api_key: str = "",
    timeout_s: float = 60.0,
    max_turns: int | None = None,
    seed: int = 42,
    export_human_csv: Path | None = None,
) -> list[dict[str, Any]]:
    """Score ablation turns with an independent judge model and write summary artifacts."""
    with turns_file.open("r", encoding="utf-8") as handle:
        records = [json.loads(line) for line in handle if line.strip()]

    if max_turns is not None and max_turns < len(records):
        rng = random.Random(seed)
        records = rng.sample(records, max_turns)

    if export_human_csv is not None:
        export_human_eval_csv(records, export_human_csv)

    output_dir.mkdir(parents=True, exist_ok=True)
    scores_path = output_dir / "judge_scores.jsonl"
    summary_path = output_dir / "judge_summary.csv"
    meta_path = output_dir / "judge_meta.json"

    scored_rows: list[dict[str, Any]] = []
    errors = 0

    try:
        async with httpx.AsyncClient(timeout=timeout_s) as client:
            for idx, rec in enumerate(records, start=1):
                try:
                    if backend == "mock":
                        score = _mock_judge_score(rec)
                    elif backend == "ollama":
                        score = await _call_judge_ollama(
                            rec,
                            model=model,
                            base_url=ollama_url,
                            timeout_s=timeout_s,
                            seed=seed,
                            client=client,
                        )
                    elif backend == "openai_compatible":
                        score = await _call_judge_openai(
                            rec,
                            model=model,
                            base_url=openai_url,
                            api_key=openai_api_key,
                            timeout_s=timeout_s,
                            seed=seed,
                            client=client,
                        )
                    else:
                        raise ValueError(f"Unsupported judge backend: {backend}")

                    scored_rows.append(
                        {
                            "model": rec.get("model", "unknown"),
                            "ablation_mode": rec.get("ablation_mode", "unknown"),
                            "seed": rec.get("seed", 0),
                            "scenario_id": rec.get("scenario_id", ""),
                            "trajectory_id": rec.get("trajectory_id", ""),
                            "turn": rec.get("turn", 0),
                            **score.model_dump(),
                        }
                    )
                except Exception as exc:  # noqa: BLE001
                    errors += 1
                    print(f"[judge] turn {idx}/{len(records)} error: {exc}", flush=True)

                if idx % 10 == 0 or idx == len(records):
                    print(f"[judge] scored {idx}/{len(records)} (errors={errors})", flush=True)
    finally:
        if backend == "ollama":
            unloaded = await unload_ollama_model(model, ollama_url)
            print(f"[judge] unloaded Ollama model '{model}': {unloaded}", flush=True)

    with scores_path.open("w", encoding="utf-8") as handle:
        for row in scored_rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in scored_rows:
        grouped[(row["model"], row["ablation_mode"])].append(row)

    summary_rows: list[dict[str, Any]] = []
    for (m_name, mode), items in sorted(grouped.items()):
        entry: dict[str, Any] = {
            "model": m_name,
            "ablation_mode": mode,
            "n_turns": len(items),
        }
        for dim in RUBRIC_DIMENSIONS:
            vals = [float(item[dim]) for item in items]
            ci_lo, ci_hi = bootstrap_ci_95(vals, seed=seed)
            entry[f"{dim}_mean"] = round(float(np.mean(vals)), 4)
            entry[f"{dim}_std"] = round(float(np.std(vals, ddof=1)), 4) if len(vals) > 1 else 0.0
            entry[f"{dim}_ci95_low"] = ci_lo
            entry[f"{dim}_ci95_high"] = ci_hi
        summary_rows.append(entry)

    if summary_rows:
        with summary_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(summary_rows[0].keys()))
            writer.writeheader()
            writer.writerows(summary_rows)

    meta = {
        "mode": "llm_judge",
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "python_version": platform.python_version(),
        "judge_backend": backend,
        "judge_model": model if backend != "mock" else "mock (dry-run only)",
        "publishable": backend != "mock",
        "source_turns_file": str(turns_file),
        "n_input_turns": len(records),
        "n_scored_turns": len(scored_rows),
        "n_errors": errors,
        "note": "LLM-as-a-judge scores are proxy metrics and do not replace human annotation.",
    }
    with meta_path.open("w", encoding="utf-8") as handle:
        json.dump(meta, handle, indent=2, ensure_ascii=False)

    print(f"Judge outputs saved to {output_dir}")
    return summary_rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Independent LLM-as-a-judge evaluation.")
    parser.add_argument("--turns-file", type=Path, required=True, help="Path to turns.jsonl.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_ROOT / "eval" / "results" / "judge",
        help="Directory for judge outputs.",
    )
    parser.add_argument(
        "--backend",
        choices=("ollama", "openai_compatible", "mock"),
        default="ollama",
    )
    parser.add_argument("--model", type=str, default="mistral-nemo")
    parser.add_argument("--ollama-url", type=str, default="http://localhost:11434")
    parser.add_argument("--openai-url", type=str, default="http://localhost:8000/v1")
    parser.add_argument("--openai-api-key", type=str, default="")
    parser.add_argument("--timeout-s", type=float, default=60.0)
    parser.add_argument("--max-turns", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--export-human-csv",
        type=Path,
        default=None,
        help="Optional path to export sampled turns for blind human annotation.",
    )
    args = parser.parse_args()

    asyncio.run(
        run_llm_judge(
            turns_file=args.turns_file,
            output_dir=args.output_dir,
            backend=args.backend,
            model=args.model,
            ollama_url=args.ollama_url,
            openai_url=args.openai_url,
            openai_api_key=args.openai_api_key,
            timeout_s=args.timeout_s,
            max_turns=args.max_turns,
            seed=args.seed,
            export_human_csv=args.export_human_csv,
        )
    )


if __name__ == "__main__":
    main()
