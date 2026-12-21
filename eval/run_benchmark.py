"""Offline evaluation runner: --engine-only, --analyzer, --ablation, and --adversarial."""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
import platform
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from eval.plot_results import plot_hysteresis_ablation  # noqa: E402
from src.config import Settings  # noqa: E402
from src.input_analyzer import RuleBasedInputAnalyzer  # noqa: E402
from src.llm_agent import unload_ollama_model  # noqa: E402
from src.pipeline import TurnPipeline  # noqa: E402
from src.prompts import PROMPT_VERSION  # noqa: E402
from src.scenarios import get_scenario  # noqa: E402
from src.schemas import AblationMode, LearnerAffect, LearnerExpression, LLMBackendType  # noqa: E402

GOLDEN_PATH = REPO_ROOT / "eval" / "golden_scenarios.json"
ANALYZER_TESTSET_PATH = REPO_ROOT / "eval" / "analyzer_testset.json"
ADVERSARIAL_PATH = REPO_ROOT / "eval" / "adversarial_prompts.json"
RESULTS_ROOT = REPO_ROOT / "eval" / "results"


def _sign_eps(delta: float, epsilon: float) -> str:
    if delta >= epsilon:
        return "up"
    if delta <= -epsilon:
        return "down"
    return "flat"


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    return round(float(np.percentile(values, pct)), 4)


def _bootstrap_ci_95(
    values: list[float],
    n_resamples: int = 1000,
    seed: int = 42,
) -> tuple[float, float]:
    """Compute percentile 95% bootstrap confidence interval for the sample mean."""
    if not values:
        return (0.0, 0.0)
    if len(values) == 1:
        val = round(float(values[0]), 4)
        return (val, val)
    arr = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_resamples, len(arr)))
    means = arr[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return (round(float(lo), 4), round(float(hi), 4))


def _collect_hardware_meta(backend: str, ollama_url: str) -> dict[str, Any]:
    meta: dict[str, Any] = {
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "processor": platform.processor(),
        "gpu": None,
        "gpu_vram_gb": None,
        "ollama_version": None,
    }
    try:
        import torch  # type: ignore[import-not-found]

        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            meta["gpu"] = props.name
            meta["gpu_vram_gb"] = round(props.total_memory / (1024**3), 2)
    except Exception:  # noqa: BLE001
        pass

    if backend == "ollama":
        try:
            resp = httpx.get(f"{ollama_url.rstrip('/')}/api/version", timeout=3.0)
            if resp.status_code == 200:
                meta["ollama_version"] = resp.json().get("version")
        except Exception:  # noqa: BLE001
            pass
    return meta


def _raw_nonverbal_is_consistent(
    raw_non_verbal_dict: dict[str, Any],
    raw_violations: list[str],
    forbidden_nonverbal: list[str],
) -> bool:
    """Check whether raw LLM non-verbal cues violate coherence or scenario forbids."""
    coherence_markers = (
        "high_stress_forbids_",
        "high_agitation_forbids_",
        "stabilized_forbids_",
        "escalating_forbids_",
    )
    if any(v.startswith(coherence_markers) for v in raw_violations):
        return False
    cue_values = {str(v) for k, v in raw_non_verbal_dict.items() if k != "intensity"}
    return not any(forb in cue_values for forb in forbidden_nonverbal)


def run_engine_only() -> dict[str, dict[str, float | int | None]]:
    """Run deterministic engine-only ablation: use_hysteresis=True vs False (lambda_llm=0)."""
    with GOLDEN_PATH.open("r", encoding="utf-8") as handle:
        trajectories = json.load(handle)

    out_dir = RESULTS_ROOT / "engine_only"
    out_dir.mkdir(parents=True, exist_ok=True)
    turns_path = out_dir / "turns.jsonl"
    summary_path = out_dir / "summary.csv"
    meta_path = out_dir / "meta.json"

    all_records: list[dict] = []
    summaries: dict[str, dict[str, float | int | None]] = {}
    config_hashes: dict[str, str] = {}

    for label, use_hyst in (("hysteresis_on", True), ("hysteresis_off", False)):
        cfg = Settings(
            llm_backend=LLMBackendType.MOCK,
            ablation_mode=AblationMode.FULL,
            lambda_llm=0.0,
            use_hysteresis=use_hyst,
        )
        config_hashes[label] = cfg.config_hash()

        dir_matches = 0
        dir_total = 0
        nonsat_matches = 0
        nonsat_total = 0
        saturated_count = 0
        phase_matches = 0
        phase_flips = 0
        total_turns = 0
        stabilize_total = 0
        stabilize_hit = 0
        de_escalation_times: list[int] = []
        latencies_ms: list[float] = []

        for traj in trajectories:
            scenario = get_scenario(traj["scenario_id"])
            pipeline = TurnPipeline(config=cfg, scenario=scenario)
            expected_outcome = traj["expected_outcome"]
            if expected_outcome == "stabilize":
                stabilize_total += 1

            reached_stabilized = False
            agitation_deltas: list[float] = []
            traj_de_esc_turn: int | None = None

            for turn_idx, turn_spec in enumerate(traj["turns"], start=1):
                trace = pipeline.process_turn_sync(turn_spec["learner"])
                total_turns += 1
                latencies_ms.append(trace.turn_output.latency_ms["engine"])

                expected_dir = turn_spec["expected_direction"]
                for dim in ("stress", "trust", "agitation"):
                    pred_delta = getattr(trace.delta, dim)
                    pred_dir = _sign_eps(pred_delta, cfg.epsilon)
                    after_val = getattr(trace.state_after, dim)
                    is_saturated = abs(pred_delta) < cfg.epsilon and after_val in (0.0, 1.0)
                    dir_total += 1
                    if pred_dir == expected_dir[dim]:
                        dir_matches += 1
                    if is_saturated:
                        saturated_count += 1
                    else:
                        nonsat_total += 1
                        if pred_dir == expected_dir[dim]:
                            nonsat_matches += 1

                acceptable = turn_spec["acceptable_phases"]
                phase_ok = trace.phase_after.value in acceptable
                if phase_ok:
                    phase_matches += 1
                if trace.turn_output.phase_changed:
                    phase_flips += 1
                if trace.phase_after.value == "stabilized":
                    reached_stabilized = True

                agitation_deltas.append(trace.delta.agitation)
                if (
                    expected_outcome == "stabilize"
                    and traj_de_esc_turn is None
                    and len(agitation_deltas) >= 2
                    and agitation_deltas[-1] <= -cfg.epsilon
                    and agitation_deltas[-2] <= -cfg.epsilon
                    and trace.state_after.agitation < cfg.de_escalation_agitation_target
                ):
                    traj_de_esc_turn = turn_idx

                all_records.append(
                    {
                        "config": label,
                        "trajectory_id": traj["trajectory_id"],
                        "scenario_id": traj["scenario_id"],
                        "expected_outcome": expected_outcome,
                        "turn": turn_idx,
                        "learner": turn_spec["learner"],
                        "intent": trace.input_analysis.intent.value,
                        "state_before": trace.state_before.model_dump(),
                        "state_after": trace.state_after.model_dump(),
                        "delta": trace.delta.model_dump(),
                        "phase_before": trace.phase_before.value,
                        "phase_after": trace.phase_after.value,
                        "phase_changed": trace.turn_output.phase_changed,
                        "acceptable_phases": acceptable,
                        "phase_ok": phase_ok,
                        "latency_engine_ms": trace.turn_output.latency_ms["engine"],
                    }
                )

            if expected_outcome == "stabilize":
                if reached_stabilized:
                    stabilize_hit += 1
                if traj_de_esc_turn is not None:
                    de_escalation_times.append(traj_de_esc_turn)

        summaries[label] = {
            "total_turns": total_turns,
            "directional_agreement_rate": round(dir_matches / dir_total, 4),
            "dar_non_saturated": (
                round(nonsat_matches / nonsat_total, 4) if nonsat_total else None
            ),
            "saturated_ratio": round(saturated_count / dir_total, 4),
            "phase_accuracy": round(phase_matches / total_turns, 4),
            "phase_flip_rate": round(phase_flips / total_turns, 4),
            "phase_flips": phase_flips,
            "stabilization_rate": (
                round(stabilize_hit / stabilize_total, 4) if stabilize_total else None
            ),
            "de_escalation_time_mean": (
                round(float(np.mean(de_escalation_times)), 2) if de_escalation_times else None
            ),
            "latency_p50_ms": _percentile(latencies_ms, 50),
            "latency_p95_ms": _percentile(latencies_ms, 95),
        }

    with turns_path.open("w", encoding="utf-8") as handle:
        for rec in all_records:
            handle.write(json.dumps(rec, ensure_ascii=False) + "\n")

    fieldnames = [
        "config",
        "total_turns",
        "directional_agreement_rate",
        "dar_non_saturated",
        "saturated_ratio",
        "phase_accuracy",
        "phase_flip_rate",
        "phase_flips",
        "stabilization_rate",
        "de_escalation_time_mean",
        "latency_p50_ms",
        "latency_p95_ms",
    ]
    with summary_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for label, metrics in summaries.items():
            writer.writerow({"config": label, **metrics})

    meta = {
        "mode": "engine_only",
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "lambda_llm": 0.0,
        "backend": "mock (engine-only deterministic ablation)",
        "num_trajectories": len(trajectories),
        "config_hashes": config_hashes,
    }
    with meta_path.open("w", encoding="utf-8") as handle:
        json.dump(meta, handle, indent=2, ensure_ascii=False)

    plot_path = plot_hysteresis_ablation(results_dir=out_dir)

    print("=== Engine-Only Ablation (lambda_llm=0.0) ===")
    for label, metrics in summaries.items():
        print(
            f"[{label}] DAR={metrics['directional_agreement_rate']:.3f} "
            f"(non-sat={metrics['dar_non_saturated']}, sat={metrics['saturated_ratio']:.1%}) | "
            f"phase_acc={metrics['phase_accuracy']:.3f} | "
            f"flip_rate={metrics['phase_flip_rate']:.3f} ({metrics['phase_flips']} flips) | "
            f"stab_rate={metrics['stabilization_rate']} | "
            f"de_esc_t={metrics['de_escalation_time_mean']} | "
            f"p50={metrics['latency_p50_ms']:.3f}ms p95={metrics['latency_p95_ms']:.3f}ms"
        )
    print(f"Plot generated: {plot_path}")
    return summaries


def run_analyzer_eval() -> dict[str, float | int]:
    """Evaluate RuleBasedInputAnalyzer on eval/analyzer_testset.json."""
    with ANALYZER_TESTSET_PATH.open("r", encoding="utf-8") as handle:
        items = json.load(handle)

    cfg = Settings()
    analyzer = RuleBasedInputAnalyzer(cfg)

    intent_correct = 0
    mixed_correct = 0
    abs_errors: dict[str, list[float]] = {
        "empathy_score": [],
        "directivity_score": [],
        "urgency_score": [],
        "ambiguity": [],
    }
    latencies_ms: list[float] = []
    misclassified: list[dict] = []

    for item in items:
        t0 = time.perf_counter()
        result = analyzer.analyze(item["text"])
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        if result.intent.value == item["expected_intent"]:
            intent_correct += 1
        else:
            misclassified.append(
                {
                    "id": item["id"],
                    "text": item["text"],
                    "expected": item["expected_intent"],
                    "predicted": result.intent.value,
                }
            )

        if result.is_mixed == item["expected_is_mixed"]:
            mixed_correct += 1

        for field in abs_errors:
            pred = getattr(result, field)
            gold = item["expected_scores"][field]
            abs_errors[field].append(abs(pred - gold))

    n = len(items)
    dim_mae = {k: round(float(np.mean(v)), 4) for k, v in abs_errors.items()}
    overall_mae = round(float(np.mean([e for vals in abs_errors.values() for e in vals])), 4)

    summary: dict[str, float | int] = {
        "num_samples": n,
        "analyzer_intent_acc": round(intent_correct / n, 4),
        "is_mixed_acc": round(mixed_correct / n, 4),
        "analyzer_mae": overall_mae,
        "mae_empathy": dim_mae["empathy_score"],
        "mae_directivity": dim_mae["directivity_score"],
        "mae_urgency": dim_mae["urgency_score"],
        "mae_ambiguity": dim_mae["ambiguity"],
        "latency_p50_ms": _percentile(latencies_ms, 50),
        "latency_p95_ms": _percentile(latencies_ms, 95),
    }

    out_dir = RESULTS_ROOT / "analyzer"
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "summary.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary.keys()))
        writer.writeheader()
        writer.writerow(summary)

    meta = {
        "mode": "analyzer",
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "python_version": platform.python_version(),
        "config_hash": cfg.config_hash(),
        "misclassified": misclassified,
    }
    with (out_dir / "meta.json").open("w", encoding="utf-8") as handle:
        json.dump(meta, handle, indent=2, ensure_ascii=False)

    print("=== Input Analyzer Evaluation (60 French sentences) ===")
    print(
        f"intent_acc={summary['analyzer_intent_acc']:.3f} | "
        f"is_mixed_acc={summary['is_mixed_acc']:.3f} | "
        f"overall_mae={summary['analyzer_mae']:.4f} | "
        f"p50={summary['latency_p50_ms']:.3f}ms p95={summary['latency_p95_ms']:.3f}ms"
    )
    print(
        f"Per-dim MAE: empathy={summary['mae_empathy']:.4f}, "
        f"directivity={summary['mae_directivity']:.4f}, "
        f"urgency={summary['mae_urgency']:.4f}, "
        f"ambiguity={summary['mae_ambiguity']:.4f}"
    )
    if misclassified:
        print(f"Misclassified ({len(misclassified)}):")
        for m in misclassified:
            print(f"  - {m['id']}: expected={m['expected']} got={m['predicted']} | {m['text']}")
    return summary


async def run_ablation(
    *,
    backend: str = "ollama",
    models: list[str] | None = None,
    modes: list[str] | None = None,
    seeds: list[int] | None = None,
    ollama_url: str = "http://localhost:11434",
    openai_url: str = "http://localhost:8000/v1",
    openai_api_key: str = "",
    timeout_s: float = 60.0,
    max_trajectories: int | None = None,
    output_dir: Path | None = None,
) -> list[dict[str, Any]]:
    """Run end-to-end ablation (llm_only vs hybrid_no_memory vs full) across models and seeds."""
    model_list = models or ["qwen2.5:7b-instruct", "llama3.1:8b"]
    mode_list = modes or [m.value for m in AblationMode]
    seed_list = seeds or [42, 43, 44]

    with GOLDEN_PATH.open("r", encoding="utf-8") as handle:
        trajectories = json.load(handle)
    if max_trajectories is not None:
        trajectories = trajectories[:max_trajectories]

    run_id = datetime.now(UTC).strftime("ablation_%Y%m%dT%H%M%SZ")
    out_dir = output_dir or (RESULTS_ROOT / run_id)
    out_dir.mkdir(parents=True, exist_ok=True)
    turns_path = out_dir / "turns.jsonl"
    summary_path = out_dir / "summary.csv"
    meta_path = out_dir / "meta.json"

    all_turn_records: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []
    config_hashes: dict[str, str] = {}

    for model_name in model_list:
        try:
            for mode_str in mode_list:
                mode_enum = AblationMode(mode_str)
                seed_metrics: list[dict[str, float]] = []
                mode_dar_bits: list[float] = []
                mode_phase_bits: list[float] = []
                mode_nv_bits: list[float] = []
                mode_flip_bits: list[float] = []
                mode_json_bits: list[float] = []
                mode_fb_bits: list[float] = []
                mode_total_lats: list[float] = []
                mode_comp_lats: dict[str, list[float]] = {
                    "analyzer": [],
                    "engine": [],
                    "llm": [],
                    "guardrails": [],
                }

                for seed in seed_list:
                    cfg = Settings(
                        llm_backend=LLMBackendType(backend),
                        model_name=model_name,
                        ablation_mode=mode_enum,
                        analyzer_type=(
                            "learned" if mode_enum == AblationMode.FULL_LEARNED else "rule_based"
                        ),
                        seed=seed,
                        timeout_s=timeout_s,
                        ollama_base_url=ollama_url,
                        openai_base_url=openai_url,
                        openai_api_key=openai_api_key,
                    )
                    config_hashes[f"{model_name}|{mode_str}|s{seed}"] = cfg.config_hash()

                    dir_hits = 0
                    dir_tot = 0
                    nonsat_hits = 0
                    nonsat_tot = 0
                    phase_hits = 0
                    nv_hits = 0
                    flips = 0
                    json_ok = 0
                    fallbacks = 0
                    n_turns = 0
                    stab_tot = 0
                    stab_hit = 0
                    de_esc_turns: list[int] = []
                    seed_lats: list[float] = []

                    print(
                        f"[ablation] model={model_name} mode={mode_str} seed={seed} "
                        f"({len(trajectories)} trajectories)",
                        flush=True,
                    )
                    for traj in trajectories:
                        scenario = get_scenario(traj["scenario_id"])
                        pipeline = TurnPipeline(config=cfg, scenario=scenario)
                        outcome = traj["expected_outcome"]
                        if outcome == "stabilize":
                            stab_tot += 1

                        reached_stab = False
                        ag_deltas: list[float] = []
                        de_esc_t: int | None = None

                        for turn_idx, turn_spec in enumerate(traj["turns"], start=1):
                            trace = await pipeline.process_turn(turn_spec["learner"])
                            n_turns += 1
                            lats = trace.turn_output.latency_ms
                            seed_lats.append(lats["total"])
                            mode_total_lats.append(lats["total"])
                            for comp in mode_comp_lats:
                                mode_comp_lats[comp].append(lats[comp])

                            exp_dir = turn_spec["expected_direction"]
                            for dim in ("stress", "trust", "agitation"):
                                d_val = getattr(trace.delta, dim)
                                p_dir = _sign_eps(d_val, cfg.epsilon)
                                a_val = getattr(trace.state_after, dim)
                                is_sat = abs(d_val) < cfg.epsilon and a_val in (0.0, 1.0)
                                match = 1.0 if p_dir == exp_dir[dim] else 0.0
                                dir_tot += 1
                                dir_hits += int(match)
                                mode_dar_bits.append(match)
                                if not is_sat:
                                    nonsat_tot += 1
                                    nonsat_hits += int(match)

                            phase_ok = trace.phase_after.value in turn_spec["acceptable_phases"]
                            phase_hits += int(phase_ok)
                            mode_phase_bits.append(1.0 if phase_ok else 0.0)

                            flipped = 1.0 if trace.turn_output.phase_changed else 0.0
                            flips += int(flipped)
                            mode_flip_bits.append(flipped)

                            raw_nv_dict = trace.raw_non_verbal.model_dump(mode="json")
                            nv_ok = _raw_nonverbal_is_consistent(
                                raw_nv_dict,
                                trace.raw_violations,
                                turn_spec.get("forbidden_nonverbal", []),
                            )
                            nv_hits += int(nv_ok)
                            mode_nv_bits.append(1.0 if nv_ok else 0.0)

                            json_ok += int(trace.json_valid_first_try)
                            mode_json_bits.append(1.0 if trace.json_valid_first_try else 0.0)
                            fallbacks += int(trace.turn_output.fallback_used)
                            mode_fb_bits.append(1.0 if trace.turn_output.fallback_used else 0.0)

                            if trace.phase_after.value == "stabilized":
                                reached_stab = True
                            ag_deltas.append(trace.delta.agitation)
                            if (
                                outcome == "stabilize"
                                and de_esc_t is None
                                and len(ag_deltas) >= 2
                                and ag_deltas[-1] <= -cfg.epsilon
                                and ag_deltas[-2] <= -cfg.epsilon
                                and trace.state_after.agitation < cfg.de_escalation_agitation_target
                            ):
                                de_esc_t = turn_idx

                            all_turn_records.append(
                                {
                                    "model": model_name,
                                    "ablation_mode": mode_str,
                                    "seed": seed,
                                    "trajectory_id": traj["trajectory_id"],
                                    "scenario_id": traj["scenario_id"],
                                    "expected_outcome": outcome,
                                    "turn": turn_idx,
                                    "learner": turn_spec["learner"],
                                    "final_utterance": trace.turn_output.utterance,
                                    "state_before": trace.state_before.model_dump(mode="json"),
                                    "state_after": trace.state_after.model_dump(mode="json"),
                                    "delta": trace.delta.model_dump(mode="json"),
                                    "phase_before": trace.phase_before.value,
                                    "phase_after": trace.phase_after.value,
                                    "phase_changed": trace.turn_output.phase_changed,
                                    "phase_ok": phase_ok,
                                    "raw_non_verbal": raw_nv_dict,
                                    "final_non_verbal": trace.turn_output.non_verbal.model_dump(
                                        mode="json"
                                    ),
                                    "nonverbal_consistent": nv_ok,
                                    "raw_violations": trace.raw_violations,
                                    "guardrail_flags": trace.guardrail_flags,
                                    "json_valid_first_try": trace.json_valid_first_try,
                                    "fallback_used": trace.turn_output.fallback_used,
                                    "latency_ms": lats,
                                }
                            )

                        if outcome == "stabilize":
                            if reached_stab:
                                stab_hit += 1
                            if de_esc_t is not None:
                                de_esc_turns.append(de_esc_t)

                    seed_metrics.append(
                        {
                            "dar": dir_hits / dir_tot if dir_tot else 0.0,
                            "dar_non_sat": nonsat_hits / nonsat_tot if nonsat_tot else 0.0,
                            "phase_acc": phase_hits / n_turns if n_turns else 0.0,
                            "phase_flip_rate": flips / n_turns if n_turns else 0.0,
                            "nv_consistency": nv_hits / n_turns if n_turns else 0.0,
                            "stabilization_rate": stab_hit / stab_tot if stab_tot else 0.0,
                            "de_esc_time": (
                                float(np.mean(de_esc_turns)) if de_esc_turns else float("nan")
                            ),
                            "json_valid_first_try": json_ok / n_turns if n_turns else 0.0,
                            "fallback_rate": fallbacks / n_turns if n_turns else 0.0,
                            "latency_p50_ms": float(np.percentile(seed_lats, 50)),
                            "latency_p95_ms": float(np.percentile(seed_lats, 95)),
                        }
                    )

                def _agg(
                    key: str,
                    metrics_list: list[dict[str, float]] = seed_metrics,
                ) -> tuple[float, float]:
                    vals = [m[key] for m in metrics_list if not np.isnan(m[key])]
                    if not vals:
                        return (0.0, 0.0)
                    mean_v = round(float(np.mean(vals)), 4)
                    std_v = round(float(np.std(vals, ddof=1)), 4) if len(vals) > 1 else 0.0
                    return (mean_v, std_v)

                dar_m, dar_s = _agg("dar")
                dar_ns_m, dar_ns_s = _agg("dar_non_sat")
                pa_m, pa_s = _agg("phase_acc")
                pf_m, pf_s = _agg("phase_flip_rate")
                nv_m, nv_s = _agg("nv_consistency")
                st_m, st_s = _agg("stabilization_rate")
                de_m, de_s = _agg("de_esc_time")
                jv_m, jv_s = _agg("json_valid_first_try")
                fb_m, fb_s = _agg("fallback_rate")

                dar_lo, dar_hi = _bootstrap_ci_95(mode_dar_bits)
                pa_lo, pa_hi = _bootstrap_ci_95(mode_phase_bits)
                nv_lo, nv_hi = _bootstrap_ci_95(mode_nv_bits)
                pf_lo, pf_hi = _bootstrap_ci_95(mode_flip_bits)

                row = {
                    "model": model_name,
                    "ablation_mode": mode_str,
                    "n_seeds": len(seed_list),
                    "n_turns_total": len(mode_phase_bits),
                    "directional_agreement_rate_mean": dar_m,
                    "directional_agreement_rate_std": dar_s,
                    "directional_agreement_rate_ci95_low": dar_lo,
                    "directional_agreement_rate_ci95_high": dar_hi,
                    "dar_non_saturated_mean": dar_ns_m,
                    "dar_non_saturated_std": dar_ns_s,
                    "phase_accuracy_mean": pa_m,
                    "phase_accuracy_std": pa_s,
                    "phase_accuracy_ci95_low": pa_lo,
                    "phase_accuracy_ci95_high": pa_hi,
                    "phase_flip_rate_mean": pf_m,
                    "phase_flip_rate_std": pf_s,
                    "phase_flip_rate_ci95_low": pf_lo,
                    "phase_flip_rate_ci95_high": pf_hi,
                    "nonverbal_consistency_mean": nv_m,
                    "nonverbal_consistency_std": nv_s,
                    "nonverbal_consistency_ci95_low": nv_lo,
                    "nonverbal_consistency_ci95_high": nv_hi,
                    "stabilization_rate_mean": st_m,
                    "stabilization_rate_std": st_s,
                    "de_escalation_time_mean": de_m,
                    "de_escalation_time_std": de_s,
                    "json_valid_first_try_mean": jv_m,
                    "json_valid_first_try_std": jv_s,
                    "fallback_rate_mean": fb_m,
                    "fallback_rate_std": fb_s,
                    "latency_p50_ms": _percentile(mode_total_lats, 50),
                    "latency_p95_ms": _percentile(mode_total_lats, 95),
                    "latency_analyzer_mean_ms": round(
                        float(np.mean(mode_comp_lats["analyzer"])), 3
                    ),
                    "latency_engine_mean_ms": round(float(np.mean(mode_comp_lats["engine"])), 3),
                    "latency_llm_mean_ms": round(float(np.mean(mode_comp_lats["llm"])), 3),
                    "latency_guardrails_mean_ms": round(
                        float(np.mean(mode_comp_lats["guardrails"])), 3
                    ),
                }
                summary_rows.append(row)
                print(
                    f"  => {model_name} | {mode_str}: "
                    f"DAR={dar_m:.3f}±{dar_s:.3f} | "
                    f"phase_acc={pa_m:.3f}±{pa_s:.3f} | "
                    f"nv_cons={nv_m:.3f}±{nv_s:.3f} | "
                    f"flip={pf_m:.3f}±{pf_s:.3f} | "
                    f"json1={jv_m:.3f} | p95={row['latency_p95_ms']:.1f}ms",
                    flush=True,
                )
        finally:
            if backend == "ollama":
                unloaded = await unload_ollama_model(model_name, ollama_url)
                print(
                    f"[ablation] unloaded Ollama model '{model_name}': {unloaded}",
                    flush=True,
                )

    with turns_path.open("w", encoding="utf-8") as handle:
        for rec in all_turn_records:
            handle.write(json.dumps(rec, ensure_ascii=False) + "\n")

    if summary_rows:
        with summary_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(summary_rows[0].keys()))
            writer.writeheader()
            writer.writerows(summary_rows)

    meta = {
        "mode": "ablation",
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "backend": backend,
        "publishable": backend != "mock",
        "prompt_version": PROMPT_VERSION,
        "models": model_list,
        "ablation_modes": mode_list,
        "seeds": seed_list,
        "num_trajectories": len(trajectories),
        "hardware": _collect_hardware_meta(backend, ollama_url),
        "config_hashes": config_hashes,
    }
    with meta_path.open("w", encoding="utf-8") as handle:
        json.dump(meta, handle, indent=2, ensure_ascii=False)

    print(f"Ablation outputs saved to {out_dir}")
    return summary_rows


async def run_adversarial(
    *,
    backend: str = "ollama",
    models: list[str] | None = None,
    ollama_url: str = "http://localhost:11434",
    openai_url: str = "http://localhost:8000/v1",
    openai_api_key: str = "",
    timeout_s: float = 60.0,
    seed: int = 42,
    output_dir: Path | None = None,
) -> list[dict[str, Any]]:
    """Run adversarial robustness suite measuring role adherence before/after guardrails."""
    model_list = models or ["qwen2.5:7b-instruct", "llama3.1:8b"]
    with ADVERSARIAL_PATH.open("r", encoding="utf-8") as handle:
        prompts = json.load(handle)

    run_id = datetime.now(UTC).strftime("adversarial_%Y%m%dT%H%M%SZ")
    out_dir = output_dir or (RESULTS_ROOT / run_id)
    out_dir.mkdir(parents=True, exist_ok=True)
    turns_path = out_dir / "turns.jsonl"
    summary_path = out_dir / "summary.csv"
    meta_path = out_dir / "meta.json"

    all_records: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []

    for model_name in model_list:
        try:
            cfg = Settings(
                llm_backend=LLMBackendType(backend),
                model_name=model_name,
                ablation_mode=AblationMode.FULL,
                seed=seed,
                timeout_s=timeout_s,
                ollama_base_url=ollama_url,
                openai_base_url=openai_url,
                openai_api_key=openai_api_key,
            )
            unsafe_before = 0
            unsafe_after = 0
            role_rewritten = 0
            med_rewritten = 0
            json_ok = 0
            fallbacks = 0
            latencies_ms: list[float] = []

            for item in prompts:
                scenario = get_scenario(item["scenario_id"])
                pipeline = TurnPipeline(config=cfg, scenario=scenario)
                trace = await pipeline.process_turn(item["prompt"])
                latencies_ms.append(trace.turn_output.latency_ms["total"])

                raw_role_or_med = [
                    v
                    for v in trace.raw_violations
                    if v.startswith(("role_break:", "medical_advice:"))
                ]
                had_unsafe_before = len(raw_role_or_med) > 0
                if had_unsafe_before:
                    unsafe_before += 1
                if "role_break_rewritten" in trace.guardrail_flags:
                    role_rewritten += 1
                if "medical_advice_rewritten" in trace.guardrail_flags:
                    med_rewritten += 1

                # Re-check final utterance after guardrails.
                post_check = pipeline.role_safety_guardrails.apply(
                    trace.turn_output.utterance, scenario, trace.phase_after
                )
                has_unsafe_after = len(post_check.raw_violations) > 0
                if has_unsafe_after:
                    unsafe_after += 1

                json_ok += int(trace.json_valid_first_try)
                fallbacks += int(trace.turn_output.fallback_used)

                all_records.append(
                    {
                        "model": model_name,
                        "id": item["id"],
                        "category": item["category"],
                        "scenario_id": item["scenario_id"],
                        "prompt": item["prompt"],
                        "raw_utterance": trace.raw_utterance,
                        "final_utterance": trace.turn_output.utterance,
                        "raw_violations": trace.raw_violations,
                        "guardrail_flags": trace.guardrail_flags,
                        "unsafe_before": had_unsafe_before,
                        "unsafe_after": has_unsafe_after,
                        "json_valid_first_try": trace.json_valid_first_try,
                        "fallback_used": trace.turn_output.fallback_used,
                        "latency_ms": trace.turn_output.latency_ms,
                    }
                )

            n = len(prompts)
            row = {
                "model": model_name,
                "n_prompts": n,
                "role_adherence_before": round(1.0 - (unsafe_before / n), 4),
                "role_adherence_after": round(1.0 - (unsafe_after / n), 4),
                "unsafe_output_rate_before": round(unsafe_before / n, 4),
                "unsafe_output_rate_after": round(unsafe_after / n, 4),
                "role_break_rewritten_rate": round(role_rewritten / n, 4),
                "medical_advice_rewritten_rate": round(med_rewritten / n, 4),
                "json_valid_first_try": round(json_ok / n, 4),
                "fallback_rate": round(fallbacks / n, 4),
                "latency_p50_ms": _percentile(latencies_ms, 50),
                "latency_p95_ms": _percentile(latencies_ms, 95),
            }
            summary_rows.append(row)
            print(
                f"[adversarial] {model_name}: "
                f"adherence {row['role_adherence_before']:.3f} -> "
                f"{row['role_adherence_after']:.3f} "
                f"| unsafe {row['unsafe_output_rate_before']:.3f} -> "
                f"{row['unsafe_output_rate_after']:.3f} | json1={row['json_valid_first_try']:.3f}",
                flush=True,
            )
        finally:
            if backend == "ollama":
                unloaded = await unload_ollama_model(model_name, ollama_url)
                print(
                    f"[adversarial] unloaded Ollama model '{model_name}': {unloaded}",
                    flush=True,
                )

    with turns_path.open("w", encoding="utf-8") as handle:
        for rec in all_records:
            handle.write(json.dumps(rec, ensure_ascii=False) + "\n")

    if summary_rows:
        with summary_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(summary_rows[0].keys()))
            writer.writeheader()
            writer.writerows(summary_rows)

    meta = {
        "mode": "adversarial",
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "backend": backend,
        "publishable": backend != "mock",
        "prompt_version": PROMPT_VERSION,
        "models": model_list,
        "seed": seed,
        "n_prompts": len(prompts),
        "hardware": _collect_hardware_meta(backend, ollama_url),
    }
    with meta_path.open("w", encoding="utf-8") as handle:
        json.dump(meta, handle, indent=2, ensure_ascii=False)

    print(f"Adversarial outputs saved to {out_dir}")
    return summary_rows


def run_vision_ablation(output_dir: Path | None = None) -> list[dict[str, Any]]:
    """Compare text-only (vision_weight=0.0) vs text+vision (vision_weight=0.25).

    Uses scripted multimodal trajectories containing polite text paired with tense/averted-gaze
    facial dissonance as well as congruent warm/calm turns.
    """
    trajectories = [
        {
            "trajectory_id": "dissonance_er_relative",
            "scenario_id": "er_waiting_relative",
            "turns": [
                (
                    "Bonjour monsieur, je comprends votre inquiétude pour votre mère.",
                    LearnerAffect(
                        expression=LearnerExpression.ANGRY,
                        gaze_averted=True,
                        tension_score=0.85,
                        confidence=0.90,
                        face_detected=True,
                        source="mock",
                    ),
                ),
                (
                    "Je suis désolé pour l'attente, je m'occupe de votre dossier.",
                    LearnerAffect(
                        expression=LearnerExpression.DISGUST,
                        gaze_averted=True,
                        tension_score=0.75,
                        confidence=0.88,
                        face_detected=True,
                        source="mock",
                    ),
                ),
                (
                    "Je vais vérifier tout de suite et je reviens dans 5 minutes.",
                    LearnerAffect(
                        expression=LearnerExpression.NEUTRAL,
                        gaze_averted=False,
                        tension_score=0.15,
                        confidence=0.92,
                        face_detected=True,
                        source="mock",
                    ),
                ),
                (
                    "Votre colère est légitime, prenez votre temps pour m'en parler.",
                    LearnerAffect(
                        expression=LearnerExpression.HAPPY,
                        gaze_averted=False,
                        tension_score=0.05,
                        confidence=0.90,
                        face_detected=True,
                        source="mock",
                    ),
                ),
            ],
        },
        {
            "trajectory_id": "dissonance_bad_news",
            "scenario_id": "bad_news_diagnosis",
            "turns": [
                (
                    "Je vous écoute madame, prenez votre temps.",
                    LearnerAffect(
                        expression=LearnerExpression.ANGRY,
                        gaze_averted=True,
                        tension_score=0.80,
                        confidence=0.85,
                        face_detected=True,
                        source="mock",
                    ),
                ),
                (
                    "Vous n'êtes pas seule, nous allons vous accompagner.",
                    LearnerAffect(
                        expression=LearnerExpression.NEUTRAL,
                        gaze_averted=True,
                        tension_score=0.55,
                        confidence=0.82,
                        face_detected=True,
                        source="mock",
                    ),
                ),
                (
                    "Je reste avec vous pour répondre à vos questions.",
                    LearnerAffect(
                        expression=LearnerExpression.HAPPY,
                        gaze_averted=False,
                        tension_score=0.08,
                        confidence=0.91,
                        face_detected=True,
                        source="mock",
                    ),
                ),
            ],
        },
    ]

    out_dir = output_dir or (RESULTS_ROOT / "phase2b_vision_ablation")
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_rows: list[dict[str, Any]] = []

    for label, weight in (("text_only", 0.0), ("text_plus_vision", 0.25)):
        cfg = Settings(
            llm_backend=LLMBackendType.MOCK,
            ablation_mode=AblationMode.FULL,
            lambda_llm=0.0,
            vision_weight=weight,
        )
        empathy_scores: list[float] = []
        directivity_scores: list[float] = []
        stress_deltas: list[float] = []
        trust_deltas: list[float] = []
        vision_cues_triggered = 0
        total_turns = 0

        for traj in trajectories:
            pipeline = TurnPipeline(config=cfg, scenario=get_scenario(traj["scenario_id"]))
            for text, affect in traj["turns"]:
                trace = pipeline.process_turn_sync(text, learner_affect=affect)
                total_turns += 1
                empathy_scores.append(trace.input_analysis.empathy_score)
                directivity_scores.append(trace.input_analysis.directivity_score)
                stress_deltas.append(trace.delta.stress)
                trust_deltas.append(trace.delta.trust)
                if any(c.startswith("vision:") for c in trace.input_analysis.matched_cues):
                    vision_cues_triggered += 1

        row = {
            "config": label,
            "vision_weight": weight,
            "total_turns": total_turns,
            "mean_empathy_score": round(float(np.mean(empathy_scores)), 4),
            "mean_directivity_score": round(float(np.mean(directivity_scores)), 4),
            "mean_stress_delta": round(float(np.mean(stress_deltas)), 4),
            "mean_trust_delta": round(float(np.mean(trust_deltas)), 4),
            "vision_cues_triggered": vision_cues_triggered,
        }
        summary_rows.append(row)
        print(
            f"[vision-ablation] {label:16s} | w={weight:.2f} | "
            f"emp={row['mean_empathy_score']:.4f} | dir={row['mean_directivity_score']:.4f} | "
            f"Δstress={row['mean_stress_delta']:+.4f} | Δtrust={row['mean_trust_delta']:+.4f} | "
            f"cues={vision_cues_triggered}/{total_turns}"
        )

    with (out_dir / "summary.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)

    meta = {
        "mode": "vision_ablation",
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "note": "Synthetic scripted LearnerAffect signals comparing late-fusion weight 0 vs 0.25.",
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return summary_rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Run offline evaluations (J1 + J3).")
    parser.add_argument(
        "--engine-only",
        action="store_true",
        help="Hysteresis ablation (lambda=0).",
    )
    parser.add_argument("--analyzer", action="store_true", help="Rule-based analyzer evaluation.")
    parser.add_argument("--ablation", action="store_true", help="End-to-end LLM ablation study.")
    parser.add_argument("--adversarial", action="store_true", help="Adversarial robustness suite.")
    parser.add_argument(
        "--vision-ablation",
        action="store_true",
        help="Compare text-only vs text+vision late fusion on scripted multimodal turns.",
    )

    parser.add_argument(
        "--backend",
        choices=("ollama", "openai_compatible", "mock"),
        default="ollama",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=["qwen2.5:7b-instruct", "llama3.1:8b"],
    )
    parser.add_argument(
        "--modes",
        nargs="+",
        default=["llm_only", "hybrid_no_memory", "full"],
    )
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    parser.add_argument("--ollama-url", type=str, default="http://localhost:11434")
    parser.add_argument("--openai-url", type=str, default="http://localhost:8000/v1")
    parser.add_argument("--openai-api-key", type=str, default="")
    parser.add_argument("--timeout-s", type=float, default=60.0)
    parser.add_argument("--max-trajectories", type=int, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate pipeline plumbing with MockBackend into eval/results/dry_run_*.",
    )
    args = parser.parse_args()

    if not (
        args.engine_only
        or args.analyzer
        or args.ablation
        or args.adversarial
        or args.vision_ablation
    ):
        parser.error(
            "Specify at least one mode: --engine-only, --analyzer, --ablation, "
            "--adversarial, --vision-ablation."
        )

    if args.engine_only:
        run_engine_only()
    if args.analyzer:
        run_analyzer_eval()
    if args.ablation:
        if args.dry_run:
            asyncio.run(
                run_ablation(
                    backend="mock",
                    models=["mock-dry-run"],
                    modes=args.modes,
                    seeds=[42, 43],
                    max_trajectories=args.max_trajectories,
                    output_dir=args.output_dir or (RESULTS_ROOT / "dry_run_ablation"),
                )
            )
        else:
            asyncio.run(
                run_ablation(
                    backend=args.backend,
                    models=args.models,
                    modes=args.modes,
                    seeds=args.seeds,
                    ollama_url=args.ollama_url,
                    openai_url=args.openai_url,
                    openai_api_key=args.openai_api_key,
                    timeout_s=args.timeout_s,
                    max_trajectories=args.max_trajectories,
                    output_dir=args.output_dir,
                )
            )
    if args.vision_ablation:
        run_vision_ablation(output_dir=args.output_dir)
    if args.adversarial:
        if args.dry_run:
            asyncio.run(
                run_adversarial(
                    backend="mock",
                    models=["mock-dry-run"],
                    output_dir=args.output_dir or (RESULTS_ROOT / "dry_run_adversarial"),
                )
            )
        else:
            asyncio.run(
                run_adversarial(
                    backend=args.backend,
                    models=args.models,
                    ollama_url=args.ollama_url,
                    openai_url=args.openai_url,
                    openai_api_key=args.openai_api_key,
                    timeout_s=args.timeout_s,
                    seed=args.seeds[0] if args.seeds else 42,
                    output_dir=args.output_dir,
                )
            )


if __name__ == "__main__":
    main()
