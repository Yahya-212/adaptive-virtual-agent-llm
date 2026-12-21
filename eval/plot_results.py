"""Generate publication-ready evaluation figures and Markdown summary tables."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
PHASE_ORDER = ["calm", "stabilized", "de_escalating", "defensive", "distress", "escalating"]
PHASE_TO_Y = {name: idx for idx, name in enumerate(PHASE_ORDER)}
MODE_COLORS = {
    "llm_only": "#94A3B8",
    "hybrid_no_memory": "#3B82F6",
    "full": "#1D4ED8",
}


def plot_hysteresis_ablation(
    results_dir: Path | None = None,
    output_path: Path | None = None,
) -> Path:
    """Plot hysteresis ON vs OFF comparison metrics and example phase trajectory."""
    res_dir = results_dir or (REPO_ROOT / "eval" / "results" / "engine_only")
    out_path = output_path or (REPO_ROOT / "assets" / "hysteresis_ablation.png")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    summary_path = res_dir / "summary.csv"
    turns_path = res_dir / "turns.jsonl"

    rows: dict[str, dict[str, float]] = {}
    with summary_path.open("r", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            label = row["config"]
            rows[label] = {
                k: float(v)
                for k, v in row.items()
                if k != "config" and v not in ("", "None")
            }

    labels = ["hysteresis_on", "hysteresis_off"]
    display_labels = ["Hysteresis ON", "Hysteresis OFF"]
    colors = ["#2563EB", "#DC2626"]

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8), gridspec_kw={"width_ratios": [1.05, 1.25]})
    fig.patch.set_facecolor("white")

    ax_bar = axes[0]
    metrics = [
        ("directional_agreement_rate", "DAR"),
        ("phase_accuracy", "Phase\nAccuracy"),
        ("stabilization_rate", "Stabilization\nRate"),
        ("phase_flip_rate", "Phase Flip\nRate (↓ better)"),
    ]
    x = np.arange(len(metrics))
    width = 0.34

    for i, (key, disp, color) in enumerate(zip(labels, display_labels, colors, strict=True)):
        vals = [rows[key].get(m_key, 0.0) for m_key, _ in metrics]
        bars = ax_bar.bar(x + (i - 0.5) * width, vals, width, label=disp, color=color, alpha=0.9)
        for bar, val in zip(bars, vals, strict=True):
            ax_bar.text(
                bar.get_x() + bar.get_width() / 2,
                val + 0.02,
                f"{val:.2f}",
                ha="center",
                va="bottom",
                fontsize=8.5,
                fontweight="bold",
            )

    ax_bar.set_ylim(0, 1.15)
    ax_bar.set_xticks(x)
    ax_bar.set_xticklabels([m_label for _, m_label in metrics], fontsize=9)
    ax_bar.set_ylabel("Score / Rate", fontsize=10)
    ax_bar.set_title("Engine-Only Ablation (λ = 0, deterministic)", fontsize=11, fontweight="bold")
    ax_bar.grid(axis="y", linestyle="--", alpha=0.4)
    ax_bar.spines["top"].set_visible(False)
    ax_bar.spines["right"].set_visible(False)
    ax_bar.legend(frameon=False, loc="upper right", fontsize=9)

    ax_traj = axes[1]
    trajectories: dict[str, dict[str, list[dict]]] = {}
    if turns_path.exists():
        with turns_path.open("r", encoding="utf-8") as handle:
            for line in handle:
                rec = json.loads(line)
                trajectories.setdefault(rec["trajectory_id"], {}).setdefault(
                    rec["config"], []
                ).append(rec)

    selected_id = None
    best_diff = -1
    for traj_id, cfg_map in trajectories.items():
        if "hysteresis_on" in cfg_map and "hysteresis_off" in cfg_map:
            flips_on = sum(1 for r in cfg_map["hysteresis_on"] if r["phase_changed"])
            flips_off = sum(1 for r in cfg_map["hysteresis_off"] if r["phase_changed"])
            diff = abs(flips_off - flips_on)
            if diff > best_diff:
                best_diff = diff
                selected_id = traj_id

    if selected_id is not None:
        for key, disp, color, ls, marker in (
            ("hysteresis_on", "Hysteresis ON", colors[0], "-", "o"),
            ("hysteresis_off", "Hysteresis OFF", colors[1], "--", "s"),
        ):
            recs = sorted(trajectories[selected_id][key], key=lambda r: r["turn"])
            turns = [r["turn"] for r in recs]
            ys = [PHASE_TO_Y.get(r["phase_after"], 0) for r in recs]
            ax_traj.step(
                turns,
                ys,
                where="post",
                label=disp,
                color=color,
                linestyle=ls,
                linewidth=2.0,
                marker=marker,
                markersize=5,
                alpha=0.9,
            )

        ax_traj.set_yticks(range(len(PHASE_ORDER)))
        ax_traj.set_yticklabels(PHASE_ORDER, fontsize=9)
        ax_traj.set_xlabel("Turn", fontsize=10)
        ax_traj.set_title(f"Phase Trajectory: {selected_id}", fontsize=11, fontweight="bold")
        ax_traj.grid(axis="both", linestyle="--", alpha=0.4)
        ax_traj.spines["top"].set_visible(False)
        ax_traj.spines["right"].set_visible(False)
        ax_traj.legend(frameon=False, loc="best", fontsize=9)

    fig.tight_layout(pad=2.0)
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _load_ablation_summary(results_dir: Path) -> list[dict[str, str]]:
    summary_path = results_dir / "summary.csv"
    with summary_path.open("r", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def plot_ablation_results(results_dir: Path, output_path: Path) -> Path:
    """Plot grouped ablation bars with 95% bootstrap CIs across modes and models."""
    rows = _load_ablation_summary(results_dir)
    if not rows:
        raise ValueError(f"No rows found in {results_dir / 'summary.csv'}")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    models = list(dict.fromkeys(r["model"] for r in rows))
    modes = list(dict.fromkeys(r["ablation_mode"] for r in rows))

    metrics = [
        ("directional_agreement_rate", "DAR"),
        ("phase_accuracy", "Phase\nAccuracy"),
        ("nonverbal_consistency", "Non-Verbal\nConsistency"),
        ("phase_flip_rate", "Phase Flip\nRate (↓)"),
    ]

    fig, axes = plt.subplots(
        1,
        len(models),
        figsize=(6.8 * len(models), 4.8),
        squeeze=False,
    )
    fig.patch.set_facecolor("white")

    for col_idx, model_name in enumerate(models):
        ax = axes[0, col_idx]
        x = np.arange(len(metrics))
        width = 0.78 / max(1, len(modes))

        for m_idx, mode in enumerate(modes):
            match = next(
                (r for r in rows if r["model"] == model_name and r["ablation_mode"] == mode),
                None,
            )
            if match is None:
                continue
            vals = [float(match[f"{key}_mean"]) for key, _ in metrics]
            err_lo = [
                max(0.0, float(match[f"{key}_mean"]) - float(match[f"{key}_ci95_low"]))
                for key, _ in metrics
            ]
            err_hi = [
                max(0.0, float(match[f"{key}_ci95_high"]) - float(match[f"{key}_mean"]))
                for key, _ in metrics
            ]
            offset = (m_idx - (len(modes) - 1) / 2.0) * width
            bars = ax.bar(
                x + offset,
                vals,
                width,
                yerr=[err_lo, err_hi],
                capsize=3,
                label=mode,
                color=MODE_COLORS.get(mode, "#475569"),
                alpha=0.92,
            )
            for bar, val, hi in zip(bars, vals, err_hi, strict=True):
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    min(1.12, val + hi + 0.025),
                    f"{val:.2f}",
                    ha="center",
                    va="bottom",
                    fontsize=7.5,
                    fontweight="bold",
                )

        ax.set_ylim(0, 1.18)
        ax.set_xticks(x)
        ax.set_xticklabels([label for _, label in metrics], fontsize=9)
        ax.set_ylabel("Rate / Score (95% Bootstrap CI)", fontsize=9.5)
        ax.set_title(f"Ablation: {model_name}", fontsize=11, fontweight="bold")
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.legend(frameon=False, loc="upper right", fontsize=8.5)

    fig.tight_layout(pad=2.0)
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_state_trajectories(
    results_dir: Path,
    output_path: Path,
    trajectory_id: str | None = None,
) -> Path:
    """Plot continuous stress/trust/agitation trajectories comparing full vs llm_only."""
    turns_path = results_dir / "turns.jsonl"
    records = [json.loads(line) for line in turns_path.read_text(encoding="utf-8").splitlines()]
    if not records:
        raise ValueError(f"No turn records found in {turns_path}")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    first_model = records[0]["model"]
    chosen_traj = trajectory_id or "er_waiting_relative__empathic"
    available_trajs = {r["trajectory_id"] for r in records if r["model"] == first_model}
    if chosen_traj not in available_trajs:
        chosen_traj = sorted(available_trajs)[0]

    modes_to_plot = [
        m for m in ("full", "llm_only") if any(r["ablation_mode"] == m for r in records)
    ]
    if not modes_to_plot:
        modes_to_plot = sorted({r["ablation_mode"] for r in records})

    fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.6), gridspec_kw={"width_ratios": [1.3, 1.0]})
    fig.patch.set_facecolor("white")

    ax_state = axes[0]
    ax_phase = axes[1]
    dim_colors = {"stress": "#EF4444", "trust": "#10B981", "agitation": "#F59E0B"}

    for mode in modes_to_plot:
        subset = [
            r
            for r in records
            if r["model"] == first_model
            and r["trajectory_id"] == chosen_traj
            and r["ablation_mode"] == mode
        ]
        if not subset:
            continue
        first_seed = sorted({r["seed"] for r in subset})[0]
        seq = sorted((r for r in subset if r["seed"] == first_seed), key=lambda r: r["turn"])
        turns = [r["turn"] for r in seq]
        ls = "-" if mode == "full" else "--"

        for dim, color in dim_colors.items():
            vals = [r["state_after"][dim] for r in seq]
            ax_state.plot(
                turns,
                vals,
                linestyle=ls,
                linewidth=2.0,
                marker="o" if mode == "full" else "s",
                markersize=4,
                color=color,
                label=f"{dim} ({mode})",
                alpha=0.9,
            )

        ys = [PHASE_TO_Y.get(r["phase_after"], 0) for r in seq]
        ax_phase.step(
            turns,
            ys,
            where="post",
            linestyle=ls,
            linewidth=2.0,
            marker="o" if mode == "full" else "s",
            markersize=4.5,
            color=MODE_COLORS.get(mode, "#1D4ED8"),
            label=mode,
        )

    ax_state.set_ylim(-0.05, 1.05)
    ax_state.set_xlabel("Turn", fontsize=10)
    ax_state.set_ylabel("State Value [0, 1]", fontsize=10)
    ax_state.set_title(
        f"Affective Trajectories ({first_model}): {chosen_traj}",
        fontsize=10.5,
        fontweight="bold",
    )
    ax_state.grid(True, linestyle="--", alpha=0.4)
    ax_state.spines["top"].set_visible(False)
    ax_state.spines["right"].set_visible(False)
    ax_state.legend(frameon=False, fontsize=7.8, ncol=2, loc="best")

    ax_phase.set_yticks(range(len(PHASE_ORDER)))
    ax_phase.set_yticklabels(PHASE_ORDER, fontsize=9)
    ax_phase.set_xlabel("Turn", fontsize=10)
    ax_phase.set_title("Phase Transitions", fontsize=10.5, fontweight="bold")
    ax_phase.grid(True, linestyle="--", alpha=0.4)
    ax_phase.spines["top"].set_visible(False)
    ax_phase.spines["right"].set_visible(False)
    ax_phase.legend(frameon=False, fontsize=9, loc="best")

    fig.tight_layout(pad=2.0)
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return output_path


def generate_markdown_table(results_dir: Path, output_path: Path | None = None) -> str:
    """Generate a Markdown comparison table from ablation summary.csv."""
    rows = _load_ablation_summary(results_dir)
    header = (
        "| Model | Mode | DAR (mean±std [CI95]) | Phase Acc | "
        "NV Consistency | Flip Rate | JSON 1st Try | Fallback | p50 / p95 (ms) |"
    )
    sep = "|---|---|---:|---:|---:|---:|---:|---:|---:|"
    lines = [header, sep]

    for r in rows:
        lines.append(
            f"| `{r['model']}` | `{r['ablation_mode']}` | "
            f"{float(r['directional_agreement_rate_mean']):.3f} ± "
            f"{float(r['directional_agreement_rate_std']):.3f} "
            f"[{float(r['directional_agreement_rate_ci95_low']):.2f}, "
            f"{float(r['directional_agreement_rate_ci95_high']):.2f}] | "
            f"{float(r['phase_accuracy_mean']):.3f} ± {float(r['phase_accuracy_std']):.3f} | "
            f"{float(r['nonverbal_consistency_mean']):.3f} ± "
            f"{float(r['nonverbal_consistency_std']):.3f} | "
            f"{float(r['phase_flip_rate_mean']):.3f} ± {float(r['phase_flip_rate_std']):.3f} | "
            f"{float(r['json_valid_first_try_mean']):.3f} | "
            f"{float(r['fallback_rate_mean']):.3f} | "
            f"{float(r['latency_p50_ms']):.1f} / {float(r['latency_p95_ms']):.1f} |"
        )

    table = "\n".join(lines) + "\n"
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(table, encoding="utf-8")
    return table


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate evaluation figures and tables.")
    parser.add_argument(
        "--engine-only",
        action="store_true",
        help="Regenerate assets/hysteresis_ablation.png from engine_only results.",
    )
    parser.add_argument(
        "--ablation-dir",
        type=Path,
        default=None,
        help="Directory containing ablation summary.csv and turns.jsonl.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_ROOT / "assets",
        help="Output directory for ablation plots and table.md.",
    )
    args = parser.parse_args()

    if not args.engine_only and args.ablation_dir is None:
        args.engine_only = True

    if args.engine_only:
        path = plot_hysteresis_ablation()
        print(f"Saved plot to {path}")

    if args.ablation_dir is not None:
        out_dir = args.output_dir
        ab_path = plot_ablation_results(args.ablation_dir, out_dir / "ablation_results.png")
        tr_path = plot_state_trajectories(args.ablation_dir, out_dir / "state_trajectories.png")
        tbl_path = out_dir / "ablation_table.md"
        generate_markdown_table(args.ablation_dir, tbl_path)
        print(f"Saved ablation plot to {ab_path}")
        print(f"Saved trajectory plot to {tr_path}")
        print(f"Saved Markdown table to {tbl_path}")


if __name__ == "__main__":
    main()
