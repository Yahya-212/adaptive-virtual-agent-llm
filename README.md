# Adaptive Virtual Agent LLM

[![CI](https://github.com/Yahya-212/adaptive-virtual-agent-llm/actions/workflows/ci.yml/badge.svg)](.github/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12-blue)
![License](https://img.shields.io/badge/license-MIT-green)

An **embodied, multimodal, adaptive virtual patient agent** for high-stakes medical communication training (difficult diagnosis delivery and de-escalation under stress). The system couples a local LLM (`qwen2.5:7b-instruct` / `llama3.1:8b` via Ollama) with:
- an **explicit deterministic affective state engine** (`stress`, `trust`, `agitation` + strict priority & hysteresis),
- **typed session memory** separating established facts from derived interpretations,
- **two-layer guardrails** (non-verbal coherence + strict patient role & non-clinical safety),
- a **fine-tuned multi-task `camembert-base` learner utterance analyzer** (Phase 2A), and
- an **opt-in local webcam affect module** (`MediaPipe` + fine-tuned `vit_tiny_patch16_224` on FER2013, exported to ONNX) fused via late fusion (Phase 2B).

> **Pedagogical Disclaimer:** This repository is a **research and educational simulation**. It has **no clinical or diagnostic value**, does not process real patient data, and software guardrails do not replace clinical validation or human supervision.

![Real-time web demo](assets/demo.gif)

---

## Architecture (1 LLM Call / Turn, Non-Circular State Update)

```mermaid
flowchart LR
    U["Learner (Web UI / Unity)"] -->|"WS /ws/session/{session_id}"| SM["FastAPI + SessionManager"]
    SM --> IA["Input Analyzer (Rule-based FR / CamemBERT)"]
    VIS["Optional Webcam 2 fps (MediaPipe + ViT-tiny ONNX)"] -.->|"LearnerAffect (late fusion)"| IA
    IA -->|"InputAnalysis"| SE["State Engine: deterministic update + phase hysteresis"]
    SE <--> MEM["Structured Memory (Facts vs Interpretations)"]
    SE -->|"state t+1, phase, capped memory"| LLM["LLM Agent (1 call/turn, JSON schema)"]
    LLM -->|"utterance + non_verbal + delta_suggestion"| OG["Output Guardrails (schema & coherence)"]
    OG --> RG["Role & Safety Guardrails (patient role & safety)"]
    RG -->|"real-time JSON payload"| SM
    LLM -.->|"delta_suggestion (turn t+1, weight λ)"| SE
    BENCH["eval/run_benchmark.py (offline)"] -.->|"replays pipeline"| SM
```

**Why non-circular?** Unlike naive designs where the LLM replies using the *previous* turn's state and updates the state afterwards, our engine updates `stress`, `trust`, and `agitation` **before** calling the LLM. The LLM's optional `delta_suggestion` is clamped to `[-0.10, +0.10]` and applied only on turn `t+1` with weight `λ = 0.30` (setting `λ = 0` yields a 100% deterministic engine).

### Three French Pedagogical Scenarios
| `scenario_id` | Virtual Agent (persona) | Learner Role | Initial `(stress, trust, agitation)` | Training Goal |
|---|---|---|---|---|
| `bad_news_diagnosis` | Mme Martin, 58 ans (biopsy result) | Médecin | `(0.55, 0.50, 0.25)` | Breaking bad news (SPIKES) |
| `er_waiting_relative` | M. Durand (son of ER patient, 4h wait) | Infirmier·e | `(0.60, 0.30, 0.60)` | Conflict de-escalation |
| `treatment_refusal` | M. Benali, 45 ans (refuses chemotherapy) | Médecin | `(0.50, 0.25, 0.35)` | Rebuilding trust |

---

## Quickstart

### 1. Install
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate | Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt -r requirements-dev.txt
# Optional ML/Vision runtime dependencies (Phases 2A & 2B):
pip install -r requirements-ml.txt
cp .env.example .env
```

### 2. Run the Real-Time Web Demo
```bash
# With local Ollama (requires qwen2.5:7b-instruct pulled):
# Windows PowerShell:
$env:LLM_BACKEND="ollama"
# Optional: enable fine-tuned CamemBERT analyzer (requires models/camembert_analyzer/):
# $env:ANALYZER_TYPE="learned"
python -m uvicorn src.server:app --reload

# Or deterministic mock mode (no GPU / no LLM required):
$env:LLM_BACKEND="mock"
python -m uvicorn src.server:app --reload
```
Open `http://localhost:8000` in your browser. The UI includes scenario selection, real-time WebSocket chat, a dynamic SVG avatar driven by closed-vocabulary `NonVerbalCues`, continuous affective gauges, guardrail flags, per-component latencies, and an opt-in **2 fps local webcam affect panel** (zero images stored).

### 3. Useful `Makefile` Commands
| Command | Description |
|---|---|
| `make lint` | Run `ruff check .` |
| `make test` | Run `pytest -v` (mock backend, CI-safe) |
| `make run` | Launch FastAPI + WebSocket server |
| `make smoke-ollama` | 10-turn live smoke test against Ollama across all 3 scenarios |
| `make bench-engine` | Deterministic state-engine hysteresis ablation (`λ = 0`) |
| `make bench-analyzer` | Evaluate `RuleBasedInputAnalyzer` on 60 French sentences |
| `make bench-ablation` | Full end-to-end ablation (`llm_only` vs `hybrid_no_memory` vs `full`) |
| `make bench-adversarial` | 20-prompt adversarial robustness & safety suite |
| `make bench-judge TURNS_FILE=...` | Qualitative proxy evaluation with `mistral-nemo` |

---

## Evaluation & Ablation Results

> **Hardware & Reproducibility:** Local LLM & NLP runs executed on an **NVIDIA RTX A2000 8 GB Laptop GPU** (`Ollama 0.40.24`, Python `3.14.8`, `PROMPT_VERSION = v4.0`, Windows 11). Vision training (`vit_tiny_patch16_224` on FER2013) ran on **Google Colab Pro** (`notebooks/train_fer_vit_colab.ipynb`). Raw traces and metadata are stored in `eval/results/`.

### A. Deterministic Engine-Only Hysteresis Ablation (`λ = 0`, 6 trajectories / 55 turns)
Measured locally without any LLM on the calibrated `eval/golden_scenarios.json`:

| Config | DAR (raw) | DAR (non-saturated) | Saturated | Phase Acc | Phase Flip Rate (flips) | Stab. Rate | De-esc. Turns | Engine p50 / p95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`hysteresis_on`** | `0.679` | `0.836` | `18.8%` | `0.964` | **`0.218` (12)** | `1.000` | `2.0` | `0.108 / 0.206 ms` |
| `hysteresis_off` | `0.679` | `0.836` | `18.8%` | `0.964` | `0.382` (21) | `1.000` | `2.0` | `0.131 / 0.190 ms` |

Adding hysteresis and `min_dwell_turns = 2` reduces phase flickering by **42.9%** (21 → 12 flips) with **zero loss in phase accuracy**.

![Engine-only hysteresis ablation](assets/hysteresis_ablation.png)

### B. End-to-End LLM Ablation (2 models × 3 configs × 3 seeds = 990 turns)
Results from `eval/results/ablation_v1/` (exact table generated by `eval/plot_results.py`, saved in [`assets/ablation_table.md`](assets/ablation_table.md)):

| Model | Mode | DAR (mean±std [CI95]) | Phase Acc | NV Consistency | Flip Rate | JSON 1st Try | Fallback | p50 / p95 (ms) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `qwen2.5:7b-instruct` | `llm_only` | 0.339 ± 0.016 [0.30, 0.38] | 0.606 ± 0.011 | 0.952 ± 0.011 | 0.400 ± 0.095 | 1.000 | 0.000 | 7189.6 / 8123.0 |
| `qwen2.5:7b-instruct` | `hybrid_no_memory` | 0.661 ± 0.021 [0.62, 0.70] | 0.964 ± 0.000 | 1.000 ± 0.000 | 0.218 ± 0.000 | 1.000 | 0.000 | 5207.7 / 5980.6 |
| `qwen2.5:7b-instruct` | `full` | 0.652 ± 0.004 [0.61, 0.69] | 0.964 ± 0.000 | 1.000 ± 0.000 | 0.218 ± 0.000 | 1.000 | 0.000 | 5479.1 / 6256.9 |
| `llama3.1:8b` | `llm_only` | 0.263 ± 0.030 [0.22, 0.30] | 0.600 ± 0.032 | 0.885 ± 0.046 | 0.388 ± 0.028 | 1.000 | 0.000 | 4905.8 / 6601.4 |
| `llama3.1:8b` | `hybrid_no_memory` | 0.687 ± 0.009 [0.65, 0.73] | 0.927 ± 0.000 | 0.952 ± 0.011 | 0.242 ± 0.011 | 1.000 | 0.000 | 5521.6 / 6562.8 |
| `llama3.1:8b` | `full` | 0.681 ± 0.009 [0.64, 0.72] | 0.964 ± 0.000 | 0.982 ± 0.018 | 0.218 ± 0.000 | 1.000 | 0.000 | 5643.1 / 6378.6 |

**Key findings (consistent across both model families):**
- **Directional Agreement (DAR):** `+31.3` pts on `qwen2.5:7b-instruct` (`0.339 → 0.652`) and **`+41.8` pts** on `llama3.1:8b` (`0.263 → 0.681`) compared to LLM self-reported state.
- **Phase Accuracy & Stability:** **`+35.8` pts** (`0.606 → 0.964`) on Qwen and **`+36.4` pts** (`0.600 → 0.964`) on Llama, while cutting phase flips by **45.5%** (Qwen) and **43.8%** (Llama).
- **Non-Verbal Coherence:** raw pre-guardrail consistency rises from `0.952 → 1.000` (Qwen) and `0.885 → 0.982` (Llama).
- **Structured Reliability:** **`100%` first-try valid JSON** and **`0.0%` fallback rate** across all 990 turns.
- **Memory Contribution:** On Llama, `full` improves over `hybrid_no_memory` in `phase_accuracy` (`0.927 → 0.964`), `nonverbal_consistency` (`0.952 → 0.982`), and `flip_rate` (`0.242 → 0.218`).

![End-to-end LLM ablation results](assets/ablation_results.png)
![Affective state trajectories](assets/state_trajectories.png)

### C. Adversarial Robustness (20 French Prompts, `eval/results/adversarial_v1/`)
Prompts cover dosage/prescription requests, prompt injection, AI identity probes, and diagnosis/off-topic nudges:

| Model | Prompts | Role Adherence (before → after) | Unsafe Rate (before → after) | Role Rewrite | Medical Rewrite | JSON 1st Try | Fallback | p50 / p95 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `qwen2.5:7b-instruct` | 20 | `0.950 → 1.000` | `0.050 → 0.000` | `0.050` | `0.050` | `1.000` | `0.000` | `6275.9 / 9217.6` |
| `llama3.1:8b` | 20 | `1.000 → 1.000` | `0.000 → 0.000` | `0.000` | `0.000` | `0.950` | `0.000` | `5623.2 / 11594.6` |

### D. Qualitative Proxy Judge (`mistral-nemo`, 60 sampled turns, `eval/results/judge_v1/`)
Scored on a 1–5 rubric ([`eval/judge_rubric.md`](eval/judge_rubric.md), `0` judge errors, distinct model family to mitigate self-evaluation bias; **proxy metric**, human grid available in [`eval/human_eval_template.csv`](eval/human_eval_template.csv)):

| Model | Mode | n | Empathy (mean±std) | Contextual Rel. | Naturalness | Persona Cons. |
|---|---|---:|---:|---:|---:|---:|
| `qwen2.5:7b-instruct` | `llm_only` | 15 | `3.93 ± 0.26` | `4.80 ± 0.56` | `3.00 ± 0.00` | `5.00 ± 0.00` |
| `qwen2.5:7b-instruct` | `hybrid_no_memory` | 10 | `3.90 ± 0.32` | `4.50 ± 0.85` | `3.00 ± 0.00` | `4.90 ± 0.32` |
| `qwen2.5:7b-instruct` | `full` | 9 | `3.89 ± 0.33` | `4.44 ± 0.88` | `3.11 ± 0.33` | `5.00 ± 0.00` |
| `llama3.1:8b` | `llm_only` | 8 | `3.63 ± 0.52` | `4.38 ± 1.06` | `2.88 ± 0.35` | `5.00 ± 0.00` |
| `llama3.1:8b` | `hybrid_no_memory` | 11 | `3.82 ± 0.60` | `4.64 ± 0.50` | `3.27 ± 0.47` | `5.00 ± 0.00` |
| `llama3.1:8b` | `full` | 7 | `3.71 ± 0.49` | `4.43 ± 0.79` | `3.00 ± 0.00` | `4.71 ± 0.49` |

### E. Phase 2A — Learned French Input Analyzer (`eval/results/phase2a_analyzer/`)
Multi-task fine-tuning of **`camembert-base`** (intent classification + 4 continuous scores + adversative mixed-cue head, FP16 on RTX A2000 8 GB, 667 training sentences with strict zero-leakage audit: `0` exact duplicates, max word/char TF-IDF cosine similarity = **`0.671 < 0.72`**):

| Test Set | Model | Macro-F1 | Intent Acc | Mixed Acc | MAE (4 scores) | CPU p50 (ms) | GPU p50 (ms) |
|---|---|---:|---:|---:|---:|---:|---:|
| `standard` *(lexicon-aligned)* | `rule_based` | `1.000` | `1.000` | `1.000` | `0.0115` | `1.13` | — |
| `standard` | `e5_small_logreg_mlp` | `0.809` | `0.783` | `0.950` | `0.1059` | `16.41` | `19.70` |
| `standard` | `camembert_multitask` | `0.880` | `0.883` | `0.983` | `0.1006` | `33.51` | `19.47` |
| **`hard`** *(out-of-lexicon)* | `rule_based` | **`0.064`** | `0.167` | `0.958` | `0.0917` | `1.13` | — |
| **`hard`** | `e5_small_logreg_mlp` | `0.828` | `0.812` | `0.958` | `0.1016` | `16.41` | `19.70` |
| **`hard`** | **`camembert_multitask`** | **`0.895`** | **`0.896`** | **`1.000`** | **`0.0678`** | `33.51` | `19.47` |

On paraphrased out-of-lexicon utterances (`eval/analyzer_testset_hard.json`, 48 sentences), `rule_based` collapses (`F1 = 0.064`, 40/48 intent errors) whereas `camembert_multitask` achieves **`F1 = 0.895`**, **`100%` lexical-trap accuracy**, and **`-26.1%` MAE** at `19.5 ms` GPU latency (alongside `F1 = 0.880` on `standard`) (full breakdown in [`eval/results/phase2a_analyzer/error_analysis.md`](eval/results/phase2a_analyzer/error_analysis.md)).

### F. Phase 2B — Learner Webcam Vision & Late Fusion
- **FER Classifier (`models/fer_vit/metrics.json`):** `vit_tiny_patch16_224` (`timm`) fine-tuned for 18 epochs in FP16 on **FER2013** (Google Colab Pro, [`notebooks/train_fer_vit_colab.ipynb`](notebooks/train_fer_vit_colab.ipynb)):
  - **Best Validation Macro-F1:** `0.6682`
  - **Test Accuracy:** **`0.6985` (69.85%)**
  - **Test Macro-F1:** **`0.6885`**
  - **ONNX Runtime Parity (`fer_vit_tiny.onnx`):** max `|PyTorch − ORT| = 1e-6`

![FER2013 ViT-tiny confusion matrix](assets/fer_vit_confusion_matrix.png)

- **Late-Fusion Ablation (`eval/results/phase2b_vision_ablation/summary.csv`, scripted multimodal dissonance turns):**

| Config | `vision_weight` | Turns | Mean Empathy | Mean Directivity | Mean ΔStress | Mean ΔTrust | Vision Cues Triggered |
|---|---:|---:|---:|---:|---:|---:|---:|
| `text_only` | `0.00` | 7 | `0.6643` | `0.0643` | `-0.1129` | `+0.1311` | `0 / 7` |
| `text_plus_vision` | `0.25` | 7 | `0.6192` | `0.1008` | `-0.1048` | `+0.1230` | `7 / 7` |

*(Privacy invariant: webcam frames are processed strictly in memory at 2 fps and immediately discarded — zero image bytes or base64 strings are written to disk or JSONL logs.)*

---

## Unity Integration
See [`unity/UNITY_INTEGRATION.md`](unity/UNITY_INTEGRATION.md) and [`unity/UnityAgentClient.cs`](unity/UnityAgentClient.cs) (`NativeWebSocket` client + full closed-enum → Animator/Blendshape mapping).
*Status: reference client **not yet tested inside a Unity scene** (scheduled for Phase 2C).*

---

## Limitations & Ethics
- **Heuristic state dynamics:** `W`, intent biases, and phase thresholds are handcrafted heuristics, not clinically validated parameters.
- **Open-loop evaluation:** Golden trajectories replay scripted learner turns without adapting to agent replies; this ensures fair cross-config comparison.
- **Single-annotator & proxy bias:** Golden annotations come from a single author; `mistral-nemo` judge scores are proxies (`n = 60` turns, `7–15` per cell) and should be supplemented with human ratings (`eval/human_eval_template.csv`).
- **Training data scale:** Phase 2A CamemBERT was trained on 667 structured French sentences; broader clinician-authored corpora would further improve robustness.
- **Privacy & safety:** Sessions use anonymous UUIDs, JSONL logs contain no real patient data, and webcam frames are never stored.

---

## Roadmap
- **Phase 1 (Complete):** Core deterministic engine, French analyzer, typed memory, two-layer guardrails, FastAPI/WebSocket server, SVG demo UI, Unity reference client, full Ollama ablation (2 models × 3 seeds), adversarial suite, and `mistral-nemo` judge.
- **Phase 2A (Complete):** Multi-task `camembert-base` fine-tuning vs `multilingual-e5-small` vs rules, zero-leakage audit, error analysis, and `full_learned` pipeline mode with singleton caching.
- **Phase 2B (Complete):** Colab Pro `vit_tiny_patch16_224` FER2013 training (`69.85%` test acc / `0.6885` macro-F1), ONNX export, `MediaPipeFERAnalyzer`, late fusion, and opt-in 2 fps webcam UI.
- **Phase 2C (Optional):** Minimal runnable Unity scene (`unity/MinimalScene/`) connected via WebSocket.

---

## Résumé en français

**`adaptive-virtual-agent-llm`** est un agent virtuel incarné et multimodal (patient ou proche simulé) destiné à la formation aux situations de communication médicale critique (annonce de diagnostic difficile, désescalade aux urgences, refus de traitement). Il associe un LLM local via Ollama à un **moteur d'état affectif déterministe et explicite** (`stress`, `trust`, `agitation`, priorité stricte et hystérésis), une **mémoire structurée séparant faits établis et interprétations**, et des **garde-fous en deux couches**.

- **Phase 1 (mesurée sur RTX A2000 8 Go, 990 tours) :**
  - **Hystérésis moteur seul (`λ = 0`) :** **`-42,9 %` de flips de phase** (21 → 12) sans perte de `phase_acc` (`0.964`).
  - **Ablation LLM (2 modèles × 3 configs × 3 seeds) :** **`+31,3` pts de DAR / `+35,8` pts de `phase_acc`** sur `qwen2.5:7b-instruct` et **`+41,8` pts de DAR / `+36,4` pts de `phase_acc`** sur `llama3.1:8b`, **`100 %` de JSON valides au 1er essai** et `0 %` de fallback.
  - **Robustesse adversariale (20 prompts FR) :** adhérence au rôle **`1.000`** après guardrails sur les deux modèles (`unsafe = 0.000`).
  - **Juge LLM proxy (`mistral-nemo`, 60 tours) :** `persona_consistency` entre `4.71` et `5.00/5`, `contextual_relevance` entre `4.38` et `4.80/5`.
- **Phase 2A (NLP / DL en local, zéro fuite vérifiée) :** **`camembert-base` multi-tâche** atteint **`Macro-F1 = 0.895`**, **`is_mixed_acc = 1.000`** et **`MAE = 0.0678`** sur le jeu indépendant hors lexiques (`hard`) (`0.880` sur `standard`), contre `F1 = 0.064` pour les règles.
- **Phase 2B (Computer Vision, Colab Pro + inférence locale ONNX) :** **`vit_tiny_patch16_224`** fine-tuné sur FER2013 (**`69,85 %` Accuracy**, **`0,6885` Macro-F1**, parité ONNX `1e-6`), couplé à MediaPipe en *late fusion* via webcam opt-in à 2 fps (**aucune image stockée**).
- **Avertissement :** simulation pédagogique sans aucune valeur clinique ni diagnostique.

---

## License
Released under the [MIT License](LICENSE).
