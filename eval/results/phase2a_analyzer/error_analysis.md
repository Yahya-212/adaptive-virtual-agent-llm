# Phase 2A — Input Analyzer Comparison & Error Analysis

## Zero-Leakage Audit
- Train samples: **602** (removed exact=0, similarity≥0.72=0)
- Max word/char TF-IDF cosine similarity vs test sets: **0.669**

## Quantitative Comparison
| Test Set | Model | Macro-F1 | Intent Acc | Mixed Acc | MAE | CPU p50 (ms) | GPU p50 (ms) |
|---|---|---:|---:|---:|---:|---:|---:|
| `standard` | `rule_based` | 1.000 | 1.000 | 1.000 | 0.0115 | 2.77 | 0.00 |
| `standard` | `e5_small_logreg_mlp` | 0.689 | 0.683 | 0.950 | 0.1065 | 49.04 | 47.74 |
| `standard` | `camembert_multitask` | 0.839 | 0.850 | 0.967 | 0.0915 | 84.81 | 59.45 |
| `hard` | `rule_based` | 0.064 | 0.167 | 0.958 | 0.0917 | 2.77 | 0.00 |
| `hard` | `e5_small_logreg_mlp` | 0.875 | 0.875 | 0.958 | 0.0944 | 49.04 | 47.74 |
| `hard` | `camembert_multitask` | 0.934 | 0.938 | 1.000 | 0.0618 | 84.81 | 59.45 |

## Error Breakdown on Hard Test Set (Lexical Traps & Negations)

### `rule_based`
- Intent errors: **40** · Mixed/lexical-trap errors: **2** · Negation errors: **3**
  - `hard_01` (synonym_greeting): expected `greeting`, got `other` — "Enchanté, je vous prie de prendre place dans le cabinet."
  - `hard_02` (synonym_greeting): expected `greeting`, got `other` — "Heureux de faire votre connaissance, mettez-vous à l'aise."
  - `hard_03` (indirect_greeting): expected `greeting`, got `other` — "Je suis le praticien de garde ce soir, approchez."
  - `hard_04` (colloquial_greeting): expected `greeting`, got `other` — "Coucou, prenez un siège en face de moi."
  - `hard_05` (synonym_empathy): expected `empathic_statement`, got `other` — "Votre désarroi me touche beaucoup, je mesure le poids de cette annonce."
  - `hard_06` (indirect_empathy): expected `empathic_statement`, got `other` — "Je réalise à quel point cette attente vous épuise moralement."
  - `hard_07` (synonym_empathy): expected `empathic_statement`, got `other` — "Il est parfaitement compréhensible d'avoir la gorge serrée dans un tel moment."
  - `hard_08` (negation_empathy): expected `empathic_statement`, got `other` — "Je ne minimiserai pas votre chagrin, nous avons tout le temps nécessaire."
  - `[mixed]` `hard_29`: expected `True`, got `False` — "J'entends votre angoisse, toutefois tranchez avant la fin de mon créneau."
  - `[mixed]` `hard_30`: expected `True`, got `False` — "Je compatirais bien, mais mon agenda déborde, avancez !"

### `e5_small_logreg_mlp`
- Intent errors: **6** · Mixed/lexical-trap errors: **2** · Negation errors: **1**
  - `hard_02` (synonym_greeting): expected `greeting`, got `dismissive` — "Heureux de faire votre connaissance, mettez-vous à l'aise."
  - `hard_08` (negation_empathy): expected `empathic_statement`, got `dismissive` — "Je ne minimiserai pas votre chagrin, nous avons tout le temps nécessaire."
  - `hard_12` (indirect_reassurance): expected `reassurance`, got `information_giving` — "Votre dossier est suivi de près par un spécialiste expérimenté."
  - `hard_17` (factual_closed_q): expected `closed_question`, got `open_question` — "Votre épouse attend-elle dans le couloir en ce moment ?"
  - `hard_23` (clear_explanation): expected `information_giving`, got `directive_command` — "Nous prévoyons d'abord des séances espacées afin de limiter la fatigue."
  - `hard_38` (synonym_hostile): expected `hostile`, got `reassurance` — "Votre attitude est pitoyable, laissez les gens sérieux travailler."
  - `[mixed]` `hard_29`: expected `True`, got `False` — "J'entends votre angoisse, toutefois tranchez avant la fin de mon créneau."
  - `[mixed]` `hard_30`: expected `True`, got `False` — "Je compatirais bien, mais mon agenda déborde, avancez !"

### `camembert_multitask`
- Intent errors: **3** · Mixed/lexical-trap errors: **0** · Negation errors: **1**
  - `hard_02` (synonym_greeting): expected `greeting`, got `reassurance` — "Heureux de faire votre connaissance, mettez-vous à l'aise."
  - `hard_03` (indirect_greeting): expected `greeting`, got `directive_command` — "Je suis le praticien de garde ce soir, approchez."
  - `hard_08` (negation_empathy): expected `empathic_statement`, got `reassurance` — "Je ne minimiserai pas votre chagrin, nous avons tout le temps nécessaire."
