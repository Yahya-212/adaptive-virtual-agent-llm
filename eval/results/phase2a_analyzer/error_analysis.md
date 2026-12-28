# Phase 2A — Input Analyzer Comparison & Error Analysis

## Zero-Leakage Audit
- Train samples: **667** (removed exact=0, similarity≥0.72=0)
- Max word/char TF-IDF cosine similarity vs test sets: **0.6712**

## Quantitative Comparison
| Test Set | Model | Macro-F1 | Intent Acc | Mixed Acc | MAE | CPU p50 (ms) | GPU p50 (ms) |
|---|---|---:|---:|---:|---:|---:|---:|
| `standard` | `rule_based` | 1.000 | 1.000 | 1.000 | 0.0115 | 1.13 | 0.00 |
| `standard` | `e5_small_logreg_mlp` | 0.809 | 0.783 | 0.950 | 0.1059 | 16.41 | 19.70 |
| `standard` | `camembert_multitask` | 0.880 | 0.883 | 0.983 | 0.1006 | 33.51 | 19.47 |
| `hard` | `rule_based` | 0.064 | 0.167 | 0.958 | 0.0917 | 1.13 | 0.00 |
| `hard` | `e5_small_logreg_mlp` | 0.828 | 0.812 | 0.958 | 0.1016 | 16.41 | 19.70 |
| `hard` | `camembert_multitask` | 0.895 | 0.896 | 1.000 | 0.0678 | 33.51 | 19.47 |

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
- Intent errors: **9** · Mixed/lexical-trap errors: **2** · Negation errors: **1**
  - `hard_02` (synonym_greeting): expected `greeting`, got `empathic_statement` — "Heureux de faire votre connaissance, mettez-vous à l'aise."
  - `hard_08` (negation_empathy): expected `empathic_statement`, got `reassurance` — "Je ne minimiserai pas votre chagrin, nous avons tout le temps nécessaire."
  - `hard_17` (factual_closed_q): expected `closed_question`, got `open_question` — "Votre épouse attend-elle dans le couloir en ce moment ?"
  - `hard_23` (clear_explanation): expected `information_giving`, got `reassurance` — "Nous prévoyons d'abord des séances espacées afin de limiter la fatigue."
  - `hard_28` (unseen_jargon_bad_news): expected `bad_news_delivery`, got `reassurance` — "Nous faisons face à un nodule suspect qui évolue de façon préoccupante."
  - `hard_33` (synonym_dismissive): expected `dismissive`, got `reassurance` — "Votre panique ne repose sur pas grand-chose, beaucoup endurent pire."
  - `hard_36` (synonym_dismissive): expected `dismissive`, got `reassurance` — "Vos doutes ne m'intéressent pas, chacun gère son tour en silence."
  - `hard_38` (synonym_hostile): expected `hostile`, got `reassurance` — "Votre attitude est pitoyable, laissez les gens sérieux travailler."
  - `[mixed]` `hard_29`: expected `True`, got `False` — "J'entends votre angoisse, toutefois tranchez avant la fin de mon créneau."
  - `[mixed]` `hard_30`: expected `True`, got `False` — "Je compatirais bien, mais mon agenda déborde, avancez !"

### `camembert_multitask`
- Intent errors: **5** · Mixed/lexical-trap errors: **0** · Negation errors: **1**
  - `hard_02` (synonym_greeting): expected `greeting`, got `empathic_statement` — "Heureux de faire votre connaissance, mettez-vous à l'aise."
  - `hard_03` (indirect_greeting): expected `greeting`, got `directive_command` — "Je suis le praticien de garde ce soir, approchez."
  - `hard_08` (negation_empathy): expected `empathic_statement`, got `reassurance` — "Je ne minimiserai pas votre chagrin, nous avons tout le temps nécessaire."
  - `hard_23` (clear_explanation): expected `information_giving`, got `reassurance` — "Nous prévoyons d'abord des séances espacées afin de limiter la fatigue."
  - `hard_33` (synonym_dismissive): expected `dismissive`, got `empathic_statement` — "Votre panique ne repose sur pas grand-chose, beaucoup endurent pire."
