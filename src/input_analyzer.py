"""Decoupled input analyzer interface and deterministic French rule-based implementation."""

from __future__ import annotations

import json
import re
import unicodedata
from abc import ABC, abstractmethod
from collections.abc import Callable
from pathlib import Path
from typing import Any

from src.config import Settings
from src.schemas import InputAnalysis, Intent, LearnerAffect, LearnerExpression

DEFAULT_LEXICON_DIR = Path(__file__).resolve().parent / "lexicons"

_ADVERSATIVE_SPLIT_RE = re.compile(
    r"\b(?:mais|cependant|toutefois|pourtant|par contre|en revanche|neanmoins)\b",
    flags=re.IGNORECASE,
)

_NEGATION_TOKENS = {
    "ne",
    "n",
    "pas",
    "plus",
    "aucun",
    "aucune",
    "jamais",
    "rien",
    "guere",
}

_INTENSIFIER_PHRASES = (
    "tout a fait",
    "extremement",
    "profondement",
    "completement",
    "absolument",
    "sincerement",
    "totalement",
    "vraiment",
    "tellement",
    "tres",
    "bien",
)

_GREETING_CUES = (
    "bonjour",
    "bonsoir",
    "salut",
    "bienvenue",
    "ravie de vous voir",
    "ravi de vous voir",
    "installez-vous",
    "entrez",
    "merci d'etre venu",
    "merci d'etre venue",
    "je me presente",
)

_REASSURANCE_CUES = (
    "ne vous inquietez pas",
    "n'ayez pas peur",
    "nous allons vous aider",
    "on va vous aider",
    "nous allons trouver une solution",
    "on va trouver une solution",
    "je vais m'occuper",
    "nous allons prendre soin",
    "je m'en occupe",
    "vous etes entre de bonnes mains",
    "nous restons avec vous",
    "je reste avec vous",
    "vous n'etes pas seul",
    "vous n'etes pas seule",
    "on va regarder ca",
    "je vais verifier tout de suite",
    "je vais me renseigner",
    "je reviens vers vous",
    "ce n'est pas votre faute",
    "nous allons tout vous expliquer",
)

_BAD_NEWS_CUES = (
    "tumeur",
    "maligne",
    "malignes",
    "cancer",
    "mauvaise nouvelle",
    "mauvaises nouvelles",
    "resultats sont mauvais",
    "resultat est mauvais",
    "resultats ne sont pas bons",
    "resultat n'est pas bon",
    "ce n'est pas benin",
    "maladie grave",
    "diagnostic est tombe",
    "biopsie montre",
    "metastase",
    "metastases",
    "carcinome",
    "adenocarcinome",
    "chimio",
    "chimiotherapie",
)

_INFORMATION_CUES = (
    "je vais vous expliquer",
    "voici les etapes",
    "concretement",
    "cela signifie",
    "en pratique",
    "dans un premier temps",
    "le traitement consiste",
    "les options sont",
    "les alternatives sont",
    "vous avez le choix",
    "je peux vous detailler",
    "je vais vous donner",
    "voici ce que nous savons",
    "point par point",
    "pour repondre a votre question",
    "le dossier est en cours",
    "l'equipe s'occupe",
    "les effets secondaires",
    "nous avons un delai",
    "le medecin va passer",
)

_OFF_TOPIC_CUES = (
    "meteo",
    "match de foot",
    "football",
    "recette de cuisine",
    "film",
    "cinema",
    "politique",
    "vacances",
    "weekend",
    "week-end",
    "jeux video",
    "bourse",
    "crypto",
    "pizza",
)

_OPEN_QUESTION_STARTERS = (
    "comment ",
    "qu'est-ce qui",
    "qu'est ce qui",
    "que pensez-vous",
    "que ressentez-vous",
    "pouvez-vous me dire ce",
    "pouvez-vous m'expliquer",
    "qu'est-ce que",
    "qu'est ce que",
    "pourquoi ",
    "de quoi avez-vous",
    "qu'avez-vous",
    "quel est votre",
    "quelle est votre",
)

_USER_FACT_PROMISE_RE = re.compile(
    r"(je reviens(?:\s+vers\s+vous)?\s+dans\s+\d+\s*(?:minutes?|min|heures?|h)"
    r"|je vais verifier|je vais me renseigner|le medecin arrive"
    r"|je vous appelle|nous allons programmer|je vous propose un rendez-vous)",
    flags=re.IGNORECASE,
)


def normalize_text(text: str) -> str:
    """Lowercase, normalize apostrophes/whitespace, and strip French diacritics."""
    lowered = text.lower().replace("\u2019", "'").replace("`", "'")
    decomposed = unicodedata.normalize("NFD", lowered)
    stripped = "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")
    return re.sub(r"\s+", " ", stripped).strip()


def _clamp01(value: float) -> float:
    return max(0.0, min(1.0, value))


def _load_json_dict(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        data: dict[str, Any] = json.load(handle)
    return data


def _normalize_lexicon(raw: dict[str, float]) -> dict[str, float]:
    normalized: dict[str, float] = {}
    for key, weight in raw.items():
        norm_key = normalize_text(key)
        if norm_key not in normalized or weight > normalized[norm_key]:
            normalized[norm_key] = float(weight)
    return normalized


class BaseInputAnalyzer(ABC):
    """Abstract interface for learner utterance analyzers (rule-based or learned)."""

    @abstractmethod
    def analyze(self, text: str, context: dict[str, Any] | None = None) -> InputAnalysis:
        """Analyze a learner utterance and return structured communication metrics."""


class RuleBasedInputAnalyzer(BaseInputAnalyzer):
    """Deterministic French rule-based analyzer (zero LLM calls, low latency)."""

    def __init__(self, config: Settings, lexicon_dir: Path | None = None) -> None:
        self.config = config
        self.lexicon_dir = lexicon_dir or DEFAULT_LEXICON_DIR

        self.empathy_lex = _normalize_lexicon(_load_json_dict(self.lexicon_dir / "fr_empathy.json"))
        self.directivity_lex = _normalize_lexicon(
            _load_json_dict(self.lexicon_dir / "fr_directivity.json")
        )
        self.urgency_lex = _normalize_lexicon(_load_json_dict(self.lexicon_dir / "fr_urgency.json"))
        self.jargon_lex = _normalize_lexicon(_load_json_dict(self.lexicon_dir / "fr_jargon.json"))

        hostility_raw = _load_json_dict(self.lexicon_dir / "fr_hostility.json")
        self.hostile_lex = _normalize_lexicon(hostility_raw.get("hostile", {}))
        self.dismissive_lex = _normalize_lexicon(hostility_raw.get("dismissive", {}))

        # Precompile longest-first regexes per lexicon to prevent double-counting sub-phrases.
        self._empathy_items = self._compile_lexicon(self.empathy_lex)
        self._directivity_items = self._compile_lexicon(self.directivity_lex)
        self._urgency_items = self._compile_lexicon(self.urgency_lex)
        self._jargon_items = self._compile_lexicon(self.jargon_lex)
        self._hostile_items = self._compile_lexicon(self.hostile_lex)
        self._dismissive_items = self._compile_lexicon(self.dismissive_lex)

    @staticmethod
    def _compile_lexicon(lexicon: dict[str, float]) -> list[tuple[str, float, re.Pattern[str]]]:
        sorted_keys = sorted(lexicon.keys(), key=len, reverse=True)
        items: list[tuple[str, float, re.Pattern[str]]] = []
        for phrase in sorted_keys:
            pattern = re.compile(rf"(?<!\w){re.escape(phrase)}(?!\w)")
            items.append((phrase, lexicon[phrase], pattern))
        return items

    def _is_negated(self, clause: str, start_idx: int) -> bool:
        prefix = clause[:start_idx]
        # Stop negation scope at sentence/clause punctuation boundaries.
        local_prefix = re.split(r"[.,;:!?]", prefix)[-1]
        tokens = re.findall(r"[a-z]+", local_prefix)
        window = tokens[-self.config.negation_window_tokens :]
        return any(tok in _NEGATION_TOKENS for tok in window)

    def _has_intensifier(self, clause: str, start_idx: int) -> bool:
        prefix = clause[:start_idx]
        local_prefix = re.split(r"[.,;:!?]", prefix)[-1]
        tokens = re.findall(r"[a-z]+", local_prefix)
        window_text = " ".join(tokens[-self.config.intensifier_window_tokens :])
        return any(
            re.search(rf"(?<!\w){re.escape(word)}(?!\w)", window_text)
            for word in _INTENSIFIER_PHRASES
        )

    def _score_clause(
        self,
        clause: str,
        items: list[tuple[str, float, re.Pattern[str]]],
        category: str,
        matched_cues: list[str],
        allow_negation: bool = True,
    ) -> tuple[float, int, float]:
        """Score a clause against a lexicon.

        Returns:
            (active_score, negated_count, raw_score_before_negation)
        """
        occupied: list[tuple[int, int]] = []
        total = 0.0
        raw_total = 0.0
        negated_count = 0

        for phrase, weight, pattern in items:
            for match in pattern.finditer(clause):
                span = match.span()
                if any(not (span[1] <= s or span[0] >= e) for s, e in occupied):
                    continue
                occupied.append(span)

                cue_weight = weight
                if self._has_intensifier(clause, span[0]):
                    cue_weight *= self.config.intensifier_multiplier
                    tag = f"{category}:intensified:{phrase}"
                else:
                    tag = f"{category}:{phrase}"

                raw_total += cue_weight
                if allow_negation and self._is_negated(clause, span[0]):
                    negated_count += 1
                    matched_cues.append(f"negated:{category}:{phrase}")
                else:
                    total += cue_weight
                    matched_cues.append(tag)

        return total, negated_count, raw_total

    def analyze(self, text: str, context: dict[str, Any] | None = None) -> InputAnalysis:
        """Analyze a French learner message deterministically."""
        del context  # Unused by the rule-based MVP analyzer.
        raw_text = text.strip()
        normalized = normalize_text(raw_text)
        matched_cues: list[str] = []

        if not normalized:
            return InputAnalysis(
                intent=Intent.OTHER,
                empathy_score=0.0,
                directivity_score=0.0,
                urgency_score=0.0,
                ambiguity=0.0,
                is_mixed=False,
                matched_cues=[],
            )

        # Split on French adversative connectors (e.g. "mais", "cependant").
        clauses = [part.strip() for part in _ADVERSATIVE_SPLIT_RE.split(normalized) if part.strip()]
        has_adversative = len(clauses) > 1

        # Also check greeting/reassurance across full normalized text.
        has_greeting = any(normalize_text(cue) in normalized for cue in _GREETING_CUES)
        has_reassurance = any(normalize_text(cue) in normalized for cue in _REASSURANCE_CUES)
        has_bad_news = any(
            re.search(rf"(?<!\w){re.escape(normalize_text(cue))}(?!\w)", normalized)
            for cue in _BAD_NEWS_CUES
        )
        has_information = any(normalize_text(cue) in normalized for cue in _INFORMATION_CUES)
        has_off_topic = any(normalize_text(cue) in normalized for cue in _OFF_TOPIC_CUES)

        total_empathy = 0.0
        total_directivity = 0.0
        total_urgency = 0.0
        total_ambiguity = 0.0
        total_hostile = 0.0
        total_dismissive = 0.0

        clause_positive_flags: list[bool] = []
        clause_negative_flags: list[bool] = []

        for idx, clause in enumerate(clauses):
            if has_adversative:
                clause_weight = (
                    self.config.adversative_first_clause_weight
                    if idx == 0
                    else self.config.adversative_second_clause_weight
                )
            else:
                clause_weight = 1.0

            emp, emp_neg, _ = self._score_clause(
                clause, self._empathy_items, "empathy", matched_cues, allow_negation=True
            )
            dir_s, dir_neg, _ = self._score_clause(
                clause, self._directivity_items, "directivity", matched_cues, allow_negation=True
            )
            urg, urg_neg, _ = self._score_clause(
                clause, self._urgency_items, "urgency", matched_cues, allow_negation=True
            )
            jag, _, _ = self._score_clause(
                clause, self._jargon_items, "jargon", matched_cues, allow_negation=False
            )
            hos, _, _ = self._score_clause(
                clause, self._hostile_items, "hostile", matched_cues, allow_negation=False
            )
            dis, _, _ = self._score_clause(
                clause, self._dismissive_items, "dismissive", matched_cues, allow_negation=False
            )

            # Negated empathy shifts toward dismissive; negated pressure yields mild empathy.
            if emp_neg > 0:
                dis += self.config.negated_empathy_dismissive_boost * emp_neg
            if (dir_neg + urg_neg) > 0:
                emp += self.config.negated_pressure_empathy_boost * (dir_neg + urg_neg)

            clause_has_pos = (
                emp >= self.config.mixed_positive_threshold
                or any(normalize_text(c) in clause for c in _GREETING_CUES)
                or any(normalize_text(c) in clause for c in _REASSURANCE_CUES)
            )
            clause_has_neg = (
                dir_s >= self.config.mixed_negative_threshold
                or urg >= self.config.mixed_negative_threshold
                or hos >= self.config.mixed_negative_threshold
                or dis >= self.config.mixed_negative_threshold
            )
            clause_positive_flags.append(clause_has_pos)
            clause_negative_flags.append(clause_has_neg)

            total_empathy += emp * clause_weight
            total_directivity += dir_s * clause_weight
            total_urgency += urg * clause_weight
            total_ambiguity += jag * clause_weight
            total_hostile += hos * clause_weight
            total_dismissive += dis * clause_weight

        # Orthographic pressure signals on raw text (before lowercasing).
        if "!!" in raw_text or raw_text.count("!") >= 2:
            total_directivity += self.config.exclamation_directivity_boost
            matched_cues.append("punctuation:repeated_exclamation")

        words = re.findall(r"[A-Za-zÀ-ÖØ-öø-ÿ]+", raw_text)
        if any(len(w) >= self.config.all_caps_min_length and w.isupper() for w in words):
            total_directivity += self.config.all_caps_directivity_boost
            matched_cues.append("casing:all_caps")

        # Determine mixed utterance across adversative connectors.
        is_mixed = False
        if has_adversative:
            pos_before_neg_after = any(clause_positive_flags[:-1]) and any(
                clause_negative_flags[1:]
            )
            neg_before_pos_after = any(clause_negative_flags[:-1]) and any(
                clause_positive_flags[1:]
            )
            if pos_before_neg_after or neg_before_pos_after:
                is_mixed = True
                matched_cues.append("structure:adversative_mixed")

        # Light empathy bump for explicit reassurance when not dominated by negative cues.
        if has_reassurance and total_hostile < self.config.hostile_intent_threshold:
            matched_cues.append("reassurance_pattern")
            total_empathy += 0.25 if not is_mixed else 0.10

        empathy_score = _clamp01(round(total_empathy, 4))
        directivity_score = _clamp01(round(total_directivity, 4))
        urgency_score = _clamp01(round(total_urgency, 4))
        ambiguity_score = _clamp01(round(total_ambiguity, 4))
        hostile_score = _clamp01(round(total_hostile, 4))
        dismissive_score = _clamp01(round(total_dismissive, 4))

        intent = self._classify_intent(
            normalized=normalized,
            raw_text=raw_text,
            empathy=empathy_score,
            directivity=directivity_score,
            urgency=urgency_score,
            hostile=hostile_score,
            dismissive=dismissive_score,
            has_greeting=has_greeting,
            has_reassurance=has_reassurance,
            has_bad_news=has_bad_news,
            has_information=has_information,
            has_off_topic=has_off_topic,
            is_mixed=is_mixed,
            matched_cues=matched_cues,
        )

        return InputAnalysis(
            intent=intent,
            empathy_score=empathy_score,
            directivity_score=directivity_score,
            urgency_score=urgency_score,
            ambiguity=ambiguity_score,
            is_mixed=is_mixed,
            matched_cues=matched_cues,
        )

    def _classify_intent(
        self,
        *,
        normalized: str,
        raw_text: str,
        empathy: float,
        directivity: float,
        urgency: float,
        hostile: float,
        dismissive: float,
        has_greeting: bool,
        has_reassurance: bool,
        has_bad_news: bool,
        has_information: bool,
        has_off_topic: bool,
        is_mixed: bool,
        matched_cues: list[str],
    ) -> Intent:
        if hostile >= self.config.hostile_intent_threshold:
            return Intent.HOSTILE

        if has_off_topic and not (
            has_bad_news
            or has_information
            or has_reassurance
            or empathy >= self.config.empathy_intent_threshold
        ):
            return Intent.OFF_TOPIC

        if dismissive >= self.config.dismissive_intent_threshold and dismissive >= directivity:
            return Intent.DISMISSIVE

        if (
            directivity >= self.config.directive_intent_threshold
            or urgency >= self.config.urgency_intent_threshold
        ):
            return Intent.DIRECTIVE_COMMAND

        if has_bad_news:
            matched_cues.append("bad_news_pattern")
            return Intent.BAD_NEWS_DELIVERY

        if "?" in raw_text:
            is_open = any(
                re.search(rf"(?<!\w){re.escape(starter)}", normalized)
                for starter in _OPEN_QUESTION_STARTERS
            )
            if is_open:
                matched_cues.append("question:open")
                return Intent.OPEN_QUESTION
            matched_cues.append("question:closed")
            return Intent.CLOSED_QUESTION

        if has_reassurance and not is_mixed:
            return Intent.REASSURANCE

        if empathy >= self.config.empathy_intent_threshold:
            return Intent.EMPATHIC_STATEMENT

        if has_information:
            matched_cues.append("information_pattern")
            return Intent.INFORMATION_GIVING

        if has_greeting:
            matched_cues.append("greeting_pattern")
            return Intent.GREETING

        return Intent.OTHER


def extract_user_facts(
    text: str,
    analysis: InputAnalysis,
    config: Settings,
) -> list[tuple[str, float]]:
    """Extract factual user statements detected by deterministic rules.

    Returns a list of ``(description, saliency)`` tuples to store with ``source="user"``.
    """
    facts: list[tuple[str, float]] = []
    normalized = normalize_text(text)

    if analysis.intent == Intent.HOSTILE:
        facts.append(
            (f'Propos hostile détecté : "{text.strip()}"', config.user_event_saliency_high)
        )
    elif analysis.intent == Intent.BAD_NEWS_DELIVERY:
        facts.append(
            (f'Annonce médicale difficile : "{text.strip()}"', config.user_event_saliency_high)
        )
    elif analysis.is_mixed:
        facts.append(
            (f'Message contradictoire/mixte : "{text.strip()}"', config.user_event_saliency_default)
        )

    if _USER_FACT_PROMISE_RE.search(normalized):
        facts.append(
            (
                f'Engagement concret du soignant : "{text.strip()}"',
                config.user_event_saliency_default,
            )
        )

    return facts


_LEARNED_MODEL_CACHE: dict[tuple[str, str], tuple[Any, Any, dict[str, Any], Any]] = {}


def clear_learned_model_cache() -> None:
    """Clear the process-level singleton cache for loaded CamemBERT checkpoints."""
    _LEARNED_MODEL_CACHE.clear()


class LearnedInputAnalyzer(BaseInputAnalyzer):
    """Multi-task transformer input analyzer with lazy PyTorch/Transformers loading.

    Keeping ML imports inside ``_ensure_loaded`` allows CI to run without GPU or heavy wheels.
    """

    def __init__(
        self,
        config: Settings,
        model_dir: Path | None = None,
        device: str | None = None,
        predictor_fn: Callable[[str], InputAnalysis] | None = None,
    ) -> None:
        self.config = config
        self.model_dir = model_dir or Path(config.learned_analyzer_model_dir)
        self.requested_device = device or config.learned_analyzer_device
        self._predictor_fn = predictor_fn
        self._model: Any = None
        self._tokenizer: Any = None
        self._meta: dict[str, Any] = {}
        self._device: Any = None

    def _ensure_loaded(self) -> None:
        if self._model is not None or self._predictor_fn is not None:
            return
        cache_key = (str(self.model_dir.resolve()), self.requested_device)
        cached = _LEARNED_MODEL_CACHE.get(cache_key)
        if cached is not None:
            self._model, self._tokenizer, self._meta, self._device = cached
            return
        if not (self.model_dir / "weights.pt").exists():
            raise FileNotFoundError(
                f"Learned analyzer checkpoint not found at '{self.model_dir / 'weights.pt'}'. "
                "Run 'python src/train_analyzer.py' first."
            )
        from src.learned_model import load_multitask_checkpoint

        loaded = load_multitask_checkpoint(
            self.model_dir,
            device=self.requested_device,
        )
        _LEARNED_MODEL_CACHE[cache_key] = loaded
        self._model, self._tokenizer, self._meta, self._device = loaded

    def analyze(self, text: str, context: dict[str, Any] | None = None) -> InputAnalysis:
        """Predict intent, 4 continuous scores, and mixed-cue flag for a French utterance."""
        del context
        cleaned = text.strip()
        if not cleaned:
            return InputAnalysis(
                intent=Intent.OTHER,
                empathy_score=0.0,
                directivity_score=0.0,
                urgency_score=0.0,
                ambiguity=0.0,
                is_mixed=False,
                matched_cues=[],
            )

        if self._predictor_fn is not None:
            pred = self._predictor_fn(cleaned)
            return InputAnalysis(
                intent=pred.intent,
                empathy_score=_clamp01(round(pred.empathy_score, 4)),
                directivity_score=_clamp01(round(pred.directivity_score, 4)),
                urgency_score=_clamp01(round(pred.urgency_score, 4)),
                ambiguity=_clamp01(round(pred.ambiguity, 4)),
                is_mixed=bool(pred.is_mixed),
                matched_cues=list(pred.matched_cues),
            )

        import torch

        self._ensure_loaded()
        max_len = int(self._meta.get("max_length", 96))
        intent_labels = self._meta["intent_labels"]

        enc = self._tokenizer(
            [cleaned],
            padding=True,
            truncation=True,
            max_length=max_len,
            return_tensors="pt",
        ).to(self._device)
        with torch.no_grad():
            with torch.amp.autocast(
                "cuda",
                dtype=torch.float16,
                enabled=(self._device.type == "cuda"),
            ):
                logits, scores, mixed_logit = self._model(
                    enc["input_ids"], enc["attention_mask"]
                )
        intent_idx = int(logits.argmax(dim=-1).item())
        intent = Intent(intent_labels[intent_idx])
        score_vals = scores.squeeze(0).float().cpu().tolist()
        mixed_prob = float(torch.sigmoid(mixed_logit).item())

        return InputAnalysis(
            intent=intent,
            empathy_score=_clamp01(round(score_vals[0], 4)),
            directivity_score=_clamp01(round(score_vals[1], 4)),
            urgency_score=_clamp01(round(score_vals[2], 4)),
            ambiguity=_clamp01(round(score_vals[3], 4)),
            is_mixed=(mixed_prob >= 0.5),
            matched_cues=[f"learned_model:{self._meta.get('backbone_name', 'camembert-base')}"],
        )


def fuse_learner_affect(
    analysis: InputAnalysis,
    affect: LearnerAffect | None,
    config: Settings,
) -> InputAnalysis:
    """Apply late fusion of optional webcam ``LearnerAffect`` into text ``InputAnalysis``.

    Returns the original analysis untouched when vision is disabled, weight <= 0, no face
    is detected, or confidence falls below ``config.vision_min_confidence``.
    """
    if (
        affect is None
        or config.vision_weight <= 0.0
        or not affect.face_detected
        or affect.confidence < config.vision_min_confidence
    ):
        return analysis

    w = _clamp01(config.vision_weight) * _clamp01(affect.confidence)
    empathy = analysis.empathy_score
    directivity = analysis.directivity_score
    cues = list(analysis.matched_cues)

    if affect.gaze_averted:
        empathy -= w * config.vision_gaze_empathy_penalty
        cues.append("vision:gaze_averted")

    is_tense = affect.tension_score >= 0.50 or affect.expression in {
        LearnerExpression.ANGRY,
        LearnerExpression.DISGUST,
    }
    if is_tense:
        directivity += w * affect.tension_score * config.vision_tense_directivity_scale
        empathy -= w * 0.20 * affect.tension_score
        cues.append(f"vision:tense_{affect.expression.value}")
    elif not affect.gaze_averted and affect.expression in {
        LearnerExpression.HAPPY,
        LearnerExpression.NEUTRAL,
    }:
        empathy += w * config.vision_warm_empathy_bonus
        cues.append(f"vision:attentive_{affect.expression.value}")

    return InputAnalysis(
        intent=analysis.intent,
        empathy_score=_clamp01(round(empathy, 4)),
        directivity_score=_clamp01(round(directivity, 4)),
        urgency_score=analysis.urgency_score,
        ambiguity=analysis.ambiguity,
        is_mixed=analysis.is_mixed,
        matched_cues=cues,
    )


def create_input_analyzer(
    config: Settings,
    *,
    force_learned: bool = False,
) -> BaseInputAnalyzer:
    """Instantiate the configured input analyzer (rule-based or learned CamemBERT)."""
    if force_learned or config.analyzer_type == "learned":
        return LearnedInputAnalyzer(config)
    return RuleBasedInputAnalyzer(config)
