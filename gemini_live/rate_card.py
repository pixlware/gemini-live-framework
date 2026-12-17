"""Model rate cards and token-to-cost calculation for Gemini Live sessions."""

from typing import Optional

from pydantic import BaseModel, ConfigDict

from .models import UsageCostData, UsageMetadataData

TOKENS_PER_MILLION = 1_000_000
COST_PRECISION = 8

_MODEL_PREFIXES = (
    "publishers/google/models/",
    "models/",
)


class ModelRateCard(BaseModel):
    """Per-1M-token pricing rates for a Gemini Live model."""

    model_config = ConfigDict(frozen=True)

    currency: str = "USD"
    input_text: float = 0.0
    input_audio: float = 0.0
    input_video: float = 0.0
    input_cached: float = 0.0
    output_text: float = 0.0
    output_audio: float = 0.0
    output_video: float = 0.0


MODEL_RATE_CARDS: dict[str, ModelRateCard] = {
    "gemini-4-live": ModelRateCard(
        input_text=0.75,
        input_audio=3.00,
        input_video=1.00,
        output_text=4.50,
        output_audio=12.00,
    ),
    "gemini-3.8-live": ModelRateCard(
        input_text=0.75,
        input_audio=3.00,
        input_video=1.00,
        output_text=4.50,
        output_audio=12.00,
    ),
    "gemini-3.8-live-extended-thinking": ModelRateCard(
        input_text=0.75,
        input_audio=3.00,
        input_video=1.00,
        output_text=4.50,
        output_audio=12.00,
    ),
}


def normalize_model_name(model: str) -> str:
    """Normalize a model ID by trimming whitespace, lowercasing, and stripping path prefixes."""
    normalized = model.strip().lower()
    for prefix in _MODEL_PREFIXES:
        if normalized.startswith(prefix):
            return normalized[len(prefix):]
    return normalized


def get_rate_card(model: Optional[str]) -> Optional[ModelRateCard]:
    """Return the rate card for *model*, or None if no rate card is registered."""
    if not model:
        return None
    return MODEL_RATE_CARDS.get(normalize_model_name(model))


def _token_cost(tokens: int, rate_per_million: float) -> float:
    return (tokens * rate_per_million) / TOKENS_PER_MILLION


def calculate_usage_cost(
    usage: UsageMetadataData,
    model: Optional[str],
) -> UsageCostData:
    """Calculate USD cost breakdown for *usage* under *model*'s rate card.

    Returns a zeroed ``UsageCostData`` if *model* is not in ``MODEL_RATE_CARDS``.
    """
    rate_card = get_rate_card(model)
    if rate_card is None:
        return UsageCostData()

    prompt_text_tokens = usage.prompt_text_token_count
    prompt_audio_tokens = usage.prompt_audio_token_count
    prompt_video_tokens = usage.prompt_video_token_count
    if (
        prompt_text_tokens + prompt_audio_tokens + prompt_video_tokens == 0
        and usage.prompt_token_count > 0
    ):
        prompt_text_tokens = usage.prompt_token_count

    response_text_tokens = usage.response_text_token_count
    response_audio_tokens = usage.response_audio_token_count
    response_video_tokens = usage.response_video_token_count
    if (
        response_text_tokens + response_audio_tokens + response_video_tokens == 0
        and usage.response_token_count > 0
    ):
        response_text_tokens = usage.response_token_count

    prompt_text_cost = _token_cost(prompt_text_tokens, rate_card.input_text)
    prompt_audio_cost = _token_cost(prompt_audio_tokens, rate_card.input_audio)
    prompt_video_cost = _token_cost(prompt_video_tokens, rate_card.input_video)
    tool_use_prompt_cost = _token_cost(usage.tool_use_prompt_token_count, rate_card.input_text)
    cached_content_cost = _token_cost(usage.cached_content_token_count, rate_card.input_cached)
    prompt_cost = (
        prompt_text_cost
        + prompt_audio_cost
        + prompt_video_cost
        + tool_use_prompt_cost
        + cached_content_cost
    )

    response_text_cost = _token_cost(response_text_tokens, rate_card.output_text)
    response_audio_cost = _token_cost(response_audio_tokens, rate_card.output_audio)
    response_video_cost = _token_cost(response_video_tokens, rate_card.output_video)
    thoughts_cost = _token_cost(usage.thoughts_token_count, rate_card.output_text)
    response_cost = (
        response_text_cost
        + response_audio_cost
        + response_video_cost
        + thoughts_cost
    )

    total_cost = prompt_cost + response_cost

    return UsageCostData(
        currency=rate_card.currency,
        prompt_cost=round(prompt_cost, COST_PRECISION),
        prompt_text_cost=round(prompt_text_cost, COST_PRECISION),
        prompt_audio_cost=round(prompt_audio_cost, COST_PRECISION),
        prompt_video_cost=round(prompt_video_cost, COST_PRECISION),
        response_cost=round(response_cost, COST_PRECISION),
        response_text_cost=round(response_text_cost, COST_PRECISION),
        response_audio_cost=round(response_audio_cost, COST_PRECISION),
        response_video_cost=round(response_video_cost, COST_PRECISION),
        thoughts_cost=round(thoughts_cost, COST_PRECISION),
        tool_use_prompt_cost=round(tool_use_prompt_cost, COST_PRECISION),
        cached_content_cost=round(cached_content_cost, COST_PRECISION),
        total_cost=round(total_cost, COST_PRECISION),
    )
