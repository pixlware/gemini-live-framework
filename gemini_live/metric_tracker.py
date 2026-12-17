"""MetricTracker — built-in session instrumentation for the orchestrator."""

import time
from typing import Optional

from .models import UsageCostData, UsageMetadataData
from .logger import SessionLogger
from .rate_card import COST_PRECISION, calculate_usage_cost


class MetricTracker:
    def __init__(
        self,
        logger: Optional[SessionLogger] = None,
        model: Optional[str] = None,
    ):
        self.model: Optional[str] = model
        self.audio_packets_sent: int = 0
        self.audio_packets_received: int = 0
        self.user_turns: int = 0
        self.model_turns: int = 0
        self.interruptions: int = 0
        self.tool_calls: int = 0
        self.user_word_count: int = 0
        self.model_word_count: int = 0
        self.total_usage: UsageMetadataData = UsageMetadataData()
        self.started_at: Optional[float] = None
        self.ended_at: Optional[float] = None
        self._ttfb_samples: list[float] = []
        self._ttfb_start: Optional[float] = None
        self._last_turn_ttfb: Optional[float] = None
        self._session_logger = logger

    @property
    def logger(self) -> SessionLogger:
        if self._session_logger is None:
            self._session_logger = SessionLogger()
        return self._session_logger

    @logger.setter
    def logger(self, logger: SessionLogger) -> None:
        self._session_logger = logger

    @property
    def total_duration_seconds(self) -> float:
        if self.started_at is None:
            return 0.0
        end = self.ended_at if self.ended_at is not None else time.monotonic()
        return end - self.started_at

    def start(self) -> None:
        self.started_at = time.monotonic()
        self.ended_at = None

    def stop(self, log_summary: bool = False) -> None:
        self.ended_at = time.monotonic()
        if log_summary:
            self.logger.info("[MetricTracker] Session summary", session_metrics=self.to_dict())

    def on_audio_sent(self) -> None:
        self.audio_packets_sent += 1

    def on_audio_received(self) -> None:
        self.audio_packets_received += 1

    def on_user_turn(self) -> None:
        self.user_turns += 1

    def on_model_turn(self) -> None:
        self.model_turns += 1

    def on_interruption(self) -> None:
        self.interruptions += 1

    def on_tool_call(self) -> None:
        self.tool_calls += 1

    def on_user_transcript(self, text: str) -> None:
        self.user_word_count += len(text.split())

    def on_model_transcript(self, text: str) -> None:
        self.model_word_count += len(text.split())

    def on_ttfb_start(self) -> None:
        """Mark the moment the user finishes speaking (start the TTFB clock)."""
        self._ttfb_start = time.monotonic()
        self._last_turn_ttfb = None

    def on_ttfb_end(self) -> None:
        """Record a TTFB sample when the first model audio byte arrives."""
        if self._ttfb_start is not None:
            sample = time.monotonic() - self._ttfb_start
            self._ttfb_samples.append(sample)
            self._last_turn_ttfb = sample
            self._ttfb_start = None

    def on_ttfb_cancel(self) -> None:
        """Discard a pending TTFB measurement (e.g. on interruption)."""
        self._ttfb_start = None
        self._last_turn_ttfb = None

    def consume_last_ttfb(self) -> Optional[float]:
        """Return and clear the most recently recorded TTFB sample."""
        ttfb = self._last_turn_ttfb
        self._last_turn_ttfb = None
        return ttfb

    @property
    def avg_ttfb(self) -> Optional[float]:
        if not self._ttfb_samples:
            return None
        return sum(self._ttfb_samples) / len(self._ttfb_samples)

    def on_usage_metadata(self, data: UsageMetadataData) -> None:
        self.total_usage.prompt_token_count += data.prompt_token_count
        self.total_usage.prompt_text_token_count += data.prompt_text_token_count
        self.total_usage.prompt_audio_token_count += data.prompt_audio_token_count
        self.total_usage.prompt_video_token_count += data.prompt_video_token_count

        self.total_usage.response_token_count += data.response_token_count
        self.total_usage.response_text_token_count += data.response_text_token_count
        self.total_usage.response_audio_token_count += data.response_audio_token_count
        self.total_usage.response_video_token_count += data.response_video_token_count

        self.total_usage.total_token_count += data.total_token_count
        self.total_usage.thoughts_token_count += data.thoughts_token_count
        self.total_usage.tool_use_prompt_token_count += data.tool_use_prompt_token_count
        self.total_usage.cached_content_token_count += data.cached_content_token_count

        if self.model is not None:
            self.total_usage.cost = calculate_usage_cost(self.total_usage, self.model)
        else:
            prev = self.total_usage.cost
            curr = data.cost
            self.total_usage.cost = UsageCostData(
                currency=curr.currency or prev.currency,
                prompt_cost=round(prev.prompt_cost + curr.prompt_cost, COST_PRECISION),
                prompt_text_cost=round(prev.prompt_text_cost + curr.prompt_text_cost, COST_PRECISION),
                prompt_audio_cost=round(prev.prompt_audio_cost + curr.prompt_audio_cost, COST_PRECISION),
                prompt_video_cost=round(prev.prompt_video_cost + curr.prompt_video_cost, COST_PRECISION),
                response_cost=round(prev.response_cost + curr.response_cost, COST_PRECISION),
                response_text_cost=round(prev.response_text_cost + curr.response_text_cost, COST_PRECISION),
                response_audio_cost=round(prev.response_audio_cost + curr.response_audio_cost, COST_PRECISION),
                response_video_cost=round(prev.response_video_cost + curr.response_video_cost, COST_PRECISION),
                thoughts_cost=round(prev.thoughts_cost + curr.thoughts_cost, COST_PRECISION),
                tool_use_prompt_cost=round(prev.tool_use_prompt_cost + curr.tool_use_prompt_cost, COST_PRECISION),
                cached_content_cost=round(prev.cached_content_cost + curr.cached_content_cost, COST_PRECISION),
                total_cost=round(prev.total_cost + curr.total_cost, COST_PRECISION),
            )

    def to_dict(self) -> dict:
        return {
            "audio_packets_sent": self.audio_packets_sent,
            "audio_packets_received": self.audio_packets_received,
            "user_turns": self.user_turns,
            "model_turns": self.model_turns,
            "interruptions": self.interruptions,
            "tool_calls": self.tool_calls,
            "user_word_count": self.user_word_count,
            "model_word_count": self.model_word_count,
            "started_at": self.started_at,
            "ended_at": self.ended_at,
            "total_duration_seconds": round(self.total_duration_seconds, 2),
            "avg_ttfb": round(self.avg_ttfb, 4) if self.avg_ttfb is not None else None,
            "ttfb_samples": [round(s, 4) for s in self._ttfb_samples],
            "total_usage": self.total_usage.model_dump(),
        }
