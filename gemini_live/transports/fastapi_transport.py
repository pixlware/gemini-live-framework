from typing import AsyncIterator

import logging

from starlette.types import Message

from .base_transport import BaseTransport
from ..models import (
    Data,
    EventData,
    InterruptionData,
    TextData,
    ToolCallCancellationData,
    ToolCallEventData,
    ToolCompleteData,
    TranscriptData,
    TurnCompleteData,
    TurnStateData,
    UsageData,
    VoiceActivityData,
)

logger = logging.getLogger(__name__)


class FastapiTransport(BaseTransport):
    async def receive_message(self, message: Message) -> AsyncIterator[Data]:
        if "bytes" in message and message["bytes"]:
            async for data in self._yield_audio(message["bytes"]):
                yield data
        elif "text" in message and message["text"]:
            yield TextData(text=message["text"])

    async def send_audio(self, raw: bytes) -> None:
        await self.websocket.send_bytes(raw)

    async def _send_json(self, msg_type: str, data: Data) -> None:
        self._ensure_connected()
        await self.websocket.send_json({"type": msg_type, "data": data.model_dump(mode="json")})

    async def send_text(self, data: TextData) -> None:
        await self._send_json("text", data)

    async def send_transcript(self, data: TranscriptData) -> None:
        await self._send_json("transcript", data)

    async def send_interruption(self, data: InterruptionData) -> None:
        await self._send_json("interruption", data)

    async def send_turn_complete(self, data: TurnCompleteData) -> None:
        await self._send_json("turn_complete", data)

    async def send_voice_activity(self, data: VoiceActivityData) -> None:
        await self._send_json("voice_activity", data)

    async def send_event(self, data: EventData) -> None:
        await self._send_json("event", data)

    async def send_turn_state(self, data: TurnStateData) -> None:
        await self._send_json("turn_state", data)

    async def send_usage(self, data: UsageData) -> None:
        await self._send_json("usage", data)

    async def send_tool_call(self, data: ToolCallEventData) -> None:
        await self._send_json("tool_call", data)

    async def send_tool_complete(self, data: ToolCompleteData) -> None:
        await self._send_json("tool_complete", data)

    async def send_tool_cancellation(self, data: ToolCallCancellationData) -> None:
        await self._send_json("tool_cancellation", data)
