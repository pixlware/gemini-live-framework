import base64
import json
from typing import AsyncIterator, Optional

from starlette.types import Message

from .base_transport import BaseTransport, TransportClosed
from ..models import AudioFormat, Data, EventData, InterruptionData


class VobizTransport(BaseTransport):
    input_audio_format: AudioFormat = AudioFormat.MULAW
    input_audio_sample_rate: int = 8000
    input_audio_chunk_size: int = 512
    output_audio_format: AudioFormat = AudioFormat.MULAW
    output_audio_sample_rate: int = 8000
    output_audio_chunk_size: int = 160

    stream_sid: Optional[str] = None
    call_uuid: Optional[str] = None

    async def receive_message(self, message: Message) -> AsyncIterator[Data]:
        if "text" not in message or not message["text"]:
            return

        payload = json.loads(message["text"])
        event = payload.get("event")

        if event == "connected":
            self.logger.info("[VobizTransport] Connected event received")

        elif event == "start":
            start_data = payload.get("start", {})
            self.stream_sid = (
                payload.get("stream_sid")
                or payload.get("streamSid")
                or payload.get("streamId")
                or start_data.get("stream_sid")
                or start_data.get("streamSid")
                or start_data.get("streamId")
            )
            self.call_uuid = (
                payload.get("call_uuid")
                or payload.get("callUuid")
                or payload.get("callId")
                or start_data.get("call_uuid")
                or start_data.get("callUuid")
                or start_data.get("callId")
            )
            self.logger.info(
                f"[VobizTransport] Stream started: stream_sid={self.stream_sid}, call_uuid={self.call_uuid}"
            )
            yield EventData(event="start", data=start_data)

        elif event == "media":
            media_payload = payload.get("media", {}).get("payload")
            if media_payload:
                async for data in self._yield_audio(base64.b64decode(media_payload)):
                    yield data

        elif event in ("playedStream", "clearedAudio", "mark"):
            yield EventData(event=event, data=payload.get(event, payload))

        elif event == "dtmf":
            yield EventData(event="dtmf", data=payload.get("dtmf", {}))

        elif event == "stop":
            self.logger.info(
                f"[VobizTransport] Stream stopped: stream_sid={self.stream_sid}, call_uuid={self.call_uuid}"
            )
            raise TransportClosed

    async def send_audio(self, raw: bytes) -> None:
        encoded = base64.b64encode(raw).decode("utf-8")
        await self.websocket.send_text(
            json.dumps(
                {
                    "event": "playAudio",
                    "stream_sid": self.stream_sid,
                    "streamId": self.stream_sid,
                    "media": {
                        "contentType": "audio/x-mulaw",
                        "sampleRate": 8000,
                        "payload": encoded,
                    },
                }
            )
        )

    async def send_interruption(self, data: InterruptionData) -> None:
        self._ensure_connected()
        await self.websocket.send_text(
            json.dumps(
                {
                    "event": "clearAudio",
                    "stream_sid": self.stream_sid,
                    "streamId": self.stream_sid,
                }
            )
        )

    async def send_event(self, data: EventData) -> None:
        self._ensure_connected()
        message = {
            "event": data.event,
            "stream_sid": self.stream_sid,
            "streamId": self.stream_sid,
        }
        if data.data:
            message[data.event] = data.data
        await self.websocket.send_text(json.dumps(message))
