import datetime
from enum import Enum
from typing import Optional
from pydantic import BaseModel, Field
from google.genai import types

class AudioFormat(Enum):
    PCM16 = "pcm16"
    MULAW = "mulaw"

class Role(Enum):
    USER = "user"
    MODEL = "model"

class ConversationState(Enum):
    INITIAL = "initial"
    USER_TALKING = "user_talking"
    MODEL_TALKING = "model_talking"
    WAITING_FOR_MODEL = "waiting_for_model"
    WAITING_FOR_USER = "waiting_for_user"

class Data(BaseModel):
    pass

class AudioData(Data):
    data: bytes
    format: AudioFormat
    sample_rate: int

class TextData(Data):
    text: str

class TranscriptData(Data):
    role: Role
    text: str
    final: bool = False
    interrupted: bool = False
    interim: bool = False

class EventData(Data):
    event: str
    data: dict = {}

class InterruptionData(Data):
    audio_chunks: int = 0

class TurnCompleteData(Data):
    """Emitted with TURN_COMPLETE; ``audio_chunks`` counts model audio frames in that turn."""

    audio_chunks: int = 0

class ToolCallData(Data):
    id: str
    name: str
    args: dict

class ToolCallEventData(Data):
    id: str
    name: str
    behavior: types.Behavior = types.Behavior.UNSPECIFIED

class ToolCompleteData(Data):
    id: str
    name: str
    success: bool = True

class ToolCallCancellationData(Data):
    ids: list[str]

class VoiceActivityData(Data):
    role: Role
    voice_activity_type: types.VoiceActivityType
    audio_offset: Optional[str] = None

class TranscriptEntry(BaseModel):
    role: Role
    text: str
    timestamp: datetime.datetime
    interrupted: bool = False

class UsageCostData(Data):
    currency: str = "USD"
    prompt_cost: float = 0.0
    prompt_text_cost: float = 0.0
    prompt_audio_cost: float = 0.0
    prompt_video_cost: float = 0.0
    response_cost: float = 0.0
    response_text_cost: float = 0.0
    response_audio_cost: float = 0.0
    response_video_cost: float = 0.0
    thoughts_cost: float = 0.0
    tool_use_prompt_cost: float = 0.0
    cached_content_cost: float = 0.0
    total_cost: float = 0.0

class UsageMetadataData(Data):
    prompt_token_count: int = 0
    prompt_text_token_count: int = 0
    prompt_audio_token_count: int = 0
    prompt_video_token_count: int = 0
    response_token_count: int = 0
    response_text_token_count: int = 0
    response_audio_token_count: int = 0
    response_video_token_count: int = 0
    total_token_count: int = 0
    thoughts_token_count: int = 0
    tool_use_prompt_token_count: int = 0
    cached_content_token_count: int = 0
    cost: UsageCostData = Field(default_factory=UsageCostData)


class TurnStateData(Data):
    old_state: ConversationState
    new_state: ConversationState
    ttfb: Optional[float] = None


class UsageData(Data):
    turn_usage: UsageMetadataData
    total_usage: UsageMetadataData
