from __future__ import annotations

from dataclasses import dataclass, field
from pydantic import BaseModel, Field


# ── 파이프라인 내부 데이터 구조 (dataclass) ──

@dataclass
class TranscriptSegment:
    """Whisper가 반환하는 단일 세그먼트."""
    start: float
    end: float
    text: str
    words: list[dict] = field(default_factory=list)


@dataclass
class DiarizationSegment:
    """pyannote가 반환하는 화자 구간."""
    start: float
    end: float
    speaker: str


@dataclass
class SpeakerUtterance:
    """화자가 할당된 발화 단위."""
    speaker: str
    start: float
    end: float
    text: str


# ── API 요청/응답 스키마 (Pydantic) ──

class ActionItem(BaseModel):
    assignee: str = Field(description="담당자")
    task: str = Field(description="할 일")
    deadline: str = Field(default="미정", description="마감일")


class MeetingMinutesOutput(BaseModel):
    summary: str = Field(description="회의 요약 (3-5문장)")
    decisions: list[str] = Field(default_factory=list, description="결정 사항")
    action_items: list[ActionItem] = Field(default_factory=list, description="액션 아이템")
    issues: list[str] = Field(default_factory=list, description="미해결 이슈")
    other_notes: list[str] = Field(default_factory=list, description="기타 메모")


class PipelineResponse(BaseModel):
    status: str
    transcript: str
    minutes: MeetingMinutesOutput
    processing_time_seconds: float
    audio_duration_seconds: float
