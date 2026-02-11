import logging

from app.schemas.minutes import DiarizationSegment, SpeakerUtterance, TranscriptSegment

logger = logging.getLogger(__name__)


def _overlap(start1: float, end1: float, start2: float, end2: float) -> float:
    """두 시간 구간의 겹치는 길이(초)를 반환합니다."""
    return max(0.0, min(end1, end2) - max(start1, start2))


def align_segments(
    transcript_segments: list[TranscriptSegment],
    diarization_segments: list[DiarizationSegment],
) -> list[SpeakerUtterance]:
    """
    Whisper word-level 타임스탬프와 pyannote 화자 구간을 교차 매핑합니다.

    각 word에 대해 가장 많이 겹치는 diarization segment의 화자를 할당하고,
    같은 화자의 연속 word들을 하나의 SpeakerUtterance로 묶습니다.
    """
    if not diarization_segments:
        return [
            SpeakerUtterance(speaker="SPEAKER_00", start=s.start, end=s.end, text=s.text)
            for s in transcript_segments
        ]

    # 모든 word를 추출 (word-level이 없으면 segment-level로 폴백)
    all_words: list[dict] = []
    for seg in transcript_segments:
        if seg.words:
            all_words.extend(seg.words)
        else:
            all_words.append({
                "start": seg.start,
                "end": seg.end,
                "word": seg.text,
            })

    if not all_words:
        return []

    # 각 word에 화자를 할당
    labeled_words: list[tuple[str, dict]] = []
    for word in all_words:
        w_start = word["start"]
        w_end = word["end"]

        best_speaker = diarization_segments[0].speaker
        best_overlap = 0.0

        for dseg in diarization_segments:
            ov = _overlap(w_start, w_end, dseg.start, dseg.end)
            if ov > best_overlap:
                best_overlap = ov
                best_speaker = dseg.speaker

        labeled_words.append((best_speaker, word))

    # 같은 화자의 연속 word들을 SpeakerUtterance로 그룹핑
    utterances: list[SpeakerUtterance] = []
    current_speaker = labeled_words[0][0]
    current_words: list[dict] = [labeled_words[0][1]]

    for speaker, word in labeled_words[1:]:
        if speaker == current_speaker:
            current_words.append(word)
        else:
            text = " ".join(w["word"].strip() for w in current_words)
            utterances.append(SpeakerUtterance(
                speaker=current_speaker,
                start=current_words[0]["start"],
                end=current_words[-1]["end"],
                text=text,
            ))
            current_speaker = speaker
            current_words = [word]

    # 마지막 그룹 처리
    text = " ".join(w["word"].strip() for w in current_words)
    utterances.append(SpeakerUtterance(
        speaker=current_speaker,
        start=current_words[0]["start"],
        end=current_words[-1]["end"],
        text=text,
    ))

    logger.info("Alignment complete: %d words -> %d utterances", len(all_words), len(utterances))
    return utterances


def merge_utterances(
    utterances: list[SpeakerUtterance],
    max_gap_seconds: float = 2.0,
    max_paragraph_seconds: float = 60.0,
) -> list[SpeakerUtterance]:
    """
    같은 화자의 연속 발화를 병합합니다.

    조건:
    - 같은 화자
    - 시간 간격이 max_gap_seconds 이하
    - 병합 후 총 길이가 max_paragraph_seconds 이하
    """
    if not utterances:
        return []

    merged: list[SpeakerUtterance] = [utterances[0]]

    for utt in utterances[1:]:
        prev = merged[-1]
        gap = utt.start - prev.end
        combined_duration = utt.end - prev.start

        if (
            utt.speaker == prev.speaker
            and gap <= max_gap_seconds
            and combined_duration <= max_paragraph_seconds
        ):
            merged[-1] = SpeakerUtterance(
                speaker=prev.speaker,
                start=prev.start,
                end=utt.end,
                text=prev.text + " " + utt.text,
            )
        else:
            merged.append(utt)

    logger.info("Merge complete: %d -> %d utterances", len(utterances), len(merged))
    return merged


def format_transcript(utterances: list[SpeakerUtterance]) -> str:
    """발화 리스트를 읽기 쉬운 텍스트 형식으로 변환합니다."""
    lines = []
    for utt in utterances:
        ts = _format_time(utt.start)
        lines.append(f"[{ts}] {utt.speaker}: {utt.text}")
    return "\n\n".join(lines)


def _format_time(seconds: float) -> str:
    """초를 HH:MM:SS 형식으로 변환합니다."""
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    return f"{h:02d}:{m:02d}:{s:02d}"
