from app.pipeline.preprocessing import (
    align_segments,
    format_transcript,
    merge_utterances,
)
from app.schemas.minutes import DiarizationSegment, SpeakerUtterance, TranscriptSegment


def _make_words(start: float, end: float, text: str) -> list[dict]:
    """간단한 word 리스트 생성 헬퍼."""
    words = text.split()
    if not words:
        return []
    duration = end - start
    word_dur = duration / len(words)
    return [
        {
            "start": start + i * word_dur,
            "end": start + (i + 1) * word_dur,
            "word": w,
            "probability": 0.95,
        }
        for i, w in enumerate(words)
    ]


class TestAlignSegments:
    def test_single_speaker(self):
        """모든 단어가 하나의 화자 구간에 속하는 경우."""
        transcript = [
            TranscriptSegment(
                start=0, end=5, text="안녕하세요 회의 시작합니다",
                words=_make_words(0, 5, "안녕하세요 회의 시작합니다"),
            ),
        ]
        diarization = [DiarizationSegment(start=0, end=10, speaker="SPEAKER_00")]

        result = align_segments(transcript, diarization)
        assert len(result) == 1
        assert result[0].speaker == "SPEAKER_00"
        assert "안녕하세요" in result[0].text

    def test_two_speakers(self):
        """화자가 중간에 바뀌는 경우."""
        transcript = [
            TranscriptSegment(
                start=0, end=6, text="첫번째 두번째 세번째",
                words=_make_words(0, 6, "첫번째 두번째 세번째"),
            ),
        ]
        diarization = [
            DiarizationSegment(start=0, end=3, speaker="SPEAKER_00"),
            DiarizationSegment(start=3, end=6, speaker="SPEAKER_01"),
        ]

        result = align_segments(transcript, diarization)
        speakers = [u.speaker for u in result]
        # 첫 번째 word(0-2)는 SPEAKER_00, 세 번째 word(4-6)는 SPEAKER_01
        assert "SPEAKER_00" in speakers
        assert "SPEAKER_01" in speakers

    def test_empty_diarization_fallback(self):
        """화자 분리 결과가 없으면 SPEAKER_00으로 폴백."""
        transcript = [
            TranscriptSegment(start=0, end=5, text="테스트 발언", words=[]),
        ]
        result = align_segments(transcript, [])
        assert len(result) == 1
        assert result[0].speaker == "SPEAKER_00"

    def test_no_words_fallback(self):
        """word-level 타임스탬프가 없으면 segment-level로 폴백."""
        transcript = [
            TranscriptSegment(start=0, end=5, text="세그먼트 레벨", words=[]),
        ]
        diarization = [DiarizationSegment(start=0, end=10, speaker="SPEAKER_00")]

        result = align_segments(transcript, diarization)
        assert len(result) == 1
        assert result[0].text == "세그먼트 레벨"


class TestMergeUtterances:
    def test_merge_same_speaker_close(self):
        """같은 화자의 가까운 발화는 병합되어야 함."""
        utterances = [
            SpeakerUtterance(speaker="A", start=0, end=3, text="첫 번째"),
            SpeakerUtterance(speaker="A", start=3.5, end=6, text="두 번째"),
        ]
        result = merge_utterances(utterances, max_gap_seconds=2.0)
        assert len(result) == 1
        assert "첫 번째" in result[0].text
        assert "두 번째" in result[0].text

    def test_no_merge_different_speaker(self):
        """다른 화자의 발화는 병합되지 않아야 함."""
        utterances = [
            SpeakerUtterance(speaker="A", start=0, end=3, text="A 발언"),
            SpeakerUtterance(speaker="B", start=3.5, end=6, text="B 발언"),
        ]
        result = merge_utterances(utterances, max_gap_seconds=2.0)
        assert len(result) == 2

    def test_no_merge_large_gap(self):
        """간격이 크면 같은 화자라도 병합되지 않아야 함."""
        utterances = [
            SpeakerUtterance(speaker="A", start=0, end=3, text="첫 번째"),
            SpeakerUtterance(speaker="A", start=10, end=13, text="두 번째"),
        ]
        result = merge_utterances(utterances, max_gap_seconds=2.0)
        assert len(result) == 2

    def test_empty_input(self):
        """빈 입력은 빈 결과를 반환해야 함."""
        assert merge_utterances([]) == []


class TestFormatTranscript:
    def test_basic_format(self):
        """기본 포맷팅 확인."""
        utterances = [
            SpeakerUtterance(speaker="김팀장", start=65, end=120, text="회의를 시작하겠습니다"),
        ]
        result = format_transcript(utterances)
        assert "[00:01:05]" in result
        assert "김팀장" in result
        assert "회의를 시작하겠습니다" in result
