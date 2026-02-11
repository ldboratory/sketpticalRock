import json
import logging
import time
from pathlib import Path

from app.config import Settings
from app.pipeline.audio import convert_to_wav_16k_mono, get_audio_duration, validate_audio
from app.pipeline.diarization import SpeakerDiarizer
from app.pipeline.llm_summarizer import LLMSummarizer
from app.pipeline.preprocessing import align_segments, format_transcript, merge_utterances
from app.pipeline.stt import WhisperSTT
from app.schemas.minutes import PipelineResponse

logger = logging.getLogger(__name__)


class MeetingPipeline:
    """회의록 생성 파이프라인을 조율합니다. 각 단계를 순차적으로 실행하며 VRAM을 관리합니다."""

    def __init__(self, settings: Settings):
        self.settings = settings
        self._stt = WhisperSTT(
            model_size=settings.whisper_model_size,
            device=settings.whisper_device,
            compute_type=settings.whisper_compute_type,
            language=settings.whisper_language,
        )
        self._diarizer = SpeakerDiarizer(hf_auth_token=settings.hf_auth_token)
        self._summarizer = LLMSummarizer(
            base_url=settings.ollama_base_url,
            model=settings.ollama_model,
            timeout=settings.ollama_timeout,
        )

    async def process(
        self,
        audio_path: Path,
        meeting_description: str,
        min_speakers: int | None = None,
        max_speakers: int | None = None,
    ) -> PipelineResponse:
        """
        전체 파이프라인을 실행합니다.

        순서: 오디오 변환 → STT → 화자 분리 → 전처리 → LLM 요약
        VRAM 관리: Whisper 로드→STT→언로드 → pyannote 로드→분리→언로드 → Ollama(별도 프로세스)
        """
        start_time = time.time()
        wav_path = None

        try:
            # Phase 1: 오디오 검증 및 변환
            logger.info("=== Phase 1: Audio validation & conversion ===")
            info = validate_audio(audio_path)
            audio_duration = info["duration_seconds"]

            max_duration = self.settings.max_audio_duration_minutes * 60
            if audio_duration > max_duration:
                raise ValueError(
                    f"오디오가 너무 깁니다: {audio_duration/60:.0f}분 "
                    f"(최대 {self.settings.max_audio_duration_minutes}분)"
                )

            wav_path = convert_to_wav_16k_mono(audio_path)
            logger.info("Audio duration: %.1f seconds (%.1f minutes)",
                        audio_duration, audio_duration / 60)

            # Phase 2: STT (Whisper)
            logger.info("=== Phase 2: STT (Whisper) ===")
            self._stt.load_model()
            try:
                transcript_segments = self._stt.transcribe(wav_path)
            finally:
                self._stt.unload_model()

            if not transcript_segments:
                raise RuntimeError("STT 결과가 비어있습니다. 오디오에 음성이 포함되어 있는지 확인하세요.")

            # Phase 3: 화자 분리 (pyannote)
            logger.info("=== Phase 3: Speaker Diarization (pyannote) ===")
            self._diarizer.load_model()
            try:
                diar_segments = self._diarizer.diarize(
                    wav_path,
                    min_speakers=min_speakers or self.settings.pyannote_min_speakers,
                    max_speakers=max_speakers or self.settings.pyannote_max_speakers,
                )
            finally:
                self._diarizer.unload_model()

            # Phase 4: 전처리 (정합 + 병합)
            logger.info("=== Phase 4: Preprocessing (alignment + merge) ===")
            utterances = align_segments(transcript_segments, diar_segments)
            utterances = merge_utterances(utterances)
            transcript_text = format_transcript(utterances)

            # Phase 5: LLM 요약
            logger.info("=== Phase 5: LLM Summarization ===")
            minutes = await self._summarizer.summarize(transcript_text, meeting_description)

            # 결과 저장
            self._save_output(audio_path.stem, transcript_text, minutes)

            elapsed = time.time() - start_time
            logger.info("Pipeline complete in %.1f seconds", elapsed)

            return PipelineResponse(
                status="success",
                transcript=transcript_text,
                minutes=minutes,
                processing_time_seconds=round(elapsed, 1),
                audio_duration_seconds=round(audio_duration, 1),
            )

        finally:
            # 변환된 임시 WAV 정리
            if wav_path and wav_path != audio_path and wav_path.exists():
                wav_path.unlink(missing_ok=True)

    def _save_output(self, name: str, transcript: str, minutes) -> None:
        """회의록과 발언록을 파일로 저장합니다."""
        output_dir = self.settings.output_dir
        output_dir.mkdir(parents=True, exist_ok=True)

        # JSON 회의록
        minutes_path = output_dir / f"{name}_minutes.json"
        minutes_path.write_text(
            json.dumps(minutes.model_dump(), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

        # 발언록 텍스트
        transcript_path = output_dir / f"{name}_transcript.txt"
        transcript_path.write_text(transcript, encoding="utf-8")

        logger.info("Output saved: %s, %s", minutes_path, transcript_path)
