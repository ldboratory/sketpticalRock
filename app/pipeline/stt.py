import gc
import logging
from pathlib import Path

from app.schemas.minutes import TranscriptSegment

logger = logging.getLogger(__name__)


class WhisperSTT:
    """faster-whisper 기반 STT 엔진. 명시적 모델 로드/언로드로 VRAM을 관리합니다."""

    def __init__(self, model_size: str, device: str, compute_type: str, language: str):
        self._model_size = model_size
        self._device = device
        self._compute_type = compute_type
        self._language = language
        self._model = None

    def load_model(self):
        """Whisper 모델을 VRAM/RAM에 로드합니다."""
        from faster_whisper import WhisperModel

        device = self._device
        if device == "auto":
            import torch
            device = "cuda" if torch.cuda.is_available() else "cpu"

        logger.info(
            "Loading Whisper model: size=%s, device=%s, compute=%s",
            self._model_size, device, self._compute_type,
        )
        self._model = WhisperModel(
            self._model_size,
            device=device,
            compute_type=self._compute_type,
        )
        logger.info("Whisper model loaded")

    def unload_model(self):
        """모델을 메모리에서 해제하고 VRAM을 반환합니다."""
        if self._model is not None:
            del self._model
            self._model = None
            gc.collect()
            try:
                import torch
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except ImportError:
                pass
            logger.info("Whisper model unloaded")

    def transcribe(self, audio_path: Path) -> list[TranscriptSegment]:
        """
        오디오 파일을 텍스트로 변환합니다.
        word-level 타임스탬프를 포함한 세그먼트 리스트를 반환합니다.
        """
        if self._model is None:
            raise RuntimeError("Whisper 모델이 로드되지 않았습니다. load_model()을 먼저 호출하세요.")

        logger.info("Transcribing: %s", audio_path.name)

        segments_iter, info = self._model.transcribe(
            str(audio_path),
            language=self._language,
            beam_size=5,
            word_timestamps=True,
            vad_filter=True,
            vad_parameters={"min_silence_duration_ms": 500},
        )

        logger.info(
            "Detected language: %s (prob=%.2f), duration=%.1fs",
            info.language, info.language_probability, info.duration,
        )

        results = []
        for seg in segments_iter:
            words = [
                {
                    "start": w.start,
                    "end": w.end,
                    "word": w.word,
                    "probability": w.probability,
                }
                for w in (seg.words or [])
            ]
            results.append(TranscriptSegment(
                start=seg.start,
                end=seg.end,
                text=seg.text.strip(),
                words=words,
            ))

        logger.info("Transcription complete: %d segments", len(results))
        return results
