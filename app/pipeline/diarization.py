import gc
import logging
from pathlib import Path

from app.schemas.minutes import DiarizationSegment

logger = logging.getLogger(__name__)


class SpeakerDiarizer:
    """pyannote.audio 기반 화자 분리 엔진. 명시적 모델 로드/언로드로 VRAM을 관리합니다."""

    def __init__(self, hf_auth_token: str):
        self._auth_token = hf_auth_token
        self._pipeline = None

    def load_model(self):
        """pyannote 파이프라인을 로드합니다. 최초 실행 시 HuggingFace에서 모델을 다운로드합니다."""
        from pyannote.audio import Pipeline

        logger.info("Loading pyannote speaker diarization pipeline")
        self._pipeline = Pipeline.from_pretrained(
            "pyannote/speaker-diarization-3.1",
            use_auth_token=self._auth_token,
        )

        import torch
        if torch.cuda.is_available():
            self._pipeline.to(torch.device("cuda"))
            logger.info("pyannote pipeline moved to CUDA")

        logger.info("pyannote pipeline loaded")

    def unload_model(self):
        """모델을 메모리에서 해제하고 VRAM을 반환합니다."""
        if self._pipeline is not None:
            del self._pipeline
            self._pipeline = None
            gc.collect()
            try:
                import torch
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except ImportError:
                pass
            logger.info("pyannote pipeline unloaded")

    def diarize(
        self,
        audio_path: Path,
        min_speakers: int | None = None,
        max_speakers: int | None = None,
    ) -> list[DiarizationSegment]:
        """화자 분리를 수행하여 시간순 DiarizationSegment 리스트를 반환합니다."""
        if self._pipeline is None:
            raise RuntimeError(
                "pyannote 파이프라인이 로드되지 않았습니다. load_model()을 먼저 호출하세요."
            )

        logger.info("Diarizing: %s", audio_path.name)

        params = {}
        if min_speakers is not None:
            params["min_speakers"] = min_speakers
        if max_speakers is not None:
            params["max_speakers"] = max_speakers

        diarization = self._pipeline(str(audio_path), **params)

        results = []
        for turn, _, speaker in diarization.itertracks(yield_label=True):
            results.append(DiarizationSegment(
                start=turn.start,
                end=turn.end,
                speaker=speaker,
            ))

        logger.info("Diarization complete: %d segments, speakers=%s",
                     len(results), sorted({s.speaker for s in results}))
        return results
