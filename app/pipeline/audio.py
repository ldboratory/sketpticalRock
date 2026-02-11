import json
import logging
import subprocess
from pathlib import Path

logger = logging.getLogger(__name__)


def validate_audio(file_path: Path) -> dict:
    """ffprobe로 오디오 파일을 검증하고 메타데이터를 반환합니다."""
    cmd = [
        "ffprobe", "-v", "quiet",
        "-print_format", "json",
        "-show_format", "-show_streams",
        str(file_path),
    ]
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, check=True)
    except FileNotFoundError:
        raise RuntimeError("ffmpeg/ffprobe가 설치되어 있지 않습니다. ffmpeg를 설치해 주세요.")
    except subprocess.CalledProcessError as e:
        raise ValueError(f"오디오 파일을 읽을 수 없습니다: {e.stderr}")

    probe = json.loads(result.stdout)
    fmt = probe.get("format", {})
    duration = float(fmt.get("duration", 0))

    return {
        "duration_seconds": duration,
        "format_name": fmt.get("format_name", ""),
        "size_bytes": int(fmt.get("size", 0)),
    }


def get_audio_duration(file_path: Path) -> float:
    """오디오 파일의 길이를 초 단위로 반환합니다."""
    info = validate_audio(file_path)
    return info["duration_seconds"]


def convert_to_wav_16k_mono(input_path: Path, output_path: Path | None = None) -> Path:
    """FFmpeg로 입력 오디오를 16kHz mono WAV로 변환합니다."""
    if output_path is None:
        output_path = input_path.with_suffix(".converted.wav")

    cmd = [
        "ffmpeg", "-y",
        "-i", str(input_path),
        "-ar", "16000",
        "-ac", "1",
        "-f", "wav",
        str(output_path),
    ]
    try:
        subprocess.run(cmd, capture_output=True, text=True, check=True)
    except FileNotFoundError:
        raise RuntimeError("ffmpeg가 설치되어 있지 않습니다.")
    except subprocess.CalledProcessError as e:
        raise RuntimeError(f"오디오 변환 실패: {e.stderr}")

    logger.info("Audio converted: %s -> %s", input_path.name, output_path.name)
    return output_path
