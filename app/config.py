from pydantic_settings import BaseSettings
from pathlib import Path


class Settings(BaseSettings):
    # Paths
    upload_dir: Path = Path("uploads")
    output_dir: Path = Path("outputs")

    # Whisper
    whisper_model_size: str = "large-v3"
    whisper_device: str = "auto"
    whisper_compute_type: str = "float16"
    whisper_language: str = "ko"

    # pyannote
    hf_auth_token: str = ""
    pyannote_min_speakers: int = 2
    pyannote_max_speakers: int = 10

    # Ollama
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "qwen2.5:7b-instruct"
    ollama_timeout: int = 300

    # Pipeline
    max_audio_duration_minutes: int = 180

    model_config = {
        "env_file": ".env",
        "env_prefix": "MM_",
    }


settings = Settings()
