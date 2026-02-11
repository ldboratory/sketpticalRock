import uuid
import shutil
from pathlib import Path

from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile

from app.schemas.minutes import PipelineResponse

router = APIRouter()

ALLOWED_EXTENSIONS = {".wav", ".mp3", ".m4a", ".flac", ".ogg", ".webm"}


@router.post("/upload", response_model=PipelineResponse)
async def upload_meeting(
    request: Request,
    file: UploadFile = File(..., description="WAV 또는 MP3 오디오 파일"),
    meeting_description: str = Form(
        ..., description='회의 설명 (예: "이 회의는 Q1 로드맵에 관한 회의입니다")'
    ),
    min_speakers: int | None = Form(default=None, description="최소 화자 수 힌트"),
    max_speakers: int | None = Form(default=None, description="최대 화자 수 힌트"),
):
    """회의 녹음 파일을 업로드하고 회의록을 생성합니다."""

    # 파일 확장자 검증
    ext = Path(file.filename or "").suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"지원하지 않는 파일 형식입니다: {ext}. 지원 형식: {ALLOWED_EXTENSIONS}",
        )

    # 업로드 파일 저장
    pipeline = request.app.state.pipeline
    upload_dir: Path = pipeline.settings.upload_dir
    upload_dir.mkdir(parents=True, exist_ok=True)

    file_id = uuid.uuid4().hex[:12]
    saved_path = upload_dir / f"{file_id}{ext}"

    with open(saved_path, "wb") as f:
        shutil.copyfileobj(file.file, f)

    try:
        result = await pipeline.process(
            audio_path=saved_path,
            meeting_description=meeting_description,
            min_speakers=min_speakers,
            max_speakers=max_speakers,
        )
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        # 임시 파일 정리
        saved_path.unlink(missing_ok=True)
