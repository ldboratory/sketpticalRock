import json
import logging
from pathlib import Path

import httpx

from app.schemas.minutes import MeetingMinutesOutput

logger = logging.getLogger(__name__)

PROMPT_PATH = Path(__file__).resolve().parent.parent.parent / "prompts" / "summarize_ko.txt"


class LLMSummarizer:
    """Ollama 기반 로컬 LLM 요약 엔진."""

    def __init__(self, base_url: str, model: str, timeout: int):
        self._base_url = base_url.rstrip("/")
        self._model = model
        self._timeout = timeout
        self._prompt_template = self._load_prompt_template()

    def _load_prompt_template(self) -> str:
        return PROMPT_PATH.read_text(encoding="utf-8")

    def _build_prompt(self, transcript: str, meeting_description: str) -> str:
        return self._prompt_template.format(
            meeting_description=meeting_description,
            transcript=transcript,
        )

    async def summarize(
        self, transcript: str, meeting_description: str
    ) -> MeetingMinutesOutput:
        """
        Ollama /api/generate를 호출하여 회의록 요약을 생성합니다.
        JSON 스키마를 format 파라미터로 전달하여 구조화된 출력을 보장합니다.
        파싱 실패 시 1회 재시도합니다.
        """
        prompt = self._build_prompt(transcript, meeting_description)
        json_schema = MeetingMinutesOutput.model_json_schema()

        for attempt in range(2):
            try:
                raw = await self._call_ollama(prompt, json_schema)
                return self._parse_response(raw)
            except (json.JSONDecodeError, ValueError) as e:
                if attempt == 0:
                    logger.warning("LLM 응답 파싱 실패, 재시도합니다: %s", e)
                    prompt += (
                        "\n\n[시스템 알림] 이전 응답이 올바른 JSON이 아니었습니다. "
                        "반드시 유효한 JSON으로만 응답하세요."
                    )
                else:
                    raise RuntimeError(f"LLM 응답을 파싱할 수 없습니다: {e}") from e

        raise RuntimeError("LLM 요약 실패")

    async def _call_ollama(self, prompt: str, json_schema: dict) -> str:
        """Ollama /api/generate 엔드포인트를 호출합니다."""
        payload = {
            "model": self._model,
            "prompt": prompt,
            "format": json_schema,
            "stream": False,
            "options": {
                "temperature": 0.1,
                "num_ctx": 8192,
            },
        }

        logger.info("Calling Ollama: model=%s", self._model)

        async with httpx.AsyncClient(timeout=self._timeout) as client:
            resp = await client.post(
                f"{self._base_url}/api/generate",
                json=payload,
            )
            resp.raise_for_status()

        data = resp.json()
        raw_response = data.get("response", "")
        logger.info("Ollama response received (%d chars)", len(raw_response))
        return raw_response

    def _parse_response(self, raw: str) -> MeetingMinutesOutput:
        """LLM 응답에서 JSON을 추출하여 MeetingMinutesOutput으로 파싱합니다."""
        text = raw.strip()

        # 마크다운 코드블록 제거
        if text.startswith("```"):
            lines = text.split("\n")
            lines = lines[1:]  # 첫 줄(```json) 제거
            if lines and lines[-1].strip() == "```":
                lines = lines[:-1]
            text = "\n".join(lines)

        parsed = json.loads(text)
        return MeetingMinutesOutput.model_validate(parsed)

    async def health_check(self) -> bool:
        """Ollama 서버 연결 상태를 확인합니다."""
        try:
            async with httpx.AsyncClient(timeout=5) as client:
                resp = await client.get(f"{self._base_url}/api/tags")
                return resp.status_code == 200
        except httpx.HTTPError:
            return False
