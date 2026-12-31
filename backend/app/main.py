from fastapi import FastAPI
from pydantic import BaseModel, Field

from .extractor import clean_text, extract_skills

app = FastAPI(
    title="Resume Matcher ML API",
    version="0.1.0",
    description="Text cleaning and technical skill extraction service (M1).",
)


class ExtractRequest(BaseModel):
    text: str = Field(..., min_length=1)


class ExtractResponse(BaseModel):
    cleaned_length: int
    skills: list[str]


@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ok", "service": "resume-matcher-ml"}


@app.post("/api/extract", response_model=ExtractResponse)
def extract(payload: ExtractRequest) -> ExtractResponse:
    cleaned = clean_text(payload.text)
    return ExtractResponse(
        cleaned_length=len(cleaned),
        skills=extract_skills(cleaned),
    )
