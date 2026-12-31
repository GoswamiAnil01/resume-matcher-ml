from fastapi.testclient import TestClient

from app.extractor import clean_text, extract_skills
from app.main import app


def test_clean_and_extract_skills() -> None:
    assert clean_text("  Python\n\t NextJS   FastAPI ") == "python nextjs fastapi"
    skills = extract_skills(
        "Built SaaS apps with Python, FastAPI, NextJS, PostgreSQL, Docker, and PyTorch."
    )
    assert skills == [
        "docker",
        "fastapi",
        "next.js",
        "postgresql",
        "python",
        "pytorch",
    ]


def test_api_health_and_extract() -> None:
    client = TestClient(app)
    assert client.get("/api/health").status_code == 200
    res = client.post(
        "/api/extract",
        json={"text": "Experience with React, TypeScript, Django, and Cypress."},
    )
    assert res.status_code == 200
    data = res.json()
    assert data["cleaned_length"] > 0
    assert data["skills"] == ["cypress", "django", "react", "typescript"]
