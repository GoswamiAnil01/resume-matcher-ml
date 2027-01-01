from app.scorer import score_resume_against_jd, tfidf_cosine_similarity


def test_similarity_bounds_and_empty_inputs() -> None:
    assert tfidf_cosine_similarity("", "python fastapi") == 0.0
    assert tfidf_cosine_similarity("   ", "") == 0.0
    identical = tfidf_cosine_similarity(
        "Python FastAPI Docker PostgreSQL",
        "Python FastAPI Docker PostgreSQL",
    )
    assert 0.99 <= identical <= 1.0
    unrelated = tfidf_cosine_similarity("gardening roses soil", "python docker api")
    assert unrelated == 0.0


def test_score_resume_matched_and_missing_skills() -> None:
    resume = "Senior engineer experienced with Python, FastAPI, React, TypeScript, and Docker."
    jd = "Looking for Python, FastAPI, Next.js, PostgreSQL, and Docker developer."
    result = score_resume_against_jd(resume, jd)

    assert 0.0 <= result.score <= 100.0
    assert result.matched_skills == ["docker", "fastapi", "python"]
    assert result.missing_skills == ["next.js", "postgresql"]
    assert result.similarity > 0.0
