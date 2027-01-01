import math
import re
from collections import Counter
from dataclasses import dataclass

from .extractor import clean_text, extract_skills

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_STOPWORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "by", "for", "from",
        "in", "is", "it", "of", "on", "or", "that", "the", "to", "with",
    }
)


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN_RE.findall(clean_text(text)) if t not in _STOPWORDS]


def tfidf_cosine_similarity(text_a: str, text_b: str) -> float:
    """Compute smoothed two-document TF-IDF cosine similarity in [0.0, 1.0]."""
    tokens_a = tokenize(text_a)
    tokens_b = tokenize(text_b)
    if not tokens_a or not tokens_b:
        return 0.0

    counts_a = Counter(tokens_a)
    counts_b = Counter(tokens_b)
    vocab = set(counts_a) | set(counts_b)

    vec_a: dict[str, float] = {}
    vec_b: dict[str, float] = {}
    for term in vocab:
        df = int(term in counts_a) + int(term in counts_b)
        idf = math.log((1 + 2) / (1 + df)) + 1.0
        if term in counts_a:
            vec_a[term] = (counts_a[term] / len(tokens_a)) * idf
        if term in counts_b:
            vec_b[term] = (counts_b[term] / len(tokens_b)) * idf

    dot = sum(vec_a[t] * vec_b[t] for t in vec_a.keys() & vec_b.keys())
    norm_a = math.sqrt(sum(v * v for v in vec_a.values()))
    norm_b = math.sqrt(sum(v * v for v in vec_b.values()))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return max(0.0, min(1.0, dot / (norm_a * norm_b)))


@dataclass(frozen=True)
class MatchResult:
    score: float
    matched_skills: list[str]
    missing_skills: list[str]
    similarity: float


def score_resume_against_jd(resume_text: str, job_description: str) -> MatchResult:
    """Score compatibility (0–100) blending TF-IDF similarity and canonical skill overlap."""
    similarity = tfidf_cosine_similarity(resume_text, job_description)
    resume_skills = set(extract_skills(resume_text))
    jd_skills = set(extract_skills(job_description))

    matched = sorted(resume_skills & jd_skills)
    missing = sorted(jd_skills - resume_skills)

    if jd_skills:
        skill_ratio = len(matched) / len(jd_skills)
        blended = (0.4 * similarity) + (0.6 * skill_ratio)
    else:
        blended = similarity

    return MatchResult(
        score=round(blended * 100, 1),
        matched_skills=matched,
        missing_skills=missing,
        similarity=round(similarity, 4),
    )
