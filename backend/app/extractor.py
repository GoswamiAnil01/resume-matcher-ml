import re

KNOWN_SKILLS: tuple[str, ...] = (
    "python",
    "javascript",
    "typescript",
    "react",
    "next.js",
    "nextjs",
    "fastapi",
    "django",
    "node.js",
    "postgresql",
    "mysql",
    "mongodb",
    "docker",
    "aws",
    "gcp",
    "ci/cd",
    "pytest",
    "cypress",
    "tensorflow",
    "pytorch",
    "hugging face",
    "openai",
    "graphql",
    "rest",
)

_NORMALIZE_MAP = {"nextjs": "next.js"}
_WS_RE = re.compile(r"\s+")


def clean_text(text: str) -> str:
    """Lowercase and collapse whitespace for consistent NLP matching."""
    return _WS_RE.sub(" ", text.lower()).strip()


def extract_skills(text: str, catalog: tuple[str, ...] = KNOWN_SKILLS) -> list[str]:
    """Return sorted unique canonical skills detected inside text."""
    normalized = clean_text(text)
    if not normalized:
        return []
    found: set[str] = set()
    for skill in catalog:
        pattern = r"(?<![a-z0-9])" + re.escape(skill) + r"(?![a-z0-9])"
        if re.search(pattern, normalized):
            found.add(_NORMALIZE_MAP.get(skill, skill))
    return sorted(found)
