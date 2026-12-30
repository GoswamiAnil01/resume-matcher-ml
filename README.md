# Resume Matcher ML

NLP-powered resume-to-job-description compatibility scorer and skill-gap analyzer built with Python and FastAPI.

## Stack
- **Backend & ML:** Python, FastAPI, scikit-learn (TF-IDF + cosine similarity), optional sentence-transformers adapter
- **Testing & DevOps:** pytest, Docker, GitHub Actions CI

## Milestone Roadmap
- [ ] M1: FastAPI scaffold + core text cleaning and skill-extraction module
- [ ] M2: TF-IDF cosine similarity scoring engine (0–100 score + matched/missing skills)
- [ ] M3: POST /api/match endpoint accepting resume text and job description
- [ ] M4: pytest suite covering tokenization, empty inputs, skill gaps, and scoring range
- [ ] M5: Lightweight optional HTML/Next.js demo interface for live testing
- [ ] M6: Optional sentence-transformers embedding adapter behind feature flag
- [ ] M7: Dockerfile + GitHub Actions CI workflow
- [ ] M8: Example JSON payloads, evaluation notes, and README polish

---
Built by **Anil Kumar** · [Portfolio](https://goswamianil01.github.io/anil-kumar-portfolio/) · [GitHub](https://github.com/GoswamiAnil01)
