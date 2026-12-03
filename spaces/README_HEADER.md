---
title: DigitVision
emoji: 7️⃣
colorFrom: indigo
colorTo: slate
sdk: docker
app_port: 7860
pinned: false
license: mit
---

# Hugging Face Spaces Deployment Notes

Copy the YAML frontmatter block above to the top of `README.md` when pushing to a Hugging Face Docker Space.
The included `Dockerfile` listens on port `7860`, uses `gunicorn --workers 1 --threads 4`, and makes `/app/instance` writable for non-root Space containers.
