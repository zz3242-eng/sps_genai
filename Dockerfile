FROM python:3.11-slim

WORKDIR /app

# Install uv
RUN pip install --no-cache-dir uv>=0.5.0

# Copy dependency files and install runtime dependencies (spaCy model is a pinned dependency)
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen

# Copy application code
COPY app ./app
COPY helper_lib ./helper_lib
COPY cnn_model.pth ./cnn_model.pth
COPY generator.pth ./generator.pth
COPY energy_model.pth ./energy_model.pth
COPY diffusion_model.pth ./diffusion_model.pth

# Fine-tune the Module 9 QA model at build time instead of committing the
# ~475MB weights to git (GitHub's per-file limit is 100MB).
COPY train_llm.py ./train_llm.py
RUN uv run python3 train_llm.py

# Assignment 5 Part 1: RL post-train the QA model above (needs llm_qa_model/
# from the previous step), same build-time-training reasoning as above.
COPY train_rl.py ./train_rl.py
RUN uv run python3 train_rl.py

EXPOSE 8000

CMD [".venv/bin/python", "-m", "uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
