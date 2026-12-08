# Use an official Python runtime as a parent image
FROM python:3.12-slim-bookworm

# The installer requires curl (and certificates) to download the release archive
RUN apt-get update && apt-get install -y --no-install-recommends curl ca-certificates

# Download the latest installer
ADD https://astral.sh/uv/install.sh /uv-installer.sh

# Run the installer then remove it
RUN sh /uv-installer.sh && rm /uv-installer.sh

# Ensure the installed binary is on the PATH
ENV PATH="/root/.local/bin/:$PATH"

# Set the working directory
WORKDIR /code

# Copy the pyproject.toml and uv.lock files, and .python-version so uv uses Python 3.14
# (without it uv picks the newest Python, 3.15, which torch has no wheels for yet)
COPY pyproject.toml uv.lock .python-version /code/

# Install dependencies using uv
RUN uv sync --frozen --no-install-project

# Copy the application code
COPY main.py /code/
COPY helper_lib /code/helper_lib
COPY routers /code/routers
COPY trained_models /code/trained_models
# checkpoints/ holds the CIFAR-10 model and, for Assignment 5, the RL-trained GPT-2
# (checkpoints/gpt2-squad-rl, ~500 MB, not in git): run train_gpt2_squad.py and
# train_rl_format.py before building, or /rl/answer will answer 503.
COPY checkpoints /code/checkpoints

# Command to run the application
CMD ["uv", "run", "fastapi", "run", "main.py", "--port", "80"]