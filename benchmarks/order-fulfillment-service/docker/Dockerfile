FROM python:3.14-slim-trixie

# PYTHONPATH: the project uses a src layout and is not installed as a package
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_ROOT_USER_ACTION=ignore \
    PYTHONPATH=/workspace/order-fulfillment-service/src

# System dependencies
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        git \
        bash \
        ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# Install Python dependencies (exported from uv.lock)
COPY requirements.txt /tmp/requirements.txt

RUN python -m pip install --no-cache-dir -r /tmp/requirements.txt \
    && rm /tmp/requirements.txt

# Create unprivileged user
RUN useradd --create-home --uid 10001 agent

# Workspace
RUN mkdir -p /workspace \
    && chown agent:agent /workspace

WORKDIR /workspace

USER agent

CMD ["bash"]