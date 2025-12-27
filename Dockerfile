# Use Python slim image
FROM python:3.12-slim

# Install Node.js for Claude CLI
RUN apt-get update && apt-get install -y \
    curl \
    && curl -fsSL https://deb.nodesource.com/setup_20.x | bash - \
    && apt-get install -y nodejs \
    && apt-get clean \
    && rm -rf /var/lib/apt/lists/*

# Set working directory
WORKDIR /app

# Copy requirements and install Python deps
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Install Claude Agent SDK (includes bundled CLI)
RUN pip install --no-cache-dir claude-agent-sdk

# Copy worker server
COPY worker_server.py .

# Expose port
EXPOSE 8080

# Set environment variables
ENV PORT=8080
ENV MAX_CONCURRENT=2

# Run worker server
CMD ["python", "worker_server.py"]
