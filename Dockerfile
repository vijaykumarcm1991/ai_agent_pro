FROM python:3.11-slim

# Install git and basic text editors
RUN apt-get update && apt-get install -y git nano vim && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install Python dependencies
RUN pip install --no-cache-dir openai rich

# Copy the script
COPY ai_agent_pro.py .

# Set the entrypoint to the absolute path
ENTRYPOINT ["python", "/app/ai_agent_pro.py"]
