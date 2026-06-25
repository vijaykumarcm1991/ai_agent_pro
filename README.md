# AI Agent Pro v2 🤖

An autonomous, CLI-based AI software engineering assistant. It acts as an agentic loop that can read, write, and edit files, execute shell commands, search codebases, and interact with Git — all while showing you exactly what it's doing and asking for permission.

## ✨ Key Features

- **Multi-Provider Support**: Switch between OpenRouter, NVIDIA NIM, and custom OpenAI-compatible endpoints.
- **Dynamic Model Browsing**: Fetch models directly from your provider. NVIDIA NIM filters top-tier models from Meta, Mistral, Google, Qwen, Microsoft, OpenAI, DeepSeek, Zhipu AI, and more. Supports pagination (`n` for next, `p` for prev).
- **Autonomous Tool Use**: Read/write files, run shell commands, search with regex (respecting `.gitignore`), and make Git commits.
- **Safety First**:
  - Always asks permission before executing commands or modifying files.
  - Creates `.bak` backups before editing.
  - Shows unified diffs before applying text replacements.
- **Smart Context**: Automatically reads `.cursorrules`, `AGENTS.md`, `.ai_rules`, or `CLAUDE.md` for project-specific instructions. Inject files directly into your prompt using `@filename`.
- **Session Persistence**: Saves conversation history locally in `ai_agent_session.json` per project, so you can resume later.
- **Change History**: Built-in undo functionality reverts the agent's last file modification.
- **Docker-First Design**: Runs in an isolated Docker container while manipulating files in your host directory. API keys are securely loaded via `.env`.

## 📋 Prerequisites

- Docker and Docker Compose (recommended).
- An API key from one of the supported providers:
  - `OpenRouter`
  - `NVIDIA NIM`
  - Any OpenAI-compatible API (`Ollama`, `LM Studio`, `vLLM`, etc.)

## 🚀 Installation & Setup (Docker Global Command)

Follow these steps to set up the agent as a global terminal command (`aiagent`) that you can run inside any project folder.

### 1. Create a permanent app directory

```bash
mkdir -p ~/.ai-agent-pro
cd ~/.ai-agent-pro
```

### 2. Create the required files

Create the following files inside `~/.ai-agent-pro/`:

- `ai_agent_pro.py` — Paste the full Python script.
- `.env` — Add your API keys.
- `Dockerfile`

Example `.env`:

```env
OPENROUTER_API_KEY=sk-or-v1-your_openrouter_key_here
NVIDIA_API_KEY=nvapi-your_nvidia_key_here
CUSTOM_API_KEY=your_custom_key_here
CUSTOM_BASE_URL=http://localhost:11434/v1
```

Example `Dockerfile`:

```dockerfile
FROM python:3.11-slim

# Install git and basic text editors
RUN apt-get update && apt-get install -y git nano vim && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install Python dependencies
RUN pip install --no-cache-dir openai rich

# Copy the script
COPY ai_agent_pro.py .

# Set the entrypoint
ENTRYPOINT ["python", "/app/ai_agent_pro.py"]
```

### 3. Build the Docker image

```bash
docker build -t ai-agent-pro .
```

### 4. Create the global command

Create a script in your system path so you can run the agent from any folder:

```bash
sudo nano /usr/local/bin/aiagent
```

Paste this into the file:

```bash
#!/bin/bash
# Run the AI agent, mounting the current directory and loading the global .env

docker run -it --rm \
  -v "$(pwd):/workspace" \
  -w /workspace \
  --env-file "$HOME/.ai-agent-pro/.env" \
  ai-agent-pro "$@"
```

Then make it executable:

```bash
sudo chmod +x /usr/local/bin/aiagent
```

## 💻 Usage

Navigate to any project folder and start the agent:

```bash
cd ~/projects/my-website
aiagent
```

### First run

- Select a provider (`OpenRouter`, `NVIDIA`, or `Custom`).
- The agent fetches available models.
- Use `n` or `p` to browse pages.
- Enter the model number to select it.
- If a previous session exists in the folder, you can resume it.

### Subsequent runs

- The agent asks whether to keep the current provider or switch.
- Then it lets you choose a model again.
- This lets you switch between fast and powerful models as needed.

## 🎮 Commands & Special Tokens

### Slash commands

| Command | Description |
|---|---|
| `/help` | Show the help menu |
| `/clear` | Clear conversation history (keeps system prompt) |
| `/tokens` | Show current token usage and context limit |
| `/save` | Save the current session manually to `ai_agent_session.json` |
| `/diff` | Show history of changes made by the agent in this session |
| `/undo` | Undo the last file change made by the agent (restores from `.bak`) |
| `/model` | Switch to a different AI model on the fly |
| `/context` | Show a summary of recent context messages |
| `/auto` | Toggle Auto-Approve mode (skips permission prompts; use with caution) |
| `/rules` | Refresh the system prompt by re-reading project rules and git status |
| `/log` | Show the last 20 lines of the internal debug log |
| `/exit` | Quit the agent |

### Special input tokens

- `@filename` — Inject a file's contents into the prompt, e.g. `Fix the bug in @main.py and @utils.py`
- `:edit:` — Open your editor (`nano`/`vim`) for multi-line prompts
- `\` — Continue typing on the next line in the terminal

### CLI arguments

```bash
# Run a single query and exit
aiagent -q "Explain what the file main.py does"

# Start the agent with auto-approve enabled
aiagent --auto
```

## 🛠️ How It Works

- **Context gathering**: The system prompt is dynamically generated, including the working directory, git status, and detected project rules files.
- **Tool execution**: When tool use is needed, the agent sends a structured JSON request, renders a diff, and asks for permission.
- **Backups & history**: Before overwriting a file, a `.bak` backup is created and the action is recorded in session history.
- **Session saving**: After every response, the session is saved to `ai_agent_session.json` in the current directory.

## ⚠️ Troubleshooting

### Requested max_tokens error

- **Cause**: Some providers miscalculate allowed response tokens.
- **Fix**: The script sets `max_tokens=4096` automatically. Update `ai_agent_pro.py` if needed.

### No endpoints found that support tool use

- **Cause**: You selected a smaller model that does not support function calling.
- **Fix**: Switch to a model with tool support, such as `Llama 3.3 70B`, `GPT-4o`, or `Claude 3.5 Sonnet`.

### Docker permission denied / cannot connect to Docker daemon

- **Cause**: Docker is not running or your user lacks permissions.
- **Fix**: Start Docker (`sudo systemctl start docker`) or run the script locally with `pip install openai rich` and `python ai_agent_pro.py`.

### Agent doesn't see files / writes to wrong folder

- **Cause**: You did not run the agent from inside your project folder.
- **Fix**: Always `cd` into the project folder before running `aiagent`. The current directory is mounted as `/workspace`.

## 🔒 Security Notes

- API keys are not stored in plain text config files.
- `ai_agent_config.json` stores only provider choice and base URL.
- Keys are loaded from `.env` or environment variables.
- The agent can run destructive shell commands, so review permission prompts carefully.
- Enabling `/auto` accepts the risk of autonomous execution.
