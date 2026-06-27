#!/usr/bin/env python3
"""
AI Agent Pro v2 - An autonomous software engineering assistant with Long-Term Memory.
"""

import os
import sys
import json
import re
import shlex
import time
import difflib
import fnmatch
import hashlib
import logging
import argparse
import subprocess
import shutil
import tempfile
from pathlib import Path
from typing import List, Dict, Optional, Any
from datetime import datetime
import mimetypes

try:
    from openai import OpenAI, APIError, APIConnectionError, RateLimitError
    from rich.console import Console
    from rich.panel import Panel
    from rich.prompt import Prompt
    from rich.syntax import Syntax
    from rich.markdown import Markdown
except ImportError:
    print("❌ Missing dependencies. Please run: pip install openai rich")
    sys.exit(1)

console = Console()
CONFIG_FILE = "ai_agent_config.json"
SESSION_FILE = "ai_agent_session.json"
MEMORY_FILE = "agent_memory.jsonl"  # The Tape Recorder
FACTS_FILE = "agent_facts.md"       # The Notebook
LOG_FILE = "ai_agent.log"
MAX_ITERATIONS = 20
MAX_RETRIES = 3
RETRY_BACKOFF = 1.5
READ_TRUNCATE = 50_000
INJECT_TRUNCATE = 30_000

TOOLS_ENABLED = True

# ----------------------------------------------------------------------
# Logging
# ----------------------------------------------------------------------
try:
    logging.basicConfig(
        filename=LOG_FILE,
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
    )
except PermissionError:
    logging.basicConfig(level=logging.INFO)
log = logging.getLogger("ai_agent")

# ----------------------------------------------------------------------
# System Prompt
# ----------------------------------------------------------------------
SYSTEM_PROMPT = """You are an expert AI software engineer operating in a CLI environment.
You have tools to read, write, edit, search files, and execute shell commands.

Guidelines:
1. Think step-by-step. Use tools to gather context before making changes.
2. When editing files, prefer `replace_in_file` for targeted changes (a diff is shown to the user).
3. Use `execute_command` to run tests, install dependencies, or check git status.
4. After making changes, briefly summarize what you changed and why.
5. If a tool fails, read the error, adjust, and retry — don't give up.
6. Current working directory: {cwd}
{git_context}
{project_rules}
{permanent_memory}
"""

# ----------------------------------------------------------------------
# Tools
# ----------------------------------------------------------------------
TOOLS = [
    {"type": "function", "function": {"name": "execute_command",
      "description": "Execute a shell command (shell-expanded). 60s timeout.",
      "parameters": {"type": "object",
                     "properties": {"command": {"type": "string"},
                                    "timeout": {"type": "integer", "default": 60}},
                     "required": ["command"]}}},
    {"type": "function", "function": {"name": "read_file",
      "description": "Read a file. offset/length are LINE numbers (1-indexed offset, count of lines).",
      "parameters": {"type": "object",
                     "properties": {"path": {"type": "string"},
                                    "offset": {"type": "integer", "default": 0},
                                    "length": {"type": "integer", "default": -1}},
                     "required": ["path"]}}},
    {"type": "function", "function": {"name": "write_file",
      "description": "Create or overwrite a file (a .bak backup is created first).",
      "parameters": {"type": "object",
                     "properties": {"path": {"type": "string"},
                                    "content": {"type": "string"}},
                     "required": ["path", "content"]}}},
    {"type": "function", "function": {"name": "replace_in_file",
      "description": "Replace old_str with new_str in a file (creates .bak backup).",
      "parameters": {"type": "object",
                     "properties": {"path": {"type": "string"},
                                    "old_str": {"type": "string"},
                                    "new_str": {"type": "string"},
                                    "replace_all": {"type": "boolean", "default": False}},
                     "required": ["path", "old_str", "new_str"]}}},
    {"type": "function", "function": {"name": "restore_file",
      "description": "Restore a file from its .bak backup.",
      "parameters": {"type": "object",
                     "properties": {"path": {"type": "string"}},
                     "required": ["path"]}}},
    {"type": "function", "function": {"name": "file_info",
      "description": "Get metadata about a file or directory.",
      "parameters": {"type": "object",
                     "properties": {"path": {"type": "string"}},
                     "required": ["path"]}}},
    {"type": "function", "function": {"name": "list_directory",
      "description": "List directory contents (with sizes).",
      "parameters": {"type": "object",
                     "properties": {"path": {"type": "string", "default": "."}},
                     "required": []}}},
    {"type": "function", "function": {"name": "search_files",
      "description": "Regex-search text files (respects .gitignore).",
      "parameters": {"type": "object",
                     "properties": {"pattern": {"type": "string"},
                                    "path": {"type": "string", "default": "."},
                                    "max_depth": {"type": "integer", "default": 5}},
                     "required": ["pattern"]}}},
    {"type": "function", "function": {"name": "git_diff",
      "description": "Show `git diff` output for the repo.",
      "parameters": {"type": "object",
                     "properties": {"staged": {"type": "boolean", "default": False}},
                     "required": []}}},
    {"type": "function", "function": {"name": "git_commit",
      "description": "Stage all and commit with a message.",
      "parameters": {"type": "object",
                     "properties": {"message": {"type": "string"}},
                     "required": ["message"]}}},
    {"type": "function", "function": {"name": "undo_last_change",
      "description": "Undo the most recent file change made by the agent (restore from .bak).",
      "parameters": {"type": "object", "properties": {}, "required": []}}},
    # --- NEW MEMORY TOOLS ---
    {"type": "function", "function": {"name": "save_memory_note",
      "description": "Save a permanent fact, decision, or code snippet to long-term memory. This will be loaded into context in future sessions.",
      "parameters": {"type": "object",
                     "properties": {"note": {"type": "string"}},
                     "required": ["note"]}}},
    {"type": "function", "function": {"name": "search_history",
      "description": "Search the entire past conversation history (agent_memory.jsonl) for a keyword. Use this if you need to recall something discussed previously.",
      "parameters": {"type": "object",
                     "properties": {"keyword": {"type": "string"}},
                     "required": ["keyword"]}}}
]

PROVIDERS = {
    "1": {"name": "OpenRouter", "base_url": "https://openrouter.ai/api/v1", "env_key": "OPENROUTER_API_KEY"},
    "2": {"name": "NVIDIA NIM", "base_url": "https://integrate.api.nvidia.com/v1", "env_key": "NVIDIA_API_KEY"},
    "3": {"name": "Custom OpenAI-Compatible", "base_url": None, "env_key": "CUSTOM_API_KEY"},
}

DEFAULT_CONTEXT_LENGTH = 8192
MODEL_CONTEXT_MAP = {
    "gpt-4": 8192, "gpt-4-32k": 32768, "gpt-4-turbo": 128000,
    "gpt-4o": 128000,
    "gpt-3.5-turbo": 4096, "gpt-3.5-turbo-16k": 16384,
    "claude-3-opus": 200000, "claude-3-sonnet": 200000, "claude-3-haiku": 200000,
    "claude-3.5-sonnet": 200000,
    "llama3-70b": 8192, "llama3-8b": 8192, "llama-3.1": 128000, "llama-3.3": 128000,
    "mixtral-8x7b": 32768, "mixtral-8x22b": 65536,
    "gemini-pro": 30720, "gemini-1.5": 1000000,
    "deepseek": 64000, "qwen2.5": 32768,
    "glm-4": 128000, "glm-4-plus": 128000, "glm-4-air": 128000, "glm-4-flash": 128000,
}

# ----------------------------------------------------------------------
# Config
# ----------------------------------------------------------------------
def load_config() -> Optional[Dict]:
    if os.path.exists(CONFIG_FILE):
        try:
            with open(CONFIG_FILE, "r") as f:
                return json.load(f)
        except Exception as e:
            console.print(f"[red]Error reading config: {e}[/red]")
    return None

def save_config(config: Dict):
    with open(CONFIG_FILE, "w") as f:
        json.dump(config, f, indent=2)

def setup_config() -> Dict:
    console.print(Panel.fit("[bold cyan]AI Agent Pro Setup[/bold cyan]"))
    for k, v in PROVIDERS.items():
        console.print(f"  [yellow]{k}[/yellow]. {v['name']}")
    choice = Prompt.ask("Select provider", choices=list(PROVIDERS.keys()), default="1")
    provider = PROVIDERS[choice]

    api_key = os.getenv(provider["env_key"])
    if not api_key:
        console.print(f"[yellow]Warning: {provider['env_key']} not found in environment.[/yellow]")
        
    base_url = provider["base_url"]
    if choice == "3":
        base_url = os.getenv("CUSTOM_BASE_URL")
        if not base_url:
            base_url = Prompt.ask("Enter Base URL")
    
    config = {
        "provider_name": provider["name"],
        "provider_choice": choice,
        "base_url": base_url,
        "max_tokens": DEFAULT_CONTEXT_LENGTH,
        "editor": os.getenv("EDITOR", "nano"),
        "auto_approve": False,
    }
    save_config(config)
    return config

def get_client(config: Dict) -> OpenAI:
    headers = {}
    if config["provider_choice"] == "1":
        headers = {"HTTP-Referer": "https://github.com/local-ai-agent",
                   "X-Title": "AI Agent Pro"}
    
    provider_choice = config.get("provider_choice")
    if provider_choice in PROVIDERS:
        env_key = PROVIDERS[provider_choice]["env_key"]
    else:
        env_key = "CUSTOM_API_KEY"
        
    api_key = os.getenv(env_key) or config.get("api_key")
    
    if not api_key:
        api_key = Prompt.ask(f"Enter API Key for {config.get('provider_name', 'provider')}", password=True)

    return OpenAI(api_key=api_key,
                  base_url=config["base_url"],
                  default_headers=headers)

# ----------------------------------------------------------------------
# Models
# ----------------------------------------------------------------------
def fetch_models(client: OpenAI, provider_choice: str) -> List[str]:
    console.print("\n[bold green]Fetching models...[/bold green]")
    try:
        models = client.models.list()
        model_ids = [m.id for m in models.data]
        
        if provider_choice == "1": 
            zhipu_models = [m for m in model_ids if "zhipu" in m.lower() or "glm" in m.lower()]
            free_models = [m for m in model_ids if ":free" in m]
            prioritized = zhipu_models + free_models
            seen = set()
            unique_prioritized = [m for m in prioritized if not (m in seen or seen.add(m))]
            if unique_prioritized:
                return unique_prioritized
            return sorted(model_ids)
            
        elif provider_choice == "2": 
            top_providers = (
                "nvidia/", "meta/", "google/", "mistralai/", "qwen/", 
                "microsoft/", "openai/", "deepseek", "minimax", "moonshot", 
                "z.ai", "zhipu"
            )
            filtered = [m for m in model_ids if m.startswith(top_providers)]
            return sorted(filtered) if filtered else sorted(model_ids)
            
        return sorted(model_ids)
    except Exception as e:
        console.print(f"[bold red]Error fetching models:[/bold red] {e}")
        return []

def choose_model(models: List[str], current: Optional[str] = None) -> str:
    if not models:
        if current:
            console.print(f"[yellow]Using current model: {current}[/yellow]")
            return current
        console.print("[red]No models available.[/red]")
        sys.exit(1)
        
    page_size = 50
    current_page = 0
    total_pages = (len(models) + page_size - 1) // page_size
    
    while True:
        start = current_page * page_size
        end = start + page_size
        display = models[start:end]
        
        console.print(f"\n[bold cyan]Available Models (Page {current_page + 1}/{total_pages}):[/bold cyan]")
        for i, m in enumerate(display):
            absolute_idx = start + i + 1
            marker = " ← current" if m == current else ""
            console.print(f"  [yellow]{absolute_idx}[/yellow]. {m}{marker}")
            
        nav_hints = []
        if current_page > 0:
            nav_hints.append("[magenta]p[/magenta]=prev")
        if current_page < total_pages - 1:
            nav_hints.append("[magenta]n[/magenta]=next")
            
        prompt_msg = "Select model number (or type exact name)"
        if nav_hints:
            prompt_msg += f" ({' | '.join(nav_hints)})"
            
        default_val = "1"
        if current:
            try:
                curr_idx = models.index(current)
                default_val = str(curr_idx + 1)
            except ValueError:
                pass
                
        choice = Prompt.ask(prompt_msg, default=default_val)
        
        if choice.lower() == 'n' and current_page < total_pages - 1:
            current_page += 1
            continue
        elif choice.lower() == 'p' and current_page > 0:
            current_page -= 1
            continue
        elif choice.isdigit():
            idx = int(choice) - 1
            if 0 <= idx < len(models):
                return models[idx]
        elif choice in models:
            return choice
            
        console.print("[red]Invalid selection.[/red]")

def get_model_context_length(model: str) -> int:
    for key, length in MODEL_CONTEXT_MAP.items():
        if key in model.lower():
            return length
    return DEFAULT_CONTEXT_LENGTH

# ----------------------------------------------------------------------
# Context & Memory
# ----------------------------------------------------------------------
def get_git_context() -> str:
    try:
        status = subprocess.run(["git", "status", "--short"],
                                capture_output=True, text=True, timeout=5)
        if status.returncode == 0 and status.stdout.strip():
            return f"Current Git Status (uncommitted):\n{status.stdout}"
    except Exception:
        pass
    return ""

def get_project_rules() -> str:
    for rule_file in [".ai_rules", "AGENTS.md", ".cursorrules", "CLAUDE.md"]:
        path = Path(rule_file)
        if path.exists():
            try:
                return f"\n\nProject Rules & Context ({rule_file}):\n{path.read_text(encoding='utf-8', errors='ignore')}"
            except Exception:
                pass
    return ""

def get_permanent_memory() -> str:
    """Reads the agent_facts.md file to inject into the system prompt."""
    path = Path(FACTS_FILE)
    if path.exists():
        try:
            content = path.read_text(encoding='utf-8', errors='ignore').strip()
            if content:
                return f"\n\nPermanent Agent Memory:\n{content}"
        except Exception:
            pass
    return ""

def append_to_history(role: str, content: str):
    """Appends every message to agent_memory.jsonl for infinite recall."""
    try:
        with open(MEMORY_FILE, "a", encoding="utf-8") as f:
            f.write(json.dumps({"ts": datetime.now().isoformat(), "role": role, "content": content}) + "\n")
    except Exception as e:
        log.warning(f"Failed to write to memory file: {e}")

# ----------------------------------------------------------------------
# Change History
# ----------------------------------------------------------------------
class ChangeHistory:
    def __init__(self):
        self.entries: List[Dict] = []

    def record(self, path: Path, backup: Optional[Path]):
        entry = {
            "path": str(path),
            "before_hash": self._hash(backup) if backup and backup.exists() else None,
            "after_hash": self._hash(path) if path.exists() else None,
            "backup": str(backup) if backup else None,
            "ts": datetime.now().isoformat(),
        }
        self.entries.append(entry)
        log.info(f"Change recorded: {entry}")

    def undo_last(self) -> str:
        if not self.entries:
            return "Nothing to undo."
        entry = self.entries.pop()
        path = Path(entry["path"])
        backup = Path(entry["backup"]) if entry["backup"] else None
        if backup and backup.exists():
            try:
                shutil.copy2(backup, path)
                return f"Undid last change to {path}."
            except Exception as e:
                return f"Error undoing: {e}"
        return f"No backup available for {path}."

    @staticmethod
    def _hash(p: Path) -> Optional[str]:
        try:
            return hashlib.md5(p.read_bytes()).hexdigest()
        except Exception:
            return None

    def summary(self) -> str:
        if not self.entries:
            return "No changes recorded this session."
        lines = [f"  [{i+1}] {e['ts'][:19]}  {e['path']}" for i, e in enumerate(self.entries[-20:])]
        return "\n".join(lines)

# ----------------------------------------------------------------------
# File utilities
# ----------------------------------------------------------------------
def create_backup(path: Path) -> Optional[Path]:
    if not path.exists():
        return None
    backup = path.with_suffix(path.suffix + ".bak")
    try:
        shutil.copy2(path, backup)
        return backup
    except Exception as e:
        log.warning(f"Backup failed for {path}: {e}")
        return None

def restore_backup(path: Path) -> bool:
    backup = path.with_suffix(path.suffix + ".bak")
    if backup.exists():
        try:
            shutil.copy2(backup, path)
            return True
        except Exception:
            return False
    return False

def get_file_info(path: Path) -> Dict:
    if not path.exists():
        return {"error": "Path does not exist"}
    info = {"path": str(path), "exists": True, "is_dir": path.is_dir()}
    try:
        stat = path.stat()
        if path.is_dir():
            info["items"] = min(len(list(path.iterdir())), 10_000)
        else:
            info.update({
                "size": stat.st_size,
                "mtime": datetime.fromtimestamp(stat.st_mtime).isoformat(),
                "ctime": datetime.fromtimestamp(stat.st_ctime).isoformat(),
                "mode": oct(stat.st_mode & 0o777),
            })
    except Exception as e:
        info["error"] = str(e)
    return info

def load_gitignore(root: Path) -> List[str]:
    patterns = []
    for gi in [root / ".gitignore", Path(".gitignore")]:
        if gi.exists():
            try:
                for line in gi.read_text(encoding="utf-8", errors="ignore").splitlines():
                    line = line.strip()
                    if line and not line.startswith("#"):
                        patterns.append(line)
            except Exception:
                pass
    return patterns

def is_ignored(rel_path: Path, patterns: List[str]) -> bool:
    rel_str = rel_path.as_posix()
    parts = rel_path.parts
    for pat in patterns:
        if pat.endswith("/"):
            dir_name = pat[:-1]
            if dir_name in parts or fnmatch.fnmatch(rel_str, f"{dir_name}/*") or fnmatch.fnmatch(rel_str, f"**/{dir_name}/*"):
                return True
        elif pat.startswith("/"):
            if fnmatch.fnmatch(rel_str, pat[1:]):
                return True
        else:
            if fnmatch.fnmatch(rel_path.name, pat):
                return True
            if fnmatch.fnmatch(rel_str, pat) or fnmatch.fnmatch(rel_str, f"**/{pat}"):
                return True
    return False

def is_binary_file(path: Path) -> bool:
    mime, _ = mimetypes.guess_type(str(path))
    if mime and not mime.startswith("text/") and mime not in ("application/json", "application/xml", "application/javascript"):
        return True
    try:
        with open(path, "rb") as f:
            chunk = f.read(2048)
        if b'\0' in chunk:
            return True
    except Exception:
        return True
    return False

def make_unified_diff(path: Path, old_text: str, new_text: str) -> str:
    diff = difflib.unified_diff(
        old_text.splitlines(keepends=True),
        new_text.splitlines(keepends=True),
        fromfile=f"a/{path}", tofile=f"b/{path}", n=3)
    return "".join(diff)

# ----------------------------------------------------------------------
# Tool execution
# ----------------------------------------------------------------------
def ask_permission(tool_name: str, args: dict, config: Dict, auto_approve: bool) -> bool:
    if auto_approve or tool_name in ("read_file", "list_directory", "file_info",
                                      "search_files", "git_diff", "undo_last_change", 
                                      "search_history", "save_memory_note"):
        return True
    console.print(f"\n[bold yellow]⚠️  Permission Required for:[/bold yellow] [cyan]{tool_name}[/cyan]")
    if tool_name == "execute_command":
        console.print(Panel(f"$ {args['command']}\nWorkdir: {os.getcwd()}",
                            title="Command", border_style="red"))
    elif tool_name in ("write_file", "replace_in_file", "restore_file"):
        console.print(f"Target: [bold]{args['path']}[/bold]")
    elif tool_name == "git_commit":
        console.print(f"Commit msg: [bold]{args['message']}[/bold]")

    if tool_name == "replace_in_file":
        path = Path(args["path"])
        if path.exists():
            try:
                old_text = path.read_text(encoding="utf-8", errors="ignore")
                new_text = old_text.replace(args["old_str"], args["new_str"], 1 if not args.get("replace_all") else -1)
                diff = make_unified_diff(path, old_text, new_text)
                syntax = Syntax(diff, "diff", theme="monokai", line_numbers=False)
                console.print(Panel(syntax, title="Proposed Diff", border_style="yellow"))
            except Exception as e:
                console.print(f"[dim]Could not render diff: {e}[/dim]")
    return Prompt.ask("Allow?", choices=["y", "n"], default="y") in ("y", "Y")

def execute_tool(tool_name: str, args: dict, config: Dict, history: ChangeHistory) -> str:
    try:
        if tool_name == "execute_command":
            cmd = args["command"]
            timeout = min(args.get("timeout", 60), 300)
            log.info(f"EXEC: {cmd}")
            try:
                res = subprocess.run(cmd, shell=True, capture_output=True,
                                     text=True, timeout=timeout)
                out = f"STDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}\nCode: {res.returncode}"
                return out[:READ_TRUNCATE]
            except subprocess.TimeoutExpired:
                return f"Error: command timed out after {timeout}s."

        if tool_name == "read_file":
            path = Path(args["path"])
            if not path.exists():
                return f"Error: {path} not found."
            if path.is_dir():
                return "Error: path is a directory; use list_directory."
            if is_binary_file(path):
                return "Error: file appears to be binary."
            offset = max(0, args.get("offset", 0))
            length = args.get("length", -1)
            try:
                with open(path, "r", encoding="utf-8", errors="ignore") as f:
                    all_lines = f.readlines()
            except Exception as e:
                return f"Error reading file: {e}"
            total = len(all_lines)
            if offset >= total:
                return f"Error: offset {offset} exceeds total lines {total}."
            end = total if length < 0 else min(offset + length, total)
            chunk = "".join(all_lines[offset:end])
            header = f"[Lines {offset+1}-{end} of {total}]\n"
            content = header + chunk
            if len(content) > READ_TRUNCATE:
                content = content[:READ_TRUNCATE] + "\n...[TRUNCATED]"
            return content

        if tool_name == "write_file":
            path = Path(args["path"])
            backup = create_backup(path) if path.exists() else None
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(args["content"], encoding="utf-8")
            history.record(path, backup)
            return f"Wrote {len(args['content'].encode('utf-8'))} bytes to {path}."

        if tool_name == "replace_in_file":
            path = Path(args["path"])
            if not path.exists():
                return f"Error: {path} not found."
            old = args["old_str"]
            new = args["new_str"]
            replace_all = args.get("replace_all", False)
            content = path.read_text(encoding="utf-8")
            if old not in content:
                return f"Error: old_str not found in {path}."
            count = content.count(old)
            backup = create_backup(path)
            new_content = content.replace(old, new) if replace_all else content.replace(old, new, 1)
            path.write_text(new_content, encoding="utf-8")
            history.record(path, backup)
            return (f"Replaced {count if replace_all else 1} occurrence(s) in {path}. "
                    f"{'All' if replace_all else 'First only'}.")

        if tool_name == "restore_file":
            path = Path(args["path"])
            if restore_backup(path):
                history.record(path, path.with_suffix(path.suffix + ".bak"))
                return f"Restored {path} from backup."
            return f"Error: No backup found for {path}."

        if tool_name == "file_info":
            return json.dumps(get_file_info(Path(args["path"])), indent=2)

        if tool_name == "list_directory":
            path = Path(args.get("path", "."))
            if not path.exists():
                return f"Error: {path} not found."
            if not path.is_dir():
                return f"Error: {path} is not a directory."
            items = []
            for p in sorted(path.iterdir(), key=lambda x: (not x.is_dir(), x.name.lower())):
                try:
                    if p.is_dir():
                        items.append(f"[DIR]  {p.name}/")
                    else:
                        size = p.stat().st_size
                        items.append(f"[FILE] {p.name}  ({size:,} B)")
                except PermissionError:
                    items.append(f"[PERM] {p.name}")
            return "\n".join(items) if items else "Empty directory."

        if tool_name == "search_files":
            pattern = args["pattern"]
            root = Path(args.get("path", "."))
            max_depth = args.get("max_depth", 5)
            if not root.exists():
                return f"Error: {root} not found."
            try:
                regex = re.compile(pattern)
            except re.error as e:
                return f"Error: invalid regex: {e}"
            ignore = load_gitignore(root)
            results = []
            for file_path in root.rglob("*"):
                if not file_path.is_file():
                    continue
                depth = len(file_path.relative_to(root).parts)
                if depth > max_depth:
                    continue
                rel = file_path.relative_to(root)
                if is_ignored(rel, ignore):
                    continue
                if is_binary_file(file_path):
                    continue
                try:
                    with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
                        for line_num, line in enumerate(f, 1):
                            if regex.search(line):
                                results.append(f"{rel}:{line_num}: {line.strip()[:200]}")
                                if len(results) >= 100:
                                    results.append("... (truncated, refine your pattern)")
                                    return "\n".join(results)
                except Exception:
                    continue
            return "\n".join(results) if results else "No matches found."

        if tool_name == "git_diff":
            staged = args.get("staged", False)
            cmd = ["git", "diff", "--staged"] if staged else ["git", "diff"]
            try:
                res = subprocess.run(cmd, capture_output=True, text=True, timeout=15)
                return res.stdout[:READ_TRUNCATE] or "(no changes)"
            except Exception as e:
                return f"Error: {e}"

        if tool_name == "git_commit":
            msg = args["message"]
            try:
                subprocess.run(["git", "add", "-A"], check=True, capture_output=True)
                res = subprocess.run(["git", "commit", "-m", msg],
                                     capture_output=True, text=True)
                return res.stdout + res.stderr or "Committed."
            except subprocess.CalledProcessError as e:
                return f"Error: {e}\n{e.stderr}"

        if tool_name == "undo_last_change":
            return history.undo_last()
            
        # --- NEW MEMORY TOOLS EXECUTION ---
        if tool_name == "save_memory_note":
            note = args["note"]
            with open(FACTS_FILE, "a", encoding="utf-8") as f:
                f.write(f"- {note}\n")
            return "Saved to permanent memory. I will remember this in future sessions."

        if tool_name == "search_history":
            keyword = args["keyword"]
            if not os.path.exists(MEMORY_FILE):
                return "No history found."
            matches = []
            try:
                with open(MEMORY_FILE, "r", encoding="utf-8") as f:
                    for line in f:
                        if keyword.lower() in line.lower():
                            try:
                                entry = json.loads(line)
                                content = entry.get("content", "")
                                if len(content) > 500:
                                    content = content[:500] + "..."
                                matches.append(f"[{entry.get('ts', '')[:19]}] {entry.get('role')}: {content}")
                                if len(matches) >= 10:
                                    matches.append("... (truncated, be more specific)")
                                    break
                            except json.JSONDecodeError:
                                continue
            except Exception as e:
                return f"Error reading memory: {e}"
            return "\n".join(matches) if matches else "No matches found in history."

        return f"Unknown tool: {tool_name}"

    except Exception as e:
        log.exception(f"Tool {tool_name} failed")
        return f"Error executing {tool_name}: {e}"

# ----------------------------------------------------------------------
# Input processing
# ----------------------------------------------------------------------
def process_user_input(user_input: str) -> str:
    matches = re.findall(r'@(\S+)', user_input)
    injected = []
    for match in matches:
        path = Path(match)
        if path.exists() and path.is_file():
            try:
                if is_binary_file(path):
                    console.print(f"[yellow]⚠️  Skipping binary file: {match}[/yellow]")
                    continue
                content = path.read_text(encoding="utf-8", errors="ignore")
                if len(content) > INJECT_TRUNCATE:
                    content = content[:INJECT_TRUNCATE] + "\n...[TRUNCATED]"
                injected.append(f"\n--- @ {match} ---\n{content}\n--- end {match} ---")
            except Exception as e:
                console.print(f"[yellow]⚠️  Could not read {match}: {e}[/yellow]")
        else:
            console.print(f"[yellow]⚠️  @ {match} not found.[/yellow]")
    if injected:
        user_input += "\n\n" + "\n".join(injected)
        console.print(f"[dim]📎 Injected {len(injected)} file(s) into context.[/dim]")
    return user_input

def get_multiline_input(editor: str = "nano") -> Optional[str]:
    lines = []
    while True:
        try:
            prompt_str = "[bold cyan]You[/bold cyan] " if not lines else "[dim]...[/dim] "
            line = console.input(prompt_str)
            if line == ":edit":
                with tempfile.NamedTemporaryFile(mode="w+", suffix=".md", delete=False) as tf:
                    tf.write("\n".join(lines))
                    temp_path = tf.name
                try:
                    subprocess.call(f"{editor} {shlex.quote(temp_path)}", shell=True)
                    with open(temp_path, "r") as f:
                        edited = f.read().rstrip()
                finally:
                    os.unlink(temp_path)
                if edited:
                    return edited
                console.print("[dim]Editor empty, continuing.[/dim]")
                continue
            if line.endswith("\\"):
                lines.append(line[:-1])
            else:
                lines.append(line)
                break
        except (EOFError, KeyboardInterrupt):
            return None
    return "\n".join(lines).strip() or ""

# ----------------------------------------------------------------------
# Session persistence & Context Management
# ----------------------------------------------------------------------
def _msg_to_dict(m: Any) -> Dict:
    if isinstance(m, dict):
        if m.get("role") == "assistant" and "content" not in m:
            m["content"] = ""
        return m
    d = {"role": getattr(m, "role", None)}
    content = getattr(m, "content", None)
    d["content"] = content if content is not None else ""
    tool_calls = getattr(m, "tool_calls", None)
    if tool_calls:
        d["tool_calls"] = [
            {"id": tc.id, "type": tc.type,
             "function": {"name": tc.function.name,
                          "arguments": tc.function.arguments}}
            for tc in tool_calls
        ]
    if getattr(m, "tool_call_id", None):
        d["tool_call_id"] = m.tool_call_id
    return {k: v for k, v in d.items() if v is not None}

def save_session(messages: List[Dict], model: str, tokens: int):
    serializable = [_msg_to_dict(m) for m in messages]
    data = {"messages": serializable, "model": model,
            "tokens": tokens, "timestamp": datetime.now().isoformat()}
    try:
        with open(SESSION_FILE, "w") as f:
            json.dump(data, f, indent=2, default=str)
    except Exception as e:
        log.warning(f"save_session failed: {e}")

def load_session() -> Optional[Dict]:
    if os.path.exists(SESSION_FILE):
        try:
            with open(SESSION_FILE, "r") as f:
                return json.load(f)
        except Exception:
            return None
    return None

def trim_context(messages: List[Dict], max_context: int) -> List[Dict]:
    """If context is too large, drop older messages (but keep system prompt and last 10 messages)."""
    # Rough estimate: 1 token ~ 4 chars
    max_chars = max_context * 3 
    
    while sum(len(json.dumps(m)) for m in messages) > max_chars and len(messages) > 6:
        # Remove the second message (index 1) to keep the system prompt at index 0
        messages.pop(1)
        console.print("[dim blue]🧹 Context trimmed older messages to fit token limit. (Use /history search to recall)[/dim blue]")
        
    return messages

# ----------------------------------------------------------------------
# API call with retry
# ----------------------------------------------------------------------
def call_llm(client: OpenAI, model: str, messages: List[Dict]) -> Any:
    global TOOLS_ENABLED
    last_exc = None
    for attempt in range(MAX_RETRIES):
        try:
            kwargs = {
                "model": model,
                "messages": messages,
                "temperature": 0.3,
                "max_tokens": 4096,
                "stream": False,
            }
            if TOOLS_ENABLED:
                kwargs["tools"] = TOOLS
                kwargs["tool_choice"] = "auto"
                
            return client.chat.completions.create(**kwargs)
        except (RateLimitError, APIConnectionError) as e:
            last_exc = e
            wait = RETRY_BACKOFF * (attempt + 1)
            console.print(f"[yellow]Transient error ({type(e).__name__}). Retrying in {wait:.1f}s...[/yellow]")
            time.sleep(wait)
        except APIError as e:
            err_str = str(e).lower()
            if "support tool use" in err_str or "tool" in err_str and "404" in err_str:
                if TOOLS_ENABLED:
                    console.print("[bold red]⚠️ The selected model does not support Tool Use. Disabling tools for this session.[/bold red]")
                    TOOLS_ENABLED = False
                    continue
            last_exc = e
            console.print(f"[red]API error: {e}[/red]")
            break
        except Exception as e:
            last_exc = e
            console.print(f"[red]Unexpected error: {e}[/red]")
            break
    raise last_exc if last_exc else RuntimeError("LLM call failed")

# ----------------------------------------------------------------------
# Agent loop
# ----------------------------------------------------------------------
def run_agent_loop(client: OpenAI, model: str, messages: List[Dict],
                   total_tokens: int, max_context: int,
                   config: Dict, history: ChangeHistory) -> int:
    auto_approve = config.get("auto_approve", False)
    for step in range(MAX_ITERATIONS):
        try:
            # Trim context before sending to prevent 400 errors
            messages = trim_context(messages, max_context)
            response = call_llm(client, model, messages)
        except Exception as e:
            console.print(f"[bold red]API Error:[/bold red] {e}")
            return total_tokens

        if response.usage:
            total_tokens = response.usage.total_tokens
            if total_tokens > 0.8 * max_context:
                console.print(f"[yellow]⚠️  Token usage: {total_tokens}/{max_context} "
                              f"({100*total_tokens/max_context:.0f}%)[/yellow]")

        msg = response.choices[0].message
        msg_dict = _msg_to_dict(msg)
        messages.append(msg_dict)
        
        # Save assistant response to long-term memory file
        if msg_dict.get("content"):
            append_to_history("assistant", msg_dict["content"])

        if msg.tool_calls:
            for tool_call in msg.tool_calls:
                tool_name = tool_call.function.name
                try:
                    args = json.loads(tool_call.function.arguments or "{}")
                except json.JSONDecodeError as e:
                    args = {}
                    log.warning(f"Bad tool args: {e}")
                console.print(f"\n[bold magenta]🛠️  Tool:[/bold magenta] [cyan]{tool_name}[/cyan]  "
                              f"[dim]{json.dumps(args)[:120]}[/dim]")

                if not ask_permission(tool_name, args, config, auto_approve):
                    tool_result = "User denied permission."
                    console.print("[red]❌ Denied.[/red]")
                else:
                    with console.status("[green]Executing...[/green]", spinner="dots"):
                        tool_result = execute_tool(tool_name, args, config, history)

                if tool_name == "execute_command":
                    console.print(Panel(tool_result[:1200],
                                        title="Command Output", border_style="blue"))
                elif tool_name == "read_file":
                    console.print(Panel(tool_result[:1500],
                                        title=f"📄 {args.get('path')}", border_style="green"))
                elif tool_name == "search_files":
                    console.print(Panel(tool_result[:1500],
                                        title="🔍 Search Results", border_style="cyan"))
                elif tool_name == "search_history":
                    console.print(Panel(tool_result[:1500],
                                        title="🧠 Memory Recall", border_style="magenta"))
                else:
                    console.print(f"[dim]{tool_result[:300]}[/dim]")

                tool_msg = {
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "content": tool_result,
                }
                messages.append(tool_msg)
                append_to_history("tool", tool_result)
        else:
            if msg.content:
                try:
                    console.print(Panel(Markdown(msg.content),
                                        title=f"[bold green]AI[/bold green] | "
                                              f"Tokens: {total_tokens}/{max_context}",
                                        border_style="green"))
                except Exception:
                    console.print(Panel(msg.content, border_style="green"))
            else:
                console.print("[yellow]AI returned empty response.[/yellow]")
            return total_tokens

    console.print(f"[yellow]⚠️  Reached max iterations ({MAX_ITERATIONS}) without final answer.[/yellow]")
    return total_tokens

# ----------------------------------------------------------------------
# Slash commands
# ----------------------------------------------------------------------
HELP_TEXT = """
[bold cyan]Slash Commands[/bold cyan]
  /help        Show this help
  /clear       Clear conversation (keep system prompt & memory)
  /tokens      Show token usage
  /save        Save session now
  /diff        Show recent changes (change history)
  /undo        Undo last file change
  /model       Switch model
  /context     Show conversation summary
  /auto        Toggle auto-approve mode
  /rules       Re-read project rules file
  /log         Show last 20 log lines
  /memory      Show permanent agent facts
  /exit, /quit Exit

[bold cyan]Special Tokens[/bold cyan]
  @filename    Inject file contents into prompt
  :edit        Open $EDITOR for multi-line input
  \\            Line continuation
"""

def handle_slash(cmd: str, ctx: Dict) -> Optional[str]:
    parts = cmd.split(maxsplit=1)
    name = parts[0].lower()

    if name in ("/exit", "/quit"):
        return "exit"
    if name == "/help":
        console.print(Panel(HELP_TEXT, title="Help", border_style="cyan"))
    elif name == "/clear":
        ctx["messages"] = [ctx["messages"][0]]
        ctx["total_tokens"] = 0
        console.print("[green]✅ Conversation cleared. (Permanent memory retained)[/green]")
    elif name == "/tokens":
        console.print(f"Tokens used: [magenta]{ctx['total_tokens']}[/magenta] / "
                      f"{ctx['max_context']} "
                      f"({100*ctx['total_tokens']/max(1,ctx['max_context']):.0f}%)")
    elif name == "/save":
        save_session(ctx["messages"], ctx["model"], ctx["total_tokens"])
        console.print("[green]✅ Session saved.[/green]")
    elif name == "/diff":
        console.print(Panel(ctx["history"].summary() or "No changes yet.",
                            title="Change History", border_style="yellow"))
    elif name == "/undo":
        console.print(ctx["history"].undo_last())
    elif name == "/model":
        new_models = fetch_models(ctx["client"], ctx["config"]["provider_choice"])
        new_model = choose_model(new_models, current=ctx["model"])
        ctx["model"] = new_model
        ctx["max_context"] = get_model_context_length(new_model)
        console.print(f"[green]Switched to {new_model}[/green]")
    elif name == "/context":
        n = len(ctx["messages"])
        console.print(f"Messages in context: {n}")
        for i, m in enumerate(ctx["messages"][-6:]):
            role = m.get("role", "?")
            content = (m.get("content") or "")[:80]
            console.print(f"  [{role}] {content}")
    elif name == "/auto":
        ctx["config"]["auto_approve"] = not ctx["config"].get("auto_approve", False)
        save_config(ctx["config"])
        state = "ON" if ctx["config"]["auto_approve"] else "OFF"
        console.print(f"[yellow]Auto-approve: {state}[/yellow]")
    elif name == "/rules":
        ctx["messages"][0]["content"] = build_system_prompt()
        console.print("[green]✅ System prompt refreshed.[/green]")
    elif name == "/memory":
        mem = get_permanent_memory() or "No permanent facts saved yet."
        console.print(Panel(mem, title="Permanent Memory", border_style="magenta"))
    elif name == "/log":
        try:
            with open(LOG_FILE, "r") as f:
                lines = f.readlines()[-20:]
            console.print(Panel("".join(lines), title="Recent Log", border_style="dim"))
        except Exception as e:
            console.print(f"[red]No log: {e}[/red]")
    else:
        console.print(f"[red]Unknown command: {name}. Try /help.[/red]")
    return None

def build_system_prompt() -> str:
    return SYSTEM_PROMPT.format(
        cwd=os.getcwd(),
        git_context=get_git_context(),
        project_rules=get_project_rules(),
        permanent_memory=get_permanent_memory(),
    )

# ----------------------------------------------------------------------
# Main chat loop
# ----------------------------------------------------------------------
def chat_loop(client: OpenAI, model: str, config: Dict,
              initial_messages: Optional[List[Dict]] = None,
              start_tokens: int = 0,
              single_query: Optional[str] = None):
    sys_prompt = build_system_prompt()
    if initial_messages:
        messages = initial_messages
        messages[0] = {"role": "system", "content": sys_prompt}
    else:
        messages = [{"role": "system", "content": sys_prompt}]

    history = ChangeHistory()
    total_tokens = start_tokens
    max_context = config.get("max_tokens") or get_model_context_length(model)

    console.print(Panel.fit(
        f"[bold green]Agent Pro v2 Ready.[/bold green]  Model: [cyan]{model}[/cyan]\n"
        f"Dir: [yellow]{os.getcwd()}[/yellow]  |  Tokens: [magenta]{total_tokens}[/magenta]/{max_context}\n"
        f"Auto-approve: [{'ON' if config.get('auto_approve') else 'OFF'}]  |  Type [bold]/help[/bold]",
        title="AI Agent Pro v2"))

    ctx = {"messages": messages, "model": model, "config": config,
           "client": client, "total_tokens": total_tokens,
           "max_context": max_context, "history": history}

    if single_query:
        processed = process_user_input(single_query)
        messages.append({"role": "user", "content": processed})
        append_to_history("user", processed)
        ctx["total_tokens"] = run_agent_loop(client, model, messages,
                                             total_tokens, max_context, config, history)
        save_session(messages, model, ctx["total_tokens"])
        return

    while True:
        user_input = get_multiline_input(editor=config.get("editor", "nano"))
        if user_input is None:
            console.print("\n[bold yellow]Exiting...[/bold yellow]")
            break
        if not user_input:
            continue
        if user_input.startswith("/"):
            if handle_slash(user_input, ctx) == "exit":
                break
            messages = ctx["messages"]
            model = ctx["model"]
            total_tokens = ctx["total_tokens"]
            max_context = ctx["max_context"]
            continue

        messages[0]["content"] = build_system_prompt()
        processed = process_user_input(user_input)
        messages.append({"role": "user", "content": processed})
        append_to_history("user", processed)
        
        ctx["total_tokens"] = run_agent_loop(client, model, messages,
                                             ctx["total_tokens"],
                                             ctx["max_context"], config, history)
        total_tokens = ctx["total_tokens"]
        save_session(messages, model, total_tokens)

# ----------------------------------------------------------------------
# CLI entry
# ----------------------------------------------------------------------
def main():
    global CONFIG_FILE, SESSION_FILE

    parser = argparse.ArgumentParser(description="AI Agent Pro v2 - Autonomous CLI assistant")
    parser.add_argument("--query", "-q", type=str, help="Run a single query and exit")
    parser.add_argument("--config", "-c", type=str, default=CONFIG_FILE)
    parser.add_argument("--session", "-s", type=str, default=SESSION_FILE)
    parser.add_argument("--auto", action="store_true", help="Enable auto-approve for this run")
    args = parser.parse_args()

    CONFIG_FILE = args.config
    SESSION_FILE = args.session

    config = load_config()
    if not config:
        config = setup_config()
    else:
        console.print(f"\n[bold cyan]Current Provider:[/bold cyan] {config.get('provider_name', 'Unknown')}")
        change = Prompt.ask("Do you want to select a different provider?", choices=["y", "n"], default="n")
        if change == "y":
            config = setup_config()
            
    if args.auto:
        config["auto_approve"] = True

    client = get_client(config)
    models = fetch_models(client, config["provider_choice"])
    selected_model = choose_model(models)

    session = load_session()
    if session:
        if session.get("model") != selected_model:
            console.print(f"[yellow]Note: session used {session.get('model')}, "
                          f"you selected {selected_model}.[/yellow]")
        resume = Prompt.ask("\n[bold yellow]Previous session found. Resume?[/bold yellow]",
                            choices=["y", "n"], default="y")
        if resume == "y":
            chat_loop(client, selected_model, config,
                      initial_messages=session["messages"],
                      start_tokens=session.get("tokens", 0),
                      single_query=args.query)
            return

    chat_loop(client, selected_model, config, single_query=args.query)

if __name__ == "__main__":
    main()