"""Run one headless Claude Code call (`claude -p`) and return its structured JSON output.
Uses whatever `claude` is logged in with (a Claude subscription or an API key: see README)."""
import json
import os
import subprocess
import tempfile

from common import cfg


def ask(prompt, system, schema, effort="high", timeout=1800):
    cmd = ["claude", "-p", prompt, "--output-format", "json", "--model", cfg("CLAUDE_MODEL"),
           "--effort", effort, "--append-system-prompt", system, "--tools", "",
           "--json-schema", json.dumps(schema)]
    env = dict(os.environ)
    if os.environ.get("DUB_CLAUDE_SUBSCRIPTION_ONLY", "1") == "1":
        env.pop("ANTHROPIC_API_KEY", None)   # bill the claude login, not a stray API key in the shell
        env.pop("ANTHROPIC_AUTH_TOKEN", None)
    with tempfile.TemporaryDirectory() as cwd:   # empty folder: the call can't read this project
        p = subprocess.run(cmd, cwd=cwd, env=env, capture_output=True, text=True, timeout=timeout)
    try:
        r = json.loads(p.stdout)
    except json.JSONDecodeError:
        raise RuntimeError(f"claude exited {p.returncode}: {(p.stderr or p.stdout)[-1500:]}")
    if r.get("is_error") or r.get("subtype") != "success" or r.get("structured_output") is None:
        raise RuntimeError(f"claude failed ({r.get('subtype')}): {str(r.get('result'))[-1500:]}")
    return r["structured_output"]


def prompt_file(name, **kw):
    from common import ROOT
    t = open(os.path.join(ROOT, "prompts", name), encoding="utf-8").read()
    for k, v in kw.items():
        t = t.replace("{{" + k + "}}", str(v))
    return t
