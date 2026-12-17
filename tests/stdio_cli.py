"""Deterministic CLI responses for the installed wheel's stdio integration test."""

import json
import os
import signal
import sys
from pathlib import Path


def emit(**event):
    print(json.dumps(event), flush=True)


def option(flag):
    return args[args.index(flag) + 1] if flag in args else None


cli = Path(sys.argv[0]).name
args = sys.argv[1:]
if args[:1] == ["models"]:
    if cli == "omp":
        emit(models=[{"id": "demo", "provider": "example", "selector": "example/demo"}])
    elif cli == "agy":
        print("demo\tDemo")
    elif cli == "opencode":
        print("example/demo")
    sys.exit(0)
if cli == "omp" and args[:1] == ["config"]:
    emit()
    sys.exit(0)
if cli == "pi" and "--list-models" in args:
    print("provider  model  context  max-out  thinking  images")
    print("example   demo   32K      8K       yes       no")
    sys.exit(0)

prompt = sys.stdin.read()
if cli == "codex" and "review" in args and "--uncommitted" in args:
    prompt = "reviewed changes"
if cli == "agy":
    prompt = json.loads(prompt)["message"]["content"]
if prompt == "block":
    signal.pause()
    sys.exit(1)

if cli == "codex":
    previous = args[-2] if "resume" in args else None
elif cli in ("pi", "opencode"):
    previous = option("--session")
else:
    previous = option("--resume")

sid = previous or option("--session-id") or f"session-{os.getpid()}"
answer = f"{sid}: {prompt.strip()}"
if cli == "codex":
    emit(type="thread.started", thread_id=sid)
    emit(type="turn.started")
    emit(type="item.completed", item={"type": "agent_message", "text": answer})
    emit(type="turn.completed")
elif cli == "claude":
    emit(type="system", subtype="init", session_id=sid)
    emit(type="result", session_id=sid, subtype="success", result=answer)
elif cli in ("pi", "omp"):
    emit(type="session", id=sid)
    message = {"role": "assistant", "stopReason": "stop", "content": [{"type": "text", "text": answer}]}
    emit(type="message_end", message=message)
    emit(type="agent_end", messages=[message], isTerminal=True)
    if cli == "pi":
        emit(type="agent_settled", aborted=False)
elif cli == "opencode":
    emit(type="text", sessionID=sid, part={"type": "text", "text": answer})
    emit(type="step_finish", sessionID=sid, part={"type": "step-finish", "reason": "stop"})
elif cli == "agy":
    emit(event="init", conversation_id=sid)
    emit(event="result", result={"conversation_id": sid, "status": "SUCCESS", "response": answer})
else:
    raise ValueError(f"Unknown fixture CLI: {cli}")
