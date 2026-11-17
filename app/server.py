"""Local web app for the dubbing pipeline: paste a link, pick languages, watch progress, fix flagged lines,
download the results. Jobs run one at a time through dub_video.sh. Only listens on this computer.
usage: .venv/bin/python app/server.py      then open http://localhost:8765"""
import json
import os
import queue
import re
import subprocess
import sys
import threading
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "pipeline"))
from fastapi import FastAPI, HTTPException  # noqa: E402
from fastapi.responses import FileResponse, HTMLResponse, PlainTextResponse  # noqa: E402
from pydantic import BaseModel  # noqa: E402

from common import WORK, load_json, save_json, video_id  # noqa: E402
from langs import _L, engine, name  # noqa: E402

app = FastAPI(title="Dub studio")
JOBS, Q, LOCK = [], queue.Queue(), threading.Lock()
LOGS = os.path.join(WORK, "_jobs")
os.makedirs(LOGS, exist_ok=True)


class Job(BaseModel):
    url: str
    langs: list[str]
    mode: str = "auto"          # auto | prep | go | redo
    clip: str = ""
    content: str = "general"
    src_lang: str = "auto"      # language of the video; auto = YouTube's listing, else Whisper detects it
    redo: str = ""              # with mode=redo: line ids, e.g. "3,10"


def worker():
    while True:
        j = Q.get()
        j["status"], j["started"] = "running", time.time()
        cmd = [os.path.join(ROOT, "dub_video.sh"), j["url"], "--langs", ",".join(j["langs"])]
        if j["mode"] in ("go", "auto"):
            cmd.append(f"--{j['mode']}")
        if j["mode"] == "redo":
            cmd += ["--redo", j["redo"]]
        if j["clip"]:
            cmd += ["--clip", j["clip"]]
        env = dict(os.environ, CONTENT=j["content"], SRC_LANG=j.get("src_lang") or "auto")
        with open(j["log"], "w") as log:
            r = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, env=env, cwd=ROOT)
        j["status"] = "done" if r.returncode == 0 else "failed"
        j["ended"] = time.time()
        Q.task_done()


threading.Thread(target=worker, daemon=True).start()


@app.post("/api/jobs")
def add_job(job: Job):
    if not job.langs:
        raise HTTPException(400, "pick at least one language")
    if job.clip and not re.fullmatch(r"\d+(\.\d+)?-\d+(\.\d+)?", job.clip):
        raise HTTPException(400, "clip must look like 60-150")
    with LOCK:
        # continue after the logs already on disk, so a restart never overwrites an old job's log
        done = [int(f[:-4]) for f in os.listdir(LOGS) if f.endswith(".log") and f[:-4].isdigit()]
        n = max([len(JOBS)] + done) + 1
        vid = video_id(job.url) + (f"@{job.clip}" if job.clip else "")
        j = dict(job.model_dump(), id=n, video=vid, status="queued", log=os.path.join(LOGS, f"{n}.log"))
        JOBS.append(j)
    Q.put(j)
    return j


@app.get("/api/jobs")
def jobs():
    return [{k: v for k, v in j.items() if k != "log"} for j in JOBS]


@app.get("/api/jobs/{n}/log", response_class=PlainTextResponse)
def job_log(n: int):
    j = next((j for j in JOBS if j["id"] == n), None)
    if not j or not os.path.exists(j["log"]):
        return ""
    lines = open(j["log"], errors="replace").read().splitlines()
    lines = [ln for ln in lines if "it/s]" not in ln and "Warning" not in ln]   # progress bars, noise
    return "\n".join(lines[-60:])


@app.get("/api/languages")
def languages():
    return [{"code": c, "name": name(c), "engine": engine(c)} for c in sorted(_L, key=name)]


def vdir(vid):
    d = os.path.join(WORK, vid)
    if not re.fullmatch(r"[A-Za-z0-9_@.\-]+", vid) or not os.path.isdir(d):
        raise HTTPException(404, "no such video")
    return d


@app.get("/api/videos")
def videos():
    out = []
    for vid in sorted(os.listdir(WORK)):
        d = os.path.join(WORK, vid)
        if vid.startswith("_") or not os.path.isdir(os.path.join(d, "lang")):
            continue
        ls = []
        for l in sorted(os.listdir(os.path.join(d, "lang"))):
            D = os.path.join(d, "lang", l, "dub")
            t = load_json(f"{D}/timing.json") if os.path.exists(f"{D}/timing.json") else None
            qc = load_json(f"{D}/qc.json") if os.path.exists(f"{D}/qc.json") else {}
            files = sorted(f for f in os.listdir(D) if f.endswith((".mp4", ".m4a", ".srt"))) if os.path.isdir(D) else []
            LD = os.path.join(d, "lang", l)
            mj = load_json(f"{LD}/match.json") if os.path.exists(f"{LD}/match.json") else {}
            ls.append({"code": l, "name": name(l), "timing": t, "flagged": sum(bool(v["flags"]) for v in qc.values()),
                       "files": files, "reports": [f for f in ("quality.md", "match.md") if os.path.exists(f"{LD}/{f}")],
                       "match_flagged": sum(bool(v["flags"]) for v in mj.get("lines", {}).values()) if mj else None})
        extra = [f for f in os.listdir(d) if f.endswith(("_all_languages.mkv", "UPLOAD.md"))]
        out.append({"id": vid, "langs": ls, "files": extra})
    return out


@app.get("/api/videos/{vid}/{lang}/lines")
def lines(vid: str, lang: str):
    d = vdir(vid)
    L = os.path.join(d, "lang", lang)
    segs = load_json(f"{d}/segments.json")
    tr = load_json(f"{L}/translation.json")
    qc = load_json(f"{L}/dub/qc.json") if os.path.exists(f"{L}/dub/qc.json") else {}
    return [{"id": s["id"], "start": s["start"], "speaker": s.get("speaker", "S1"), "src": s["src"],
             "dub": tr.get(str(s["id"])), "keep": bool(s.get("keep_original")),
             "flags": qc.get(str(s["id"]), {}).get("flags", []), "heard": qc.get(str(s["id"]), {}).get("heard", "")}
            for s in segs]


class Edit(BaseModel):
    text: str


@app.post("/api/videos/{vid}/{lang}/lines/{k}")
def edit_line(vid: str, lang: str, k: str, e: Edit):
    L = os.path.join(vdir(vid), "lang", lang)
    tr = load_json(f"{L}/translation.json")
    if k not in tr:
        raise HTTPException(404, "no such line")
    if e.text.count("|") != tr[k].count("|"):
        raise HTTPException(400, f"keep the same number of | ({tr[k].count('|')})")
    tr[k] = e.text.strip()
    save_json(tr, f"{L}/translation.json")
    rv = f"{L}/REVIEW.md"   # keep REVIEW.md in step, so `review.py apply` does not undo the edit
    if os.path.exists(rv):
        txt, cur, out = open(rv, encoding="utf-8").read().splitlines(), None, []
        for ln in txt:
            m = re.match(r"## (\d+)\b", ln)
            cur = m.group(1) if m else cur
            out.append(f"DUB: {tr[k]}" if cur == k and ln.startswith("DUB:") else ln)
        open(rv, "w", encoding="utf-8").write("\n".join(out))
    return {"ok": True}


@app.get("/files/{vid}/{path:path}")
def files(vid: str, path: str):
    d = os.path.realpath(vdir(vid))
    p = os.path.realpath(os.path.join(d, path))
    if not p.startswith(d + os.sep) or not os.path.isfile(p):
        raise HTTPException(404, "no such file")
    return FileResponse(p)


@app.get("/", response_class=HTMLResponse)
def index():
    return open(os.path.join(ROOT, "app", "index.html"), encoding="utf-8").read()


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=int(os.environ.get("PORT", "8765")))
