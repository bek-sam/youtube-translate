"""Step 1: download the video, its captions and description, then split the voice from the background
(RoFormer through audio-separator in envs/sep; Demucs if that is not installed or SEPARATOR=demucs).
With CLIP=<start>-<end> (seconds) only that part of the video is kept, in its own folder <id>@<start>-<end>:
handy for tests. usage: fetch.py <youtube-url>"""
import glob
import os
import shutil
import subprocess
import sys

import numpy as np
import soundfile as sf

from common import ROOT, cfg, ffmpeg, ffmpeg_bin, video_dir, video_id

url = sys.argv[1]
I = video_dir(url)
os.makedirs(I, exist_ok=True)
clip = os.environ.get("CLIP", "")


def ytdlp_bin():
    y = shutil.which("yt-dlp", path=os.path.join(ROOT, ".venv", "bin")) or shutil.which("yt-dlp")
    if not y:
        sys.exit("yt-dlp not found: run setup.sh")
    return y


def source_language():
    """SRC_LANG, or with SRC_LANG=auto the language YouTube lists for the video ('' if it lists none:
    then words.py lets Whisper detect it)."""
    if os.path.exists(f"{I}/src_lang.txt"):
        return open(f"{I}/src_lang.txt").read().strip()
    lang = cfg("SRC_LANG")
    if lang == "auto":
        r = subprocess.run([ytdlp_bin(), "--skip-download", "--no-playlist", "--print", "%(language)s", url],
                           capture_output=True, text=True)
        lang = (r.stdout.strip().splitlines() or [""])[-1].split("-")[0].lower()
        lang = "" if lang in ("na", "none") else lang
        print(f"source language from YouTube: {lang or 'not listed (Whisper will detect it)'}")
    if lang:
        open(f"{I}/src_lang.txt", "w").write(lang)
    return lang


src_lang = source_language()


def download(dest):
    ytdlp = ytdlp_bin()
    subs = ["--write-subs", "--write-auto-subs", "--sub-langs", f"{src_lang},{src_lang}-orig", "--sub-format", "vtt"] \
        if src_lang else []
    cmd = [ytdlp, "-f", "bv*[height<=1080]+ba/b", "--merge-output-format", "mp4", "-o", f"{dest}/src.%(ext)s",
           "--ffmpeg-location", os.path.dirname(ffmpeg_bin()),
           *subs, "--write-description", "--write-info-json", "--no-playlist", "--no-progress", url]
    if shutil.which("node"):
        cmd[1:1] = ["--js-runtimes", "node", "--remote-components", "ejs:github"]
    if os.environ.get("YTDLP_COOKIES_BROWSER"):
        cmd[1:1] = ["--cookies-from-browser", os.environ["YTDLP_COOKIES_BROWSER"]]
    r = subprocess.run(cmd)
    if (r.returncode != 0 or not os.path.exists(f"{dest}/src.mp4")) and subs:
        # YouTube often refuses captions (HTTP 429) while the video itself downloads fine: go on without them
        print("download with captions failed: trying again without captions (Whisper will transcribe)", flush=True)
        r = subprocess.run([c for c in cmd if c not in subs])
    if r.returncode != 0 or not os.path.exists(f"{dest}/src.mp4"):
        sys.exit("Download failed. If YouTube asks you to sign in, run again with your browser's cookies:\n"
                 "  YTDLP_COOKIES_BROWSER=chrome ./dub_video.sh <url>")


def cut_vtt(src, dst, a, b):
    """Keep the cues inside [a, b] and shift them to start at 0 (word times inside cues too)."""
    import re
    TS = r"(\d+):(\d\d):(\d\d)\.(\d\d\d)"

    def sec(m):
        return int(m[0]) * 3600 + int(m[1]) * 60 + int(m[2]) + int(m[3]) / 1000

    def fmt(t):
        t = max(0.0, t)
        return f"{int(t // 3600):02}:{int(t // 60 % 60):02}:{int(t % 60):02}.{int(round(t * 1000)) % 1000:03}"

    out = []
    for block in open(src, encoding="utf-8").read().split("\n\n"):
        m = re.search(TS + " --> " + TS, block)
        if not m:
            if block.startswith("WEBVTT"):
                out.append(block)
            continue
        t0, t1 = sec(m.groups()[:4]), sec(m.groups()[4:])
        if t1 < a or t0 > b:
            continue
        out.append(re.sub(TS, lambda q: fmt(sec(q.groups()) - a), block))
    open(dst, "w", encoding="utf-8").write("\n\n".join(out) + "\n")


if not os.path.exists(f"{I}/src.mp4"):
    if clip:
        a, b = (float(v) for v in clip.split("-"))
        full = os.path.join(os.path.dirname(I), video_id(url).split("@")[0])
        os.makedirs(full, exist_ok=True)
        if not os.path.exists(f"{full}/src.mp4"):
            download(full)
        ffmpeg("-ss", str(a), "-to", str(b), "-i", f"{full}/src.mp4", "-c:v", "libx264", "-crf", "18", "-c:a", "aac",
               "-b:a", "256k", f"{I}/src.mp4")
        for v in glob.glob(f"{full}/src.*.vtt"):
            cut_vtt(v, f"{I}/{os.path.basename(v)}", a, b)
        for f in ("src.description", "src.info.json"):
            if os.path.exists(f"{full}/{f}"):
                shutil.copy(f"{full}/{f}", f"{I}/{f}")
    else:
        download(I)
print("captions:", ", ".join(os.path.basename(p) for p in glob.glob(f"{I}/src.*.vtt")) or "none (Whisper will be used)")

if not os.path.exists(f"{I}/audio.wav"):
    ffmpeg("-i", f"{I}/src.mp4", "-vn", "-ac", "2", "-ar", "44100", f"{I}/audio.wav")


def rescale(out):
    """audio-separator normalises each stem; put both back on the original's scale (least squares)."""
    mix, _ = sf.read(f"{I}/audio.wav", always_2d=True)
    v, sr = sf.read(f"{out}/vocals.wav", always_2d=True)
    g, _ = sf.read(f"{out}/background.wav", always_2d=True)
    n = min(len(mix), len(v), len(g))
    A = np.stack([v[:n].ravel(), g[:n].ravel()], 1)
    (av, ag), *_ = np.linalg.lstsq(A, mix[:n].ravel(), rcond=None)
    sf.write(f"{out}/vocals.wav", v * av, sr)
    sf.write(f"{out}/background.wav", g * ag, sr)
    print(f"stems rescaled (voice x{av:.2f}, background x{ag:.2f})")


sep_py = os.path.join(ROOT, "envs", "sep", "bin", "python")
ro = f"{I}/stems/roformer"
dm = f"{I}/stems/htdemucs/audio"
use_ro = cfg("SEPARATOR") == "roformer" and os.path.exists(sep_py)
if use_ro and not os.path.exists(f"{ro}/background.wav"):
    print("separating voice from background (RoFormer, a few minutes)...", flush=True)
    env = dict(os.environ, PATH=os.path.dirname(ffmpeg_bin()) + os.pathsep + os.environ["PATH"],
               PYTORCH_ENABLE_MPS_FALLBACK="1")
    with open(f"{I}/separate.log", "w") as log:
        r = subprocess.run([sep_py, os.path.join(ROOT, "tools", "separate_worker.py"), f"{I}/audio.wav", ro,
                            cfg("ROFORMER_MODEL"), os.path.join(ROOT, "models", "separator"), cfg("ROFORMER_OVERLAP")],
                           stdout=log, stderr=log, env=env)
    if r.returncode == 0 and os.path.exists(f"{ro}/background.wav"):
        rescale(ro)
    else:
        print(f"RoFormer failed (see {I}/separate.log): using Demucs", flush=True)
        use_ro = False
if not use_ro and not os.path.exists(f"{dm}/no_vocals.wav"):
    print("separating voice from background (Demucs, a few minutes)...", flush=True)
    demucs = os.path.join(ROOT, ".venv", "bin", "demucs")
    env = dict(os.environ, PATH=os.path.dirname(ffmpeg_bin()) + os.pathsep + os.environ["PATH"])
    with open(f"{I}/demucs.log", "w") as log:
        subprocess.run([demucs if os.path.exists(demucs) else "demucs", "--two-stems", "vocals", "-n", "htdemucs",
                        "-o", f"{I}/stems", f"{I}/audio.wav"], check=True, stdout=log, stderr=log, env=env)
print("fetched:", I)
