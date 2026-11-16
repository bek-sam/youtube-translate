"""Step 1: download the video, its captions and description, then split the voice from the background (Demucs).
usage: fetch.py <youtube-url>"""
import glob
import os
import shutil
import subprocess
import sys

from common import ROOT, cfg, ffmpeg, ffmpeg_bin, video_dir

url = sys.argv[1]
I = video_dir(url)
os.makedirs(I, exist_ok=True)
src_lang = cfg("SRC_LANG")

ytdlp = shutil.which("yt-dlp", path=os.path.join(ROOT, ".venv", "bin")) or shutil.which("yt-dlp")
if not ytdlp:
    sys.exit("yt-dlp not found: run setup.sh")

if not os.path.exists(f"{I}/src.mp4"):
    cmd = [ytdlp, "-f", "bv*[height<=1080]+ba/b", "--merge-output-format", "mp4", "-o", f"{I}/src.%(ext)s",
           "--ffmpeg-location", os.path.dirname(ffmpeg_bin()),
           "--write-subs", "--write-auto-subs", "--sub-langs", f"{src_lang},{src_lang}-orig", "--sub-format", "vtt",
           "--write-description", "--no-playlist", "--no-progress", url]
    if shutil.which("node"):
        cmd[1:1] = ["--js-runtimes", "node", "--remote-components", "ejs:github"]
    if os.environ.get("YTDLP_COOKIES_BROWSER"):
        cmd[1:1] = ["--cookies-from-browser", os.environ["YTDLP_COOKIES_BROWSER"]]
    r = subprocess.run(cmd)
    if r.returncode != 0 or not os.path.exists(f"{I}/src.mp4"):
        sys.exit("Download failed. If YouTube asks you to sign in, run again with your browser's cookies:\n"
                 "  YTDLP_COOKIES_BROWSER=chrome ./dub_video.sh <url>")
print("captions:", ", ".join(os.path.basename(p) for p in glob.glob(f"{I}/src.*.vtt")) or "none (Whisper will be used)")

if not os.path.exists(f"{I}/audio.wav"):
    ffmpeg("-i", f"{I}/src.mp4", "-vn", "-ac", "2", "-ar", "44100", f"{I}/audio.wav")
stems = f"{I}/stems/htdemucs/audio"
if not os.path.exists(f"{stems}/no_vocals.wav"):
    print("separating voice from background (Demucs, a few minutes)...", flush=True)
    demucs = os.path.join(ROOT, ".venv", "bin", "demucs")
    env = dict(os.environ, PATH=os.path.dirname(ffmpeg_bin()) + os.pathsep + os.environ["PATH"])
    with open(f"{I}/demucs.log", "w") as log:
        subprocess.run([demucs if os.path.exists(demucs) else "demucs", "--two-stems", "vocals", "-n", "htdemucs",
                        "-o", f"{I}/stems", f"{I}/audio.wav"], check=True, stdout=log, stderr=log, env=env)
print("fetched:", I)
