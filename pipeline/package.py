"""After every language is done: one MKV with the original and all dubbed audio tracks and subtitles
(switchable in VLC and most players), and UPLOAD.md: what to upload where.
YouTube's API has no call for extra audio tracks, so those are uploaded in Studio by hand.
usage: package.py <video_dir> <lang,lang,...>"""
import os
import sys

from common import cfg, ffmpeg, load_json
from langs import info, name

I = os.path.abspath(sys.argv[1])
langs = [x for x in sys.argv[2].split(",") if x]
vid = os.path.basename(I.rstrip("/"))
done = [l for l in langs if os.path.exists(f"{I}/lang/{l}/dub/mix.wav")]
if not done:
    sys.exit("no finished language yet")
args = ["-i", f"{I}/src.mp4"]
for l in done:
    args += ["-i", f"{I}/lang/{l}/dub/{l}_track.m4a"]
for l in done:
    args += ["-i", f"{I}/lang/{l}/dub/{l}.srt"]
maps = ["-map", "0:v", "-map", "0:a"]
for n in range(len(done)):
    maps += ["-map", f"{n + 1}:a"]
for n in range(len(done)):
    maps += ["-map", f"{len(done) + n + 1}:s"]
meta = ["-metadata:s:a:0", f"language={info(cfg('SRC_LANG'))['iso3']}", "-metadata:s:a:0", "title=original"]
for n, l in enumerate(done):
    meta += [f"-metadata:s:a:{n + 1}", f"language={info(l)['iso3']}", f"-metadata:s:a:{n + 1}", f"title={name(l)}",
             f"-metadata:s:s:{n}", f"language={info(l)['iso3']}", f"-metadata:s:s:{n}", f"title={name(l)}"]
out = f"{I}/{vid}_all_languages.mkv"
disp = ["-disposition:a", "0", "-disposition:a:0", "default", "-disposition:s", "0"]   # original audio plays first
ffmpeg(*args, *maps, "-c:v", "copy", "-c:a", "copy", "-c:s", "srt", *meta, *disp, "-shortest", out)

L = [f"# Upload checklist: {vid}", "",
     f"All languages in one file (switch audio in VLC): `{out}`", "",
     "## YouTube: one video, every language (multi-language audio)",
     "1. Upload the original video (or open it if it is already on the channel).",
     "2. YouTube Studio -> Languages -> pick the video -> Add language.",
     "3. For each language below: Add under Dub, upload its track (it is exactly the video's length),",
     "   and under Title & description paste the translated text.",
     "4. Mark the video as altered or synthetic content (AI voices), and credit the original if it is not yours.", ""]
for l in done:
    d = f"{I}/lang/{l}/dub"
    m = load_json(f"{I}/lang/{l}/meta.json") if os.path.exists(f"{I}/lang/{l}/meta.json") else {}
    L += [f"### {name(l)} ({l})", f"- Dub track: `{d}/{l}_track.m4a` (or `{l}_track.wav`)",
          f"- Subtitles: `{d}/{l}.srt`", f"- Video with this language: `{d}/{vid}_{l}.mp4` (burned subtitles: `{vid}_{l}_subs_burned.mp4`)"]
    if m:
        L += [f"- Title: {m['title']}", "- Description:", "", "```", m["description"], "```"]
    if os.path.exists(f"{I}/lang/{l}/quality.md"):
        L += [f"- Quality report: `{I}/lang/{l}/quality.md`"]
    L.append("")
L += ["## Instagram, TikTok", "One post per language: use each language's mp4 (Instagram has no way to add your own",
      "dubbed tracks to one Reel). Facebook Reels accept up to 20 dubbed tracks in Meta Business Suite.", ""]
open(f"{I}/UPLOAD.md", "w", encoding="utf-8").write("\n".join(L))
print("wrote", out, "and", f"{I}/UPLOAD.md")
