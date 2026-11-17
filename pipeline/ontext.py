"""Experimental (ONTEXT=on): translate text shown on screen (titles, captions, lower thirds).
1. Read the text in one frame per second with Apple Vision OCR (ocrmac, macOS only, free).
2. Join the same text at the same place in consecutive frames into one item with a time span.
3. Claude translates every item (ontext_<lang>.json, editable); then ffmpeg blurs each box while it is shown
   and writes the translation over it -> <id>_<lang>_ontext.mp4 (from the dubbed mp4).
Good for clean titles and captions on plain backgrounds; not for text on moving objects or complex signs.
usage: ontext.py <video_dir>          (language: TGT_LANG)"""
import glob
import os
import subprocess
import sys
import tempfile

from claude_call import ask
from common import cfg, ffmpeg, ffmpeg_bin, ldir, load_json, save_json
from langs import name

I = os.path.abspath(sys.argv[1])
lang = cfg("TGT_LANG")
LD = ldir(I, lang)
vid = os.path.basename(I.rstrip("/"))
FONT = cfg("ONTEXT_FONT") or "/System/Library/Fonts/Supplemental/Arial Unicode.ttf"
MAX_ITEMS = 40


def probe_size(p):
    r = subprocess.run([ffmpeg_bin(), "-i", p], capture_output=True, text=True)
    import re
    m = re.search(r"Video:.*?(\d{2,5})x(\d{2,5})", r.stderr)
    return int(m.group(1)), int(m.group(2))


def read_frames():
    out = f"{I}/ontext.json"
    if os.path.exists(out):
        return load_json(out)
    from ocrmac import ocrmac
    with tempfile.TemporaryDirectory() as tmp:
        ffmpeg("-i", f"{I}/src.mp4", "-vf", "fps=1,scale=1280:-2", f"{tmp}/%05d.png")
        frames = sorted(glob.glob(f"{tmp}/*.png"))
        print(f"reading text in {len(frames)} frames (Apple Vision)...", flush=True)
        seen = []
        for n, f in enumerate(frames):
            for text, conf, (x, y, w, h) in ocrmac.OCR(f, recognition_level="accurate", unit="line").recognize():
                if conf < 0.5 or len(text.strip()) < 3 or h < 0.02:
                    continue
                seen.append({"t": n, "text": text.strip(), "box": [x, 1 - y - h, w, h]})   # top-left origin
    items = []
    for s in seen:   # same text, about the same place, in the next second -> same item
        for it in items:
            if it["text"] == s["text"] and s["t"] - it["t1"] <= 1 and \
                    abs(it["box"][0] - s["box"][0]) < 0.03 and abs(it["box"][1] - s["box"][1]) < 0.03:
                it["t1"] = s["t"]
                break
        else:
            items.append({"text": s["text"], "box": s["box"], "t0": s["t"], "t1": s["t"]})
    items = [dict(it, t1=it["t1"] + 1) for it in items]
    save_json(items, out)
    print(f"{len(items)} pieces of on-screen text")
    return items


items = read_frames()
if not items:
    print("no on-screen text found")
    sys.exit(0)
tp = f"{LD}/ontext_{lang}.json"
if not os.path.exists(tp):
    uniq = sorted({it["text"] for it in items})
    r = ask(f"Translate each piece of on-screen video text into {name(lang)}. Keep names, brands, numbers and "
            f"URLs as they are; keep each about as short as the original (it has to fit the same box). Return "
            f"the original unchanged if it should not be translated.\n" +
            "\n".join(f"{i}: {t}" for i, t in enumerate(uniq)),
            f"You are a {name(lang)} subtitler.",
            {"type": "object", "required": ["items"], "properties": {"items": {"type": "array", "items": {
                "type": "object", "required": ["i", "text"],
                "properties": {"i": {"type": "integer"}, "text": {"type": "string"}}}}}}, effort="low")
    tr = {uniq[x["i"]]: x["text"] for x in r["items"] if 0 <= x["i"] < len(uniq)}
    save_json(tr, tp)
tr = load_json(tp)
todo = [it for it in items if tr.get(it["text"]) and tr[it["text"]] != it["text"]][:MAX_ITEMS]
base = f"{LD}/dub/{vid}_{lang}.mp4"
if not os.path.exists(base):
    sys.exit("run assemble first")
W, H = probe_size(base)
with tempfile.TemporaryDirectory() as tmp:
    chain, last = [], "[0:v]"
    for n, it in enumerate(todo):
        x, y, w, h = it["box"]
        X, Y = int(x * W) - 6, int(y * H) - 4
        BW, BH = int(w * W) + 12, int(h * H) + 8
        X, Y = max(0, X), max(0, Y)
        BW, BH = min(BW, W - X), min(BH, H - Y)
        en = f"between(t,{it['t0']},{it['t1']})"
        tf = f"{tmp}/t{n}.txt"
        open(tf, "w", encoding="utf-8").write(tr[it["text"]])
        chain.append(f"{last}split[a{n}][b{n}];[b{n}]crop={BW}:{BH}:{X}:{Y},boxblur=12:2[k{n}];"
                     f"[a{n}][k{n}]overlay={X}:{Y}:enable='{en}'[o{n}];"
                     f"[o{n}]drawtext=fontfile='{FONT}':textfile='{tf}':fontsize={max(10, int(BH * 0.72))}:"
                     f"fontcolor=white:borderw=2:bordercolor=black@0.8:x={X}+({BW}-text_w)/2:y={Y}+({BH}-text_h)/2:"
                     f"enable='{en}'[v{n}]")
        last = f"[v{n}]"
    fg = f"{tmp}/graph.txt"
    open(fg, "w").write(";".join(chain))
    out = f"{LD}/dub/{vid}_{lang}_ontext.mp4"
    ffmpeg("-i", base, "-filter_complex_script", fg, "-map", last, "-map", "0:a", "-c:v", "libx264", "-crf", "20",
           "-c:a", "copy", out)
print(f"{len(todo)} on-screen texts replaced: {out}")
