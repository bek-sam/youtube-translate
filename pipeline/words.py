"""Step 2: word start times of the original speech -> words.json [[seconds, word], ...].
Uses YouTube's automatic captions (they carry per-word times); without them, Whisper on the separated voice.
Also writes reference.txt: human captions and the video description, which help fix misheard words.
usage: words.py <video_dir>"""
import glob
import os
import re
import sys

from common import cfg, ffmpeg, save_json, stems

I = os.path.abspath(sys.argv[1])
TS = r"(\d+):(\d\d):(\d\d)\.(\d\d\d)"


def secs(m):
    return int(m[0]) * 3600 + int(m[1]) * 60 + int(m[2]) + int(m[3]) / 1000


def vtt_words(path):
    W = []
    for block in open(path, encoding="utf-8").read().split("\n\n"):
        m = re.search(TS + " -->", block)
        if not m or "<c>" not in block:
            continue
        line = block.split("\n")[-1]
        first = re.match(r"([^<]+)", line)
        if first and first.group(1).strip():
            W.append([round(secs(m.groups()), 3), first.group(1).strip()])
        for ts, w in re.findall(r"<(\d+:\d\d:\d\d\.\d\d\d)><c>([^<]*)</c>", line):
            if w.strip():
                W.append([round(secs(re.match(TS, ts).groups()), 3), w.strip()])
    return W


def vtt_text(path):
    lines, prev = [], None
    for block in open(path, encoding="utf-8").read().split("\n\n"):
        if "-->" not in block:
            continue
        for ln in block.split("\n")[1:]:
            ln = re.sub(r"<[^>]+>", "", ln).strip()
            if ln and ln != prev:
                lines.append(ln)
                prev = ln
    return " ".join(lines)


vtts = sorted(glob.glob(f"{I}/src.*.vtt"), key=lambda p: "-orig" not in p)  # the -orig file first
timed = [p for p in vtts if "<c>" in open(p, encoding="utf-8").read()]
human = [p for p in vtts if p not in timed]
words = vtt_words(timed[0]) if timed else []

if not words:
    print("no timed captions: transcribing with Whisper...", flush=True)
    import numpy as np
    import soundfile as sf
    import torch
    from transformers import pipeline
    wav16 = f"{I}/vocals16k.wav"
    ffmpeg("-i", stems(I)[0], "-ac", "1", "-ar", "16000", wav16)
    x, _ = sf.read(wav16)
    asr = pipeline("automatic-speech-recognition", model=cfg("WHISPER_MODEL"),
                   device="mps" if torch.backends.mps.is_available() else "cpu")
    lang = cfg("SRC_LANG")
    if lang == "auto":   # YouTube lists no language: Whisper detects it from the first 30 s
        feats = asr.feature_extractor(x[:30 * 16000].astype(np.float32), sampling_rate=16000,
                                      return_tensors="pt").input_features.to(asr.model.device, asr.model.dtype)
        lang = asr.tokenizer.decode(asr.model.detect_language(feats)[0]).strip("<|>")
        open(f"{I}/src_lang.txt", "w").write(lang)
        print(f"source language detected by Whisper: {lang}", flush=True)
    step = 30 * 16000
    for a in range(0, len(x), step):
        r = asr(x[a:a + step].astype(np.float32), return_timestamps="word",
                generate_kwargs={"language": lang, "task": "transcribe"})
        for c in r["chunks"]:
            if c["text"].strip() and c["timestamp"][0] is not None:
                words.append([round(a / 16000 + c["timestamp"][0], 3), c["text"].strip()])
    os.remove(wav16)
save_json(words, f"{I}/words.json")

ref = []
for p in human:
    ref.append("HUMAN CAPTIONS:\n" + vtt_text(p))
if os.path.exists(f"{I}/src.description"):
    ref.append("VIDEO DESCRIPTION:\n" + open(f"{I}/src.description", encoding="utf-8").read())
open(f"{I}/reference.txt", "w", encoding="utf-8").write("\n\n".join(ref))
print(f"{len(words)} words from {'captions' if timed else 'Whisper'}; reference text: {sum(map(len, ref))} chars")
