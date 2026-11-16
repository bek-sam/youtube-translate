"""Step 7: cut each converted line at its pause points and put each piece where his matching phrase starts;
lines kept in the original language stay in his own voice; mix with the background; write subtitles,
two mp4s and timing.md. usage: assemble.py <video_dir>"""
import os
import re
import sys

import numpy as np
import soundfile as sf

from common import SR, cfg, ffmpeg, groups, load_json

I = os.path.abspath(sys.argv[1])
O = f"{I}/dub"
segs = load_json(f"{I}/segments.json")
tr = load_json(f"{I}/translation.json")
name = os.path.basename(I.rstrip("/"))
lang = cfg("TGT_LANG")


def load(p):
    x, sr = sf.read(p, always_2d=True)
    x = x.mean(1)
    if sr != SR:
        t = p + ".44.wav"
        ffmpeg("-i", p, "-ar", str(SR), "-ac", "1", t)
        x, _ = sf.read(t)
        os.remove(t)
    return x


def rms(x):
    return np.sqrt(np.mean(x ** 2) + 1e-12)


def env(x, hop=441):  # 10 ms frames, dB re max
    e = np.array([rms(x[i:i + hop]) for i in range(0, max(1, len(x) - hop), hop)])
    return 20 * np.log10(e / (e.max() + 1e-12) + 1e-9)


def trim(x, db=-38):
    on = np.where(env(x) > db)[0]
    return x[max(0, on[0] * 441 - 441): min(len(x), (on[-1] + 1) * 441 + 1764)] if len(on) else x


missing = [k for k in tr if not os.path.exists(f"{O}/conv/{k}.meta.json")]
if missing:
    sys.exit(f"lines without voice yet: {missing} (run the --go step)")
vocals = load(f"{I}/stems/htdemucs/audio/vocals.wav")
bg = load(f"{I}/stems/htdemucs/audio/no_vocals.wav")
track = np.zeros(len(bg) + SR * 5)
cursor, table = 0.0, []
for idx, s in enumerate(segs):
    k = str(s["id"])
    a, b = int(s["start"] * SR), int(s["end"] * SR)
    if k not in tr:  # kept in the original language: his own voice
        track[a:b] += vocals[a:b]
        cursor = s["end"]
        table.append((k, "his voice (original)", "", ""))
        continue
    meta = load_json(f"{O}/conv/{k}.meta.json")
    x = load(f"{O}/conv/{k}.wav")
    la = meta["la"]
    seg_v = vocals[a:b]
    if np.any(np.abs(seg_v) > 0.01):
        x = x * (rms(seg_v[np.abs(seg_v) > 0.01]) / rms(x[np.abs(x) > 0.01]))
    e = env(x)
    # cut points: between piece i's end and piece i+1's start (TTS times x la), snapped to the quietest 10 ms nearby
    spans = [(p * la, q * la) for p, q in meta["tts_spans"]]
    cuts = []
    for (p0, q0), (p1, q1) in zip(spans[:-1], spans[1:]):
        lo, hi = max(int(q0 * 100) - 5, 0), int(p1 * 100) + 5
        hi = min(max(hi, lo + 1), len(e))
        cuts.append((lo + int(np.argmin(e[lo:hi]))) * 441)
    pieces = [trim(x[c0:c1]) for c0, c1 in zip([0] + cuts, cuts + [len(x)])]
    starts, ends = groups(s)
    if len(pieces) != len(starts):
        sys.exit(f"line {k}: {len(pieces)} pieces but he has {len(starts)} phrases — fix its | marks in REVIEW.md")
    nxt = segs[idx + 1] if idx + 1 < len(segs) else None
    limit = nxt["start"] - 0.05 if nxt is not None and str(nxt["id"]) not in tr else None  # never run into his original
    devs = []
    for pi, (pc, gs, ge) in enumerate(zip(pieces, starts, ends)):
        t0 = max(gs, cursor)
        p = int(t0 * SR)
        if limit is not None and pi == len(pieces) - 1 and t0 + len(pc) / SR > limit:
            keep = max(int((limit - t0) * SR), 1)
            f = min(int(0.15 * SR), keep)
            pc = pc[:keep].copy()
            pc[-f:] *= np.linspace(1, 0, f)
        track[p:p + len(pc)] += pc
        cursor = t0 + len(pc) / SR + 0.12
        devs.append((round(t0 - gs, 2), round(t0 + len(pc) / SR - ge, 2)))
    table.append((k, f"x{la:.2f}", " ".join(f"{d0:+.1f}" for d0, _ in devs), f"{devs[-1][1]:+.1f}"))

L = max(len(bg), int(np.nonzero(track)[0][-1]) + 1)
track = track[:L]
bgx = np.zeros(L)
bgx[:len(bg)] = bg
mix = track + bgx
mix /= max(1.0, np.abs(mix).max() / 0.97)
sf.write(f"{O}/voice_only.wav", track / max(1.0, np.abs(track).max() / 0.97), SR)
sf.write(f"{O}/mix.wav", mix, SR)


def ts(t):
    ms = int(round(t * 1000))
    return f"{ms // 3600000:02}:{ms // 60000 % 60:02}:{ms // 1000 % 60:02},{ms % 1000:03}"


def subtitle(s):
    if s.get("subtitle"):
        return s["subtitle"]
    m = re.search(r"«(.+?)»", s.get("note", ""))   # older videos kept it in the note
    return m.group(1) if m else ""


srt = f"{O}/{lang}.srt"
with open(srt, "w", encoding="utf-8") as f:
    for n, s in enumerate(segs, 1):
        k = str(s["id"])
        txt = re.sub(r"\s*\|\s*", " ", tr[k]) if k in tr else subtitle(s)
        f.write(f"{n}\n{ts(s['start'])} --> {ts(s['end'])}\n{txt}\n\n")
iso3 = {"ky": "kir", "tr": "tur", "en": "eng", "ru": "rus"}.get(lang, lang)
src = f"{I}/src.mp4"
print("writing the mp4s...", flush=True)
ffmpeg("-i", src, "-i", f"{O}/mix.wav", "-i", srt, "-map", "0:v", "-map", "1:a", "-map", "2", "-c:v", "copy",
       "-c:a", "aac", "-b:a", "192k", "-c:s", "mov_text", "-metadata:s:a:0", f"language={iso3}",
       "-metadata:s:s:0", f"language={iso3}", "-shortest", f"{O}/{name}_{lang}.mp4")
srt_esc = srt.replace("\\", "\\\\").replace(":", "\\:").replace("'", "\\'")
ffmpeg("-i", src, "-i", f"{O}/mix.wav", "-vf", f"subtitles='{srt_esc}':force_style='FontSize=20,Outline=2'",
       "-map", "0:v", "-map", "1:a", "-c:v", "libx264", "-crf", "20", "-preset", "medium", "-c:a", "aac",
       "-b:a", "192k", "-shortest", f"{O}/{name}_{lang}_subs_burned.mp4")
with open(f"{O}/timing.md", "w", encoding="utf-8") as f:
    f.write("| line | length factor | each phrase starts vs his (s) | ends vs his (s) |\n|---|---|---|---|\n")
    for r in table:
        f.write("| %s | %s | %s | %s |\n" % r)
st = [float(v) for r in table if r[2] for v in r[2].split()]
en = [float(r[3]) for r in table if r[3]]
print(f"{len(st)} phrases: {sum(abs(v) <= 0.3 for v in st)} start within 0.3 s of his (latest {max(st, default=0):+.1f} s); "
      f"{sum(abs(v) <= 0.5 for v in en)} of {len(en)} lines end within 0.5 s (latest {max(en, default=0):+.1f} s)")
print("done:", f"{O}/{name}_{lang}_subs_burned.mp4")
