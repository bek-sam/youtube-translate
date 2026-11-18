"""Step 7: cut each converted line at its pause points and put each piece where his matching phrase starts;
lines kept in the original language stay in the speaker's own voice; mix with the background, exactly as long
as the video and as loud as the original; write subtitles, two mp4s, the audio track for YouTube's
multi-language audio (<lang>_track.m4a / .wav) and timing.md. usage: assemble.py <video_dir> (lang: TGT_LANG)"""
import os
import re
import sys

import numpy as np
import soundfile as sf

from common import SR, cfg, ffmpeg, groups, ldir, load_json, save_json, stems

I = os.path.abspath(sys.argv[1])
lang = cfg("TGT_LANG")
LD = ldir(I, lang)
O = f"{LD}/dub"
segs = load_json(f"{I}/segments.json")
tr = load_json(f"{LD}/translation.json")
subs = load_json(f"{LD}/subtitles.json") if os.path.exists(f"{LD}/subtitles.json") else {}
name = os.path.basename(I.rstrip("/"))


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


MAX_TEMPO = float(cfg("CATCHUP_MAX"))   # how much faster a late piece may be read to catch up (1.12 = 12%)


def tempo(x, f):
    """x read f times faster, same pitch (ffmpeg atempo: clean up to ~1.15)."""
    if f <= 1.005:
        return x
    a, b = f"{O}/_t_in.wav", f"{O}/_t_out.wav"
    sf.write(a, x, SR)
    ffmpeg("-i", a, "-filter:a", f"atempo={f:.4f}", b)
    y, _ = sf.read(b)
    os.remove(a)
    os.remove(b)
    return y


def trim(x, db=-38):
    on = np.where(env(x) > db)[0]
    return x[max(0, on[0] * 441 - 441): min(len(x), (on[-1] + 1) * 441 + 1764)] if len(on) else x


missing = [k for k in tr if not os.path.exists(f"{O}/conv/{k}.meta.json")]
if missing:
    sys.exit(f"lines without voice yet: {missing} (run the --go step)")
vp, bp = stems(I)
vocals = load(vp)
bg = load(bp)
track = np.zeros(len(bg) + SR * 5)
cursor, table, place, last_spk, sped = 0.0, [], {}, None, 0
for idx, s in enumerate(segs):
    k = str(s["id"])
    a, b = int(s["start"] * SR), int(s["end"] * SR)
    if k not in tr:  # kept in the original language: his own voice
        track[a:b] += vocals[a:b]
        cursor, last_spk = s["end"], s.get("speaker")
        table.append((k, "original voice", "", ""))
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
    # the pauses were measured again (new separation, other pause setting) and no longer match the | marks:
    # join the phrases with the shortest gap, or the pieces, until the counts match
    while len(starts) > len(pieces) > 0:
        i = min(range(len(starts) - 1), key=lambda j: starts[j + 1] - ends[j])
        starts, ends = starts[:i + 1] + starts[i + 2:], ends[:i] + ends[i + 1:]
    while len(pieces) > len(starts) > 0:
        i = min(range(len(pieces) - 1), key=lambda j: len(pieces[j]) + len(pieces[j + 1]))
        pieces = pieces[:i] + [np.concatenate([pieces[i], np.zeros(int(0.15 * SR)), pieces[i + 1]])] + pieces[i + 2:]
    if len(pieces) != len(starts):
        sys.exit(f"line {k}: {len(pieces)} pieces but he has {len(starts)} phrases — fix its | marks in REVIEW.md")
    nxt = segs[idx + 1] if idx + 1 < len(segs) else None
    limit = nxt["start"] - 0.05 if nxt is not None and str(nxt["id"]) not in tr else None  # never run into his original
    devs = []
    place[k] = {"orig": [[round(a_, 3), round(b_, 3)] for a_, b_ in zip(starts, ends)], "dub": []}
    spk = s.get("speaker")
    for pi, (pc, gs, ge) in enumerate(zip(pieces, starts, ends)):
        # a new speaker may come in right after the last one (people answer quickly); the same speaker keeps a breath
        t0 = max(gs, cursor if spk == last_spk else cursor - 0.07)
        # running late, or about to push the next phrase late: read this piece a little faster to catch up
        nxt_start = starts[pi + 1] if pi + 1 < len(starts) else (nxt["start"] if nxt is not None else None)
        late_end = (t0 + len(pc) / SR + 0.12 - nxt_start) if nxt_start is not None else 0
        need = max(t0 - gs, late_end)
        if need > 0.1 and len(pc) > SR * 0.4:
            f = min(MAX_TEMPO, (len(pc) / SR) / max(0.2, len(pc) / SR - need))
            pc = tempo(pc, f)
            sped += f > 1.005
        p = int(t0 * SR)
        if limit is not None and pi == len(pieces) - 1 and t0 + len(pc) / SR > limit:
            keep = max(int((limit - t0) * SR), 1)
            f = min(int(0.15 * SR), keep)
            pc = pc[:keep].copy()
            pc[-f:] *= np.linspace(1, 0, f)
        track[p:p + len(pc)] += pc
        place[k]["dub"].append([round(t0, 3), round(t0 + len(pc) / SR, 3)])
        cursor, last_spk = t0 + len(pc) / SR + 0.12, spk
        devs.append((round(t0 - gs, 2), round(t0 + len(pc) / SR - ge, 2)))
    table.append((k, f"x{la:.2f}", " ".join(f"{d0:+.1f}" for d0, _ in devs), f"{devs[-1][1]:+.1f}"))

# exactly the video's length: a voice still speaking at the very end fades out over its last 0.3 s
L = len(load(f"{I}/audio.wav"))
over = max(0, int(np.nonzero(track)[0][-1]) + 1 - L) / SR if np.any(track) else 0
track = track[:L]
if over:
    f = min(int(0.3 * SR), L)
    track[-f:] *= np.linspace(1, 0, f)
    print(f"the dub ran {over:.1f} s past the end of the video: faded out", flush=True)
bgx = np.zeros(L)
bgx[:min(L, len(bg))] = bg[:L]
mix = track + bgx


def active_rms(x):
    a = np.abs(x) > 0.01
    return rms(x[a]) if a.any() else rms(x)


orig = load(f"{I}/audio.wav")
mix *= active_rms(orig) / active_rms(mix)      # as loud as the original
mix /= max(1.0, np.abs(mix).max() / 0.97)
sf.write(f"{O}/voice_only.wav", track / max(1.0, np.abs(track).max() / 0.97), SR)
sf.write(f"{O}/mix.wav", mix, SR)
# the track to upload in YouTube Studio -> Languages -> Dub (same length as the video)
sf.write(f"{O}/{lang}_track.wav", mix, SR, subtype="PCM_24")
ffmpeg("-i", f"{O}/mix.wav", "-c:a", "aac", "-b:a", "256k", f"{O}/{lang}_track.m4a")


def ts(t):
    ms = int(round(t * 1000))
    return f"{ms // 3600000:02}:{ms // 60000 % 60:02}:{ms // 1000 % 60:02},{ms % 1000:03}"


def subtitle(s):
    if subs.get(str(s["id"])):
        return subs[str(s["id"])]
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
from langs import info  # noqa: E402
iso3 = info(lang)["iso3"]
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
    f.write("| line | length factor | each phrase starts vs the original (s) | ends vs the original (s) |\n|---|---|---|---|\n")
    for r in table:
        f.write("| %s | %s | %s | %s |\n" % r)
st = [float(v) for r in table if r[2] for v in r[2].split()]
en = [float(r[3]) for r in table if r[3]]
summary = {"phrases": len(st), "start_within_0.3": sum(abs(v) <= 0.3 for v in st),
           "latest_start": max(st, default=0), "lines": len(en), "end_within_0.5": sum(abs(v) <= 0.5 for v in en),
           "latest_end": max(en, default=0), "overrun_s": round(over, 2), "length_s": round(L / SR, 2)}
save_json(summary, f"{O}/timing.json")
save_json(place, f"{O}/placements.json")   # where each phrase is in the original and in the dub (match.py)
print(f"{sped} pieces read up to {MAX_TEMPO:.2f}x faster to stay on time", flush=True)
print(f"{len(st)} phrases: {summary['start_within_0.3']} start within 0.3 s of the original "
      f"(latest {summary['latest_start']:+.1f} s); {summary['end_within_0.5']} of {len(en)} lines end within 0.5 s "
      f"(latest {summary['latest_end']:+.1f} s)")
print("done:", f"{O}/{name}_{lang}_subs_burned.mp4")
