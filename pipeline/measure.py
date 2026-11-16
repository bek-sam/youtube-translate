"""Step 4: measure when the speaker talks and pauses inside each line (from the separated voice), and cut
ref.wav: the clearest stretch of his speech, used by Seed-VC as the voice reference.
usage: measure.py <video_dir>"""
import os
import sys

import numpy as np
import soundfile as sf

from common import cfg, load_json, save_json, syllables

I = os.path.abspath(sys.argv[1])
segs = load_json(f"{I}/segments.json")
x, sr = sf.read(f"{I}/stems/htdemucs/audio/vocals.wav", always_2d=True)
x = x.mean(1)
hop = int(sr * 0.01)
lang = cfg("SRC_LANG")


def speech_runs(a, b, sil_db=-35, min_gap=0.25):
    y = x[int(a * sr):int(b * sr)]
    if len(y) < 2 * hop:
        return []
    e = np.array([np.sqrt(np.mean(y[i:i + hop] ** 2) + 1e-12) for i in range(0, len(y) - hop, hop)])
    on = 20 * np.log10(e / (e.max() + 1e-12)) > sil_db
    runs, i, n = [], 0, len(on)
    while i < n:
        if on[i]:
            j = i
            while j < n and on[j]:
                j += 1
            runs.append([i * 0.01, j * 0.01])
            i = j
        else:
            i += 1
    merged = []
    for r in runs:
        if merged and r[0] - merged[-1][1] < min_gap:
            merged[-1][1] = r[1]
        else:
            merged.append(r)
    return [r for r in merged if r[1] - r[0] > 0.12]


print("line  slot  speaking pauses syll pace")
for s in segs:
    runs = speech_runs(s["start"], s["end"])
    if not runs:
        s["timing"] = {"speech_start": s["start"], "speech_end": s["start"] + 0.5, "speaking_s": 0.5, "pauses": [],
                       "src_syll": 0, "pace_syll_s": None}
        continue
    pauses = [[round(runs[k][1], 2), round(runs[k + 1][0] - runs[k][1], 2)] for k in range(len(runs) - 1)]
    speak = sum(r[1] - r[0] for r in runs)
    syl = syllables(s["src"], lang)
    s["timing"] = {"speech_start": round(s["start"] + runs[0][0], 2), "speech_end": round(s["start"] + runs[-1][1], 2),
                   "speaking_s": round(speak, 2), "pauses": pauses, "src_syll": syl,
                   "pace_syll_s": round(syl / speak, 2) if speak else None}
    print("%4d %5.1f %8.1f %6d %4d %4.1f" % (s["id"], s["end"] - s["start"], speak, len(pauses), syl, syl / speak))
save_json(segs, f"{I}/segments.json")

# reference clip: the window (inside normal, non-quotation lines) with the most speech and the most even loudness
if not os.path.exists(f"{I}/ref.wav"):
    W = float(cfg("REF_SECONDS"))
    best, best_score = None, -1
    for s in segs:
        if s.get("keep_original"):
            continue
        for t0 in np.arange(s["start"], s["end"] - 4, 1.0):
            t1 = t0 + W
            if any(z.get("keep_original") and z["start"] < t1 and z["end"] > t0 for z in segs):
                continue
            y = x[int(t0 * sr):int(t1 * sr)]
            if len(y) < W * sr * 0.95:
                continue
            e = np.array([np.sqrt(np.mean(y[i:i + hop * 5] ** 2) + 1e-12) for i in range(0, len(y) - hop * 5, hop * 5)])
            db = 20 * np.log10(e / (e.max() + 1e-12))
            voiced = db > -30
            score = voiced.mean() - 0.01 * np.std(db[voiced]) if voiced.any() else 0
            if score > best_score:
                best, best_score = t0, score
    if best is None:
        best = segs[0]["start"]
    sf.write(f"{I}/ref.wav", x[int(best * sr):int((best + W) * sr)], sr)
    print(f"ref.wav: {best:.1f}-{best + W:.1f} s")
