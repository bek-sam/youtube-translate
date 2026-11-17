"""Step 4: measure when the speaker talks and pauses inside each line (from the separated voice).
The voice reference clips are cut afterwards by speakers.py refs.
usage: measure.py <video_dir>"""
import os
import sys

import numpy as np
import soundfile as sf

from common import cfg, load_json, save_json, stems, syllables

I = os.path.abspath(sys.argv[1])
segs = load_json(f"{I}/segments.json")
x, sr = sf.read(stems(I)[0], always_2d=True)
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
