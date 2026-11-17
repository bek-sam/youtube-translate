"""Speakers: run diarization (who speaks when) on the separated voice -> diarization.json; after the lines
are measured, `speakers.py refs` cuts each speaker's reference clips and writes speakers.json:
  {"SPEAKER_00": {"profile": "auto", "ref": ..., "ref_short": ..., "ref_text": ..., "seconds": ...}, ...}
Edit "profile" to a voices/<name>/ profile (e.g. "hoca") to use a fine-tuned voice for that person.
SPEAKERS=1 (or no HF_TOKEN) = one speaker, the old behaviour; SPEAKERS=<n> fixes the number of speakers.
usage: speakers.py <video_dir>          (diarization)
       speakers.py refs <video_dir>     (reference clips + speakers.json, after measure.py)"""
import os
import subprocess
import sys

import numpy as np
import soundfile as sf

from common import ROOT, cfg, ffmpeg, load_json, save_json, stems


def diarize(I):
    out = f"{I}/diarization.json"
    if os.path.exists(out):
        print("diarization.json exists: kept")
        return
    py = os.path.join(ROOT, "envs", "diar", "bin", "python")
    mode = cfg("SPEAKERS")
    tok = cfg("HF_TOKEN")   # environment or config.env
    if mode == "1" or not os.path.exists(py) or not tok:
        why = "SPEAKERS=1" if mode == "1" else ("no envs/diar" if not os.path.exists(py) else "no HF_TOKEN")
        print(f"one speaker ({why})")
        return
    w16 = f"{I}/voice16k.wav"
    ffmpeg("-i", stems(I)[0], "-ac", "1", "-ar", "16000", w16)
    print("finding the speakers (pyannote)...", flush=True)
    r = subprocess.run([py, os.path.join(ROOT, "tools", "diar_worker.py"), w16, out, mode],
                       env=dict(os.environ, HF_TOKEN=tok, PYTORCH_ENABLE_MPS_FALLBACK="1"), capture_output=True, text=True)
    os.remove(w16)
    print((r.stdout or "").strip()[-300:])
    if r.returncode:
        print("diarization failed, using one speaker:", (r.stderr or "")[-600:])


def speaker_at(turns, a, b):
    """The speaker who talks most between a and b (None without diarization)."""
    if not turns:
        return None
    tally = {}
    for t0, t1, lab in turns:
        o = min(b, t1) - max(a, t0)
        if o > 0:
            tally[lab] = tally.get(lab, 0) + o
    return max(tally, key=tally.get) if tally else None


def best_window(x, sr, spans, W):
    """Start of the W-second window inside spans with the most even, voiced speech."""
    hop = int(sr * 0.05)
    best, best_score = None, -1
    for a, b in spans:
        for t0 in np.arange(a, max(a, b - min(W, b - a)) + 0.01, 0.5):
            y = x[int(t0 * sr):int((t0 + W) * sr)]
            if len(y) < min(W, b - a) * sr * 0.95 or len(y) < hop * 4:
                continue
            e = np.array([np.sqrt(np.mean(y[i:i + hop] ** 2) + 1e-12) for i in range(0, len(y) - hop, hop)])
            db = 20 * np.log10(e / (e.max() + 1e-12))
            voiced = db > -30
            score = voiced.mean() * min(1, (b - a) / W) - 0.01 * np.std(db[voiced]) if voiced.any() else 0
            if score > best_score:
                best, best_score = t0, score
    return best


def refs(I):
    segs = load_json(f"{I}/segments.json")
    words = load_json(f"{I}/words.json")
    x, sr = sf.read(stems(I)[0], always_2d=True)
    x = x.mean(1)
    old = load_json(f"{I}/speakers.json") if os.path.exists(f"{I}/speakers.json") else {}
    labs = sorted({s.get("speaker", "S1") for s in segs})
    out = {}
    for lab in labs:
        mine = [s for s in segs if s.get("speaker", "S1") == lab and not s.get("keep_original")]
        spans = [(s["timing"]["speech_start"], s["timing"]["speech_end"]) for s in mine if "timing" in s]
        secs = sum(b - a for a, b in spans)
        sfx = "" if lab == "S1" else f"_{lab}"
        ref, short = f"{I}/ref{sfx}.wav", f"{I}/ref_short{sfx}.wav"
        if not os.path.exists(ref):    # Seed-VC reference: up to REF_SECONDS
            t0 = best_window(x, sr, spans, float(cfg("REF_SECONDS"))) or (spans[0][0] if spans else 0)
            sf.write(ref, x[int(t0 * sr):int((t0 + float(cfg("REF_SECONDS"))) * sr)], sr)
        prev = old.get(lab, {})
        if not os.path.exists(short) or not prev.get("ref_text"):   # OmniVoice reference: 3-10 s with its text
            t0 = best_window(x, sr, spans, 9.0) or (spans[0][0] if spans else 0)
            # start and end on word boundaries so the text matches the audio
            ws = [w for w in words if t0 - 0.3 <= w[0] <= t0 + 9.0]
            if len(ws) > 2:
                t0, t1 = ws[0][0] - 0.05, ws[-1][0] - 0.05
                txt = " ".join(w[1] for w in ws[:-1])
            else:
                t1, txt = t0 + 9.0, ""
            sf.write(short, x[int(t0 * sr):int(t1 * sr)], sr)
            prev = dict(prev, ref_text=txt)
        first = cfg("DEFAULT_PROFILE") or ("default" if cfg("CONTENT") == "vaaz" else "auto")
        out[lab] = {"profile": prev.get("profile", first if len(labs) == 1 else "auto"),
                    "ref": ref, "ref_short": short, "ref_text": prev.get("ref_text", ""),
                    "seconds": round(secs, 1), "lines": len(mine)}
    save_json(out, f"{I}/speakers.json")
    for lab, d in out.items():
        print(f"{lab}: {d['lines']} lines, {d['seconds']} s of speech, profile {d['profile']}")


if __name__ == "__main__":
    if sys.argv[1] == "refs":
        refs(os.path.abspath(sys.argv[2]))
    else:
        diarize(os.path.abspath(sys.argv[1]))
