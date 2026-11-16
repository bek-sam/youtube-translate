"""Step 6 (spends ElevenLabs credits): for each line, one TTS take with per-character times, then Seed-VC
converts it towards his voice and evens its length to his (one factor per line, 0.90-1.15).
Lines already made with the same text are skipped; a line whose text changed is redone and its old files
are moved to dub/old_tryN/. usage: synth.py <video_dir> [--only 3,4]"""
import glob
import os
import shutil
import subprocess
import sys
import tempfile

import numpy as np

from common import cfg, ffmpeg, groups, load_json, path_cfg, save_json
import elevenlabs

I = os.path.abspath(sys.argv[1])
only = set(sys.argv[sys.argv.index("--only") + 1].split(",")) if "--only" in sys.argv else None
O = f"{I}/dub"
os.makedirs(f"{O}/tts", exist_ok=True)
os.makedirs(f"{O}/conv", exist_ok=True)
segs = load_json(f"{I}/segments.json")
tr = load_json(f"{I}/translation.json")
la_min = load_json(f"{I}/la_min.json") if os.path.exists(f"{I}/la_min.json") else {}
PUNCT = ",.;:—–-!?»«"


def archive(k):
    """Move a line's old files to dub/old_tryN/ (never deleted)."""
    files = glob.glob(f"{O}/tts/{k}.*") + glob.glob(f"{O}/conv/{k}.*")
    if not files:
        return
    n = 1
    while glob.glob(f"{O}/old_try{n}/*_{k}.*"):
        n += 1
    os.makedirs(f"{O}/old_try{n}", exist_ok=True)
    for f in files:
        shutil.move(f, f"{O}/old_try{n}/{os.path.basename(os.path.dirname(f))}_{os.path.basename(f)}")


def seedvc(src, out, la):
    if cfg("SEEDVC").lower() == "off":   # no voice conversion: just even the length with ffmpeg
        ffmpeg("-i", src, "-filter:a", f"atempo={1 / la:.4f}", "-ar", "44100", "-ac", "1", out)
        return True
    d = path_cfg("SEEDVC_DIR")
    py = path_cfg("SEEDVC_PYTHON") or f"{d}/.venv/bin/python"
    with tempfile.TemporaryDirectory() as tmp:
        cmd = [py, "inference.py", "--source", src, "--target", f"{I}/ref.wav", "--output", tmp,
               "--diffusion-steps", cfg("SEEDVC_STEPS"), "--length-adjust", f"{la:.3f}",
               "--inference-cfg-rate", cfg("SEEDVC_CFG"), "--f0-condition", "False", "--auto-f0-adjust", "False",
               "--fp16", "False"]
        if path_cfg("SEEDVC_CHECKPOINT"):
            cmd += ["--checkpoint", path_cfg("SEEDVC_CHECKPOINT"), "--config", path_cfg("SEEDVC_CONFIG")]
        r = subprocess.run(cmd, cwd=d, capture_output=True, text=True,
                           env=dict(os.environ, PYTORCH_ENABLE_MPS_FALLBACK="1"))
        f = glob.glob(f"{tmp}/vc_*.wav")
        if r.returncode or not f:
            print((r.stderr or r.stdout)[-800:])
            return False
        ffmpeg("-i", f[0], "-ar", "44100", "-ac", "1", out)
    return True


todo = [s for s in segs if str(s["id"]) in tr and (only is None or str(s["id"]) in only)]
force = only is not None and "--force" in sys.argv
need = sum(len(tr[str(s["id"])]) for s in todo
           if force or not os.path.exists(f"{O}/conv/{s['id']}.meta.json")
           or load_json(f"{O}/conv/{s['id']}.meta.json").get("text", tr[str(s["id"])]) != tr[str(s["id"])])
left = elevenlabs.credits()
print(f"about {need} credits needed, {left} left", flush=True)
if need > left:
    sys.exit("not enough ElevenLabs credits")

for s in todo:
    k = str(s["id"])
    meta_p = f"{O}/conv/{k}.meta.json"
    if os.path.exists(meta_p) and os.path.exists(f"{O}/conv/{k}.wav"):
        meta = load_json(meta_p)
        if meta.get("text", tr[k]) == tr[k] and not force:
            continue
        archive(k)
    chunks = [c.strip() for c in tr[k].split("|")]
    text, ends_idx = "", []
    for i, c in enumerate(chunks):
        if i < len(chunks) - 1 and c[-1] not in PUNCT:
            c += ","   # make the voice pause where he pauses
        text += ("" if i == 0 else " ") + c
        ends_idx.append(len(text) - 1)
    mp3 = f"{O}/tts/{k}.mp3"
    if not os.path.exists(mp3 + ".align.json"):
        elevenlabs.tts(mp3, text)
    al = load_json(mp3 + ".align.json")
    assert "".join(al["characters"]) == text, f"alignment text mismatch on line {k}"
    st, en = al["character_start_times_seconds"], al["character_end_times_seconds"]

    def first_letter(a):
        while a < len(text) and not text[a].isalpha():
            a += 1
        return a

    def last_letter(b):
        while b > 0 and not text[b].isalpha():
            b -= 1
        return b

    starts_idx = [0] + [e + 1 for e in ends_idx[:-1]]
    spans = [(st[first_letter(a)], en[last_letter(b)]) for a, b in zip(starts_idx, ends_idx)]
    g0, g1 = groups(s)
    his = sum(b - a for a, b in zip(g0, g1))
    la = float(np.clip(his / sum(b - a for a, b in spans), float(la_min.get(k, 0.90)), 1.15))
    wav = f"{O}/tts/{k}.wav"
    ffmpeg("-i", mp3, "-ar", "44100", "-ac", "1", wav)
    ok = seedvc(wav, f"{O}/conv/{k}.wav", la)
    print(f"line {k}: x{la:.2f} {'ok' if ok else 'VOICE CONVERSION FAILED'}", flush=True)
    if ok:
        save_json({"la": la, "tts_spans": spans, "chunks": chunks, "text": tr[k]}, meta_p)
print("voice done")
