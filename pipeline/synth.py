"""Step 6: read every line in its speaker's voice.
- ElevenLabs (spends credits): one take per line with per-character times, in the speaker profile's voice.
- OmniVoice (local, free): each piece read at exactly the length of the original phrase (`duration=`),
  cloned from the speaker's short reference clip; the pieces are joined with known gaps.
Then Seed-VC converts each line towards that speaker's voice (the profile's fine-tuned model, or the base
model with the speaker's own clip) and evens its length (one factor per line, 0.90-1.15; 1.0 for OmniVoice).
Lines already made with the same text are skipped; a changed line is redone and its old files are moved to
dub/old_tryN/. usage: synth.py <video_dir> [--only 3,4] [--force]       (language: TGT_LANG)"""
import glob
import os
import shutil
import subprocess
import sys
import tempfile

import numpy as np
import soundfile as sf

from common import ROOT, cfg, ffmpeg, groups, ldir, load_json, path_cfg, profile, save_json, speakers
from langs import engine as lang_engine, learn_rate, units

I = os.path.abspath(sys.argv[1])
lang = cfg("TGT_LANG")
L = ldir(I, lang)
only = set(sys.argv[sys.argv.index("--only") + 1].split(",")) if "--only" in sys.argv else None
O = f"{L}/dub"
for d in ("tts", "conv"):
    os.makedirs(f"{O}/{d}", exist_ok=True)
segs = load_json(f"{I}/segments.json")
tr = load_json(f"{L}/translation.json")
la_min = load_json(f"{L}/la_min.json") if os.path.exists(f"{L}/la_min.json") else {}
SPK = speakers(I)
ENG = lang_engine(lang)
PUNCT = ",.;:—–-!?»«،。、"
GAP = 0.25   # seconds between OmniVoice pieces inside a line


def archive(k):
    """Move a line's old files to dub/old_tryN/ (never deleted)."""
    files = glob.glob(f"{O}/tts/{k}.*") + glob.glob(f"{O}/tts/{k}_p*.wav") + glob.glob(f"{O}/conv/{k}.*")
    if not files:
        return
    n = 1
    while glob.glob(f"{O}/old_try{n}/*_{k}.*") or glob.glob(f"{O}/old_try{n}/*_{k}_p*"):
        n += 1
    os.makedirs(f"{O}/old_try{n}", exist_ok=True)
    for f in files:
        shutil.move(f, f"{O}/old_try{n}/{os.path.basename(os.path.dirname(f))}_{os.path.basename(f)}")


def spk_of(s):
    lab = s.get("speaker", "S1")
    d = SPK.get(lab) or next(iter(SPK.values()))
    return lab, d, profile(d.get("profile", "default"))


def seedvc(src, out, la, ref, prof):
    """Voice conversion towards ref (and length factor la). Without Seed-VC: only the length factor."""
    after = cfg("SEEDVC_AFTER_OMNIVOICE").lower()   # on = only with a fine-tuned model, always, off
    off = (prof.get("seedvc") or cfg("SEEDVC")).lower() == "off" or (ENG == "omnivoice" and (
        after == "off" or (after == "on" and not prof.get("seedvc_checkpoint"))))
    if off:
        ffmpeg("-i", src, "-filter:a", f"atempo={1 / la:.4f}", "-ar", "44100", "-ac", "1", out)
        return True
    d = path_cfg("SEEDVC_DIR")
    py = path_cfg("SEEDVC_PYTHON") or f"{d}/.venv/bin/python"
    with tempfile.TemporaryDirectory() as tmp:
        cmd = [py, "inference.py", "--source", src, "--target", ref, "--output", tmp,
               "--diffusion-steps", cfg("SEEDVC_STEPS"), "--length-adjust", f"{la:.3f}",
               "--inference-cfg-rate", cfg("SEEDVC_CFG"), "--f0-condition", "False", "--auto-f0-adjust", "False",
               "--fp16", "False"]
        if prof.get("seedvc_checkpoint"):
            cmd += ["--checkpoint", prof["seedvc_checkpoint"], "--config", prof["seedvc_config"]]
        r = subprocess.run(cmd, cwd=d, capture_output=True, text=True,
                           env=dict(os.environ, PYTORCH_ENABLE_MPS_FALLBACK="1"))
        f = glob.glob(f"{tmp}/vc_*.wav")
        if r.returncode or not f:
            print((r.stderr or r.stdout)[-800:])
            return False
        ffmpeg("-i", f[0], "-ar", "44100", "-ac", "1", out)
    return True


def voiced_seconds(x, sr, db=-38):
    hop = int(sr * 0.01)
    e = np.array([np.sqrt(np.mean(x[i:i + hop] ** 2) + 1e-12) for i in range(0, max(1, len(x) - hop), hop)])
    return float((20 * np.log10(e / (e.max() + 1e-12) + 1e-9) > db).sum() * 0.01)


def trim_edges(x, sr, db=-40):
    hop = int(sr * 0.01)
    e = np.array([np.sqrt(np.mean(x[i:i + hop] ** 2) + 1e-12) for i in range(0, max(1, len(x) - hop), hop)])
    on = np.where(20 * np.log10(e / (e.max() + 1e-12) + 1e-9) > db)[0]
    return x[max(0, on[0] * hop - hop): min(len(x), (on[-1] + 2) * hop)] if len(on) else x


def chunks_of(k):
    return [c.strip() for c in tr[k].split("|")]


def needs(s):
    k = str(s["id"])
    mp = f"{O}/conv/{k}.meta.json"
    return force or not os.path.exists(mp) or not os.path.exists(f"{O}/conv/{k}.wav") or \
        load_json(mp).get("text", tr[k]) != tr[k]


todo = [s for s in segs if str(s["id"]) in tr and (only is None or str(s["id"]) in only)]
force = only is not None and "--force" in sys.argv
todo = [s for s in todo if needs(s)]
print(f"{len(todo)} lines to read with {ENG} ({lang})", flush=True)
if not todo:
    print("voice done")
    sys.exit(0)

if ENG == "elevenlabs":
    import elevenlabs
    need = sum(len(tr[str(s["id"])]) for s in todo)
    left = elevenlabs.credits()
    print(f"about {need} credits needed, {left} left", flush=True)
    if need > left:
        sys.exit("not enough ElevenLabs credits")

# OmniVoice: read all pieces of all lines in one run (the model loads once)
if ENG == "omnivoice":
    jobs = []
    for s in todo:
        k = str(s["id"])
        if os.path.exists(f"{O}/conv/{k}.meta.json"):
            archive(k)
        lab, d, prof = spk_of(s)
        g0, g1 = groups(s)
        cs = chunks_of(k)
        if len(cs) != len(g0):
            sys.exit(f"line {k}: {len(cs)} pieces but the speaker has {len(g0)} phrases — fix its | marks")
        for i, (c, a, b) in enumerate(zip(cs, g0, g1)):
            jobs.append({"text": c, "language": lang, "ref_audio": d.get("ref_short") or d["ref"],
                         "ref_text": d.get("ref_text", ""), "duration": round(max(0.4, b - a), 2),
                         "out": f"{O}/tts/{k}_p{i}.wav"})
    jp = f"{O}/tts/jobs.json"
    save_json(jobs, jp)
    py = os.path.join(ROOT, "envs", "omni", "bin", "python")
    if not os.path.exists(py):
        sys.exit("OmniVoice is not installed: run setup.sh")
    r = subprocess.run([py, os.path.join(ROOT, "tools", "omni_worker.py"), jp, cfg("OMNIVOICE_STEPS"), cfg("OMNIVOICE_DTYPE"), cfg("OMNIVOICE_BATCH")],
                       env=dict(os.environ, PYTORCH_ENABLE_MPS_FALLBACK="1"))
    if r.returncode:
        sys.exit("OmniVoice failed")

for s in todo:
    k = str(s["id"])
    lab, d, prof = spk_of(s)
    cs = chunks_of(k)
    meta_p = f"{O}/conv/{k}.meta.json"
    wav = f"{O}/tts/{k}.wav"
    if ENG == "elevenlabs":
        if os.path.exists(meta_p):
            archive(k)
        text, ends_idx = "", []
        for i, c in enumerate(cs):
            if i < len(cs) - 1 and c and c[-1] not in PUNCT:
                c += ","   # make the voice pause where the speaker pauses
            text += ("" if i == 0 else " ") + c
            ends_idx.append(len(text) - 1)
        mp3 = f"{O}/tts/{k}.mp3"
        if not os.path.exists(mp3 + ".align.json"):
            elevenlabs.tts(mp3, text, voice_id=prof.get("elevenlabs_voice_id"), lang=lang)
        al = load_json(mp3 + ".align.json")
        assert "".join(al["characters"]) == text, f"alignment text mismatch on line {k}"
        st, en = al["character_start_times_seconds"], al["character_end_times_seconds"]

        def first_letter(a):
            while a < len(text) and not text[a].isalpha():
                a += 1
            return min(a, len(text) - 1)

        def last_letter(b):
            while b > 0 and not text[b].isalpha():
                b -= 1
            return b

        starts_idx = [0] + [e + 1 for e in ends_idx[:-1]]
        spans = [(st[first_letter(a)], en[last_letter(b)]) for a, b in zip(starts_idx, ends_idx)]
        g0, g1 = groups(s)
        his = sum(b - a for a, b in zip(g0, g1))
        mine = sum(b - a for a, b in spans)
        learn_rate(lang, ENG, units(tr[k], lang), mine)
        la = float(np.clip(his / mine, float(la_min.get(k, 0.90)), 1.15))
        ffmpeg("-i", mp3, "-ar", "44100", "-ac", "1", wav)
    else:   # OmniVoice pieces -> one line with known spans
        parts, spans, t = [], [], 0.0
        for i in range(len(cs)):
            x, sr = sf.read(f"{O}/tts/{k}_p{i}.wav")
            x = trim_edges(x, sr)
            if sr != 44100:
                tmp = f"{O}/tts/{k}_p{i}.44.wav"
                sf.write(tmp, x, sr)
                ffmpeg("-i", tmp, "-ar", "44100", "-ac", "1", tmp + ".wav")
                x, sr = sf.read(tmp + ".wav")
                os.remove(tmp)
                os.remove(tmp + ".wav")
            parts += [x, np.zeros(int(GAP * sr))]
            spans.append((t, t + len(x) / sr))
            t += len(x) / sr + GAP
        sf.write(wav, np.concatenate(parts[:-1]), 44100)
        la = 1.0
    ok = seedvc(wav, f"{O}/conv/{k}.wav", la, d["ref"], prof)
    print(f"line {k} ({lab}): x{la:.2f} {'ok' if ok else 'VOICE CONVERSION FAILED'}", flush=True)
    if ok:
        save_json({"la": la, "tts_spans": spans, "chunks": cs, "text": tr[k], "engine": ENG, "speaker": lab}, meta_p)
print("voice done")
