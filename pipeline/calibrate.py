"""Before the first translation into a language: measure how fast its voice speaks (speech units per second)
so that translate.py writes lines of the right length. Claude translates a few lines freely, the engine
reads them at its natural pace, and the rate goes to models/rates.json (key <lang>:<engine>).
Skipped when the rate is already known or set (SYLL_RATE). usage: calibrate.py <video_dir>  (lang: TGT_LANG)"""
import json
import os
import subprocess
import sys
import tempfile

import numpy as np
import soundfile as sf

from claude_call import ask
from common import ROOT, cfg, ldir, load_json, speaker_profile, speakers
from langs import engine, learn_rate, name, rate_source, units

I = os.path.abspath(sys.argv[1])
lang = cfg("TGT_LANG")
ldir(I, lang)
eng = engine(lang)
if rate_source(lang, eng) != "default":
    print(f"{name(lang)} rate for {eng} is known ({rate_source(lang, eng)}): skipped")
    sys.exit(0)
segs = [s for s in load_json(f"{I}/segments.json") if not s.get("keep_original")]
pick = sorted(segs, key=lambda s: -len(s["src"]))[:4]
r = ask(f"Translate each line into natural spoken {name(lang)} (numbers as words, no abbreviations).\n" +
        "\n".join(f"id {s['id']}: {s['src']}" for s in pick),
        f"You are an expert {name(lang)} translator.",
        {"type": "object", "required": ["lines"], "properties": {"lines": {"type": "array", "items": {
            "type": "object", "required": ["id", "text"],
            "properties": {"id": {"type": "integer"}, "text": {"type": "string"}}}}}}, effort="low")
texts = [L["text"].strip() for L in r["lines"] if L["text"].strip()]


def voiced(x, sr, db=-38):
    hop = int(sr * 0.01)
    e = np.array([np.sqrt(np.mean(x[i:i + hop] ** 2) + 1e-12) for i in range(0, max(1, len(x) - hop), hop)])
    return float((20 * np.log10(e / (e.max() + 1e-12) + 1e-9) > db).sum() * 0.01)


spk = next(iter(speakers(I).values()))
with tempfile.TemporaryDirectory() as tmp:
    if eng == "omnivoice":
        jobs = [{"text": t, "language": lang, "ref_audio": spk.get("ref_short") or spk["ref"],
                 "ref_text": spk.get("ref_text", ""), "duration": None, "out": f"{tmp}/{i}.wav"}
                for i, t in enumerate(texts)]
        json.dump(jobs, open(f"{tmp}/jobs.json", "w"), ensure_ascii=False)
        subprocess.run([os.path.join(ROOT, "envs", "omni", "bin", "python"), os.path.join(ROOT, "tools", "omni_worker.py"),
                        f"{tmp}/jobs.json", cfg("OMNIVOICE_STEPS"), cfg("OMNIVOICE_DTYPE"), cfg("OMNIVOICE_BATCH")], check=True,
                       env=dict(os.environ, PYTORCH_ENABLE_MPS_FALLBACK="1"))
        for i, t in enumerate(texts):
            x, sr = sf.read(f"{tmp}/{i}.wav")
            learn_rate(lang, eng, units(t, lang), voiced(x, sr))
    else:
        import elevenlabs
        for i, t in enumerate(texts):
            elevenlabs.tts(f"{tmp}/{i}.mp3", t, voice_id=speaker_profile(spk).get("elevenlabs_voice_id"), lang=lang)
            al = load_json(f"{tmp}/{i}.mp3.align.json")
            secs = al["character_end_times_seconds"][-1] - al["character_start_times_seconds"][0]
            learn_rate(lang, eng, units(t, lang), secs * 0.92)   # minus the short gaps between words
from langs import rate  # noqa: E402
print(f"{name(lang)} with {eng}: {rate(lang, eng):.2f} units per second")
