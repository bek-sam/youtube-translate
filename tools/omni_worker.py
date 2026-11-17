"""Runs inside envs/omni: read a list of pieces with OmniVoice (k2-fsa, Apache-2.0, 600+ languages), cloning
each speaker from a short reference clip, each piece at an exact length when `duration` is given.
usage: omni_worker.py <jobs.json> <num_step> [float16|float32] [batch]
jobs.json: [{"text", "language", "ref_audio", "ref_text", "duration" (s or null), "out" (wav path)}, ...]"""
import json
import os
import sys
import time

import numpy as np
import soundfile as sf
import torch
from omnivoice import OmniVoice
from omnivoice.models.omnivoice import OmniVoiceGenerationConfig

jobs = [j for j in json.load(open(sys.argv[1])) if not os.path.exists(j["out"])]
steps = int(sys.argv[2]) if len(sys.argv) > 2 else 32
dtype = getattr(torch, sys.argv[3]) if len(sys.argv) > 3 and sys.argv[3] else torch.float16
# batch > 1 is broken on Apple GPUs (OmniVoice, Nov 2026): the shorter piece of a batch comes out as noise
B = int(sys.argv[4]) if len(sys.argv) > 4 and sys.argv[4] else 1
if not jobs:
    print("nothing to read")
    sys.exit(0)
dev = "mps" if torch.backends.mps.is_available() else ("cuda:0" if torch.cuda.is_available() else "cpu")
t0 = time.time()
if dev == "cpu":
    dtype = torch.float32
model = OmniVoice.from_pretrained("k2-fsa/OmniVoice", device_map=dev, dtype=dtype)
print(f"OmniVoice loaded on {dev} in {time.time() - t0:.0f} s", flush=True)
gc = OmniVoiceGenerationConfig(num_step=steps)
prompts = {}


def is_noise(a):
    """A failed generation is quiet, even noise (RMS ~0.026, peak ~0.15) instead of speech (RMS ~0.15-0.25)."""
    a = np.asarray(a, dtype=np.float32)
    return float(np.sqrt(np.mean(a ** 2))) < 0.05 and float(np.abs(a).max()) < 0.3


by_ref = {}
for j in jobs:
    by_ref.setdefault((j["ref_audio"], j.get("ref_text") or ""), []).append(j)
done = 0
for (ref, rtext), js in by_ref.items():
    if ref not in prompts:
        prompts[ref] = model.create_voice_clone_prompt(ref, ref_text=rtext or None)
    for i in range(0, len(js), B):
        b = js[i:i + B]
        durs = [j.get("duration") for j in b]
        audio = model.generate(text=[j["text"] for j in b], language=[j["language"] for j in b],
                               voice_clone_prompt=[prompts[ref]] * len(b),
                               duration=durs if any(d is not None for d in durs) else None,
                               generation_config=gc)
        for j, a in zip(b, audio):
            if is_noise(a):   # failed generation: read this piece again, alone
                print(f"noise instead of speech: reading again {os.path.basename(j['out'])}", flush=True)
                a = model.generate(text=[j["text"]], language=[j["language"]], voice_clone_prompt=[prompts[ref]],
                                   duration=[j["duration"]] if j.get("duration") else None, generation_config=gc)[0]
                if is_noise(a):
                    print(f"still noise: {os.path.basename(j['out'])} (the quality check will flag it)", flush=True)
            os.makedirs(os.path.dirname(j["out"]), exist_ok=True)
            sf.write(j["out"], a, 24000)
        done += len(b)
        print(f"read {done}/{len(jobs)} pieces ({time.time() - t0:.0f} s)", flush=True)
