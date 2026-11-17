"""Runs inside envs/omni: read a list of pieces with OmniVoice (k2-fsa, Apache-2.0, 600+ languages), cloning
each speaker from a short reference clip, each piece at an exact length when `duration` is given.
usage: omni_worker.py <jobs.json> <num_step>
jobs.json: [{"text", "language", "ref_audio", "ref_text", "duration" (s or null), "out" (wav path)}, ...]"""
import json
import os
import sys
import time

import soundfile as sf
import torch
from omnivoice import OmniVoice
from omnivoice.models.omnivoice import OmniVoiceGenerationConfig

jobs = [j for j in json.load(open(sys.argv[1])) if not os.path.exists(j["out"])]
steps = int(sys.argv[2]) if len(sys.argv) > 2 else 32
if not jobs:
    print("nothing to read")
    sys.exit(0)
dev = "mps" if torch.backends.mps.is_available() else ("cuda:0" if torch.cuda.is_available() else "cpu")
t0 = time.time()
model = OmniVoice.from_pretrained("k2-fsa/OmniVoice", device_map=dev, dtype=torch.float32)
print(f"OmniVoice loaded on {dev} in {time.time() - t0:.0f} s", flush=True)
gc = OmniVoiceGenerationConfig(num_step=steps)
prompts = {}
B = 4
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
            os.makedirs(os.path.dirname(j["out"]), exist_ok=True)
            sf.write(j["out"], a, 24000)
        done += len(b)
        print(f"read {done}/{len(jobs)} pieces ({time.time() - t0:.0f} s)", flush=True)
