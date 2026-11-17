"""Runs inside envs/diar: who speaks when (pyannote speaker-diarization-community-1, exclusive mode: no
overlapping turns). Needs HF_TOKEN in the environment and the model's conditions accepted on Hugging Face.
usage: diar_worker.py <voice.wav> <out.json> [num_speakers]"""
import json
import sys

import soundfile as sf
import torch
from pyannote.audio import Pipeline
import os

wav, out = sys.argv[1], sys.argv[2]
n = int(sys.argv[3]) if len(sys.argv) > 3 and sys.argv[3] not in ("", "auto") else None
pipe = Pipeline.from_pretrained("pyannote/speaker-diarization-community-1", token=os.environ.get("HF_TOKEN"))
if torch.backends.mps.is_available():
    try:
        pipe.to(torch.device("mps"))
    except Exception as e:  # some ops are CPU-only on Mac
        print("MPS not used:", e)
x, sr = sf.read(wav, always_2d=True, dtype="float32")
wave = torch.from_numpy(x.mean(1)).unsqueeze(0)
res = pipe({"waveform": wave, "sample_rate": sr}, **({"num_speakers": n} if n else {}))
ann = getattr(res, "exclusive_speaker_diarization", None) or getattr(res, "speaker_diarization", res)
turns = [[round(t.start, 2), round(t.end, 2), str(lab)] for t, _, lab in ann.itertracks(yield_label=True)]
json.dump(turns, open(out, "w"))
print(len(turns), "turns,", len({t[2] for t in turns}), "speakers")
