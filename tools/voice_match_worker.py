"""Runs inside envs/eval: for each speaker reference clip, guess gender and age (audEERING
wav2vec2-large-robust-24-ft-age-gender, CC-BY-NC-SA) and measure how close each candidate base voice
(its preview clip) sounds (ECAPA-TDNN speaker embeddings).
usage: voice_match_worker.py <jobs.json>   jobs: {"refs": {speaker: wav}, "voices": [{"id", "preview"}], "out": json}"""
import json
import os
import sys

import numpy as np
import soundfile as sf
import torch
import torch.nn as nn

J = json.load(open(sys.argv[1]))
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def wav16(p):
    import librosa
    x, _ = librosa.load(p, sr=16000, mono=True)
    return x.astype(np.float32)


out = {lab: {} for lab in J["refs"]}

# gender and age
if J.get("age_gender", True):
    from transformers import Wav2Vec2Model, Wav2Vec2PreTrainedModel, Wav2Vec2Processor

    class Head(nn.Module):
        def __init__(self, c, n):
            super().__init__()
            self.dense = nn.Linear(c.hidden_size, c.hidden_size)
            self.dropout = nn.Dropout(c.final_dropout)
            self.out_proj = nn.Linear(c.hidden_size, n)

        def forward(self, x):
            return self.out_proj(self.dropout(torch.tanh(self.dense(self.dropout(x)))))

    class AgeGender(Wav2Vec2PreTrainedModel):
        def __init__(self, c):
            super().__init__(c)
            self.wav2vec2 = Wav2Vec2Model(c)
            self.age = Head(c, 1)
            self.gender = Head(c, 3)
            self.init_weights()

        def forward(self, v):
            h = self.wav2vec2(v)[0].mean(1)
            return self.age(h), torch.softmax(self.gender(h), dim=1)

    name = "audeering/wav2vec2-large-robust-24-ft-age-gender"
    proc = Wav2Vec2Processor.from_pretrained(name)
    m = AgeGender.from_pretrained(name).eval()
    for lab, p in J["refs"].items():
        x = wav16(p)[:16000 * 20]
        v = proc(x, sampling_rate=16000)["input_values"][0]
        with torch.no_grad():
            age, g = m(torch.from_numpy(np.asarray(v))[None])
        g = g[0].tolist()
        out[lab].update(age=round(float(age[0, 0]) * 100), female=round(g[0], 2), male=round(g[1], 2),
                        child=round(g[2], 2))
    del m

# how close each candidate voice sounds
from speechbrain.inference.speaker import EncoderClassifier  # noqa: E402

ecapa = EncoderClassifier.from_hparams(source="speechbrain/spkrec-ecapa-voxceleb",
                                       savedir=os.path.join(ROOT, "models", "ecapa"), run_opts={"device": "cpu"})


def emb(p):
    with torch.no_grad():
        e = ecapa.encode_batch(torch.from_numpy(wav16(p))[None]).squeeze().numpy()
    return e / (np.linalg.norm(e) + 1e-9)


def pitch(p):
    """Median speaking pitch in semitones above 100 Hz (Parselmouth)."""
    import parselmouth
    s = parselmouth.Sound(wav16(p), sampling_frequency=16000)
    f0 = s.to_pitch(time_step=0.01, pitch_floor=60, pitch_ceiling=500).selected_array["frequency"]
    f0 = f0[f0 > 0]
    return round(float(12 * np.log2(np.median(f0) / 100)), 1) if len(f0) > 20 else None


V = {v["id"]: emb(v["preview"]) for v in J["voices"] if os.path.exists(v["preview"])}
out["_voice_pitch"] = {v["id"]: pitch(v["preview"]) for v in J["voices"] if os.path.exists(v["preview"])}
for lab, p in J["refs"].items():
    e = emb(p)
    out[lab]["sims"] = {vid: round(float(e @ ve), 3) for vid, ve in V.items()}
    out[lab]["pitch"] = pitch(p)
json.dump(out, open(J["out"], "w"), indent=1)
print(f"matched {len(J['refs'])} speakers against {len(V)} voices")
