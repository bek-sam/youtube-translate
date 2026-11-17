"""Runs inside envs/eval: score how well each dubbed line matches the original line it replaces.
usage: match_worker.py <jobs.json>
jobs.json: {"pairs": [{"id", "speaker", "orig", "dub", "src", "tgt"}], "refs": {speaker: wav},
            "metrics": [...], "out": json path}. All wavs 16 kHz mono.
Each metric loads its model, scores every pair, and frees it (16 GB Macs). A metric that fails is reported,
the others still run.
  speaker   ECAPA-TDNN (SpeechBrain) + WavLM-base-plus-sv: dub vs the speaker's own reference and vs the others
  emotion   emotion2vec+ large: emotion embedding similarity + top emotion of each side
  avd       audEERING wav2vec2 (MSP-Podcast): arousal / valence / dominance of each side (CC-BY-NC-SA)
  autopcp   Meta AutoPCP-multilingual-v2: cross-lingual prosody/expressivity similarity, ~1 (different) .. ~4 (same)
            (CC-BY-NC; re-implemented from stopes/eval/auto_pcp: xlsr-53 layer 9, mean pool, qe comparator)
  pitch     Parselmouth: pitch range, end-of-line rise/fall, energy-contour correlation
  utmos     UTMOSv2: predicted naturalness 1-5 of the dub (only used to catch broken audio)
  comet     COMET-Kiwi (wmt22-cometkiwi-da): translation quality from the source and the translation, 0-1"""
import gc
import json
import os
import sys
import time
import traceback

import numpy as np
import soundfile as sf
import torch

J = json.load(open(sys.argv[1]))
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
P = J["pairs"]
R = {p["id"]: {} for p in P}
ERR = {}
torch.set_num_threads(max(1, (os.cpu_count() or 4) - 2))


def wav(p):
    x, sr = sf.read(p, dtype="float32")
    return x if x.ndim == 1 else x.mean(1)


def cos(a, b):
    a, b = np.asarray(a, dtype=np.float64).ravel(), np.asarray(b, dtype=np.float64).ravel()
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))


def free():
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()


def m_speaker():
    from speechbrain.inference.speaker import EncoderClassifier
    from transformers import AutoFeatureExtractor, WavLMForXVector
    ecapa = EncoderClassifier.from_hparams(source="speechbrain/spkrec-ecapa-voxceleb",
                                           savedir=os.path.join(ROOT, "models", "ecapa"), run_opts={"device": "cpu"})
    fe = AutoFeatureExtractor.from_pretrained("microsoft/wavlm-base-plus-sv")
    wl = WavLMForXVector.from_pretrained("microsoft/wavlm-base-plus-sv").eval()

    def embs(p):
        x = wav(p)
        with torch.no_grad():
            e1 = ecapa.encode_batch(torch.from_numpy(x)[None]).squeeze().numpy()
            e2 = wl(**fe(x, sampling_rate=16000, return_tensors="pt")).embeddings.squeeze().numpy()
        return e1, e2

    ref = {s: embs(p) for s, p in J["refs"].items()}
    for p in P:
        o, d = embs(p["orig"]), embs(p["dub"])
        own = ref.get(p["speaker"])
        others = {s: e for s, e in ref.items() if s != p["speaker"]}
        r = R[p["id"]]
        for i, name in enumerate(("ecapa", "wavlm")):
            if own:
                r[f"spk_{name}_own"] = round(cos(d[i], own[i]), 3)        # dub vs this speaker's own voice
                r[f"spk_{name}_orig_own"] = round(cos(o[i], own[i]), 3)   # his original line vs his voice (ceiling)
            r[f"spk_{name}_line"] = round(cos(d[i], o[i]), 3)             # dub vs the line it replaces
            if others:
                r[f"spk_{name}_other"] = round(max(cos(d[i], e[i]) for e in others.values()), 3)


def m_emotion():
    from funasr import AutoModel
    m = AutoModel(model="emotion2vec/emotion2vec_plus_large", hub="hf", disable_update=True, device="cpu")

    def run(p):
        g = m.generate(p, granularity="utterance", extract_embedding=True)[0]
        known = [i for i, l in enumerate(g["labels"]) if "unk" not in l and "other" not in l]   # skip <unk>/other
        i = max(known, key=lambda j: g["scores"][j])
        return g["feats"], g["labels"][i].split("/")[-1], float(g["scores"][i])

    for p in P:
        (fo, lo, so), (fd, ld, sd) = run(p["orig"]), run(p["dub"])
        R[p["id"]].update(emo_sim=round(cos(fo, fd), 3), emo_orig=lo, emo_orig_p=round(so, 2),
                          emo_dub=ld, emo_dub_p=round(sd, 2))


def m_avd():
    import torch.nn as nn
    from transformers import Wav2Vec2Model, Wav2Vec2PreTrainedModel, Wav2Vec2Processor

    class Head(nn.Module):
        def __init__(self, c):
            super().__init__()
            self.dense = nn.Linear(c.hidden_size, c.hidden_size)
            self.dropout = nn.Dropout(c.final_dropout)
            self.out_proj = nn.Linear(c.hidden_size, c.num_labels)

        def forward(self, x):
            return self.out_proj(self.dropout(torch.tanh(self.dense(self.dropout(x)))))

    class EmotionModel(Wav2Vec2PreTrainedModel):
        def __init__(self, c):
            super().__init__(c)
            self.wav2vec2 = Wav2Vec2Model(c)
            self.classifier = Head(c)
            self.init_weights()

        def forward(self, v):
            return self.classifier(self.wav2vec2(v)[0].mean(1))

    name = "audeering/wav2vec2-large-robust-12-ft-emotion-msp-dim"
    proc = Wav2Vec2Processor.from_pretrained(name)
    m = EmotionModel.from_pretrained(name).eval()

    def run(p):
        v = proc(wav(p), sampling_rate=16000)["input_values"][0]
        with torch.no_grad():
            a, d, v_ = m(torch.from_numpy(np.asarray(v))[None])[0].tolist()
        return a, v_, d

    for p in P:
        o, d = run(p["orig"]), run(p["dub"])
        R[p["id"]].update({f"{k}_orig": round(x, 3) for k, x in zip(("arousal", "valence", "dominance"), o)})
        R[p["id"]].update({f"{k}_dub": round(x, 3) for k, x in zip(("arousal", "valence", "dominance"), d)})


def m_autopcp():
    import torch.nn as nn
    import torch.nn.functional as F
    from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2Model
    d = os.path.join(ROOT, "models", "autopcp")
    c = torch.load(f"{d}/model.config", weights_only=False)   # official Meta file (dl.fbaipublicfiles.com)
    # same layout (and state_dict indices 1, 4, 7, 10) as stopes' Comparator.mlp: Dropout, then Linear, Tanh, Dropout
    mlp = nn.Sequential(nn.Dropout(c["dropout"]))
    n = 4 * c["idim"]
    for h in c["nhid"]:
        mlp.append(nn.Linear(n, h)); mlp.append(nn.Tanh()); mlp.append(nn.Dropout(c["dropout"]))
        n = h
    mlp.append(nn.Linear(n, c["odim"]))
    sd = torch.load(f"{d}/model.pt", map_location="cpu", weights_only=True)
    mlp.load_state_dict({k.replace("mlp.", ""): v for k, v in sd.items()})
    mlp.eval()
    fex = Wav2Vec2FeatureExtractor.from_pretrained("facebook/wav2vec2-large-xlsr-53")
    enc = Wav2Vec2Model.from_pretrained("facebook/wav2vec2-large-xlsr-53").eval()

    def emb(p):
        y = fex(wav(p), sampling_rate=16000, return_tensors="pt")
        with torch.no_grad():
            h = enc(y["input_values"], output_hidden_states=True).hidden_states[9]
        return F.normalize(h.mean(1))

    def score(a, b):
        with torch.no_grad():
            return float(mlp(torch.cat([a, b, a * b, (b - a).abs()], -1))[0, 0])

    for p in P:
        o, dd = emb(p["orig"]), emb(p["dub"])
        R[p["id"]]["autopcp"] = round((score(o, dd) + score(dd, o)) / 2, 2)


def m_pitch():
    import parselmouth

    def feats(p):
        s = parselmouth.Sound(p)
        f0 = s.to_pitch(time_step=0.01, pitch_floor=60, pitch_ceiling=500).selected_array["frequency"]
        t = np.arange(len(f0)) * 0.01
        v = f0 > 0
        out = {}
        if v.sum() >= 10:
            st = 12 * np.log2(f0[v] / np.median(f0[v]))
            out["range"] = float(np.percentile(st, 90) - np.percentile(st, 10))
            tv = t[v]
            tail = tv >= tv[-1] - 0.6
            out["end_slope"] = float(np.polyfit(tv[tail], st[tail], 1)[0]) if tail.sum() >= 5 else 0.0
        it = s.to_intensity(time_step=0.01).values[0]
        out["energy"] = np.interp(np.linspace(0, len(it) - 1, 50), np.arange(len(it)), it)
        return out

    for p in P:
        o, d = feats(p["orig"]), feats(p["dub"])
        r = R[p["id"]]
        if "range" in o and "range" in d:
            r.update(pitch_range_orig=round(o["range"], 1), pitch_range_dub=round(d["range"], 1),
                     end_slope_orig=round(o["end_slope"], 1), end_slope_dub=round(d["end_slope"], 1))
        r["energy_corr"] = round(float(np.corrcoef(o["energy"], d["energy"])[0, 1]), 2)


def m_utmos():
    import urllib.request
    import utmosv2
    from utmosv2.utils._constants import _UTMOSV2_CHACHE
    w = _UTMOSV2_CHACHE / "models" / "fusion_stage3" / "fold0_s42_best_model.pth"
    if not w.exists():   # UTMOSv2 downloads with wget, which a Mac does not have
        w.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve("https://huggingface.co/sarulab-speech/UTMOSv2/resolve/main/"
                                   "fold0_s42_best_model.pth", str(w))
    m = utmosv2.create_model(pretrained=True, device="cpu")
    for p in P:
        for side, key in (("dub", "utmos"), ("orig", "utmos_orig")):
            R[p["id"]][key] = round(float(m.predict(input_path=p[side], device="cpu", verbose=False)), 2)


def m_comet():
    from comet import download_model, load_from_checkpoint
    m = load_from_checkpoint(download_model("Unbabel/wmt22-cometkiwi-da"))
    data = [{"src": p["src"], "mt": p["tgt"]} for p in P]
    out = m.predict(data, batch_size=8, gpus=0, num_workers=1, progress_bar=False)   # 0 workers crashes on a Mac
    for p, s in zip(P, out.scores):
        R[p["id"]]["comet"] = round(float(s), 3)


for name in J["metrics"]:
    t0 = time.time()
    try:
        globals()[f"m_{name}"]()
        print(f"{name}: done ({time.time() - t0:.0f} s)", flush=True)
    except Exception as e:  # noqa: BLE001
        ERR[name] = f"{type(e).__name__}: {e}"
        print(f"{name}: FAILED {ERR[name]}\n{traceback.format_exc()[-1500:]}", flush=True)
    free()
json.dump({"lines": R, "errors": ERR}, open(J["out"], "w"), ensure_ascii=False, indent=1)
