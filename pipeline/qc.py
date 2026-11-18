"""Step 6b: check every voiced line, without a person listening.
- Back-transcription: speech recognition on the converted take (Whisper large-v3-turbo, or Meta MMS for
  languages Whisper lacks, e.g. Kyrgyz) compared with the text -> character error rate (CER). A high CER
  means garbled or wrong words.
- Length: the take's spoken time vs the original's spoken time.
Writes lang/<code>/dub/qc.json and quality.md. With --fix, runs the closed loop: lines that are too long or
too short go back to Claude for a shorter/longer version, garbled lines are read again, up to FIT_ROUNDS.
usage: qc.py <video_dir> [--fix]       (language: TGT_LANG)"""
import os
import re
import subprocess
import sys
import unicodedata

import numpy as np
import soundfile as sf

from common import ROOT, cfg, ffmpeg, groups, ldir, load_json, save_json
from langs import info, name

I = os.path.abspath(sys.argv[1])
lang = cfg("TGT_LANG")
LD = ldir(I, lang)
O = f"{LD}/dub"
MAX_CER = float(cfg("QC_MAX_CER"))
LONG, SHORT = 1.15, 0.80


def norm(t):
    t = unicodedata.normalize("NFC", t.lower()).replace("|", " ")
    t = "".join(c if c.isalnum() or c.isspace() else " " for c in t)
    return re.sub(r"\s+", " ", t).strip()


# Cyrillic -> Latin, so that a recogniser that mixes the two alphabets (Meta MMS writes "жыl" for "жыл")
# is not counted as wrong words
_CYR = dict(zip("абвгдеёжзийклмнопрстуфхцчшщъыьэюяңөүқғһұәіџј",
                "abvgdeejziiklmnoprstufhccwwqyqeuanoukghuaijj"))   # one letter each: a CER stays a CER


def latin(t):
    return "".join(_CYR.get(c, c) for c in t)


def cer(ref, hyp):
    r, h = latin(norm(ref)).replace(" ", ""), latin(norm(hyp)).replace(" ", "")
    if not r:
        return 0.0
    prev = list(range(len(h) + 1))
    for i, a in enumerate(r, 1):
        cur = [i] + [0] * len(h)
        for j, b in enumerate(h, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (a != b))
        prev = cur
    return prev[-1] / len(r)


class ASR:
    def __init__(self):
        import torch
        self.dev = "mps" if torch.backends.mps.is_available() else "cpu"
        self.kind = "whisper" if info(lang)["whisper"] else "mms"
        if self.kind == "whisper":
            from transformers import pipeline
            # float32: Whisper in float16 on Apple GPUs returns nothing ('!')
            self.p = pipeline("automatic-speech-recognition", model=cfg("WHISPER_MODEL"), device=self.dev,
                              torch_dtype=torch.float32)
        else:
            from transformers import AutoProcessor, Wav2Vec2ForCTC
            m = cfg("MMS_MODEL")
            self.proc = AutoProcessor.from_pretrained(m)
            self.model = Wav2Vec2ForCTC.from_pretrained(m)
            iso3 = self.mms_code(info(lang))
            self.proc.tokenizer.set_target_lang(iso3)
            self.model.load_adapter(iso3)
            self.model.to(self.dev)
        print(f"speech recognition for {name(lang)}: {self.kind} on {self.dev}", flush=True)

    def mms_code(self, li):
        """MMS adapter name: the ISO 639-3 code, or code-script_<script> (tuk-script_latin, uzb-script_cyrillic)."""
        keys = list(self.proc.tokenizer.vocab.keys())
        if li["iso3"] in keys:
            return li["iso3"]
        want = {"latn": "latin", "cyrl": "cyrillic", "letters": "arabic"}.get(li["script"], "")
        opts = [k for k in keys if k.startswith(li["iso3"] + "-")]
        best = [k for k in opts if k.endswith("script_" + want)] or opts
        if not best:
            raise SystemExit(f"Meta MMS has no {li['name']} ({li['iso3']}): set QC_MAX_CER=1 to skip this check")
        return best[0]

    def __call__(self, x16):
        import torch
        if self.kind == "whisper":
            return self.p(x16.astype(np.float32), generate_kwargs={"language": lang, "task": "transcribe"})["text"]
        inp = self.proc(x16.astype(np.float32), sampling_rate=16000, return_tensors="pt").to(self.dev)
        with torch.no_grad():
            ids = self.model(**inp).logits.argmax(-1)[0]
        return self.proc.decode(ids)


def load16(p):
    t = p + ".16k.wav"
    ffmpeg("-i", p, "-ac", "1", "-ar", "16000", t)
    x, _ = sf.read(t)
    os.remove(t)
    return x


def spoken(x, sr=16000, db=-38):
    hop = int(sr * 0.01)
    e = np.array([np.sqrt(np.mean(x[i:i + hop] ** 2) + 1e-12) for i in range(0, max(1, len(x) - hop), hop)])
    return float((20 * np.log10(e / (e.max() + 1e-12) + 1e-9) > db).sum() * 0.01)


def check_all(ids=None):
    segs = {str(s["id"]): s for s in load_json(f"{I}/segments.json")}
    tr = load_json(f"{LD}/translation.json")
    qc = load_json(f"{O}/qc.json") if os.path.exists(f"{O}/qc.json") else {}
    asr = None
    for k in tr:
        if ids is not None and k not in ids:
            continue
        w = f"{O}/conv/{k}.wav"
        if not os.path.exists(w):
            continue
        asr = asr or ASR()
        x = load16(w)
        heard = asr(x)
        s = segs[k]
        g0, g1 = groups(s)
        his = sum(b - a for a, b in zip(g0, g1))
        ratio = spoken(x) / max(0.3, his)
        ref = tr[k]
        if cfg("CONTENT") == "vaaz":   # Arabic quotations in «» are not in the target language: not checked
            ref = re.sub(r"«[^»]*»", " ", ref)
            heard_cmp = re.sub(r"«[^»]*»", " ", heard)
        else:
            heard_cmp = heard
        c = cer(ref, heard_cmp)
        flags = []
        # one wrong letter in "Ооба" is already 25%: very short lines get a looser limit
        n = len(norm(ref).replace(" ", ""))
        limit = MAX_CER if n >= 12 else min(0.6, MAX_CER * 2)
        if c > limit:
            flags.append(f"words may be garbled (CER {c:.2f})")
        if ratio > LONG:
            flags.append(f"too long (x{ratio:.2f})")
        elif ratio < SHORT:
            flags.append(f"too short (x{ratio:.2f})")
        rereads = qc.get(k, {}).get("rereads", 0) if qc.get(k, {}).get("text") == tr[k] else 0
        qc[k] = {"cer": round(c, 3), "ratio": round(ratio, 2), "heard": heard.strip(), "flags": flags,
                 "text": tr[k], "rereads": rereads}
        print(f"line {k}: CER {c:.2f}, length x{ratio:.2f} {'⚠ ' + '; '.join(flags) if flags else 'ok'}", flush=True)
    save_json(qc, f"{O}/qc.json")
    return qc


def report(qc):
    tm = load_json(f"{O}/timing.json") if os.path.exists(f"{O}/timing.json") else {}
    cers = [v["cer"] for v in qc.values()]
    bad = {k: v for k, v in qc.items() if v["flags"]}
    L = [f"# Quality report: {name(lang)}", ""]
    if tm:
        L += [f"- Timing: {tm['start_within_0.3']} of {tm['phrases']} phrases start within 0.3 s of the original "
              f"(latest {tm['latest_start']:+.1f} s); {tm['end_within_0.5']} of {tm['lines']} lines end within 0.5 s.",
              f"- Length: the dub track is {tm['length_s']} s, exactly the video's length"
              + (f" (the voice ran {tm['overrun_s']} s past the end and was faded)" if tm.get("overrun_s") else "") + "."]
    if cers:
        L += [f"- Back-transcription: median CER {np.median(cers):.2f}, worst {max(cers):.2f} "
              f"({sum(c <= MAX_CER for c in cers)} of {len(cers)} lines under {MAX_CER})."]
    L += [f"- Lines flagged: {len(bad)} of {len(qc)}.", ""]
    if bad:
        L += ["| line | CER | length | problem | heard |", "|---|---|---|---|---|"]
        for k, v in sorted(bad.items(), key=lambda kv: int(kv[0])):
            L.append(f"| {k} | {v['cer']:.2f} | x{v['ratio']:.2f} | {'; '.join(v['flags'])} | {v['heard'][:80]} |")
    open(f"{LD}/quality.md", "w", encoding="utf-8").write("\n".join(L) + "\n")
    print(f"quality report: {LD}/quality.md ({len(bad)} lines flagged)")


def rewrite(lines, qc):
    """Ask Claude for a shorter/longer version of lines whose voice does not fit."""
    from claude_call import ask
    from fitcheck import budget
    segs = {str(s["id"]): s for s in load_json(f"{I}/segments.json")}
    tr = load_json(f"{LD}/translation.json")
    req = []
    for k in lines:
        r = qc[k]["ratio"]
        want = "shorter" if r > 1 else "longer"
        pct = abs(round((1 - 1 / r) * 100)) if r > 1 else round((1 / r - 1) * 100)
        req.append(f"id {k}: src: {segs[k]['src']}\n   your line: {tr[k]}\n   when read it takes x{r:.2f} of the "
                   f"original's time: make it about {pct}% {want}, same meaning, same {len(budget(segs[k])[1])} "
                   f"pieces joined with ' | '.")
    r = ask(f"These {name(lang)} dubbing lines do not fit the time the speaker takes. Rewrite each one.\n\n"
            + "\n".join(req), f"You are an expert {name(lang)} translator and dubbing script writer.",
            {"type": "object", "required": ["lines"], "properties": {"lines": {"type": "array", "items": {
                "type": "object", "required": ["id", "text"],
                "properties": {"id": {"type": "integer"}, "text": {"type": "string"}}}}}}, effort="medium")
    changed = []
    for Ln in r["lines"]:
        k = str(Ln["id"])
        if k in lines and Ln["text"].strip() and Ln["text"].count("|") == tr[k].count("|"):
            tr[k] = Ln["text"].strip()
            changed.append(k)
    save_json(tr, f"{LD}/translation.json")
    return changed


def resynth(ids, force=True):
    if not ids:
        return
    cmd = [sys.executable, os.path.join(ROOT, "pipeline", "synth.py"), I, "--only", ",".join(ids)]
    subprocess.run(cmd + (["--force"] if force else []), check=True)


def timing_culprits(late_s=0.3):
    """After assemble: phrases that start late because the piece before them ran long. The line holding that
    piece is the one to shorten: {line: how many seconds it should lose}."""
    place = load_json(f"{O}/placements.json")
    seq = [(k, i, o, d) for k, v in place.items() for i, (o, d) in enumerate(zip(v["orig"], v["dub"]))]
    need = {}
    for n, (k, i, o, d) in enumerate(seq):
        late = d[0] - o[0]
        if late > late_s and n > 0:
            prev = seq[n - 1][0]
            need[prev] = max(need.get(prev, 0), late + 0.1)
    return need


def timing_fix():
    """One round: shorten the lines that push later phrases off time, read them again, check them."""
    need = timing_culprits()
    if not need:
        print("timing: every phrase starts on time, nothing to shorten")
        return []
    place = load_json(f"{O}/placements.json")
    fake = {}
    for k, sec in need.items():
        dur = sum(b - a for a, b in place[k]["dub"])
        fake[k] = {"ratio": dur / max(0.3, dur - sec)}
    print(f"timing: lines {', '.join(need)} push the next phrases late: asking for shorter versions", flush=True)
    changed = rewrite(list(need), fake)
    resynth(changed, force=False)
    check_all(set(changed))
    if changed:
        open(f"{O}/.reassemble", "w").write(",".join(changed))
    return changed


if __name__ == "__main__":
    if "--timing" in sys.argv:   # after assemble
        timing_fix()
        sys.exit(0)
    if "--report" in sys.argv:   # after assemble: add the timing numbers
        report(load_json(f"{O}/qc.json") if os.path.exists(f"{O}/qc.json") else {})
        sys.exit(0)
    only = set(sys.argv[sys.argv.index("--only") + 1].split(",")) if "--only" in sys.argv else None
    qc = check_all(only)
    if "--fix" in sys.argv:
        # re-reads are remembered in qc.json: running again never re-reads a line that was already given its chance
        tried = {k: v.get("rereads", 0) for k, v in qc.items()}
        for rnd in range(int(cfg("FIT_ROUNDS"))):
            fit = [k for k, v in qc.items() if any(f.startswith(("too long", "too short")) for f in v["flags"])]
            garbled = [k for k, v in qc.items() if any(f.startswith("words") for f in v["flags"])
                       and k not in fit and tried.get(k, 0) < 1]
            if len(garbled) > max(2, len(qc) // 2):
                # most lines "garbled" means the speech recognition failed, not the voice: do not spend
                # credits reading everything again; flag them for a person instead
                print(f"{len(garbled)} of {len(qc)} lines look garbled: the check itself is probably wrong, "
                      f"so nothing is read again (listen to a few lines)", flush=True)
                garbled = []
            if not fit and not garbled:
                break
            print(f"closed loop round {rnd + 1}: {len(fit)} lines to refit, {len(garbled)} to read again", flush=True)
            changed = rewrite(fit, qc) if fit else []
            resynth(changed, force=False)   # changed text: synth redoes them by itself
            resynth(garbled)
            for k in garbled:
                tried[k] = tried.get(k, 0) + 1
            qc = check_all(set(changed) | set(garbled))
            for k in garbled:
                qc[k]["rereads"] = tried[k]
            save_json(qc, f"{O}/qc.json")
    report(qc)
