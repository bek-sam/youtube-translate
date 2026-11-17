"""Step 7b: how well does each dubbed line match the line it replaces? Voice, emotion, prosody, timing, meaning.
Scores every line of lang/<code>/ (after assemble) and writes match.json + match.md with a per-speaker summary
and the lines that look off. Only reports: nothing is read again. Runs locally (envs/eval), no voice credits;
the meaning judge is one Claude call. usage: match.py <video_dir> [--metrics speaker,emotion,...] [--no-judge]
Settings: MATCH_METRICS (default all), MATCH_NONCOMMERCIAL=off drops the CC-BY-NC models (avd, autopcp, comet)."""
import json
import os
import re
import subprocess
import sys

import numpy as np
import soundfile as sf

from common import ROOT, cfg, ffmpeg, ldir, load_json, save_json, speakers, stems
from langs import name

I = os.path.abspath(sys.argv[1])
lang = cfg("TGT_LANG")
LD = ldir(I, lang)
O = f"{LD}/dub"
ALL = ["speaker", "emotion", "avd", "autopcp", "pitch", "utmos", "comet"]
NONCOMMERCIAL = {"avd", "autopcp", "comet"}

# flag levels: first guesses from the papers, to be tuned by listening (see README, "Match report")
LIMITS = {
    "start": 0.3,          # s: first phrase starts this much off
    "end": 0.5,            # s: line ends this much off
    "overlap": 0.6,        # share of speech time that overlaps the original's
    "spk_margin": 0.0,     # dub must be closer to its own speaker than to any other (ECAPA)
    "spk_drop": 0.35,      # ECAPA: dub vs own voice this far below his own line vs his voice
    "emo_p": 0.6,          # emotion2vec: both sides at least this sure of their (different) emotion
    "emo_shift": 0.15,     # ... and arousal or valence moved at least this much (0-1 scale)
    "arousal": 0.25,       # audEERING arousal difference (0-1 scale)
    "autopcp": 2.0,        # AutoPCP below this: prosody/expressivity not kept (~1 different .. ~4 same)
    "end_slope": 4.0,      # st/s: a question rising at the end that comes out falling (or the reverse)
    "utmos_drop": 1.0,     # dub's predicted naturalness this far below the original line's: probably broken
    "judge": 3,            # Claude: meaning / tone 1-5
}


def cut16(src, a, b, out):
    ffmpeg("-ss", f"{max(0, a):.3f}", "-to", f"{b:.3f}", "-i", src, "-ac", "1", "-ar", "16000", out)
    return out


def union(iv):
    return sum(b - a for a, b in iv)


def overlap(a_iv, b_iv):
    inter = sum(max(0, min(b1, b2) - max(a1, a2)) for a1, b1 in a_iv for a2, b2 in b_iv)
    return inter / max(1e-6, union(a_iv) + union(b_iv) - inter)


def judge(lines):
    from claude_call import ask
    req = "\n".join(f"id {k}: [{v['speaker']}] source: {v['src']}\n   dub: {v['tgt']}" for k, v in lines.items())
    r = ask(f"Each line is spoken in a video and was dubbed into {name(lang)}. For each id rate 1-5:\n"
            f"- meaning: does the dub say what the source says (5 = same meaning, 1 = wrong)?\n"
            f"- tone: same register and feeling (question stays a question, joke stays light, formal stays formal)?\n"
            f"Give a short note in English only when a score is below 4.\n\n{req}",
            f"You are a strict bilingual reviewer of {name(lang)} dubbing scripts.",
            {"type": "object", "required": ["lines"], "properties": {"lines": {"type": "array", "items": {
                "type": "object", "required": ["id", "meaning", "tone"],
                "properties": {"id": {"type": "integer"}, "meaning": {"type": "integer"}, "tone": {"type": "integer"},
                               "note": {"type": "string"}}}}}}, effort="medium")
    return {str(x["id"]): x for x in r["lines"]}


def flags_for(r):
    f = []
    L = LIMITS
    if abs(r.get("start_off", 0)) > L["start"]:
        f.append(f"starts {r['start_off']:+.1f} s off")
    if abs(r.get("end_off", 0)) > L["end"]:
        f.append(f"ends {r['end_off']:+.1f} s off")
    if r.get("overlap", 1) < L["overlap"]:
        f.append(f"speech overlaps the original only {r['overlap']:.0%}")
    if "spk_ecapa_other" in r and r.get("spk_ecapa_own", 1) - r["spk_ecapa_other"] < L["spk_margin"]:
        f.append("voice closer to another speaker")
    if "spk_ecapa_orig_own" in r and r["spk_ecapa_orig_own"] - r.get("spk_ecapa_own", 1) > L["spk_drop"]:
        f.append(f"voice drifts from his (ECAPA {r['spk_ecapa_own']:.2f} vs {r['spk_ecapa_orig_own']:.2f})")
    # emotion2vec similarity hardly separates matching from mismatched lines across languages (0.89 vs 0.87 in
    # tests), so only a clear change of the emotion label is flagged
    # ... and only when the arousal/valence model agrees that the feeling moved (labels alone are noisy)
    shift = max(abs(r.get("arousal_dub", 0) - r.get("arousal_orig", 0)),
                abs(r.get("valence_dub", 0) - r.get("valence_orig", 0)))
    if r.get("emo_orig") and r.get("emo_orig") != r.get("emo_dub") and r.get("emo_orig_p", 0) >= L["emo_p"] \
            and r.get("emo_dub_p", 0) >= L["emo_p"] and shift >= L["emo_shift"]:
        f.append(f"emotion changes: {r['emo_orig']} → {r['emo_dub']}")
    if "arousal_orig" in r and abs(r["arousal_dub"] - r["arousal_orig"]) > L["arousal"]:
        d = r["arousal_dub"] - r["arousal_orig"]
        f.append(f"{'more excited' if d > 0 else 'flatter'} than the original (arousal {d:+.2f})")
    if r.get("autopcp", 9) < L["autopcp"]:
        f.append(f"delivery/prosody not kept (AutoPCP {r['autopcp']:.1f})")
    so, sd = r.get("end_slope_orig"), r.get("end_slope_dub")
    # only questions: the pitch at the end of a statement moves too freely between languages to compare
    if so is not None and sd is not None and r["src"].rstrip().endswith("?") and so > L["end_slope"] \
            and sd < -L["end_slope"]:
        f.append(f"question rises at the end in the original but falls in the dub ({so:+.0f} vs {sd:+.0f} st/s)")
    # naturalness relative to the original line (old or noisy recordings score low on both sides)
    if "utmos" in r and r["utmos"] < r.get("utmos_orig", 5) - L["utmos_drop"]:
        f.append(f"may sound broken (UTMOS {r['utmos']:.1f} vs original {r.get('utmos_orig', 0):.1f})")
    # COMET-Kiwi is shown, not flagged: it under-scores low-resource languages (Turkmen 0.46 where the judge gave 4.6/5)
    for k in ("meaning", "tone"):
        if r.get(f"judge_{k}", 5) < L["judge"]:
            f.append(f"{k} {r[f'judge_{k}']}/5: {r.get('judge_note', '')}".strip())
    return f


def main():
    args = sys.argv[2:]
    metrics = (args[args.index("--metrics") + 1] if "--metrics" in args else cfg("MATCH_METRICS") or "all")
    metrics = ALL if metrics == "all" else [m for m in metrics.split(",") if m in ALL]
    if cfg("MATCH_NONCOMMERCIAL").lower() in ("off", "0", "no"):
        metrics = [m for m in metrics if m not in NONCOMMERCIAL]
    if not os.path.exists(f"{O}/placements.json"):
        sys.exit(f"no {O}/placements.json: run assemble.py first")
    py = os.path.join(ROOT, "envs", "eval", "bin", "python")
    segs = {str(s["id"]): s for s in load_json(f"{I}/segments.json")}
    tr = load_json(f"{LD}/translation.json")
    place = load_json(f"{O}/placements.json")
    C = f"{O}/match_clips"
    os.makedirs(C, exist_ok=True)
    vocals, voice = stems(I)[0], f"{O}/voice_only.wav"
    spk = speakers(I)
    refs = {}
    for lab, v in spk.items():
        if v.get("ref") and os.path.exists(v["ref"]):
            refs[lab] = f"{C}/ref_{lab}.wav"
            ffmpeg("-i", v["ref"], "-ac", "1", "-ar", "16000", refs[lab])
    # scores from an earlier run are kept, so re-running a few metrics (--metrics) does not lose the others
    old = load_json(f"{LD}/match.json")["lines"] if os.path.exists(f"{LD}/match.json") else {}
    R, pairs = {}, []
    for k, pl in place.items():
        s = segs[k]
        o_iv, d_iv = pl["orig"], pl["dub"]
        if not d_iv:
            continue
        tgt = re.sub(r"\s*\|\s*", " ", tr[k]).strip()
        prev = old.get(k, {}) if old.get(k, {}).get("tgt") == tgt else {}   # same text: its scores still hold
        r = R[k] = {**{a: b for a, b in prev.items() if a != "flags"},
                    "speaker": s.get("speaker") or next(iter(spk), "S1"), "src": s["src"], "tgt": tgt}
        r["start_off"] = round(d_iv[0][0] - o_iv[0][0], 2)
        r["end_off"] = round(d_iv[-1][1] - o_iv[-1][1], 2)
        r["phrase_off_max"] = round(max(abs(d[0] - o[0]) for o, d in zip(o_iv, d_iv)), 2)
        r["overlap"] = round(overlap(o_iv, d_iv), 2)
        r["dur_ratio"] = round(union(d_iv) / max(0.1, union(o_iv)), 2)
        o = cut16(vocals, o_iv[0][0] - 0.05, o_iv[-1][1] + 0.05, f"{C}/{k}_orig.wav")
        d = cut16(voice, d_iv[0][0] - 0.05, d_iv[-1][1] + 0.05, f"{C}/{k}_dub.wav")
        if len(sf.read(o)[0]) > 8000 and len(sf.read(d)[0]) > 8000:   # models need at least 0.5 s
            pairs.append({"id": k, "speaker": r["speaker"], "orig": o, "dub": d, "src": r["src"], "tgt": r["tgt"]})
    errors = {}
    if metrics and pairs and os.path.exists(py):
        jobs = f"{C}/jobs.json"
        json.dump({"pairs": pairs, "refs": refs, "metrics": metrics, "out": f"{C}/scores.json"},
                  open(jobs, "w"), ensure_ascii=False)
        print(f"scoring {len(pairs)} lines: {', '.join(metrics)} (local models, first run downloads ~5 GB)", flush=True)
        subprocess.run([py, os.path.join(ROOT, "tools", "match_worker.py"), jobs], check=True,
                       env=dict(os.environ, HF_TOKEN=cfg("HF_TOKEN"), PYTORCH_ENABLE_MPS_FALLBACK="1",
                                TOKENIZERS_PARALLELISM="false"))
        sc = load_json(f"{C}/scores.json")
        errors = sc["errors"]
        for k, v in sc["lines"].items():
            R[k].update(v)
    elif metrics and not os.path.exists(py):
        errors["models"] = "envs/eval missing: run setup.sh (only timing and the meaning judge were scored)"
    if "--no-judge" not in args:
        try:
            for k, v in judge(R).items():
                if k in R:
                    R[k].update(judge_meaning=v["meaning"], judge_tone=v["tone"], judge_note=v.get("note", ""))
        except Exception as e:  # noqa: BLE001
            errors["judge"] = str(e)[:200]
    for r in R.values():
        r["flags"] = flags_for(r)
    save_json({"lines": R, "errors": errors, "limits": LIMITS, "metrics": metrics}, f"{LD}/match.json")
    report(R, errors)


def avg(rs, key):
    v = [r[key] for r in rs if isinstance(r.get(key), (int, float))]
    return f"{np.mean(v):.2f}" if v else "–"


def report(R, errors):
    rows = [("Timing: start off (s, mean abs)", lambda rs: f"{np.mean([abs(r['start_off']) for r in rs]):.2f}"),
            ("Timing: speech overlap", lambda rs: avg(rs, "overlap")),
            ("Voice: ECAPA dub vs his voice", lambda rs: avg(rs, "spk_ecapa_own")),
            ("Voice: ECAPA his own line vs his voice (ceiling)", lambda rs: avg(rs, "spk_ecapa_orig_own")),
            ("Voice: ECAPA dub vs other speaker", lambda rs: avg(rs, "spk_ecapa_other")),
            ("Emotion: emotion2vec similarity", lambda rs: avg(rs, "emo_sim")),
            ("Emotion: same top emotion",
             lambda rs: f"{sum(r.get('emo_orig') == r.get('emo_dub') for r in rs if 'emo_orig' in r)}/"
                        f"{sum('emo_orig' in r for r in rs)}"),
            ("Energy: arousal original → dub",
             lambda rs: f"{avg(rs, 'arousal_orig')} → {avg(rs, 'arousal_dub')}"),
            ("Prosody: AutoPCP (1-4, higher = same)", lambda rs: avg(rs, "autopcp")),
            ("Prosody: energy-contour correlation", lambda rs: avg(rs, "energy_corr")),
            ("Naturalness: UTMOSv2 original → dub (broken-audio check)",
             lambda rs: f"{avg(rs, 'utmos_orig')} → {avg(rs, 'utmos')}"),
            ("Meaning: COMET-Kiwi (shown only; weak for low-resource languages)", lambda rs: avg(rs, "comet")),
            ("Meaning: Claude judge (1-5)", lambda rs: avg(rs, "judge_meaning")),
            ("Tone: Claude judge (1-5)", lambda rs: avg(rs, "judge_tone"))]
    labs = sorted({r["speaker"] for r in R.values()})
    allr = list(R.values())
    bad = {k: r for k, r in R.items() if r["flags"]}
    L = [f"# Match report: {name(lang)}", "",
         f"How well each dubbed line matches the line it replaces. {len(bad)} of {len(R)} lines flagged. "
         "Scores are guides, not proof: listen to the flagged lines.", "",
         "| | " + " | ".join(labs) + (" | all |" if len(labs) > 1 else " |"),
         "|---|" + "---|" * (len(labs) + (len(labs) > 1))]
    for title, fn in rows:
        cells = [fn([r for r in allr if r["speaker"] == lab]) for lab in labs] + ([fn(allr)] if len(labs) > 1 else [])
        L.append(f"| {title} | " + " | ".join(cells) + " |")
    if errors:
        L += ["", "Not scored: " + "; ".join(f"{k} ({v[:120]})" for k, v in errors.items())]
    if bad:
        L += ["", "## Lines to listen to", "", "| line | speaker | problems | dub |", "|---|---|---|---|"]
        for k, r in sorted(bad.items(), key=lambda kv: int(kv[0])):
            L.append(f"| {k} | {r['speaker']} | {'; '.join(r['flags'])} | {r['tgt'][:70]} |")
    open(f"{LD}/match.md", "w", encoding="utf-8").write("\n".join(L) + "\n")
    print(f"match report: {LD}/match.md ({len(bad)} of {len(R)} lines flagged)")


if __name__ == "__main__":
    main()
