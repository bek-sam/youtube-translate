"""Step 3: split the talk into dubbing lines with clean source text (Claude) -> segments.json.
Each line has one speaker (from diarization.json when there is one). Lines that must stay in the original
voice (CONTENT rules, e.g. Arabic quotations in a vaaz) are keep_original, with their meaning in English;
translate.py turns that into each language's subtitle. usage: segment.py <video_dir>"""
import os
import sys

import soundfile as sf

from claude_call import ask, prompt_file
from common import ROOT, cfg, load_json, save_json
from langs import name as lang_name
from speakers import speaker_at

I = os.path.abspath(sys.argv[1])
words = load_json(f"{I}/words.json")
if not words:
    sys.exit("no words found: nothing to dub")
ref = open(f"{I}/reference.txt", encoding="utf-8").read().strip() if os.path.exists(f"{I}/reference.txt") else ""
dur = sf.info(f"{I}/audio.wav").duration
turns = load_json(f"{I}/diarization.json") if os.path.exists(f"{I}/diarization.json") else []
many = len({t[2] for t in turns}) > 1
content_p = os.path.join(ROOT, "prompts", f"content_{cfg('CONTENT')}.md")
content = open(content_p, encoding="utf-8").read() if os.path.exists(content_p) else "(none)"


def who(t):
    for t0, t1, lab in turns:
        if t0 - 0.2 <= t < t1:
            return lab
    return None

# parts of about 8 minutes, cut at the longest silence near each boundary
parts, a = [], 0
while a < len(words):
    b = a
    while b < len(words) and words[b][0] - words[a][0] < 480:
        b += 1
    if b < len(words):
        lo = max(a + 1, b - 120)
        b = max(range(lo, b + 1), key=lambda j: words[j][0] - words[j - 1][0])
    parts.append(words[a:b])
    a = b

SCHEMA = {"type": "object", "required": ["lines"], "properties": {"lines": {"type": "array", "items": {
    "type": "object", "required": ["start", "src", "keep_original", "meaning", "note"],
    "properties": {"start": {"type": "number"}, "src": {"type": "string"}, "keep_original": {"type": "boolean"},
                   "meaning": {"type": "string"}, "note": {"type": "string"}}}}}}
SYSTEM = "You prepare transcripts for dubbing. Be faithful to what the speaker says. Answer only through the schema."

segs = []
for n, part in enumerate(parts, 1):
    txt, prev, spk = [], None, None
    for t, w in part:
        if prev is not None and t - prev > 0.7:
            txt.append("‖")
        if many and who(t) and who(t) != spk:
            spk = who(t)
            txt.append(f"{{{spk}}}")
        txt.append(f"[{t:.2f}] {w}")
        prev = t
    note = ("`{SPEAKER_xx}` marks where a new speaker starts talking. " if many else "")
    p = prompt_file("segment.md", SRC_LANG_NAME=lang_name(cfg("SRC_LANG")), SPEAKER_NOTE=note,
                    CONTENT_RULES=content, PART=n, PARTS=len(parts), TRANSCRIPT=" ".join(txt),
                    REFERENCE=("REFERENCE TEXT:\n" + ref[:30000]) if ref else "(no reference text)")
    print(f"segmenting part {n}/{len(parts)} with Claude...", flush=True)
    for attempt in range(2):
        try:
            lines = ask(p, SYSTEM, SCHEMA)["lines"]
            break
        except RuntimeError as e:
            if attempt:
                raise
            print("retrying:", str(e)[:200], flush=True)
    times = [t for t, _ in part]
    for L in lines:  # snap each start to the nearest real word time inside this part
        L["start"] = min(times, key=lambda t: abs(t - L["start"]))
    segs += sorted(lines, key=lambda L: L["start"])

out, seen = [], set()
for L in segs:
    if L["start"] in seen or not L["src"].strip():
        continue
    seen.add(L["start"])
    out.append(L)
res = []
for i, L in enumerate(out):
    nxt = out[i + 1]["start"] if i + 1 < len(out) else min(dur or words[-1][0] + 4, words[-1][0] + 4)
    s = {"id": i + 1, "start": round(L["start"], 2), "end": round(nxt - 0.05, 2), "src": L["src"].strip(),
         "keep_original": bool(L["keep_original"]), "meaning": L["meaning"].strip(), "note": L["note"].strip(),
         "speaker": speaker_at(turns, L["start"], nxt) or "S1"}
    res.append(s)
bad = [s["id"] for s in res if s["keep_original"] and not s["meaning"]]
long_ = [s["id"] for s in res if s["end"] - s["start"] > 30]
save_json(res, f"{I}/segments.json")
print(f"{len(res)} lines, {len({s['speaker'] for s in res})} speaker(s), "
      f"{sum(s['keep_original'] for s in res)} kept in the original voice"
      + (f"; WARNING no subtitle for {bad}" if bad else "") + (f"; long lines (>30 s): {long_}" if long_ else ""))
