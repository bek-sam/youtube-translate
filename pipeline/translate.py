"""Step 5: translate each line so it fits his timing (Claude), check the fit, send misfits back (2 rounds),
then write translation.json and REVIEW.md for the human check. usage: translate.py <video_dir>"""
import os
import sys

from claude_call import ask, prompt_file
from common import ROOT, cfg, groups, load_json, save_json
from fitcheck import budget, check
from review import write_review

I = os.path.abspath(sys.argv[1])
NAMES = {"tr": "Turkish", "ky": "Kyrgyz", "en": "English", "ru": "Russian"}
segs = load_json(f"{I}/segments.json")
words = load_json(f"{I}/words.json")
todo = [s for s in segs if not s.get("keep_original")]
style_p = os.path.join(ROOT, "prompts", f"style_{cfg('TGT_LANG')}.md")
style = open(style_p, encoding="utf-8").read() if os.path.exists(style_p) else "(none)"
context = "\n".join(f"[{s['id']}] {s['src']}" for s in segs)


def describe(s):
    starts, ends = groups(s)
    _, need = budget(s)
    pieces = []
    for st, en, n in zip(starts, ends, need):
        w = [x[1] for x in words if st - 0.1 <= x[0] < en - 0.05]
        pieces.append(f'…{" ".join(w[-3:]) if w else "?"} ({n} syll)')
    return f"id {s['id']}: src: {s['src']}\n   pieces: " + " | ".join(pieces)


SCHEMA = {"type": "object", "required": ["lines"], "properties": {"lines": {"type": "array", "items": {
    "type": "object", "required": ["id", "text", "note"],
    "properties": {"id": {"type": "integer"}, "text": {"type": "string"}, "note": {"type": "string"}}}}}}
SYSTEM = f"You are an expert {cfg('TGT_LANG_NAME')} translator of religious talks and a dubbing script writer."

out, notes, feedback = {}, {}, {}
for rnd in range(3):
    batch = [s for s in todo if str(s["id"]) not in out or str(s["id"]) in feedback]
    if not batch:
        break
    fb = ""
    if feedback:
        fb = ("Some of your earlier lines do not fit the time. Rewrite only these, keeping the meaning:\n" +
              "\n".join(f"id {k}: you wrote «{out[k]}» — {why}" for k, why in feedback.items()))
    for i in range(0, len(batch), 40):
        chunk = batch[i:i + 40]
        print(f"translating {len(chunk)} lines with Claude (round {rnd + 1})...", flush=True)
        p = prompt_file("translate.md", SRC_LANG_NAME=NAMES.get(cfg("SRC_LANG"), cfg("SRC_LANG")),
                        TGT_LANG_NAME=cfg("TGT_LANG_NAME"), STYLE=style, CONTEXT=context, FEEDBACK=fb,
                        LINES="\n".join(describe(s) for s in chunk))
        for L in ask(p, SYSTEM, SCHEMA)["lines"]:
            k = str(L["id"])
            if any(str(s["id"]) == k for s in chunk):
                out[k] = L["text"].strip()
                if L["note"].strip():
                    notes[k] = L["note"].strip()
    feedback = {}
    if rnd < 2:
        for s in todo:
            k = str(s["id"])
            if k in out:
                ok, _, why = check(s, out[k])
                if not ok:
                    feedback[k] = why
        if feedback:
            print(f"{len(feedback)} lines do not fit yet: {', '.join(feedback)}", flush=True)
missing = [str(s["id"]) for s in todo if str(s["id"]) not in out]
if missing:
    sys.exit(f"Claude skipped lines {missing}; run again")
save_json({str(s["id"]): out[str(s["id"])] for s in todo}, f"{I}/translation.json")
save_json(notes, f"{I}/translation_notes.json")
n_bad = write_review(I)
print(f"translation.json + REVIEW.md written; {n_bad} lines flagged as not fitting the time")
