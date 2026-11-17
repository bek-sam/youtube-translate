"""Step 5: translate each line so it fits the speaker's timing (Claude), with up to three versions per line:
the one that fits best is kept. Lines that still do not fit go back to Claude (2 rounds). Lines kept in the
original voice get a subtitle in this language. Writes lang/<code>/translation.json, subtitles.json and
REVIEW.md. A language without prompts/style_<code>.md gets one drafted by Claude (marked for review).
usage: translate.py <video_dir>          (language: TGT_LANG)"""
import math
import os
import sys

from claude_call import ask, prompt_file
from common import ROOT, cfg, groups, ldir, load_json, save_json
from fitcheck import budget, check
from langs import info, name
from review import write_review

I = os.path.abspath(sys.argv[1])
lang = cfg("TGT_LANG")
L = ldir(I, lang)
LN = name(lang)
UNIT = "syllables (vowels)" if info(lang)["script"] != "letters" else "letters"
segs = load_json(f"{I}/segments.json")
words = load_json(f"{I}/words.json")
todo = [s for s in segs if not s.get("keep_original")]
many = len({s.get("speaker", "S1") for s in segs}) > 1


def style_rules():
    p = os.path.join(ROOT, "prompts", f"style_{lang}.md")
    if not os.path.exists(p):
        print(f"no prompts/style_{lang}.md: drafting one with Claude (please review it)", flush=True)
        r = ask(f"Write the language rules a professional {LN} dubbing translator follows, as 4-8 short bullet "
                f"points in English: the script and spelling to use, formal/informal address, how to render "
                f"foreign names and religious or technical terms, punctuation habits, and anything that makes "
                f"spoken {LN} sound natural in a voice dub. Only bullets, no heading.",
                f"You are an expert {LN} linguist and localisation lead.",
                {"type": "object", "required": ["rules"], "properties": {"rules": {"type": "string"}}},
                effort="medium")
        open(p, "w", encoding="utf-8").write(f"<!-- drafted by Claude for {LN}: review and edit -->\n" + r["rules"].strip() + "\n")
    return open(p, encoding="utf-8").read()


style = style_rules()
cp = os.path.join(ROOT, "prompts", f"content_{cfg('CONTENT')}.md")
content = open(cp, encoding="utf-8").read() if os.path.exists(cp) else "(none)"
context = "\n".join(f"[{s['id']}]{' ' + s.get('speaker', '') if many else ''} {s['src']}" for s in segs)


def describe(s):
    starts, ends = groups(s)
    _, need = budget(s)
    pieces = []
    for st, en, n in zip(starts, ends, need):
        w = [x[1] for x in words if st - 0.1 <= x[0] < en - 0.05]
        pieces.append(f'…{" ".join(w[-3:]) if w else "?"} ({n} {UNIT.split()[0]})')
    who = f" ({s.get('speaker')})" if many else ""
    return f"id {s['id']}{who}: src: {s['src']}\n   pieces: " + " | ".join(pieces)


def pick(s, versions):
    """The version with the right number of pieces whose length is closest to the speaker's."""
    best, best_d = None, 1e9
    for v in versions:
        v = v.strip()
        if not v:
            continue
        ok, ratio, _ = check(s, v)
        n_ok = len(v.split("|")) == len(budget(s)[1])
        d = abs(math.log(max(ratio, 1e-3))) + (0 if n_ok else 10)
        if d < best_d:
            best, best_d = v, d
    return best


SCHEMA = {"type": "object", "required": ["lines"], "properties": {"lines": {"type": "array", "items": {
    "type": "object", "required": ["id", "text", "alts", "note"],
    "properties": {"id": {"type": "integer"}, "text": {"type": "string"},
                   "alts": {"type": "array", "items": {"type": "string"}}, "note": {"type": "string"}}}}}}
SYSTEM = f"You are an expert {LN} translator and a dubbing script writer."

out, notes, cands, feedback = {}, {}, {}, {}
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
        print(f"translating {len(chunk)} lines into {LN} with Claude (round {rnd + 1})...", flush=True)
        p = prompt_file("translate.md", SRC_LANG_NAME=name(cfg("SRC_LANG")), TGT_LANG_NAME=LN, UNIT=UNIT,
                        STYLE=style, CONTENT_RULES=content, CONTEXT=context, FEEDBACK=fb,
                        LINES="\n".join(describe(s) for s in chunk))
        for attempt in range(2):
            try:
                res = ask(p, SYSTEM, SCHEMA)["lines"]
                break
            except RuntimeError as e:
                if attempt:
                    raise
                print("retrying:", str(e)[:200], flush=True)
        by_id = {str(s["id"]): s for s in chunk}
        for Ln in res:
            k = str(Ln["id"])
            if k in by_id:
                versions = [Ln["text"]] + list(Ln.get("alts", []))[:2]
                cands[k] = versions
                out[k] = pick(by_id[k], versions)
                if Ln["note"].strip():
                    notes[k] = Ln["note"].strip()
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
save_json({str(s["id"]): out[str(s["id"])] for s in todo}, f"{L}/translation.json")
save_json(notes, f"{L}/translation_notes.json")
save_json(cands, f"{L}/candidates.json")

# subtitles for the lines kept in the original voice
subs = load_json(f"{L}/subtitles.json") if os.path.exists(f"{L}/subtitles.json") else {}
need = [s for s in segs if s.get("keep_original") and str(s["id"]) not in subs]
if need:
    r = ask(f"Translate the meaning of each quotation into {LN}, for subtitles. When a quotation is well known "
            f"(a verse, a proverb, a famous line), use its usual {LN} rendering.\n" +
            "\n".join(f"id {s['id']}: original: {s['src']} | meaning: {s.get('meaning') or s.get('subtitle', '')}"
                      for s in need),
            SYSTEM, {"type": "object", "required": ["lines"], "properties": {"lines": {"type": "array", "items": {
                "type": "object", "required": ["id", "text"],
                "properties": {"id": {"type": "integer"}, "text": {"type": "string"}}}}}}, effort="medium")
    for Ln in r["lines"]:
        subs[str(Ln["id"])] = Ln["text"].strip()
save_json(subs, f"{L}/subtitles.json")
n_bad = write_review(I, L)
print(f"{LN}: translation.json + REVIEW.md written; {n_bad} lines flagged as not fitting the time")
