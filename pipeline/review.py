"""REVIEW.md: the translation for a human to check and edit before any voice credits are spent.
write_review(dir) makes it from translation.json; `review.py apply <dir>` reads your edits back.
usage: review.py apply <video_dir>"""
import os
import re
import sys

from common import cfg, load_json, save_json


def mmss(t):
    return f"{int(t // 60)}:{t % 60:04.1f}"


def write_review(I):
    from fitcheck import budget, check
    segs = load_json(f"{I}/segments.json")
    tr = load_json(f"{I}/translation.json")
    notes = load_json(f"{I}/translation_notes.json") if os.path.exists(f"{I}/translation_notes.json") else {}
    lang = cfg("TGT_LANG_NAME")
    L = [f"# Review the {lang} translation",
         "",
         "Edit only the text after `DUB:` (one line each). Each `|` is a place where he pauses: keep the same number",
         "of `|`, and keep each piece about as long as his. Lines marked ⚠ may not fit his time. Lines marked",
         "ORIGINAL stay in his own voice; their `SUBTITLE:` is shown on screen and can be edited too.",
         "When you are done, save this file and run `./dub_video.sh <url> --go`.",
         ""]
    bad = 0
    for s in segs:
        k = str(s["id"])
        L.append(f"## {k}  ({mmss(s['start'])}–{mmss(s['end'])})")
        L.append(f"SRC: {s['src']}")
        if s.get("keep_original"):
            L.append("ORIGINAL (his voice)")
            L.append(f"SUBTITLE: {s.get('subtitle', '')}")
        else:
            ok, ratio, why = check(s, tr[k])
            durs, need = budget(s)
            L.append(f"DUB: {tr[k]}")
            L.append(f"fit: x{ratio:.2f}, syllables needed per piece {need}" + ("" if ok else f"  ⚠ {why}"))
            bad += not ok
        for n in (s.get("note"), notes.get(k)):
            if n:
                L.append(f"note: {n}")
        L.append("")
    open(f"{I}/REVIEW.md", "w", encoding="utf-8").write("\n".join(L))
    return bad


def apply(I):
    """Copy DUB: and SUBTITLE: edits from REVIEW.md into translation.json / segments.json; returns changed ids."""
    if not os.path.exists(f"{I}/REVIEW.md"):
        return []
    segs = load_json(f"{I}/segments.json")
    tr = load_json(f"{I}/translation.json")
    cur, dub, sub = None, {}, {}
    for line in open(f"{I}/REVIEW.md", encoding="utf-8"):
        m = re.match(r"## (\d+)\b", line)
        if m:
            cur = m.group(1)
        elif cur and line.startswith("DUB:"):
            dub[cur] = line[4:].strip()
        elif cur and line.startswith("SUBTITLE:"):
            sub[cur] = line[9:].strip()
    changed = [k for k, v in dub.items() if k in tr and v and v != tr[k]]
    for k in changed:
        tr[k] = dub[k]
    for s in segs:
        k = str(s["id"])
        if k in sub and sub[k] != s.get("subtitle", ""):
            s["subtitle"] = sub[k]
            changed.append(k)
    save_json(tr, f"{I}/translation.json")
    save_json(segs, f"{I}/segments.json")
    return changed


if __name__ == "__main__":
    if sys.argv[1] == "apply":
        I = os.path.abspath(sys.argv[2])
        ch = apply(I)
        print("edits taken from REVIEW.md:", ", ".join(ch) if ch else "none")
        if ch:
            write_review(I)  # refresh the fit marks
