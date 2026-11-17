"""REVIEW.md: the translation for a human to check and edit before any voice credits are spent.
write_review(video_dir, lang_dir) makes it from translation.json; `review.py apply <dir>` reads your edits
back. With only_flagged=True (automatic mode) it lists only the lines a check flagged.
usage: review.py apply <video_dir>          (language: TGT_LANG)"""
import os
import re
import sys

from common import cfg, ldir, load_json, save_json
from langs import name


def mmss(t):
    return f"{int(t // 60)}:{t % 60:04.1f}"


def write_review(I, LD=None, only_flagged=False):
    from fitcheck import budget, check
    LD = LD or ldir(I)
    segs = load_json(f"{I}/segments.json")
    tr = load_json(f"{LD}/translation.json")
    notes = load_json(f"{LD}/translation_notes.json") if os.path.exists(f"{LD}/translation_notes.json") else {}
    subs = load_json(f"{LD}/subtitles.json") if os.path.exists(f"{LD}/subtitles.json") else {}
    qc = load_json(f"{LD}/dub/qc.json") if os.path.exists(f"{LD}/dub/qc.json") else {}
    many = len({s.get("speaker", "S1") for s in segs}) > 1
    L = [f"# Review the {name(cfg('TGT_LANG'))} translation",
         "",
         "Edit only the text after `DUB:` (one line each). Each `|` is a place where the speaker pauses: keep the",
         "same number of `|`, and keep each piece about as long as the original. Lines marked ⚠ may not fit the",
         "time or were flagged by the voice check. Lines marked ORIGINAL stay in the speaker's own voice; their",
         "`SUBTITLE:` is shown on screen and can be edited too.",
         "When you are done, save this file and run `./dub_video.sh <url> --go`.",
         ""]
    if only_flagged:
        L.insert(2, "Automatic mode: only the lines a check flagged are listed.\n")
    bad = 0
    for s in segs:
        k = str(s["id"])
        block = [f"## {k}  ({mmss(s['start'])}–{mmss(s['end'])})" + (f"  {s.get('speaker')}" if many else ""),
                 f"SRC: {s['src']}"]
        flagged = False
        if s.get("keep_original"):
            block.append("ORIGINAL (the speaker's voice)")
            block.append(f"SUBTITLE: {subs.get(k, s.get('subtitle', ''))}")
        else:
            ok, ratio, why = check(s, tr[k])
            durs, need = budget(s)
            block.append(f"DUB: {tr[k]}")
            block.append(f"fit: x{ratio:.2f}, units needed per piece {need}" + ("" if ok else f"  ⚠ {why}"))
            q = qc.get(k, {})
            if q.get("flags"):
                block.append("voice check: ⚠ " + "; ".join(q["flags"]) + (f" — heard: «{q['heard']}»" if q.get("heard") else ""))
            flagged = not ok or bool(q.get("flags"))
            bad += flagged
        for n in (s.get("note"), notes.get(k)):
            if n:
                block.append(f"note: {n}")
        if not only_flagged or flagged:
            L += block + [""]
    open(f"{LD}/REVIEW.md", "w", encoding="utf-8").write("\n".join(L))
    return bad


def apply(I):
    """Copy DUB: and SUBTITLE: edits from REVIEW.md into translation.json / segments.json; returns changed ids."""
    LD = ldir(I)
    if not os.path.exists(f"{LD}/REVIEW.md"):
        return []
    tr = load_json(f"{LD}/translation.json")
    subs = load_json(f"{LD}/subtitles.json") if os.path.exists(f"{LD}/subtitles.json") else {}
    cur, dub, sub = None, {}, {}
    for line in open(f"{LD}/REVIEW.md", encoding="utf-8"):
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
    for k, v in sub.items():
        if v != subs.get(k, ""):
            subs[k] = v
            changed.append(k)
    save_json(tr, f"{LD}/translation.json")
    save_json(subs, f"{LD}/subtitles.json")
    return changed


if __name__ == "__main__":
    if sys.argv[1] == "apply":
        I = os.path.abspath(sys.argv[2])
        ch = apply(I)
        print("edits taken from REVIEW.md:", ", ".join(ch) if ch else "none")
        if ch:
            write_review(I)  # refresh the fit marks
