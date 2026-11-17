"""Does each translated line fit the time the speaker takes? Pieces are split by `|`, one per stretch of
speech between pauses (>= the language folder's pause threshold). The budget uses the voice's speaking rate
in speech units per second (langs.rate: measured, or a starting value). usage: fitcheck.py <video_dir>"""
import os
import sys

from common import cfg, groups, ldir, load_json, syllables
from langs import rate as lang_rate

LO, HI = 0.88, 1.08   # whole-line length vs his; the voice is evened out by 0.90-1.15x afterwards


def budget(seg):
    starts, ends = groups(seg)
    rate = lang_rate(cfg("TGT_LANG"))
    return [e - s for s, e in zip(starts, ends)], [max(1, round((e - s) * rate)) for s, e in zip(starts, ends)]


def check(seg, text):
    """-> (ok, ratio, problem text)"""
    durs, need = budget(seg)
    pieces = [p.strip() for p in text.split("|")]
    syl = [syllables(p, cfg("TGT_LANG")) for p in pieces]
    ratio = sum(syl) / max(1, sum(need))
    if len(pieces) != len(need):
        return False, ratio, f"has {len(pieces)} pieces, needs {len(need)}"
    if not LO <= ratio <= HI:
        return False, ratio, f"pieces have {syl} syllables, budget {need}: {'too long' if ratio > HI else 'too short'} (x{ratio:.2f})"
    return True, ratio, ""


if __name__ == "__main__":
    I = os.path.abspath(sys.argv[1])
    segs = {str(s["id"]): s for s in load_json(f"{I}/segments.json")}
    tr = load_json(f"{ldir(I)}/translation.json")
    bad = 0
    for k, t in tr.items():
        ok, ratio, why = check(segs[k], t)
        bad += not ok
        print(f"{k:>3} x{ratio:.2f} {'ok' if ok else why}")
    print("lines that may not fit:", bad, "of", len(tr))
    sys.exit(0)
