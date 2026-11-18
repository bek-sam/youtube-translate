"""Step 5b: give every speaker without a voice profile (profile "auto") an ElevenLabs base voice that fits them:
same gender, a similar age, and the one whose sound is closest to theirs. Seed-VC then has less to change.
Only premade/professional voices of the account (free previews, no credits, no new clones).
A choice you make by hand stays: set "voice_locked": true (and "elevenlabs_voice_id") in speakers.json.
usage: voicematch.py <video_dir>"""
import json
import os
import subprocess
import sys
import urllib.request

from common import ROOT, cfg, load_json, save_json

AGE = {"young": (0, 35), "middle_aged": (35, 60), "old": (60, 200)}


def voices():
    import elevenlabs
    vs = json.loads(elevenlabs.req("GET", "/voices"))["voices"]
    d = os.path.join(ROOT, "models", "el_previews")
    os.makedirs(d, exist_ok=True)
    out = []
    for v in vs:
        L = v.get("labels") or {}
        if v.get("category") not in ("premade", "professional") or not v.get("preview_url") or not L.get("gender"):
            continue
        p = f"{d}/{v['voice_id']}.mp3"
        if not os.path.exists(p):
            urllib.request.urlretrieve(v["preview_url"], p)
        out.append({"id": v["voice_id"], "name": v["name"].split(" - ")[0], "gender": L.get("gender"),
                    "age": L.get("age", ""), "accent": L.get("accent", ""), "preview": p})
    return out


def pick(info, cands, vpitch, used=()):
    """Same gender (if the guess is clear); then the voice closest in speaking pitch and sound, a small bonus for
    the age group; a voice another speaker already has only if nothing else is left.
    (The sound score alone is weak: previews are styled English recordings, it once rated a woman closest to a man.)"""
    g = max(("female", "male", "child"), key=lambda k: info.get(k, 0))
    sure = info.get(g, 0) >= 0.6
    want = "female" if g == "child" else g
    pool = [c for c in cands if not sure or c["gender"] == want] or cands
    pool = [c for c in pool if c["id"] not in used] or pool
    age, p = info.get("age"), info.get("pitch")

    def score(c):
        lo, hi = AGE.get(c["age"], (0, 200))
        sc = info["sims"].get(c["id"], -1) + (0.05 if age is not None and lo <= age < hi else 0)
        if p is not None and vpitch.get(c["id"]) is not None:
            sc -= 0.03 * abs(p - vpitch[c["id"]])     # 1 semitone apart costs 0.03
        return sc

    best = max(pool, key=score)
    return best, g, sure


def main(I):
    spk = load_json(f"{I}/speakers.json")
    todo = {lab: d for lab, d in spk.items() if d.get("profile") == "auto" and not d.get("voice_locked")}
    if not todo:
        print("voice match: every speaker has a voice profile or a chosen voice")
        return
    py = os.path.join(ROOT, "envs", "eval", "bin", "python")
    if not os.path.exists(py):
        print("voice match: envs/eval missing (run setup.sh): base voice from config.env")
        return
    cands = voices()
    tmp = f"{I}/voicematch.json"
    jobs = {"refs": {lab: d["ref"] for lab, d in todo.items()}, "voices": cands, "out": tmp,
            "age_gender": cfg("MATCH_NONCOMMERCIAL").lower() not in ("off", "0", "no")}
    json.dump(jobs, open(tmp + ".jobs", "w"))
    subprocess.run([py, os.path.join(ROOT, "tools", "voice_match_worker.py"), tmp + ".jobs"], check=True,
                   env=dict(os.environ, PYTORCH_ENABLE_MPS_FALLBACK="1"))
    res = load_json(tmp)
    vpitch = res.pop("_voice_pitch", {})
    used = {d["elevenlabs_voice_id"] for lab, d in spk.items() if lab not in todo and d.get("elevenlabs_voice_id")}
    for lab in sorted(res, key=lambda l: -spk[l].get("seconds", 0)):   # the main speaker chooses first
        info = res[lab]
        best, g, sure = pick(info, cands, vpitch, used)
        used.add(best["id"])
        spk[lab].update(elevenlabs_voice_id=best["id"], base_voice=best["name"],
                        guess=f"{g}{'' if sure else '?'}, ~{info.get('age', '?')} years",
                        base_voice_sim=info["sims"].get(best["id"]))
        print(f"{lab}: {spk[lab]['guess']}, pitch {info.get('pitch')} st -> base voice {best['name']} "
              f"({best['gender']}, {best['age']}, pitch {vpitch.get(best['id'])} st, sound {info['sims'].get(best['id']):.2f})")
    save_json(spk, f"{I}/speakers.json")


if __name__ == "__main__":
    if cfg("VOICE_MATCH").lower() in ("off", "0", "no"):
        print("voice match: off")
        sys.exit(0)
    main(os.path.abspath(sys.argv[1]))
