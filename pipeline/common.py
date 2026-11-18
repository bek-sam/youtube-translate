"""Shared paths, settings and small helpers for every pipeline step."""
import json
import os
import shutil
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WORK = os.path.join(ROOT, "work")
SR = 44100

DEFAULTS = {
    "SRC_LANG": "tr",                      # language of the original video
    "TGT_LANG": "ky",                      # language of the dub
    "TGT_LANG_NAME": "Kyrgyz",
    "SYLL_RATE": "6.1",                    # target-language syllables per second the cloned voice speaks
    "ELEVENLABS_VOICE_ID": "",
    "ELEVENLABS_MODEL": "eleven_v4",
    "ELEVENLABS_SETTINGS": '{"stability":0.3,"similarity_boost":1.0,"style":0.0,"use_speaker_boost":true}',
    "ELEVENLABS_ENV_FILE": "",             # optional file with ELEVENLABS_API_KEY=... (if not in the environment)
    "SEEDVC": "on",                        # on = Seed-VC voice conversion, off = ElevenLabs voice only
    "SEEDVC_DIR": "seed-vc",
    "SEEDVC_PYTHON": "",                   # default: <SEEDVC_DIR>/.venv/bin/python
    "SEEDVC_CHECKPOINT": "",               # empty = Seed-VC's base model
    "SEEDVC_CONFIG": "",
    "SEEDVC_STEPS": "25",                  # 25 = same quality as 40, ~35% faster (tested 2026-11-17)
    "SEEDVC_CFG": "0.9",                    # 0.9 = closer to the speaker than 0.7 (ECAPA 0.61->0.63, hoca 0.75->0.77)
    "REF_SECONDS": "24",                   # length of the speaker reference clip cut from each video
    "CLAUDE_MODEL": "claude-opus-5-5",
    "WHISPER_MODEL": "openai/whisper-large-v3-turbo",
    "TGT_LANGS": "",                       # several targets, comma separated (default: TGT_LANG)
    "ENGINE": "auto",                      # auto = ElevenLabs where it has the language, else OmniVoice
    "PAUSE_MIN": "0.3",                    # pauses this long (s) or longer are matched in the dub
    "SEPARATOR": "roformer",               # roformer (audio-separator) or demucs
    "ROFORMER_MODEL": "model_bs_roformer_ep_317_sdr_12.9755.ckpt",
    "ROFORMER_OVERLAP": "2",               # chunk overlap: 2 = about twice as fast as the model's default
    "VOICE_MATCH": "on",                   # speakers without a profile get the closest ElevenLabs premade voice
    "CATCHUP_MAX": "1.12",                 # assemble: a late piece may be read up to this much faster
    "MATCH_METRICS": "all",                # match report: speaker,emotion,avd,autopcp,pitch,utmos,comet
    "MATCH_NONCOMMERCIAL": "on",           # off = skip the non-commercial models (avd, autopcp, comet)
    "MATCH": "on",                         # off = no match report after assemble
    "HF_TOKEN": "",                        # Hugging Face read token for pyannote (speakers); keep it in config.env
    "SPEAKERS": "auto",                    # auto = detect speakers (needs HF_TOKEN), 1 = one speaker
    "CONTENT": "general",                  # prompt rules: general, or vaaz (sermons with Arabic quotations)
    "QC_MAX_CER": "0.25",                  # back-transcription error above this flags a line
    "FIT_ROUNDS": "2",                     # closed-loop rewrites of lines whose voice does not fit
    "OMNIVOICE_STEPS": "32",
    "OMNIVOICE_DTYPE": "float16",          # float16 needs about half the memory of float32
    "OMNIVOICE_BATCH": "1",                # pieces read together: keep 1 on Macs (batches give noise)
    "SEEDVC_AFTER_OMNIVOICE": "on",        # on = Seed-VC on OmniVoice takes only with a fine-tuned model; always; off
    "DEFAULT_PROFILE": "",                 # voice profile of a one-speaker video (default: auto; "default" for vaaz)
    "ELEVENLABS_BASE_VOICE_ID": "",        # ElevenLabs voice for speakers without a profile (default: VOICE_ID)
    "MMS_MODEL": "facebook/mms-1b-all",
    "ONTEXT": "off",                       # on = also translate text shown on screen (experimental, macOS)    # speech recognition for languages Whisper lacks (Kyrgyz...)
}
CTX = {"pause_min": 0.5}   # set per language folder by ldir()


def _read_env(path):
    out = {}
    if not os.path.exists(path):
        return out
    for line in open(path, encoding="utf-8"):
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        v = v.split(" #", 1)[0].strip()
        if len(v) >= 2 and v[0] == v[-1] and v[0] in "'\"":
            v = v[1:-1]
        out[k.strip()] = v
    return out


def cfg(key):
    """Setting from the environment, then config.env, then the defaults above."""
    if os.environ.get(key):
        return os.environ[key]
    c = _read_env(os.path.join(ROOT, "config.env"))
    return c.get(key) or DEFAULTS.get(key, "")


def path_cfg(key):
    p = os.path.expanduser(cfg(key))
    return p if not p or os.path.isabs(p) else os.path.join(ROOT, p)


def syllables(text, lang):
    """Speech units (syllables, or letters for scripts without written vowels): see langs.py."""
    from langs import units
    return units(text, lang)


def tgt_langs():
    return [x.strip() for x in (cfg("TGT_LANGS") or cfg("TGT_LANG")).split(",") if x.strip()]


LEGACY = ["translation.json", "translation_notes.json", "REVIEW.md", "la_min.json", "dub"]


def ldir(I, lang=None):
    """Folder of one target language: <video>/lang/<code>/. Files of the older one-language layout are moved
    (never deleted) into lang/<TGT_LANG of config.env>/ the first time. Sets the pause threshold this
    language's translation was made with (0.5 s for older translations)."""
    lang = lang or cfg("TGT_LANG")
    L = os.path.join(I, "lang", lang)
    if os.path.exists(f"{I}/translation.json") and not os.path.isdir(os.path.join(I, "lang")):
        old = _read_env(os.path.join(ROOT, "config.env")).get("TGT_LANG") or DEFAULTS["TGT_LANG"]
        OL = os.path.join(I, "lang", old)
        os.makedirs(OL, exist_ok=True)
        for f in LEGACY:
            if os.path.exists(f"{I}/{f}"):
                shutil.move(f"{I}/{f}", f"{OL}/{f}")
        segs = load_json(f"{I}/segments.json") if os.path.exists(f"{I}/segments.json") else []
        subs = {str(s["id"]): s["subtitle"] for s in segs if s.get("subtitle")}
        if subs:
            save_json(subs, f"{OL}/subtitles.json")
        save_json({"pause_min": 0.5, "migrated": True}, f"{OL}/settings.json")
        print(f"moved the {old} files into {OL}", flush=True)
    os.makedirs(L, exist_ok=True)
    sp = f"{L}/settings.json"
    if not os.path.exists(sp):
        save_json({"pause_min": float(cfg("PAUSE_MIN"))}, sp)
    CTX["pause_min"] = float(load_json(sp).get("pause_min", 0.5))
    return L


def stems(I):
    """(voice, background) wav paths, whichever separator made them."""
    r = f"{I}/stems/roformer"
    if os.path.exists(f"{r}/vocals.wav") and os.path.exists(f"{r}/background.wav"):
        return f"{r}/vocals.wav", f"{r}/background.wav"
    d = f"{I}/stems/htdemucs/audio"
    return f"{d}/vocals.wav", f"{d}/no_vocals.wav"


def speakers(I):
    """speakers.json: {label: {"profile": name, "ref": wav, "ref_text": ...}}; one 'S1' speaker if absent."""
    p = f"{I}/speakers.json"
    if os.path.exists(p):
        return load_json(p)
    return {"S1": {"profile": "default", "ref": f"{I}/ref.wav", "ref_short": f"{I}/ref_short.wav",
                   "ref_text": ""}}


def speaker_profile(d):
    """The voice settings for one speaker of speakers.json: its profile, plus the base voice voicematch chose."""
    p = profile(d.get("profile", "default"))
    if d.get("elevenlabs_voice_id") and (d.get("profile") == "auto" or d.get("voice_locked")):
        p = dict(p, elevenlabs_voice_id=d["elevenlabs_voice_id"])
    return p


def profile(name):
    """A voice profile: voices/<name>/profile.json, or 'default' from config.env. Keys: elevenlabs_voice_id,
    seedvc_checkpoint, seedvc_config (empty = Seed-VC base model), seedvc (on/off)."""
    base = {"elevenlabs_voice_id": cfg("ELEVENLABS_VOICE_ID"), "seedvc": cfg("SEEDVC"),
            "seedvc_checkpoint": path_cfg("SEEDVC_CHECKPOINT"), "seedvc_config": path_cfg("SEEDVC_CONFIG")}
    if name in ("default", "", None):
        return base
    if name == "auto":   # someone without a profile: base Seed-VC to their own clip
        return dict(base, seedvc_checkpoint="", seedvc_config="",
                    elevenlabs_voice_id=cfg("ELEVENLABS_BASE_VOICE_ID") or base["elevenlabs_voice_id"])
    p = os.path.join(ROOT, "voices", name, "profile.json")
    d = {k: v for k, v in (load_json(p) if os.path.exists(p) else {}).items() if v not in ("", None)}
    for k in ("seedvc_checkpoint", "seedvc_config"):
        if d.get(k) and not os.path.isabs(d[k]):
            d[k] = os.path.join(ROOT, d[k])
    return dict(base, **d)


def video_dir(arg):
    """Accept a work folder, a video id or a YouTube URL."""
    if os.path.isdir(arg):
        return os.path.abspath(arg)
    return os.path.join(WORK, video_id(arg))


def video_id(arg):
    import re
    m = re.search(r"(?:v=|youtu\.be/|shorts/)([A-Za-z0-9_-]{11})", arg)
    vid = m.group(1) if m else os.path.basename(arg.rstrip("/"))
    if os.environ.get("CLIP") and "@" not in vid:
        vid += "@" + os.environ["CLIP"]
    return vid


def ffmpeg_bin():
    """ffmpeg with libass (needed to burn subtitles): the static build if installed, else the system one."""
    try:
        import static_ffmpeg.run as r
        ff, _ = r.get_or_fetch_platform_executables_else_raise()
        return ff
    except Exception:
        ff = shutil.which("ffmpeg")
        if not ff:
            sys.exit("ffmpeg not found: run setup.sh or install ffmpeg")
        return ff


def ffmpeg(*args):
    subprocess.run([ffmpeg_bin(), "-v", "error", "-y", *args], check=True)


def load_json(p):
    return json.load(open(p, encoding="utf-8"))


def save_json(obj, p):
    with open(p, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=1)


def groups(seg, pause_min=None):
    """The speaker's phrase starts, ends (absolute seconds), split at pauses >= pause_min (default: the
    threshold of the current language folder, see ldir)."""
    t = seg["timing"]
    pm = CTX["pause_min"] if pause_min is None else pause_min
    cuts = [p for p in t["pauses"] if p[1] >= pm]
    starts = [t["speech_start"]] + [seg["start"] + p[0] + p[1] for p in cuts]
    ends = [seg["start"] + p[0] for p in cuts] + [t["speech_end"]]
    return starts, ends
