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
    "SEEDVC_STEPS": "40",
    "SEEDVC_CFG": "0.7",
    "REF_SECONDS": "24",                   # length of the speaker reference clip cut from each video
    "CLAUDE_MODEL": "claude-opus-5-5",
    "WHISPER_MODEL": "openai/whisper-small",
    "WHISPER_BACKEND": "transformers",  # or "faster-whisper" (pip install faster-whisper): VAD splitting, faster on CPU
    "WHISPER_CHUNK_S": "30",            # Whisper fallback window length, seconds
    "WHISPER_STRIDE_S": "5",            # overlap on each side of a window; edge words are kept from one window only
}
VOWELS = {
    "tr": set("aeıioöuüâîûAEIİOÖUÜÂÎÛ"),
    "ky": set("аеёиоөуүыэюяАЕЁИОӨУҮЫЭЮЯ"),
    "ru": set("аеёиоуыэюяАЕЁИОУЫЭЮЯ"),
    "en": set("aeiouyAEIOUY"),
}
WHISPER_LANG = {"tr": "turkish", "en": "english", "ru": "russian", "ar": "arabic", "ky": "kyrgyz"}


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


def vowels(lang):
    return VOWELS.get(lang, VOWELS["en"])


def syllables(text, lang):
    v = vowels(lang)
    return sum(c in v for c in text)


def video_dir(arg):
    """Accept a work folder, a video id or a YouTube URL."""
    if os.path.isdir(arg):
        return os.path.abspath(arg)
    return os.path.join(WORK, video_id(arg))


def video_id(arg):
    import re
    m = re.search(r"(?:v=|youtu\.be/|shorts/)([A-Za-z0-9_-]{11})", arg)
    return m.group(1) if m else os.path.basename(arg.rstrip("/"))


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


def groups(seg):
    """His phrase starts, ends (absolute seconds), split at pauses >= 0.5 s."""
    t = seg["timing"]
    cuts = [p for p in t["pauses"] if p[1] >= 0.5]
    starts = [t["speech_start"]] + [seg["start"] + p[0] + p[1] for p in cuts]
    ends = [seg["start"] + p[0] for p in cuts] + [t["speech_end"]]
    return starts, ends
