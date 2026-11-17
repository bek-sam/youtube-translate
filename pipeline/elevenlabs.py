"""Minimal ElevenLabs client. The API key comes from ELEVENLABS_API_KEY in the environment, or from the file
named by ELEVENLABS_ENV_FILE in config.env; it is never printed.
usage: elevenlabs.py credits
       elevenlabs.py clone <name> <audio files...>      (only with the speaker's or rights holder's consent)
       elevenlabs.py tts <out.mp3> <text>               (also writes <out>.align.json: per-character times)"""
import base64
import json
import os
import sys
import time
import urllib.error
import urllib.request
import uuid

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import cfg  # noqa: E402

API = "https://api.elevenlabs.io/v1"


def key():
    if os.environ.get("ELEVENLABS_API_KEY"):
        return os.environ["ELEVENLABS_API_KEY"]
    f = os.path.expanduser(cfg("ELEVENLABS_ENV_FILE") or "")
    if f and os.path.exists(f):
        for line in open(f):
            if line.startswith("ELEVENLABS_API_KEY="):
                return line.split("=", 1)[1].strip().strip('"').strip("'")
    sys.exit("No ElevenLabs key: set ELEVENLABS_API_KEY, or ELEVENLABS_ENV_FILE in config.env")


def req(method, path, body=None, ctype="application/json", tries=3):
    for attempt in range(tries):
        r = urllib.request.Request(API + path, data=body, method=method,
                                   headers={"xi-api-key": key(), "Content-Type": ctype})
        try:
            with urllib.request.urlopen(r, timeout=300) as resp:
                return resp.read()
        except urllib.error.HTTPError as e:
            if e.code in (429, 500, 502, 503) and attempt < tries - 1:
                time.sleep(20)
                continue
            sys.exit(f"HTTP {e.code}: {e.read()[:500].decode(errors='replace')}")
        except (urllib.error.URLError, TimeoutError, OSError) as e:   # a failed request is not billed
            if attempt < tries - 1:
                print(f"network error ({e}), retrying in 20 s", flush=True)
                time.sleep(20)
                continue
            sys.exit(f"network error: {e}")


def credits():
    s = json.loads(req("GET", "/user/subscription"))
    return s.get("character_limit", 0) - s.get("character_count", 0)


def tts(out, text, voice_id=None, lang=None):
    d = {"text": text, "model_id": cfg("ELEVENLABS_MODEL"), "language_code": lang or cfg("TGT_LANG"),
         "voice_settings": json.loads(cfg("ELEVENLABS_SETTINGS"))}
    vid = voice_id or cfg("ELEVENLABS_VOICE_ID")
    if not vid:
        sys.exit("Set ELEVENLABS_VOICE_ID in config.env")
    r = json.loads(req("POST", f"/text-to-speech/{vid}/with-timestamps?output_format=mp3_44100_128",
                       json.dumps(d).encode()))
    open(out, "wb").write(base64.b64decode(r["audio_base64"]))
    json.dump(r.get("alignment"), open(out + ".align.json", "w"), ensure_ascii=False)


def clone(name, files):
    b = uuid.uuid4().hex
    parts = [f"--{b}\r\nContent-Disposition: form-data; name=\"{k}\"\r\n\r\n{v}\r\n".encode()
             for k, v in (("name", name), ("remove_background_noise", "false"))]
    for f in files:
        parts.append(f"--{b}\r\nContent-Disposition: form-data; name=\"files\"; filename=\"{os.path.basename(f)}\"\r\n"
                     f"Content-Type: audio/mpeg\r\n\r\n".encode() + open(f, "rb").read() + b"\r\n")
    parts.append(f"--{b}--\r\n".encode())
    return json.loads(req("POST", "/voices/add", b"".join(parts), f"multipart/form-data; boundary={b}"))


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "credits":
        print("credits left:", credits())
    elif cmd == "clone":
        print("voice id:", clone(sys.argv[2], sys.argv[3:]).get("voice_id"))
    elif cmd == "tts":
        tts(sys.argv[2], sys.argv[3])
        print("wrote", sys.argv[2])
