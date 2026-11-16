#!/bin/zsh
# One-time setup: Python environment, Seed-VC (voice conversion), and a config.env to fill in.
set -e
cd "${0:A:h}"
command -v claude >/dev/null || echo "Note: install Claude Code (the 'claude' CLI) and log in: it splits and translates the lines."
command -v node >/dev/null || echo "Note: installing Node.js helps yt-dlp download from YouTube."
if [ ! -x .venv/bin/python ]; then
  if command -v uv >/dev/null; then uv venv -p 3.11 .venv && uv pip install -p .venv/bin/python -r requirements.txt
  else python3 -m venv .venv && .venv/bin/pip install -r requirements.txt; fi
fi
.venv/bin/python -c "import static_ffmpeg.run as r; r.get_or_fetch_platform_executables_else_raise()"
if [ ! -d seed-vc ]; then
  git clone https://github.com/Plachtaa/seed-vc.git
fi
if [ ! -x seed-vc/.venv/bin/python ]; then
  REQ=seed-vc/requirements.txt; [ "$(uname)" = Darwin ] && REQ=seed-vc/requirements-mac.txt
  if command -v uv >/dev/null; then uv venv -p 3.10 seed-vc/.venv && uv pip install -p seed-vc/.venv/bin/python -r $REQ
  else python3.10 -m venv seed-vc/.venv && seed-vc/.venv/bin/pip install -r $REQ; fi
fi
# the fine-tuned Hocaefendi voice model (Seed-VC), from the GitHub release
REL=https://github.com/bek-sam/translate-vaaz/releases/download/voice-model-v1
mkdir -p models/hoca
for f in ft_model.pth config_dit_mel_seed_uvit_whisper_small_wavenet.yml; do
  [ -s models/hoca/$f ] || curl -fL --retry 3 -o models/hoca/$f $REL/$f
done
[ -f config.env ] || { cp config.example.env config.env; echo "Created config.env: fill in ELEVENLABS_VOICE_ID and your key."; }
mkdir -p work models
echo "Setup done. Try: ./dub_video.sh <youtube-url>"
