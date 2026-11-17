#!/bin/zsh
# One-time setup: Python environments (main + one per tool), Seed-VC (voice conversion), the voice model,
# and a config.env to fill in. Each tool has its own environment because they need different PyTorch versions.
#   envs/sep   RoFormer voice/background separation (audio-separator)        ~1 GB
#   envs/omni  OmniVoice: local voice cloning in 600+ languages               ~1 GB (+ model on first use)
#   envs/diar  pyannote speaker detection (needs HF_TOKEN, see README)        ~1 GB
#   envs/eval  match report: speaker, emotion, prosody, naturalness, COMET    ~1.5 GB (+ ~5 GB models on first use)
# Skip one with SKIP=diar (or SKIP="diar omni").
set -e
cd "${0:A:h}"
command -v claude >/dev/null || echo "Note: install Claude Code (the 'claude' CLI) and log in: it splits and translates the lines."
command -v node >/dev/null || echo "Note: installing Node.js helps yt-dlp download from YouTube."
command -v uv >/dev/null || { echo "Install uv first: curl -LsSf https://astral.sh/uv/install.sh | sh"; exit 1; }
if [ ! -x .venv/bin/python ]; then
  uv venv -p 3.11 .venv && uv pip install -p .venv/bin/python -r requirements.txt
fi
.venv/bin/python -c "import static_ffmpeg.run as r; r.get_or_fetch_platform_executables_else_raise()"
if [ ! -d seed-vc ]; then
  git clone https://github.com/Plachtaa/seed-vc.git
fi
if [ ! -x seed-vc/.venv/bin/python ]; then
  REQ=seed-vc/requirements.txt; [ "$(uname)" = Darwin ] && REQ=seed-vc/requirements-mac.txt
  uv venv -p 3.10 seed-vc/.venv && uv pip install -p seed-vc/.venv/bin/python -r $REQ
fi
tool() {  # tool <name> <packages...>
  local n=$1; shift
  [[ " $SKIP " == *" $n "* ]] && { echo "skipping envs/$n"; return; }
  [ -x envs/$n/bin/python ] && return
  uv venv -q -p 3.11 envs/$n && uv pip install -q -p envs/$n/bin/python "$@" && echo "envs/$n ready"
}
mkdir -p envs
tool sep "audio-separator[cpu]"
tool omni torch==2.8.0 torchaudio==2.8.0 omnivoice soundfile
tool diar pyannote.audio soundfile
tool eval torch==2.8.0 torchaudio==2.8.0 "transformers<5" speechbrain funasr praat-parselmouth soundfile librosa \
  unbabel-comet "setuptools<81" "git+https://github.com/sarulab-speech/UTMOSv2.git"
# AutoPCP (Meta, CC-BY-NC): prosody similarity across languages, for the match report
[ -s models/autopcp/model.pt ] || { mkdir -p models/autopcp && curl -fsSL -o models/autopcp/a.zip \
  https://dl.fbaipublicfiles.com/speech_expressivity_evaluation/AutoPCP-multilingual-v2.zip && \
  (cd models/autopcp && unzip -oq a.zip && rm a.zip); }
# the fine-tuned Hocaefendi voice model (Seed-VC), from the GitHub release
REL=https://github.com/bek-sam/translate-vaaz/releases/download/voice-model-v1
mkdir -p models/hoca voices/hoca
for f in ft_model.pth config_dit_mel_seed_uvit_whisper_small_wavenet.yml; do
  [ -s models/hoca/$f ] || curl -fL --retry 3 -o models/hoca/$f $REL/$f
done
[ -f config.env ] || { cp config.example.env config.env; echo "Created config.env: fill in ELEVENLABS_VOICE_ID and your key."; }
mkdir -p work models
echo "Setup done. Try: ./dub_video.sh <youtube-url> --langs ky,ru   (or the web app: .venv/bin/python app/server.py)"
