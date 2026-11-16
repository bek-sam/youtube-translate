#!/bin/zsh
# Dub a YouTube talk into another language in the speaker's own (cloned) voice.
#
#   ./dub_video.sh <youtube-url>              part 1 (free): download, split voice/background, lines,
#                                             timing, translation -> stops at work/<id>/REVIEW.md
#   ./dub_video.sh <youtube-url> --go         part 2 (spends ElevenLabs credits): voice + finished mp4s
#   ./dub_video.sh <youtube-url> --redo 3,10  make lines 3 and 10 again (old takes kept in dub/old_tryN/)
#
# <youtube-url> can also be the video id or its work/<id> folder. Settings: config.env (see config.example.env).
set -e
ROOT=${0:A:h}
PY=$ROOT/.venv/bin/python
P=$ROOT/pipeline
[ -x $PY ] || { echo "Run ./setup.sh first"; exit 1; }
[ -n "$1" ] || { sed -n '2,10p' $0 | sed 's/^# \{0,1\}//'; exit 1; }
URL=$1; MODE=${2:-prep}
DIR=$($PY -c "import sys; sys.path.insert(0, '$P'); from common import video_dir; print(video_dir(sys.argv[1]))" "$URL")
step() { echo "\n== $1"; }

case $MODE in
  prep)
    step "1/5 download and split the voice from the background"
    $PY $P/fetch.py "$URL"
    ID=${DIR:t}
    if [ -d $ROOT/examples/$ID ] && [ ! -f $DIR/segments.json ]; then
      echo "using the reviewed lines and translation from examples/$ID"
      for f in segments.json translation.json translation_notes.json la_min.json ref.wav; do
        if [ -f $ROOT/examples/$ID/$f ]; then cp $ROOT/examples/$ID/$f $DIR/; fi
      done
    fi
    step "2/5 word timings"
    [ -f $DIR/words.json ] || $PY $P/words.py $DIR
    step "3/5 split into lines (Claude)"
    if [ -f $DIR/segments.json ]; then echo "segments.json exists: kept"; else $PY $P/segment.py $DIR; fi
    step "4/5 measure his pauses"
    $PY $P/measure.py $DIR > $DIR/measure.log && tail -1 $DIR/measure.log
    step "5/5 translate (Claude)"
    if [ -f $DIR/translation.json ]; then echo "translation.json exists: kept"; else $PY $P/translate.py $DIR; fi
    [ -f $DIR/REVIEW.md ] || $PY -c "import sys; sys.path.insert(0, '$P'); from review import write_review; write_review('$DIR')"
    echo "\nPart 1 done. Check and edit:  $DIR/REVIEW.md"
    echo "Then run:  ./dub_video.sh $URL --go"
    [ -t 1 ] && command -v open >/dev/null && open $DIR/REVIEW.md || true
    ;;
  --go)
    [ -f $DIR/translation.json ] || { echo "Run part 1 first: ./dub_video.sh $URL"; exit 1; }
    step "taking your edits from REVIEW.md"
    $PY $P/review.py apply $DIR
    step "voice (ElevenLabs + Seed-VC)"
    $PY $P/synth.py $DIR
    step "assemble"
    $PY $P/assemble.py $DIR
    [ -t 1 ] && command -v open >/dev/null && open $DIR/dub/*_subs_burned.mp4 || true
    ;;
  --redo)
    [ -n "$3" ] || { echo "usage: ./dub_video.sh <url> --redo 3,10"; exit 1; }
    $PY $P/review.py apply $DIR
    $PY $P/synth.py $DIR --only $3 --force
    $PY $P/assemble.py $DIR
    ;;
  *) echo "unknown option $MODE"; exit 1 ;;
esac
