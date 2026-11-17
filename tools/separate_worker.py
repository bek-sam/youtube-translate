"""Runs inside envs/sep: split a song/talk into voice and background with a RoFormer model (audio-separator).
usage: separate_worker.py <audio.wav> <out_dir> <model_filename> <model_dir> [overlap]"""
import os
import sys

from audio_separator.separator import Separator

src, out, model, mdir = sys.argv[1:5]
overlap = int(sys.argv[5]) if len(sys.argv) > 5 and sys.argv[5] else None
os.makedirs(out, exist_ok=True)
mdxc = {"segment_size": 256, "override_model_segment_size": False, "batch_size": 1, "overlap": overlap, "pitch_shift": 0}
sep = Separator(output_dir=out, model_file_dir=mdir, output_format="WAV", sample_rate=44100, mdxc_params=mdxc)
sep.load_model(model_filename=model)
files = sep.separate(src, {"Vocals": "vocals", "Instrumental": "background"})
print("wrote", files)
