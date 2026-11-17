"""Runs inside envs/sep: split a song/talk into voice and background with a RoFormer model (audio-separator).
usage: separate_worker.py <audio.wav> <out_dir> <model_filename> <model_dir>"""
import os
import sys

from audio_separator.separator import Separator

src, out, model, mdir = sys.argv[1:5]
os.makedirs(out, exist_ok=True)
sep = Separator(output_dir=out, model_file_dir=mdir, output_format="WAV", sample_rate=44100)
sep.load_model(model_filename=model)
files = sep.separate(src, {"Vocals": "vocals", "Instrumental": "background"})
print("wrote", files)
