"""Translated title and description of the video for one language (Claude) -> lang/<code>/meta.json.
YouTube shows them to viewers of that language (Studio -> Languages -> Title & description).
usage: meta.py <video_dir>          (language: TGT_LANG)"""
import os
import sys

from claude_call import ask
from common import cfg, ldir, load_json, save_json
from langs import name

I = os.path.abspath(sys.argv[1])
lang = cfg("TGT_LANG")
LD = ldir(I, lang)
if os.path.exists(f"{LD}/meta.json"):
    print("meta.json exists: kept")
    sys.exit(0)
title, desc = "", ""
if os.path.exists(f"{I}/src.info.json"):
    j = load_json(f"{I}/src.info.json")
    title, desc = j.get("title", ""), j.get("description", "")
elif os.path.exists(f"{I}/src.description"):
    desc = open(f"{I}/src.description", encoding="utf-8").read()
if not (title or desc):
    print("no title or description to translate")
    sys.exit(0)
r = ask(f"Translate this YouTube title and description from {name(cfg('SRC_LANG'))} into {name(lang)}. Keep links, "
        f"hashtags, timestamps and names as they are; keep the title under 100 characters.\n\nTITLE:\n{title}\n\n"
        f"DESCRIPTION:\n{desc[:4500]}",
        f"You are an expert {name(lang)} translator for YouTube channels.",
        {"type": "object", "required": ["title", "description"],
         "properties": {"title": {"type": "string"}, "description": {"type": "string"}}}, effort="low")
save_json({"lang": lang, "title": r["title"].strip()[:100], "description": r["description"].strip()}, f"{LD}/meta.json")
print(f"{name(lang)} title: {r['title'].strip()[:100]}")
