You are preparing a video for dubbing from {{SRC_LANG_NAME}} into other languages.

Below is the automatic transcript of one part of the video. Each word has its start time in seconds in
square brackets. `‖` marks a silence longer than 0.7 s. {{SPEAKER_NOTE}}The transcript comes from speech
recognition, so it has misheard words, missing punctuation and broken sentences. A reference text (human
captions or the video description, sometimes an edited written version) is given when one exists.

Split this part into dubbing lines and give, for each line:

- `start`: the start time of the line's first word, copied exactly from the transcript.
- `src`: the clean {{SRC_LANG_NAME}} text of the line. Fix misheard words using the reference text and
  the context, add punctuation, keep the speaker's own words and repetitions (do not copy an edited
  written version where it differs from what is actually said). Keep everything that is said, in order.
- `keep_original`: true only for a line that must stay in the original voice and language (see the content
  rules below). Put such a line on its own, even if it is short.
- `meaning`: for keep_original lines, its meaning in English, for the subtitles (for a well-known quotation,
  a faithful, well-known rendering). Empty for other lines.
- `note`: short note for the human reviewer: the source of a quotation, a word you were unsure about and
  how you read it, names. Write notes in English. Empty if nothing to say.

Line rules:
- A line is one or two full sentences, usually 4 to 16 seconds long; never longer than 25 seconds.
- End lines at sentence ends, preferably at a `‖` silence.
- One speaker per line: a line never crosses a speaker change.
- Cover the whole part: the first line starts at the first word, nothing is skipped.
- Skip only song lyrics, channel jingles and similar non-speech; say so in a note of the next line.

Content rules:
{{CONTENT_RULES}}

{{REFERENCE}}

TRANSCRIPT (part {{PART}} of {{PARTS}}):
{{TRANSCRIPT}}
