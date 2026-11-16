You are preparing a talk for dubbing from {{SRC_LANG_NAME}} into {{TGT_LANG_NAME}}.

Below is the automatic transcript of one part of the talk. Each word has its start time in seconds in
square brackets. `‖` marks a silence longer than 0.7 s. The transcript comes from speech recognition, so
it has misheard words, missing punctuation and broken sentences. A reference text (human captions or the
video description, sometimes an edited written version of the talk) is given when one exists.

Split this part into dubbing lines and give, for each line:

- `start`: the start time of the line's first word, copied exactly from the transcript.
- `src`: the clean {{SRC_LANG_NAME}} text of the line. Fix misheard words using the reference text and
  the context, add punctuation, keep the speaker's own words and repetitions (do not copy the edited
  written version where it differs from what he actually says). Keep everything he says, in order.
- `keep_original`: true only for a line that is entirely a quotation in another language that must stay
  in the speaker's own voice: Arabic Qur'an verses, hadith, duas and prayers in Arabic. Put such a
  quotation in its own line, even if it is short. Arabic words used inside a {{SRC_LANG_NAME}} sentence
  do not make the line keep_original.
- `subtitle`: for keep_original lines, the meaning in {{TGT_LANG_NAME}} for the subtitles (for a verse
  or hadith, a faithful, well-known rendering). Empty for other lines.
- `note`: short note for the human reviewer: the source of a quotation (sura:verse, hadith collection),
  a word you were unsure about and how you read it, names. Write notes in English. Empty if nothing to say.

Line rules:
- A line is one or two full sentences, usually 4 to 16 seconds long; never longer than 25 seconds.
- End lines at sentence ends, preferably at a `‖` silence.
- Cover the whole part: the first line starts at the first word, nothing is skipped.
- Skip only intro/outro music lyrics, channel jingles or another speaker's announcements; say so in a note
  of the next line.

{{REFERENCE}}

TRANSCRIPT (part {{PART}} of {{PARTS}}):
{{TRANSCRIPT}}
