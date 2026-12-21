# बोरी बाबा — Bori Baba reel studio

Turns a Bori Baba script + ElevenLabs voice into a finished vertical reel (1080x1920 MP4):
Baba's mouth lip-synced to the voice, slow camera moves, breathing, smoke, a flickering lantern,
Hindi word-by-word captions, a hook or a follower's question card, punchline boom, padlock
clank, and the end card. No video-generation credits; everything renders in about a minute.

## How Naresh uses it
Start a chat with Claude, attach this repo, and send a prompt (a topic, a situation, or a
follower's question). Claude writes the script and shows it to you. After your OK, record it in
ElevenLabs (one take), send the MP3, and Claude renders, checks and sends back the reel.
`CLAUDE.md` holds the full rules.

## Run it manually
```
pip install -r requirements.txt --break-system-packages
npm install
python engine/render.py reels/2026-12-21-demo-salary            # -> output/<reel>.mp4 + QA sheets
python engine/render.py reels/2026-12-21-demo-salary --preview  # half size, faster
python engine/preview.py                                         # stills of the locked look
python engine/sounds.py                                          # rebuild the sound kit
```
Needs Python 3.10+, Node 18+ and ffmpeg.

## Folders
- `character/` — locked Baba image (`master.png`) and its measurements (`baba.yaml`)
- `brand/theme.yaml` — the locked look: shots, captions, colours, end card, sound levels
- `brand/fonts/` — Anek Devanagari (SIL Open Font License, `OFL.txt`)
- `engine/` — `render.py` (the reel), `mouths.py` (lip-sync mouths from the photo),
  `timing.py` + `lipsync.mjs` (Rhubarb phonemes, from BrightDose Studio), `sounds.py`, `preview.py`
- `reels/` — one folder per reel (`reel.yaml` + `audio/`); `_template/` to start a new one
- `output/` — rendered videos and QA sheets (not committed)

Music and sound effects are synthesised by `engine/sounds.py` (our own, no licences needed).
