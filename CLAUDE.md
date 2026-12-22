# Bori Baba: instructions for Claude

This repo turns an idea into a finished vertical reel (1080x1920 MP4, Instagram first) for
**Bori Baba**, Naresh's faceless Hindi Instagram character: a hooded man in old jute grain sacks
with a rusty padlock on a rope, sitting by a lantern in a dark smoky room, giving short,
deadpan, **sarcastic and funny** "pravachans" about everyday people. Bori Baba is AI-made
(AI image + AI voice); his face stays in the hood's shadow. Naresh should never have to
re-explain this: when he sends a prompt (a topic, a situation, a follower's question), write the
script, and once he has approved it and sent the audio, make the video.

## Hard rules (Naresh, Dec 2026)
- **No religion, ever.** Bori Baba has no religion and never speaks about it: no gods, rituals,
  scriptures, prayers, festivals' religious side, sadhus, gurus or real godmen. If a follower
  asks a religious question, he dodges in character ("Upar wale ka department alag hai, Baba
  sirf neeche walon ki bewakoofi sambhalta hai") and moves on.
- **He mocks behaviour, not groups.** Targets: rishtedaar, office politics, bosses, greed, ego,
  show-off, relationships, money habits, social hypocrisy, phone addiction. Never caste,
  religion, region, gender, body, disability, politics or real named people.
- **Baba never sells anything himself** (no merch, no products): a baba who sells gets called
  "dhongi". Any brand collaboration later is a disclosed, self-aware joke, and never health,
  wellness, astrology or money advice with "baba says it works" authority (ASCI treats an
  AI-made authority figure endorsing claims as not allowed, even with a label).
- **AI labels.** The account carries Instagram's **"AI-generated profile"** label (since Sep 2026
  Instagram cuts the reach of unlabeled accounts that feature an AI-generated person; labeled ones
  aren't penalised), and every reel gets the post-level AI label (Baba's voice and picture are
  realistic AI: unlabeled realistic AI content loses recommendations, Dec 2026). Paid posts also
  need the ASCI ad label.
- **ElevenLabs: voice, and now video too** (Naresh, 21 Dec 2026: "use ElevenLabs credits for Baba
  videos"). Voice = text-to-speech in Baba's locked voice (below); no new voice design or cloning
  unless Naresh asks. Video = the
  talking-photo model **HeyGen Avatar 6 Turbo** (`heygen-avatar6-turbo`, ElevenLabs connector):
  master image (mouth visible) + the reel's voice -> a talking, moving Baba. Always run
  `estimate_only` first and get Naresh's OK on the credits before generating; never re-run to
  retry (each run is charged). Measured 21 Dec 2026 on the Creator plan (122,296 credits/month):
  the estimate quoted 3,030 credits for an 11 s test but the real charge was 1,515 (~138 credits
  per second of video), so a 30 s reel costs about 4,350 credits (video ~4,150 + voice ~200) and
  a 45 s reel about 6,500: ~28 reels of 30 s or ~18 of 45 s a month. OmniHuman 1.5 (720p) is ~3x
  the price. Second test (21 Dec 2026, new master with the stick, 8.4 s): estimate 2,727, real
  charge 1,363 (~160 credits/s), so budget 140-165 credits per second of video. That test
  passed: the stick stays straight, lips move with the words and close in the echo tail,
  padlock/sandals/hood hold. The avatar clip comes back 1088x1190 at 25 fps (near-square), so
  every reel needs vertical 1080x1920 framing in post (never crop the sides: the stick and
  lantern sit at the edges). Sound effects (`eleven_text_to_sound_v3`) ~28 credits each; a 30 s music track
  (`eleven_music_v2_5`) ~825. **Downloads work now** (Naresh allowed elevenlabsusercontent.com,
  21 Dec 2026): pull every clip/voice yourself with `curl` from the `download_url` that
  `creative_get_flow_run_status` returns; never ask him to download and send.
  **Baba's voice is locked** (Naresh, 21 Dec 2026) in `brand/voice.yaml`: the designed voice
  "Bori Baba - draft 3 (rough)" (`Rl5T5Vuf12MojNsdXO3c`) on `eleven_v3`, default settings, **no
  audio tags** (shouting/angry/deep-voice/sarcastic/chuckle tags changed the voice or made it
  unserious; eleven_v4 and stability 0 make it drift), "…" only at natural breath points, **one
  take only** (Naresh, 22 Dec 2026: "again you gave me four audio samples… don't waste credits"),
  and the "hall" echo (distance 0.2) on it **before Naresh hears it**: the echo is part of Baba's
  sound (a dry take confused him, 21 Dec 2026). Apply the echo locally with `engine/hall.py`
  (ElevenLabs' hall measured as `brand/hall_ir.npy`), never with an audio-effects node: that card
  also plays the dry take. Send him the finished MP3 with SendUserFile. A laugh or scoff (he wants a
  mild 2-3 s scoff-laugh, not a written "हुँह") is recorded on its own small node with the last line
  as context and joined after the take's last word, so the tag can't change the spoken voice
  (`brand/voice.yaml` -> `nonverbal`).
  `brand/voice_reference.mp3` is the locked sound. The effected take he picks is the audio for the
  avatar video. **Never audition other voices again** (Naresh, 22 Dec 2026: "I need this voice only…
  I have already said to lock this voice"; he tried 5 library voices and kept this one). To make the
  delivery feel human rather than read, change only how the text is written: commas where people
  run on, "…" only where someone would stop to think; reel #2's take 2 ("thought pauses") is the
  style he picked. One round of takes, no extra samples. Drama beyond the voice comes
  from sounds under it (boom, padlock clank, rumble), not from re-recording with tags.
  The still-image engine (`engine/render.py`) remains for captions, sound and the end card, or as
  a free fallback.
- Short-form only (20-45 s). No long videos.

## Writing the script (when Naresh sends a prompt)
- Everyday spoken Hindi, like a voice note to a friend: whole sentences that connect into one
  little story, not a list of separate lines, never bookish/"classroom teacher" Hindi or
  clipped fragments. ये/वो, और, लेकिन. English words people really use (salary, boss,
  increment, EMI, app) stay in English (Latin script in captions).
- 4-7 lines, 20-45 s. Line 1 = hook (the viewer's situation or the follower's question in one
  line). Build the setup, then **the punchline is the last line** (`punch:` on its key word).
  Put `lock:` on the line just before the punchline (Baba "taps" his padlock: clank + glint).
- Tone: **the middle path** (Naresh, 22 Dec 2026): serious delivery, sharp line. Baba is calm,
  slow and serious, never jokes or acts funny; the words carry a sting or a twist, so the viewer
  smiles though he doesn't. About one reel in three may be a purely serious saying (variety),
  never motivational-quote filler; the rest are sharp, sarcastic takes on everyday life (what
  brands buy). Address the viewer as बेटा / बच्चा. Pauses (…) before the punch help the voice.
- Formats: **Baba Ka Pravachan** (`format: pravachan`, optional `hook:` text on top),
  **Baba Se Sawaal** (`format: sawaal`, `question:` card with the follower's question; Baba's
  first line answers it), **Baba Ki Kahaniyan** (`format: kahani`, a 30-45 s story with a
  twist; `music: hum`).
- Before anything is recorded, show Naresh the **full script** (every line, with roughly how
  many seconds it takes) and wait for his OK. If he sends a GPT draft, take its good idea but
  don't copy it; if he says "keep it as it is", keep his words and change only what a rule
  above forces, telling him which words changed and why.
- Then record it in the locked voice (`brand/voice.yaml`): the lines as plain text with "…" at
  natural breath points, plus any phonetic spellings the voice needs (keep correct spelling in
  `say:` for captions). One take, hall echo added locally (`engine/hall.py`), sent as one file.
  (Superseded, 22 Dec 2026: the two-node canvas recipe below showed dry takes too; don't use it.)
  Naresh (21 Dec 2026): **unless he says otherwise, his audio is always Hall, distance 0.2 only**:
  never offer other rooms or effects, and don't present dry takes. To keep the dry card out of
  the chat, build it on the canvas instead of `creative_generate_speech`: two 1-take tts nodes
  (`creative_add_flow_node`, voice/model from `brand/voice.yaml`), each wired to its own hall
  audio-effects node, then `creative_run_flow_nodes` on the **effects nodes only**, with
  generations_count 1: an effects node renders its own upstream tts take, so this shows one echo
  card. Running the tts node too generates and charges the voice twice (tested 21 Dec 2026).
  Wait for the run to finish (one status check) before wiring the echoed take into a video node.

## Making the video (once he sends the audio)
1. Setup (once per session): `pip install -r requirements.txt --break-system-packages`,
   `npm install`; needs ffmpeg and node. `python engine/sounds.py` rebuilds the sound kit
   (also done automatically when a sound is missing).
2. Copy `reels/_template/` to `reels/YYYY-MM-DD-short-slug/`, fill `reel.yaml`, put his MP3 in
   `audio/` (one file → top-level `audio:`; the engine splits it at pauses. Per-line files →
   `audio:` on each line, most accurate).
3. Render: `python engine/render.py reels/<folder> > /tmp/render.log 2>&1` (redirect; never pipe
   into head/tail). Read the log: line timings must match the script (fix a wrong split with
   `start:`/`end:` on the line), it must say `lip sync: Rhubarb phonemes`, mouth pace 3-8
   changes/s, and no WARNING. `--preview` renders half size for a quick look.
4. QA: read `output/<folder>_check.jpg` (one frame per line + end card): captions readable and
   not covering the mouth, right shot per line, hook/question card visible on line 1. Read
   `output/<folder>_lips.jpg`: the mouth must visibly open and close while he speaks. Grab the
   last second of the MP4 to confirm the end card.
5. Deliver: send the MP4 with SendUserFile and a 2-3 line note (pronunciation or timing to fix),
   plus the post caption (hook line + 3-5 hashtags) and a reminder to turn on the AI label.
6. Save: commit the reel folder (reel.yaml + audio; `output/` is not committed) and push to `main`.

## Finishing an avatar clip (engine/compose.py, the main path since 21 Dec 2026)
**Quality bar:** `reels/2026-12-21-lion-sheep` (Naresh approved it as the first finished reel,
22 Dec 2026: "very good, first video is done"). What stays the same in every reel: Baba himself
(`character/prompt.md` and the references), his voice, the captions, the corner mark, the end
card, the trim and the sound balance (voice untouched, background low, -16 LUFS).
**What changes every reel** (Naresh, 22 Dec 2026: "not every time there will be the same
background and lightning; character remains same but background places and his pose differ in
each video"): the place and his pose. Make a new scene image per reel (step 1) with Baba in the
pose that fits the line (sitting, standing, walking with the stick, leaning...), checked against
`character/prompt.md`. Scene effects follow that scene, never copied from the lion reel: lightning
only in a storm, the lantern flame only where there is a lantern (`lantern: false` otherwise), a
music track that fits the place. Since only Baba moves in the avatar clip, plan for every place
what must move (water, fire, leaves, mist, rain) and either choose a moment where it can be still
or add gentle motion in post the way the sky and lantern are done; say how in the reel's `notes`.
Start from `reels/_template_avatar/reel.yaml`.
1. Scene: the master as reference in an image model (Nano Banana 3, 9:16, 2K: real charge about
   230 credits, half the estimate), then check it against `character/prompt.md`. A 9:16 image
   gives a 9:16 clip. Talking video: `heygen-avatar6-turbo` from that image + the echoed voice.
2. Download the clip yourself (download_url, see above). Reel folder `reels/YYYY-MM-DD-slug/` with
   `kind: avatar` reel.yaml (see the docstring in engine/compose.py), `clip.mp4`, and
   `words.json` = the ElevenLabs word timings of the voice generation (from
   `creative_get_flow_run_status` media[].words; the engine re-aligns them to the clip audio).
3. `python engine/compose.py reels/<folder> > /tmp/compose.log 2>&1` -> output/<folder>.mp4 +
   _check.jpg: vertical framing, optional storm intro (held first frame, lightning, synthesised
   thunder), word-by-word captions, the name, music from `brand/music/library` (Naresh's
   Pixabay tracks, see brand/music/LICENSES.md) **low under the voice and up in the gaps**
   (theme `avatar` levels are relative to Baba's voice), mastered to about -14 LUFS.
   Lightning = the Eka Files storm sound (Pixabay 237994, `brand/sfx/library`, crack lined up
   with each flash). Naresh, 21 Dec 2026: every background sound stays low, the dialogue must
   always be clearly heard (measured: storm intro ~5 dB under his speech, music bed ~9 dB under).
   Naresh, 22 Dec 2026: no "बोरी बाबा" name on the video (theme `avatar.show_name: false`); `trim: true`
   cuts the reel to the dialogue (starts on the first word, ends 0.35 s after the last, echo faded),
   no pause before or after; at most 2 lightning strikes (`flashes:`), placed in the pauses.
   A strike inside the dialogue must land its crack in a real pause between words (check
   words.json for gaps): only the words duck it, so the crack is heard (~6 dB under his voice)
   and the roll stays ~13 dB under the next words (theme `strike_db`, `strike_duck`; Naresh,
   22 Dec 2026: the bridged ducking had made the strikes silent).
   The lantern flame moves softly on its own (`engine/lantern.py`, theme `avatar.lantern`): small
   sway from the wick, a little height and brightness flicker, wire guard kept still.
   Loudness (Naresh, 22 Dec 2026: "too loud ... without changing the voice at all"): his voice goes
   in untouched (no compressor, peaks pass under the -1.5 dBFS ceiling) and avatar reels are
   mastered to -16 LUFS (theme `avatar.loudness`), not -14. He checked -16 on his phone and it's
   fine (Reels guides give -14 to -16 LUFS, peaks under -1 dBTP); the "too loud" came from the
   old voice compressor, so never squeeze the voice to make it louder.
   `end_strike: true` (Naresh, 22 Dec 2026: "add one lightning strike at last when he finishes"):
   a strike 0.2 s after the last word, its roll ~8 dB under his voice, and the reel runs on 2.5 s
   after the last word while the roll fades out (the end card, once made, follows it).
   **Branding** (Naresh, 22 Dec 2026: "bori baba branding must be visible in video"): his Instagram
   DP is the logo (`brand/logo/dp_original.png`; `python brand/logo/make_assets.py` cuts
   `dp_round.png`, `wordmark.png` and the corner mark `watermark.png` from it, nothing redrawn).
   Every avatar reel carries the corner mark: his gold BORI BABA lettering alone, no photo,
   ~26 px tall, right at the top-right corner (48 px from the right, 60 px from the top; Naresh,
   22 Dec 2026: "exact near corner", "text is enough"). `end_card: true` adds the signature end
   card (theme `avatar.end_card`): the frame dims, his round logo with a thin gold ring comes in
   on a smooth sound (`bloom`: a soft swell into a warm low chord, synthesised in engine/sounds.py;
   Naresh, 22 Dec 2026: the clank "should be smooth"), then his tagline "For those who seek /
   unfiltered wisdom" (no full stop, second line gold, small) and his handle @bori.baba (his own
   words; don't swap in other lines). Before the card the closing strike's rumble and the music
   fade out smoothly, so no thunder burst or music beat lands on it (check the ending's loudness
   in 50 ms steps: no jump over ~3 dB once the card starts). Corner mark ~24 px tall (one point
   smaller than 26, Naresh 22 Dec 2026);
   2.8 s, starting 1 s after his last word when there's a closing strike. YAML: never name a
   switch `on:` (YAML reads it as true); use `show:`.
   **Removing a word** (Naresh, 22 Dec 2026: "remove that word beta smoothly"): `cuts: [[a, b]]` in
   reel.yaml (clip seconds, engine/cut.py) drops that stretch of picture and voice, hides the jump
   with a 5-frame optical-flow morph and joins the voice with a 40 ms crossfade; later words and
   flashes move earlier. Pick a and b from the voice itself, in dips (a stop closure like the "ब"
   before बेटा, the end of the word's last vowel), never from words.json: ElevenLabs' word times can
   be off by ~0.4 s in Hindi (the lion take's इसलिए was timed at 12.54 s but starts at 12.93 s).
   Give the word before the punctuation of the removed one ("इसलिए,"). A strike's roll stays under
   the bridged speech envelope after its crack, so it can't pop up in a new pause, and the music
   leaves with the closing strike.
   **Reel 2 additions** (22 Dec 2026): `hook:` puts the opening question as one big gold line from
   the very first frame (also the cover) until his first sentence ends, just under the Reels header
   and above his hood (never over his face; two lines at y 470 covered it). `hold_after: 1.6` keeps
   a moment after his last word (his small smile) before the end card. Word timings: ElevenLabs
   starts some words inside the pause before them (~0.2 s early); check the dry take (download it)
   for real pauses and move any word that starts inside one to the pause's end. The avatar clip
   can pass GitHub's 100 MB limit, so `reels/*/clip.mp4` isn't committed: reel.yaml names the
   generation to re-download.
   **Reel 3 additions** (22 Dec 2026): a laugh or scoff at the end is an entry in words.json with
   `"nocap": true` (start/end measured on the voice): it counts as speech for the trim, the music
   ducking and the end card, but gets no caption. `engine/steady.py` (`steady_head:` in reel.yaml)
   can hold back quick head sway in post; not yet approved by Naresh, so use it only when he asks.
   A motion prompt asking for an almost still head cut head speed only ~25% (41 -> 31 px/s).
   Motion prompt that worked (lion reel): head slightly down at first, slowly rises while he speaks,
   one small slow left-hand gesture midway, then back to the calm pose; static camera.
4. QA the check sheet (captions off the mouth, sky flash only in the sky), then deliver as below.
- **Nothing painted may look frozen** (Naresh, 21 Dec 2026: a still lightning bolt "does not look
  realistic at all"). The avatar model animates only Baba. So: mostly choose scenes where nothing
  should move (dark room, cave, still foggy night, calm clouds), and never ask the image model for
  a visible bolt. For a storm, set `living_sky: true` (engine/sky.py): a painted bolt is hidden
  between flashes and shown only during them, the clouds light up on each flash and drift
  slowly, Baba's outline (hood opening included) is never touched. A real moving background
  (AI video plate + Baba cut out) only for special reels, with Naresh's OK on the credits.

## The look (locked in `brand/theme.yaml`, art in `character/`)
- `character/master.png` is the locked Baba image; `character/baba.yaml` holds the measured
  mouth, padlock, lantern, floor, figure outline, neck, head and hand positions. The seven
  lip-sync mouth shapes are made from the master itself by `engine/mouths.py` (jaw drop + dark
  mouth in the beard). If the master is ever replaced, re-measure every coordinate and check
  `python engine/preview.py`.
- **Footwear: padlock sandals** (Naresh, 21 Dec 2026): old dark-brown leather sandals with a
  rusty keyhole plate on the instep strap. `character/prompt.md` is the locked character prompt
  and the checklist for every new angle or scene image; check each one against the references.
- **Official references locked** (Naresh, 21 Dec 2026): `character/avatar_master.png` (seated,
  knees up, walking stick in right hand, fist-sized squarish padlock, padlock sandals) is the image
  for every avatar video (toned down to the sheet's natural colours, Naresh 21 Dec 2026; the
  bright original is `refs/avatar_master_bright.png`; uploaded to ElevenLabs as node
  `ZsQdZwi9Ma5wvWBZCIu6` on flow `L9Cy0ZgUbSM6h5l13MiF`, reuse it there); `character/refs/sheet_official.png` (the one character sheet) and
  `character/refs/sandals_closeup.png` go with it as references for scene images. Never mix in
  other sheets: they disagree on padlock and sandals. `character/master.png` (old, barefoot) is
  only for the still-image engine until baba.yaml is re-measured on the new master.
- **Hood over the mouth** (Naresh, 21 Dec 2026): the hood's frayed edge is pulled down over the
  upper lip (`cover:` in baba.yaml, `mouths.apply_cover`), so only part of the lower lip and the
  beard show; the jaw moving under the cloth sells the lip sync. Keep it on.
- **He moves while sitting** (Naresh, 21 Dec 2026; `engine/motion.py`, sizes in theme.yaml ->
  `motion`): slow body sway, breathing, head tilt to a different side each line (straight on the
  punchline), head bob with the voice, a nod on the padlock line and the punchline, hand taps on
  the knees on the beats of speech, the right hand lifting on the padlock line and both hands on
  the punchline. The medium shot shows the hands; the close shot doesn't.
- Shots: `wide` (whole Baba + lantern), `medium` (default), `close` (face + padlock, used for
  punchlines). Hard cuts on new lines, slow push-in, breathing, drifting smoke, flickering
  lantern, dust, grain, vignette.
- Captions: Anek Devanagari, cream with dark outline, the spoken word in jute gold, 1-4 words at
  a time, kept above Instagram's bottom UI. Small "बोरी बाबा" name at the top of every frame.
- End card (still engine): "बोरी बाबा" / "फ़ॉलो करो, ज्ञान फ़्री है" / "बाबा कुछ नहीं बेचते". Avatar reels
  use the signature end card with his logo instead (see "Finishing an avatar clip").
- Reels carry content only; the engine rejects styling keys in reel.yaml. Change theme.yaml only
  when Naresh asks for a new look: bump `version`, run `python engine/preview.py` and show him
  `output/preview_theme.png`.
- Sound: own synthesised kit (`engine/sounds.py`, no licences): music `drone` (default), `hum`
  (stories), `none`; effects `boom` (punch), `clank` (padlock, end card), `whoosh`, `ting`.
  Mixed with ducking, mastered to about -14 LUFS.

## Known limits
- Movement is a warp of one still image: small lifts, tilts and nods only. Big gestures
  (pointing, raising a hand to the padlock, turning the head) would need a new image per pose or
  AI video. Lip sync is phoneme-based on the jaw under the hood. Rhubarb runs without dialog text because
  its word list is English.
- Caption word timing is estimated from pauses; per-line audio files make it tighter.
- `reels/2026-12-21-demo-salary` uses a robotic espeak-ng test voice only to show the look.
