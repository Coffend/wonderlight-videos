# Daily Whyzzle Short: how to make one

Whyzzle is a faceless YouTube Shorts channel (channel name: Whyzzle): short animated explainers
with a friendly AI narrator. The owner wants it hands-off, so each run must finish on its own.

## Steps

0. If `topics.md` already has a row with today's date (America/Chicago), a Short was already made
   today: stop, post nothing, and send no message.
1. `sh pipeline/setup.sh` (installs the narrator voice).
2. Read `topics.md`. Pick a NEW topic. Rotate series so the same series never runs two days in a row:
   how-it-works, history, money, nature, space, body (see `SERIES` in `pipeline/lib.py`).
3. Fact-check the core claims with web search before writing. Only use settled, well-documented facts.
   If a "fun fact" is disputed or a myth, either skip it or make the Short about the myth.
4. Slug: `YYYY-MM-DD-short-kebab-title` (today's date, America/Chicago). Folder `shorts/<slug>/`.
5. Write `shorts/<slug>/script.json` (see the flamingo example). 6–7 scenes:
   - scene 0: the hook question (caption "" — the title card shows it), spoken in under 3 s
   - 4–5 explanation scenes, each 1–2 caption chunks of [caption text, spoken text]
   - last scene: caption "", spoken "Follow Whyzzle, for something new every day." (the narrator
     helper fixes the pronunciation of "Whyzzle" automatically; don't say the name anywhere else)
   Target 28–45 s total. Plain, warm, curious tone. No clickbait lies.
6. Write `shorts/<slug>/scenes.py`: `from lib import *`, `MOOD`, and `build(TM)` returning one
   function per scene. Use `header(fr, SERIES[...]['label'])`, `captions_for(fr, t, TM[i])`
   and `end_card(t, BG)` for the last scene. Draw a real illustration for every scene with cv2
   shapes: big, simple, colorful, centered in y 300–1250. Keep y 1440–1650 clear for captions and
   nothing important above y 200 or below y 1700. Vary layout, colors and motion from day to day so
   videos never look templated (YouTube demonetizes repetitive/mass-produced content).
7. `python3 pipeline/voice.py shorts/<slug>` then check stills:
   `python3 pipeline/render.py shorts/<slug> still 0:2 1:3 ...` and LOOK at them (Read the PNGs).
   Fix overlaps, off-screen drawings, unreadable text, floating figures. Then
   `python3 pipeline/render.py shorts/<slug>` → `videos/<slug>.mp4`.
8. Write `videos/<slug>.json`:
   `{"title": "... #shorts" (≤ 90 chars, 1 emoji ok), "description": 2 sentences + "New Short every day. Stay curious. ✨" + 3–5 hashtags incl. #whyzzle, "tags": [5–8], "video": "videos/<slug>.mp4", "posted": false}`
9. Add a row to `topics.md`.
10. Commit everything with the message EXACTLY `Post Short: <slug>` and push to `main`.
    That commit is what tells the Zapier workflow to upload it. Never use that message for
    anything else, and never push two Post Short commits for the same slug.

## Never make videos about
Real living people, news/current events, politics, elections, religion, wars, crime, medical
advice, drugs, anything sexual, violent or frightening, or anything aimed at kids specifically.
Settled science, nature, space, money basics, inventions, everyday objects, and light, quirky
history (e.g. where words, foods, or customs came from) are all good.
