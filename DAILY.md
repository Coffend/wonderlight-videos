# Daily Whyzzle Short: how to make one

Whyzzle is a faceless YouTube Shorts channel: 30–40 s animated explainers in a **low-poly 3D style**
with a playful female narrator, word-by-word captions and upbeat music. The owner wants it fully
hands-off, so each run must finish on its own and only post something good.

**Template to copy:** `shorts/2026-12-15-why-do-volcanoes-erupt/` (script.json + scenes.py).
The flamingo and sky-blue folders are the OLD flat 2D style; don't imitate them.

## Steps

0. **Queued Short first.** If a `videos/*.json` has `"queued_for": "<today>"` (America/Chicago date) and
   `"posted": false`, post it: `git commit --allow-empty -m "Post Short: <slug>"`, push, tell the owner
   which Short went up, and stop.
   Otherwise, if `topics.md` already has a row with today's date, a Short was already made today:
   stop, post nothing, send no message.
1. `sh pipeline/setup.sh` (installs the narrator voice; the 3D renderer compiles itself on first use).
2. Read `topics.md`. Pick a NEW topic. Rotate series so the same series never runs two days in a row:
   how-it-works, history, money, nature, space, body (see `SERIES` in `pipeline/lib.py`).
3. Fact-check the core claims with web search. Only settled, well-documented facts. Skip myths
   (or make the Short about busting the myth).
4. Slug `YYYY-MM-DD-short-kebab-title` (today, America/Chicago). Folder `shorts/<slug>/`.
5. `script.json` — 6–7 scenes, each a list of [caption, spoken] chunks:
   - scene 0: hook question, caption "" (the title card shows it). e.g. "Ever wondered why…?"
   - 4–5 explanation scenes. Tone: warm, playful, a little excited ("Here's the fun part!",
     "gooey, glowing magma", "grow, and grow, and GROW!"). Short sentences. No clickbait lies.
   - last scene: caption "", spoken "Follow Whyzzle, for something new every day!"
   - optional `"hold": {"5": 1.5}` adds seconds after a scene's narration (let a big moment land).
   Target 28–40 s total.
6. `scenes.py`: `from lib import *`, `from lib3d import *`, `MOOD = 'upbeat'`, `build(TM)` returning
   one function per scene; last scene = a 3D end card like the volcano's `s6`.
   Use `header(fr, SERIES[...]['label'])` and `kinetic_captions(fr, t, TM[i])` on every shot.
   Build everything from `lib3d` meshes (icosphere, rock, box, lathe, cone, cylinder, grid, tree,
   palm, bush, cloud, far_island, star4) and draw with `render()`. Fill backgrounds:
   `sun_sky`, clouds, distant islands/hills, `birds_2d`, `motes` (embers, dust, bubbles), a floor
   or table under objects so they cast shadows. Vary colors, settings and camera angles day to day
   (YouTube demonetizes repetitive, templated content).

## Quality rules (the owner checks these closely)

- **No sliding or drifting.** Cameras either hold still, push straight in/out slowly, or move
  smoothly on purpose. Never orbit around a scene where parts must line up.
- **Things that connect must actually connect.** Build related parts on a shared plane/axis
  (e.g. the volcano cutaway: ground + half-volcano sliced at z = 0, magma pipe on that plane going
  from the chamber exactly into the crater). Nothing floats, nothing pokes through or clips.
- **Real-world shapes behave like real objects** (a label wraps around a bottle; a person stands
  on the ground with feet planted).
- Keep the "HOW IT WORKS"-style header (y < 200) clear, and keep the main action out of the
  caption band around y 1400–1560.
- Shots that continue the same view: list them in `SAME_VIEW = {i}` so there's no zoom-punch cut.
- `casts=False` for the sea, floating bubbles/particles and anything that shouldn't throw shadows.
- Smoke, steam and ash use `smoke_column()`/`puff()` (soft, see-through), never solid meshes.
- Big payoff text ("BOOM!") goes in the caption band, never on top of the action it announces.
- Callout labels get a leader line to what they name and stay fully on screen.
- Bubbles/fizz inside a container stay inside its silhouette (see the volcano Short's soda bottle).
- Facts: say "some" when it's only sometimes true (e.g. *some* volcanoes explode; others ooze).
- Don't use whole-frame zoom/whip transitions (they move the header); just cut, and keep motion inside shots.
- Floors/tables must sit fully in front of the camera (no vertex behind it, corners not far off-screen), or `render()` silently drops them and everything on them floats; check that the floor actually shows in stills.
- Big landscapes (a 100+ unit ground grid) and scattered trees: `casts=False`, or the shadow map stretches over the whole world and every shadow turns blocky; keep background objects (extra balloons, clouds) fully in frame or fully out, and never overlapping the hero.
- Tabletops/floors: split long faces into short segments (~0.8 units) and keep any underlay well below the top and past the back edge; long 2-triangle faces make seams wedge open (depth interpolation error). Contact-sheet thumbnails also fake V-gaps, so confirm on full-size frames.
- Nothing may fall or move through other parts (e.g. coins dropping through a scale beam or its strings); pop items into place, or plan a path that stays clear.
- Raised features (goosebumps, mounds) sit centred on what makes them (each hair exits the peak of its bump); a connector like a muscle overlaps slightly into both parts it joins and tucks behind the part it grabs.
- Orbit/phase diagrams: drive the body's position and any counter/label from ONE variable, and check the geometry (new Moon sits between Earth and Sun; lit side always faces the Sun); animate phases continuously, no holds-then-snaps.
- Two-line callouts ("pars minuta prima" + "= MINUTE"): start the leader line below the whole label block so it never strikes through the text, and keep pointer hands/targets visually apart (don't let two named hands overlap).
- Tall tapered lathes (trunks) and long rods: `Mesh.orient()` uses the whole-mesh centroid and can flip side faces inside-out; orient lathe faces radially and split long rods into short rings (~0.35 units). A branch meeting a trunk gets a bark collar/knot so the joint doesn't read as a cut plank.
- Stems hanging from a sloped/tapered twig: compute the twig's real y AND z at the attach point and start the stem just below the twig's centre (thinner than the twig), or it pokes through the top or sits in front.
- See-through liquids/glass: render the liquid as a separate layer and blend it only where it is front-most (mask render with submerged solids in black), so floating items above the surface stay untinted; draw the table first and its contact shadow after it, or the table render covers the shadow. Iceberg-style "90% underwater" visuals must actually show only a small tip above the waterline.

- Lathe caps sit at the profile's ends: a ring/annulus profile that starts at an inner rim (a hole) needs `cap_bottom=False` or the cap seals the hole; faces sharing one plane (hub and arms of equal thickness) z-fight, so make one part slightly thicker; a pop-in object's contact shadow appears only with the object.
- Callout leader lines start beside the label (right edge when the target is to the side), never running through the letters; caption groups that split a phrase ("an old | nail") can be hand-set in scenes.py by overriding `lib._groups` for that chunk (see the Mars Short).

7. `python3 pipeline/voice.py shorts/<slug>`, then stills:
   `python3 pipeline/render.py shorts/<slug> still 0:2 1:3 ...` — LOOK at them (Read the PNGs).
   Fix every rule above, then `python3 pipeline/render.py shorts/<slug>` → `videos/<slug>.mp4` (~5 min).

## Review gate (required before posting; the owner asked for this)

R1. `python3 pipeline/review.py videos/<slug>.mp4` — automatic checks (sudden jumps, flicker, black
    frames, loudness, clipping, silences) + contact sheets in `/tmp/review/<slug>/`.
    Fix every item in `problems` and re-render until it is empty.
R2. Start THREE independent reviewers in parallel with the Agent tool (they must not be you: fresh
    agents that never saw how the video was made). Give each the paths and its checklist, and ask for
    ONLY JSON `{"verdict": "pass"|"fix", "issues": [{"t", "severity": "blocker"|"minor", "what", "suggested_fix"}]}`:
    - **Visual reviewer** — sheet_*.png and cut_*.png (and full-size frames via ffmpeg): clipping,
      floating, parts not lining up, things cut off at edges or covering the header, action hidden by
      captions/big text, jumps/slides/flicker between consecutive frames, broken shapes, smoke that
      looks solid, empty/cluttered shots, anything that reads as "cheap AI video".
    - **Text reviewer** — same frames + script.json + timing.json + videos/<slug>.json: spelling,
      captions match the script, readability on every background, natural word groups, labels,
      title/description/tags.
    - **Facts & audio reviewer** — web-search every claim (USGS/NASA/universities/encyclopedias),
      measure audio with ffmpeg (≈ -14 LUFS, voice 8–15 dB over music, no clipping/dead air),
      script tone (warm, playful, natural, not cringe).
R3. Fix every **blocker** and every minor issue that is cheap to fix. Re-render, re-run R1, then run
    ONE fresh visual+text reviewer on the new video. Repeat at most 3 rounds.
R4. Post only when R1 is clean and the last reviewers report no blockers. If blockers remain after
    3 rounds, do NOT post: push the work without the "Post Short" message and send the owner a short
    note listing what's still wrong.
R5. Add any lesson learned to the Quality rules above (one line), so it doesn't happen again.

8. `videos/<slug>.json`: `{"title": "... #shorts" (≤ 90 chars, 1 emoji ok), "description": 2 sentences
   + "New Short every day. Stay curious. ✨" + 3–5 hashtags incl. #whyzzle, "tags": [5–8],
   "video": "videos/<slug>.mp4", "posted": false}`
9. Add a row to `topics.md`.
10. Commit everything with the message EXACTLY `Post Short: <slug>` and push to `main`. That commit
    tells the Zapier workflow to upload it. Never use that message for anything else, and never
    push two Post Short commits for the same slug.

## Never make videos about
Real living people, news/current events, politics, elections, religion, wars, crime, medical
advice, drugs, anything sexual, violent or frightening, or anything aimed at kids specifically.
Settled science, nature, space, money basics, inventions, everyday objects, and light, quirky
history (where words, foods or customs came from) are all good.
