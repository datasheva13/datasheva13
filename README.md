# Moto Shorts

Turns raw GoPro off-road POV footage into cinematic, raw-sound shorts, every day.

**What it does (once a day, when you start your computer)**
1. Cleans up: posted videos older than 7 days, and downloaded/working files older than 30 days (videos waiting for review are never deleted).
2. Downloads rides from your **whole** GoPro Cloud library, half newest and half random older ones, so old footage gets used (or picks up files you drop in `inbox`).
3. Skips anything that isn't a motorcycle ride (mountain biking etc.) and moments where no part of the bike is visible (Claude checks a few frames per video, about $0.02 each).
4. Finds the best moments by exhaust sound, color, scenery and GPS, and alternates between rides. One video can give many shorts.
5. Makes **2 shorts a day** as seamless loops, attention first: each moment is chosen so its best part (the strongest exhaust + view) opens the short. The rest follows, then a soft blend jumps back to the start at the point where sound and picture match best, so the replay joins up. Every platform gets the 9:16 blurred-background layout and a natural cinematic grade.
6. Claude writes **5 hooks**, a title, a description, 3 hashtags and **5 thumbnail words** for every video, never repeating earlier ones.
7. Picks a color look per video automatically (you can change it): **Moody, Vibrant, Natural, Golden, Cold steel**. Every look includes a subtle "bike clarity" pass that lifts and sharpens the bottom of the frame, where the bike is.

**Long videos (only when you ask):** press **Build long video** and pick a ride day. Each one tells one ride: footage from a single day and place in the order you rode it, opened by a few seconds of the day's best moment.

**Dashboard:** click a hook to put it on the video (or type your own), click a thumbnail word, preview the 5 looks and drag the strength slider (the picture updates live), use **✂ Cut / edit** to remove any parts (start, end or middle), then **Approve** (moves to POSTED for 7 days, then deleted) or **Reject** (deleted, never suggested again). Use **Upload** for any video: *Short* (blur + grade + all exports), *Long* (grade, 4K 16:9) or *Keep original format* (grade only). Uploads can be cut and re-graded like everything else.

**Exports:** YouTube 4K (2160×3840 shorts / 3840×2160 long), 10-bit HEVC ~100 Mbps · Instagram/TikTok 1080×1920 high bitrate · no watermarks.

---

## Setup (Windows, about 20 minutes, once)

### 1. Get the code
On GitHub open this repository → switch to branch `claude/motorcycle-pov-video-pipeline-kyhfk8` → **Code → Download ZIP**. Unzip it somewhere with space, e.g. `D:\MotoShorts`.

### 2. Run the installer
Open the folder, click the address bar, type `powershell`, press Enter. Then run:
```
powershell -ExecutionPolicy Bypass -File scripts\setup_windows.ps1
```
It installs Python, FFmpeg (with NVIDIA GPU encoding) and everything else. If it says *"close this window and run again"*, do exactly that (happens up to twice).

### 3. Add your keys (`.env` file in the folder, open with Notepad)
- **ANTHROPIC_API_KEY** (captions): sign up at console.anthropic.com → *API Keys* → *Create key* → paste it after `ANTHROPIC_API_KEY=`. Cost: a few cents a day.
- **GOPRO_ACCESS_TOKEN** (GoPro Cloud):
  1. In Chrome, go to **gopro.com/media-library** and sign in.
  2. Press **F12** → tab **Application** → left side **Cookies → https://gopro.com**.
  3. Find **gp_access_token**, double-click its *Value*, copy, and paste it after `GOPRO_ACCESS_TOKEN=`.
  
  This token expires every so often. When it does, the dashboard shows a red banner with a box to paste a new one. GoPro has no official API, so this is the unofficial route. If it ever breaks, drop files into the `inbox` folder instead (export from Quik or copy from the SD card).

Run the check again any time:
```
.venv\Scripts\python -m moto_shorts check
```

### 4. Phone folder for TikTok / Instagram
Install **Google Drive for desktop** (or iCloud/OneDrive), then in `config.yaml` set `handoff_dir:` to a folder inside it, e.g. `G:\My Drive\MotoShorts`. Every approved short lands there as `tiktok.mp4` + `instagram.mp4` + covers + `caption.txt`, ready on your phone.

### 5. Run it automatically when you start your computer
```
powershell -ExecutionPolicy Bypass -File scripts\install_windows_task.ps1
```
Runs 2 minutes after you sign in, at most once per day (restarting won't create extra shorts). Waking from sleep doesn't count as signing in. Logs: `work\logs`.

### 6. Review
Double-click **`scripts\start_dashboard.bat`**. It opens http://127.0.0.1:8765.
For each video you can pick or edit the hook, title, description and hashtags, pick the thumbnail word and frame, and adjust **grade strength** with the before/after slider. Press **Re-render** after changing the hook, grade or music.

Click **Approve**, then post:
- **YouTube:** the dashboard shows the 4K file and *Copy title* / *Copy description* buttons. Studio → Create → Upload → drag it in → paste → set visibility.
- **TikTok / Instagram:** on your phone, open the package in your Drive folder → upload `tiktok.mp4` (TikTok) or `instagram.mp4` (Instagram) → paste `caption.txt`. Optional covers: `cover.jpg` / `cover_instagram.jpg`.

---

## First time: tune the look to your references
```
.venv\Scripts\python tools\analyze_refs.py
```
It writes the **Moody** look from your 3 reference videos (75%) with 8 sampled **ScramblerPOV** videos as a light influence (25%). Put a vibrant reference link in `VIBRANT_REFERENCES` at the top of `tools\analyze_refs.py` to build the **Vibrant** look from it too. Links and weights are all at the top of that file. It measures them (contrast, black level, tint, saturation, shot length) and writes `presets\reference_look.yaml`. To use it, set `style: preset: presets/reference_look.yaml` in `config.yaml`. Compare the result in the dashboard. Every number in the preset is readable and tweakable. The rule: subtle. If it looks "edited", lower it.

## Timeline editor (✂ Edit on any video)
Every video, whether made by the app or uploaded by you, is a list of clips you can change without losing anything:
- **Split** (S), **delete** (Del), **duplicate** (D), **drag to reorder**, **drag edges to trim**, **add clips** from any ride or upload (A). **Undo/redo** (Ctrl+Z / Ctrl+Y) and **Revert to original**.
- **Color:** a look per clip or for the whole video, strength, fine-tune sliders (exposure, contrast, highlights, shadows, saturation, warmth, tint, bike clarity, grain, vignette) with live preview. Also **Copy to all clips**, **Match previous clip** and **Save as my look**.
- **Per clip:** speed (1–2×), transition into it (cut / dissolve / dip to black), volume, fades, exhaust boost, and vertical framing (blur fill, or full-screen crop with position and zoom).
- **Text:** hook text, position, size and how long it stays, plus extra timed text (e.g. "Day 3").
- **Use playhead frame as thumbnail.** **Update preview** renders a quick 540p version; **Final render** makes the 4K and platform files.

## Learns from your choices
The app records what you approve, reject, trim, recolor and write (on your computer only) and gradually:
- picks moments like the ones you approve (after ~20 approve/reject decisions);
- makes shorts the length you usually approve;
- pre-trims new shorts the way you usually trim them (undo-able in the editor);
- picks the look, strength and sliders you choose for similar footage;
- gives Claude your picked or written hooks and words as style examples.

See the **LEARNED** section of the dashboard. Each habit has a switch, and there's a **Reset learning** button.

## DJI Osmo Action 6
- **Import:** insert the camera's microSD card (or plug in the camera) and press **Import SD card** in the dashboard. New videos are copied (the card is never changed) and analyzed. The daily run also checks for a card.
- **Colour:** shoot in **D-Log M**. For the most accurate colour, download DJI's official "OSMO Action 6 D-LogM to Rec.709" LUT from dji.com/lut and save it as `presets\cameras\dji_dlogm.cube`. Without it, a built-in approximation is used. If you shoot DJI's normal colour instead, set `cameras: dji_profile: standard` in `config.yaml`.
- The DJI has no built-in GPS, so speed/climb scoring is skipped and long videos are grouped by date only.

## Useful commands
| Command | What it does |
|---|---|
| `python -m moto_shorts daily` | the full daily run, right now |
| `python -m moto_shorts shorts 3` | make 3 more shorts from footage you already have |
| `python -m moto_shorts long` | build a long video now |
| `python -m moto_shorts dashboard` | open the review page |
| `python -m moto_shorts check` | check setup |

(Prefix with `.venv\Scripts\` on Windows, e.g. `.venv\Scripts\python -m moto_shorts daily`.)

## Settings worth knowing (`config.yaml`)
- `daily.shorts_per_day`, `short_min_seconds` / `short_max_seconds`
- `longform.min_unused_minutes`: how much good footage must wait before a long video is built
- `style.push_in` (0 = static), `blur_sigma`, `background_dim`
- `style.music_dir`: put your own tracks here, then tick "Add music" on a video in the dashboard
- `captions.hashtag_pool`: the hashtags it rotates through (1 big + 1 mid + 1 niche per post)
- `youtube.mode`: `manual` (default) or `api`. See below.

## YouTube automatic upload (optional, later)
`manual` mode needs no Google setup. For automatic uploads, YouTube requires a Google Cloud project, and videos uploaded through an **unaudited** project are locked to private (you can't make them public). Only switch `youtube.mode: api` after the project passes YouTube's API compliance audit. Setup: Google Cloud Console → new project → enable *YouTube Data API v3* → OAuth consent screen (External, add yourself as test user) → Credentials → *OAuth client ID* → *Desktop app* → download JSON to `secrets\youtube_client_secret.json` → run `python -m moto_shorts youtube-login`.

## Privacy
Your keys live only in `.env` and `secrets\` on your computer (both are excluded from git). Footage never leaves your machine except: frames sent to Claude for caption writing, and whatever you choose to upload.
