# Aegis

Exam-integrity monitoring for a live camera feed. It tracks each candidate in the frame and flags what an invigilator would flag: a phone in hand, a head turned away from the paper, a second person in a remote exam room.

**Aegis is built on [Shashank Jangid's ai-exam-surveillance](https://github.com/ShashankJangid/ai-exam-surveillance), which is MIT licensed.** The detection, pose estimation, tracking and rules engine in `src/` are his work, not mine. What I built is the live webcam application on top of them, plus a few small changes to make it run the way I needed. Both are described below.

## The base project

[ai-exam-surveillance](https://github.com/ShashankJangid/ai-exam-surveillance) (MIT, Copyright (c) 2026 Shashank Jangid, released September 2026) does the hard part:

- YOLOv8 object detection, using the COCO `cell phone` class as the prohibited-object signal.
- Head pose estimation with YOLOv8-pose, compared against a baseline captured for each candidate, so a normal writing posture isn't treated as looking away.
- Tracking between frames, so an incident is attached to a student and not to a bounding box.
- A rules engine that turns raw detections into timestamped incidents with a severity and a confidence, plus an annotated output video, frame snapshots and summary counters.

The upstream MIT licence is kept in [LICENSE](LICENSE), as MIT requires.

## What I added

### `live_app.py`, the live dashboard

Upstream runs on an uploaded or recorded video. I wanted it working off a live camera, so I wrote `live_app.py`:

- Streams frames from the browser webcam straight into the pipeline and shows the annotated output next to the raw feed.
- Picks the GPU itself: `cuda:0` when `torch.cuda.is_available()` is true, CPU otherwise, and the status line shows which device is in use.
- Keeps a session dashboard: KPI cards built from the pipeline's own counters (students tracked, flagged violations and the rest), a live incident table of the latest 30 entries, and a reset button that clears the session.
- Pushes each new incident to a Telegram chat from a background queue thread, with the bot token and chat id read from `AEGIS_TELEGRAM_BOT_TOKEN` and `AEGIS_TELEGRAM_CHAT_ID`. If those aren't set it logs the alert locally instead of failing.
- Signals the page when a new incident lands, so someone watching the dashboard notices without staring at the table.
- Switches between the classroom/CCTV case and the single remote-candidate case.

### Small changes to the shared code

Three one-line edits, so the rest of the files stay as they were upstream:

- `src/rules_engine.py`: the cooldown between repeat incidents for the same student went from 2.5s to 6s, so one long violation doesn't fill the log with duplicates.
- `src/pipeline.py`: the output video codec went from `avc1` to `mp4v`, so the annotated video writes with OpenCV's built-in encoder instead of needing an OpenH264 build.
- `app.py`: the Gradio title string.

Everything else is unchanged from upstream. `src/detector.py`, `src/pose_analyzer.py`, `src/tracker.py`, `src/__init__.py`, `requirements.txt`, `.gitignore`, the two YOLOv8 weights and the sample videos are byte for byte the same.

## Design documents

This started as a school submission, so the written work sits next to the code in [docs/design](docs/design):

- [Project report](docs/design/aegis-report.pdf) - the full write-up: the problem, materials and methods, the test plan, results and analysis.
- [Portfolio](docs/design/aegis-portfolio.pdf) - the long-form portfolio, from the Egypt Grand Challenges framing through to building and testing the prototype.
- [Project poster](docs/design/aegis-poster.pdf) - the large-format poster used for the presentation.

The report, portfolio and poster are team work: Ahmed Anwar, Omar Mahmoud and me. The code in this repository is mine, apart from the upstream base credited above.

## Run it

```bash
pip install -r requirements.txt
python app.py        # batch mode, upload or pick a recorded video
python live_app.py   # live webcam dashboard
```

Both model weights (`yolov8n.pt`, `yolov8n-pose.pt`) are in the repo, so there is no download step.

## Notes

- Accuracy depends on camera angle and lighting. A rear or high side view degrades pose estimation.
- The detector is the small YOLOv8n model, picked for speed on CPU. A larger one would catch more phones in a crowded room.
- This is decision support. It surfaces evidence for a person to review; it does not make an accusation on its own.
