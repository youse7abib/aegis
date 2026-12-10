# Aegis

Exam integrity monitoring from video. Aegis watches a room or a webcam feed, tracks each candidate, and flags the things an invigilator would flag: a phone in hand, a head turned away from the paper, a second person in an online exam room, a candidate who has left the frame.


## What it does

- Detects people and prohibited objects with YOLOv8n, using the COCO `cell phone` class as the object signal.
- Estimates head pose per tracked candidate with YOLOv8n-pose and compares it against that candidate's own baseline, so a natural writing posture is not treated as looking away.
- Tracks candidates between frames so an incident is attributed to a person, not to a bounding box.
- Turns raw detections into timestamped incidents with a severity and a confidence, through a small rules engine.
- Writes an annotated output video, an incident table, snapshots of the flagged frames, and summary counters.

## Two modes

- **Classroom / Exam Hall (CCTV)** - many candidates in one wide shot, incidents attributed per student.
- **Online proctoring** - one candidate at a desk. Flags a second person in the room, the candidate leaving the frame, and phone use.

## Stack

Python, Ultralytics YOLOv8, OpenCV, Gradio, pandas, NumPy.

## Run it

```bash
pip install -r requirements.txt
python app.py        # batch mode: upload or record a video
python live_app.py   # live webcam mode
```

The two model weights (`yolov8n.pt`, `yolov8n-pose.pt`) are included, so no download step is needed.

## Layout

```
app.py                 Gradio UI for batch video analysis
live_app.py            live webcam pipeline
src/detector.py        YOLOv8 object detection, phone filtering
src/pose_analyzer.py   head pose estimation and per-student baselines
src/tracker.py         candidate tracking across frames
src/rules_engine.py    violation rules, severities, incident records
src/pipeline.py        frame loop, annotation, output video, stats
sample_videos/         test clips
```

## How the rules work

Thresholds live at the top of `src/rules_engine.py` (`PEEK_FRONT_THRESH`, `PEEK_SIDE_THRESH`, `PHONE_THRESH`). Head yaw and pitch are compared against a baseline captured for each candidate, so the same thresholds hold for people sitting at different angles to the camera. A frame has to cross the threshold before an incident is confirmed, which keeps single-frame noise out of the report.

## Limitations

- Accuracy depends on camera angle and lighting. A rear or high side view degrades pose estimation.
- The detector is a small YOLOv8n model chosen for CPU speed. A larger model would catch more phones in crowded rooms.
- This is a decision-support tool. It surfaces evidence for a human; it does not make an accusation on its own.
