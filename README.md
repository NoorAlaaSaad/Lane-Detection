# Lane Detection (Straight Lanes Only)

This project is a classic **Hough-based lane detector** built with Python, OpenCV, and MoviePy.  
It is designed for **straight or nearly straight lane lines** (like in “solidWhiteRight” and “solidYellowLeft” videos).  
Unlike polynomial / bird’s-eye-view pipelines, this one does **not** try to follow strong curves — it groups line segments from Hough Transform, averages them into one left line and one right line, and draws those.

The script also logs, for every frame, whether the **left** and **right** lanes were detected and with what **confidence**, and saves the results as CSV files.

---

## 1. What the script does

- Reads three demo videos from `test_videos/`:
  - `solidWhiteRight.mp4`
  - `solidYellowLeft.mp4`
  - `project_video.mp4`
- Runs the **lane_finding_pipeline(...)** on every frame.
- Draws the detected **straight** left and right lanes on top of the original frame.
- Adds a HUD like:  
  `Left: YES | Right: YES | Conf: 0.87`
- Saves the processed videos to `test_videos_output/`
- Saves per-frame metrics to CSV beside each video:
  - `solidWhiteRight.csv`
  - `solidYellowLeft.csv`
  - `project_video.csv`

So after running, your folder looks like this:

```
test_videos/
    project_video.mp4
    solidWhiteRight.mp4
    solidYellowLeft.mp4

test_videos_output/
    project_video.mp4
    project_video.csv
    solidWhiteRight.mp4
    solidWhiteRight.csv
    solidYellowLeft.mp4
    solidYellowLeft.csv
```

---

## 2. Requirements

```bash
pip install opencv-python moviepy matplotlib numpy
```

Project layout:

```
main.py               # the script you pasted
test_videos/          # input videos
test_videos_output/   # will be created if missing
```

Run it:

```bash
python main.py
```

---

## 3. Pipeline (step by step)

### Step 1 – Color-based lane isolation
- Convert frame to **HSV**.
- Build two masks:
  - **white** in RGB → picks white lane lines
  - **yellow** in HSV → picks yellow lane lines
- Combine them → everything else is zeroed.
- Result: the road is dark, lane-colored pixels remain.

👉 This helps Hough see *only* lane-like edges.

---

### Step 2 – Grayscale → Blur → Canny
- Convert to **grayscale**.
- Apply **Gaussian blur** to reduce noise.
- Apply **Canny edge detection** (50, 150).
- Result: clean edge map of lane boundaries.

👉 Edges are what Hough Transform needs.

---

### Step 3 – Region of Interest (ROI)
- Keep only a **trapezoid** in front of the car:
  - bottom = whole width
  - top = narrow window around road center (0.6 * image height)
- Everything outside is masked out.

👉 This avoids detecting trees, sky, and car hood.

---

### Step 4 – Hough Transform (straight lines)
- Run `cv2.HoughLinesP(...)` on the ROI edge image.
- Get a bunch of short line segments.

👉 These are all straight segments that *might* belong to left or right lane.

---

### Step 5 – Group & average into left/right lane
Helper functions:
- `_fit_sides(...)`
- `draw_lines(...)`

What happens here:

1. For every detected segment, compute its slope `m` and intercept `b`.
2. If slope is **negative** → it’s on the **left** side.  
   If slope is **positive** → it’s on the **right** side.
3. Throw away weird / vertical lines.
4. Average slopes & intercepts on each side → get **one left line** and **one right line**.
5. Extrapolate each line so it spans from the bottom of the image up to ~60% height.

👉 Because we’re averaging slopes, this works **best for straight or almost-straight lanes**.

---

### Step 6 – Temporal smoothing
- Script keeps `previous_lines = [ml, bl, mr, br]`
- New frame = 80% previous + 20% current  
  → lines don’t jump around from frame to frame.

---

### Step 7 – Draw overlay + HUD
- If a line is confident enough (confidence ≥ 0.4) → draw **solid** line (green for left, blue for right).
- If not confident → draw **dashed gray** placeholder.
- Draw a small black rectangle at the top and print:
  - whether left was detected
  - whether right was detected
  - average confidence

Example:
```
Left: YES | Right: NO | Conf: 0.53
```

---

### Step 8 – Save per-frame metrics to CSV
After finishing each video:

```
frame_id,left_detected,right_detected,left_conf,right_conf
0,1,1,0.83,0.91
1,1,1,0.80,0.89
2,1,0,0.77,0.00
...
```

You can later analyze which frames lost a lane.

---

## 4. Important notes

- ✅ **Target**: straight / near-straight lanes (classic Udacity-style videos).
- ❌ **Not for**: heavy curves, sharp turns, complex perspective changes.
- The ROI and slope filtering are what make this “straight-lane only.”
- Verbose mode (`verbose=True` inside `lane_finding_pipeline`) shows all intermediate images every 60 frames.

---

## 5. Summary

This script is a clean example of the **traditional lane detection** approach:

1. color filter lanes  
2. edge detect  
3. keep road region  
4. Hough lines  
5. average to left/right  
6. smooth  
7. draw + log

Because it relies on **Hough lines + slope filtering**, it is **intended for straight lanes only**.
