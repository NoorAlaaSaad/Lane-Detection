import os
import csv
import math
import numpy as np
import cv2
import matplotlib.pyplot as plt
from moviepy import VideoFileClip

def lane_finding_pipeline(img, verbose=False):
    global _frame_id, _metrics
    num_frames_to_wait = 60  # show every N frames in verbose mode
    fig_idx = 0  # increment this for each figure we create

    if verbose and _frame_id % num_frames_to_wait == 0:
        _new_tiled_figure(fig_idx, "Original Image"); fig_idx += 1
        plt.imshow(img); plt.title("Original Image"); plt.axis('off')

    # Color selection (white in RGB, yellow in HSV)
    hsv_img = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    mask_white  = cv2.inRange(img, (200, 200, 170), (255, 255, 255))
    mask_yellow = cv2.inRange(hsv_img, (15, 60, 20), (25, 255, 255))
    color_mask = cv2.bitwise_or(mask_white, mask_yellow)
    masked_img = np.copy(img)
    masked_img[color_mask == 0] = [0, 0, 0]

    # Blur + Canny
    gray = grayscale(masked_img)
    if verbose and _frame_id % num_frames_to_wait == 0:
        _new_tiled_figure(fig_idx, "Grayscale"); fig_idx += 1
        plt.imshow(gray, cmap='gray'); plt.title("Grayscale"); plt.axis('off')

    blurred = gaussian_blur(gray, 5)
    if verbose and _frame_id % num_frames_to_wait == 0:
        _new_tiled_figure(fig_idx, "Blurred"); fig_idx += 1
        plt.imshow(blurred, cmap='gray'); plt.title("Blurred"); plt.axis('off')

    edges = canny(blurred, 50, 150)
    if verbose and _frame_id % num_frames_to_wait == 0:
        _new_tiled_figure(fig_idx, "Canny Edges"); fig_idx += 1
        plt.imshow(edges, cmap='gray'); plt.title("Canny Edges"); plt.axis('off')

    # ROI
    H, W = img.shape[:2]
    vertices = np.array([[
        (0, H),
        (int(4 * W / 9), int(0.6 * H)),
        (int(5 * W / 9), int(0.6 * H)),
        (W, H)
    ]], dtype=np.int32)
    masked_edges = region_of_interest(edges, vertices)
    if verbose and _frame_id % num_frames_to_wait == 0:
        _new_tiled_figure(fig_idx, "ROI Masked Edges"); fig_idx += 1
        plt.imshow(masked_edges, cmap='gray'); plt.title("ROI Masked Edges"); plt.axis('off')

    # Hough + draw (your hough_lines returns: line_img, left_detected, right_detected, left_conf, right_conf)
    rho, theta, threshold = 2, np.pi / 180, 15
    min_line_len, max_line_gap = 10, 5
    line_img, ld, rd, lc, rc = hough_lines(masked_edges, rho, theta, threshold,
                                           min_line_len, max_line_gap)
    if verbose and _frame_id % num_frames_to_wait == 0:
        _new_tiled_figure(fig_idx, "Hough Lines"); fig_idx += 1
        plt.imshow(line_img); plt.title("Hough Lines"); plt.axis('off')
    
    overlay = weighted_img(line_img, img)
    if verbose and _frame_id % num_frames_to_wait == 0:
        _new_tiled_figure(fig_idx, "Overlay"); fig_idx += 1
        plt.imshow(overlay); plt.title("Overlay"); plt.axis('off')

    # HUD
    avg_conf = 0.5 * (lc + rc)
    # cv2.* expects BGR; but white text is fine either way. For safety, draw on a BGR copy then back to RGB.
    overlay_bgr = cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR)
    cv2.rectangle(overlay_bgr, (8, 8), (8 + 530, 8 + 40), (0, 0, 0), thickness=-1)
    hud = f"Left: {'YES' if ld else 'NO'} | Right: {'YES' if rd else 'NO'} | Conf: {avg_conf:.2f}"
    cv2.putText(overlay_bgr, hud, (18, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                (255, 255, 255), 2, cv2.LINE_AA)
    overlay = cv2.cvtColor(overlay_bgr, cv2.COLOR_BGR2RGB)

    # Metrics row
    _metrics.append([_frame_id, ld, rd, round(lc, 3), round(rc, 3)])
    _frame_id += 1

    # --- Show figures and WAIT FOR ANY KEY to go to the next frame ---
    if verbose and _frame_id % num_frames_to_wait == 0:
        _show_all_and_wait_key()

    return overlay

def _new_tiled_figure(idx, title, cols=3, fig_w=6, fig_h=4, dpi=100):
    """Create a new figure and move the native window so figures don't overlap."""
    fig = plt.figure(figsize=(fig_w, fig_h), dpi=dpi)
    try:
        fig.canvas.manager.set_window_title(title)
    except Exception:
        pass
    # Move the OS window (works on Qt/Tk; harmless otherwise)
    try:
        mngr = plt.get_current_fig_manager()
        x, y = _next_window_xy(idx, cols=cols, fig_w=fig_w, fig_h=fig_h, dpi=dpi)
        # Qt backend:
        try:
            mngr.window.move(x, y)
        except Exception:
            # Tk backend:
            try:
                mngr.window.wm_geometry(f"+{x}+{y}")
            except Exception:
                pass
    except Exception:
        pass
    return fig

def _next_window_xy(idx, cols=3, fig_w=6, fig_h=4, dpi=100, margin_x=20, margin_y=50):
    """Compute a tile position (x,y in pixels) for figure window index `idx`."""
    # convert inches to pixels
    px_w = int(fig_w * dpi)
    px_h = int(fig_h * dpi)
    col = idx % cols
    row = idx // cols
    x = col * (px_w + margin_x)
    y = row * (px_h + margin_y)
    return x, y
def _show_all_and_wait_key():
    figs = [plt.figure(n) for n in plt.get_fignums()]
    cids = {}

    def _on_key(_event):
        # Disconnect handlers (defensive), then close everything
        for f in figs:
            cid = cids.get(f)
            if cid is not None:
                try:
                    f.canvas.mpl_disconnect(cid)
                except Exception:
                    pass
        plt.close('all')  # this will also unblock plt.show()

    # Attach a key handler to each open figure
    for f in figs:
        cids[f] = f.canvas.mpl_connect('key_press_event', _on_key)
        f.canvas.draw_idle()

    # Block here until windows are closed by key press
    plt.show()


# -----------------------------
# Basic image helper functions
# -----------------------------
def grayscale(img):
    return cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
def gaussian_blur(img, kernel_size):
    return cv2.GaussianBlur(img, (kernel_size, kernel_size), 0)
def canny(img, low_threshold, high_threshold):
    return cv2.Canny(img, low_threshold, high_threshold)
def region_of_interest(img, vertices):
    mask = np.zeros_like(img)
    ignore_mask_color = 255
    cv2.fillPoly(mask, vertices, ignore_mask_color)
    return cv2.bitwise_and(img, mask)
def weighted_img(img, initial_img, alpha=0.8, beta=0.6, gamma=0.0):
    return cv2.addWeighted(initial_img, alpha, img, beta, gamma)


# -----------------------------
# Drawing / fitting helpers
# -----------------------------
def _draw_dashed_line(img, p1, p2, color, thickness=8, dash=20, gap=15):
    x1, y1 = p1; x2, y2 = p2
    length = math.hypot(x2 - x1, y2 - y1)
    if length == 0:
        return
    dx = (x2 - x1) / length
    dy = (y2 - y1) / length
    dist = 0.0
    while dist < length:
        xs = int(x1 + dx * dist)
        ys = int(y1 + dy * dist)
        xe = int(x1 + dx * min(dist + dash, length))
        ye = int(y1 + dy * min(dist + dash, length))
        cv2.line(img, (xs, ys), (xe, ye), color, thickness)
        dist += dash + gap

def _extrapolate_segment(m, b, y_bottom, y_top):
    if m == 0 or not np.isfinite(m) or not np.isfinite(b):
        return None, None
    x_bottom = int((y_bottom - b) / m)
    x_top    = int((y_top    - b) / m)
    return (x_bottom, y_bottom), (x_top, y_top)

def _side_confidence(slopes, chosen_m):
    if len(slopes) == 0 or not np.isfinite(chosen_m):
        return 0.0
    slopes = np.array(slopes)
    angle = abs(math.degrees(math.atan(chosen_m)))
    angle_score = 1.0 if 20 <= angle <= 80 else max(0.0, 1.0 - abs(angle - 50) / 50.0)
    spread = np.std(slopes) if len(slopes) > 1 else 0.0
    spread_score = 1.0 / (1.0 + 10.0 * spread)
    count_score = min(1.0, len(slopes) / 10.0)
    return float(max(0.0, min(1.0, 0.2 * count_score + 0.4 * spread_score + 0.4 * angle_score)))

def _fit_sides(lines):
    left, right = [], []
    if lines is not None:
        for ln in lines:
            for x1, y1, x2, y2 in ln:
                if x2 == x1:
                    continue
                m = (y2 - y1) / (x2 - x1)
                b = y1 - m * x1
                if m < 0:
                    left.append((m, b))
                elif m > 0:
                    right.append((m, b))

    def _avg_pruned(side):
        if not side:
            return (np.nan, np.nan), [], 0.0
        ms = np.array([m for m, _ in side])
        bs = np.array([b for _, b in side])
        m_mu, m_sigma = np.mean(ms), np.std(ms)
        keep = np.abs(ms - m_mu) <= (m_sigma if m_sigma > 1e-6 else 1e9)
        ms2 = ms[keep] if keep.any() else ms
        bs2 = bs[keep] if keep.any() else bs
        m = float(np.mean(ms2))
        b = float(np.mean(bs2))
        conf = _side_confidence(ms2.tolist(), m)
        return (m, b), ms2.tolist(), conf

    (ml, bl), l_slopes, l_conf = _avg_pruned(left)
    (mr, br), r_slopes, r_conf = _avg_pruned(right)

    return ml, bl, mr, br, l_conf, r_conf, len(l_slopes), len(r_slopes)

# --------------------------------------------
# Upgraded draw_lines + Hough wrapper
# --------------------------------------------

def hough_lines(masked_edges, rho, theta, threshold, min_line_len, max_line_gap):
    lines = cv2.HoughLinesP(masked_edges, rho, theta, threshold, np.array([]),
                            minLineLength=min_line_len, maxLineGap=max_line_gap)
    line_img = np.zeros((masked_edges.shape[0], masked_edges.shape[1], 3), dtype=np.uint8)
    ld, rd, lc, rc = draw_lines(line_img, lines)
    return line_img, ld, rd, lc, rc

def draw_lines(img, lines, thickness=10):
    """
    Draws left (green) and right (blue) lane lines if confidently detected.
    Otherwise draws dashed gray placeholders. Returns detection flags, and confidences.
    """
    global previous_lines

    H, W = img.shape[:2]
    y_bottom = H
    y_top = int(0.6 * H)

    ml, bl, mr, br, l_conf, r_conf, _, _ = _fit_sides(lines)

    # temporal smoothing
    smooth = 0.8
    if np.isfinite(ml) and np.isfinite(bl):
        if previous_lines[0] != 0:
            ml = previous_lines[0] * smooth + ml * (1 - smooth)
            bl = previous_lines[1] * smooth + bl * (1 - smooth)
    else:
        ml, bl = previous_lines[0], previous_lines[1]

    if np.isfinite(mr) and np.isfinite(br):
        if previous_lines[2] != 0:
            mr = previous_lines[2] * smooth + mr * (1 - smooth)
            br = previous_lines[3] * smooth + br * (1 - smooth)
    else:
        mr, br = previous_lines[2], previous_lines[3]

    left_detected  = int(np.isfinite(ml) and abs(ml) > 1e-3 and l_conf >= 0.4)
    right_detected = int(np.isfinite(mr) and abs(mr) > 1e-3 and r_conf >= 0.4)

    pL_bottom = pL_top = None
    pR_bottom = pR_top = None
    if np.isfinite(ml) and np.isfinite(bl):
        pL_bottom, pL_top = _extrapolate_segment(ml, bl, y_bottom, y_top)
    if np.isfinite(mr) and np.isfinite(br):
        # compute as (bottom, top)
        _pR_top, _pR_bottom = _extrapolate_segment(mr, br, y_top, y_bottom)
        pR_bottom, pR_top = _pR_bottom, _pR_top

    # draw left
    if left_detected and pL_bottom and pL_top:
        cv2.line(img, pL_bottom, pL_top, (0, 255, 0), thickness)      # GREEN
    else:
        x = pL_bottom[0] if pL_bottom else int(W * 0.25)
        _draw_dashed_line(img, (x, y_bottom), (int(W * 0.45), y_top), (160, 160, 160), thickness=8)

    # draw right
    if right_detected and pR_bottom and pR_top:
        cv2.line(img, pR_bottom, pR_top, (0, 0, 255), thickness)      # BLUE
    else:
        x = pR_bottom[0] if pR_bottom else int(W * 0.75)
        _draw_dashed_line(img, (x, y_bottom), (int(W * 0.55), y_top), (160, 160, 160), thickness=8)

    previous_lines = [
        ml if np.isfinite(ml) else previous_lines[0],
        bl if np.isfinite(bl) else previous_lines[1],
        mr if np.isfinite(mr) else previous_lines[2],
        br if np.isfinite(br) else previous_lines[3],
    ]

    return left_detected, right_detected, float(l_conf), float(r_conf)
    print(l_slopes)
    breakpoint()
# ---------------------------------------------
# CSV writer utility
# ---------------------------------------------
def write_metrics_csv(path):
    """
    Writes the lane detection metrics in _metrics to a CSV file at the given path.

    The CSV file will contain the following columns:
        - frame_id: the frame ID in the video
        - left_detected: 1 if the left lane was detected, 0 otherwise
        - right_detected: 1 if the right lane was detected, 0 otherwise
        - left_conf: the confidence of the left lane detection (0.0 - 1.0)
        - right_conf: the confidence of the right lane detection (0.0 - 1.0)

    :param path: the path to the CSV file to write
    :type path: str
    """
    header = ["frame_id", "left_detected", "right_detected", "left_conf", "right_conf"]
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="") as f:
        cw = csv.writer(f)
        cw.writerow(header)
        cw.writerows(_metrics)

# ============================================================
# Run on videos (outputs + metrics CSVs in test_videos_output)
# ============================================================

if __name__ == "__main__":
    os.makedirs("test_videos_output", exist_ok=True)
    _metrics = []                   # rows: [frame_id, ld, rd, lc, rc]

    print("Processing videos...")
    
    # ---- White video ----
    previous_lines = [0, 0, 0, 0]
    _metrics.clear(); _frame_id = 0
    white_in  = "test_videos/solidWhiteRight.mp4"
    white_out = "test_videos_output/solidWhiteRight.mp4"
    clip1 = VideoFileClip(white_in)
    white_clip = clip1.image_transform(lambda frame: lane_finding_pipeline(frame, verbose=False))
    white_clip.write_videofile(white_out, audio=False,logger=None)
    write_metrics_csv("test_videos_output/solidWhiteRight.csv")

    # ---- Yellow video ----
    previous_lines = [0, 0, 0, 0]
    _metrics.clear(); _frame_id = 0
    yellow_in  = "test_videos/solidYellowLeft.mp4"
    yellow_out = "test_videos_output/solidYellowLeft.mp4"
    clip2 = VideoFileClip(yellow_in)
    yellow_clip = clip2.image_transform(lambda frame: lane_finding_pipeline(frame, verbose=False))
    yellow_clip.write_videofile(yellow_out, audio=False, logger=None)
    write_metrics_csv("test_videos_output/solidYellowLeft.csv")

    # ---- Challenge video ----
    previous_lines = [0, 0, 0, 0]
    _metrics.clear(); _frame_id = 0
    challenge_in  = "test_videos/project_video.mp4"
    challenge_out = "test_videos_output/project_video.mp4"
    clip3 = VideoFileClip(challenge_in)
    challenge_clip = clip3.image_transform(lambda frame: lane_finding_pipeline(frame, verbose=False))
    challenge_clip.write_videofile(challenge_out, audio=False, logger=None)
    write_metrics_csv("test_videos_output/project_video.csv")

    print("Done.")
