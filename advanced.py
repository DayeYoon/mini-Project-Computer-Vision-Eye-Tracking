import cv2
import numpy as np
import pandas as pd
import time
from ultralytics import YOLO
from pathlib import Path
from collections import defaultdict

######## CONFIG & PATHS ########
ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"

VIDEO_GARMIN = DATA_DIR / "video_garmin.avi"
VIDEO_ETG    = DATA_DIR / "video_etg.avi"
GAZE_PATH    = DATA_DIR / "etg_samples.txt"

OUT_VIDEO = ROOT / "advanced_auto_orb_multi.mp4"
OUT_CSV   = ROOT / "fixation_advanced_auto_orb_multi.csv"

# Fixation만 사용 (Saccade 무시)
USE_FIXATION_ONLY = True

# ORB/Homography 업데이트 주기
H_UPDATE_EVERY_N_FRAMES = 5

# ORB 매칭 파라미터
ORB_NFEATURES = 2500
MIN_MATCHES = 40
RANSAC_THRESH = 4.0
MIN_INLIERS = 25
MIN_INLIER_RATIO = 0.35
H_SMOOTH_ALPHA = 0.8

# gaze가 bbox에 들어가면 그 object에 fixation 누적
GAZE_MARGIN_PX = 0

# YOLO
YOLO_MODEL = "yolov8n.pt"

# COCO classes (0: person, 2: car, 9: traffic light, 11: stop sign)
DETECT_CLASSES = [0, 2, 5, 9, 11]

COCO_ID_TO_TAG = {
    0: "PED",
    2: "CAR",
    5: "BUS",
    9: "SIG",   # traffic light
    11: "SIG",  # stop sign
}

#### GAZE LOADING
def load_gaze_data(path: Path):

    gaze_by_gar = defaultdict(list)
    total_rows = 0

    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            p = line.split()
            if len(p) < 5:
                continue
            try:
                f_etg = int(p[0])
                f_gar = int(p[1])
                x = float(p[2])
                y = float(p[3])
                event = p[4]
            except Exception:
                continue

            gaze_by_gar[f_gar].append({
                "frame_etg": f_etg,
                "x": x,
                "y": y,
                "event": event
            })
            total_rows += 1

    return gaze_by_gar, total_rows


def estimate_gaze_hz(gaze_by_gar, total_rows, fps_gar):
    # README에 60Hz가 일반적이지만 run에 따라 30Hz 가능 -> 데이터로 추정
    if not gaze_by_gar or fps_gar <= 0:
        return 60.0
    max_gar = max(gaze_by_gar.keys())
    duration_sec = (max_gar + 1) / fps_gar
    if duration_sec <= 0:
        return 60.0
    hz = total_rows / duration_sec
    return float(np.clip(hz, 10.0, 240.0))


######## HOMOGRAPHY (ORB) UTILS ########
def compute_homography_orb(frame_etg_bgr, frame_gar_bgr, orb, bf):
    gray_e = cv2.cvtColor(frame_etg_bgr, cv2.COLOR_BGR2GRAY)
    gray_g = cv2.cvtColor(frame_gar_bgr, cv2.COLOR_BGR2GRAY)

    kp_e, des_e = orb.detectAndCompute(gray_e, None)
    kp_g, des_g = orb.detectAndCompute(gray_g, None)
    if des_e is None or des_g is None:
        return None, 0, 0

    knn = bf.knnMatch(des_e, des_g, k=2)
    good = []
    for pair in knn:
        if len(pair) != 2:
            continue
        m, n = pair
        if m.distance < 0.75 * n.distance:
            good.append(m)

    if len(good) < MIN_MATCHES:
        return None, 0, len(good)

    good = sorted(good, key=lambda m: m.distance)[:300]
    src_pts = np.float32([kp_e[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
    dst_pts = np.float32([kp_g[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)

    H, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, RANSAC_THRESH)
    if H is None or mask is None:
        return None, 0, len(good)

    inliers = int(mask.sum())
    return H, inliers, len(good)


def normalize_homography(H):
    if H is None:
        return None
    if abs(H[2, 2]) < 1e-9:
        return H
    return H / H[2, 2]


def smooth_homography(H_prev, H_new, alpha=0.8):
    if H_prev is None:
        return normalize_homography(H_new)
    H_prev = normalize_homography(H_prev)
    H_new = normalize_homography(H_new)
    H = alpha * H_prev + (1.0 - alpha) * H_new
    return normalize_homography(H)


def apply_homography(H, x, y):
    if H is None:
        return None
    p = np.array([x, y, 1.0], dtype=np.float64)
    q = H @ p
    if abs(q[2]) < 1e-9:
        return None
    return float(q[0] / q[2]), float(q[1] / q[2])


######## YOLO / FIXATION UTILS ########
def point_in_bbox(gx, gy, x1, y1, x2, y2, margin=0):
    return (x1 - margin) <= gx <= (x2 + margin) and (y1 - margin) <= gy <= (y2 + margin)


def main():
    if not VIDEO_GARMIN.exists():
        print(f"Missing: {VIDEO_GARMIN}")
        return
    if not VIDEO_ETG.exists():
        print(f"Missing: {VIDEO_ETG}")
        return
    if not GAZE_PATH.exists():
        print(f"Missing: {GAZE_PATH}")
        return

    print("[INFO] Loading gaze data...")
    gaze_by_gar, total_rows = load_gaze_data(GAZE_PATH)

    cap_g = cv2.VideoCapture(str(VIDEO_GARMIN))
    cap_e = cv2.VideoCapture(str(VIDEO_ETG))
    if not cap_g.isOpened():
        print("Error: could not open video_garmin.avi")
        return
    if not cap_e.isOpened():
        print("Error: could not open video_etg.avi")
        return

    fps_g = cap_g.get(cv2.CAP_PROP_FPS)
    if fps_g <= 0:
        fps_g = 25.0

    w = int(cap_g.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap_g.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap_g.get(cv2.CAP_PROP_FRAME_COUNT))

    gaze_hz = estimate_gaze_hz(gaze_by_gar, total_rows, fps_gar=fps_g)
    ms_per_sample = 1000.0 / gaze_hz

    print(f"[INFO] Garmin: {w}x{h}, fps={fps_g:.2f}, total_frames={total_frames}")
    print(f"[INFO] Estimated gaze rate: {gaze_hz:.2f} Hz => {ms_per_sample:.2f} ms/sample")
    print(f"[INFO] YOLO model: {YOLO_MODEL}, classes={DETECT_CLASSES}")

    out = cv2.VideoWriter(
        str(OUT_VIDEO),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps_g,
        (w, h)
    )

    model = YOLO(YOLO_MODEL)

    orb = cv2.ORB_create(nfeatures=ORB_NFEATURES)
    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)

    last_H = None

    # !!! Tracker ID can overlap across classes (ex. person id 1, car id 1). So tag, track_id keep separately.
    fixation_ms_by_key = defaultdict(float)  # (tag, tid) -> ms

    frame_g_idx = 0

    # --- advanced2.py랑 퍼포먼스 비교 ---
    t_start = time.time()
    total_fix_samples = 0
    valid_mapped_samples = 0
    assigned_samples = 0

    while True:
        ret_g, frame_g = cap_g.read()
        if not ret_g:
            break

        # --- gaze samples for this Garmin frame
        samples = gaze_by_gar.get(frame_g_idx, [])
        if USE_FIXATION_ONLY:
            samples = [s for s in samples if str(s["event"]).lower().startswith("fix")]

        # --- pick the corresponding ETG frame for ORB matching (drift-safe)
        frame_e = None
        if samples:
            target_etg = int(np.median([s["frame_etg"] for s in samples]))
            cap_e.set(cv2.CAP_PROP_POS_FRAMES, target_etg)
            ret_e, frame_e = cap_e.read()
            if not ret_e:
                frame_e = None

        # --- update Homography periodically
        if frame_e is not None and (frame_g_idx % H_UPDATE_EVERY_N_FRAMES == 0):
            H_new, inliers, used = compute_homography_orb(frame_e, frame_g, orb, bf)
            if H_new is not None:
                inlier_ratio = inliers / max(1, used)
                if inliers >= MIN_INLIERS and inlier_ratio >= MIN_INLIER_RATIO:
                    last_H = smooth_homography(last_H, H_new, alpha=H_SMOOTH_ALPHA)

        # --- YOLO tracking on Garmin frame
        results = model.track(frame_g, persist=True, classes=DETECT_CLASSES, verbose=False)
        r = results[0]

        # Draw YOLO boxes on a new image
        annotated = frame_g.copy()

        # Build list of boxes with tag and track id
        boxes = []
        if r.boxes is not None and len(r.boxes) > 0:
            xyxy = r.boxes.xyxy.cpu().numpy()
            cls_ids = r.boxes.cls.cpu().numpy().astype(int)
            tids = r.boxes.id.cpu().numpy().astype(int) if r.boxes.id is not None else None

            for i, (x1, y1, x2, y2) in enumerate(xyxy):
                x1, y1, x2, y2 = map(int, [x1, y1, x2, y2])
                tid = int(tids[i]) if tids is not None else int(i)
                cls_id = int(cls_ids[i])
                tag = COCO_ID_TO_TAG.get(cls_id, f"CLS{cls_id}")
                boxes.append((tag, tid, x1, y1, x2, y2))

                color = (255, 0, 0)
                if tag == "CAR":
                    color = (0, 255, 0)
                elif tag == "BUS":
                    color = (0, 165, 255)
                elif tag == "PED":
                    color = (255, 0, 0)
                elif tag == "SIG":
                    color = (255, 0, 255)
                    
                cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)

        # --- map gaze ETG -> Garmin and accumulate fixation duration
        if last_H is not None and samples:
            for s in samples:
                total_fix_samples += 1   # 전체 fixation 수

                pt = apply_homography(last_H, s["x"], s["y"])
                if pt is None:
                    continue
                xg, yg = pt
                gx, gy = int(round(xg)), int(round(yg))

                if not (0 <= gx < w and 0 <= gy < h):
                    continue

                valid_mapped_samples += 1

                # draw gaze point
                cv2.drawMarker(
                    annotated, (gx, gy),
                    (0, 0, 255),
                    markerType=cv2.MARKER_CROSS,
                    markerSize=18,
                    thickness=2
                )

                # assign to first bbox containing point
                for tag, tid, x1, y1, x2, y2 in boxes:
                    if point_in_bbox(gx, gy, x1, y1, x2, y2, margin=GAZE_MARGIN_PX):
                        fixation_ms_by_key[(tag, tid)] += ms_per_sample
                        assigned_samples += 1
                        break

        # --- Real-time label: total fixation duration per object (ms)
        for tag, tid, x1, y1, x2, y2 in boxes:
            fix_ms = int(round(fixation_ms_by_key[(tag, tid)]))
            label = f"{tag} ID:{tid} {fix_ms} ms"
            cv2.putText(
                annotated,
                label,
                (x1, max(0, y1 - 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (0, 255, 255),
                2
            )

        if last_H is None:
            cv2.putText(
                annotated,
                "H: estimating...",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.0,
                (0, 255, 255),
                2
            )

        out.write(annotated)

        frame_g_idx += 1
        if frame_g_idx % 200 == 0:
             elapsed = time.time() - t_start
             fps_proc = frame_g_idx / elapsed
             print(f"[INFO] processed {frame_g_idx}/{total_frames} frames")

    cap_g.release()
    cap_e.release()
    out.release()

    print("\n[PERFORMANCE SUMMARY]")
    if total_fix_samples > 0:
        print("Mapping valid ratio:",
          valid_mapped_samples / total_fix_samples)
    if valid_mapped_samples > 0:
        print("Assignment ratio:",
          assigned_samples / valid_mapped_samples)

    # --- Save CSV
    rows = []
    for (tag, tid), ms in sorted(fixation_ms_by_key.items(), key=lambda x: (x[0][0], x[0][1])):
        rows.append({
            "tag": tag,
            "object_id": int(tid),
            "total_fixation_ms": float(ms),
            "total_fixation_s": float(ms / 1000.0),
        })

    df = pd.DataFrame(rows)
    df.to_csv(str(OUT_CSV), index=False)

    print("\n[DONE]")
    print(f"Video saved: {OUT_VIDEO}")
    print(f"CSV saved:   {OUT_CSV}")
    if len(df) > 0:
        print(df.head(20).to_string(index=False))
    else:
        print("[WARN] CSV empty (no fixation assigned).")


if __name__ == "__main__":
    main()
