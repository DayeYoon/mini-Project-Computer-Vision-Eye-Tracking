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

OUT_VIDEO = ROOT / "advanced_final.mp4"
OUT_CSV   = ROOT / "fixation_advanced_final.csv"

#### GAZE LOADING
def load_gaze_data(path):
    gaze_map = defaultdict(list)
    if not path.exists(): return gaze_map
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"): continue
            p = line.split()
            try:
                # Garmin 프레임 인덱스(p[1]) 기준으로 매핑
                gaze_map[int(p[1])].append({'x': float(p[2]), 'y': float(p[3]), 'event': p[4]})
            except: continue
    return gaze_map

def main():
    gaze_data = load_gaze_data(GAZE_PATH)
    # 인스턴스 세그멘테이션 모델
    model = YOLO("yolov8n-seg.pt") 
    
    cap_g = cv2.VideoCapture(str(VIDEO_GARMIN))
    cap_e = cv2.VideoCapture(str(VIDEO_ETG))
    
    w, h, fps = int(cap_g.get(3)), int(cap_g.get(4)), cap_g.get(5)
    out = cv2.VideoWriter(str(OUT_VIDEO), cv2.VideoWriter_fourcc(*'mp4v'), fps, (w, h))
    
    # 자동 호모그래피
    orb = cv2.ORB_create(nfeatures=1500)
    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    last_H = None
    
    # 객체 ID별 누적 시간 저장
    fixation_ms_table = defaultdict(float)
    sampling_hz = 60.0  # ETG 샘플링 주파수
    ms_per_sample = 1000.0 / sampling_hz

    frame_idx = 0

    # --- advanced.py랑 퍼포먼스 비교 ---
    t_start = time.time()
    total_fix_samples = 0
    valid_mapped_samples = 0
    assigned_samples = 0

    while True:
        ret_g, frame_g = cap_g.read()
        ret_e, frame_e = cap_e.read()
        if not ret_g or not ret_e: break

        # 1. 자동 시선 매핑 (Homography)
        H = last_H
        kp_e, des_e = orb.detectAndCompute(frame_e, None)
        kp_g, des_g = orb.detectAndCompute(frame_g, None)
        
        if des_e is not None and des_g is not None:
            matches = bf.match(des_e, des_g)
            if len(matches) > 15:
                src_pts = np.float32([kp_e[m.queryIdx].pt for m in matches]).reshape(-1, 1, 2)
                dst_pts = np.float32([kp_g[m.trainIdx].pt for m in matches]).reshape(-1, 1, 2)
                M, _ = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0)
                if M is not None: 
                    H = M
                    last_H = H

        # 2. YOLO 인스턴스 세그멘테이션 및 추적 (0: person, 2: car, 5: bus, 9: traffic light, 11: stop sign)
        results = model.track(frame_g, persist=True, classes=[0, 2, 5, 9, 11], verbose=False)
        
        r = results[0]
        annotated_frame = r.plot() if r.masks is not None else frame_g.copy()

        # 시각화용 레이어
        if r.masks is not None and H is not None:
            masks = r.masks.data.cpu().numpy()
            boxes = r.boxes
            ids = boxes.id.int().cpu().tolist() if boxes.id is not None else []
            cls_ids = boxes.cls.int().cpu().tolist()

            # 현재 프레임의 시선 데이터 처리
            current_gazes = gaze_data.get(frame_idx, [])
            for gaze in current_gazes:
                # Fixation(주시)일 때만 시간 누적 (Saccade 무시)
                if gaze['event'].lower().startswith('fix'):
                    total_fix_samples += 1  # (1) fixation sample 전체 카운트

                    # H 없으면 매핑 불가능 -> skip
                    if H is None:
                        continue
                    
                    # ETG -> Garmin 좌표 변환
                    p_etg = np.array([[[gaze['x'], gaze['y']]]], dtype=np.float32)
                    p_gar = cv2.perspectiveTransform(p_etg, H)[0][0]
                    gx, gy = int(p_gar[0]), int(p_gar[1])

                    if 0 <= gx < w and 0 <= gy < h:
                        valid_mapped_samples += 1
                        # 시선 위치 표시
                        cv2.drawMarker(annotated_frame, (gx, gy), (0, 0, 255), cv2.MARKER_CROSS, 20, 2)
                        
                        # 시선이 어떤 객체의 Mask 안에 있는지 검사
                        for i, obj_id in enumerate(ids):
                            m_h, m_w = masks[i].shape
                            mgx, mgy = int(gx * m_w / w), int(gy * m_h / h)
                            
                            if 0 <= mgx < m_w and 0 <= mgy < m_h and masks[i][mgy, mgx] > 0.5:
                                fixation_ms_table[obj_id] += ms_per_sample
                                assigned_samples += 1
                                break

            # 각 객체 상단에 실시간 누적 시간(ms) 표시 
            for i, obj_id in enumerate(ids):
                x1, y1, x2, y2 = boxes.xyxy[i].int().cpu().tolist()
                label = f"{model.names[cls_ids[i]]} ID:{obj_id}"
                duration_text = f"{int(fixation_ms_table[obj_id])} ms"
                
                # 라벨 배경 추가
                cv2.rectangle(annotated_frame, (x1, y1 - 40), (x1 + 150, y1), (128, 0, 128), -1) # 보라색 배경
                cv2.putText(annotated_frame, label, (x1 + 5, y1 - 25), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                cv2.putText(annotated_frame, duration_text, (x1 + 5, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        out.write(annotated_frame) # 텍스트와 마커가 포함된 원본 프레임 저장
        frame_idx += 1
        if frame_idx % 200 == 0 and frame_idx > 0:
            elapsed = time.time() - t_start
            fps_proc = frame_idx / elapsed
            print(f"[INFO] processed {frame_idx} frames | FPS={fps_proc:.2f}")

    cap_g.release(); cap_e.release(); out.release()
    # 최종 결과 CSV 저장
    pd.DataFrame([{'ID': k, 'ms': v} for k, v in fixation_ms_table.items()]).to_csv(OUT_CSV, index=False)
    print("\n[PERFORMANCE SUMMARY]")
    if total_fix_samples > 0:
        print("Mapping valid ratio:", valid_mapped_samples / total_fix_samples)
    if valid_mapped_samples > 0:
        print("Assignment ratio:", assigned_samples / valid_mapped_samples)
    print("Advanced Video Generation Complete.")

if __name__ == "__main__":
    main()