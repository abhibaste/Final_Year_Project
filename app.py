from flask import Flask, render_template, jsonify, Response, request
import subprocess
import threading
import os
import sys
import cv2
import time
from collections import defaultdict

app = Flask(__name__)

# ─── YOLO Setup ───────────────────────────────────────────────────────────────
YOLO_DIR = os.path.join(os.path.dirname(__file__),
                        "Vehicle-Detection-and-In-Out-Counting-using-YOLO-main",
                        "Vehicle-Detection-and-In-Out-Counting-using-YOLO-main")

MODEL_PATH   = os.path.join(YOLO_DIR, "yolov8n.pt")
VIDEO_PATH   = os.path.join(YOLO_DIR, "videos", "InputVideo.mp4")

CONF_THRESH      = 0.40
INFERENCE_SIZE   = 640
FRAME_SKIP       = 2
ENTRY_LINE_RATIO = 0.60
EXIT_LINE_RATIO  = 0.65

VEHICLE_CLASSES = {2: "Car", 3: "Motorcycle", 5: "Bus", 7: "Truck"}
CLASS_COLORS    = {2: (0,220,0), 3: (220,0,220), 5: (0,160,255), 7: (0,0,220)}
ENTRY_LINE_COLOR = (0, 255, 255)
EXIT_LINE_COLOR  = (0,  80, 255)

# Global stream state
stream_active   = False
camera_active   = False
stream_lock     = threading.Lock()
current_frame   = None
frame_lock      = threading.Lock()
detection_stats = {"in": 0, "out": 0, "net": 0, "status": "idle", "mode": "idle"}

# ─── Preload YOLO model once at startup (so button clicks are instant) ────────
yolo_model = None

def _preload_model():
    global yolo_model
    try:
        from ultralytics import YOLO
        print("[YOLO] Loading model...")
        yolo_model = YOLO(MODEL_PATH)
        # Warm-up pass so first inference is instant
        import numpy as np
        dummy = np.zeros((416, 416, 3), dtype='uint8')
        yolo_model(dummy, imgsz=416, verbose=False)
        print("[YOLO] Model ready ✓")
    except Exception as e:
        print(f"[YOLO] Model load failed: {e}")

threading.Thread(target=_preload_model, daemon=True).start()

def yolo_worker(video_path):
    """Runs YOLO detection and writes frames to current_frame for MJPEG streaming."""
    global current_frame, stream_active, detection_stats, yolo_model

    # Wait up to 10s for model to be ready (it preloads at startup)
    for _ in range(100):
        if yolo_model is not None:
            break
        time.sleep(0.1)
    else:
        detection_stats["status"] = "error: model not loaded"
        stream_active = False
        return

    model = yolo_model
    cap   = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        detection_stats["status"] = f"error: cannot open {video_path}"
        stream_active = False
        return

    orig_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    orig_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    total  = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    entry_y = int(orig_h * ENTRY_LINE_RATIO)
    exit_y  = int(orig_h * EXIT_LINE_RATIO)

    from collections import defaultdict
    counts_entry  = defaultdict(int)
    counts_exit   = defaultdict(int)
    crossed_entry = set()
    crossed_exit  = set()
    trails        = defaultdict(list)
    objects       = {}
    cls_map       = {}
    lost_count    = {}
    next_id       = [0]

    detection_stats["status"] = "running"
    frame_idx = -1

    while stream_active:
        ret, frame = cap.read()
        if not ret:
            # Loop the video
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            frame_idx = -1
            crossed_entry.clear()
            crossed_exit.clear()
            continue

        frame_idx += 1
        if frame_idx % FRAME_SKIP != 0:
            continue

        # Resize for display
        display_w, display_h = 960, 540
        frame = cv2.resize(frame, (display_w, display_h))
        entry_y_d = int(display_h * ENTRY_LINE_RATIO)
        exit_y_d  = int(display_h * EXIT_LINE_RATIO)

        # ── Detection ──────────────────────────────────────────────────────────
        results = model(frame, imgsz=INFERENCE_SIZE, verbose=False)

        detections = []
        for box in results[0].boxes:
            cls_id = int(box.cls[0])
            if cls_id not in VEHICLE_CLASSES:
                continue
            if float(box.conf[0]) < CONF_THRESH:
                continue
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            cx, cy = (x1+x2)//2, (y1+y2)//2
            detections.append((cx, cy, cls_id, x1, y1, x2, y2, float(box.conf[0])))

        # ── Simple tracker ────────────────────────────────────────────────────
        import numpy as np
        if detections:
            if not objects:
                for d in detections:
                    cx, cy, cls_id = d[0], d[1], d[2]
                    objects[next_id[0]]   = (cx, cy)
                    cls_map[next_id[0]]   = cls_id
                    lost_count[next_id[0]]= 0
                    next_id[0] += 1
            else:
                obj_ids = list(objects.keys())
                obj_pts = np.array(list(objects.values()), dtype=float)
                det_pts = np.array([(d[0], d[1]) for d in detections], dtype=float)
                cost    = np.linalg.norm(obj_pts[:,None] - det_pts[None,:], axis=2)
                used_r, used_c = set(), set()
                for _ in range(min(len(obj_ids), len(detections))):
                    idx = np.argmin(cost)
                    r, c = divmod(idx, cost.shape[1])
                    if cost[r,c] > 120: break
                    oid = obj_ids[r]
                    objects[oid]   = (det_pts[c][0], det_pts[c][1])
                    cls_map[oid]   = detections[c][2]
                    lost_count[oid]= 0
                    cost[r,:]  = 1e9
                    cost[:,c]  = 1e9
                    used_r.add(r); used_c.add(c)
                for c, d in enumerate(detections):
                    if c not in used_c:
                        objects[next_id[0]]   = (d[0], d[1])
                        cls_map[next_id[0]]   = d[2]
                        lost_count[next_id[0]]= 0
                        next_id[0] += 1
                for r, oid in enumerate(obj_ids):
                    if r not in used_r:
                        lost_count[oid] = lost_count.get(oid,0) + 1
                        if lost_count[oid] > 30:
                            objects.pop(oid, None)
                            cls_map.pop(oid, None)
                            lost_count.pop(oid, None)
                            trails.pop(oid, None)

        for oid, (cx, cy) in objects.items():
            trails[oid].append((int(cx), int(cy)))
            if len(trails[oid]) > 40:
                trails[oid].pop(0)

        # ── Line crossing ────────────────────────────────────────────────────
        for oid, (cx, cy) in list(objects.items()):
            trail = trails[oid]
            if len(trail) < 2: continue
            prev_y, curr_y = trail[-2][1], trail[-1][1]
            cls_id = cls_map.get(oid, 2)
            if oid not in crossed_entry:
                if (prev_y < entry_y_d <= curr_y) or (curr_y < entry_y_d <= prev_y):
                    crossed_entry.add(oid)
                    counts_entry[cls_id] += 1
            if oid not in crossed_exit:
                if (prev_y < exit_y_d <= curr_y) or (curr_y < exit_y_d <= prev_y):
                    crossed_exit.add(oid)
                    counts_exit[cls_id] += 1

        # ── Draw trails ────────────────────────────────────────────────────────
        for oid, pts in trails.items():
            for i in range(1, len(pts)):
                cv2.line(frame, pts[i-1], pts[i], (200,200,200), 1)

        # ── Draw lines ────────────────────────────────────────────────────────
        cv2.line(frame, (0, entry_y_d), (display_w//2, entry_y_d), ENTRY_LINE_COLOR, 2)
        cv2.putText(frame, "IN", (10, entry_y_d - 8), cv2.FONT_HERSHEY_DUPLEX, 0.6, ENTRY_LINE_COLOR, 1)
        cv2.line(frame, (display_w//2, exit_y_d), (display_w, exit_y_d), EXIT_LINE_COLOR, 2)
        cv2.putText(frame, "OUT", (display_w//2 + 10, exit_y_d - 8), cv2.FONT_HERSHEY_DUPLEX, 0.6, EXIT_LINE_COLOR, 1)

        # ── Draw boxes ────────────────────────────────────────────────────────
        for d in detections:
            cx, cy, cls_id, x1, y1, x2, y2, conf = d
            color = CLASS_COLORS.get(cls_id, (255,255,255))
            label = VEHICLE_CLASSES.get(cls_id, "Vehicle")
            cv2.rectangle(frame, (x1,y1), (x2,y2), color, 2)
            cv2.putText(frame, f"{label} {conf:.2f}", (x1, y1-6),
                        cv2.FONT_HERSHEY_DUPLEX, 0.5, color, 1)
            cv2.circle(frame, (cx, cy), 4, color, -1)

        # ── Dashboard overlay ─────────────────────────────────────────────────
        total_in  = sum(counts_entry.values())
        total_out = sum(counts_exit.values())
        net       = total_in - total_out

        overlay = frame.copy()
        cv2.rectangle(overlay, (display_w-230, 40), (display_w-5, 260), (20,20,20), -1)
        cv2.addWeighted(overlay, 0.65, frame, 0.35, 0, frame)

        def put(text, y, col=(230,230,230), sc=0.55):
            cv2.putText(frame, text, (display_w-220, y), cv2.FONT_HERSHEY_DUPLEX, sc, col, 1)

        put("  VEHICLE COUNTER", 68,  (255,255,80), 0.5)
        put("         IN  |  OUT", 88, ENTRY_LINE_COLOR, 0.45)
        row = 115
        for cid, name in VEHICLE_CLASSES.items():
            e = counts_entry.get(cid, 0)
            x = counts_exit.get(cid, 0)
            put(f"{name:<12}{e:>3} | {x:>3}", row, CLASS_COLORS[cid], 0.45)
            row += 22
        put(f"TOTAL IN  : {total_in}", row+4, ENTRY_LINE_COLOR)
        put(f"TOTAL OUT : {total_out}", row+26, EXIT_LINE_COLOR)
        nc = (0,220,0) if net >= 0 else (0,80,255)
        put(f"NET FLOW  : {net:+d}", row+48, nc)

        # Top bar
        pct = frame_idx / total * 100 if total else 0
        bar = frame.copy()
        cv2.rectangle(bar, (0,0), (display_w, 32), (20,20,20), -1)
        cv2.addWeighted(bar, 0.6, frame, 0.4, 0, frame)
        cv2.putText(frame, f"Frame {frame_idx}/{total} ({pct:.1f}%)  |  YOLO Vehicle Detection",
                    (8, 22), cv2.FONT_HERSHEY_DUPLEX, 0.5, (230,230,230), 1)

        detection_stats.update({"in": total_in, "out": total_out, "net": net, "status": "running"})

        # ── Encode frame for streaming ────────────────────────────────────────
        ret2, buf = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
        if ret2:
            with frame_lock:
                current_frame = buf.tobytes()

        time.sleep(0.01)  # ~100 fps max, let CPU breathe

    cap.release()
    detection_stats["status"] = "stopped"
    with frame_lock:
        current_frame = None

def camera_worker():
    """Runs YOLO detection on live webcam feed and writes to current_frame."""
    global current_frame, camera_active, stream_active, detection_stats, yolo_model

    # Wait up to 10s for model to be ready
    for _ in range(100):
        if yolo_model is not None:
            break
        time.sleep(0.1)
    else:
        detection_stats["status"] = "error: model not loaded"
        camera_active = False
        stream_active = False
        return

    import numpy as np
    model = yolo_model

    # Use DirectShow on Windows for fastest camera open
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    if not cap.isOpened():
        detection_stats["status"] = "error: cannot open camera"
        camera_active = False
        stream_active = False
        return

    # Set camera resolution
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  960)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 540)

    display_w, display_h = 960, 540
    entry_y = int(display_h * ENTRY_LINE_RATIO)
    exit_y  = int(display_h * EXIT_LINE_RATIO)

    from collections import defaultdict
    counts_entry  = defaultdict(int)
    counts_exit   = defaultdict(int)
    crossed_entry = set()
    crossed_exit  = set()
    trails        = defaultdict(list)
    objects       = {}
    cls_map       = {}
    lost_count    = {}
    next_id       = [0]

    detection_stats["status"] = "running"
    detection_stats["mode"]   = "camera"
    frame_idx = 0

    while camera_active:
        ret, frame = cap.read()
        if not ret:
            time.sleep(0.05)
            continue

        frame_idx += 1
        if frame_idx % FRAME_SKIP != 0:
            continue

        frame = cv2.resize(frame, (display_w, display_h))

        # ── Detection ──────────────────────────────────────────────────────────
        results = model(frame, imgsz=INFERENCE_SIZE, verbose=False)

        detections = []
        for box in results[0].boxes:
            cls_id = int(box.cls[0])
            if cls_id not in VEHICLE_CLASSES:
                continue
            if float(box.conf[0]) < CONF_THRESH:
                continue
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            cx, cy = (x1+x2)//2, (y1+y2)//2
            detections.append((cx, cy, cls_id, x1, y1, x2, y2, float(box.conf[0])))

        # ── Simple tracker ────────────────────────────────────────────────────
        if detections:
            if not objects:
                for d in detections:
                    objects[next_id[0]]    = (d[0], d[1])
                    cls_map[next_id[0]]    = d[2]
                    lost_count[next_id[0]] = 0
                    next_id[0] += 1
            else:
                obj_ids = list(objects.keys())
                obj_pts = np.array(list(objects.values()), dtype=float)
                det_pts = np.array([(d[0], d[1]) for d in detections], dtype=float)
                cost    = np.linalg.norm(obj_pts[:,None] - det_pts[None,:], axis=2)
                used_r, used_c = set(), set()
                for _ in range(min(len(obj_ids), len(detections))):
                    idx = np.argmin(cost)
                    r, c = divmod(idx, cost.shape[1])
                    if cost[r,c] > 120: break
                    oid = obj_ids[r]
                    objects[oid]    = (det_pts[c][0], det_pts[c][1])
                    cls_map[oid]    = detections[c][2]
                    lost_count[oid] = 0
                    cost[r,:] = 1e9; cost[:,c] = 1e9
                    used_r.add(r); used_c.add(c)
                for c, d in enumerate(detections):
                    if c not in used_c:
                        objects[next_id[0]]    = (d[0], d[1])
                        cls_map[next_id[0]]    = d[2]
                        lost_count[next_id[0]] = 0
                        next_id[0] += 1
                for r, oid in enumerate(obj_ids):
                    if r not in used_r:
                        lost_count[oid] = lost_count.get(oid,0) + 1
                        if lost_count[oid] > 30:
                            objects.pop(oid,None); cls_map.pop(oid,None)
                            lost_count.pop(oid,None); trails.pop(oid,None)

        for oid, (cx, cy) in objects.items():
            trails[oid].append((int(cx), int(cy)))
            if len(trails[oid]) > 40:
                trails[oid].pop(0)

        # ── Line crossing ─────────────────────────────────────────────────────
        for oid, (cx, cy) in list(objects.items()):
            trail  = trails[oid]
            if len(trail) < 2: continue
            prev_y, curr_y = trail[-2][1], trail[-1][1]
            cls_id = cls_map.get(oid, 2)
            if oid not in crossed_entry:
                if (prev_y < entry_y <= curr_y) or (curr_y < entry_y <= prev_y):
                    crossed_entry.add(oid); counts_entry[cls_id] += 1
            if oid not in crossed_exit:
                if (prev_y < exit_y <= curr_y) or (curr_y < exit_y <= prev_y):
                    crossed_exit.add(oid); counts_exit[cls_id] += 1

        # ── Draw trails ────────────────────────────────────────────────────────
        for oid, pts in trails.items():
            for i in range(1, len(pts)):
                cv2.line(frame, pts[i-1], pts[i], (200,200,200), 1)

        # ── Draw lines ────────────────────────────────────────────────────────
        cv2.line(frame, (0, entry_y), (display_w//2, entry_y), ENTRY_LINE_COLOR, 2)
        cv2.putText(frame, "IN",  (10, entry_y-8), cv2.FONT_HERSHEY_DUPLEX, 0.6, ENTRY_LINE_COLOR, 1)
        cv2.line(frame, (display_w//2, exit_y), (display_w, exit_y), EXIT_LINE_COLOR, 2)
        cv2.putText(frame, "OUT", (display_w//2+10, exit_y-8), cv2.FONT_HERSHEY_DUPLEX, 0.6, EXIT_LINE_COLOR, 1)

        # ── Draw boxes ────────────────────────────────────────────────────────
        for d in detections:
            cx, cy, cls_id, x1, y1, x2, y2, conf = d
            color = CLASS_COLORS.get(cls_id, (255,255,255))
            label = VEHICLE_CLASSES.get(cls_id, "Vehicle")
            cv2.rectangle(frame, (x1,y1), (x2,y2), color, 2)
            cv2.putText(frame, f"{label} {conf:.2f}", (x1, y1-6),
                        cv2.FONT_HERSHEY_DUPLEX, 0.5, color, 1)
            cv2.circle(frame, (cx, cy), 4, color, -1)

        # ── Dashboard overlay ─────────────────────────────────────────────────
        total_in  = sum(counts_entry.values())
        total_out = sum(counts_exit.values())
        net       = total_in - total_out

        overlay = frame.copy()
        cv2.rectangle(overlay, (display_w-230, 40), (display_w-5, 260), (20,20,20), -1)
        cv2.addWeighted(overlay, 0.65, frame, 0.35, 0, frame)

        def put(text, y, col=(230,230,230), sc=0.55):
            cv2.putText(frame, text, (display_w-220, y), cv2.FONT_HERSHEY_DUPLEX, sc, col, 1)

        put("  VEHICLE COUNTER", 68,  (255,255,80), 0.5)
        put("         IN  |  OUT", 88, ENTRY_LINE_COLOR, 0.45)
        row = 115
        for cid, name in VEHICLE_CLASSES.items():
            e = counts_entry.get(cid, 0)
            x = counts_exit.get(cid, 0)
            put(f"{name:<12}{e:>3} | {x:>3}", row, CLASS_COLORS[cid], 0.45)
            row += 22
        put(f"TOTAL IN  : {total_in}",  row+4,  ENTRY_LINE_COLOR)
        put(f"TOTAL OUT : {total_out}", row+26, EXIT_LINE_COLOR)
        nc = (0,220,0) if net >= 0 else (0,80,255)
        put(f"NET FLOW  : {net:+d}",    row+48, nc)

        # Camera label bar
        bar = frame.copy()
        cv2.rectangle(bar, (0,0), (display_w, 32), (20,20,20), -1)
        cv2.addWeighted(bar, 0.6, frame, 0.4, 0, frame)
        cv2.putText(frame, "  LIVE CAMERA  |  YOLO Vehicle Detection  |  Press Stop to end",
                    (8, 22), cv2.FONT_HERSHEY_DUPLEX, 0.5, (0,255,150), 1)

        # Red blinking REC dot
        if (frame_idx // 15) % 2 == 0:
            cv2.circle(frame, (display_w-20, 18), 7, (0,0,255), -1)
            cv2.putText(frame, "REC", (display_w-55, 23),
                        cv2.FONT_HERSHEY_DUPLEX, 0.45, (0,0,255), 1)

        detection_stats.update({"in": total_in, "out": total_out, "net": net,
                                 "status": "running", "mode": "camera"})

        ret2, buf = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
        if ret2:
            with frame_lock:
                current_frame = buf.tobytes()

        time.sleep(0.01)

    cap.release()
    detection_stats["status"] = "stopped"
    detection_stats["mode"]   = "idle"
    with frame_lock:
        current_frame = None


def generate_mjpeg():
    """MJPEG generator for /yolo-stream."""
    while True:
        with frame_lock:
            frame = current_frame

        if frame is None:
            # Send a blank/waiting frame
            time.sleep(0.1)
            continue

        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')
        time.sleep(0.033)  # ~30 fps to browser


# ─── Routes ───────────────────────────────────────────────────────────────────

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/tl1')
def junction1():
    return render_template('junction1.html')

@app.route('/tl2')
def junction2():
    return render_template('junction2.html')

@app.route('/health')
def health():
    return jsonify({"status": "healthy", "service": "traffic-dashboard"})

@app.route('/yolo-start', methods=['POST'])
def yolo_start():
    global stream_active
    data = request.get_json(silent=True) or {}
    video_name = data.get('video', 'InputVideo.mp4')
    video_path = os.path.join(YOLO_DIR, 'videos', video_name)

    with stream_lock:
        if stream_active:
            return jsonify({"status": "already_running"})
        stream_active = True

    t = threading.Thread(target=yolo_worker, args=(video_path,), daemon=True)
    t.start()
    return jsonify({"status": "started", "video": video_name})

@app.route('/yolo-stop', methods=['POST'])
def yolo_stop():
    global stream_active, camera_active
    with stream_lock:
        stream_active = False
        camera_active = False
    detection_stats["status"] = "stopped"
    detection_stats["mode"]   = "idle"
    return jsonify({"status": "stopped"})

@app.route('/yolo-camera-start', methods=['POST'])
def yolo_camera_start():
    global camera_active, stream_active
    with stream_lock:
        if stream_active or camera_active:
            return jsonify({"status": "already_running"})
        camera_active = True
        stream_active = True   # share the same MJPEG stream

    t = threading.Thread(target=camera_worker, daemon=True)
    t.start()
    return jsonify({"status": "camera_started"})

@app.route('/yolo-camera-stop', methods=['POST'])
def yolo_camera_stop():
    global camera_active, stream_active
    with stream_lock:
        camera_active = False
        stream_active = False
    detection_stats["status"] = "stopped"
    detection_stats["mode"]   = "idle"
    return jsonify({"status": "camera_stopped"})

@app.route('/yolo-stream')
def yolo_stream():
    return Response(generate_mjpeg(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/yolo-stats')
def yolo_stats():
    return jsonify(detection_stats)

@app.route('/yolo-videos')
def yolo_videos():
    vid_dir = os.path.join(YOLO_DIR, 'videos')
    videos = [f for f in os.listdir(vid_dir) if f.endswith('.mp4')]
    return jsonify(videos)

@app.route('/yolo-ready')
def yolo_ready():
    return jsonify({"ready": yolo_model is not None})

if __name__ == '__main__':
    app.run(debug=True, port=5000)
