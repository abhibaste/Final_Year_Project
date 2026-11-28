import cv2
import numpy as np
import threading
from collections import defaultdict
from ultralytics import YOLO

# ─── CONFIG ────────────────────────────────────────────────────────────────────
VIDEO_PATHS = {
    2: "videos/video2.mp4",   # Left panel
    4: "videos/video4.mp4",   # Right panel
}

MODEL_NAME     = "yolov8n.pt"
CONF_THRESH    = 0.30
INFERENCE_SIZE = 320          # Bigger inference = better detection (only 2 cams now)
LINE_RATIO     = 0.55
VIDEO_SPEED    = 3            # Skip N frames for faster playback

# ─── DISPLAY ───────────────────────────────────────────────────────────────────
WIN_W  = 1600
DASH_H = 340           # taller dashboard so all rows fit
CELL_H = 500           # shorter video area
WIN_H  = CELL_H + DASH_H
CELL_W = WIN_W // 2

# ─── STYLES ────────────────────────────────────────────────────────────────────
CLASSES = {2: "Car", 3: "Moto", 5: "Bus", 7: "Truck"}
COLORS  = {2: (0,220,0), 3: (220,0,220), 5: (0,165,255), 7: (0,60,230)}

CLR_YELLOW = (30,  220, 255)
CLR_GREEN  = (0,   210,  80)
CLR_RED    = (60,   60, 230)
CLR_WHITE  = (240, 240, 240)
CLR_GREY   = (150, 150, 150)
CLR_DARK   = (18,   18,  18)

# ─── CENTROID TRACKER ──────────────────────────────────────────────────────────
class CentroidTracker:
    def __init__(self, max_lost=30, max_dist=100):
        self.next_id = 0
        self.objects, self.cls_map, self.lost = {}, {}, {}
        self.trails   = defaultdict(list)
        self.max_lost = max_lost
        self.max_dist = max_dist

    def update(self, dets):
        for oid in list(self.lost):
            self.lost[oid] += 1
            if self.lost[oid] > self.max_lost:
                self.objects.pop(oid, None); self.cls_map.pop(oid, None)
                self.lost.pop(oid, None);    self.trails.pop(oid, None)

        if not dets:
            return {}

        if not self.objects:
            for (cx, cy, cid) in dets: self._add(cx, cy, cid)
        else:
            ids     = list(self.objects.keys())
            pts     = np.array(list(self.objects.values()), dtype=float)
            det_pts = np.array([(d[0], d[1]) for d in dets], dtype=float)
            cost    = np.linalg.norm(pts[:, None] - det_pts[None, :], axis=2)
            used_r, used_c = set(), set()
            for _ in range(min(len(ids), len(dets))):
                r, c = divmod(np.argmin(cost), cost.shape[1])
                if cost[r, c] > self.max_dist: break
                oid = ids[r]
                self.objects[oid] = (det_pts[c][0], det_pts[c][1])
                self.cls_map[oid] = dets[c][2]
                self.lost[oid]    = 0
                cost[r, :] = 1e9; cost[:, c] = 1e9
                used_r.add(r); used_c.add(c)
            for c, (cx, cy, cid) in enumerate(dets):
                if c not in used_c: self._add(cx, cy, cid)
            for r, oid in enumerate(ids):
                if r not in used_r: self.lost.setdefault(oid, 0)

        for oid, (cx, cy) in self.objects.items():
            self.trails[oid].append((int(cx), int(cy)))
            if len(self.trails[oid]) > 25: self.trails[oid].pop(0)

        return {oid: (int(cx), int(cy), self.cls_map[oid])
                for oid, (cx, cy) in self.objects.items()}

    def _add(self, cx, cy, cid):
        self.objects[self.next_id] = (cx, cy)
        self.cls_map[self.next_id] = cid
        self.lost[self.next_id]    = 0
        self.next_id += 1

# ─── DRAW CAMERA FEED ──────────────────────────────────────────────────────────
def draw_feed(frame, cam_num, counts_in, counts_out, line_y, tracked, boxes):
    h, w = frame.shape[:2]

    # Counting line
    cv2.line(frame, (0, line_y), (w, line_y), CLR_YELLOW, 4)
    cv2.putText(frame, "-- COUNTING LINE --", (w//2 - 165, line_y - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.75, CLR_YELLOW, 2)

    # Bounding boxes from YOLO
    for (x1, y1, x2, y2, cid, conf, oid) in boxes:
        col   = COLORS.get(cid, CLR_WHITE)
        label = f"{CLASSES.get(cid,'?')} #{oid}  {conf:.2f}"

        # Main bounding box
        cv2.rectangle(frame, (x1, y1), (x2, y2), col, 2)

        # Corner accents (thicker L-shapes at corners)
        cl = max(12, (x2 - x1) // 5)
        for px, py, dx, dy in [(x1,y1,1,1),(x2,y1,-1,1),(x1,y2,1,-1),(x2,y2,-1,-1)]:
            cv2.line(frame, (px, py), (px + dx*cl, py), col, 4)
            cv2.line(frame, (px, py), (px, py + dy*cl), col, 4)

        # Label background + text
        (tw, th), bl = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        ly = max(y1 - 5, th + 8)
        cv2.rectangle(frame, (x1, ly - th - 6), (x1 + tw + 8, ly + 2), col, -1)
        cv2.putText(frame, label, (x1 + 4, ly - 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)

        # Centroid dot
        cx, cy = (x1+x2)//2, (y1+y2)//2
        cv2.circle(frame, (cx, cy), 5, CLR_WHITE, -1)

    # Top bar
    cv2.rectangle(frame, (0, 0), (w, 55), (0, 0, 0), -1)
    ti = sum(counts_in.values())
    to = sum(counts_out.values())
    cv2.putText(frame, f"CAMERA {cam_num}", (15, 40),
                cv2.FONT_HERSHEY_DUPLEX, 1.1, CLR_YELLOW, 2)
    cv2.putText(frame, f"IN: {ti}",  (w - 260, 40),
                cv2.FONT_HERSHEY_DUPLEX, 1.0, CLR_GREEN, 2)
    cv2.putText(frame, f"OUT: {to}", (w - 135, 40),
                cv2.FONT_HERSHEY_DUPLEX, 1.0, CLR_RED, 2)

# ─── DRAW DASHBOARD ────────────────────────────────────────────────────────────
def draw_dashboard(panel, cam_labels, all_counts_in, all_counts_out):
    panel[:] = CLR_DARK
    h, w = panel.shape[:2]

    # ── Title bar ──────────────────────────────────────────────────────────────
    cv2.rectangle(panel, (0, 0), (w, 48), (30, 30, 30), -1)
    cv2.putText(panel, "  VEHICLE COUNT DASHBOARD",
                (20, 36), cv2.FONT_HERSHEY_DUPLEX, 1.0, CLR_YELLOW, 2)
    cv2.line(panel, (0, 48), (w, 48), (60, 60, 60), 2)

    col_w   = w // 2
    xs_off  = [10, 180, 265, 355]   # column offsets: Type | IN | OUT | NET

    for idx, cam_num in enumerate(cam_labels):
        x0 = idx * col_w + 12
        ci = all_counts_in[idx]
        co = all_counts_out[idx]

        # Camera header
        cv2.rectangle(panel, (x0, 54), (x0 + col_w - 20, 82), (45, 45, 45), -1)
        cv2.putText(panel, f"  CAMERA {cam_num}",
                    (x0 + 5, 76), cv2.FONT_HERSHEY_DUPLEX, 0.82, CLR_YELLOW, 2)

        # Column headers
        xs = [x0 + o for o in xs_off]
        for hdr, x in zip(["Type", "IN", "OUT", "NET"], xs):
            cv2.putText(panel, hdr, (x, 104),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.60, CLR_GREY, 1)
        cv2.line(panel, (x0, 110), (x0 + col_w - 20, 110), (55, 55, 55), 1)

        # Vehicle rows
        row_y  = 136
        row_sp = 42          # row spacing (bigger = more breathing room)
        ti_tot = to_tot = 0
        for cid, name in CLASSES.items():
            inn = ci.get(cid, 0)
            out = co.get(cid, 0)
            net = inn - out
            ti_tot += inn; to_tot += out
            col = COLORS.get(cid, CLR_WHITE)
            nc  = CLR_GREEN if net >= 0 else CLR_RED
            # row bg on hover-style alternate
            cv2.putText(panel, f"{name:<6}", (xs[0], row_y), cv2.FONT_HERSHEY_DUPLEX, 0.72, col, 2)
            cv2.putText(panel, str(inn),     (xs[1], row_y), cv2.FONT_HERSHEY_DUPLEX, 0.72, CLR_WHITE, 2)
            cv2.putText(panel, str(out),     (xs[2], row_y), cv2.FONT_HERSHEY_DUPLEX, 0.72, CLR_WHITE, 2)
            cv2.putText(panel, f"{net:+d}",  (xs[3], row_y), cv2.FONT_HERSHEY_DUPLEX, 0.72, nc, 2)
            row_y += row_sp

        # Total row
        cv2.line(panel, (x0, row_y - 8), (x0 + col_w - 20, row_y - 8), (80, 80, 80), 1)
        nt = ti_tot - to_tot
        nc = CLR_GREEN if nt >= 0 else CLR_RED
        cv2.rectangle(panel, (x0, row_y), (x0 + col_w - 20, row_y + 38), (40, 40, 40), -1)
        cv2.putText(panel, "TOTAL",       (xs[0], row_y + 28), cv2.FONT_HERSHEY_DUPLEX, 0.85, CLR_WHITE, 2)
        cv2.putText(panel, str(ti_tot),   (xs[1], row_y + 28), cv2.FONT_HERSHEY_DUPLEX, 0.85, CLR_GREEN, 2)
        cv2.putText(panel, str(to_tot),   (xs[2], row_y + 28), cv2.FONT_HERSHEY_DUPLEX, 0.85, CLR_RED,   2)
        cv2.putText(panel, f"{nt:+d}",    (xs[3], row_y + 28), cv2.FONT_HERSHEY_DUPLEX, 0.85, nc, 2)

        # Vertical divider between cameras
        if idx == 0:
            cv2.line(panel, (col_w, 48), (col_w, h - 5), (60, 60, 60), 2)

# ─── CAMERA WORKER THREAD ──────────────────────────────────────────────────────
class CameraWorker(threading.Thread):
    def __init__(self, cam_num, video_path, model):
        super().__init__(daemon=True)
        self.cam_num     = cam_num
        self.cap         = cv2.VideoCapture(video_path)
        self.model       = model
        self.tracker     = CentroidTracker()
        self.counts_in   = defaultdict(int)
        self.counts_out  = defaultdict(int)
        self.crossed_in  = set()
        self.crossed_out = set()
        self.lock        = threading.Lock()
        self.rendered    = np.zeros((CELL_H, CELL_W, 3), dtype=np.uint8)
        self.stop_event  = threading.Event()

    def run(self):
        while not self.stop_event.is_set():
            frame = None
            for _ in range(VIDEO_SPEED):
                ret, f = self.cap.read()
                if not ret:
                    self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    ret, f = self.cap.read()
                if ret: frame = f
            if frame is None: continue

            h, w   = frame.shape[:2]
            line_y = int(h * LINE_RATIO)

            small   = cv2.resize(frame, (INFERENCE_SIZE, INFERENCE_SIZE))
            results = self.model(small, imgsz=INFERENCE_SIZE, verbose=False)
            sx, sy  = w / INFERENCE_SIZE, h / INFERENCE_SIZE

            dets  = []
            boxes = []   # (x1,y1,x2,y2, cid, conf, oid_placeholder)
            for box in results[0].boxes:
                cid  = int(box.cls[0])
                conf = float(box.conf[0])
                if cid not in CLASSES or conf < CONF_THRESH: continue
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                x1s = int(x1*sx); y1s = int(y1*sy)
                x2s = int(x2*sx); y2s = int(y2*sy)
                cx  = (x1s + x2s) // 2
                cy  = (y1s + y2s) // 2
                dets.append((cx, cy, cid))
                boxes.append((x1s, y1s, x2s, y2s, cid, conf, -1))

            tracked = self.tracker.update(dets)

            with self.lock:
                for oid, (cx, cy, cid) in tracked.items():
                    trail = self.tracker.trails[oid]
                    if len(trail) < 2: continue
                    prev_y, curr_y = trail[-2][1], trail[-1][1]
                    if oid not in self.crossed_in and prev_y < line_y <= curr_y:
                        self.crossed_in.add(oid)
                        self.counts_in[cid] += 1
                        print(f"  ✅ CAM{self.cam_num} IN  #{oid} {CLASSES[cid]:<6} | IN={sum(self.counts_in.values())}")
                    if oid not in self.crossed_out and curr_y < line_y <= prev_y:
                        self.crossed_out.add(oid)
                        self.counts_out[cid] += 1
                        print(f"  🚪 CAM{self.cam_num} OUT #{oid} {CLASSES[cid]:<6} | OUT={sum(self.counts_out.values())}")

                draw_feed(frame, self.cam_num, self.counts_in, self.counts_out,
                          line_y, tracked, boxes)
                self.rendered = cv2.resize(frame, (CELL_W, CELL_H))

    def get_frame(self):
        with self.lock: return self.rendered.copy()

    def get_counts(self):
        with self.lock: return dict(self.counts_in), dict(self.counts_out)

    def stop(self):
        self.stop_event.set()
        self.cap.release()

# ─── MAIN ──────────────────────────────────────────────────────────────────────
def main():
    model    = YOLO(MODEL_NAME)
    cam_nums = list(VIDEO_PATHS.keys())   # [2, 4]
    workers  = [CameraWorker(n, VIDEO_PATHS[n], model) for n in cam_nums]
    dashboard = np.zeros((DASH_H, WIN_W, 3), dtype=np.uint8)

    cv2.namedWindow("AI Traffic Monitor — CAM 2 & CAM 4", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("AI Traffic Monitor — CAM 2 & CAM 4", WIN_W, WIN_H)

    print(f"\n🟢 Camera 2 and Camera 4 started. Press  Q  in the window to quit.\n")
    for w in workers: w.start()

    while True:
        frames = [w.get_frame() for w in workers]
        all_in, all_out = [], []
        for w in workers:
            ci, co = w.get_counts()
            all_in.append(defaultdict(int, ci))
            all_out.append(defaultdict(int, co))

        grid = np.hstack(frames)
        draw_dashboard(dashboard, cam_nums, all_in, all_out)
        canvas = np.vstack([grid, dashboard])
        cv2.imshow("AI Traffic Monitor — CAM 2 & CAM 4", canvas)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    for w in workers: w.stop()
    cv2.destroyAllWindows()

    print("\n" + "═"*50)
    print("  📊  FINAL REPORT — CAMERA 2 & CAMERA 4")
    print("═"*50)
    for w in workers:
        ci, co = w.get_counts()
        ci = defaultdict(int, ci); co = defaultdict(int, co)
        ti = sum(ci.values()); to = sum(co.values())
        print(f"\n  🎥 CAMERA {w.cam_num}  —  IN={ti}  OUT={to}  NET={ti-to:+d}")
        print(f"  {'Type':<10} {'IN':>5} {'OUT':>5} {'NET':>5}")
        print(f"  {'-'*26}")
        for cid, name in CLASSES.items():
            inn = ci.get(cid,0); out = co.get(cid,0)
            print(f"  {name:<10} {inn:>5} {out:>5} {inn-out:>+5}")
        print(f"  {'─'*26}")
        ti = sum(ci.values()); to = sum(co.values())
        print(f"  {'TOTAL':<10} {ti:>5} {to:>5} {ti-to:>+5}")
    print("\n" + "═"*50 + "\n")

if __name__ == "__main__":
    main()
