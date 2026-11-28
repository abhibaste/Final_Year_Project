import cv2
import numpy as np
from collections import defaultdict
import time

# ─── Settings ────────────────────────────────────────────────────────────────
# Use ONNX model so we don't need heavy ultralytics/pytorch!
MODEL_PATH = 'yolov8n.onnx' 
CONF_THRESH = 0.40
INFERENCE_SIZE = 320 # Low resolution for Raspberry Pi speed
FRAME_SKIP = 2       # Skip every 2nd frame

ENTRY_LINE_RATIO = 0.60
EXIT_LINE_RATIO  = 0.65

VEHICLE_CLASSES = {2: "Car", 3: "Motorcycle", 5: "Bus", 7: "Truck"}
CLASS_COLORS    = {2: (0,220,0), 3: (220,0,220), 5: (0,160,255), 7: (0,0,220)}
ENTRY_LINE_COLOR = (0, 255, 255)
EXIT_LINE_COLOR  = (0,  80, 255)

# ─── Init ───────────────────────────────────────────────────────────────────
print("Loading Lightweight ONNX model using OpenCV...")
# Load native OpenCV YOLO engine
net = cv2.dnn.readNet(MODEL_PATH)
net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
print("Model loaded successfully!")

cap = cv2.VideoCapture(0)
display_w, display_h = 640, 480
cap.set(cv2.CAP_PROP_FRAME_WIDTH, display_w)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, display_h)

entry_y = int(display_h * ENTRY_LINE_RATIO)
exit_y  = int(display_h * EXIT_LINE_RATIO)

counts_entry  = defaultdict(int)
counts_exit   = defaultdict(int)
crossed_entry = set()
crossed_exit  = set()
trails        = defaultdict(list)
objects       = {}
cls_map       = {}
lost_count    = {}
next_id       = [0]

frame_idx = 0

print("Starting Camera... Press 'q' to quit.")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame_idx += 1
    if frame_idx % FRAME_SKIP != 0:
        continue

    frame = cv2.resize(frame, (display_w, display_h))

    # ── OpenCV ONNX Inference ──────────────────────────────────────────────
    blob = cv2.dnn.blobFromImage(frame, 1/255.0, (INFERENCE_SIZE, INFERENCE_SIZE), swapRB=True, crop=False)
    net.setInput(blob)
    preds = net.forward() # YOLOv8 outputs shape (1, 84, 8400)
    
    # Transpose matrix to iterate over 8400 detections
    preds = np.squeeze(preds).T 
    
    boxes = []
    confidences = []
    class_ids = []
    
    x_factor = display_w / INFERENCE_SIZE
    y_factor = display_h / INFERENCE_SIZE
    
    for row in preds:
        classes_scores = row[4:]
        max_score = np.amax(classes_scores)
        
        if max_score >= CONF_THRESH:
            class_id = np.argmax(classes_scores)
            if class_id in VEHICLE_CLASSES:
                x, y, w, h = row[0], row[1], row[2], row[3]
                left = int((x - w/2) * x_factor)
                top = int((y - h/2) * y_factor)
                width = int(w * x_factor)
                height = int(h * y_factor)
                
                class_ids.append(class_id)
                confidences.append(float(max_score))
                boxes.append([left, top, width, height])
                
    # Filter overlapping boxes
    indices = cv2.dnn.NMSBoxes(boxes, confidences, CONF_THRESH, 0.45)
    
    detections = []
    if len(indices) > 0:
        for i in indices.flatten():
            x, y, w, h = boxes[i]
            cx, cy = x + w//2, y + h//2
            detections.append((cx, cy, class_ids[i], x, y, x+w, y+h, confidences[i]))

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
            
            diff = obj_pts[:,None] - det_pts[None,:]
            cost = np.sqrt((diff ** 2).sum(axis=2))
            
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
        cv2.putText(frame, f"{label} {conf:.2f}", (x1, y1-6), cv2.FONT_HERSHEY_DUPLEX, 0.5, color, 1)
        cv2.circle(frame, (cx, cy), 4, color, -1)

    # ── Dashboard overlay math ────────────────────────────────────────────
    total_in  = sum(counts_entry.values())
    total_out = sum(counts_exit.values())
    net       = total_in - total_out

    # ── Draw Black GUI window ──────────────────────────────────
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

    # Label bar
    bar = frame.copy()
    cv2.rectangle(bar, (0,0), (display_w, 32), (20,20,20), -1)
    cv2.addWeighted(bar, 0.6, frame, 0.4, 0, frame)
    cv2.putText(frame, "  RASPBERRY PI CAMERA (OpenCV) | Press 'q' to stop",
                (8, 22), cv2.FONT_HERSHEY_DUPLEX, 0.5, (0,255,150), 1)

    if (frame_idx // 15) % 2 == 0:
        cv2.circle(frame, (display_w-20, 18), 7, (0,0,255), -1)
        cv2.putText(frame, "REC", (display_w-55, 23), cv2.FONT_HERSHEY_DUPLEX, 0.45, (0,0,255), 1)

    # Show on screen
    cv2.imshow("Raspberry Pi - YOLO Detection", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
