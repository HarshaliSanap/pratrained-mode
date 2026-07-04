

import cv2
import numpy as np
import time
import json
import os
import threading

try:
    import winsound
    SOUND_AVAILABLE = True
except ImportError:
    SOUND_AVAILABLE = False

try:
    from ultralytics import YOLO
except ImportError:
    print("pip install ultralytics"); exit(1)

try:
    import pickle
    with open('threat_classifier.pkl', 'rb') as f:
        _pkl = pickle.load(f)
    PKL_CLASSIFIER = _pkl['classifier']
    PKL_SCALER     = _pkl['scaler']
    PKL_LABELS     = _pkl['labels']
    PKL_FEATURES   = _pkl['feature_names']
    PKL_AVAILABLE  = True
    print(f"✅  PKL classifier loaded: {list(PKL_LABELS.values())}")
except Exception as e:
    PKL_AVAILABLE  = False
    print(f"⚠️  PKL not loaded: {e}")

# ── Weapon class names ────────────────────────────────────────────────────────
WEAPON_NAMES = {
    "knife","gun","pistol","rifle","sword","weapon","handgun",
    "firearm","revolver","shotgun","axe","machete","grenade",
    "kukri","dagger","blade","cleaver","firearms","weapons",
    "knives","guns","pistols",
    "Knife","Gun","Pistol","Rifle","Grenade","Handgun","handgun"
}

KNIFE_NAMES = {
    "knife","knives","blade","dagger","kukri",
    "machete","sword","cleaver","axe",
    "Knife","Knives","Blade","Dagger"
}

GUN_NAMES = {
    "gun","pistol","rifle","handgun","firearm",
    "revolver","shotgun","firearms","guns","pistols","weapon","weapons",
    "Gun","Pistol","Rifle","handgun","Handgun"
}

# COCO class IDs
PERSON_ID   = 0
VEHICLE_IDS = {2, 3, 5, 7}

# ── Thresholds ────────────────────────────────────────────────────────────────
KNIFE_CONF         = 0.40
GUN_CONF           = 0.55
GRENADE_CONF       = 0.85
PERSON_CONF        = 0.70
PERSON_CONF_MOBILE = 0.35
VEHICLE_CONF       = 0.20

ZONES_FILE = "ignore_zones.json"


# ─── Alert Sound ──────────────────────────────────────────────────────────────
def play_alert(threat):
    if not SOUND_AVAILABLE:
        return
    def _play():
        if threat == "WEAPON":
            for _ in range(3):
                winsound.Beep(1200, 200)
                time.sleep(0.05)
        elif threat == "CROWD FIGHT":
            for _ in range(2):
                winsound.Beep(900, 300)
                time.sleep(0.1)
        elif threat == "OVERSPEED":
            winsound.Beep(700, 500)
    threading.Thread(target=_play, daemon=True).start()


# ═══════════════════════════════════════════════════════════════════════════════
class ZoneSelector:
    def __init__(self):
        self.zones=[]; self.drawing=False
        self.start_pt=None; self.temp_rect=None
        self.load()

    def load(self):
        if os.path.exists(ZONES_FILE):
            with open(ZONES_FILE) as f: self.zones=json.load(f)
            print(f"✅  {len(self.zones)} ignore zone(s) loaded")

    def save(self):
        with open(ZONES_FILE,"w") as f: json.dump(self.zones,f)
        print(f"💾  {len(self.zones)} zone(s) saved")

    def clear(self):
        self.zones=[]
        if os.path.exists(ZONES_FILE): os.remove(ZONES_FILE)
        print("🗑️  Zones cleared")

    def mouse_callback(self,event,x,y,flags,param):
        if event==cv2.EVENT_LBUTTONDOWN:
            self.drawing=True; self.start_pt=(x,y)
        elif event==cv2.EVENT_MOUSEMOVE and self.drawing:
            self.temp_rect=(self.start_pt[0],self.start_pt[1],x,y)
        elif event==cv2.EVENT_LBUTTONUP:
            self.drawing=False
            if self.start_pt:
                x1=min(self.start_pt[0],x); y1=min(self.start_pt[1],y)
                x2=max(self.start_pt[0],x); y2=max(self.start_pt[1],y)
                if (x2-x1)>10 and (y2-y1)>10:
                    self.zones.append([x1,y1,x2,y2])
                    print(f"  Zone: ({x1},{y1})→({x2},{y2})")
            self.temp_rect=None

    def is_in_zone(self,box):
        bx1,by1,bx2,by2=[int(v) for v in box]
        cx=(bx1+bx2)//2; cy=(by1+by2)//2
        for (zx1,zy1,zx2,zy2) in self.zones:
            if zx1<=cx<=zx2 and zy1<=cy<=zy2: return True
        return False

    def draw_zones(self,frame):
        for (x1,y1,x2,y2) in self.zones:
            ov=frame.copy()
            cv2.rectangle(ov,(x1,y1),(x2,y2),(0,0,180),-1)
            cv2.addWeighted(ov,0.15,frame,0.85,0,frame)
            cv2.rectangle(frame,(x1,y1),(x2,y2),(0,0,200),2)
            cv2.putText(frame,"IGNORE",(x1+4,y1+18),
                        cv2.FONT_HERSHEY_SIMPLEX,0.5,(0,0,200),1)
        if self.temp_rect:
            x1,y1,x2,y2=self.temp_rect
            cv2.rectangle(frame,(x1,y1),(x2,y2),(0,100,255),2)
        return frame


# ═══════════════════════════════════════════════════════════════════════════════
class SpeedEstimator:
    def __init__(self,threshold=6.0):
        self.prev_gray=None; self.threshold=threshold

    def update(self,frame,vehicle_boxes):
        gray=cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
        flag=False; max_spd=0.0
        if self.prev_gray is not None and vehicle_boxes:
            try:
                flow=cv2.calcOpticalFlowFarneback(
                    self.prev_gray,gray,None,0.5,3,15,3,5,1.2,0)
                h,w=gray.shape
                for box in vehicle_boxes:
                    x1,y1,x2,y2=[max(0,int(v)) for v in box]
                    x2=min(x2,w); y2=min(y2,h)
                    roi=flow[y1:y2,x1:x2]
                    if roi.size>0:
                        mag=np.sqrt(roi[...,0]**2+roi[...,1]**2)
                        avg=mag.mean()
                        max_spd=max(max_spd,avg)
                        if avg>self.threshold: flag=True
            except: pass
        self.prev_gray=gray
        return flag,max_spd


# ─── Rotation Detector: fan/rotating objects reject ──────────────────────────
class RotationDetector:
    def __init__(self):
        self.prev_gray = None

    def is_rotating(self, frame, box):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        result = False

        if self.prev_gray is not None:
            try:
                x1,y1,x2,y2 = [max(0,int(v)) for v in box]
                h,w = gray.shape
                x2 = min(x2,w); y2 = min(y2,h)
                roi_curr = gray[y1:y2, x1:x2]
                roi_prev = self.prev_gray[y1:y2, x1:x2]

                if roi_curr.size > 100 and roi_prev.size > 100:
                    flow = cv2.calcOpticalFlowFarneback(
                        roi_prev, roi_curr, None, 0.5,3,15,3,5,1.2,0)

                    fx, fy = flow[...,0], flow[...,1]
                    mag = np.sqrt(fx**2 + fy**2).mean()

                    angles = np.arctan2(fy, fx)
                    angle_std = np.std(angles)

                    if mag > 1.2 and angle_std > 0.6:
                        result = True
            except:
                pass

        self.prev_gray = gray
        return result


# ═══════════════════════════════════════════════════════════════════════════════
class WeaponThreatDetector:
    COLORS={
        "Safe":(0,200,0),
        "WEAPON":(0,0,255),
        "CROWD FIGHT":(0,140,255),
        "OVERSPEED":(255,80,0)
    }

    def __init__(self,
                 weapon_model="gun_detection.pt",
                 general_model="yolov8s.pt",
                 speed_threshold=6.0,
                 crowd_threshold=2):

        print(f"\n⏳  Loading WEAPON model: {weapon_model} ...")
        self.weapon_yolo  = YOLO(weapon_model)
        self.weapon_names = self.weapon_yolo.names
        print(f"✅  Weapon classes: {list(self.weapon_names.values())}")

        print(f"⏳  Loading GENERAL model: {general_model} ...")
        self.general_yolo  = YOLO(general_model)
        self.general_names = self.general_yolo.names
        print(f"✅  General model loaded")

        self.speed    = SpeedEstimator(speed_threshold)
        self.rotation = RotationDetector()
        self.crowd    = crowd_threshold
        self.zones    = ZoneSelector()
        self._pending_grenades = []

        print(f"\n⚙️  Knife conf   : {KNIFE_CONF*100:.0f}%")
        print(f"⚙️  Gun conf     : {GUN_CONF*100:.0f}%")
        print(f"⚙️  Grenade conf : {GRENADE_CONF*100:.0f}%")
        print(f"⚙️  Person conf  : {PERSON_CONF*100:.0f}%")
        print(f"⚙️  Vehicle conf : {VEHICLE_CONF*100:.0f}%")
        print(f"⚙️  Crowd thresh : {crowd_threshold}+ persons")
        print(f"\n📌  R=zone draw  S=save  C=clear  Q=quit\n")

    # ─── Knife shape check ────────────────────────────────────────────────────
    def _is_knife_shape(self, box, frame_shape):
        x1,y1,x2,y2 = box
        w = x2 - x1
        h = y2 - y1
        if w == 0 or h == 0:
            return False

        fh, fw = frame_shape[:2]

        if x1 <= 3 and h > fh * 0.50:
            return False
        if y1 <= 3 and w > fw * 0.50:
            return False
        if x2 >= fw-3 and h > fh * 0.50:
            return False
        if y2 >= fh-3 and w > fw * 0.50:
            return False

        if max(w,h) < 25:
            return False

        if max(w,h) > max(fw,fh) * 0.60:
            return False

        return True

    # ─── Weapon model ─────────────────────────────────────────────────────────
    def _parse_weapons(self, frame):
        results  = self.weapon_yolo(frame, verbose=False, imgsz=416)[0]
        weapons  = []
        all_dets = []

        for det in results.boxes:
            cid   = int(det.cls)
            cname_raw = self.weapon_names.get(cid,"").strip()
            cname = cname_raw.lower()
            conf  = float(det.conf)
            box   = det.xyxy[0].tolist()

            if cname not in WEAPON_NAMES and cname_raw not in WEAPON_NAMES:
                continue

            if self.zones.is_in_zone(box):
                continue

            if cname == "grenade" or cname_raw == "Grenade":
                if conf >= GRENADE_CONF:
                    self._pending_grenades.append((cname, conf, box))
                continue

            if cname in KNIFE_NAMES or cname_raw in KNIFE_NAMES:
                if conf >= KNIFE_CONF and self._is_knife_shape(box, frame.shape):
                    if self.rotation.is_rotating(frame, box):
                        continue
                    weapons.append((cname, conf, box))
                    all_dets.append(("weapon", cname, conf, box))
                continue

            if cname in GUN_NAMES or cname_raw in GUN_NAMES:
                if conf >= GUN_CONF:
                    weapons.append((cname, conf, box))
                    all_dets.append(("weapon", cname, conf, box))
                continue

            if conf >= GUN_CONF:
                weapons.append((cname, conf, box))
                all_dets.append(("weapon", cname, conf, box))

        return weapons, all_dets

    # ─── General model: persons + vehicles ────────────────────────────────────
    def _parse_general(self, frame):
        results  = self.general_yolo(frame, verbose=False, imgsz=416)[0]
        persons  = []
        vehicles = []
        all_dets = []
        raw_low  = []

        for det in results.boxes:
            cid   = int(det.cls)
            cname = self.general_names.get(cid,"").lower().strip()
            conf  = float(det.conf)
            box   = det.xyxy[0].tolist()

            if cid == PERSON_ID:
                if conf >= PERSON_CONF:
                    persons.append(box)
                    all_dets.append(("person", cname, conf, box))
                elif conf >= PERSON_CONF_MOBILE:
                    raw_low.append((cname, conf, box))

            elif cid in VEHICLE_IDS and conf >= VEHICLE_CONF:
                vehicles.append(box)
                all_dets.append(("vehicle", cname, conf, box))

        if len(persons) == 0 and len(raw_low) >= 3:
            for (cname, conf, box) in raw_low:
                persons.append(box)
                all_dets.append(("person", cname, conf, box))

        return persons, vehicles, all_dets

    # ─── Main process ─────────────────────────────────────────────────────────
    def process(self, frame):
        self._pending_grenades = []

        weapons, w_dets           = self._parse_weapons(frame)
        persons, vehicles, g_dets = self._parse_general(frame)

        if self._pending_grenades and len(persons) > 0:
            for item in self._pending_grenades:
                weapons.append(item)
                w_dets.append(("weapon", item[0], item[1], item[2]))

        all_dets    = w_dets + g_dets
        speed_flag, speed_val = self.speed.update(frame, vehicles)

        threat = "Safe"; detail = ""
        if weapons:
            wnames   = ", ".join(sorted(set(w[0] for w in weapons)))
            max_conf = max(w[1] for w in weapons)
            threat, detail = "WEAPON", f"{wnames} ({max_conf:.0%})"
        elif len(persons) >= self.crowd:
            threat, detail = "CROWD FIGHT", f"{len(persons)} persons"
        elif speed_flag and vehicles:
            threat, detail = "OVERSPEED", f"speed={speed_val:.1f}"

        # ── PKL Classifier backup ───────────────────────────────────────────
        if PKL_AVAILABLE and threat == "Safe":
            try:
                n_weapons  = len(weapons)
                n_persons  = len(persons)
                n_vehicles = len(vehicles)
                spd        = speed_val
                is_speed   = 1 if speed_flag else 0

                feat_dict = {
                    'weapon_count':  n_weapons,
                    'person_count':  n_persons,
                    'vehicle_count': n_vehicles,
                    'speed':         spd,
                    'is_speeding':   is_speed
                }
                feat_arr = np.array([[feat_dict.get(f, 0) for f in PKL_FEATURES]])
                feat_scaled = PKL_SCALER.transform(feat_arr)
                pred = PKL_CLASSIFIER.predict(feat_scaled)[0]
                pkl_threat = PKL_LABELS.get(pred, "Safe")

                if pkl_threat == "Weapon" and n_weapons == 0:
                    threat = "WEAPON"
                    detail = "pkl-detected"
                elif pkl_threat == "CrowdFight" and threat == "Safe":
                    threat = "CROWD FIGHT"
                    detail = f"{n_persons} persons (pkl)"
            except Exception:
                pass

        return threat, detail, all_dets, speed_val, len(persons)

    # ─── Annotate ─────────────────────────────────────────────────────────────
    def annotate(self, frame, threat, detail, all_dets,
                 spd, npersons, zone_mode, fps):
        out   = frame.copy()
        out   = self.zones.draw_zones(out)
        color = self.COLORS.get(threat,(255,255,255))
        h,w   = out.shape[:2]

        for (cat, name, conf, box) in all_dets:
            x1,y1,x2,y2 = [int(v) for v in box]
            if cat == "weapon":
                bc = (0,0,255); tk = 3
                cv2.rectangle(out,(x1-4,y1-4),(x2+4,y2+4),(0,0,150),1)
                cv2.putText(out, f"⚠ {name.upper()} {conf:.0%}",
                            (x1,y2+22), cv2.FONT_HERSHEY_DUPLEX,0.7,(0,0,255),2)
            elif cat == "person": bc=(255,180,0); tk=2
            elif cat == "vehicle": bc=(0,200,255); tk=2
            else: continue
            cv2.rectangle(out,(x1,y1),(x2,y2),bc,tk)
            cv2.putText(out, f"{name} {conf:.0%}", (x1,y1-8),
                        cv2.FONT_HERSHEY_SIMPLEX,0.55,bc,2)

        cv2.rectangle(out,(0,0),(w,60),(15,15,15),-1)
        txt = f"THREAT: {threat}"
        if detail: txt += f"  ({detail})"
        cv2.putText(out, txt, (12,42),
                    cv2.FONT_HERSHEY_DUPLEX,1.0,color,2)
        cv2.circle(out,(w-28,30),14,color,-1)

        cv2.rectangle(out,(0,h-28),(w,h),(20,20,20),-1)
        s = (f"FPS:{fps:.1f}  Persons:{npersons}/{self.crowd}"
             f"  Speed:{spd:.1f}  Zones:{len(self.zones.zones)}")
        s += "  | ✏DRAW" if zone_mode else "  | R=zone S=save C=clear Q=quit"
        cv2.putText(out, s, (8,h-8),
                    cv2.FONT_HERSHEY_SIMPLEX,0.40,
                    (0,200,255) if zone_mode else (160,160,160),1)
        return out

    # ─── Run video / webcam ───────────────────────────────────────────────────
    def run_video(self, source=0, output_path=None):
        cap = cv2.VideoCapture(source)
        if not cap.isOpened():
            print(f"❌  Cannot open: {source}"); return

        fw      = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        fh      = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps_src = cap.get(cv2.CAP_PROP_FPS) or 25.0

        writer = None
        if output_path:
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(output_path, fourcc, fps_src, (fw,fh))

        win = "Weapon & Threat Detector"
        cv2.namedWindow(win)
        zone_mode = False
        print("▶  Running ... (Q to quit)")
        fc = 0; t0 = time.time(); last_sound_time = 0.0

        while True:
            ret, frame = cap.read()
            if not ret: break
            fc += 1

            threat,detail,all_dets,spd,npersons = self.process(frame)
            elapsed = time.time()-t0
            cur_fps = fc/elapsed if elapsed>0 else 0
            annotated = self.annotate(frame, threat, detail, all_dets,
                                      spd, npersons, zone_mode, cur_fps)
            if writer: writer.write(annotated)
            cv2.imshow(win, annotated)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"): break
            elif key == ord("r"):
                zone_mode = not zone_mode
                cv2.setMouseCallback(win,
                    self.zones.mouse_callback if zone_mode
                    else lambda *a: None)
                print(f"✏  Zone draw {'ON' if zone_mode else 'OFF'}")
            elif key == ord("s"): self.zones.save()
            elif key == ord("c"): self.zones.clear()

            if threat != "Safe":
                print(f"  Frame {fc:5d}  →  {threat}: {detail}")
                now = time.time()
                if now - last_sound_time > 1.0:
                    play_alert(threat)
                    last_sound_time = now

        cap.release()
        if writer: writer.release()
        cv2.destroyAllWindows()
        print(f"\n✅  Done. {fc} frames.")

    # ─── Run single image ─────────────────────────────────────────────────────
    def run_image(self, path, output_path=None):
        frame = cv2.imread(path)
        if frame is None:
            print(f"❌  Cannot read: {path}"); return
        self._pending_grenades = []
        threat,detail,all_dets,spd,npersons = self.process(frame)
        annotated = self.annotate(frame, threat, detail, all_dets,
                                  spd, npersons, False, 0)
        print(f"Result → {threat}: {detail}  | Persons: {npersons}")
        if output_path:
            cv2.imwrite(output_path, annotated)
            print(f"Saved: {output_path}")
        cv2.imshow("Detection Result", annotated)
        cv2.waitKey(0)
        cv2.destroyAllWindows()


# ═══════════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--source",        default="0")
    p.add_argument("--output",        default=None)
    p.add_argument("--weapon_model",  default="gun_detection.pt")
    p.add_argument("--general_model", default="yolov8s.pt")
    p.add_argument("--crowd",  type=int,   default=2)
    p.add_argument("--speed",  type=float, default=6.0)
    args = p.parse_args()

    detector = WeaponThreatDetector(
        weapon_model    = args.weapon_model,
        general_model   = args.general_model,
        speed_threshold = args.speed,
        crowd_threshold = args.crowd
    )

    src = int(args.source) if args.source.isdigit() else args.source
    if isinstance(src, str) and src.lower().endswith(
            (".jpg",".jpeg",".png",".bmp")):
        detector.run_image(src, args.output)
    else:
        detector.run_video(src, args.output)