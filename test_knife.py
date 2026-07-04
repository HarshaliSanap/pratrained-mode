from ultralytics import YOLO
import cv2

m = YOLO('gun_detection.pt')
cap = cv2.VideoCapture(0)

print("Camera समोर knife धरा... 5 seconds")
print("Press Q to quit early")

import time
start = time.time()
while time.time() - start < 5:
    ret, frame = cap.read()
    if not ret: break
    
    r = m(frame, conf=0.01)[0]
    found = False
    for d in r.boxes:
        name = m.names[int(d.cls)]
        conf = float(d.conf)
        box  = d.xyxy[0].tolist()
        x1,y1,x2,y2 = box
        w = x2-x1; h = y2-y1
        ratio = max(w,h)/min(w,h) if min(w,h)>0 else 0
        print(f"  {name}  conf={conf:.2f}  size={int(w)}x{int(h)}  ratio={ratio:.1f}  x1={int(x1)}")
        found = True
    if not found:
        print("  -- काहीच detect नाही --")
    
    cv2.imshow("Test", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()