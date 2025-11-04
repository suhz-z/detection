import cv2

def draw_annotations(frame, annotations):
    for ann in annotations:
        x1,y1,x2,y2 = ann['box']
        # Show vehicle type, ID, speed and direction
        label = f"{str(ann.get('label','VEHICLE')).upper()} #{ann['id']} {ann['speed']:.1f} km/h {ann['direction']}"
        cv2.rectangle(frame, (x1,y1), (x2,y2), (0,255,0), 2)
        # Draw filled background for better readability
        (label_w, label_h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(frame, (x1, y1-label_h-8), (x1+label_w, y1), (0,0,0), -1)
        cv2.putText(frame, label, (x1, y1-4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1)
    return frame