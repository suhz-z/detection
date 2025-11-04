from ultralytics import YOLO
import cv2

class YOLODetector:
    def __init__(self, model_path='yolov8n.pt', conf_thres=0.4, iou_thres=0.45):
        """Wrapper around ultralytics.YOLO that keeps detection thresholds.

        Args:
            model_path: path to YOLO model file
            conf_thres: confidence threshold to filter detections
            iou_thres: iou threshold passed to the model
        """
        self.model = YOLO(model_path)
        self.conf_thres = conf_thres
        self.iou_thres = iou_thres

    def detect(self, frame):
        # call model with desired thresholds; handle different return types
        results = self.model(frame, conf=self.conf_thres, iou=self.iou_thres, verbose=False)
        r = results[0] if isinstance(results, (list, tuple)) else results
        detections = []
        for box in r.boxes:
            # box.xyxy may be a tensor; convert to numpy
            xyxy = box.xyxy[0].cpu().numpy()
            x1, y1, x2, y2 = map(float, xyxy)
            conf = float(box.conf.cpu().numpy())
            cls = int(box.cls.cpu().numpy())
            if conf < self.conf_thres:
                continue
            # include class name for later annotation
            class_name = self.model.names[cls] if hasattr(self.model, 'names') else str(cls)
            detections.append([x1, y1, x2, y2, conf, cls, class_name])
        return detections