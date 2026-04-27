import cv2

class FaceDetector:
    def __init__(self):
        self.net = cv2.dnn.readNetFromTensorflow(
            "models/opencv_face_detector_uint8.pb",
            "models/opencv_face_detector.pbtxt"
        )

    def detect(self, image):
        h, w = image.shape[:2]
        blob = cv2.dnn.blobFromImage(image, 1.0, (300, 300),
                                     (104, 117, 123))

        self.net.setInput(blob)
        detections = self.net.forward()

        faces = []
        for i in range(detections.shape[2]):
            conf = detections[0, 0, i, 2]

            if conf > 0.6:
                box = detections[0, 0, i, 3:7] * [w, h, w, h]
                x1, y1, x2, y2 = box.astype(int)
                faces.append((x1, y1, x2, y2))

        return faces