import cv2
import numpy as np
from tensorflow.keras.models import load_model

AGE_CLASSES = ['0-2','4-6','8-13','15-20','25-32','38-43','48-53','60+']

class AgePredictor:
    def __init__(self):
        self.model = load_model("models/age_model.h5")

    def predict(self, face):
        face = cv2.resize(face, (128,128))
        face = face / 255.0
        face = np.expand_dims(face, axis=0)

        preds = self.model.predict(face, verbose=0)[0]

        idx = preds.argmax()
        return AGE_CLASSES[idx], float(preds[idx]), preds