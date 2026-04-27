import os
import cv2
import numpy as np

from predictor import AgePredictor
from face_detector import FaceDetector


def evaluate(dataset_path):
    """
    Évalue le modèle sur un dataset organisé par dossiers :
    data/test/
        ├── 0-2/
        ├── 4-6/
        ├── ...
    """

    print("🔍 Chargement des modules...")
    detector = FaceDetector()
    predictor = AgePredictor()

    correct = 0
    total = 0

    print("📂 Début de l'évaluation...\n")

    # Parcours des classes (dossiers)
    for label in os.listdir(dataset_path):
        class_dir = os.path.join(dataset_path, label)

        if not os.path.isdir(class_dir):
            continue

        print(f"➡️ Classe : {label}")

        # Parcours des images
        for file in os.listdir(class_dir):
            img_path = os.path.join(class_dir, file)

            img = cv2.imread(img_path)

            if img is None:
                continue

            # 🔍 Détection du visage
            faces = detector.detect(img)

            # ⚠️ Gestion fallback si aucun visage détecté
            if len(faces) == 0:
                face = img
            else:
                x1, y1, x2, y2 = faces[0]
                face = img[y1:y2, x1:x2]

            # 🎯 Prédiction
            try:
                pred, conf, _ = predictor.predict(face)
            except Exception as e:
                print(f"Erreur prédiction : {e}")
                continue

            # 📊 Comparaison
            if pred == label:
                correct += 1

            total += 1

    print("\n==========================")
    print("📊 RÉSULTATS")
    print("==========================")

    if total == 0:
        print("❌ Aucune image valide trouvée.")
        return

    accuracy = correct / total

    print(f"Images testées : {total}")
    print(f"Correct : {correct}")
    print(f"Accuracy : {accuracy:.4f} ({accuracy*100:.2f}%)")


if __name__ == "__main__":
    evaluate("data/test")