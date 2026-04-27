from tensorflow.keras import layers, models

def create_age_model(input_shape=(128, 128, 3), num_classes=8):
    """
    Crée un modèle CNN pour la classification d'âge (Adience - 8 classes)
    """

    model = models.Sequential(name="Age_Detection_CNN")

    # ✅ Input propre (corrige le warning Keras)
    model.add(layers.Input(shape=input_shape))

    # 🔹 Bloc 1
    model.add(layers.Conv2D(32, (3, 3), activation='relu', padding='same'))
    model.add(layers.BatchNormalization())
    model.add(layers.MaxPooling2D((2, 2)))

    # 🔹 Bloc 2
    model.add(layers.Conv2D(64, (3, 3), activation='relu', padding='same'))
    model.add(layers.BatchNormalization())
    model.add(layers.MaxPooling2D((2, 2)))

    # 🔹 Bloc 3
    model.add(layers.Conv2D(128, (3, 3), activation='relu', padding='same'))
    model.add(layers.BatchNormalization())
    model.add(layers.MaxPooling2D((2, 2)))

    # 🔹 Bloc 4 (ajout pour améliorer performance)
    model.add(layers.Conv2D(256, (3, 3), activation='relu', padding='same'))
    model.add(layers.BatchNormalization())
    model.add(layers.MaxPooling2D((2, 2)))

    # 🔹 Flatten + Dense
    model.add(layers.Flatten())

    model.add(layers.Dense(512, activation='relu'))
    model.add(layers.BatchNormalization())
    model.add(layers.Dropout(0.5))

    model.add(layers.Dense(256, activation='relu'))
    model.add(layers.Dropout(0.3))

    # 🔹 Sortie (8 classes Adience)
    model.add(layers.Dense(num_classes, activation='softmax'))

    return model


# 🔍 Pour tester rapidement le modèle seul
if __name__ == "__main__":
    model = create_age_model()
    model.summary()