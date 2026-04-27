from data_preprocessing import create_data_generators
from model import create_age_model
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from tensorflow.keras.optimizers import Adam

def main():

    train_dir = 'data/train'
    val_dir = 'data/val'
    test_dir = 'data/test'

    target_size = (128,128)
    batch_size = 32
    epochs = 30

    train_gen, val_gen, _ = create_data_generators(
        train_dir, val_dir, test_dir, target_size, batch_size
    )

    model = create_age_model()

    model.compile(
        optimizer=Adam(0.001),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )

    callbacks = [
        EarlyStopping(patience=5, restore_best_weights=True),
        ModelCheckpoint('models/age_model.h5', save_best_only=True)
    ]

    model.fit(
        train_gen,
        epochs=epochs,
        validation_data=val_gen,
        callbacks=callbacks
    )

if __name__ == "__main__":
    main()