from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.optimizers import Adam
import logging
from pathlib import Path
from tensorflow.keras.preprocessing.image import ImageDataGenerator

logging.basicConfig(level=logging.INFO, format='[%(asctime)s]: %(message)s:')

class CNNTrainer:
    def __init__(self, model_config, data_dir):
        self.model_config = model_config
        self.data_dir = data_dir  # processed dataset dir (train/val/test)
        self.model = None

    def create_model(self):
        self.model = Sequential([
            Conv2D(32, (3,3), activation='relu', input_shape=self.model_config.input_shape),
            MaxPooling2D(2,2),
            Conv2D(64, (3,3), activation='relu'),
            MaxPooling2D(2,2),
            Conv2D(128, (3,3), activation='relu'),
            MaxPooling2D(2,2),
            Flatten(),
            Dense(128, activation='relu'),
            Dropout(0.5),
            Dense(1, activation='sigmoid')  # binary classification
        ])

        self.model.compile(
            optimizer=Adam(learning_rate=self.model_config.learning_rate),
            loss='binary_crossentropy',
            metrics=['accuracy']
        )

        logging.info("CNN model created successfully.")

    def train(self):
        train_dir = self.data_dir / "train"
        val_dir = self.data_dir / "val"

        train_datagen = ImageDataGenerator(rescale=1./255,rotation_range=20, width_shift_range=0.1, height_shift_range=0.1,shear_range=0.1, zoom_range=0.1, horizontal_flip=True)

        val_datagen = ImageDataGenerator(rescale=1./255)

        train_generator = train_datagen.flow_from_directory(
            train_dir,
            target_size=self.model_config.input_shape[:2],
            batch_size=self.model_config.batch_size,
            class_mode='binary'
        )

        val_generator = val_datagen.flow_from_directory(
            val_dir,
            target_size=self.model_config.input_shape[:2],
            batch_size=self.model_config.batch_size,
            class_mode='binary'
        )

        history = self.model.fit(
            train_generator,
            validation_data=val_generator,
            epochs=self.model_config.epochs
        )

        # Save model
        model_path = self.model_config.model_dir / self.model_config.model_name
        self.model.save(model_path)
        logging.info(f"Model saved at {model_path}")