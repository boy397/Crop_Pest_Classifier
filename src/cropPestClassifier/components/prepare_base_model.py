import os
from pathlib import Path
from sklearn.model_selection import train_test_split
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import shutil
import logging

logging.basicConfig(level=logging.INFO, format='[%(asctime)s]: %(message)s:')

class PrepareBaseModel:
    def __init__(self, config):
        self.config = config

    def split_and_preprocess(self):
        raw_dir = self.config.raw_data_dir
        processed_dir = self.config.processed_data_dir
        img_size = self.config.img_size

        # Create train, val, test directories
        for split in ["train", "val", "test"]:
            split_dir = processed_dir / split
            os.makedirs(split_dir, exist_ok=True)

        # List class folders
        classes = [d for d in os.listdir(raw_dir) if os.path.isdir(raw_dir / d)]

        for cls in classes:
            cls_path = raw_dir / cls
            images = [f for f in cls_path.iterdir() if f.suffix.lower() in [".jpg", ".jpeg", ".png"]]

            train_val, test = train_test_split(images, test_size=self.config.test_size, random_state=42)
            train, val = train_test_split(train_val, test_size=self.config.val_size, random_state=42)

            for split_name, split_data in zip(["train", "val", "test"], [train, val, test]):
                split_cls_dir = processed_dir / split_name / cls
                os.makedirs(split_cls_dir, exist_ok=True)
                for img in split_data:
                    shutil.copy(img, split_cls_dir)

        logging.info(f"Data split into train/val/test and saved at {processed_dir}")