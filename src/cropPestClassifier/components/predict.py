import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
from pathlib import Path

class CropPestPredictor:
    def __init__(self, model_path: str):
        self.model = load_model(model_path)
        # Binary classes
        self.class_names = ["healthy", "pest"]

    def predict_image(self, img_path: str, target_size=(224, 224)) -> str:
        img_path = Path(img_path)
        if not img_path.exists():
            raise FileNotFoundError(f"{img_path} does not exist")

        # Load and preprocess the image
        img = image.load_img(img_path, target_size=target_size)
        img_array = image.img_to_array(img) / 255.0
        img_array = np.expand_dims(img_array, axis=0)

        # Predict
        pred_prob = self.model.predict(img_array)[0][0]
        pred_class = 1 if pred_prob > 0.5 else 0
        return self.class_names[pred_class]