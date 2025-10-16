from dataclasses import dataclass
from pathlib import Path

@dataclass(frozen=True)
class DataIngestionConfig:
    root_dir: Path
    source_URL: str
    local_data_file: Path
    unzip_dir: Path


@dataclass
class PrepareBaseModelConfig:
    raw_data_dir: Path        # Path to extracted images
    processed_data_dir: Path  # Where preprocessed images will be saved
    img_size: int = 224       # Resize to 224x224 (default for CNN)
    test_size: float = 0.1
    val_size: float = 0.2


@dataclass
class CNNModelConfig:
    input_shape: tuple = (224, 224, 3)
    batch_size: int = 32
    epochs: int = 20
    learning_rate: float = 1e-3
    model_dir: Path = Path("artifacts/models")
    model_name: str = "crop_pest_classifier.h5"