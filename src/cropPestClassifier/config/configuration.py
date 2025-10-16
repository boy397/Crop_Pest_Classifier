from cropPestClassifier.entity.config_entity import DataIngestionConfig
from cropPestClassifier.utils.common import read_yaml, create_directories
from cropPestClassifier.entity.config_entity import PrepareBaseModelConfig
from cropPestClassifier.entity.config_entity import CNNModelConfig
from pathlib import Path
import logging

logging.basicConfig(level=logging.INFO, format='[%(asctime)s]: %(message)s:')

class ConfigurationManager:
    def __init__(self, config_filepath: Path = None):
        """
        Reads the config.yaml file.
        If no path is given, it resolves it relative to the project root.
        """
        if config_filepath is None:
            # Get the project root dynamically (4 levels up from this file)
            project_root = Path(__file__).resolve().parent.parent.parent.parent
            config_filepath = project_root / "config" / "config.yaml"

        if not config_filepath.exists():
            raise FileNotFoundError(f"Config file not found at: {config_filepath}")

        logging.info(f"Loading config file from: {config_filepath}")
        self.config = read_yaml(config_filepath)

    def get_data_ingestion_config(self) -> DataIngestionConfig:
        config = self.config["data_ingestion"]

        create_directories([config["root_dir"]])

        data_ingestion_config = DataIngestionConfig(
            root_dir=Path(config["root_dir"]),
            source_URL=config["source_URL"],
            local_data_file=Path(config["local_data_file"]),
            unzip_dir=Path(config["unzip_dir"])
        )
        return data_ingestion_config
    
    def get_prepare_base_model_config(self) -> PrepareBaseModelConfig:
        config = self.config["prepare_base_model"]
        create_directories([config["processed_data_dir"]])

        data_prep_config = PrepareBaseModelConfig(
            raw_data_dir=Path(config["raw_data_dir"]),
            processed_data_dir=Path(config["processed_data_dir"]),
            img_size=config.get("img_size", 224),
            test_size=config.get("test_size", 0.1),
            val_size=config.get("val_size", 0.2)
        )
        return data_prep_config
    
    def get_cnn_model_config(self) -> CNNModelConfig:
        config = self.config.get("cnn_model", {})
        create_directories([config.get("model_dir", "artifacts/models")])

        return CNNModelConfig(
            input_shape=tuple(config.get("input_shape", (224, 224, 3))),
            batch_size=config.get("batch_size", 32),
            epochs=config.get("epochs", 20),
            learning_rate=config.get("learning_rate", 1e-3),
            model_dir=Path(config.get("model_dir", "artifacts/models")),
            model_name=config.get("model_name", "crop_pest_classifier.h5")
        )