from cropPestClassifier.config.configuration import ConfigurationManager
from cropPestClassifier.components.cnn_model import CNNTrainer
import logging

logging.basicConfig(level=logging.INFO, format='[%(asctime)s]: %(message)s:')

def main():
    logging.info(">>>>>>> Stage 3: CNN Training started <<<<<<")
    config = ConfigurationManager()
    cnn_config = config.get_cnn_model_config()
    data_dir = config.get_prepare_base_model_config().processed_data_dir

    trainer = CNNTrainer(cnn_config, data_dir)
    trainer.create_model()
    trainer.train()
    logging.info(">>>>>>> Stage 3: CNN Training completed <<<<<<")

if __name__ == "__main__":
    main()