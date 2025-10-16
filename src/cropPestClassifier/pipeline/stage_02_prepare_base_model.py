from cropPestClassifier.config.configuration import ConfigurationManager
from cropPestClassifier.components.prepare_base_model import PrepareBaseModel
import logging

logging.basicConfig(level=logging.INFO, format='[%(asctime)s]: %(message)s:')

def main():
    logging.info(">>>>>>> Stage 2: Prepare Base Model started <<<<<<")
    config = ConfigurationManager()
    prep_config = config.get_prepare_base_model_config()
    prep = PrepareBaseModel(prep_config)
    prep.split_and_preprocess()
    logging.info(">>>>>>> Stage 2: Prepare Base Model completed <<<<<<")

if __name__ == "__main__":
    main()