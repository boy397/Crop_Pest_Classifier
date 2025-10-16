from cropPestClassifier.config.configuration import ConfigurationManager
from cropPestClassifier.components.data_ingestion import DataIngestion
import logging

STAGE_NAME = "Data Ingestion Stage"

def main():
    config = ConfigurationManager()
    data_ingestion_config = config.get_data_ingestion_config()
    data_ingestion = DataIngestion(data_ingestion_config)
    
    data_ingestion.download_data()
    data_ingestion.extract_zip_file()

if __name__ == '__main__':
    try:
        logging.info(f">>>>>> stage {STAGE_NAME} started <<<<<<")
        main()
        logging.info(f">>>>>> stage {STAGE_NAME} completed <<<<<<\n\nx================x")
    except Exception as e:
        logging.exception(e)
        raise e