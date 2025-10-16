import os
from cropPestClassifier.utils.common import download_file, unzip_file
from cropPestClassifier.entity.config_entity import DataIngestionConfig

class DataIngestion:
    def __init__(self, config: DataIngestionConfig):
        self.config = config

    def download_data(self):
        if not os.path.exists(self.config.local_data_file):
            download_file(self.config.source_URL, self.config.local_data_file)
        else:
            print("Data file already exists. Skipping download.")

    def extract_zip_file(self):
        unzip_file(self.config.local_data_file, self.config.unzip_dir)