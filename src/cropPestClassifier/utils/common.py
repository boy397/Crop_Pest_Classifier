import os
import yaml
import zipfile
import requests
from pathlib import Path
import logging

def read_yaml(path_to_yaml: Path) -> dict:
    with open(path_to_yaml) as yaml_file:
        content = yaml.safe_load(yaml_file)
    logging.info(f"YAML file: {path_to_yaml} loaded successfully.")
    return content

def create_directories(path_to_directories: list):
    for path in path_to_directories:
        os.makedirs(path, exist_ok=True)
        logging.info(f"Created directory at: {path}")

def download_file(url: str, save_path: Path):
    response = requests.get(url)
    with open(save_path, "wb") as f:
        f.write(response.content)
    logging.info(f"Downloaded file from {url} to {save_path}")

def unzip_file(zip_path: Path, extract_to: Path):
    with zipfile.ZipFile(zip_path, 'r') as zip_ref:
        zip_ref.extractall(extract_to)
    logging.info(f"Extracted {zip_path} to {extract_to}")