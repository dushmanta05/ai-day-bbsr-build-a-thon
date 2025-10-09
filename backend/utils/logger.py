import logging
import os

if not os.path.exists(".log"):
    os.makedirs(".log")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    handlers=[
        logging.FileHandler(".log/log.txt", mode="a"),
        logging.StreamHandler(),
    ],
)
