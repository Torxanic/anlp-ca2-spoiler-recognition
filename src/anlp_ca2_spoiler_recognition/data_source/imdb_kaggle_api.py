import kagglehub
from pathlib import Path
import pandas as pd

class IMDBKaggleAPI:
    """
    Class to interact with the IMDB Kaggle dataset.
    """
    def __init__(self):
        pass

    def download_dataset(self) -> pd.DataFrame:
        """
        Downloads the specified dataset from Kaggle and returns it as a pandas DataFrame.
        """
        dataset_name = "rmisra/imdb-spoiler-dataset"
        DATA_DIR = Path("data")
        path = DATA_DIR / "IMDB_reviews.json"
        kagglehub.dataset_download(
            dataset_name,
            path=path.name,
            output_dir=str(DATA_DIR),
        )
        df = pd.read_json(path, lines=True, convert_dates=False,
                          dtype={"movie_id": str, "user_id": str})
        return df