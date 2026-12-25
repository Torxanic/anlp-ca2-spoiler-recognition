import kagglehub
from kagglehub import KaggleDatasetAdapter
from pathlib import Path
import pandas as pd

class imdb_kaggle_api:
    """
    Class to interact with the IMDB Kaggle dataset.
    """
    def __init__(self):
        self.dataset_adapter = KaggleDatasetAdapter()

    def download_dataset(self, dataset_name: str, output_dir: str) -> pd.DataFrame:
        """
        Downloads the specified dataset from Kaggle and returns it as a pandas DataFrame.
        """
        path = Path(output_dir) / f"{dataset_name}.json"
        self.dataset_adapter.dataset_download(
            dataset_name,
            path=path.name,
            output_dir=str(output_dir),
        )
        df = pd.read_json(path, lines=True, convert_dates=False,
                          dtype={"movie_id": str, "user_id": str})
        return df