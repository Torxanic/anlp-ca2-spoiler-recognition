# Install dependencies as needed:
# pip install kagglehub[pandas-datasets]
import kagglehub
from kagglehub import KaggleDatasetAdapter

DATA_DIR = Path("data")
path = DATA_DIR / "IMDB_reviews.json"

# Set the path to the file you'd like to load
file_path = ""

df = kagglehub.dataset_download(
                "rmisra/imdb-spoiler-dataset",
                path=path.name,
                output_dir=str(DATA_DIR),
            )

print("First 5 records:", df.head())