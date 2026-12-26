from sklearn.model_selection import train_test_split
from anlp_ca2_spoiler_recognition.data_source.imdb_kaggle_api import IMDBKaggleAPI


SEED = 42


def split_data(data_size=None):
    """
    Splits the dataset into training, validation, and test sets.
    """
    data = IMDBKaggleAPI().download_dataset()

    if(data_size is not None):
        data, _ = train_test_split(
            data,
            train_size=data_size,
            stratify=data['is_spoiler'],
            random_state=SEED
    
    )

    train, temp = train_test_split(data, test_size=0.4, random_state=SEED)

    # Die restlichen 40% halbieren -> je 20% Validate und Test
    validate, test = train_test_split(temp, test_size=0.5, random_state=SEED)

    return train, validate, test