from sklearn.datasets import fetch_california_housing

FEATURES = [
    "MedInc", "HouseAge", "AveRooms", "AveBedrms",
    "Population", "AveOccup", "Latitude", "Longitude"
]
TARGET = "MedHouseVal"

def load_data():
    """Load the California Housing dataset as a pandas DataFrame."""
    bunch = fetch_california_housing(as_frame=True)
    X = bunch.data[FEATURES].copy()
    y = bunch.target.copy()
    return X, y
