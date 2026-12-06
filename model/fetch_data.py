"""Download the exact California housing CSV used by the training scripts."""

import ssl
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

import certifi

from housing_data import DATA_PATH, DATA_SHA256


DATA_URL = (
    "https://raw.githubusercontent.com/ageron/handson-ml2/"
    "aa555aa16b9d0af6c84e67c7757f3317d05acb12/datasets/housing/housing.csv"
)


def fetch_data():
    if DATA_PATH.exists():
        if sha256(DATA_PATH.read_bytes()).hexdigest() != DATA_SHA256:
            raise ValueError("Existing data/housing.csv differs from the pinned dataset. Move it aside first.")
        print("Verified existing data/housing.csv.")
        return

    context = ssl.create_default_context()
    context.load_verify_locations(cafile=certifi.where())
    with urlopen(DATA_URL, timeout=60, context=context) as response:
        content = response.read(2_000_000)
    if sha256(content).hexdigest() != DATA_SHA256:
        raise ValueError("The downloaded CSV does not match the expected SHA-256 checksum.")

    DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=DATA_PATH.parent, prefix=".housing-", delete=False) as temp:
        temporary_path = Path(temp.name)
    try:
        temporary_path.write_bytes(content)
        temporary_path.replace(DATA_PATH)
    finally:
        temporary_path.unlink(missing_ok=True)
    print("Downloaded and verified data/housing.csv.")


if __name__ == "__main__":
    try:
        fetch_data()
    except (OSError, ValueError) as error:
        raise SystemExit(f"Could not prepare the dataset. {error}") from error
