"""Gas Sensor Array Drift Dataset loader.

Dataset: UCI Gas Sensor Array Drift Dataset
Source: https://archive.ics.uci.edu/dataset/224/gas+sensor+array+drift+dataset

The dataset contains 13,910 measurements from 16 chemical sensors
exposed to 6 different gases at various concentrations over 36 months.
The temporal nature of the data provides natural concept drift.
"""

import os
import zipfile
import tempfile
from pathlib import Path
from typing import Tuple, Optional, List
from dataclasses import dataclass

import numpy as np
import pandas as pd
import requests
import structlog

logger = structlog.get_logger()

# Dataset URL
UCI_DATASET_URL = "https://archive.ics.uci.edu/static/public/224/gas+sensor+array+drift+dataset.zip"

# Gas labels
GAS_LABELS = {
    1: "Ethanol",
    2: "Ethylene",
    3: "Ammonia",
    4: "Acetaldehyde",
    5: "Acetone",
    6: "Toluene"
}

# Number of features per sensor (8 features x 16 sensors = 128)
NUM_SENSORS = 16
FEATURES_PER_SENSOR = 8
TOTAL_FEATURES = NUM_SENSORS * FEATURES_PER_SENSOR


@dataclass
class GasSensorData:
    """Container for gas sensor dataset."""

    features: np.ndarray  # Shape: (n_samples, 128)
    labels: np.ndarray  # Gas type labels
    concentrations: np.ndarray  # Gas concentrations
    batch_ids: np.ndarray  # Batch IDs (1-10 for temporal ordering)

    @property
    def n_samples(self) -> int:
        return len(self.features)

    @property
    def n_features(self) -> int:
        return self.features.shape[1]

    def get_batch(self, batch_id: int) -> "GasSensorData":
        """Get data for a specific batch."""
        mask = self.batch_ids == batch_id
        return GasSensorData(
            features=self.features[mask],
            labels=self.labels[mask],
            concentrations=self.concentrations[mask],
            batch_ids=self.batch_ids[mask]
        )

    def get_batches_range(self, start: int, end: int) -> "GasSensorData":
        """Get data for a range of batches (inclusive)."""
        mask = (self.batch_ids >= start) & (self.batch_ids <= end)
        return GasSensorData(
            features=self.features[mask],
            labels=self.labels[mask],
            concentrations=self.concentrations[mask],
            batch_ids=self.batch_ids[mask]
        )


class GasSensorLoader:
    """Loader for UCI Gas Sensor Array Drift Dataset."""

    def __init__(self, data_dir: Optional[str] = None):
        """
        Initialize the loader.

        Args:
            data_dir: Directory to store/load dataset.
                     If None, uses temp directory.
        """
        self.data_dir = Path(data_dir) if data_dir else Path(tempfile.gettempdir()) / "gas_sensor_data"
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self._data: Optional[GasSensorData] = None

    def download(self, force: bool = False) -> Path:
        """
        Download the dataset from UCI repository.

        Args:
            force: If True, re-download even if exists.

        Returns:
            Path to the extracted data directory.
        """
        zip_path = self.data_dir / "gas_sensor.zip"
        extract_dir = self.data_dir / "extracted"

        if extract_dir.exists() and not force:
            logger.info("Dataset already downloaded", path=str(extract_dir))
            return extract_dir

        logger.info("Downloading Gas Sensor dataset from UCI...")

        response = requests.get(UCI_DATASET_URL, stream=True)
        response.raise_for_status()

        with open(zip_path, "wb") as f:
            for chunk in response.iter_content(chunk_size=8192):
                f.write(chunk)

        logger.info("Extracting dataset...")
        with zipfile.ZipFile(zip_path, "r") as zip_ref:
            zip_ref.extractall(extract_dir)

        # Clean up zip file
        zip_path.unlink()

        logger.info("Dataset downloaded and extracted", path=str(extract_dir))
        return extract_dir

    def _parse_dat_file(self, filepath: Path) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Parse a single .dat file from the dataset.

        Each line format: label index1:value1 index2:value2 ... index128:value128
        Example: 1 1:15596.162100 2:1.868245 3:2.371604 ...

        Returns:
            Tuple of (features, labels, concentrations)
        """
        features_list = []
        labels_list = []
        concentrations_list = []

        with open(filepath, "r") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue

                # Split by whitespace
                parts = line.split()
                if len(parts) < 2:
                    continue

                # First element is the label
                try:
                    label = int(parts[0])
                except ValueError:
                    continue

                # Parse feature values (format: "index:value")
                features = np.zeros(TOTAL_FEATURES)
                for feat in parts[1:]:
                    if ":" in feat:
                        try:
                            idx, val = feat.split(":")
                            idx = int(idx)
                            if 1 <= idx <= TOTAL_FEATURES:
                                features[idx - 1] = float(val)
                        except (ValueError, IndexError):
                            continue

                features_list.append(features)
                labels_list.append(label)
                concentrations_list.append(0.0)  # No concentration in this format

        return (
            np.array(features_list),
            np.array(labels_list),
            np.array(concentrations_list)
        )

    def load(self, force_download: bool = False) -> GasSensorData:
        """
        Load the complete dataset.

        Args:
            force_download: If True, re-download the dataset.

        Returns:
            GasSensorData containing all batches.
        """
        if self._data is not None and not force_download:
            return self._data

        extract_dir = self.download(force=force_download)

        all_features = []
        all_labels = []
        all_concentrations = []
        all_batch_ids = []

        # Find all batch files
        batch_files = sorted(extract_dir.rglob("batch*.dat"))

        if not batch_files:
            # Try alternative structure
            batch_files = sorted(extract_dir.rglob("*.dat"))

        logger.info(f"Found {len(batch_files)} batch files")

        for batch_file in batch_files:
            # Extract batch ID from filename
            batch_name = batch_file.stem
            try:
                batch_id = int("".join(filter(str.isdigit, batch_name)))
            except ValueError:
                batch_id = 1

            logger.info(f"Loading batch {batch_id}: {batch_file.name}")

            features, labels, concentrations = self._parse_dat_file(batch_file)

            if len(features) > 0:
                all_features.append(features)
                all_labels.append(labels)
                all_concentrations.append(concentrations)
                all_batch_ids.append(np.full(len(features), batch_id))

        if not all_features:
            raise ValueError("No data loaded from dataset files")

        self._data = GasSensorData(
            features=np.vstack(all_features),
            labels=np.concatenate(all_labels),
            concentrations=np.concatenate(all_concentrations),
            batch_ids=np.concatenate(all_batch_ids)
        )

        logger.info(
            "Dataset loaded successfully",
            n_samples=self._data.n_samples,
            n_features=self._data.n_features,
            n_batches=len(np.unique(self._data.batch_ids))
        )

        return self._data

    def get_batches(self) -> List[int]:
        """Get list of available batch IDs."""
        if self._data is None:
            self.load()
        return sorted(np.unique(self._data.batch_ids).tolist())


def load_gas_sensor_data(data_dir: Optional[str] = None) -> GasSensorData:
    """
    Convenience function to load gas sensor data.

    Args:
        data_dir: Directory to store/load dataset.

    Returns:
        GasSensorData object.
    """
    loader = GasSensorLoader(data_dir=data_dir)
    return loader.load()


if __name__ == "__main__":
    # Test loading
    data = load_gas_sensor_data()
    print(f"Loaded {data.n_samples} samples with {data.n_features} features")
    print(f"Batches: {np.unique(data.batch_ids)}")
    print(f"Labels: {np.unique(data.labels)}")
