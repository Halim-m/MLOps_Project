"""Sliding window processor for stream-like data delivery.

Implements custom sliding window for more frequent drift detection
opportunities with configurable window and slide sizes.
"""

from dataclasses import dataclass, field
from typing import Iterator, List, Optional, Dict, Any
from datetime import datetime
import numpy as np
import structlog

logger = structlog.get_logger()


@dataclass
class WindowConfig:
    """Configuration for sliding window processor."""

    window_size: int = 500  # Number of samples per window
    slide_size: int = 100  # Samples to slide (smaller = more overlap)
    min_samples: int = 100  # Minimum samples to yield a window

    def __post_init__(self):
        if self.slide_size > self.window_size:
            raise ValueError("slide_size cannot be greater than window_size")
        if self.min_samples > self.window_size:
            raise ValueError("min_samples cannot be greater than window_size")

    @property
    def overlap_ratio(self) -> float:
        """Calculate overlap ratio between consecutive windows."""
        return 1 - (self.slide_size / self.window_size)


@dataclass
class Window:
    """A single data window with metadata."""

    window_id: str
    window_index: int
    data: np.ndarray
    labels: Optional[np.ndarray] = None
    batch_ids: Optional[np.ndarray] = None
    timestamp: datetime = field(default_factory=datetime.now)
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def size(self) -> int:
        return len(self.data)

    @property
    def n_features(self) -> int:
        return self.data.shape[1] if len(self.data.shape) > 1 else 0

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for serialization."""
        return {
            "window_id": self.window_id,
            "window_index": self.window_index,
            "size": self.size,
            "n_features": self.n_features,
            "timestamp": self.timestamp.isoformat(),
            "metadata": self.metadata
        }


class SlidingWindowProcessor:
    """
    Implements custom sliding window for stream-like data delivery.

    The smaller slide_size enables more frequent drift detection
    opportunities while maintaining context through overlapping windows.

    Example:
        >>> config = WindowConfig(window_size=500, slide_size=100)
        >>> processor = SlidingWindowProcessor(config)
        >>> for window in processor.process(features, labels):
        ...     print(f"Window {window.window_index}: {window.size} samples")
    """

    def __init__(self, config: Optional[WindowConfig] = None):
        """
        Initialize the processor.

        Args:
            config: Window configuration. Uses defaults if None.
        """
        self.config = config or WindowConfig()
        self._window_index = 0
        self._buffer_data: List[np.ndarray] = []
        self._buffer_labels: List[np.ndarray] = []
        self._buffer_batch_ids: List[np.ndarray] = []

    def reset(self):
        """Reset the processor state."""
        self._window_index = 0
        self._buffer_data = []
        self._buffer_labels = []
        self._buffer_batch_ids = []

    def _generate_window_id(self) -> str:
        """Generate unique window ID."""
        return f"window_{self._window_index}_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}"

    def process(
        self,
        data: np.ndarray,
        labels: Optional[np.ndarray] = None,
        batch_ids: Optional[np.ndarray] = None
    ) -> Iterator[Window]:
        """
        Process data array into sliding windows.

        Args:
            data: Feature array of shape (n_samples, n_features)
            labels: Optional labels array
            batch_ids: Optional batch IDs for drift context

        Yields:
            Window objects containing windowed data.
        """
        n_samples = len(data)

        if n_samples < self.config.min_samples:
            logger.warning(
                "Not enough samples for windowing",
                n_samples=n_samples,
                min_required=self.config.min_samples
            )
            return

        logger.info(
            "Processing data into windows",
            n_samples=n_samples,
            window_size=self.config.window_size,
            slide_size=self.config.slide_size
        )

        start_idx = 0
        while start_idx + self.config.min_samples <= n_samples:
            end_idx = min(start_idx + self.config.window_size, n_samples)
            actual_size = end_idx - start_idx

            # Create window
            window_data = data[start_idx:end_idx]
            window_labels = labels[start_idx:end_idx] if labels is not None else None
            window_batch_ids = batch_ids[start_idx:end_idx] if batch_ids is not None else None

            # Calculate metadata
            metadata = {
                "start_idx": start_idx,
                "end_idx": end_idx,
                "actual_size": actual_size,
                "window_size": self.config.window_size,
                "slide_size": self.config.slide_size,
                "overlap_ratio": self.config.overlap_ratio,
                "is_full_window": actual_size == self.config.window_size
            }

            if window_batch_ids is not None:
                metadata["batch_range"] = (
                    int(window_batch_ids.min()),
                    int(window_batch_ids.max())
                )

            window = Window(
                window_id=self._generate_window_id(),
                window_index=self._window_index,
                data=window_data,
                labels=window_labels,
                batch_ids=window_batch_ids,
                metadata=metadata
            )

            self._window_index += 1
            yield window

            # Slide forward
            start_idx += self.config.slide_size

            # Stop if we can't create another meaningful window
            if start_idx + self.config.min_samples > n_samples:
                break

        logger.info(
            "Windowing complete",
            total_windows=self._window_index
        )

    def add_to_buffer(
        self,
        data: np.ndarray,
        labels: Optional[np.ndarray] = None,
        batch_ids: Optional[np.ndarray] = None
    ) -> Iterator[Window]:
        """
        Add data to buffer and yield complete windows.

        Useful for streaming data where samples arrive incrementally.

        Args:
            data: New data to add
            labels: Optional labels
            batch_ids: Optional batch IDs

        Yields:
            Complete Window objects when buffer has enough data.
        """
        self._buffer_data.append(data)
        if labels is not None:
            self._buffer_labels.append(labels)
        if batch_ids is not None:
            self._buffer_batch_ids.append(batch_ids)

        # Combine buffer
        combined_data = np.vstack(self._buffer_data)
        combined_labels = np.concatenate(self._buffer_labels) if self._buffer_labels else None
        combined_batch_ids = np.concatenate(self._buffer_batch_ids) if self._buffer_batch_ids else None

        # Yield windows while we have enough data
        while len(combined_data) >= self.config.window_size:
            window_data = combined_data[:self.config.window_size]
            window_labels = combined_labels[:self.config.window_size] if combined_labels is not None else None
            window_batch_ids = combined_batch_ids[:self.config.window_size] if combined_batch_ids is not None else None

            metadata = {
                "window_size": self.config.window_size,
                "slide_size": self.config.slide_size,
                "overlap_ratio": self.config.overlap_ratio,
                "buffered": True
            }

            window = Window(
                window_id=self._generate_window_id(),
                window_index=self._window_index,
                data=window_data,
                labels=window_labels,
                batch_ids=window_batch_ids,
                metadata=metadata
            )

            self._window_index += 1
            yield window

            # Slide forward in buffer
            combined_data = combined_data[self.config.slide_size:]
            if combined_labels is not None:
                combined_labels = combined_labels[self.config.slide_size:]
            if combined_batch_ids is not None:
                combined_batch_ids = combined_batch_ids[self.config.slide_size:]

        # Update buffer with remaining data
        if len(combined_data) > 0:
            self._buffer_data = [combined_data]
            self._buffer_labels = [combined_labels] if combined_labels is not None else []
            self._buffer_batch_ids = [combined_batch_ids] if combined_batch_ids is not None else []
        else:
            self._buffer_data = []
            self._buffer_labels = []
            self._buffer_batch_ids = []


def create_windows(
    data: np.ndarray,
    window_size: int = 500,
    slide_size: int = 100,
    labels: Optional[np.ndarray] = None,
    batch_ids: Optional[np.ndarray] = None
) -> List[Window]:
    """
    Convenience function to create windows from data.

    Args:
        data: Feature array
        window_size: Size of each window
        slide_size: Slide amount between windows
        labels: Optional labels
        batch_ids: Optional batch IDs

    Returns:
        List of Window objects.
    """
    config = WindowConfig(window_size=window_size, slide_size=slide_size)
    processor = SlidingWindowProcessor(config)
    return list(processor.process(data, labels, batch_ids))


if __name__ == "__main__":
    # Test windowing
    np.random.seed(42)
    test_data = np.random.randn(1000, 128)
    test_labels = np.random.randint(1, 7, size=1000)

    config = WindowConfig(window_size=500, slide_size=100)
    processor = SlidingWindowProcessor(config)

    windows = list(processor.process(test_data, test_labels))
    print(f"Created {len(windows)} windows")
    for w in windows[:3]:
        print(f"  {w.window_id}: {w.size} samples, metadata: {w.metadata}")
