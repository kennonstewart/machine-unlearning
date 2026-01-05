"""Base classes for online learning algorithms."""

from abc import ABC, abstractmethod
from typing import Optional
import numpy as np


class OnlineAlgorithm(ABC):
    """Base class for online learning algorithms."""

    @abstractmethod
    def update(self, x: np.ndarray, y: float, t: int) -> None:
        """Update algorithm with new data point."""
        pass

    @abstractmethod
    def predict(self, x: np.ndarray) -> float:
        """Make prediction."""
        pass

    @abstractmethod
    def get_weights(self) -> np.ndarray:
        """Get current parameter vector."""
        pass


class DeletionAwareAlgorithm(OnlineAlgorithm):
    """Algorithm that supports data deletion."""

    @abstractmethod
    def delete(self, indices: set[int], tau: int) -> None:
        """Apply deletion at time tau."""
        pass

