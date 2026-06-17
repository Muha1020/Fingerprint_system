from abc import ABC, abstractmethod


class BaseSensor(ABC):
    @property
    @abstractmethod
    def name(self):
        pass

    @abstractmethod
    def capture(self):
        """Return a numpy uint8 grayscale image array."""
        pass
