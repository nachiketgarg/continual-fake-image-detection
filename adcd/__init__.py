"""ADCD: Asymmetric Dual-stream Continual Detector for fake image detection."""
from .buffer import ClassBalancedReservoir, MemoryItem
from .model import ADCD
from .regularizers import AsymmetricImportanceRegularizer, cross_correlation_penalty
from .trainer import ContinualTrainer, TaskData, TrainConfig

__all__ = [
    "ADCD",
    "ClassBalancedReservoir",
    "MemoryItem",
    "AsymmetricImportanceRegularizer",
    "cross_correlation_penalty",
    "ContinualTrainer",
    "TaskData",
    "TrainConfig",
]
__version__ = "0.1.0"
