"""Compatibility exports for the ACCIDENT multitask model."""

from traffic_accident.models.multitask import MultiTaskAccidentTransformer

AccidentDetector = MultiTaskAccidentTransformer

__all__ = ["MultiTaskAccidentTransformer", "AccidentDetector"]
