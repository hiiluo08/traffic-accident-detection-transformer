"""Compatibility exports for the HDF5 ACCIDENT dataset."""

from traffic_accident.data.hdf5_dataset import AccidentHDF5Dataset, collate_fn

__all__ = ["AccidentHDF5Dataset", "collate_fn"]
