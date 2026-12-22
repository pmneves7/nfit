"""Retain additive counting statistics in the shared point histogram kernel."""

from __future__ import annotations

import hashlib
from pathlib import Path
from uuid import uuid4

import numpy as np

from .histogram_statistics import EVENT_STATISTICS_METADATA, event_statistics_channels
from .measurement_contracts import MeasurementContract
from .measurement_dependencies import SourceDependencies, SourceReplayRequired
from .rebin import ArrayRebinSource, SymmetryRebinSource, rebin_nd
from .resource_budget import snapshot_memory


def is_counting_measurement(metadata):
    """An explicit counting contract, rather than an instrument-name heuristic."""
    declaration = metadata.get("measurement_contract")
    if declaration is None:
        return False
    contract = MeasurementContract.from_dict(declaration)
    return contract.kind == "counting" and contract.estimator == "exposure_pool" and contract.normalizer == "known"


def _source_ids(sources):
    """Identify a primitive before masks, projection or symmetry expansion."""
    for data in sources:
        path = data.metadata.get("source_file")
        stream = data.metadata.get("detector_stream", "spec").lower()
        identity = (str(Path(path).resolve()) if path else uuid4().hex, stream)
        namespace = hashlib.sha256(repr(identity).encode()).hexdigest()
        rows = data.measurement_payload.get("source_row", np.arange(data.size))
        for row in rows[data.valid_mask(require_positive_sigma=False)]:
            yield f"macs:{namespace}:{int(row)}"


def _shared_counts(result, coordinates, raw, symmetry, kwargs, sources):
    """Replay weights, retaining one fluctuation per original detector reading."""
    limit = snapshot_memory().remaining_bytes
    ids = tuple(_source_ids(sources))
    if len(ids) != len(raw) or len(set(ids)) != len(ids):
        raise SourceReplayRequired("Counting inputs require distinct original detector rows")
    source = ArrayRebinSource(np.arange(len(raw)), coordinates, batch_size=8192)
    images = source if symmetry is None else SymmetryRebinSource(source, symmetry)
    inverse = np.linalg.inv(kwargs["axes"])
    exposure = result._normalization.ravel()
    counts = np.zeros_like(exposure)
    # Convert the supplied intensity errors back to numerator units, including
    # any dataset scale/fit weights. Keep the acquisition variance unchanged.
    amplitude = kwargs["data_errs"] * kwargs["data_weights"]
    scale = np.divide(amplitude, np.sqrt(raw), out=np.zeros_like(raw), where=raw > 0)
    observations, rows, coefficients = [], [], []
    storage = len(ids) * 180 + exposure.size * 16
    for image in images.iter_batches():
        if not len(image.data):
            continue
        for bins, points, spatial in result.projected_assignments(image.coords @ inverse):
            row = image.data[points]
            np.add.at(counts, bins, raw[row] * spatial)
            keep = (exposure[bins] > 0) & (scale[row] != 0)
            bins, row = bins[keep], row[keep]
            storage += len(bins) * 128
            if storage > limit:
                raise SourceReplayRequired("Counting sensitivities exceed available memory. Reduce the grid or input range.")
            observations.append(bins)
            rows.append(row)
            coefficients.append(spatial[keep] * scale[row] / exposure[bins])
    # SourceDependencies sums coincident (bin, original row) coefficients
    # before squaring, and retains cross-bin links for subsequent projections.
    dependencies = SourceDependencies(
        shape=result.binned_data.shape, source_ids=ids, source_variances=raw,
        observation_indices=np.concatenate(observations) if observations else np.empty(0, int),
        source_indices=np.concatenate(rows) if rows else np.empty(0, int),
        coefficients=np.concatenate(coefficients) if coefficients else np.empty(0),
        max_bytes=limit,
    )
    return np.where(result.n_samples > 0, counts.reshape(result.binned_data.shape), np.nan), dependencies


def counting_point_channels(result, coordinates, raw_counts, symmetry, kwargs, metadata, sources):
    """Preserve numerator, propagated variance, exposure and measured counts."""
    if raw_counts is None:
        raise ValueError("Counting point histograms require retained raw counts")
    raw_counts = np.asarray(raw_counts, float)
    if raw_counts.shape != (len(coordinates),) or np.any(~np.isfinite(raw_counts) | (raw_counts < 0)):
        raise ValueError("Raw counts must be finite, nonnegative and match point coordinates")
    exposure = np.asarray(result._normalization, float)
    numerator = np.where(exposure > 0, result.binned_data * exposure, 0.)
    fractional = any(result._fractional_axes)
    errors = result.binned_data_errs
    dependencies = None
    if fractional or symmetry is not None:
        counts, dependencies = _shared_counts(result, coordinates, raw_counts, symmetry, kwargs, sources)
        errors = np.where(np.isfinite(errors), np.sqrt(dependencies.variances()), np.nan)
    else:
        count_kwargs = {**kwargs, "data_weights": None, "data_errs": None,
                        "normalize": False, "minimum_samples": 0, "progress_callback": None}
        counts = rebin_nd(raw_counts, coordinates, **count_kwargs).binned_data
    variance = np.where(exposure > 0, np.square(errors * exposure), 0.)
    channels = event_statistics_channels(numerator, variance, exposure)
    metadata.update(event_statistics=dict(EVENT_STATISTICS_METADATA), zero_event_bins_are_measured=True,
                    num_events_semantics="retained_neutron_counts",
                    measurement_reduction={"version": 1,
                        "assignment": "fractional" if fractional else "nearest_physical_bin"})
    if fractional or symmetry is not None:
        metadata["measurement_contract"] = {**metadata["measurement_contract"], "dependence": "shared_sources"}
        metadata["event_statistics"]["covariance"] = "tracked_sources"
        metadata["sample_uncertainty"] = ("original_counts_with_shared_symmetry_copies" if symmetry is not None
                                          else "original_counts_with_fractional_assignment")
        metadata.pop("poisson_count_model", None)
        metadata["poisson_count_model_invalidation"] = "Fractional assignment or symmetry copies are not independent integer count bins"
    return channels, counts, dependencies, errors
