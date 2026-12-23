"""Incident-energy conventions for direct-geometry trajectory normalization."""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from typing import Any

import numpy as np

DEFAULT_TRAJECTORY_ENERGY_POLICY = "first_run"
TRAJECTORY_ENERGY_POLICIES = (
    ("first_run", "First run Ei (Mantid MDNorm)"),
    ("per_run", "Each run Ei"),
)


def validated_trajectory_energy_policy(value: str) -> str:
    """Validate the convention used only for normalization trajectories."""
    if value not in {key for key, _label in TRAJECTORY_ENERGY_POLICIES}:
        raise ValueError("trajectory_energy_policy must be 'first_run' or 'per_run'")
    return value


def trajectory_incident_energies(
    config: Mapping[str, Any], incident_energies: Iterable[float],
    *, reference_energy: float | None = None,
) -> tuple[float, ...]:
    """Resolve trajectory Ei in meV, retaining each run's original energy bounds.

    The default uses the first participating run's Ei for every trajectory,
    matching Mantid MDNorm's first-experiment convention. ``per_run`` uses
    each run's scalar Ei. A shared positive override takes precedence. These
    choices do not alter raw-event reconstruction or stored MDE coordinates.
    No pulse-resolved incident energy is inferred here.
    """
    policy = validated_trajectory_energy_policy(
        config.get("trajectory_energy_policy", DEFAULT_TRAJECTORY_ENERGY_POLICY)
    )
    energies = tuple(float(value) for value in incident_energies)
    override = config.get("incident_energy_override")
    if override is not None:
        override = float(override)
        if not math.isfinite(override) or override <= 0.0:
            raise ValueError("incident_energy_override must be positive and finite in meV")
        return (override,) * len(energies)
    if any(not math.isfinite(value) or value <= 0.0 for value in energies):
        raise ValueError("incident energies must be positive and finite in meV")
    if policy == "first_run" and energies:
        reference = energies[0] if reference_energy is None else float(reference_energy)
        if not math.isfinite(reference) or reference <= 0.0:
            raise ValueError("trajectory reference energy must be positive and finite in meV")
        return (reference,) * len(energies)
    return energies


def set_dgs_trajectory_energy_policy(group, policy: str) -> None:
    """Set a saved raw-DGS or MDEvent group's normalization convention.

    Subsequent binnings use the chosen convention; existing histogram cache
    signatures become outdated. Reduced raw-event caches remain reusable
    because trajectory normalization does not change reconstructed events.
    """
    policy = validated_trajectory_energy_policy(policy)
    for key in ("mdevent", "raw_dgs"):
        config = group.metadata.get(key)
        if isinstance(config, dict) and config.get("format") in {
            "mantid-mdevent", "raw-direct-geometry-nexus"
        }:
            config["trajectory_energy_policy"] = policy
            return
    raise ValueError("trajectory energy policies require a raw DGS or MDEvent group")


def trajectory_normalization_signature(config: Mapping[str, Any]) -> dict[str, Any]:
    """Include the effective default so older histogram caches are invalidated."""
    return {
        **config,
        "trajectory_energy_policy": validated_trajectory_energy_policy(
            config.get("trajectory_energy_policy", DEFAULT_TRAJECTORY_ENERGY_POLICY)
        ),
    }


def compact_energy_bounds(low, high):
    """Return a common pair or per-detector pairs in meV. Empty windows have zero width."""
    low, high = np.broadcast_arrays(low, high)
    bounds = np.stack((low, np.maximum(low, high)), axis=-1)
    if bounds.ndim == 2 and len(bounds) and np.all(bounds == bounds[0]):
        return bounds[0].copy()
    return bounds


def detector_bounds(bounds, detector):
    """Select the energy interval of one detector or a batch of detectors."""
    return bounds if np.ndim(bounds) == 1 else bounds[detector]


def trajectory_limits(windows, detector_count):
    """Keep the fast common-window layout unless a run needs individual limits."""
    if all(np.ndim(bounds) == 1 for bounds in windows):
        return np.asarray(windows, float)
    return np.stack([np.broadcast_to(bounds, (detector_count, 2)) for bounds in windows])


def accepted_energies(energies, bounds, detector_ids, event_ids):
    """Apply inclusive detector limits, excluding empty intervals and unknown detectors."""
    if np.ndim(bounds) == 1:
        return (bounds[0] < bounds[1]) & (energies >= bounds[0]) & (energies <= bounds[1])
    order = np.argsort(detector_ids)
    if not order.size:
        return np.zeros(len(energies), bool)
    index = order[np.minimum(np.searchsorted(detector_ids, event_ids, sorter=order), len(order)-1)]
    low, high = bounds[index].T
    return (detector_ids[index] == event_ids) & (low < high) & (energies >= low) & (energies <= high)


def mdevent_energy_bounds(experiment, detector_count):
    """Intersect the processed transfer range with unambiguous MDNorm spectrum logs."""
    logs = experiment["logs"]
    edges = np.asarray(logs["processed_histogram_bins/value"], float).ravel()
    if edges.size < 2 or not np.isfinite(edges).all() or np.any(np.diff(edges) <= 0):
        raise ValueError("Invalid processed_histogram_bins energy limits")
    if "MDNorm_low" not in logs and "MDNorm_high" not in logs:
        return edges[[0, -1]]
    if not all(key + "/value" in logs for key in ("MDNorm_low", "MDNorm_high")):
        raise ValueError("MDNorm_low and MDNorm_high must both be present")
    low, high = (np.asarray(logs[key + "/value"], float).ravel()
                 for key in ("MDNorm_low", "MDNorm_high"))
    if (not low.size or low.shape != high.shape or not np.isfinite(low).all()
            or not np.isfinite(high).all() or np.any(high < low)):
        raise ValueError("Invalid MDNorm energy limits")
    if np.all(low == low[0]) and np.all(high == high[0]):
        return compact_energy_bounds(max(edges[0], low[0]), min(edges[-1], high[0]))
    # No spectrum-to-detector lookup is available for grouped or reordered spectra.
    indices = logs.get("MDNorm_spectra_index/value")
    if (len(low) != detector_count or indices is None
            or not np.array_equal(np.asarray(indices).ravel(), np.arange(detector_count))):
        raise ValueError("Per-detector MDNorm limits require one ordered spectrum per detector")
    return compact_energy_bounds(np.maximum(edges[0], low), np.minimum(edges[-1], high))
