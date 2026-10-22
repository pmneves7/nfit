"""Fail-closed compatibility checks for serialized numerical cache identities."""

from __future__ import annotations

import json
import math
from typing import Any

COMPOSITE_CACHE_SIGNATURE_TAG = "event-scales-and-measured-background-replay-v2"
LEGACY_COMPOSITE_CACHE_SIGNATURE_TAG = "event-user-masks-and-background-windows-v1"

# Frozen serialized contracts, deliberately independent of current importer
# defaults: changing a future importer must not expand this historical migration.
_MACS_V2_OPTION_FIELDS = frozenset({
    "stream", "monitor_target", "monitor_response", "monitor_reference_k_inv_angstrom",
    "ki_kf_normalization", "higher_order_monitor_correction", "incident_filter",
    "incident_energy_policy", "final_energy_policy", "incident_energy_override",
    "final_energy_override", "a3_offset_deg", "ub_matrix", "apply_detector_efficiency",
    "mask_misaligned_analyzers", "analyzer_alignment_tolerance_deg",
    "detect_dead_analyzers", "dead_channel_min_nonzero_fraction", "masked_analyzer_channels",
})
_MACS_V3_INERT_OPTION_DEFAULTS = {
    "vanadium_files": [], "vanadium_a4_mask_deg": 15.0,
    "background_files": [], "background_delta_e_tolerance_meV": 0.05,
    "background_method": "replay", "background_scale": 1.0,
    "background_q_bin_width": 0.05,
}


def binning_signatures_match(saved: str | None, current: str) -> bool:
    """Compare saved identities using explicitly supported compatibility rules.

    Composite algorithm migrations use the same fail-closed rules as other
    saved binnings; numerical changes outside the supported subset remain stale.

    Older live derived binnings stored a process-local id(None) in the first
    field. Accept that token only for a resolved, payload-free derived recipe
    whose remaining signature (including sources, grid, masks and operation)
    matches exactly. Ordinary in-memory data must retain strict identity checks.
    """

    if saved == current:
        return True
    if composite_cache_signatures_match(saved, current):
        return True
    if not isinstance(saved, str):
        return False
    try:
        previous = json.loads(saved)
        present = json.loads(current)
    except (TypeError, ValueError):
        return False
    if not (
        isinstance(previous, list) and isinstance(present, list)
        and len(previous) == len(present) == 8
        and isinstance(present[0], list) and len(present[0]) == 2
        and present[0][0] == "derived_recipe"
        and present[2] == "derived_recipe" and present[7] is not None
        and isinstance(previous[0], list) and len(previous[0]) == 3
        and previous[0][0] == "memory"
        and type(previous[0][1]) is int and previous[0][1] >= 0
        and type(previous[0][2]) is int and previous[0][2] > 0
    ):
        return False
    return previous[1:] == present[1:]


def composite_cache_signatures_match(saved: str | None, current: str) -> bool:
    """Accept exact identities and narrowly supported numerical migrations.

    The native-MDEvent migration supports its known eleven-field signature
    recursively through children and group backgrounds. The MACS migration
    supports uncalibrated v2 reductions with unchanged scientific settings.
    Unknown or malformed payloads fail closed.
    """

    if saved == current:
        return True
    if not isinstance(saved, str) or not isinstance(current, str):
        return False
    try:
        previous = json.loads(saved)
        present = json.loads(current)
    except (TypeError, ValueError):
        return False
    return (
        _legacy_composite_payload_matches(previous, present)
        or _legacy_macs_payload_matches(previous, present)
    )


def _legacy_macs_payload_matches(previous: Any, present: Any) -> bool:
    """Keep uncalibrated MACS v2 results when only v3 schema fields changed.

    MACS reduction v3 added optional vanadium calibration without changing the
    uncalibrated calculation. Its new empty-file defaults and the later empty
    background defaults are inert. Older composites also omitted the effective
    run settings from their numerical record; reconstruct those settings from
    each archived source's complete v2 options before accepting that omission.
    """
    if not (
        isinstance(previous, list) and isinstance(present, list)
        and len(previous) == len(present) == 12
        and previous[0] == present[0] == COMPOSITE_CACHE_SIGNATURE_TAG
        and previous[1] is present[1] is None
        and previous[2] is present[2] is None
        # Hierarchies and linked backgrounds require their own migrations.
        and previous[8] == present[8] == []
        and previous[11] == present[11] == []
    ):
        return False
    if any(previous[index] != present[index] for index in (3, 5, 6, 7, 10)):
        return False
    try:
        old_numerical, new_numerical = json.loads(previous[4]), json.loads(present[4])
    except (TypeError, ValueError):
        return False
    if not isinstance(old_numerical, dict) or not isinstance(new_numerical, dict):
        return False
    old_settings = old_numerical.pop("macs_reduction_settings", None)
    new_settings = new_numerical.pop("macs_reduction_settings", None)
    if old_numerical != new_numerical:
        return False
    old_runs, new_runs = previous[9], present[9]
    if not (
        isinstance(old_runs, list) and isinstance(new_runs, list) and old_runs
        and isinstance(new_settings, list)
        and len(old_runs) == len(new_runs) == len(new_settings)
        and (old_settings is None or isinstance(old_settings, list)
             and len(old_settings) == len(old_runs))
    ):
        return False
    for index, (old_run, new_run) in enumerate(zip(old_runs, new_runs, strict=True)):
        if not (
            isinstance(old_run, list) and isinstance(new_run, list)
            and len(old_run) == len(new_run) == 12
            and old_run[:1] == new_run[:1] and old_run[2:] == new_run[2:]
        ):
            return False
        old_source, new_source = old_run[1], new_run[1]
        if not (
            isinstance(old_source, list) and isinstance(new_source, list)
            and len(old_source) == len(new_source) and len(old_source) in (7, 8)
            and old_source[0] == new_source[0] == "source"
            and old_source[:5] == new_source[:5] and old_source[4] == "macs"
            and old_source[5] == 2 and new_source[5] == 3
            and old_source[7:] == new_source[7:]
        ):
            return False
        try:
            old_options = _uncalibrated_macs_options(json.loads(old_source[6]))
            new_options = _uncalibrated_macs_options(json.loads(new_source[6]))
        except (TypeError, ValueError):
            return False
        if old_options is None or old_options != new_options:
            return False
        if _uncalibrated_macs_options(new_settings[index], config=True) != old_options:
            return False
        if old_settings is not None and (
            _uncalibrated_macs_options(old_settings[index], config=True) != old_options
        ):
            return False
    return True


def _uncalibrated_macs_options(value: Any, *, config: bool = False) -> Any:
    if not isinstance(value, dict):
        return None
    options = dict(value)
    if config and options.pop("format", None) != "macs-step-nexus":
        return None
    for key, default in _MACS_V3_INERT_OPTION_DEFAULTS.items():
        if key in options and options.pop(key) != default:
            return None
    # Every v2 scientific choice must be present and unchanged. Only the
    # documented inactive defaults may be added; unknown fields fail closed.
    if options.keys() != _MACS_V2_OPTION_FIELDS or options["stream"] not in ("spec", "diff"):
        return None
    # Both historical and current importers interpret these two representations
    # as an empty manual analyzer mask. Other mask differences remain strict.
    if options["masked_analyzer_channels"] == "":
        options["masked_analyzer_channels"] = []
    return options


def _legacy_composite_payload_matches(previous: Any, present: Any) -> bool:
    if not (
        isinstance(previous, list)
        and isinstance(present, list)
        and len(previous) == len(present) == 11
        and previous[0] == LEGACY_COMPOSITE_CACHE_SIGNATURE_TAG
        and present[0] == COMPOSITE_CACHE_SIGNATURE_TAG
    ):
        return False
    if not _safe_legacy_event_payload(present):
        return False

    # Recursively compare child and group-background signatures; every other
    # scientific field must remain byte-for-byte equivalent after JSON decode.
    for index in (1, 2, 3, 4, 5, 6, 8, 9):
        if previous[index] != present[index]:
            return False
    if not _signature_pair_lists_match(previous[7], present[7]):
        return False
    return _background_lists_match(previous[10], present[10])


def _safe_legacy_event_payload(payload: list[Any]) -> bool:
    event_config = payload[1]
    if not isinstance(event_config, dict):
        return False
    try:
        numerical = json.loads(payload[4])
    except (TypeError, ValueError):
        return False
    if not isinstance(numerical, dict):
        return False
    powder = numerical.get("coordinate_mode") == "powder"
    dimensions = event_config.get("dimensions")
    if not isinstance(dimensions, list) or len(dimensions) < 3:
        return False
    for dimension in dimensions[:3]:
        if not isinstance(dimension, dict):
            return False
        frame = dimension.get("frame")
        if (
            not powder
            and frame not in (None, "")
            and str(frame).casefold() != "qsample"
        ):
            return False
    axes = numerical.get("axes")
    if not isinstance(axes, list) or not axes:
        return False
    for axis in axes:
        if not isinstance(axis, dict) or axis.get("auto_lower") or axis.get("auto_upper"):
            return False
        try:
            bounds = (float(axis["lower"]), float(axis["upper"]))
        except (KeyError, TypeError, ValueError):
            return False
        if not all(math.isfinite(value) for value in bounds):
            return False
    datasets = payload[8]
    if not isinstance(datasets, list) or not datasets:
        return False
    for dataset in datasets:
        if not isinstance(dataset, list) or len(dataset) != 10:
            return False
        # Enabled candidates were the only entries serialized by the producer;
        # nevertheless require that invariant rather than relying on it.
        if dataset[4] is not True or dataset[5] != 1.0 or dataset[6] != 1.0:
            return False
    return True


def _signature_pair_lists_match(previous: Any, present: Any) -> bool:
    if not isinstance(previous, list) or not isinstance(present, list):
        return False
    if len(previous) != len(present):
        return False
    for old_pair, new_pair in zip(previous, present, strict=True):
        if not (
            isinstance(old_pair, list) and isinstance(new_pair, list)
            and len(old_pair) == len(new_pair) == 2
            and old_pair[0] == new_pair[0]
            and isinstance(old_pair[1], str) and isinstance(new_pair[1], str)
            and composite_cache_signatures_match(old_pair[1], new_pair[1])
        ):
            return False
    return True


def _background_lists_match(previous: Any, present: Any) -> bool:
    if not isinstance(previous, list) or not isinstance(present, list):
        return False
    if len(previous) != len(present):
        return False
    for old_background, new_background in zip(previous, present, strict=True):
        if not (
            isinstance(old_background, list) and isinstance(new_background, list)
            and len(old_background) == len(new_background) == 8
        ):
            return False
        # Direct dataset backgrounds changed scale semantics in v2.  Reject
        # them conservatively; group backgrounds carry a recursively checked
        # composite signature in their final field.
        if old_background[0] is not None or new_background[0] is not None:
            return False
        if old_background[1] is None or new_background[1] is None:
            return False
        if old_background[5] == "measured_events" or new_background[5] == "measured_events":
            return False
        if old_background[:7] != new_background[:7]:
            return False
        if not (
            isinstance(old_background[7], str)
            and isinstance(new_background[7], str)
            and composite_cache_signatures_match(old_background[7], new_background[7])
        ):
            return False
    return True
