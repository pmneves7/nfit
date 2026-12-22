"""Uncalibrated MACS caches survive the optional v3 calibration schema."""

import json
import zipfile

import pytest

from nfit.project_cache_compat import binning_signatures_match
from nfit.project_composites import _composite_cache_signature, _composite_scope
from tests.test_macs_background_series import _collection, _source

# These optional settings did not exist in reduction v2. The historical importer
# otherwise persisted every reduction choice, including its automatic values.
_V3_OPTIONAL = {
    "vanadium_files", "vanadium_a4_mask_deg", "background_files",
    "background_delta_e_tolerance_meV", "background_method",
    "background_scale", "background_q_bin_width",
}


def _legacy_signature(current, *, settings=False):
    saved = json.loads(current)
    numerical = json.loads(saved[4])
    effective = numerical.pop("macs_reduction_settings")
    if settings:
        numerical["macs_reduction_settings"] = [
            {key: value for key, value in config.items() if key not in _V3_OPTIONAL}
            for config in effective
        ]
    saved[4] = json.dumps(numerical, sort_keys=True)
    for run in saved[9]:
        run[1][5] = 2
        options = json.loads(run[1][6])
        run[1][6] = json.dumps({key: value for key, value in options.items()
                               if key not in _V3_OPTIONAL}, sort_keys=True)
    return json.dumps(saved)


def _signatures(tmp_path, *, stream="spec"):
    source = _source(tmp_path / "sample.nxs")
    root, sample, config = _collection([source], [], stream=stream)
    scope = _composite_scope(root, sample)
    current = _composite_cache_signature(scope)
    return root, sample, config, _legacy_signature(current), current


def test_previous_macs_binning_without_shared_count_propagation_is_stale(tmp_path):
    *_, current = _signatures(tmp_path)
    previous = json.loads(current)
    numerical = json.loads(previous[4])
    numerical.pop("macs_binning_version")
    previous[4] = json.dumps(numerical, sort_keys=True)
    assert not binning_signatures_match(json.dumps(previous), current)


@pytest.mark.parametrize("stream", ["spec", "diff"])
@pytest.mark.parametrize("settings", [False, True])
def test_uncalibrated_v2_macs_signature_reconstructs_effective_settings(
    tmp_path, stream, settings
):
    _root, _sample, _config, _saved, current = _signatures(tmp_path, stream=stream)
    saved = _legacy_signature(current, settings=settings)
    assert binning_signatures_match(saved, current)


@pytest.mark.parametrize("mutation", [
    "source", "source_size", "source_time", "grid", "mask", "scale", "weight",
    "reduction", "effective_reduction", "vanadium", "background_series",
    "old_missing_option", "unknown_option", "unknown_version", "future_version",
    "unknown_shape", "children", "linked_background", "format", "bad_options",
    "event_config", "raw_event_config", "invalid_setting", "channel_mask",
])
def test_legacy_macs_migration_rejects_scientific_changes_and_unknown_layouts(
    tmp_path, mutation
):
    _root, _sample, _config, saved, current = _signatures(tmp_path)
    previous, present = json.loads(saved), json.loads(current)
    numerical = json.loads(present[4])
    run = present[9][0]
    if mutation == "source":
        run[1][1] = "different.nxs"
    elif mutation == "source_size":
        run[1][2] += 1
    elif mutation == "source_time":
        run[1][3] += 1
    elif mutation == "grid":
        numerical["axes"][0]["num_bins"] += 1
    elif mutation == "mask":
        run[10] = [["changed-mask"]]
    elif mutation == "scale":
        run[8] = 2.0
    elif mutation == "weight":
        run[7] = 0.5
    elif mutation == "reduction":
        options = json.loads(run[1][6])
        options["monitor_target"] *= 2
        run[1][6] = json.dumps(options)
    elif mutation == "effective_reduction":
        numerical["macs_reduction_settings"][0]["monitor_target"] *= 2
    elif mutation in {"vanadium", "background_series"}:
        key = "vanadium_files" if mutation == "vanadium" else "background_files"
        options = json.loads(run[1][6])
        options[key] = ["correction.nxs"]
        run[1][6] = json.dumps(options)
        numerical["macs_reduction_settings"][0][key] = ["correction.nxs"]
    elif mutation in {"old_missing_option", "unknown_option"}:
        options = json.loads(previous[9][0][1][6])
        if mutation == "old_missing_option":
            options.pop("monitor_response")
        else:
            options["unknown_setting"] = True
        previous[9][0][1][6] = json.dumps(options)
    elif mutation == "unknown_version":
        previous[9][0][1][5] = 1
    elif mutation == "future_version":
        run[1][5] = 4
    elif mutation == "unknown_shape":
        run.append(None)
    elif mutation == "children":
        previous[8] = present[8] = [["child", "signature"]]
    elif mutation == "linked_background":
        previous[11] = present[11] = [[None, "background"]]
    elif mutation == "format":
        numerical["macs_reduction_settings"][0]["format"] = "unknown-format"
    elif mutation == "bad_options":
        run[1][6] = "not JSON"
    elif mutation == "event_config":
        previous[1] = present[1] = {"format": "mantid-mdevent"}
    elif mutation == "raw_event_config":
        previous[2] = present[2] = {"format": "raw-direct-geometry-nexus"}
    elif mutation == "invalid_setting":
        numerical["macs_reduction_settings"][0]["monitor_target"] = -1
    elif mutation == "channel_mask":
        numerical["macs_reduction_settings"][0]["masked_analyzer_channels"] = [1]
    present[4] = json.dumps(numerical)
    assert not binning_signatures_match(json.dumps(previous), json.dumps(present))


def test_legacy_macs_migration_requires_saved_and_current_settings_to_agree(tmp_path):
    _root, _sample, _config, _saved, current = _signatures(tmp_path)
    saved = json.loads(_legacy_signature(current, settings=True))
    numerical = json.loads(saved[4])
    numerical["macs_reduction_settings"][0]["incident_energy_policy"] = "bragg"
    saved[4] = json.dumps(numerical)
    assert not binning_signatures_match(json.dumps(saved), current)


def test_legacy_macs_migration_accepts_equivalent_empty_channel_options(tmp_path):
    _root, _sample, _config, saved, current = _signatures(tmp_path, stream="diff")
    present = json.loads(current)
    numerical = json.loads(present[4])
    numerical["macs_reduction_settings"][0]["masked_analyzer_channels"] = ""
    present[4] = json.dumps(numerical)
    assert binning_signatures_match(saved, json.dumps(present))


def test_macs_v3_schema_migration_restores_existing_artifact_lazily(tmp_path, monkeypatch):
    from nfit import project_gui
    from nfit.project_io import NfitProject

    root, sample, config, saved, current = _signatures(tmp_path)
    member = "assets/binnings/composite/data.npz"
    path = tmp_path / "legacy.nfit"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr(member, b"numerical payload must remain lazy")
    project = NfitProject([root], settings={
        "cache_binnings": True,
        "binning_cache_entries": [{
            "type": "composite", "group_index": 0, "node_id": sample.id,
            "binning_id": config["_binning_id"], "format_version": 6,
            "signature": saved, "member": member,
        }],
    })
    monkeypatch.setattr(project_gui, "read_project_dataset_artifact",
                        lambda *a, **k: pytest.fail("v6 payload decoded during restore"))
    cache = project_gui._COMPOSITE_DATA_CACHE
    cache.clear()
    try:
        project_gui._restore_project_binning_cache(project, path)
        scope = _composite_scope(root, sample)
        key = project_gui._composite_cache_key(scope)
        backing = cache.project_backing(key, current)
        assert backing is not None and backing[:2] == (path, member)
    finally:
        cache.clear()


@pytest.mark.parametrize("field", ["vanadium_a4_mask_deg", "background_q_bin_width"])
def test_macs_migration_rejects_changes_to_frozen_optional_defaults(tmp_path, field):
    _root, _sample, _config, saved, current = _signatures(tmp_path)
    present = json.loads(current)
    numerical = json.loads(present[4])
    numerical["macs_reduction_settings"][0][field] *= 2
    present[4] = json.dumps(numerical)
    assert not binning_signatures_match(saved, json.dumps(present))
