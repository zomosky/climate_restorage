"""Regression tests for deterministic GRIB collection & duplicate-step resolution.

Guards against the ProcessPoolExecutor ``as_completed`` race where ``f000``
finishes decoding after ``f003`` and its zero-filled ``step=3h`` ``mn2t3``/``mx2t3``
preview overwrites the real ``f003`` forecast via ``drop_duplicates(..., keep="last")``.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import ClassVar

import cfgrib
import numpy as np
import pytest
import xarray as xr

from climate_restore.config import ZarrOptions
from climate_restore.processor import process_init
from climate_restore.rules import HeightSuffixRule, Rule
from climate_restore.sources import get_source
from climate_restore.sources.base import BaseAdapter


class _SyntheticStepAdapter(BaseAdapter):
    """Picklable adapter reading tiny JSON descriptors as synthetic hypercubes.

    Deliberately does NOT filter mismatched steps in ``open_hypercubes`` so it
    exercises ``process_init``'s own deterministic collection & duplicate-step
    resolution directly across ``workers=1`` and ``workers>1``.
    """

    name: ClassVar[str] = "synthetic-ifs"
    RULES: ClassVar[dict[str, Rule]] = {
        "heightAboveGround": HeightSuffixRule(unit="m"),
    }

    def open_hypercubes(self, path: Path) -> list[xr.Dataset]:
        spec = json.loads(path.read_text(encoding="utf-8"))
        delay = float(spec.get("delay_s", 0.0))
        if delay > 0:
            time.sleep(delay)
        init = np.datetime64("2026-12-21T00:00:00", "ns")
        out: list[xr.Dataset] = []
        for cube in spec["cubes"]:
            step_td = np.timedelta64(int(cube["step_h"]), "h")
            data_vars = {}
            for var, val in cube["vars"].items():
                data_vars[var] = (
                    ("latitude", "longitude"),
                    np.full((2, 2), float(val), dtype=np.float32),
                    {
                        "GRIB_typeOfLevel": "heightAboveGround",
                        "GRIB_stepType": cube["step_type"],
                    },
                )
            ds = xr.Dataset(
                data_vars,
                coords={
                    "time": init,
                    "step": step_td,
                    "valid_time": init + step_td,
                    "heightAboveGround": 2.0,
                    "latitude": np.array([30.0, 31.0]),
                    "longitude": np.array([110.0, 111.0]),
                },
            )
            out.append(ds)
        return out


def _write_fake_grib(path: Path, *, delay_s: float, cubes: list[dict]) -> Path:
    path.write_text(json.dumps({"delay_s": delay_s, "cubes": cubes}), encoding="utf-8")
    return path


def _make_ifs_overlap_files(root: Path, *, f000_delay_s: float) -> list[Path]:
    f000 = _write_fake_grib(
        root / "f000.subset.grib2",
        delay_s=f000_delay_s,
        cubes=[
            {"step_h": 0, "step_type": "instant", "vars": {"t2m": 275.0}},
            # ECMWF f000 zero-filled step=3h min/max previews
            {"step_h": 3, "step_type": "min", "vars": {"mn2t3": 0.0}},
            {"step_h": 3, "step_type": "max", "vars": {"mx2t3": 0.0}},
        ],
    )
    f003 = _write_fake_grib(
        root / "f003.subset.grib2",
        delay_s=0.0,
        cubes=[
            {"step_h": 3, "step_type": "instant", "vars": {"t2m": 276.0}},
            {"step_h": 3, "step_type": "min", "vars": {"mn2t3": 271.5}},
            {"step_h": 3, "step_type": "max", "vars": {"mx2t3": 278.5}},
        ],
    )
    f006 = _write_fake_grib(
        root / "f006.subset.grib2",
        delay_s=0.0,
        cubes=[
            {"step_h": 6, "step_type": "instant", "vars": {"t2m": 277.0}},
            {"step_h": 6, "step_type": "min", "vars": {"mn2t3": 273.0}},
            {"step_h": 6, "step_type": "max", "vars": {"mx2t3": 280.0}},
        ],
    )
    return [f000, f003, f006]


def test_process_init_parallel_out_of_order_completion_is_deterministic(tmp_path: Path):
    """Even when f000 finishes decoding well after f003 in a ProcessPoolExecutor,
    f003's real mn2t3_min/mx2t3_max must deterministically win over f000's 0.0 K preview."""
    grib_dir = tmp_path / "gribs"
    grib_dir.mkdir()
    # Force f000 to finish strictly AFTER f003 and f006 in workers=2.
    paths = _make_ifs_overlap_files(grib_dir, f000_delay_s=0.25)

    out_serial = tmp_path / "serial.zarr"
    out_parallel = tmp_path / "parallel.zarr"
    adapter = _SyntheticStepAdapter()
    bbox = (70.0, 140.0, 15.0, 55.0)

    process_init(paths, adapter=adapter, bbox=bbox, out_path=out_serial, workers=1, output_format="zarr", zarr_options=ZarrOptions())
    process_init(paths, adapter=adapter, bbox=bbox, out_path=out_parallel, workers=2, output_format="zarr", zarr_options=ZarrOptions())

    with xr.open_zarr(out_serial, consolidated=True) as ds_s, xr.open_zarr(out_parallel, consolidated=True) as ds_p:
        ds_s.load()
        ds_p.load()
        xr.testing.assert_identical(ds_s, ds_p)
        step3 = np.timedelta64(3, "h")
        np.testing.assert_allclose(ds_p["mn2t3_min"].sel(step=step3).values, 271.5)
        np.testing.assert_allclose(ds_p["mx2t3_max"].sel(step=step3).values, 278.5)
        np.testing.assert_allclose(ds_p["t2m"].sel(step=np.timedelta64(0, "h")).values, 275.0)


@pytest.mark.parametrize("workers", [1, 2])
def test_process_init_unsorted_canonical_paths_order_by_numeric_lead(tmp_path: Path, workers: int):
    """Unsorted fNNN paths (e.g. [f006, f003, f000]) still resolve f003 over f000."""
    grib_dir = tmp_path / "gribs"
    grib_dir.mkdir()
    f000, f003, f006 = _make_ifs_overlap_files(grib_dir, f000_delay_s=0.15 if workers > 1 else 0.0)
    out = tmp_path / f"out_w{workers}.zarr"

    process_init(
        [f006, f003, f000],
        adapter=_SyntheticStepAdapter(),
        bbox=(70.0, 140.0, 15.0, 55.0),
        out_path=out,
        workers=workers,
        output_format="zarr",
        zarr_options=ZarrOptions(),
    )

    with xr.open_zarr(out, consolidated=True) as ds:
        step3 = np.timedelta64(3, "h")
        np.testing.assert_allclose(ds["mn2t3_min"].sel(step=step3).values, 271.5)
        np.testing.assert_allclose(ds["mx2t3_max"].sel(step=step3).values, 278.5)


def test_process_init_preserves_caller_order_for_non_lead_filenames(tmp_path: Path):
    """Non-fNNN filenames keep caller order even when earlier files finish slower."""
    grib_dir = tmp_path / "gribs"
    grib_dir.mkdir()
    first = _write_fake_grib(
        grib_dir / "earlier_pass.grib2",
        delay_s=0.2,
        cubes=[{"step_h": 3, "step_type": "min", "vars": {"mn2t3": 0.0}}],
    )
    second = _write_fake_grib(
        grib_dir / "later_pass.grib2",
        delay_s=0.0,
        cubes=[{"step_h": 3, "step_type": "min", "vars": {"mn2t3": 272.25}}],
    )
    out = tmp_path / "non_lead.zarr"

    process_init(
        [first, second],
        adapter=_SyntheticStepAdapter(),
        bbox=(70.0, 140.0, 15.0, 55.0),
        out_path=out,
        workers=2,
        output_format="zarr",
        zarr_options=ZarrOptions(),
    )

    with xr.open_zarr(out, consolidated=True) as ds:
        np.testing.assert_allclose(ds["mn2t3_min"].sel(step=np.timedelta64(3, "h")).values, 272.25)


def test_aifs_adapter_drops_f000_step3_preview_and_keeps_canonical_lead(monkeypatch):
    """AifsAdapter (ifs-hres / aifs-single) drops f000's bogus 0.0 K step=3h previews
    so they cannot leak even if f003 is absent, while leaving non-canonical filenames intact."""
    instant = xr.Dataset(
        {"t2m": (("latitude", "longitude"), [[280.0]])},
        coords={"latitude": [30.0], "longitude": [100.0], "step": np.timedelta64(0, "h")},
    )
    preview_mn = xr.Dataset(
        {"mn2t3": (("latitude", "longitude"), [[0.0]])},
        coords={"latitude": [30.0], "longitude": [100.0], "step": np.timedelta64(3, "h")},
    )
    preview_mx = xr.Dataset(
        {"mx2t3": (("latitude", "longitude"), [[0.0]])},
        coords={"latitude": [30.0], "longitude": [100.0], "step": np.timedelta64(3, "h")},
    )
    monkeypatch.setattr(cfgrib, "open_datasets", lambda *a, **kw: [instant, preview_mn, preview_mx])

    adapter = get_source("ifs-hres")()
    kept_f000 = adapter.open_hypercubes(Path("f000.subset.grib2"))
    assert [list(ds.data_vars) for ds in kept_f000] == [["t2m"]]

    # Canonical f003 keeps all step=3h hypercubes.
    kept_f003 = adapter.open_hypercubes(Path("f003.subset.grib2"))
    assert [list(ds.data_vars) for ds in kept_f003] == [["mn2t3"], ["mx2t3"]]

    # Non-canonical filenames (e.g. ad-hoc multi-step GRIBs) pass through unchanged.
    kept_other = adapter.open_hypercubes(Path("custom_multistep.grib2"))
    assert len(kept_other) == 3

    # 1-D step dim containing both canonical lead and stray preview keeps only canonical lead.
    mixed = xr.Dataset(
        {"t2m": (("step", "latitude", "longitude"), np.array([[[280.0]], [[0.0]]]))},
        coords={
            "latitude": [30.0],
            "longitude": [100.0],
            "step": np.array([0, 3], dtype="timedelta64[h]").astype("timedelta64[ns]"),
        },
    )
    monkeypatch.setattr(cfgrib, "open_datasets", lambda *a, **kw: [mixed])
    kept_mixed = adapter.open_hypercubes(Path("f000.subset.grib2"))
    assert len(kept_mixed) == 1
    assert kept_mixed[0].sizes["step"] == 1
    assert float(kept_mixed[0]["t2m"].values.item()) == 280.0
