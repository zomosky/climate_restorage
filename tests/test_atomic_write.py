"""Tests for staging + atomic swap writes and bounded stale orphan cleanup."""

from __future__ import annotations

import argparse
import ctypes
import errno
import json
import os
import sqlite3
import tempfile
import time
from pathlib import Path

import numpy as np
import pytest
import xarray as xr

from climate_restore import cli
from climate_restore import processor as proc
from climate_restore.config import ZarrOptions
from climate_restore.coverage_index import rebuild


def _make_ds(var: str = "t2m", steps: tuple[int, ...] = (0, 6, 12), fill: float = 1.0) -> xr.Dataset:
    data = np.full((len(steps), 8, 8), fill, dtype="f4")
    return xr.Dataset(
        {var: (("step", "latitude", "longitude"), data)},
        coords={
            "step": list(steps),
            "latitude": np.linspace(20.0, 27.0, 8),
            "longitude": np.linspace(100.0, 107.0, 8),
        },
    )


def _index_snapshot(root: Path, source: str = "demo"):
    with sqlite3.connect(root / ".catalog" / f"{source}.sqlite3") as db:
        state = db.execute("SELECT ready,total,first_init,last_init FROM state").fetchone()
        coverage = {
            name: (first, last, count)
            for name, first, last, count in db.execute(
                "SELECT name,first_init,last_init,count FROM coverage"
            )
        }
        sig = db.execute("SELECT init,signature FROM products").fetchall()
    return state, coverage, sig


def _leftovers(parent: Path) -> list[Path]:
    return [p for p in parent.iterdir() if p.name.startswith((".staging_", ".old_"))]


# ── First-time write & overwrite swap ────────────────────────────────────────


def test_first_time_zarr_write_and_coverage_index_update(tmp_path: Path):
    rebuild(tmp_path, "demo")
    store = tmp_path / "demo" / "20260708_00z_demo.zarr"
    ds = _make_ds("t2m", steps=(0, 6, 12), fill=285.0)

    proc.write_dataset(ds, store, fmt="zarr", zarr_options=ZarrOptions())

    assert store.is_dir()
    assert not store.is_symlink()
    assert (store / ".zmetadata").is_file()
    assert _leftovers(store.parent) == []

    with xr.open_zarr(store, consolidated=True) as actual:
        assert list(actual.data_vars) == ["t2m"]
        assert actual.sizes["step"] == 3
        np.testing.assert_allclose(actual["t2m"].values, 285.0)

    state, coverage, sig = _index_snapshot(tmp_path)
    assert state[:2] == (1, 1)
    assert set(coverage) == {"t2m"}
    assert len(sig) == 1


def test_overwrite_swap_updates_data_metadata_and_coverage_index(tmp_path: Path):
    rebuild(tmp_path, "demo")
    store = tmp_path / "demo" / "20260708_00z_demo.zarr"

    ds_v1 = _make_ds("t2m", steps=(0, 6), fill=280.0)
    proc.write_dataset(ds_v1, store, fmt="zarr", zarr_options=ZarrOptions())
    meta_v1 = (store / ".zmetadata").read_text()
    _, cov_v1, sig_v1 = _index_snapshot(tmp_path)
    assert set(cov_v1) == {"t2m"}

    ds_v2 = _make_ds("u10", steps=(0, 6, 12, 18), fill=7.5)
    proc.write_dataset(ds_v2, store, fmt="zarr", zarr_options=ZarrOptions())

    assert store.is_dir()
    assert not store.is_symlink()
    assert _leftovers(store.parent) == []
    assert (store / ".zmetadata").read_text() != meta_v1
    assert not (store / "t2m").exists()

    with xr.open_zarr(store, consolidated=True) as actual:
        assert list(actual.data_vars) == ["u10"]
        assert actual.sizes["step"] == 4
        np.testing.assert_allclose(actual["u10"].values, 7.5)

    state, cov_v2, sig_v2 = _index_snapshot(tmp_path)
    assert state[:2] == (1, 1)
    assert set(cov_v2) == {"u10"}
    assert sig_v2 != sig_v1


# ── Staging failure & live-visibility guarantees ─────────────────────────────


def test_truncation_during_staging_preserves_existing_store_and_index(tmp_path: Path, monkeypatch):
    rebuild(tmp_path, "demo")
    store = tmp_path / "demo" / "20260708_00z_demo.zarr"
    ds_v1 = _make_ds("t2m", steps=(0, 6), fill=290.0)
    proc.write_dataset(ds_v1, store, fmt="zarr", zarr_options=ZarrOptions())
    before_index = _index_snapshot(tmp_path)
    before_meta = (store / ".zmetadata").read_text()

    seen_staging: list[Path] = []

    def fail_verify(stage_path: Path) -> list[str]:
        seen_staging.append(stage_path)
        # During staging verification, live store and index must still be untouched!
        assert stage_path != store
        assert stage_path.name.startswith(".staging_")
        assert (store / ".zmetadata").read_text() == before_meta
        assert _index_snapshot(tmp_path) == before_index
        return ["u10: 1/2"]

    monkeypatch.setattr(proc, "_verify_zarr_chunks", fail_verify)
    ds_v2 = _make_ds("u10", steps=(0, 6, 12), fill=3.0)
    with pytest.raises(proc.ChunkIntegrityError, match="截断"):
        proc.write_dataset(ds_v2, store, fmt="zarr", zarr_options=ZarrOptions())

    assert len(seen_staging) == 1
    assert not seen_staging[0].exists()
    assert _leftovers(store.parent) == []
    assert (store / ".zmetadata").read_text() == before_meta
    assert _index_snapshot(tmp_path) == before_index
    with xr.open_zarr(store, consolidated=True) as actual:
        assert list(actual.data_vars) == ["t2m"]
        np.testing.assert_allclose(actual["t2m"].values, 290.0)


def test_to_zarr_exception_preserves_existing_store_and_index(tmp_path: Path, monkeypatch):
    rebuild(tmp_path, "demo")
    store = tmp_path / "demo" / "20260708_00z_demo.zarr"
    proc.write_dataset(_make_ds("t2m", fill=275.0), store, fmt="zarr", zarr_options=ZarrOptions())
    before_index = _index_snapshot(tmp_path)

    def boom(self, path, *args, **kwargs):
        assert Path(path) != store
        assert Path(path).name.startswith(".staging_")
        # Simulate partial write before crashing.
        (Path(path) / "partial_file").write_bytes(b"half")
        raise OSError("simulated disk full")

    monkeypatch.setattr(xr.Dataset, "to_zarr", boom)
    with pytest.raises(OSError, match="disk full"):
        proc.write_dataset(_make_ds("u10", fill=9.0), store, fmt="zarr", zarr_options=ZarrOptions())

    assert _leftovers(store.parent) == []
    assert _index_snapshot(tmp_path) == before_index
    with xr.open_zarr(store, consolidated=True) as actual:
        assert list(actual.data_vars) == ["t2m"]
        np.testing.assert_allclose(actual["t2m"].values, 275.0)


# ── Linux renameat2(RENAME_EXCHANGE) & portable two-step fallback ────────────


def _fake_libc(fn):
    """Build a mock libc exposing a plain function ``renameat2`` (supports argtypes/restype)."""
    from types import SimpleNamespace
    return SimpleNamespace(renameat2=fn)


def test_linux_renameat2_exchange_path(tmp_path: Path, monkeypatch):
    rebuild(tmp_path, "demo")
    store = tmp_path / "demo" / "20260708_00z_demo.zarr"
    proc.write_dataset(_make_ds("t2m", fill=1.0), store, fmt="zarr", zarr_options=ZarrOptions())

    calls: list[tuple[int, bytes, int, bytes, int]] = []

    def fake_renameat2(olddirfd, oldpath, newdirfd, newpath, flags):
        calls.append((olddirfd, oldpath, newdirfd, newpath, flags))
        p1 = Path(os.fsdecode(oldpath))
        p2 = Path(os.fsdecode(newpath))
        # Emulate atomic directory exchange on the test filesystem.
        tmp = p1.parent / f".swap_tmp_{os.getpid()}"
        os.rename(p2, tmp)
        os.rename(p1, p2)
        os.rename(tmp, p1)
        return 0

    libc = _fake_libc(fake_renameat2)
    monkeypatch.setattr(proc.sys, "platform", "linux")
    monkeypatch.setattr(proc.ctypes, "CDLL", lambda name, use_errno=False: libc)

    proc.write_dataset(_make_ds("v10", fill=4.0), store, fmt="zarr", zarr_options=ZarrOptions())

    assert len(calls) == 1
    assert calls[0][0] == proc._AT_FDCWD
    assert calls[0][2] == proc._AT_FDCWD
    assert calls[0][4] == proc._RENAME_EXCHANGE
    assert fake_renameat2.argtypes == [
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.c_uint,
    ]
    assert fake_renameat2.restype is ctypes.c_int
    assert _leftovers(store.parent) == []
    with xr.open_zarr(store, consolidated=True) as actual:
        assert list(actual.data_vars) == ["v10"]
        np.testing.assert_allclose(actual["v10"].values, 4.0)
    assert set(_index_snapshot(tmp_path)[1]) == {"v10"}


@pytest.mark.parametrize("err_name", ["ENOSYS", "EINVAL", "EOPNOTSUPP"])
def test_linux_renameat2_unsupported_errno_falls_back(tmp_path: Path, monkeypatch, err_name: str):
    err_code = getattr(errno, err_name)
    rebuild(tmp_path, "demo")
    store = tmp_path / "demo" / "20260708_00z_demo.zarr"
    proc.write_dataset(_make_ds("t2m", fill=1.0), store, fmt="zarr", zarr_options=ZarrOptions())

    def fake_renameat2(*args):
        ctypes.set_errno(err_code)
        return -1

    monkeypatch.setattr(proc.sys, "platform", "linux")
    monkeypatch.setattr(proc.ctypes, "CDLL", lambda name, use_errno=False: _fake_libc(fake_renameat2))

    proc.write_dataset(_make_ds("u10", fill=2.0), store, fmt="zarr", zarr_options=ZarrOptions())

    assert _leftovers(store.parent) == []
    with xr.open_zarr(store, consolidated=True) as actual:
        assert list(actual.data_vars) == ["u10"]
    assert set(_index_snapshot(tmp_path)[1]) == {"u10"}


def test_linux_renameat2_unexpected_error_preserves_existing(tmp_path: Path, monkeypatch):
    rebuild(tmp_path, "demo")
    store = tmp_path / "demo" / "20260708_00z_demo.zarr"
    proc.write_dataset(_make_ds("t2m", fill=1.0), store, fmt="zarr", zarr_options=ZarrOptions())
    before_index = _index_snapshot(tmp_path)

    def fake_renameat2(*args):
        ctypes.set_errno(errno.EACCES)
        return -1

    monkeypatch.setattr(proc.sys, "platform", "linux")
    monkeypatch.setattr(proc.ctypes, "CDLL", lambda name, use_errno=False: _fake_libc(fake_renameat2))

    with pytest.raises(PermissionError):
        proc.write_dataset(_make_ds("u10", fill=2.0), store, fmt="zarr", zarr_options=ZarrOptions())

    assert _leftovers(store.parent) == []
    assert _index_snapshot(tmp_path) == before_index
    with xr.open_zarr(store, consolidated=True) as actual:
        assert list(actual.data_vars) == ["t2m"]


def test_fallback_two_step_rename_and_rollback_on_second_rename_failure(tmp_path: Path, monkeypatch):
    rebuild(tmp_path, "demo")
    store = tmp_path / "demo" / "20260708_00z_demo.zarr"
    proc.write_dataset(_make_ds("t2m", fill=281.0), store, fmt="zarr", zarr_options=ZarrOptions())
    before_index = _index_snapshot(tmp_path)

    # Force fallback path regardless of OS.
    monkeypatch.setattr(proc, "_try_rename_exchange", lambda s, o: False)

    real_rename = os.rename
    rename_ops: list[tuple[Path, Path]] = []

    def flaky_rename(src, dst):
        src_p, dst_p = Path(src), Path(dst)
        rename_ops.append((src_p, dst_p))
        # Fail the second step (staging -> out_path) to exercise rollback.
        if src_p.name.startswith(".staging_") and dst_p == store:
            raise OSError(errno.EIO, "simulated second rename failure")
        return real_rename(src, dst)

    monkeypatch.setattr(proc.os, "rename", flaky_rename)

    with pytest.raises(OSError, match="simulated second rename failure"):
        proc.write_dataset(_make_ds("u10", fill=99.0), store, fmt="zarr", zarr_options=ZarrOptions())

    # 1) out_path -> .old_*, 2) staging -> out_path (failed), 3) .old_* -> out_path (rollback)
    assert len(rename_ops) == 3
    assert rename_ops[0][0] == store and rename_ops[0][1].name.startswith(".old_")
    assert rename_ops[1][0].name.startswith(".staging_") and rename_ops[1][1] == store
    assert rename_ops[2] == (rename_ops[0][1], store)

    # Original store and coverage index must be completely restored; staging removed.
    assert _leftovers(store.parent) == []
    assert _index_snapshot(tmp_path) == before_index
    with xr.open_zarr(store, consolidated=True) as actual:
        assert list(actual.data_vars) == ["t2m"]
        np.testing.assert_allclose(actual["t2m"].values, 281.0)


def test_fallback_two_step_rename_succeeds(tmp_path: Path, monkeypatch):
    rebuild(tmp_path, "demo")
    store = tmp_path / "demo" / "20260708_00z_demo.zarr"
    proc.write_dataset(_make_ds("t2m", fill=10.0), store, fmt="zarr", zarr_options=ZarrOptions())

    monkeypatch.setattr(proc, "_try_rename_exchange", lambda s, o: False)
    proc.write_dataset(_make_ds("v10", fill=20.0), store, fmt="zarr", zarr_options=ZarrOptions())

    assert _leftovers(store.parent) == []
    with xr.open_zarr(store, consolidated=True) as actual:
        assert list(actual.data_vars) == ["v10"]
        np.testing.assert_allclose(actual["v10"].values, 20.0)
    assert set(_index_snapshot(tmp_path)[1]) == {"v10"}


# ── Hidden out_path compatibility (gefs_control / history staging) ───────────


def test_hidden_out_path_gefs_control_pattern(tmp_path: Path, monkeypatch):
    rebuild(tmp_path, "gefs-ctrl")
    out_dir = tmp_path / "gefs-ctrl"
    out_dir.mkdir(parents=True, exist_ok=True)
    # gefs_control creates an existing empty hidden dir via mkdtemp before write_dataset.
    stage = Path(tempfile.mkdtemp(prefix=".gefs-control-", suffix=".zarr", dir=out_dir))

    seen_staging: list[Path] = []
    orig_verify = proc._verify_zarr_chunks

    def record_verify(path: Path) -> list[str]:
        seen_staging.append(path)
        return orig_verify(path)

    monkeypatch.setattr(proc, "_verify_zarr_chunks", record_verify)
    proc.write_dataset(_make_ds("t2m", fill=270.0), stage, fmt="zarr", zarr_options=ZarrOptions())

    assert len(seen_staging) == 1
    # Clean single leading dot, no "..", no "_.gefs..." double-dot weirdness.
    assert seen_staging[0].name.startswith(".staging_")
    assert ".." not in seen_staging[0].name
    assert "_." not in seen_staging[0].name
    assert seen_staging[0].name.endswith("_gefs-control-" + stage.name[len(".gefs-control-"):])
    assert _leftovers(out_dir) == []
    assert (stage / ".zmetadata").is_file()
    # Hidden target must not be registered in coverage index.
    assert _index_snapshot(tmp_path, "gefs-ctrl")[0][1] == 0
    with xr.open_zarr(stage, consolidated=True) as actual:
        np.testing.assert_allclose(actual["t2m"].values, 270.0)


def test_refuses_symlink_and_existing_non_zarr_dir(tmp_path: Path):
    real_dir = tmp_path / "real.zarr"
    real_dir.mkdir()
    link = tmp_path / "link.zarr"
    link.symlink_to(real_dir)

    with pytest.raises(RuntimeError, match="symlink"):
        proc.write_dataset(_make_ds(), link, fmt="zarr")
    assert link.is_symlink() and real_dir.is_dir()

    non_zarr = tmp_path / "keep_me"
    non_zarr.mkdir()
    (non_zarr / "sentinel.txt").write_text("precious")
    with pytest.raises(RuntimeError, match="non-zarr"):
        proc.write_dataset(_make_ds(), non_zarr, fmt="zarr")
    assert (non_zarr / "sentinel.txt").read_text() == "precious"


# ── NetCDF atomic staging ────────────────────────────────────────────────────


def test_netcdf_atomic_write_and_failure_preserves_existing(tmp_path: Path, monkeypatch):
    out = tmp_path / "demo" / "20260708_00z_demo.nc"
    proc.write_dataset(_make_ds("t2m", fill=11.0), out, fmt="netcdf")
    assert out.is_file() and _leftovers(out.parent) == []

    def fail_nc(self, path, *args, **kwargs):
        Path(path).write_bytes(b"corrupt")
        raise OSError("netcdf write failed")

    monkeypatch.setattr(xr.Dataset, "to_netcdf", fail_nc)
    with pytest.raises(OSError, match="netcdf write failed"):
        proc.write_dataset(_make_ds("u10", fill=22.0), out, fmt="netcdf")

    assert _leftovers(out.parent) == []
    with xr.open_dataset(out) as actual:
        assert list(actual.data_vars) == ["t2m"]
        np.testing.assert_allclose(actual["t2m"].values, 11.0)


# ── Bounded stale orphan cleanup ─────────────────────────────────────────────


def test_cleanup_stale_orphans_removes_old_keeps_fresh_and_unrelated(tmp_path: Path):
    now = 1_700_000_000.0
    old_ts = now - 3 * 3600.0
    fresh_ts = now - 300.0

    stale_staging = tmp_path / ".staging_111_aaa_20260708_00z_demo.zarr"
    stale_staging.mkdir()
    (stale_staging / "junk").write_text("x")
    os.utime(stale_staging, (old_ts, old_ts))

    stale_old = tmp_path / ".old_111_bbb_20260708_00z_demo.zarr"
    stale_old.mkdir()
    os.utime(stale_old, (old_ts, old_ts))

    stale_nc = tmp_path / ".staging_111_ccc_20260708_00z_demo.nc"
    stale_nc.write_bytes(b"partial")
    os.utime(stale_nc, (old_ts, old_ts))

    fresh_staging = tmp_path / ".staging_222_ddd_20260708_00z_demo.zarr"
    fresh_staging.mkdir()
    os.utime(fresh_staging, (fresh_ts, fresh_ts))

    fresh_old = tmp_path / ".old_222_eee_20260708_00z_demo.zarr"
    fresh_old.mkdir()
    os.utime(fresh_old, (fresh_ts, fresh_ts))

    # Non-matching hidden & normal entries must NEVER be touched, even when old.
    other_hidden = tmp_path / ".gefs-control-xyz.zarr"
    other_hidden.mkdir()
    os.utime(other_hidden, (old_ts, old_ts))

    live_store = tmp_path / "20260708_00z_demo.zarr"
    live_store.mkdir()
    os.utime(live_store, (old_ts, old_ts))

    # Symlinks named .staging_* must never be deleted or followed.
    target_dir = tmp_path / "external_dir"
    target_dir.mkdir()
    orphan_link = tmp_path / ".staging_999_link"
    orphan_link.symlink_to(target_dir)
    os.utime(orphan_link, (old_ts, old_ts), follow_symlinks=False)

    removed = proc.cleanup_stale_orphans(tmp_path, max_age_seconds=7200.0, now=now)

    assert set(removed) == {stale_staging, stale_old, stale_nc}
    assert not stale_staging.exists()
    assert not stale_old.exists()
    assert not stale_nc.exists()
    assert fresh_staging.is_dir()
    assert fresh_old.is_dir()
    assert other_hidden.is_dir()
    assert live_store.is_dir()
    assert orphan_link.is_symlink()
    assert target_dir.is_dir()


def test_cleanup_stale_orphans_is_bounded_oldest_first(tmp_path: Path):
    now = 1_700_000_000.0
    orphans = []
    for idx in range(5):
        d = tmp_path / f".staging_1_{idx:02d}_demo.zarr"
        d.mkdir()
        ts = now - (10 - idx) * 3600.0  # idx=0 is oldest, idx=4 is newest (still >2h)
        os.utime(d, (ts, ts))
        orphans.append(d)

    removed = proc.cleanup_stale_orphans(
        tmp_path, max_age_seconds=7200.0, max_removals=2, now=now
    )
    assert removed == [orphans[0], orphans[1]]
    assert not orphans[0].exists() and not orphans[1].exists()
    assert all(p.is_dir() for p in orphans[2:])


def test_write_dataset_and_cmd_scan_reclaim_stale_orphans(tmp_path: Path):
    old_ts = time.time() - 3 * 3600.0
    fresh_ts = time.time() - 60.0

    # 1) write_dataset cleans stale orphans in out_path.parent while keeping fresh ones.
    source_dir = tmp_path / "out" / "demo"
    source_dir.mkdir(parents=True)
    stale_dir = source_dir / ".staging_10_old_demo.zarr"
    stale_dir.mkdir()
    os.utime(stale_dir, (old_ts, old_ts))
    fresh_dir = source_dir / ".staging_20_active_demo.zarr"
    fresh_dir.mkdir()
    os.utime(fresh_dir, (fresh_ts, fresh_ts))

    proc.write_dataset(_make_ds(), source_dir / "20260708_00z_demo.zarr", fmt="zarr")
    assert not stale_dir.exists()
    assert fresh_dir.is_dir()

    # 2) cmd_scan cleans stale orphans even when no manifests are processed.
    scan_stale = source_dir / ".old_30_leftover_demo.zarr"
    scan_stale.mkdir()
    os.utime(scan_stale, (old_ts, old_ts))
    download_root = tmp_path / "dl"
    download_root.mkdir()

    args = argparse.Namespace(
        config=None,
        download_root=str(download_root),
        output_dir=str(tmp_path / "out"),
        output_format="zarr",
        source=None,
        force=False,
        bbox=None,
        source_type=None,
        workers=None,
        zarr_chunks=None,
    )
    assert cli.cmd_scan(args) == 0
    assert not scan_stale.exists()
    assert fresh_dir.is_dir()

    # 3) cmd_scan --source restricts orphan cleanup to that source folder.
    other_dir = tmp_path / "out" / "other"
    other_dir.mkdir(parents=True)
    demo_stale = source_dir / ".old_40_demo.zarr"
    other_stale = other_dir / ".old_41_other.zarr"
    for p in (demo_stale, other_stale):
        p.mkdir()
        os.utime(p, (old_ts, old_ts))
    args.source = "demo"
    assert cli.cmd_scan(args) == 0
    assert not demo_stale.exists()
    assert other_stale.is_dir()


def test_linux_renameat2_missing_symbol_and_cleanup_error_resilience(tmp_path: Path, monkeypatch):
    rebuild(tmp_path, "demo")
    store = tmp_path / "demo" / "20260708_00z_demo.zarr"
    proc.write_dataset(_make_ds("t2m", fill=1.0), store, fmt="zarr", zarr_options=ZarrOptions())

    # libc without renameat2 attribute -> graceful fallback.
    class OldLibc:
        pass

    monkeypatch.setattr(proc.sys, "platform", "linux")
    monkeypatch.setattr(proc.ctypes, "CDLL", lambda name, use_errno=False: OldLibc())
    proc.write_dataset(_make_ds("u10", fill=2.0), store, fmt="zarr", zarr_options=ZarrOptions())
    assert _leftovers(store.parent) == []
    assert set(_index_snapshot(tmp_path)[1]) == {"u10"}

    # renameat2 succeeds, but deleting the swapped-out old store raises OSError ->
    # live store and coverage index must still reflect the newly published data.
    def fake_renameat2(olddirfd, oldpath, newdirfd, newpath, flags):
        p1, p2 = Path(os.fsdecode(oldpath)), Path(os.fsdecode(newpath))
        tmp = p1.parent / f".swap_tmp_{os.getpid()}"
        os.rename(p2, tmp)
        os.rename(p1, p2)
        os.rename(tmp, p1)
        return 0

    monkeypatch.setattr(proc.ctypes, "CDLL", lambda name, use_errno=False: _fake_libc(fake_renameat2))

    def fail_cleanup(path: Path):
        raise OSError("busy old dir")

    monkeypatch.setattr(proc, "_cleanup_path", fail_cleanup)
    proc.write_dataset(_make_ds("v10", fill=3.0), store, fmt="zarr", zarr_options=ZarrOptions())
    with xr.open_zarr(store, consolidated=True) as actual:
        assert list(actual.data_vars) == ["v10"]
    assert set(_index_snapshot(tmp_path)[1]) == {"v10"}


def test_coverage_index_maintain_ignores_staging_and_accepts_swapped_store(tmp_path: Path):
    import importlib.util

    maintain_path = Path(__file__).parents[1] / "deploy" / "coverage_index_maintain.py"
    spec = importlib.util.spec_from_file_location("cov_maintain_atomic", maintain_path)
    maintain = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(maintain)

    store = tmp_path / "demo" / "20260708_00z_demo.zarr"
    proc.write_dataset(_make_ds("t2m", fill=1.0), store, fmt="zarr", zarr_options=ZarrOptions())
    proc.write_dataset(_make_ds("u10", fill=2.0), store, fmt="zarr", zarr_options=ZarrOptions())

    # Simulate an active sibling staging dir and old backup dir next to the live store.
    (store.parent / ".staging_123_abc_20260709_00z_demo.zarr").mkdir()
    (store.parent / ".old_123_def_20260708_00z_demo.zarr").mkdir()

    report = maintain.reconcile(tmp_path, "demo", apply=True, min_age_seconds=0)
    assert report["action"] == "rebuilt"
    assert report["total"] == 1
    assert set(_index_snapshot(tmp_path)[1]) == {"u10"}

