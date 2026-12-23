"""Crop downloaded GRIB subsets and time-concatenate one (date, cycle) into NetCDF.

Strategy
--------
For each ``f###.subset.grib2`` file in a manifest:

1. ``cfgrib.open_datasets`` splits the heterogeneous GRIB into one
   ``xr.Dataset`` per coherent hypercube.
2. The source adapter (:mod:`climate_restore.sources`) crops each
   hypercube to the configured bbox and applies its rename rules,
   yielding one or more datasets with friendly variable names.
3. Renamed hypercubes are bucketed by their renamed variable signature,
   concatenated across step files, then merged into a single flat
   ``xr.Dataset`` written to one NetCDF4 file (no groups).

The processor itself contains no source-specific logic; everything that
varies between GFS / AIFS / HRRR / ... lives in the adapter.
"""

from __future__ import annotations

import ctypes
import errno
import json
import math
import os
import re
import secrets
import shutil
import stat
import sys
import time
import warnings
from collections import OrderedDict
from collections.abc import Iterable
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

# cfgrib's internal hypercube builder calls xr.merge without an explicit
# ``compat`` argument and triggers a FutureWarning on every call. Filter at
# module import so ProcessPoolExecutor workers (which re-import this module
# but do not run configure_logging) are also covered.
warnings.filterwarnings("ignore", category=FutureWarning, module="cfgrib")

import cfgrib  # noqa: E402
import xarray as xr  # noqa: E402
from tqdm import tqdm  # noqa: E402

from .config import DEFAULT_WORKERS, OutputFormat, ZarrOptions
from .logging_setup import get_logger
from .sources.base import BaseAdapter

DEFAULT_BBOX: tuple[float, float, float, float] = (70.0, 140.0, 15.0, 55.0)

# Suffix per format; ``.zarr`` is a directory store, ``.nc`` a single file.
_FORMAT_SUFFIX: dict[str, str] = {"netcdf": ".nc", "zarr": ".zarr"}

# Hidden sibling prefixes for staging writes and fallback rename backups.
# Both start with "." so Catalog, coverage_index, coverage_index_maintain,
# and restore scanners ignore them.
_STAGING_PREFIX = ".staging_"
_OLD_BACKUP_PREFIX = ".old_"

DEFAULT_STALE_ORPHAN_SECONDS: float = 2 * 3600.0
DEFAULT_MAX_ORPHAN_REMOVALS: int = 32

# Linux renameat2(2) UAPI constants (architecture-independent on Linux).
_AT_FDCWD = -100
_RENAME_EXCHANGE = 2
_RENAME_EXCHANGE_UNSUPPORTED_ERRNOS = frozenset(
    err
    for name in ("ENOSYS", "EINVAL", "EOPNOTSUPP", "ENOTSUP")
    if (err := getattr(errno, name, None)) is not None
)


def format_suffix(fmt: OutputFormat) -> str:
    try:
        return _FORMAT_SUFFIX[fmt]
    except KeyError as e:
        raise ValueError(f"unknown output_format: {fmt!r}") from e

_log = get_logger(__name__)


# Match canonical forecast-lead tokens like ``f000.subset.grib2`` or
# ``gfs_f003.grib2`` so ``process_init`` always orders step files by numeric
# lead even if callers supply unsorted paths.
_GRIB_LEAD_RE = re.compile(r"(?:^|[._-])f(\d+)(?:[._-]|$)")


def _grib_sort_key(idx: int, path: Path) -> tuple[int, int, int]:
    match = _GRIB_LEAD_RE.search(path.name)
    if match is not None:
        return (0, int(match.group(1)), idx)
    return (1, 0, idx)


def _open_hypercubes(grib_path: Path) -> list[xr.Dataset]:
    return cfgrib.open_datasets(
        str(grib_path),
        backend_kwargs={"indexpath": ""},
    )


def _ensure_step_dim(ds: xr.Dataset) -> xr.Dataset:
    if "step" in ds.dims:
        return ds
    if "step" in ds.coords:
        return ds.expand_dims("step")
    return ds


# Module-level so a ProcessPoolExecutor can pickle it. Returns a list of
# (vars_sig, dim_sig, eagerly-loaded ds) tuples; ``.load()`` is required
# so the dataset survives the worker exit (lazy cfgrib refs would dangle).
def _decode_one_grib(
    args: tuple[Path, BaseAdapter, tuple[float, float, float, float]],
) -> list[tuple[tuple[str, ...], tuple[str, ...], xr.Dataset]]:
    grib_path, adapter, bbox = args
    out: list[tuple[tuple[str, ...], tuple[str, ...], xr.Dataset]] = []
    opener = getattr(adapter, "open_hypercubes", None)
    for ds in (opener(grib_path) if opener is not None else _open_hypercubes(grib_path)):
        cropped = adapter.crop_bbox(ds, bbox)
        if cropped.sizes.get("latitude", 0) == 0 or cropped.sizes.get("longitude", 0) == 0:
            continue
        cropped = _ensure_step_dim(cropped)
        for renamed in adapter.rename_hypercube(cropped):
            renamed = renamed.load()
            vars_sig = tuple(sorted(map(str, renamed.data_vars)))
            dim_sig = tuple(sorted(d for d in renamed.dims if d != "step"))
            out.append((vars_sig, dim_sig, renamed))
    return out


def process_init(
    grib_paths: Iterable[Path],
    *,
    adapter: BaseAdapter,
    bbox: tuple[float, float, float, float],
    out_path: Path,
    workers: int = DEFAULT_WORKERS,
    output_format: OutputFormat = "netcdf",
    zarr_options: ZarrOptions | None = None,
) -> list[str]:
    """Process one (date, cycle): crop + time-concat all step files into ``out_path``.

    ``workers`` controls the per-file decode pool. ``workers <= 1`` runs the
    decode loop in-process (useful for debugging); higher values use a
    :class:`ProcessPoolExecutor` to parallelize cfgrib / eccodes which holds
    process-global state and is not thread-safe.

    ``output_format`` picks the writer (``netcdf`` -> single ``.nc`` file,
    ``zarr`` -> ``.zarr`` directory store); ``zarr_options`` is consulted
    only when ``output_format == "zarr"``.

    Returns the sorted list of data-variable names in the written output.
    """
    grib_paths = list(grib_paths)
    if not grib_paths:
        raise ValueError("no GRIB files supplied")

    ordered_paths = [
        p
        for _, p in sorted(
            enumerate(grib_paths), key=lambda pair: _grib_sort_key(pair[0], pair[1])
        )
    ]

    # Bucket renamed hypercubes by (sorted data_vars, sorted non-step dims).
    # Collect decoded results in deterministic ``ordered_paths`` index order
    # (never ``as_completed`` completion order) so duplicate-step resolution
    # via ``sortby("step").drop_duplicates("step", keep="last")`` is identical
    # across ``workers > 1`` and ``workers == 1``.
    buckets: "OrderedDict[tuple[tuple[str, ...], tuple[str, ...]], list[xr.Dataset]]" = OrderedDict()
    workers = max(1, min(workers, len(ordered_paths)))
    bar_kwargs = dict(
        desc=f"[{adapter.name}] {out_path.stem}",
        unit="file",
        disable=not sys.stderr.isatty(),
        leave=False,
        total=len(ordered_paths),
    )
    decoded_by_idx: list[list[tuple[tuple[str, ...], tuple[str, ...], xr.Dataset]]] = [
        [] for _ in range(len(ordered_paths))
    ]
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            future_to_idx = {
                ex.submit(_decode_one_grib, (p, adapter, bbox)): idx
                for idx, p in enumerate(ordered_paths)
            }
            for fut in tqdm(as_completed(future_to_idx), **bar_kwargs):
                decoded_by_idx[future_to_idx[fut]] = fut.result()
    else:
        for idx, p in enumerate(tqdm(ordered_paths, **bar_kwargs)):
            decoded_by_idx[idx] = _decode_one_grib((p, adapter, bbox))

    for decoded in decoded_by_idx:
        for vars_sig, dim_sig, renamed in decoded:
            buckets.setdefault((vars_sig, dim_sig), []).append(renamed)
    decoded_by_idx.clear()

    merger = getattr(adapter, "merge_hypercubes", None)
    if merger is not None:
        final = merger([ds for group in buckets.values() for ds in group])
    else:
        bucket_dss: list[xr.Dataset] = []
        for (vars_sig, _dim_sig), ds_list in buckets.items():
            merged = xr.concat(
                ds_list, dim="step", coords="minimal", compat="override", join="outer"
            ).sortby("step")
            # ECMWF f000 can ship zero-filled min/max previews (e.g. mx2t3/mn2t3
            # labelled step=3h) alongside the canonical f003 step file. Because
            # inputs are collected in ascending lead order and sortby("step")
            # uses stable np.lexsort, keep="last" deterministically selects the
            # canonical later step file over any earlier preview.
            if "step" in merged.dims:
                merged = merged.drop_duplicates("step", keep="last")
            # Drop per-bucket valid_time; rebuilt on the merged step axis below
            # (concat with coords='minimal' may already have dropped it).
            merged = merged.drop_vars("valid_time", errors="ignore")
            bucket_dss.append(merged)
            _log.debug(
                "concat_bucket",
                vars=list(vars_sig),
                steps=int(merged.sizes.get("step", 0)),
                lat=int(merged.sizes.get("latitude", 0)),
                lon=int(merged.sizes.get("longitude", 0)),
            )

        final = xr.merge(bucket_dss, compat="no_conflicts", join="outer")
    if "time" in final.coords and "step" in final.coords:
        final = final.assign_coords(valid_time=final["time"] + final["step"])

    validator = getattr(adapter, "validate_product", None)
    if validator is not None:
        validator(final)

    write_dataset(
        final, out_path, fmt=output_format, zarr_options=zarr_options,
    )

    variables = sorted(map(str, final.data_vars))
    _log.info(
        "processed_init",
        out_path=str(out_path),
        source=adapter.name,
        variables=len(variables),
        steps=int(final.sizes.get("step", 0)),
        fmt=output_format,
    )
    return variables


def _remove_output(out_path: Path) -> None:
    """Drop a prior output if it exists.

    Files are unlinked; ``.zarr`` directories are removed recursively. Any
    other directory is refused to avoid wiping unrelated content.
    """
    if not out_path.exists() and not out_path.is_symlink():
        return
    if out_path.is_symlink():
        out_path.unlink()
        return
    if out_path.is_dir():
        if out_path.suffix != ".zarr":
            raise RuntimeError(
                f"refusing to remove non-zarr directory: {out_path}"
            )
        shutil.rmtree(out_path)
    else:
        out_path.unlink()


def _cleanup_path(path: Path) -> None:
    """Remove a temporary staging/backup path (directory, file, or symlink)."""
    if not path.exists() and not path.is_symlink():
        return
    if path.is_dir() and not path.is_symlink():
        shutil.rmtree(path)
    else:
        path.unlink()


def _validate_target_path(out_path: Path, *, fmt: OutputFormat) -> None:
    """Refuse unsafe overwrites (symlinks or non-zarr directories) up front."""
    if out_path.is_symlink():
        raise RuntimeError(f"refusing to replace symlink: {out_path}")
    if not out_path.exists():
        return
    if fmt == "zarr":
        if out_path.is_dir() and out_path.suffix != ".zarr":
            raise RuntimeError(
                f"refusing to remove non-zarr directory: {out_path}"
            )
    elif fmt == "netcdf":
        if out_path.is_dir():
            raise RuntimeError(
                f"refusing to overwrite directory with netcdf file: {out_path}"
            )


def _sibling_temp_path(out_path: Path, prefix: str) -> Path:
    """Build a hidden sibling path in ``out_path.parent`` for atomic swap.

    Strips leading dots from ``out_path.name`` so already-hidden targets
    (e.g. ``.gefs-control-*.zarr``) keep a clean single-dot prefix.
    """
    base = out_path.name.lstrip(".") or "store"
    if len(base) > 180:
        base = base[-180:]
    return out_path.parent / f"{prefix}{os.getpid()}_{secrets.token_hex(6)}_{base}"


def _create_staging_dir(out_path: Path) -> Path:
    """Atomically reserve an empty hidden sibling staging dir with umask perms."""
    for _ in range(16):
        candidate = _sibling_temp_path(out_path, _STAGING_PREFIX)
        try:
            os.mkdir(candidate)
            return candidate
        except FileExistsError:
            continue
    raise FileExistsError(f"could not allocate unique staging dir for {out_path}")


def _is_orphan_name(name: str) -> bool:
    return name.startswith(_STAGING_PREFIX) or name.startswith(_OLD_BACKUP_PREFIX)


def cleanup_stale_orphans(
    parent: Path,
    *,
    max_age_seconds: float = DEFAULT_STALE_ORPHAN_SECONDS,
    max_removals: int = DEFAULT_MAX_ORPHAN_REMOVALS,
    now: float | None = None,
) -> list[Path]:
    """Remove stale ``.staging_*`` / ``.old_*`` entries older than ``max_age_seconds``.

    Inspects direct children of ``parent`` only (non-recursive), ignores
    symlinks and non-matching entries, and bounds work to at most
    ``max_removals`` oldest stale entries per invocation.
    """
    parent = Path(parent)
    if max_removals <= 0 or not parent.is_dir():
        return []
    cutoff = (time.time() if now is None else now) - max_age_seconds
    try:
        entries = list(os.scandir(parent))
    except OSError as exc:
        _log.warning("orphan_scan_failed", directory=str(parent), error=str(exc))
        return []

    candidates: list[tuple[float, Path, bool]] = []
    for entry in entries:
        if not _is_orphan_name(entry.name):
            continue
        try:
            st = entry.stat(follow_symlinks=False)
        except FileNotFoundError:
            continue
        except OSError as exc:
            _log.warning("orphan_stat_failed", path=entry.path, error=str(exc))
            continue
        if stat.S_ISLNK(st.st_mode):
            continue
        if st.st_mtime < cutoff:
            candidates.append((st.st_mtime, Path(entry.path), stat.S_ISDIR(st.st_mode)))

    candidates.sort(key=lambda item: item[0])
    removed: list[Path] = []
    for _mtime, path, is_dir in candidates[:max_removals]:
        try:
            if is_dir:
                shutil.rmtree(path)
            else:
                path.unlink()
            removed.append(path)
            _log.info("orphan_removed", path=str(path))
        except FileNotFoundError:
            continue
        except OSError as exc:
            _log.warning("orphan_remove_failed", path=str(path), error=str(exc))
    return removed


def _try_rename_exchange(staging: Path, out_path: Path) -> bool:
    """Attempt Linux zero-gap directory swap via ``renameat2(RENAME_EXCHANGE)``.

    Returns ``True`` if ``staging`` and ``out_path`` were exchanged (so
    ``staging`` now points to the previous store), or ``False`` when
    ``renameat2`` / ``RENAME_EXCHANGE`` is unsupported on the current platform
    or filesystem. Raises ``OSError`` on unexpected syscall failures.
    """
    if not sys.platform.startswith("linux"):
        return False
    try:
        libc = ctypes.CDLL(None, use_errno=True)
        renameat2 = getattr(libc, "renameat2", None)
    except OSError:
        return False
    if renameat2 is None:
        return False
    renameat2.argtypes = [
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.c_uint,
    ]
    renameat2.restype = ctypes.c_int
    ctypes.set_errno(0)
    rc = renameat2(
        _AT_FDCWD,
        os.fsencode(staging),
        _AT_FDCWD,
        os.fsencode(out_path),
        _RENAME_EXCHANGE,
    )
    if rc == 0:
        return True
    err = ctypes.get_errno()
    if err in _RENAME_EXCHANGE_UNSUPPORTED_ERRNOS:
        return False
    raise OSError(err, os.strerror(err), str(staging), None, str(out_path))


def _publish_zarr_dir(staging: Path, out_path: Path) -> None:
    """Publish staged Zarr dir ``staging`` into ``out_path`` without symlinks.

    - Fresh publish (``out_path`` absent): single ``os.rename``.
    - Overwrite on Linux with ``renameat2(RENAME_EXCHANGE)``: zero-gap swap,
      then remove the swapped-out old store now sitting at ``staging``.
    - Portable fallback (macOS / unsupported fs): move ``out_path`` to a hidden
      sibling backup, rename ``staging`` into ``out_path`` (rolling back the
      backup if the second rename fails), then remove the backup.
    """
    if not out_path.exists():
        try:
            os.rename(staging, out_path)
            return
        except OSError as exc:
            if exc.errno not in (errno.EEXIST, errno.ENOTEMPTY):
                raise
            # Target appeared concurrently; fall through to atomic swap.

    try:
        exchanged = _try_rename_exchange(staging, out_path)
    except FileNotFoundError:
        if staging.exists() and not out_path.exists():
            os.rename(staging, out_path)
            return
        raise

    if exchanged:
        # ``out_path`` is already live; ``staging`` now holds the old store.
        try:
            _cleanup_path(staging)
        except OSError as exc:
            _log.warning("old_store_cleanup_failed", path=str(staging), error=str(exc))
        return

    old_backup = _sibling_temp_path(out_path, _OLD_BACKUP_PREFIX)
    os.rename(out_path, old_backup)
    try:
        os.rename(staging, out_path)
    except BaseException:
        try:
            if not out_path.exists() and old_backup.exists():
                os.rename(old_backup, out_path)
        except OSError as rollback_exc:
            _log.error(
                "publish_rollback_failed",
                backup=str(old_backup),
                out_path=str(out_path),
                error=str(rollback_exc),
            )
        raise

    try:
        _cleanup_path(old_backup)
    except OSError as exc:
        _log.warning("old_store_cleanup_failed", path=str(old_backup), error=str(exc))


def _clear_chunk_encoding(ds: xr.Dataset) -> None:
    """cfgrib copies NetCDF chunk hints into ``encoding`` which conflict
    with the explicit per-variable ``chunks`` we set for ``to_zarr``."""
    stale = ("chunks", "preferred_chunks", "contiguous", "original_shape")
    for var in list(ds.variables):
        enc = ds[var].encoding
        for key in stale:
            enc.pop(key, None)


def _resolve_dim_chunks(
    ds: xr.Dataset, chunks: dict[str, int]
) -> dict[str, int]:
    """Map a user-facing dim->chunk dict to concrete chunk sizes.

    ``-1`` and ``0`` collapse to the full dim length; oversized requests are
    clipped to the dim length; dims not present in ``ds`` are silently
    dropped so a single default dict works across products.
    """
    resolved: dict[str, int] = {}
    for dim, want in chunks.items():
        if dim not in ds.dims:
            continue
        size = int(ds.sizes[dim])
        if want is None or want <= 0:
            resolved[dim] = size
        else:
            resolved[dim] = min(int(want), size)
    return resolved


def _build_zarr_encoding(
    ds: xr.Dataset, opts: ZarrOptions
) -> dict[str, dict]:
    """Build a per-variable encoding dict for ``to_zarr`` (zarr v2 style).

    Per-variable ``chunks`` are derived from the dim->size map in ``opts``
    so callers don't need dask installed; dims absent from a variable fall
    through to its full size.
    """
    dim_chunks = _resolve_dim_chunks(ds, opts.chunks)
    if opts.compressor == "none":
        compressor = None
    else:
        from numcodecs import Blosc

        compressor = Blosc(
            cname=opts.compressor, clevel=opts.clevel, shuffle=Blosc.SHUFFLE
        )

    encoding: dict[str, dict] = {}
    for var in ds.data_vars:
        da = ds[var]
        chunk_shape = tuple(
            dim_chunks.get(dim, int(da.sizes[dim])) for dim in da.dims
        )
        spec: dict = {"chunks": chunk_shape}
        # Adapters may require explicit fill chunks for structurally sparse axes.
        # Keep this storage hint when replacing the variable's chunk encoding.
        if "write_empty_chunks" in da.encoding:
            spec["write_empty_chunks"] = da.encoding["write_empty_chunks"]
        if compressor is not None:
            spec["compressor"] = compressor
        encoding[var] = spec
    return encoding


def write_dataset(
    ds: xr.Dataset,
    out_path: Path,
    *,
    fmt: OutputFormat = "netcdf",
    zarr_options: ZarrOptions | None = None,
) -> None:
    """Persist ``ds`` as NetCDF4 or Zarr via hidden staging + atomic swap.

    Existing outputs and their coverage index entries remain untouched while
    staging and integrity checks run; failures remove only the staging path.
    For Zarr the dataset is rechunked according to ``zarr_options.chunks``
    (defaulting to ``ZarrOptions()``), compressed per ``zarr_options``, and
    optionally consolidated for fast metadata reads.
    """
    if fmt not in _FORMAT_SUFFIX:
        raise ValueError(f"unknown output_format: {fmt!r}")

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    _validate_target_path(out_path, fmt=fmt)
    cleanup_stale_orphans(out_path.parent)

    if fmt == "netcdf":
        staging = _sibling_temp_path(out_path, _STAGING_PREFIX)
        try:
            ds.to_netcdf(staging, engine="netcdf4")
            os.replace(staging, out_path)
        except BaseException:
            try:
                _cleanup_path(staging)
            except OSError as cleanup_exc:
                _log.warning("staging_cleanup_failed", path=str(staging), error=str(cleanup_exc))
            raise
        return

    opts = zarr_options or ZarrOptions()
    _clear_chunk_encoding(ds)
    encoding = _build_zarr_encoding(ds, opts)
    staging = _create_staging_dir(out_path)
    try:
        ds.to_zarr(
            staging,
            mode="w",
            consolidated=opts.consolidated,
            zarr_format=opts.zarr_format,
            encoding=encoding,
        )
        # 写后 chunk 完整性校验:截断(部分 chunk 没落盘)→ 删 staging + 报错,
        # 绝不触碰已有 out_path 及其覆盖索引,也不把损坏库发布成"已完成"。
        truncated = _verify_zarr_chunks(staging)
        if truncated:
            raise ChunkIntegrityError(
                f"{out_path.name} zarr 写入截断(部分 chunk 缺失),已删除待重切: "
                + "; ".join(truncated)
            )
        _publish_zarr_dir(staging, out_path)
    except BaseException:
        try:
            _cleanup_path(staging)
        except OSError as cleanup_exc:
            _log.warning("staging_cleanup_failed", path=str(staging), error=str(cleanup_exc))
        raise

    from climate_restore.coverage_index import update_store
    update_store(out_path)


class ChunkIntegrityError(RuntimeError):
    """新写的 zarr 库有数组截断:元数据说该有 N 个 chunk,磁盘只写出 M<N 个
    (静默 chunk 写失败 / 写入中断)。库被删除以便重切,不留成损坏的"已完成"产品。"""


def _verify_zarr_chunks(store: Path) -> list[str]:
    """返回 ["<数组>: <写出>/<应有>", ...] —— 写出 chunk 数 **少于** 元数据蕴含
    数量(截断)的数组。全 fill 数组(写出=0)不报(可能合法);只报**部分写入**
    (0<写出<应有):对中国区空间稠密的预报场,这意味着写没完成。step 是单 chunk,
    故稀疏 step 维不会跳 chunk、不会误报。仅 consolidated(有 .zmetadata)时校验。"""
    zm = store / ".zmetadata"
    if not zm.is_file():
        return []
    try:
        meta = json.loads(zm.read_text())["metadata"]
    except Exception:
        return []
    bad: list[str] = []
    for key, za in meta.items():
        if not key.endswith("/.zarray"):
            continue
        arr = key[: -len("/.zarray")]
        shape, chunks = za.get("shape"), za.get("chunks")
        if not shape or not chunks:
            continue
        expected = 1
        for s, c in zip(shape, chunks):
            expected *= max(1, math.ceil(s / c))
        d = store / arr
        if not d.is_dir():
            continue
        got = sum(1 for f in d.iterdir() if not f.name.startswith("."))
        if 0 < got < expected:
            bad.append(f"{arr}: {got}/{expected}")
    return bad
