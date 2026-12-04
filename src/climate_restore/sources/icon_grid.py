"""DWD ICON icosahedral → regular lat/lon nearest-neighbour remap.

ICON global GRIB is on an **unstructured icosahedral grid**: each message is a
1-D array of ``values`` indexed by cell (R3B07 ≈ 2.95M cells), and the cell
centre lat/lon are **not** in the data message — they live in DWD's separate
time-invariant ``CLAT`` / ``CLON`` files. This module:

1. downloads + decodes those cell centres once (cached as ``.npz``);
2. builds a nearest-neighbour remap from the cells to a regular lat/lon target
   grid over a bbox, using a KD-tree on unit-sphere xyz (correct across the
   dateline / poles), caching the per-(bbox,res) index.

``remap_values(values, remap)`` then turns any ``(…, values)`` array into a
regular ``(…, lat, lon)`` array by fancy-indexing — cheap once the index exists.
"""

from __future__ import annotations

import os
import re
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import quote, unquote
from uuid import uuid4

import numpy as np

from climate_restore.logging_setup import get_logger

_log = get_logger(__name__)

# Operational global grid R3B07. An incorrect lattice would silently shift
# every value selected by the cached nearest-neighbour indices.
_R3B07_CELLS = 2_949_120
_R3B07_UUID = "a27b8de618c411e4820ab5b098c6a5c0"
_DWD_PARAMETERS = "https://opendata.dwd.de/weather/nwp/v1/m/icon/p"
_RUN_LINK = re.compile(r"""href=["'](\d{4}-\d{2}-\d{2}T\d{2}:00)/["']""")


def cache_dir() -> Path:
    """Where decoded coords + remap indices are cached (env-overridable)."""
    root = os.environ.get("CLIMATE_RESTORE_CACHE")
    d = Path(root) if root else (Path.home() / ".cache" / "climate_restore")
    d = d / "icon"
    d.mkdir(parents=True, exist_ok=True)
    return d


@dataclass(frozen=True)
class Remap:
    """A built nearest-neighbour remap onto a regular grid."""

    lats: np.ndarray          # (nlat,) ascending target latitudes
    lons: np.ndarray          # (nlon,) ascending target longitudes
    index: np.ndarray         # (nlat*nlon,) source cell index for each target point

    @property
    def shape(self) -> tuple[int, int]:
        return (self.lats.size, self.lons.size)


# --- cell coordinates ------------------------------------------------------

def _decode_grib_values(data: bytes) -> np.ndarray:
    """Read one plain GRIB2 coordinate field on the R3B07 grid."""
    from eccodes import (
        codes_get,
        codes_get_array,
        codes_new_from_message,
        codes_release,
    )

    if (
        len(data) < 20 or data[:4] != b"GRIB" or data[7] != 2
        or int.from_bytes(data[8:16], "big") != len(data) or not data.endswith(b"7777")
    ):
        raise ValueError("expected one complete GRIB2 ICON coordinate field")
    gid = codes_new_from_message(data)
    try:
        grid_uuid = codes_get(gid, "uuidOfHGrid")
        if grid_uuid != _R3B07_UUID:
            raise ValueError(f"expected ICON R3B07 grid {_R3B07_UUID}, got {grid_uuid}")
        values = np.asarray(codes_get_array(gid, "values"), dtype="f8")
        if values.size != _R3B07_CELLS or not np.isfinite(values).all():
            raise ValueError(f"invalid ICON R3B07 coordinate array, count={values.size}")
        return values
    finally:
        codes_release(gid)


def _http_get(url: str, timeout: float) -> bytes:
    with urllib.request.urlopen(url, timeout=timeout) as resp:  # noqa: S310 (trusted host)
        return resp.read()


def _find_clatclon_urls() -> tuple[str, str]:
    """Locate the newest common CLAT/CLON run published by DWD v1."""
    by_field = {}
    for field in ("CLAT", "CLON"):
        listing = _http_get(f"{_DWD_PARAMETERS}/{field}/r/", timeout=30.0)
        by_field[field] = set(_RUN_LINK.findall(unquote(listing.decode("utf-8", "replace"))))
    latest = max(by_field["CLAT"] & by_field["CLON"], default=None)
    if latest is None:
        raise RuntimeError("could not locate a common CLAT/CLON run in DWD ICON v1")
    suffix = f"r/{quote(latest, safe='-T')}/s/PT000H00M.grib2"
    return f"{_DWD_PARAMETERS}/CLAT/{suffix}", f"{_DWD_PARAMETERS}/CLON/{suffix}"


def _save_cache(path: Path, **arrays: np.ndarray) -> None:
    # Parallel decode workers can build the same missing cache. Readers must
    # see a complete archive even if another worker is still writing its copy.
    temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    stream = temporary.open("xb")
    try:
        with stream:
            np.savez(stream, **arrays)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def load_cell_coords() -> tuple[np.ndarray, np.ndarray]:
    """Return (clat, clon) cell centres in degrees, downloading once + caching."""
    npz = cache_dir() / "cell_coords_r3b07.npz"
    if npz.is_file():
        with np.load(npz) as cached:
            return cached["clat"], cached["clon"]

    _log.info("icon_grid_download_coords", dest=str(npz))
    clat_url, clon_url = _find_clatclon_urls()
    clat = _decode_grib_values(_http_get(clat_url, timeout=120.0))
    clon = _decode_grib_values(_http_get(clon_url, timeout=120.0))
    _save_cache(npz, clat=clat, clon=clon)
    _log.info("icon_grid_coords_ready", cells=int(clat.size))
    return clat, clon


# --- remap building --------------------------------------------------------

def _lonlat_to_xyz(lat_deg: np.ndarray, lon_deg: np.ndarray) -> np.ndarray:
    """Unit-sphere xyz so KD-tree distances are geodesic-correct everywhere."""
    lat = np.radians(lat_deg)
    lon = np.radians(lon_deg)
    cl = np.cos(lat)
    return np.column_stack([cl * np.cos(lon), cl * np.sin(lon), np.sin(lat)])


def build_remap(
    bbox: tuple[float, float, float, float], res: float
) -> Remap:
    """Nearest-neighbour remap of the ICON cells onto a regular grid, cached.

    ``bbox`` is (west, east, south, north) in degrees; ``res`` the target grid
    spacing. Source cells are pre-filtered to the bbox (+1° margin) so the
    KD-tree stays small, then every target point is matched to its nearest cell.
    """
    from scipy.spatial import cKDTree

    west, east, south, north = bbox
    key = f"remap_{west}_{east}_{south}_{north}_{res}.npz"
    npz = cache_dir() / key
    if npz.is_file():
        with np.load(npz) as cached:
            return Remap(lats=cached["lats"], lons=cached["lons"], index=cached["index"])

    clat, clon = load_cell_coords()
    # Target grid (ascending), inclusive of the north/east edge.
    lats = np.round(np.arange(south, north + res / 2, res), 6)
    lons = np.round(np.arange(west, east + res / 2, res), 6)
    glon, glat = np.meshgrid(lons, lats)  # (nlat, nlon)

    # Pre-filter source cells to the bbox + margin so the tree is small.
    m = 1.0
    sel = (
        (clat >= south - m) & (clat <= north + m)
        & (clon >= west - m) & (clon <= east + m)
    )
    src_idx = np.nonzero(sel)[0]
    if src_idx.size == 0:
        raise RuntimeError(f"no ICON cells inside bbox {bbox}")
    tree = cKDTree(_lonlat_to_xyz(clat[sel], clon[sel]))
    _, nn = tree.query(_lonlat_to_xyz(glat.ravel(), glon.ravel()))
    index = src_idx[nn].astype("i8")  # map back to full cell index

    _save_cache(npz, lats=lats, lons=lons, index=index)
    _log.info(
        "icon_remap_built", bbox=bbox, res=res,
        target=f"{lats.size}x{lons.size}", src_cells=int(src_idx.size),
    )
    return Remap(lats=lats, lons=lons, index=index)


def remap_values(values: np.ndarray, remap: Remap) -> np.ndarray:
    """Map a ``(…, values)`` array to ``(…, nlat, nlon)`` by nearest cell."""
    nlat, nlon = remap.shape
    picked = values[..., remap.index]           # (…, nlat*nlon)
    return picked.reshape(values.shape[:-1] + (nlat, nlon))
