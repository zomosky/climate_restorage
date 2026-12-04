"""Cold-cache ICON v1 download with real ecCodes GRIB2 decoding."""

from urllib.error import HTTPError

import eccodes
import numpy as np
import pytest

from climate_restore.sources import icon_grid


BASE = "https://opendata.dwd.de/weather/nwp/v1/m/icon/p"
R3B07_UUID = "a27b8de618c411e4820ab5b098c6a5c0"


def _grib_grid(values, uuid=R3B07_UUID):
    message = eccodes.codes_grib_new_from_samples("GRIB2")
    try:
        eccodes.codes_set(message, "gridType", "unstructured_grid")
        eccodes.codes_set(message, "uuidOfHGrid", uuid)
        eccodes.codes_set_values(message, values)
        return eccodes.codes_get_message(message)
    finally:
        eccodes.codes_release(message)


def _sample_upstream(monkeypatch, tmp_path, *, longitude_grid=R3B07_UUID):
    monkeypatch.setenv("CLIMATE_RESTORE_CACHE", str(tmp_path))
    monkeypatch.setattr(icon_grid, "_R3B07_CELLS", 2)
    responses = {
        f"{BASE}/CLAT/r/": b'<a href="2026-12-03T18%3A00/">newer</a>'
                          b'<a href="2026-12-03T12%3A00/">common</a>',
        f"{BASE}/CLON/r/": b'<a href="2026-12-03T12:00/">common</a>'
                          b'<a href="2026-12-03T06%3A00/">older</a>',
        f"{BASE}/CLAT/r/2026-12-03T12%3A00/s/PT000H00M.grib2": _grib_grid([45.0, 50.0]),
        f"{BASE}/CLON/r/2026-12-03T12%3A00/s/PT000H00M.grib2": _grib_grid(
            [100.0, 110.0], uuid=longitude_grid,
        ),
    }

    def fetch(url, timeout):
        if url not in responses:
            raise HTTPError(url, 404, "missing", {}, None)
        return responses.pop(url)

    monkeypatch.setattr(icon_grid, "_http_get", fetch)


def test_icon_v1_grid_cold_start_uses_latest_common_init_and_reuses_cache(monkeypatch, tmp_path):
    _sample_upstream(monkeypatch, tmp_path)

    clat, clon = icon_grid.load_cell_coords()
    np.testing.assert_array_equal(clat, [45.0, 50.0])
    np.testing.assert_array_equal(clon, [100.0, 110.0])
    assert (tmp_path / "icon/cell_coords_r3b07.npz").is_file()
    # The test upstream no longer has any responses. Reading the new cache
    # must work without rerequesting the directories or the field data.
    cached_clat, cached_clon = icon_grid.load_cell_coords()
    np.testing.assert_array_equal(cached_clat, clat)
    np.testing.assert_array_equal(cached_clon, clon)


def test_icon_v1_grid_refuses_unexpected_mesh_before_caching(monkeypatch, tmp_path):
    _sample_upstream(monkeypatch, tmp_path, longitude_grid="abcd" * 8)

    with pytest.raises(ValueError, match="R3B07"):
        icon_grid.load_cell_coords()
    assert not (tmp_path / "icon/cell_coords_r3b07.npz").exists()
