"""
Sentinel-1 / Sentinel-2 Cloud Gap Filling & Whittaker Smoothing Pipeline
=======================================================================

A scalable, Dask-powered, scientifically grounded workflow for reconstructing
cloud-free 10 m NDVI time series by fusing Sentinel-1 RTC (SAR) backscatter
with Sentinel-2 L2A optical imagery.

Default study area
------------------
Papanasam, Thanjavur District, Tamil Nadu, India (Cauvery Delta cropland)
Bounding box (EPSG:4326): [79.29, 10.89, 79.33, 10.93] (~4.4 km x 4.4 km)
Season: 2023-10-01 to 2024-04-30 (Northeast Monsoon / Samba-Thaladi paddy)

Pipeline steps
--------------
1. Lazy STAC loading (Planetary Computer) with S2 baseline offset handling,
   SCL cloud/shadow masking, exact S1-to-S2 GeoBox alignment, and 15-day
   compositing in linear SAR power domain.
2. Edge-preserving spatial SAR speckle filtering (Enhanced Lee, Lee, or
   Gamma-MAP) applied lazily via ``dask.array.map_overlap`` (seam-free).
3. SAR vegetation feature derivation: VV (dB), VH (dB), Cross-Ratio (dB),
   and Dual-Pol Radar Vegetation Index (RVI).
4. Cloud gap filling using either:
   - ``"hierarchical_ridge"`` (default): Empirical-Bayes per-pixel Ridge
     regression shrinking smoothly toward a scene-wide agricultural prior.
   - ``"random_forest"``: Nonlinear Random Forest regressor trained on
     clear-sky SAR + seasonality pairs.
5. Quantitative cross-validation via synthetic cloud-gap holdout masking.
6. Weighted Whittaker penalized least-squares smoothing (Eilers, 2003)
   giving higher weight to real clear S2 observations than S1-filled gaps,
   with optional asymmetric upper-envelope haze correction.
7. Publication-ready diagnostics and random-pixel time-series plots.

Author: Open-source remote sensing workflow
License: MIT
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple, Union

import dask.array as da
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr
from scipy.ndimage import uniform_filter

# ---------------------------------------------------------------------------
# Default configuration — Papanasam, Thanjavur (Cauvery Delta, Tamil Nadu)
# ---------------------------------------------------------------------------
DEFAULT_BBOX: List[float] = [79.29, 10.89, 79.33, 10.93]
DEFAULT_START_DATE: str = "2023-10-01"
DEFAULT_END_DATE: str = "2024-04-30"
DEFAULT_SCL_MASK_CLASSES: Tuple[int, ...] = (0, 1, 2, 3, 8, 9, 10, 11)
# SCL classes kept by default: 4 (vegetation), 5 (bare soils),
# 6 (water — useful for flooded paddy transplanting), 7 (unclassified).
# To exclude permanent water bodies, add 6 to scl_mask_classes.

PLANETARY_COMPUTER_STAC = "https://planetarycomputer.microsoft.com/api/stac/v1"


# ===========================================================================
# 1. Dask Cluster Helper (works seamlessly in Google Colab and locally)
# ===========================================================================
def create_dask_client(
    n_workers: Optional[int] = None,
    threads_per_worker: int = 2,
    memory_limit: str = "3GB",
    dashboard_port: int = 8787,
):
    """Start a Dask LocalCluster and automatically print the dashboard URL.

    Detects Google Colab environments automatically so the exact same code
    runs on Colab, JupyterLab, Kaggle, or local workstations.
    """
    from dask.distributed import Client as DaskClient
    from dask.distributed import LocalCluster

    if n_workers is None:
        cpu_count = os.cpu_count() or 2
        n_workers = max(1, min(4, cpu_count // threads_per_worker or 1))

    cluster = LocalCluster(
        n_workers=n_workers,
        threads_per_worker=threads_per_worker,
        memory_limit=memory_limit,
        dashboard_address=f":{dashboard_port}",
    )
    client = DaskClient(cluster)

    # Colab proxy URL vs. local dashboard
    try:
        from google.colab.output import eval_js  # type: ignore

        url = eval_js(f"google.colab.kernel.proxyPort({dashboard_port})")
        print(f"Dask Dashboard (Colab): {url}/status")
    except Exception:
        print(f"Dask Dashboard (Local): {client.dashboard_link}")

    return client


def _persist_if_dask(*objs: Any) -> Tuple[Any, ...]:
    """Persist Dask-backed xarray objects once (no-op for plain NumPy objects).

    Uses ``distributed.wait`` when a Distributed Client is active so progress
    happens cleanly in one pass without triggering duplicate remote I/O.
    """
    import dask

    persisted = dask.persist(*objs)
    try:
        from dask.distributed import get_client, wait

        get_client()
        wait(list(persisted))
    except ValueError:
        # No active distributed client; synchronous scheduler already computed
        pass
    return persisted


# ===========================================================================
# 2. Nodata Cleaning, ROI & Lazy STAC Data Loading (S2 L2A + S1 RTC)
# ===========================================================================
def _extract_declared_nodata(da_arr: xr.DataArray) -> List[float]:
    """Collect finite declared nodata / fill values from attrs and encoding."""
    values: List[float] = []
    for src in (da_arr.attrs, da_arr.encoding):
        for key in ("nodata", "_FillValue"):
            raw = src.get(key)
            if raw is None:
                continue
            try:
                val = float(raw)
            except (TypeError, ValueError):
                continue
            if np.isfinite(val) and val not in values:
                values.append(val)
    return values


def clean_sar_nodata(
    s1_ds: xr.Dataset,
    bands: Sequence[str] = ("vh", "vv"),
    extra_nodata: Sequence[float] = (-32768.0,),
) -> xr.Dataset:
    """Safely mask nodata and non-positive values in linear-power Sentinel-1 RTC.

    Sentinel-1 RTC backscatter from Planetary Computer is already in **linear
    power (gamma0)** with ``nodata = -32768.0`` (float32). This helper runs
    lazily on Dask arrays and converts:
    * non-finite values (``NaN``, ``+/-inf``)
    * declared ``attrs['nodata']`` / ``encoding['_FillValue']`` (e.g. ``-32768``)
    * any ``<= 0`` values (physically invalid in linear power gamma0)

    to ``np.nan``, without converting or altering valid linear-scale values.
    """
    out_vars: Dict[str, xr.DataArray] = {}
    for name, da_arr in s1_ds.data_vars.items():
        if name not in bands:
            out_vars[name] = da_arr
            continue

        arr = da_arr.astype("float32")
        valid = np.isfinite(arr) & (arr > 0)
        for nd in _extract_declared_nodata(da_arr) + list(extra_nodata):
            if np.isfinite(nd):
                valid = valid & (arr != np.float32(nd))

        cleaned = arr.where(valid)
        attrs = dict(da_arr.attrs)
        attrs["nodata"] = np.nan
        attrs["scale"] = "linear_power"
        cleaned.attrs = attrs
        # Clear stale integer/sentinel _FillValue so writes never re-encode NaN
        cleaned.encoding = {
            k: v for k, v in da_arr.encoding.items() if k != "_FillValue"
        }
        out_vars[name] = cleaned

    return xr.Dataset(out_vars, coords=s1_ds.coords, attrs=s1_ds.attrs)


def clean_ndvi_nodata(
    ndvi: xr.DataArray,
    valid_range: Tuple[float, float] = (-1.0, 1.0),
) -> xr.DataArray:
    """Safely mask nodata and out-of-range values in an NDVI DataArray (lazy).

    Converts declared ``nodata`` / ``_FillValue`` (e.g. ``-9999``, ``-32768``),
    non-finite values, and values outside ``[-1.0, 1.0]`` to ``np.nan``.
    """
    arr = ndvi.astype("float32")
    lo, hi = valid_range
    valid = np.isfinite(arr) & (arr >= lo) & (arr <= hi)
    for nd in _extract_declared_nodata(ndvi):
        if np.isfinite(nd):
            valid = valid & (arr != np.float32(nd))

    cleaned = arr.where(valid)
    attrs = dict(ndvi.attrs)
    attrs["nodata"] = np.nan
    cleaned.attrs = attrs
    cleaned.encoding = {k: v for k, v in ndvi.encoding.items() if k != "_FillValue"}
    cleaned.name = ndvi.name or "ndvi"
    return cleaned


def _get_asset_nodata(items: Sequence[Any], band: str, default: Optional[float]) -> Optional[float]:
    """Read STAC ``raster:bands[0].nodata`` for an asset if present."""
    for item in items:
        asset = item.assets.get(band)
        if asset is None:
            continue
        rb = asset.extra_fields.get("raster:bands")
        if isinstance(rb, list) and rb and isinstance(rb[0], dict) and "nodata" in rb[0]:
            try:
                return float(rb[0]["nodata"])
            except (TypeError, ValueError):
                continue
    return default


def load_roi_bbox(
    bbox: Optional[Sequence[float]] = None,
    roi_path: Optional[Union[str, Path]] = None,
) -> Tuple[List[float], Any]:
    """Return an EPSG:4326 bounding box [minx, miny, maxx, maxy] and UTM CRS.

    Accepts either an explicit ``bbox`` in lon/lat degrees or a vector file
    (``.gpkg``, ``.shp``, ``.geojson``) via ``roi_path``.
    """
    import geopandas as gpd
    from shapely.geometry import box

    if roi_path is not None:
        gdf = gpd.read_file(roi_path)
        if gdf.crs is None:
            raise ValueError(f"ROI file {roi_path} has no CRS defined.")
        if gdf.crs.to_epsg() != 4326:
            gdf = gdf.to_crs(epsg=4326)
    else:
        coords = list(bbox) if bbox is not None else list(DEFAULT_BBOX)
        if len(coords) != 4:
            raise ValueError("bbox must be [min_lon, min_lat, max_lon, max_lat].")
        gdf = gpd.GeoDataFrame(geometry=[box(*coords)], crs="EPSG:4326")

    bounds = [float(v) for v in gdf.total_bounds]
    utm_crs = gdf.estimate_utm_crs()
    return bounds, utm_crs


def _get_s2_offset_per_time(s2_items: Sequence[Any]) -> Dict[pd.Timestamp, float]:
    """Build a mapping from solar_day date to Sentinel-2 DN additive offset.

    ESA introduced a +1000 DN offset starting with Processing Baseline 04.00
    (January 2022). Subtracting this offset before computing NDVI prevents a
    systematic downward bias over vegetated surfaces.
    """
    offsets: Dict[pd.Timestamp, float] = {}
    for item in s2_items:
        dt = pd.Timestamp(item.datetime).tz_convert(None).normalize()
        props = item.properties or {}
        baseline_str = str(props.get("s2:processing_baseline", "04.00"))
        try:
            baseline = float(baseline_str)
        except ValueError:
            baseline = 4.0
        # Keep offset=1000 if any item on that day is baseline >= 4.0
        item_offset = 1000.0 if baseline >= 4.0 else 0.0
        offsets[dt] = max(offsets.get(dt, 0.0), item_offset)
    return offsets


def load_s2_s1_datacube(
    bbox: Optional[Sequence[float]] = None,
    roi_path: Optional[Union[str, Path]] = None,
    start_date: str = DEFAULT_START_DATE,
    end_date: str = DEFAULT_END_DATE,
    resolution: float = 10.0,
    max_cloud_cover: float = 80.0,
    orbit_state: Optional[Literal["ascending", "descending"]] = "descending",
    composite_freq: str = "15D",
    chunks: Optional[Dict[str, int]] = None,
    scl_mask_classes: Sequence[int] = DEFAULT_SCL_MASK_CLASSES,
    apply_s2_offset: bool = True,
    max_workers: int = 4,
    stac_url: str = PLANETARY_COMPUTER_STAC,
) -> Tuple[xr.DataArray, xr.Dataset]:
    """Lazily search, align, mask, and composite Sentinel-2 NDVI and Sentinel-1 RTC.

    Key upgrades over naive scripts for large-area processing
    ----------------------------------------------------------
    * Fixes ``to_crs`` / ``estimate_utm_crs()`` / ``crs=utm`` / ``groupby='solar_day'``.
    * Handles Sentinel-2 Processing Baseline 04.00+ ``+1000`` DN offset cleanly.
    * Keeps everything **lazy in Dask** until resampling/writing (no premature
      ``.compute()`` on the full un-composited scene stack).
    * Composites Sentinel-1 backscatter in **linear power** (gamma0), never dB.
    * Asserts exact spatial GeoBox equality between S1 and S2.

    Returns
    -------
    ndvi_comp : xr.DataArray
        Cloud-masked, composited NDVI ``(time, y, x)`` (lazy Dask array).
    s1_comp : xr.Dataset
        Composited Sentinel-1 RTC backscatter ``vv`` and ``vh`` in linear
        power units ``(time, y, x)`` (lazy Dask array).
    """
    from concurrent.futures import ThreadPoolExecutor

    import planetary_computer as pc
    from odc.stac import load
    from pystac_client import Client as StacClient

    if chunks is None:
        chunks = {"x": 512, "y": 512, "time": 1}

    roi, utm_crs = load_roi_bbox(bbox=bbox, roi_path=roi_path)
    date_range = f"{start_date}/{end_date}"

    catalog = StacClient.open(stac_url, modifier=pc.sign_inplace)

    # --- Search Sentinel-2 L2A ---
    s2_search = catalog.search(
        collections=["sentinel-2-l2a"],
        bbox=roi,
        datetime=date_range,
        query={"eo:cloud_cover": {"lt": max_cloud_cover}},
    )
    s2_items = list(s2_search.items())
    if not s2_items:
        raise RuntimeError(f"No Sentinel-2 L2A items found for {roi} ({date_range}).")

    # --- Search Sentinel-1 RTC ---
    s1_query = {"sat:orbit_state": {"eq": orbit_state}} if orbit_state else None
    s1_search = catalog.search(
        collections=["sentinel-1-rtc"],
        bbox=roi,
        datetime=date_range,
        query=s1_query,
    )
    s1_items = list(s1_search.items())
    if not s1_items:
        raise RuntimeError(f"No Sentinel-1 RTC items found for {roi} ({date_range}).")

    print(
        f"Found {len(s2_items)} Sentinel-2 L2A scenes and "
        f"{len(s1_items)} Sentinel-1 RTC scenes | CRS: {utm_crs}"
    )

    pool = ThreadPoolExecutor(max_workers=max_workers)

    # Read STAC-declared nodata explicitly so bilinear resampling never blends
    # sentinel values (S2=0, S1 RTC=-32768) into neighboring valid pixels.
    s2_nodata = _get_asset_nodata(s2_items, "B04", default=0.0)
    s1_nodata = _get_asset_nodata(s1_items, "vv", default=-32768.0)

    # --- Load Sentinel-2 lazily ---
    s2_ds = load(
        s2_items,
        bands=["B04", "B08", "SCL"],
        bbox=roi,
        groupby="solar_day",
        chunks=chunks,
        resolution=resolution,
        crs=utm_crs,
        nodata=s2_nodata,
        resampling={"SCL": "nearest", "*": "bilinear"},
        pool=pool,
    )

    # --- Load Sentinel-1 RTC lazily (already linear gamma0 power, nodata=-32768) ---
    s1_ds = load(
        s1_items,
        bands=["vh", "vv"],
        geobox=s2_ds.odc.geobox,
        groupby="solar_day",
        chunks=chunks,
        nodata=s1_nodata,
        resampling="bilinear",
        pool=pool,
    )

    # Verify exact spatial grid alignment
    s2_gbox = s2_ds.odc.geobox
    s1_gbox = s1_ds.odc.geobox
    assert s2_gbox == s1_gbox, (
        f"GeoBox mismatch! S2={s2_gbox.shape}/{s2_gbox.crs}, "
        f"S1={s1_gbox.shape}/{s1_gbox.crs}"
    )
    print(
        f"Aligned GeoBox shape: {s2_gbox.shape} (10m grid, exact match verified) | "
        f"nodata: S2={s2_nodata}, S1 RTC={s1_nodata}"
    )

    # --- Cloud & shadow masking (SCL) + explicit nodata check ---
    bad_mask = s2_ds["SCL"].isin(list(scl_mask_classes)) | (~np.isfinite(s2_ds["SCL"]))
    red_raw = s2_ds["B04"].astype("float32")
    nir_raw = s2_ds["B08"].astype("float32")
    s2_nd = np.float32(s2_nodata if s2_nodata is not None else 0.0)
    red = red_raw.where(~bad_mask & np.isfinite(red_raw) & (red_raw != s2_nd) & (red_raw > 0))
    nir = nir_raw.where(~bad_mask & np.isfinite(nir_raw) & (nir_raw != s2_nd) & (nir_raw > 0))

    # Remove +1000 offset introduced in Sentinel-2 baseline 04.00+
    if apply_s2_offset:
        offset_map = _get_s2_offset_per_time(s2_items)
        times_norm = pd.to_datetime(s2_ds["time"].values).normalize()
        offset_vals = np.array(
            [offset_map.get(t, 1000.0) for t in times_norm], dtype=np.float32
        )
        offset_da = xr.DataArray(
            offset_vals, dims=["time"], coords={"time": s2_ds["time"]}
        )
        # Only subtract offset where raw DN is actually positive
        red = (red - offset_da).clip(min=0.0) / 10000.0
        nir = (nir - offset_da).clip(min=0.0) / 10000.0

    # Safe NDVI (avoid 0/0 division) + explicit nodata/range cleanup
    denom = nir + red
    ndvi = (nir - red) / denom.where(denom > 1e-6)
    ndvi = clean_ndvi_nodata(ndvi, valid_range=(-1.0, 1.0))
    ndvi.name = "ndvi"
    ndvi.attrs.update(
        long_name="Normalized Difference Vegetation Index (cloud-masked)",
        units="dimensionless",
    )

    # Explicitly clean S1 RTC linear-power nodata (e.g. -32768, non-finite, <= 0)
    extra_nd = (-32768.0,) if s1_nodata is None else (s1_nodata, -32768.0)
    s1_clean = clean_sar_nodata(s1_ds[["vh", "vv"]], bands=("vh", "vv"), extra_nodata=extra_nd)

    # Remove tz info if present so resample/reindex always match cleanly
    ndvi_t = pd.to_datetime(ndvi["time"].values)
    if getattr(ndvi_t, "tz", None) is not None:
        ndvi = ndvi.assign_coords(time=ndvi_t.tz_convert(None))
    s1_t = pd.to_datetime(s1_clean["time"].values)
    if getattr(s1_t, "tz", None) is not None:
        s1_clean = s1_clean.assign_coords(time=s1_t.tz_convert(None))

    # --- Temporal compositing (still lazy!) ---
    # Regular shared time axis spanning [start_date, end_date]
    ndvi_comp = ndvi.resample(
        time=composite_freq, origin=start_date
    ).median(skipna=True)
    # Sentinel-1 MUST be averaged in linear power (gamma0), NOT in dB
    s1_comp = s1_clean.resample(
        time=composite_freq, origin=start_date
    ).mean(skipna=True)

    # Reindex both datasets to the exact same regular time coordinate
    t_grid = pd.date_range(start=start_date, end=end_date, freq=composite_freq)
    ndvi_comp = ndvi_comp.reindex(time=t_grid)
    s1_comp = s1_comp.reindex(time=t_grid)

    # Keep spatial chunks balanced after temporal resampling
    spatial_chunks = {k: v for k, v in chunks.items() if k in ("x", "y")}
    ndvi_comp = ndvi_comp.chunk({**spatial_chunks, "time": -1})
    s1_comp = s1_comp.chunk({**spatial_chunks, "time": 1})

    ndvi_comp.attrs.update(
        composite_freq=composite_freq,
        start_date=start_date,
        end_date=end_date,
    )
    s1_comp.attrs.update(
        units="linear gamma0 power",
        orbit_state=str(orbit_state),
        composite_freq=composite_freq,
    )
    return ndvi_comp, s1_comp


# ===========================================================================
# 3. SAR Speckle Filtering (NaN-aware, Dask seam-free via map_overlap)
# ===========================================================================
def _nan_local_mean_var(
    img: np.ndarray, window_size: int
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute NaN-aware local mean and variance using uniform convolution."""
    valid = np.isfinite(img) & (img > 0)
    x = np.where(valid, img, 0.0).astype(np.float64)
    m = valid.astype(np.float64)

    m_sum = uniform_filter(m, size=window_size, mode="reflect")
    x_sum = uniform_filter(x, size=window_size, mode="reflect")
    x2_sum = uniform_filter(x * x, size=window_size, mode="reflect")

    denom = np.maximum(m_sum, 1e-12)
    mean = x_sum / denom
    var = np.maximum(x2_sum / denom - mean * mean, 0.0)
    return mean, var, valid


def _speckle_filter_2d(
    img: np.ndarray,
    method: Literal["enhanced_lee", "lee", "gamma_map", "boxcar"] = "enhanced_lee",
    window_size: int = 5,
    enl: float = 4.0,
    damping: float = 1.0,
) -> np.ndarray:
    """Apply an adaptive spatial speckle filter to a 2D linear-power SAR array."""
    eps = 1e-12
    mean, var, valid = _nan_local_mean_var(img, window_size=window_size)
    x = np.where(valid, img, mean).astype(np.float64)

    if method == "boxcar":
        out = mean
    elif method == "lee":
        # Lee (1980) minimum mean square error multiplicative speckle filter
        sigma_v2 = 1.0 / max(enl, eps)
        var_x = (var - mean * mean * sigma_v2) / (1.0 + sigma_v2)
        w = np.clip(var_x / np.maximum(var, eps), 0.0, 1.0)
        w = np.where(var <= eps, 0.0, w)
        out = mean + w * (x - mean)
    elif method == "enhanced_lee":
        # Lopes et al. (1990) Enhanced Lee filter (best edge preservation)
        cu = 1.0 / np.sqrt(max(enl, eps))
        cmax = np.sqrt(1.0 + 2.0 / max(enl, eps))
        ci = np.sqrt(var) / np.maximum(mean, eps)

        out = x.copy()  # strong targets / edges: keep original (ci >= cmax)
        homo = ci <= cu
        het = (ci > cu) & (ci < cmax)

        out[homo] = mean[homo]
        if np.any(het):
            denom = np.maximum(cmax - ci[het], eps)
            w = np.exp(-damping * (ci[het] - cu) / denom)
            out[het] = mean[het] * w + x[het] * (1.0 - w)
    elif method == "gamma_map":
        # Lopes et al. (1993) Gamma-MAP filter
        cu = 1.0 / np.sqrt(max(enl, eps))
        cmax = np.sqrt(1.0 + 2.0 / max(enl, eps))
        ci = np.sqrt(var) / np.maximum(mean, eps)

        out = x.copy()
        homo = ci <= cu
        het = (ci > cu) & (ci < cmax)

        out[homo] = mean[homo]
        if np.any(het):
            m_h = mean[het]
            x_h = x[het]
            alpha = (1.0 + cu * cu) / np.maximum(ci[het] ** 2 - cu * cu, eps)
            b = alpha - enl - 1.0
            disc = np.maximum((m_h * b) ** 2 + 4.0 * alpha * enl * m_h * x_h, 0.0)
            out[het] = (b * m_h + np.sqrt(disc)) / (2.0 * np.maximum(alpha, eps))
    else:
        raise ValueError(
            f"Unknown speckle filter '{method}'. "
            "Choose from: 'enhanced_lee', 'lee', 'gamma_map', 'boxcar'."
        )

    out = np.where(valid, np.maximum(out, eps), np.nan)
    return out.astype(np.float32)


def speckle_filter_s1(
    s1_ds: xr.Dataset,
    bands: Sequence[str] = ("vh", "vv"),
    method: Literal["enhanced_lee", "lee", "gamma_map", "boxcar"] = "enhanced_lee",
    window_size: int = 5,
    enl: float = 4.0,
    damping: float = 1.0,
) -> xr.Dataset:
    """Apply seam-free spatial speckle filtering to a Sentinel-1 RTC Dataset.

    Automatically handles both in-memory NumPy arrays and lazy Dask arrays
    (using ``dask.array.map_overlap`` so chunk boundaries have zero artifacts).

    Parameters
    ----------
    s1_ds : xr.Dataset
        Sentinel-1 RTC dataset in **linear power** units with dims ``(time, y, x)``
        (or ``(y, x)``).
    bands : sequence of str
        Variables to filter (default ``("vh", "vv")``).
    method : {"enhanced_lee", "lee", "gamma_map", "boxcar"}
        Adaptive speckle filter algorithm.
    window_size : int
        Odd spatial window size in pixels (e.g., 5 -> 50 m x 50 m at 10 m res).
    enl : float
        Equivalent Number of Looks (default 4.0 for Sentinel-1 IW RTC; higher
        values apply stronger smoothing, e.g. 6-10 for multi-scene composites).
    damping : float
        Exponential damping parameter for ``enhanced_lee``.
    """
    if window_size % 2 == 0 or window_size < 3:
        raise ValueError("window_size must be an odd integer >= 3.")

    pad = window_size // 2
    s1_clean = clean_sar_nodata(s1_ds, bands=bands)
    out_vars: Dict[str, xr.DataArray] = {}

    for band in bands:
        if band not in s1_clean:
            continue
        arr = s1_clean[band]
        dims = arr.dims
        has_time = "time" in dims

        def _filter_block(block: np.ndarray) -> np.ndarray:
            if has_time:
                res = np.empty_like(block, dtype=np.float32)
                for t in range(block.shape[0]):
                    res[t] = _speckle_filter_2d(
                        block[t],
                        method=method,
                        window_size=window_size,
                        enl=enl,
                        damping=damping,
                    )
                return res
            return _speckle_filter_2d(
                block,
                method=method,
                window_size=window_size,
                enl=enl,
                damping=damping,
            )

        if hasattr(arr.data, "chunks"):
            # Dask-backed: use overlapping halos along y and x only
            depth: Dict[int, int] = {}
            for axis, dim in enumerate(dims):
                depth[axis] = pad if dim in ("y", "x") else 0
            filtered_data = da.map_overlap(
                _filter_block,
                arr.data.astype(np.float32),
                depth=depth,
                boundary="reflect",
                dtype=np.float32,
                meta=np.array((), dtype=np.float32),
            )
        else:
            filtered_data = _filter_block(np.asarray(arr.data, dtype=np.float32))

        da_out = xr.DataArray(
            filtered_data,
            dims=dims,
            coords=arr.coords,
            attrs={
                **arr.attrs,
                "speckle_filter": method,
                "window_size": window_size,
                "enl": enl,
            },
            name=band,
        )
        out_vars[band] = da_out

    return xr.Dataset(out_vars, coords=s1_ds.coords, attrs=s1_ds.attrs)


def compute_speckle_metrics(
    raw_lin: np.ndarray, filtered_lin: np.ndarray
) -> Dict[str, float]:
    """Compute ENL (Equivalent Number of Looks) and SSI (Speckle Suppression Index).

    Higher ENL and lower SSI (< 1.0) indicate effective speckle suppression.
    """
    r = np.asarray(raw_lin, dtype=np.float64)
    f = np.asarray(filtered_lin, dtype=np.float64)
    mask = np.isfinite(r) & np.isfinite(f) & (r > 0) & (f > 0)
    if mask.sum() < 10:
        return {"enl_raw": np.nan, "enl_filt": np.nan, "ssi": np.nan}

    r, f = r[mask], f[mask]
    mr, sr = float(r.mean()), float(r.std())
    mf, sf = float(f.mean()), float(f.std())
    enl_raw = (mr / max(sr, 1e-12)) ** 2
    enl_filt = (mf / max(sf, 1e-12)) ** 2
    ssi = (sf / max(mf, 1e-12)) / max(sr / max(mr, 1e-12), 1e-12)
    return {"enl_raw": enl_raw, "enl_filt": enl_filt, "ssi": ssi}


# ===========================================================================
# 4. SAR Feature Engineering (dB, Cross-Ratio, Dual-Pol RVI)
# ===========================================================================
def _interp_edge_pad_chunk(block: np.ndarray, t_vals: np.ndarray) -> np.ndarray:
    """Linearly interpolate missing time steps and clamp edges (no bottleneck needed)."""
    orig_shape = block.shape
    nt = orig_shape[-1]
    n_pix = int(np.prod(orig_shape[:-1]))
    arr = block.reshape(n_pix, nt).astype(np.float32)
    out = arr.copy()

    # Fast path: skip pixels with all-valid or all-NaN time series
    valid_mask = np.isfinite(arr)
    n_valid = valid_mask.sum(axis=1)
    needs_fill = (n_valid > 0) & (n_valid < nt)

    for idx in np.flatnonzero(needs_fill):
        m = valid_mask[idx]
        # np.interp linearly interpolates interior gaps and clamps edge values
        out[idx] = np.interp(t_vals, t_vals[m], arr[idx, m]).astype(np.float32)

    return out.reshape(orig_shape)


def _fill_sar_temporal_gaps(da_arr: xr.DataArray) -> xr.DataArray:
    """Fill missing SAR composite bins along ``time`` without requiring bottleneck."""
    if hasattr(da_arr.data, "chunks"):
        da_arr = da_arr.chunk({"time": -1})
    t_vals = np.arange(da_arr.sizes["time"], dtype=np.float64)
    if np.issubdtype(da_arr["time"].dtype, np.datetime64):
        t_ns = da_arr["time"].values.astype("datetime64[D]").astype(np.float64)
        if np.all(np.diff(t_ns) > 0):
            t_vals = t_ns - t_ns[0]

    filled = xr.apply_ufunc(
        _interp_edge_pad_chunk,
        da_arr,
        input_core_dims=[["time"]],
        output_core_dims=[["time"]],
        dask="parallelized",
        output_dtypes=[np.float32],
        kwargs={"t_vals": t_vals},
    ).transpose(*da_arr.dims)
    filled.attrs = da_arr.attrs
    return filled


def compute_sar_features(
    s1_filtered: xr.Dataset,
    eps: float = 1e-6,
    fill_temporal_gaps: bool = True,
) -> xr.Dataset:
    """Derive biophysical SAR features from speckle-filtered linear backscatter.

    Parameters
    ----------
    s1_filtered : xr.Dataset
        Speckle-filtered Sentinel-1 RTC dataset in linear power units.
    fill_temporal_gaps : bool
        If True (default), linearly interpolate missing S1 composite bins along
        ``time`` (in linear power, before dB conversion) and clamp edge bins so
        clouded Sentinel-2 dates that fall between 12-day S1 overpasses still
        receive gap-filling guidance.

    Outputs
    -------
    * ``vh_db`` : 10 * log10(VH)   — sensitive to canopy volume scattering
    * ``vv_db`` : 10 * log10(VV)   — sensitive to surface roughness & moisture
    * ``cr_db`` : vh_db - vv_db    — cross-polarization ratio (dB)
    * ``rvi``   : 4 * VH / (VV + VH) — dual-pol Radar Vegetation Index
    """
    # Sentinel-1 RTC is already in linear power (gamma0); clean nodata lazily
    s1_clean = clean_sar_nodata(s1_filtered, bands=("vh", "vv"))
    vh = s1_clean["vh"]
    vv = s1_clean["vv"]

    if fill_temporal_gaps and "time" in vh.dims and vh.sizes["time"] >= 2:
        # Interpolate in linear power domain before converting to dB (pure NumPy/Dask)
        vh = _fill_sar_temporal_gaps(vh)
        vv = _fill_sar_temporal_gaps(vv)

    vh_db = 10.0 * np.log10(vh.clip(min=eps))
    vv_db = 10.0 * np.log10(vv.clip(min=eps))
    cr_db = vh_db - vv_db
    rvi = (4.0 * vh / (vv + vh).where((vv + vh) > eps)).clip(0.0, 2.0)

    vh_db.attrs = {"long_name": "VH backscatter", "units": "dB"}
    vv_db.attrs = {"long_name": "VV backscatter", "units": "dB"}
    cr_db.attrs = {"long_name": "Cross-polarization ratio (VH/VV)", "units": "dB"}
    rvi.attrs = {"long_name": "Dual-pol Radar Vegetation Index", "units": "dimensionless"}

    return xr.Dataset({"vh_db": vh_db, "vv_db": vv_db, "cr_db": cr_db, "rvi": rvi})


# ===========================================================================
# 5. SAR-Guided Cloud Gap Filling (Hierarchical Ridge or Random Forest)
# ===========================================================================
def _build_feature_stack(
    sar_features: xr.Dataset,
    feature_names: Sequence[str],
    include_seasonality: bool = True,
) -> Tuple[xr.DataArray, List[str]]:
    """Stack SAR bands (and optional DOY harmonics) into a ``(time, y, x, feat)`` array."""
    arrays = [sar_features[name].astype("float32") for name in feature_names]
    names = list(feature_names)

    if include_seasonality and "time" in sar_features.coords:
        times = pd.to_datetime(sar_features["time"].values)
        doy = times.day_of_year.values.astype(np.float32)
        angle = 2.0 * np.pi * doy / 365.25

        template = arrays[0]
        sin_t = xr.DataArray(
            np.sin(angle), dims=["time"], coords={"time": sar_features["time"]}
        ).broadcast_like(template).astype("float32")
        cos_t = xr.DataArray(
            np.cos(angle), dims=["time"], coords={"time": sar_features["time"]}
        ).broadcast_like(template).astype("float32")

        arrays.extend([sin_t, cos_t])
        names.extend(["sin_doy", "cos_doy"])

    # Use coords="minimal" and compat="override" so auxiliary scalar coords
    # (e.g. spatial_ref from odc.stac) do not clash with synthetic DOY bands.
    clean_arrays = [a.drop_vars([c for c in a.coords if c not in a.dims]) for a in arrays]
    X = xr.concat(clean_arrays, dim="feature", join="exact").assign_coords(feature=names)
    X = X.transpose("time", "y", "x", "feature")
    return X, names


def _sample_valid_training_pairs(
    X: xr.DataArray,
    ndvi: xr.DataArray,
    max_samples: int = 50_000,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """Subsample valid (clear NDVI + valid SAR) pixels without loading all data into RAM."""
    rng = np.random.default_rng(seed)

    # Spatial stride so even huge datasets stay well within RAM during prior fitting
    ny, nx = ndvi.sizes["y"], ndvi.sizes["x"]
    ndvi = clean_ndvi_nodata(ndvi)
    nt = ndvi.sizes["time"]
    total_cells = nt * ny * nx
    if total_cells > max_samples * 8:
        stride = max(1, int(np.sqrt(total_cells / (max_samples * 4))))
        X_sub = X.isel(y=slice(None, None, stride), x=slice(None, None, stride))
        y_sub = ndvi.isel(y=slice(None, None, stride), x=slice(None, None, stride))
    else:
        X_sub, y_sub = X, ndvi

    X_np = np.asarray(X_sub.compute().values, dtype=np.float64)
    y_np = np.asarray(y_sub.compute().values, dtype=np.float64)

    n_feat = X_np.shape[-1]
    X_flat = X_np.reshape(-1, n_feat)
    y_flat = y_np.reshape(-1)

    valid = np.isfinite(y_flat) & np.all(np.isfinite(X_flat), axis=1)
    X_valid, y_valid = X_flat[valid], y_flat[valid]

    if len(y_valid) == 0:
        raise ValueError(
            "No overlapping valid (cloud-free S2 + valid S1) observations found!"
        )

    if len(y_valid) > max_samples:
        idx = rng.choice(len(y_valid), size=max_samples, replace=False)
        X_valid, y_valid = X_valid[idx], y_valid[idx]

    return X_valid, y_valid


def _hierarchical_ridge_chunk(
    X_chunk: np.ndarray,
    y_chunk: np.ndarray,
    beta_prior: np.ndarray,
    mu_x: np.ndarray,
    std_x: np.ndarray,
    alpha_shrink: float,
    alpha_intercept: float,
    ndvi_min: float,
    ndvi_max: float,
) -> np.ndarray:
    """Vectorized per-pixel Empirical-Bayes Ridge prediction on a chunk.

    Solves for each pixel p:
        (X_p^T X_p + Lambda) * beta_p = X_p^T y_p + Lambda * beta_prior

    Where ``beta_prior`` is the scene-wide agricultural SAR->NDVI model.
    * Many clear observations -> adapts closely to the individual crop field.
    * Few / zero clear observations -> smoothly shrinks to the global prior.
    """
    # X_chunk: (y, x, time, feat), y_chunk: (y, x, time)
    ny, nx, nt, nf = X_chunk.shape
    n_pix = ny * nx

    # Standardize features & prepend intercept column
    Xs = (X_chunk - mu_x) / std_x
    ones = np.ones((ny, nx, nt, 1), dtype=np.float64)
    Xd = np.concatenate([ones, Xs], axis=-1).reshape(n_pix, nt, nf + 1)
    yd = y_chunk.reshape(n_pix, nt).astype(np.float64)

    valid_x = np.all(np.isfinite(Xd), axis=-1)  # (n_pix, nt)
    valid_train = valid_x & np.isfinite(yd)

    # Zero-out invalid rows so matrix products ignore them cleanly
    Xm = np.where(valid_train[..., None], Xd, 0.0)
    ym = np.where(valid_train, yd, 0.0)

    p = nf + 1
    lam = np.full(p, alpha_shrink, dtype=np.float64)
    lam[0] = alpha_intercept  # lighter shrinkage on per-pixel baseline level
    L_mat = np.diag(lam)
    L_prior = lam * beta_prior  # (p,)

    # Batched normal equations across all pixels in chunk
    # XtX: (n_pix, p, p), Xty: (n_pix, p)
    XtX = np.einsum("pti,ptj->pij", Xm, Xm) + L_mat[None, :, :]
    Xty = np.einsum("pti,pt->pi", Xm, ym) + L_prior[None, :]

    betas = np.linalg.solve(XtX, Xty[..., None])[..., 0]  # (n_pix, p)

    # Predict on all timestamps that have valid SAR features
    Xd_safe = np.where(valid_x[..., None], Xd, 0.0)
    pred = np.einsum("pti,pi->pt", Xd_safe, betas)
    pred = np.clip(pred, ndvi_min, ndvi_max)
    pred = np.where(valid_x, pred, np.nan)

    return pred.reshape(ny, nx, nt).astype(np.float32)


def fill_ndvi_gaps_with_sar(
    ndvi: xr.DataArray,
    sar_features: xr.Dataset,
    method: Literal["hierarchical_ridge", "random_forest"] = "hierarchical_ridge",
    feature_names: Sequence[str] = ("vh_db", "vv_db", "rvi", "cr_db"),
    include_seasonality: bool = True,
    alpha_global: float = 10.0,
    alpha_shrink: float = 6.0,
    alpha_intercept: float = 1.5,
    rf_estimators: int = 120,
    rf_max_depth: int = 14,
    max_train_samples: int = 50_000,
    ndvi_range: Tuple[float, float] = (-0.2, 1.0),
    seed: int = 42,
) -> xr.Dataset:
    """Fill cloud gaps in Sentinel-2 NDVI using speckle-filtered Sentinel-1 features.

    Returns an ``xr.Dataset`` containing:
    * ``ndvi_raw``      : original cloud-masked NDVI composite
    * ``ndvi_sar_pred`` : full SAR-predicted NDVI across all timestamps
    * ``ndvi_filled``   : clear S2 observations preserved, gaps filled by SAR
    * ``fill_flag``     : ``0`` = original clear S2, ``1`` = S1-filled, ``2`` = missing
    """
    ndvi_aligned, sar_aligned = xr.align(ndvi, sar_features, join="inner")
    ndvi_aligned = clean_ndvi_nodata(ndvi_aligned.transpose("time", "y", "x"))
    X, used_features = _build_feature_stack(
        sar_aligned, feature_names=feature_names, include_seasonality=include_seasonality
    )

    # Fit global model on valid (cloud-free S2 + valid S1) sample pairs
    X_train, y_train = _sample_valid_training_pairs(
        X, ndvi_aligned, max_samples=max_train_samples, seed=seed
    )

    # Ensure time is a single chunk for apply_ufunc
    if hasattr(ndvi_aligned.data, "chunks"):
        ndvi_aligned = ndvi_aligned.chunk({"time": -1})
    if hasattr(X.data, "chunks"):
        X = X.chunk({"time": -1, "feature": -1})

    ndvi_min, ndvi_max = ndvi_range
    model_info: Dict[str, Any] = {
        "method": method,
        "features": used_features,
        "n_train_samples": int(len(y_train)),
    }

    if method == "hierarchical_ridge":
        mu_x = X_train.mean(axis=0)
        std_x = np.maximum(X_train.std(axis=0), 1e-6)
        Xs = (X_train - mu_x) / std_x
        Xd = np.concatenate([np.ones((len(Xs), 1)), Xs], axis=1)

        p = Xd.shape[1]
        reg = np.eye(p, dtype=np.float64) * alpha_global
        reg[0, 0] = 0.0  # do not penalize global intercept
        beta_prior = np.linalg.solve(Xd.T @ Xd + reg, Xd.T @ y_train)

        ndvi_pred = xr.apply_ufunc(
            _hierarchical_ridge_chunk,
            X,
            ndvi_aligned,
            input_core_dims=[["time", "feature"], ["time"]],
            output_core_dims=[["time"]],
            dask="parallelized",
            output_dtypes=[np.float32],
            kwargs=dict(
                beta_prior=beta_prior,
                mu_x=mu_x,
                std_x=std_x,
                alpha_shrink=alpha_shrink,
                alpha_intercept=alpha_intercept,
                ndvi_min=ndvi_min,
                ndvi_max=ndvi_max,
            ),
        ).transpose("time", "y", "x")
        model_info["beta_global"] = {
            name: float(val)
            for name, val in zip(["intercept"] + used_features, beta_prior)
        }

    elif method == "random_forest":
        from sklearn.ensemble import RandomForestRegressor

        rf = RandomForestRegressor(
            n_estimators=rf_estimators,
            max_depth=rf_max_depth,
            min_samples_leaf=5,
            n_jobs=-1,
            random_state=seed,
        )
        rf.fit(X_train, y_train)

        def _rf_predict_chunk(X_chunk: np.ndarray) -> np.ndarray:
            ny, nx, nt, nf = X_chunk.shape
            Xf = X_chunk.reshape(-1, nf)
            valid = np.all(np.isfinite(Xf), axis=1)
            out = np.full(len(Xf), np.nan, dtype=np.float32)
            if np.any(valid):
                preds = rf.predict(Xf[valid])
                out[valid] = np.clip(preds, ndvi_min, ndvi_max).astype(np.float32)
            return out.reshape(ny, nx, nt)

        ndvi_pred = xr.apply_ufunc(
            _rf_predict_chunk,
            X,
            input_core_dims=[["time", "feature"]],
            output_core_dims=[["time"]],
            dask="parallelized",
            output_dtypes=[np.float32],
        ).transpose("time", "y", "x")
        model_info["feature_importances"] = {
            name: float(imp)
            for name, imp in zip(used_features, rf.feature_importances_)
        }
    else:
        raise ValueError(
            f"Unknown gap-filling method '{method}'. "
            "Choose from: 'hierarchical_ridge', 'random_forest'."
        )

    valid_s2 = np.isfinite(ndvi_aligned)
    valid_pred = np.isfinite(ndvi_pred)
    ndvi_filled = xr.where(valid_s2, ndvi_aligned, ndvi_pred).astype("float32")

    # 0 = real clear S2 | 1 = S1-gap-filled | 2 = still missing (no S2 & no S1)
    fill_flag = xr.where(
        valid_s2,
        np.int8(0),
        xr.where(valid_pred, np.int8(1), np.int8(2)),
    ).astype("int8")

    ndvi_aligned.name = "ndvi_raw"
    ndvi_pred.name = "ndvi_sar_pred"
    ndvi_filled.name = "ndvi_filled"
    fill_flag.name = "fill_flag"

    fill_flag.attrs = {
        "long_name": "NDVI source flag",
        "flag_values": [0, 1, 2],
        "flag_meanings": "clear_s2 s1_gap_filled missing",
    }

    ds = xr.Dataset(
        {
            "ndvi_raw": ndvi_aligned,
            "ndvi_sar_pred": ndvi_pred,
            "ndvi_filled": ndvi_filled,
            "fill_flag": fill_flag,
        },
        attrs={"gap_fill_model": str(model_info)},
    )
    ds.attrs["model_info"] = model_info
    return ds


def evaluate_gap_filling(
    ndvi: xr.DataArray,
    sar_features: xr.Dataset,
    val_fraction: float = 0.2,
    seed: int = 42,
    **gap_fill_kwargs: Any,
) -> Tuple[Dict[str, float], np.ndarray, np.ndarray]:
    """Cross-validate SAR gap-filling using synthetic random cloud masking.

    Randomly hides ``val_fraction`` of real clear-sky Sentinel-2 observations,
    runs ``fill_ndvi_gaps_with_sar`` strictly on the remaining observations, and
    compares predicted vs. true NDVI on the held-out set.
    """
    rng = np.random.default_rng(seed)
    ndvi_np = np.asarray(ndvi.compute().values, dtype=np.float32)
    sar_np = sar_features.compute()

    valid_mask = np.isfinite(ndvi_np)
    holdout_mask = valid_mask & (rng.random(ndvi_np.shape) < val_fraction)

    ndvi_masked_arr = ndvi.copy(data=np.where(holdout_mask, np.nan, ndvi_np))
    # Compute directly in NumPy for fast CV
    result = fill_ndvi_gaps_with_sar(
        ndvi_masked_arr, sar_np, seed=seed, **gap_fill_kwargs
    )

    pred_np = np.asarray(result["ndvi_sar_pred"].values, dtype=np.float64)
    true_np = ndvi_np.astype(np.float64)

    eval_mask = holdout_mask & np.isfinite(pred_np) & np.isfinite(true_np)
    y_true = true_np[eval_mask]
    y_pred = pred_np[eval_mask]

    if len(y_true) < 5:
        raise ValueError("Too few held-out samples to compute validation metrics.")

    err = y_pred - y_true
    rmse = float(np.sqrt(np.mean(err ** 2)))
    mae = float(np.mean(np.abs(err)))
    bias = float(np.mean(err))
    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((y_true - y_true.mean()) ** 2))
    r2 = float(1.0 - ss_res / max(ss_tot, 1e-12))
    pearson_r = float(np.corrcoef(y_true, y_pred)[0, 1])

    metrics = {
        "r2": r2,
        "rmse": rmse,
        "mae": mae,
        "bias": bias,
        "pearson_r": pearson_r,
        "n_samples": int(len(y_true)),
    }
    return metrics, y_true, y_pred


# ===========================================================================
# 6. Weighted Whittaker Smoother (Eilers, 2003 — pure NumPy, Dask-parallel)
# ===========================================================================
def _difference_matrix(n: int, order: int = 2) -> np.ndarray:
    """Construct the discrete finite-difference matrix D of given order."""
    D = np.eye(n, dtype=np.float64)
    for _ in range(order):
        D = np.diff(D, axis=0)
    return D


def _whittaker_chunk(
    y_chunk: np.ndarray,
    w_chunk: np.ndarray,
    penalty_matrix: np.ndarray,
    n_iter: int = 1,
    asymmetric: bool = False,
    upper_weight: float = 0.2,
    ndvi_min: float = -0.2,
    ndvi_max: float = 1.0,
) -> np.ndarray:
    """Vectorized weighted Whittaker smoother solving (W + lam*D'D)z = Wy.

    If ``asymmetric=True``, runs ``n_iter`` upper-envelope iterations (down-weighting
    points below the fitted curve) to suppress residual unmasked haze/cloud dips.
    """
    orig_shape = y_chunk.shape
    nt = orig_shape[-1]
    n_pix = int(np.prod(orig_shape[:-1]))

    y = y_chunk.reshape(n_pix, nt).astype(np.float64)
    w = w_chunk.reshape(n_pix, nt).astype(np.float64)

    valid = np.isfinite(y) & np.isfinite(w) & (w > 0)
    y_safe = np.where(valid, y, 0.0)
    w_base = np.where(valid, w, 0.0)

    has_data = np.sum(w_base > 0, axis=1) >= 2
    out = np.full((n_pix, nt), np.nan, dtype=np.float64)
    if not np.any(has_data):
        return out.reshape(orig_shape).astype(np.float32)

    yv = y_safe[has_data]
    wv = w_base[has_data].copy()
    w_init = w_base[has_data]
    n_active = yv.shape[0]
    base_A = np.broadcast_to(
        (penalty_matrix + 1e-9 * np.eye(nt, dtype=np.float64))[None, :, :],
        (n_active, nt, nt),
    )
    idx = np.arange(nt)

    z = np.zeros_like(yv)
    iters = max(1, n_iter) if asymmetric else 1
    for it in range(iters):
        A = base_A.copy()
        A[:, idx, idx] += wv
        rhs = (wv * yv)[..., None]
        z = np.linalg.solve(A, rhs)[..., 0]
        if asymmetric and it < iters - 1:
            # Down-weight observations below the smooth curve (cloud-haze bias)
            below = yv < z
            wv = np.where(below, w_init * upper_weight, w_init)

    out[has_data] = np.clip(z, ndvi_min, ndvi_max)
    return out.reshape(orig_shape).astype(np.float32)


def whittaker_smooth(
    ndvi: xr.DataArray,
    fill_flag: Optional[xr.DataArray] = None,
    lam: float = 2.0,
    order: int = 2,
    w_clear: float = 1.0,
    w_filled: float = 0.4,
    asymmetric: bool = False,
    n_iter: int = 2,
    upper_weight: float = 0.2,
    ndvi_range: Tuple[float, float] = (-0.2, 1.0),
) -> xr.DataArray:
    """Smooth a (time, y, x) NDVI DataArray using weighted Whittaker smoothing.

    Parameters
    ----------
    ndvi : xr.DataArray
        Gap-filled (or raw) NDVI with a ``time`` dimension.
    fill_flag : xr.DataArray, optional
        Source flag from :func:`fill_ndvi_gaps_with_sar`. When provided, real
        cloud-free observations receive weight ``w_clear`` while SAR-filled
        gaps receive weight ``w_filled``.
    lam : float
        Smoothing parameter (lambda). Higher values yield smoother curves
        (typical range for 15-day NDVI: ``1.0``–``20.0``).
    order : int
        Finite-difference penalty order (default ``2`` penalizes curvature).
    asymmetric : bool
        If True, iteratively down-weight downward dips to reduce residual haze.
    """
    ndvi = clean_ndvi_nodata(ndvi)
    nt = ndvi.sizes["time"]
    if nt <= order:
        raise ValueError(
            f"Time dimension length ({nt}) must exceed penalty order ({order})."
        )

    D = _difference_matrix(nt, order=order)
    P = float(lam) * (D.T @ D)

    if fill_flag is not None:
        flag_aligned = fill_flag.reindex_like(ndvi)
        weights = xr.where(
            flag_aligned == 0,
            np.float32(w_clear),
            xr.where(flag_aligned == 1, np.float32(w_filled), np.float32(0.0)),
        )
    else:
        weights = xr.where(np.isfinite(ndvi), np.float32(w_clear), np.float32(0.0))

    # Whittaker requires the entire time series of each pixel in one chunk
    if hasattr(ndvi.data, "chunks"):
        ndvi = ndvi.chunk({"time": -1})
    if hasattr(weights.data, "chunks"):
        weights = weights.chunk({"time": -1})

    ndvi_min, ndvi_max = ndvi_range
    smooth = xr.apply_ufunc(
        _whittaker_chunk,
        ndvi,
        weights,
        input_core_dims=[["time"], ["time"]],
        output_core_dims=[["time"]],
        dask="parallelized",
        output_dtypes=[np.float32],
        kwargs=dict(
            penalty_matrix=P,
            n_iter=n_iter,
            asymmetric=asymmetric,
            upper_weight=upper_weight,
            ndvi_min=ndvi_min,
            ndvi_max=ndvi_max,
        ),
    )

    # Restore standard dimension ordering
    target_dims = tuple(d for d in ndvi.dims)
    smooth = smooth.transpose(*target_dims)
    smooth.name = "ndvi_smooth"
    smooth.attrs = {
        "long_name": "Whittaker-smoothed gap-filled NDVI",
        "whittaker_lambda": float(lam),
        "whittaker_order": int(order),
        "w_clear": float(w_clear),
        "w_filled": float(w_filled),
        "asymmetric": bool(asymmetric),
    }
    return smooth


# ===========================================================================
# 7. Visualization Helpers
# ===========================================================================
def plot_speckle_comparison(
    s1_raw: xr.Dataset,
    s1_filt: xr.Dataset,
    band: str = "vh",
    time_idx: int = 0,
    save_path: Optional[Union[str, Path]] = None,
) -> plt.Figure:
    """Compare raw vs. speckle-filtered Sentinel-1 backscatter in dB."""
    raw_lin = np.asarray(s1_raw[band].isel(time=time_idx).compute().values, dtype=np.float64)
    flt_lin = np.asarray(s1_filt[band].isel(time=time_idx).compute().values, dtype=np.float64)
    metrics = compute_speckle_metrics(raw_lin, flt_lin)

    raw_db = 10.0 * np.log10(np.where(raw_lin > 0, raw_lin, np.nan))
    flt_db = 10.0 * np.log10(np.where(flt_lin > 0, flt_lin, np.nan))
    diff_db = flt_db - raw_db

    vmin = float(np.nanpercentile(raw_db, 2))
    vmax = float(np.nanpercentile(raw_db, 98))
    date_str = pd.to_datetime(s1_raw["time"].values[time_idx]).strftime("%Y-%m-%d")
    flt_name = s1_filt[band].attrs.get("speckle_filter", "filtered")

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), constrained_layout=True)

    im0 = axes[0].imshow(raw_db, cmap="gray", vmin=vmin, vmax=vmax)
    axes[0].set_title(f"Raw S1 {band.upper()} (dB)\nENL = {metrics['enl_raw']:.2f}")
    plt.colorbar(im0, ax=axes[0], shrink=0.8, label="γ⁰ (dB)")

    im1 = axes[1].imshow(flt_db, cmap="gray", vmin=vmin, vmax=vmax)
    axes[1].set_title(
        f"{flt_name.replace('_', ' ').title()} {band.upper()} (dB)\n"
        f"ENL = {metrics['enl_filt']:.2f} | SSI = {metrics['ssi']:.3f}"
    )
    plt.colorbar(im1, ax=axes[1], shrink=0.8, label="γ⁰ (dB)")

    im2 = axes[2].imshow(diff_db, cmap="RdBu_r", vmin=-3, vmax=3)
    axes[2].set_title(f"Difference (Filtered − Raw)\nDate: {date_str}")
    plt.colorbar(im2, ax=axes[2], shrink=0.8, label="Δ dB")

    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])

    fig.suptitle(f"Sentinel-1 {band.upper()} Speckle Filtering Assessment", fontsize=13, fontweight="bold")
    if save_path:
        fig.savefig(save_path, dpi=180, bbox_inches="tight")
    return fig


def plot_ndvi_stage_comparison(
    ndvi_raw: xr.DataArray,
    ndvi_filled: xr.DataArray,
    ndvi_smooth: xr.DataArray,
    time_indices: Optional[Sequence[int]] = None,
    n_dates: int = 4,
    vmin: float = 0.0,
    vmax: float = 0.9,
    save_path: Optional[Union[str, Path]] = None,
) -> plt.Figure:
    """Plot spatial grids comparing Raw, S1-Filled, and Whittaker-Smoothed NDVI."""
    raw_np = ndvi_raw.compute()
    fil_np = ndvi_filled.compute()
    smt_np = ndvi_smooth.compute()

    if time_indices is None:
        # Automatically pick dates with the highest cloud-gap coverage
        gap_frac = np.isnan(raw_np.values).mean(axis=(1, 2))
        candidates = np.argsort(gap_frac)[::-1]
        # Exclude completely empty S1+S2 dates
        non_empty = [int(i) for i in candidates if np.isfinite(fil_np.values[i]).any()]
        selected = sorted(non_empty[:n_dates])
        if not selected:
            selected = list(range(min(n_dates, raw_np.sizes["time"])))
    else:
        selected = list(time_indices)

    ncols = len(selected)
    fig, axes = plt.subplots(3, ncols, figsize=(3.6 * ncols, 9.5), constrained_layout=True)
    if ncols == 1:
        axes = axes[:, None]

    row_info = [
        ("Raw Cloud-Masked S2 NDVI", raw_np),
        ("S1 Gap-Filled NDVI", fil_np),
        ("Whittaker-Smoothed NDVI", smt_np),
    ]

    last_im = None
    for c, ti in enumerate(selected):
        date_str = pd.to_datetime(raw_np["time"].values[ti]).strftime("%Y-%m-%d")
        gap_pct = 100.0 * float(np.isnan(raw_np.values[ti]).mean())
        for r, (label, da_arr) in enumerate(row_info):
            ax = axes[r, c]
            last_im = ax.imshow(da_arr.values[ti], cmap="YlGn", vmin=vmin, vmax=vmax)
            ax.set_xticks([])
            ax.set_yticks([])
            if r == 0:
                ax.set_title(f"{date_str}\n({gap_pct:.0f}% cloud gap)", fontsize=10, fontweight="bold")
            if c == 0:
                ax.set_ylabel(label, fontsize=10, fontweight="bold")

    if last_im is not None:
        fig.colorbar(last_im, ax=axes, shrink=0.55, pad=0.02, label="NDVI")
    fig.suptitle(
        "Spatial Reconstruction: Raw vs. SAR Gap-Filled vs. Whittaker-Smoothed NDVI",
        fontsize=13,
        fontweight="bold",
    )
    if save_path:
        fig.savefig(save_path, dpi=180, bbox_inches="tight")
    return fig


def plot_random_pixel_timeseries(
    ndvi_raw: xr.DataArray,
    ndvi_filled: xr.DataArray,
    ndvi_smooth: xr.DataArray,
    fill_flag: Optional[xr.DataArray] = None,
    s1_vh_db: Optional[xr.DataArray] = None,
    n_pixels: int = 6,
    min_clear_obs: int = 3,
    min_filled_obs: int = 1,
    seed: int = 42,
    save_path: Optional[Union[str, Path]] = None,
) -> plt.Figure:
    """Plot before/after/smoothed NDVI time series for random cropland pixels.

    Automatically samples pixels that contain both real cloud-free observations
    and S1-gap-filled timestamps so every subplot clearly demonstrates the fusion.
    """
    raw_np = np.asarray(ndvi_raw.compute().values, dtype=np.float32)
    fil_np = np.asarray(ndvi_filled.compute().values, dtype=np.float32)
    smt_np = np.asarray(ndvi_smooth.compute().values, dtype=np.float32)
    flg_np = (
        np.asarray(fill_flag.compute().values, dtype=np.int8)
        if fill_flag is not None
        else np.where(np.isfinite(raw_np), 0, np.where(np.isfinite(fil_np), 1, 2))
    )
    vh_np = (
        np.asarray(s1_vh_db.compute().values, dtype=np.float32)
        if s1_vh_db is not None
        else None
    )

    times = pd.to_datetime(ndvi_raw["time"].values)
    clear_cnt = np.sum(flg_np == 0, axis=0)
    fill_cnt = np.sum(flg_np == 1, axis=0)
    ndvi_range_pix = np.nanmax(smt_np, axis=0) - np.nanmin(smt_np, axis=0)

    # Prefer active cropland pixels with both clear obs and cloud gaps
    candidates = np.argwhere(
        (clear_cnt >= min_clear_obs)
        & (fill_cnt >= min_filled_obs)
        & (np.nan_to_num(ndvi_range_pix, nan=0.0) >= 0.1)
    )
    if len(candidates) < n_pixels:
        candidates = np.argwhere((clear_cnt >= 1) & (fill_cnt >= 1))
    if len(candidates) == 0:
        raise ValueError("No suitable pixels found with both clear and gap-filled values.")

    rng = np.random.default_rng(seed)
    n_pick = min(n_pixels, len(candidates))
    chosen = candidates[rng.choice(len(candidates), size=n_pick, replace=False)]

    ncols = min(3, n_pick)
    nrows = int(np.ceil(n_pick / ncols))
    fig, axes = plt.subplots(
        nrows, ncols, figsize=(5.5 * ncols, 3.8 * nrows), sharex=True, constrained_layout=True
    )
    axes_flat = np.atleast_1d(axes).ravel()

    has_xy = "x" in ndvi_raw.coords and "y" in ndvi_raw.coords

    for i, (yi, xi) in enumerate(chosen):
        ax = axes_flat[i]
        y_raw = raw_np[:, yi, xi]
        y_fil = fil_np[:, yi, xi]
        y_smt = smt_np[:, yi, xi]
        flg = flg_np[:, yi, xi]

        is_clear = flg == 0
        is_filled = flg == 1

        # Optional secondary axis showing filtered S1 VH backscatter
        if vh_np is not None:
            ax2 = ax.twinx()
            vh_ts = vh_np[:, yi, xi]
            ax2.plot(
                times, vh_ts, color="#6c757d", alpha=0.5, linestyle=":",
                marker=".", markersize=4, linewidth=1.5, label="S1 VH (dB)",
            )
            ax2.set_ylabel("S1 VH (dB)", color="#6c757d", fontsize=8)
            ax2.tick_params(axis="y", colors="#6c757d", labelsize=7)
            ax2.set_zorder(ax.get_zorder() - 1)
            ax.patch.set_visible(False)

        # Gap-filled curve (dashed connector showing raw->filled jump)
        ax.plot(
            times, y_fil, color="#f08c00", linestyle="--", linewidth=1.2,
            alpha=0.8, label="Gap-filled (path)", zorder=2,
        )
        # S1-filled points
        ax.scatter(
            times[is_filled], y_fil[is_filled], color="#f08c00", marker="^",
            s=52, edgecolor="white", linewidth=0.5, label="S1-filled gap", zorder=4,
        )
        # Original clear S2 points
        ax.scatter(
            times[is_clear], y_raw[is_clear], color="#1b4332", marker="o",
            s=46, edgecolor="white", linewidth=0.5, label="Clear S2 NDVI", zorder=5,
        )
        # Whittaker smoothed curve
        ax.plot(
            times, y_smt, color="#0ca678", linewidth=2.4,
            label="Whittaker smoothed", zorder=6,
        )

        if has_xy:
            xc = float(ndvi_raw["x"].values[xi])
            yc = float(ndvi_raw["y"].values[yi])
            ax.set_title(
                f"Pixel ({yi}, {xi}) | x={xc:.0f}, y={yc:.0f}\n"
                f"Clear: {int(is_clear.sum())} | Filled: {int(is_filled.sum())}",
                fontsize=9.5,
                fontweight="bold",
            )
        else:
            ax.set_title(
                f"Pixel ({yi}, {xi}) | Clear: {int(is_clear.sum())} | Filled: {int(is_filled.sum())}",
                fontsize=9.5,
                fontweight="bold",
            )

        ax.set_ylim(-0.1, 1.0)
        ax.set_ylabel("NDVI", fontsize=9)
        ax.grid(alpha=0.25, linestyle="--")
        ax.tick_params(axis="x", rotation=30, labelsize=8)

    # Hide unused subplot panels
    for j in range(n_pick, len(axes_flat)):
        axes_flat[j].set_visible(False)

    # Single shared legend at top (include optional secondary S1 VH axis)
    handles, labels = axes_flat[0].get_legend_handles_labels()
    if vh_np is not None:
        from matplotlib.lines import Line2D
        handles.append(
            Line2D([0], [0], color="#6c757d", alpha=0.6, linestyle=":", marker=".", markersize=5, linewidth=1.6)
        )
        labels.append("S1 VH (dB, right axis)")
    fig.legend(
        handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.04),
        ncol=len(labels), frameon=False, fontsize=9.5,
    )
    fig.suptitle(
        "Random Cropland Pixel Time Series: Raw S2 vs. S1 Gap-Filled vs. Whittaker Smoothed",
        fontsize=12.5,
        fontweight="bold",
        y=1.08,
    )
    if save_path:
        fig.savefig(save_path, dpi=180, bbox_inches="tight")
    return fig


def plot_validation_scatter(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    metrics: Dict[str, float],
    save_path: Optional[Union[str, Path]] = None,
) -> plt.Figure:
    """Plot observed vs. S1-predicted NDVI scatter for synthetic cloud-gap CV."""
    fig, ax = plt.subplots(figsize=(6.0, 5.5), constrained_layout=True)

    hb = ax.hexbin(y_true, y_pred, gridsize=45, cmap="viridis", mincnt=1, bins="log")
    plt.colorbar(hb, ax=ax, label="log₁₀(count)")

    lims = [min(float(y_true.min()), float(y_pred.min()), -0.1), max(float(y_true.max()), float(y_pred.max()), 1.0)]
    ax.plot(lims, lims, "r--", linewidth=1.6, label="1:1 line")
    ax.set_xlim(lims)
    ax.set_ylim(lims)
    ax.set_xlabel("Observed Clear-Sky S2 NDVI", fontsize=11)
    ax.set_ylabel("S1-Predicted NDVI (Held-Out Gaps)", fontsize=11)
    ax.set_title("Cross-Validation: Synthetic Cloud Gap Reconstruction", fontsize=12, fontweight="bold")

    text = (
        f"R²   = {metrics['r2']:.3f}\n"
        f"r    = {metrics['pearson_r']:.3f}\n"
        f"RMSE = {metrics['rmse']:.3f}\n"
        f"MAE  = {metrics['mae']:.3f}\n"
        f"Bias = {metrics['bias']:+.3f}\n"
        f"n    = {metrics['n_samples']:,}"
    )
    ax.text(
        0.04, 0.96, text,
        transform=ax.transAxes,
        va="top", ha="left",
        fontsize=9.5,
        family="monospace",
        bbox=dict(boxstyle="round,pad=0.4", facecolor="white", alpha=0.9, edgecolor="#ccc"),
    )
    ax.grid(alpha=0.25, linestyle="--")
    ax.legend(loc="lower right")
    if save_path:
        fig.savefig(save_path, dpi=180, bbox_inches="tight")
    return fig


# ===========================================================================
# 8. Saving Large-Scale Outputs (Zarr or GeoTIFF)
# ===========================================================================
def save_outputs(
    output_ds: xr.Dataset,
    output_path: Union[str, Path],
    fmt: Literal["zarr", "geotiff"] = "zarr",
) -> Path:
    """Persist reconstructed NDVI datacube to Zarr (recommended) or GeoTIFFs."""
    out = Path(output_path)
    if fmt == "zarr":
        out.parent.mkdir(parents=True, exist_ok=True)
        # Drop non-serializable nested dicts if present
        clean = output_ds.copy()
        clean.attrs = {k: str(v) for k, v in clean.attrs.items()}
        # Avoid Zarr v3 consolidated metadata warning
        try:
            import zarr
            zarr_major = int(zarr.__version__.split(".")[0])
        except Exception:
            zarr_major = 2
        if zarr_major >= 3:
            clean.to_zarr(out, mode="w", consolidated=False)
        else:
            clean.to_zarr(out, mode="w")
        print(f"Saved Zarr datacube -> {out}")
        return out

    if fmt == "geotiff":
        import rioxarray  # noqa: F401 — registers .rio accessor

        out.mkdir(parents=True, exist_ok=True)
        for var in output_ds.data_vars:
            da_var = output_ds[var]
            if da_var.rio.crs is None:
                continue
            tif_path = out / f"{var}.tif"
            if var == "fill_flag":
                # Store categorical flags as uint8 with standard nodata=255
                da_export = da_var.fillna(255).astype("uint8").rio.write_nodata(255)
            else:
                da_export = da_var.astype("float32").rio.write_nodata(np.nan)
            da_export.rio.to_raster(tif_path, compress="DEFLATE", tiled=True)
            print(f"Saved GeoTIFF -> {tif_path}")
        return out

    raise ValueError(f"Unsupported format '{fmt}'. Use 'zarr' or 'geotiff'.")


# ===========================================================================
# 9. End-to-End Orchestrator & CLI
# ===========================================================================
def run_pipeline(
    bbox: Optional[Sequence[float]] = None,
    roi_path: Optional[Union[str, Path]] = None,
    start_date: str = DEFAULT_START_DATE,
    end_date: str = DEFAULT_END_DATE,
    composite_freq: str = "15D",
    speckle_method: Literal["enhanced_lee", "lee", "gamma_map", "boxcar"] = "enhanced_lee",
    speckle_window: int = 5,
    speckle_enl: float = 4.0,
    gap_fill_method: Literal["hierarchical_ridge", "random_forest"] = "hierarchical_ridge",
    whittaker_lam: float = 2.0,
    asymmetric_smoothing: bool = False,
    output_dir: Union[str, Path] = "outputs",
    save_format: Optional[Literal["zarr", "geotiff"]] = "zarr",
    n_plot_pixels: int = 6,
    seed: int = 42,
) -> xr.Dataset:
    """Run the full S1+S2 cloud gap-filling & Whittaker smoothing workflow."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load lazy S2 NDVI & S1 RTC composites
    ndvi_raw, s1_raw = load_s2_s1_datacube(
        bbox=bbox,
        roi_path=roi_path,
        start_date=start_date,
        end_date=end_date,
        composite_freq=composite_freq,
    )

    # Persist the ALREADY-composited datacubes in memory (keeping the full raw
    # scene stack lazy through resampling) so remote STAC COGs are only read once.
    print("Materializing 15-day composites (single STAC pass)...")
    ndvi_raw, s1_raw = _persist_if_dask(ndvi_raw, s1_raw)

    # 2. Speckle-filter Sentinel-1 RTC (linear power domain, seam-free)
    s1_filt = speckle_filter_s1(
        s1_raw,
        method=speckle_method,
        window_size=speckle_window,
        enl=speckle_enl,
    )

    # 3. Derive SAR features (dB backscatter, CR, RVI)
    sar_feats = compute_sar_features(s1_filt)

    # 4. Fill cloud gaps in NDVI using SAR features
    filled_ds = fill_ndvi_gaps_with_sar(
        ndvi_raw,
        sar_feats,
        method=gap_fill_method,
        seed=seed,
    )

    # 5. Weighted Whittaker smoothing
    ndvi_smooth = whittaker_smooth(
        filled_ds["ndvi_filled"],
        fill_flag=filled_ds["fill_flag"],
        lam=whittaker_lam,
        asymmetric=asymmetric_smoothing,
    )

    result_ds = filled_ds.assign(
        ndvi_smooth=ndvi_smooth,
        s1_vh_db=sar_feats["vh_db"],
        s1_vv_db=sar_feats["vv_db"],
        s1_rvi=sar_feats["rvi"],
    )

    # Persist final reconstructed cube before CV + multi-plot diagnostics
    print("Computing speckle filtering, SAR gap filling, and Whittaker smoothing...")
    result_ds, s1_filt, sar_feats = _persist_if_dask(result_ds, s1_filt, sar_feats)

    # 6. Cross-validation metrics on synthetic cloud gaps
    metrics, y_true, y_pred = evaluate_gap_filling(
        ndvi_raw, sar_feats, method=gap_fill_method, seed=seed
    )
    print(
        f"Validation (held-out clear S2) | R²={metrics['r2']:.3f} | "
        f"r={metrics['pearson_r']:.3f} | RMSE={metrics['rmse']:.3f} | "
        f"MAE={metrics['mae']:.3f} | n={metrics['n_samples']}"
    )

    # 7. Save diagnostic figures
    plot_speckle_comparison(
        s1_raw, s1_filt, band="vh", save_path=out_dir / "01_speckle_comparison.png"
    )
    plot_validation_scatter(
        y_true, y_pred, metrics, save_path=out_dir / "02_validation_scatter.png"
    )
    plot_ndvi_stage_comparison(
        result_ds["ndvi_raw"],
        result_ds["ndvi_filled"],
        result_ds["ndvi_smooth"],
        save_path=out_dir / "03_ndvi_spatial_comparison.png",
    )
    plot_random_pixel_timeseries(
        result_ds["ndvi_raw"],
        result_ds["ndvi_filled"],
        result_ds["ndvi_smooth"],
        fill_flag=result_ds["fill_flag"],
        s1_vh_db=result_ds["s1_vh_db"],
        n_pixels=n_plot_pixels,
        seed=seed,
        save_path=out_dir / "04_random_pixel_timeseries.png",
    )
    plt.close("all")

    # 8. Persist datacube
    if save_format == "zarr":
        save_outputs(result_ds, out_dir / "ndvi_reconstructed.zarr", fmt="zarr")
    elif save_format == "geotiff":
        save_outputs(result_ds, out_dir / "geotiffs", fmt="geotiff")

    return result_ds


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Sentinel-1 / Sentinel-2 NDVI cloud gap filling & Whittaker smoothing."
    )
    parser.add_argument(
        "--bbox", type=float, nargs=4, default=DEFAULT_BBOX,
        metavar=("MIN_LON", "MIN_LAT", "MAX_LON", "MAX_LAT"),
        help="AOI bounding box in EPSG:4326 (default: Thanjavur cropland, Tamil Nadu).",
    )
    parser.add_argument("--roi-path", type=str, default=None, help="Optional GPKG/SHP/GeoJSON ROI.")
    parser.add_argument("--start-date", type=str, default=DEFAULT_START_DATE)
    parser.add_argument("--end-date", type=str, default=DEFAULT_END_DATE)
    parser.add_argument("--freq", type=str, default="15D", help="Composite interval (e.g., 15D, 1M).")
    parser.add_argument(
        "--speckle-method", type=str, default="enhanced_lee",
        choices=["enhanced_lee", "lee", "gamma_map", "boxcar"],
    )
    parser.add_argument("--speckle-window", type=int, default=5)
    parser.add_argument("--speckle-enl", type=float, default=4.0)
    parser.add_argument(
        "--gap-fill-method", type=str, default="hierarchical_ridge",
        choices=["hierarchical_ridge", "random_forest"],
    )
    parser.add_argument("--whittaker-lam", type=float, default=2.0)
    parser.add_argument("--asymmetric", action="store_true", help="Enable upper-envelope haze correction.")
    parser.add_argument("--output-dir", type=str, default="outputs")
    parser.add_argument("--save-format", type=str, default="zarr", choices=["zarr", "geotiff"])
    parser.add_argument("--n-pixels", type=int, default=6)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    client = create_dask_client()
    try:
        run_pipeline(
            bbox=None if args.roi_path else args.bbox,
            roi_path=args.roi_path,
            start_date=args.start_date,
            end_date=args.end_date,
            composite_freq=args.freq,
            speckle_method=args.speckle_method,
            speckle_window=args.speckle_window,
            speckle_enl=args.speckle_enl,
            gap_fill_method=args.gap_fill_method,
            whittaker_lam=args.whittaker_lam,
            asymmetric_smoothing=args.asymmetric,
            output_dir=args.output_dir,
            save_format=args.save_format,
            n_plot_pixels=args.n_pixels,
            seed=args.seed,
        )
    finally:
        client.close()
