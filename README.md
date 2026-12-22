# SAR–Optical Image Fusion for Cloud Gap Filling & Whittaker Smoothing

A clean, Dask-scalable, scientifically grounded Python workflow that reconstructs continuous **10 m Sentinel-2 NDVI** time series over cloudy agricultural regions by fusing **Sentinel-1 RTC (SAR)** backscatter with optical imagery and applying **weighted Whittaker smoothing**.

Built as an upgrade from notebook prototypes to handle **large-area rasters** without blowing up memory, ready for both **Google Colab** and local execution.

---

## Study Area Example: Tamil Nadu Cropland (Cauvery Delta)

The example notebook targets **Papanasam, Thanjavur District, Tamil Nadu, India** (`[79.29, 10.89, 79.33, 10.93]`, EPSG:4326) during **`2023-10-01` to `2024-04-30`** — the **Northeast Monsoon / Samba–Thaladi paddy season**, where persistent cloud cover makes optical-only NDVI monitoring difficult while Sentinel-1 C-band SAR penetrates clouds every 12 days.

---

## Processing Pipeline

```
Planetary Computer STAC (lazy Dask arrays, chunked 512×512)
 ├── Sentinel-2 L2A (B04, B08, SCL)
 │    ├── Processing Baseline 04.00+ offset correction (−1000 DN)
 │    ├── SCL cloud / shadow / cirrus / defect masking
 │    └── 15-day median NDVI composite
 └── Sentinel-1 RTC (VV, VH, descending orbit)
      ├── Exact GeoBox alignment with Sentinel-2 (asserted)
      ├── 15-day mean composite in LINEAR power (γ⁰, never dB!)
      ├── Seam-free adaptive speckle filtering (dask.array.map_overlap)
      │    └── Enhanced Lee (default) | Lee | Gamma-MAP | Boxcar
      └── SAR features: VH (dB), VV (dB), Cross-Ratio (dB), Dual-Pol RVI

                 ▼
  SAR-Guided Cloud Gap Filling (per-pixel, Dask-parallelized)
   ├── Default: Hierarchical (Empirical-Bayes) Ridge Regression
   │    (X_pᵀX_p + Λ) β_p = X_pᵀy_p + Λ β_global
   └── Optional: Random Forest Regressor (SAR + DOY seasonality)

                 ▼
  Quantitative Cross-Validation (synthetic 20% cloud-gap holdout)
   └── Reports R², Pearson r, RMSE, MAE, and Bias

                 ▼
  Weighted Whittaker Smoothing (Eilers, 2003 — pure NumPy + Dask)
   └── (W + λ DᵀD) z = W y
       • Clear S2 observations: higher weight (w = 1.0)
       • SAR-gap-filled points: lower weight (w = 0.4)
       • Optional asymmetric upper-envelope haze correction

                 ▼
  Diagnostics & Export (Zarr / GeoTIFF + 4 publication-ready figures)
```

---

## What Changed vs. Basic Colab Snippets

| Issue in typical scripts | Upgrade in this repository |
|---|---|
| `gdf.to_csr` / `estimate_utm_crs` / `crs='utm'` bugs | Fixed cleanly in `load_roi_bbox` & `load_s2_s1_datacube` |
| Missing `groupby='solar_day'` (duplicate overlapping tiles) | Enabled for both Sentinel-2 and Sentinel-1 |
| Sentinel-2 `+1000` DN baseline 04.00+ offset ignored | Automatically detected per scene and subtracted before NDVI |
| Calling `.compute()` on full un-composited scene stack | Kept **fully lazy** in Dask through masking & resampling |
| Averaging S1 backscatter in dB or ignoring chunk borders | Composited in **linear γ⁰**; filtered via `da.map_overlap` (zero seams) |
| Colab-only `eval_js` import crashes locally | Safe auto-detection works in Colab, JupyterLab, and local CLI |
| Hardcoded single-file ROI (`/content/bbox_01.gpkg`) | Supports both `bbox=[...]` and any `.gpkg` / `.shp` / `.geojson` |

---

## Repository Structure

```text
Image_fusion_cloud_gap_filling/
├── sar_ndvi_fusion.py                    # Core reusable library + CLI runner
├── notebooks/
│   └── tamilnadu_sar_ndvi_fusion.ipynb   # Step-by-step Colab/Jupyter walkthrough
├── requirements.txt                      # Python dependencies
├── .gitignore
└── LICENSE                               # MIT
```

---

## Quickstart

### 1. Install dependencies

```bash
git clone <your-repo-url>
cd Image_fusion_cloud_gap_filling
pip install -r requirements.txt
```

### 2. Run the interactive notebook

Open [`notebooks/tamilnadu_sar_ndvi_fusion.ipynb`](notebooks/tamilnadu_sar_ndvi_fusion.ipynb) in JupyterLab, VS Code, or **Google Colab**.

### 3. Run from the command line (scalable for large AOIs)

Default Tamil Nadu cropland example:

```bash
python sar_ndvi_fusion.py
```

Custom GeoPackage / Shapefile ROI, Random Forest gap filling, and upper-envelope smoothing:

```bash
python sar_ndvi_fusion.py \
  --roi-path /path/to/your_aoi.gpkg \
  --start-date 2023-10-01 \
  --end-date 2024-04-30 \
  --speckle-method enhanced_lee \
  --speckle-window 5 \
  --gap-fill-method hierarchical_ridge \
  --whittaker-lam 2.0 \
  --asymmetric \
  --save-format zarr \
  --output-dir outputs
```

### 4. Use as a Python module with your own `xarray` data

```python
import sar_ndvi_fusion as fusion

# s1_ds: xr.Dataset with linear-power 'vh' and 'vv' (dims: time, y, x)
# ndvi:  xr.DataArray with cloud-masked NDVI       (dims: time, y, x)

s1_filt = fusion.speckle_filter_s1(
    s1_ds, method="enhanced_lee", window_size=5, enl=4.0
)
sar_feats = fusion.compute_sar_features(s1_filt)

filled_ds = fusion.fill_ndvi_gaps_with_sar(
    ndvi, sar_feats, method="hierarchical_ridge"
)

ndvi_smooth = fusion.whittaker_smooth(
    filled_ds["ndvi_filled"],
    fill_flag=filled_ds["fill_flag"],
    lam=2.0,
)

# Plot random cropland pixels: raw S2 vs. S1-filled vs. Whittaker-smoothed
fusion.plot_random_pixel_timeseries(
    filled_ds["ndvi_raw"],
    filled_ds["ndvi_filled"],
    ndvi_smooth,
    fill_flag=filled_ds["fill_flag"],
    s1_vh_db=sar_feats["vh_db"],
    n_pixels=6,
)
```

---

## Scientific Notes

* **Speckle Filtering Domain**: Always apply spatial speckle filters and temporal averaging to SAR backscatter in **linear power ($\gamma^0$)**, then convert to decibels ($10\log_{10}\gamma^0$).
* **Dual-Pol RVI**: Computed as $\text{RVI} = \frac{4\,\text{VH}}{\text{VV} + \text{VH}}$ in linear power, sensitive to canopy volume scattering and rice phenology.
* **Orbit Consistency**: Using a single orbit direction (`descending` by default) minimizes incidence-angle jumps between consecutive acquisitions.
* **Hierarchical Ridge Shrinkage**: For each pixel, $\hat{\beta}_p = (X_p^T X_p + \Lambda)^{-1}(X_p^T y_p + \Lambda \beta_{\text{global}})$. Pixels with many clear observations adapt to their specific crop's SAR–NDVI response; heavily clouded pixels gracefully shrink toward the scene-wide agricultural prior without overfitting.
* **Weighted Whittaker Smoothing**: Assigning higher weight to real clear-sky optical observations (`w_clear = 1.0`) than SAR-predicted gaps (`w_filled = 0.4`) ensures the final phenology curve stays anchored to genuine Sentinel-2 measurements while bridging monsoon gaps smoothly.

---

## Key References

1. **Lee, J. S. (1980).** Digital image enhancement and noise filtering by use of local statistics. *IEEE TPAMI*, 2(2), 165–168.
2. **Lopes, A., Touzi, R., & Nezry, E. (1990).** Adaptive speckle filters and scene heterogeneity. *IEEE TGRS*, 28(6), 992–1000.
3. **Lopes, A., Nezry, E., Touzi, R., & Laur, H. (1993).** Structure detection and statistical adaptive speckle filtering in SAR images. *IJRS*, 14(9), 1735–1758.
4. **Eilers, P. H. C. (2003).** A perfect smoother. *Analytical Chemistry*, 75(14), 3631–3636.
5. **Mandal, D. et al. (2020).** Dual polarimetric radar vegetation index for crop growth monitoring using Sentinel-1 SAR data. *Remote Sensing of Environment*, 247, 111954.

---

## License

MIT License — see [LICENSE](LICENSE).
