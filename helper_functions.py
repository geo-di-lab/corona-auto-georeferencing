# Functions shared by Workflow.ipynb and TerrainAwareModel.ipynb.
import csv
import os
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patheffects as patheffects
import pyproj
import rasterio
from rasterio.control import GroundControlPoint
from rasterio.enums import Resampling
from rasterio.warp import transform as warp_transform, transform_bounds
from rasterio.windows import from_bounds


def export_gcps_csv(gcps, src_crs, output_path):
    """Writes every GCP's corona pixel coordinates (in the full corona raster) alongside
    the corresponding real-world lat/long to a CSV. gcps are in src_crs (e.g. naip's CRS,
    which is usually a projected CRS in meters, not lat/long), so this reprojects each
    point to EPSG:4326 rather than dumping raw projected coordinates as if they were lat/long.
    """
    xs = [gcp.x for gcp in gcps]
    ys = [gcp.y for gcp in gcps]
    lons, lats = warp_transform(src_crs, 'EPSG:4326', xs, ys)

    with open(output_path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['corona_col', 'corona_row', 'longitude', 'latitude'])
        for gcp, lon, lat in zip(gcps, lons, lats):
            writer.writerow([gcp.col, gcp.row, lon, lat])


def download_naip(points, out_path, crs, target_date, points_crs='EPSG:4326', padding=0.0, scale=None,
                  polygon=False, buffer_m=0.0):
    """Downloads an RGB NAIP mosaic from Google Earth Engine for the box that encloses points.
    Call ee.Authenticate() and ee.Initialize(project=...) before this function.
    points: (x, y) pairs that enclose the area, e.g. get_scene_corners(...).values(). Default CRS is lon/lat.
    out_path: .tif file to write.
    crs: CRS of the output .tif, e.g. 'EPSG:3857'.
    target_date: 'YYYY-MM-DD'. Where NAIP tiles overlap, the tile closest to this date is used.
    padding: pads each side by this fraction of the box width/height (0.05 = 5%).
    scale: pixel size of the download, in units of crs. None uses the native NAIP resolution.
        A large value (e.g. 20) gives a small, fast download for rough georeferencing.
    polygon: False downloads the box that encloses points (padded by padding). True downloads only the
        polygon through points, in their order, grown by buffer_m metres; padding is then not used.
        Use it for a tilted frame, whose bounding box is mostly outside the frame. Outside the polygon
        the file has no data. The download goes in pieces along the frame (download_ee_footprint), so its
        size is about the footprint and not its whole bounding box.
    The download uses the geedim ee.Image.gd accessor (prepareForExport / toGeoTIFF / toNumPy), not the
    deprecated geemap.download_ee_image.
    """
    # Imported here, so the other helpers do not need Earth Engine
    import ee

    xs, ys = [p[0] for p in points], [p[1] for p in points]
    if polygon:
        # only used to find the NAIP images; the download itself goes piece by piece
        lons, lats = warp_transform(points_crs, 'EPSG:4326', xs, ys)
        region = ee.Geometry.Polygon([[list(map(float, p)) for p in zip(lons, lats)]]).buffer(buffer_m)
    else:
        west, south, east, north = min(xs), min(ys), max(xs), max(ys)
        if rasterio.crs.CRS.from_user_input(points_crs) != rasterio.crs.CRS.from_epsg(4326):
            west, south, east, north = transform_bounds(points_crs, 'EPSG:4326', west, south, east, north)

        # Pads the region to give some leeway for matching
        lon_pad = (east - west) * padding
        lat_pad = (north - south) * padding
        region = ee.Geometry.BBox(west - lon_pad, south - lat_pad, east + lon_pad, north + lat_pad)

    # Some years/regions only have NRG/CIR bands, so keep only true RGB images.
    # Sorts by distance from target_date, so the mosaic uses the closest date where images overlap
    # (only one strip of RGB was collected in 2003, so this keeps the year difference as small as possible)
    target = ee.Date(target_date)
    naip_dataset = (
        ee.ImageCollection('USDA/NAIP/DOQQ')
        .filterBounds(region)
        .map(lambda img: img.set(
            'has_rgb', img.bandNames().containsAll(['R', 'G', 'B']),
            'date_dist', ee.Number(img.date().difference(target, 'day')).abs()
        ))
        .filter(ee.Filter.eq('has_rgb', True))
        .sort('date_dist')
    )
    merged = naip_dataset.select(['R', 'G', 'B']).mosaic()  # takes the first non-masked pixel, in sorted order

    if scale is None:
        scale = naip_dataset.first().projection().nominalScale().getInfo()  # native NAIP resolution
    if polygon:
        # In pieces along the frame, so the export is about the footprint and not its whole bounding box
        download_ee_footprint(merged, points, out_path, crs, scale, 'uint8', points_crs=points_crs,
                              buffer_m=buffer_m)
    else:
        download_ee_box(merged, region, out_path, crs, scale, 'uint8')


def download_ee_box(image, region, out_path, crs, scale, dtype):
    """Downloads an Earth Engine image for a region (an ee.Geometry) to a GeoTIFF, with the geedim
    ee.Image.gd accessor. Call ee.Initialize(project=...) first."""
    import geedim  # noqa: F401  (registers the ee.Image.gd accessor)
    prepared = image.gd.prepareForExport(crs=rasterio.crs.CRS.from_user_input(crs).to_string(), region=region,
                                         scale=scale, dtype=dtype)
    # Written to a temporary file first, so a stopped download leaves no file at out_path
    part = Path(out_path).with_suffix('.part.tif')
    prepared.gd.toGeoTIFF(str(part), overwrite=True)
    os.replace(part, out_path)


def _footprint_pieces(points, crs, scale, buffer_m, points_crs, bytes_per_px, max_piece_bytes):
    """Splits a footprint polygon (points, grown by buffer_m metres) into pieces along its long side, so
    that the bounding box of each piece is at most max_piece_bytes. All pieces share one pixel grid.
    Returns (transform, width, height, [(piece polygon, (col0, row0, width, height)), ...]) in crs."""
    import shapely
    crs = rasterio.crs.CRS.from_user_input(crs)
    xs, ys = [p[0] for p in points], [p[1] for p in points]
    if rasterio.crs.CRS.from_user_input(points_crs) != crs:
        xs, ys = warp_transform(points_crs, crs, xs, ys)
    poly = shapely.Polygon(list(zip(xs, ys))).convex_hull
    # buffer_m metres in crs units, measured at the footprint centre
    cx, cy = poly.centroid.x, poly.centroid.y
    lon, lat = warp_transform(crs, 'EPSG:4326', [cx, cx + 1000.0], [cy, cy])
    metres_per_1000_units = pyproj.Geod(ellps='WGS84').inv(lon[0], lat[0], lon[1], lat[1])[2]
    poly = poly.buffer(buffer_m * 1000.0 / metres_per_1000_units)

    minx, miny, maxx, maxy = poly.bounds
    left, top = np.floor(minx / scale) * scale, np.ceil(maxy / scale) * scale
    width, height = int(np.ceil((maxx - left) / scale)), int(np.ceil((top - miny) / scale))
    transform = rasterio.transform.from_origin(left, top, scale, scale)
    along_x = width >= height

    def split(n):
        edges = np.linspace(0, width if along_x else height, n + 1).round().astype(int)
        pieces = []
        for a, b in zip(edges[:-1], edges[1:]):
            band = (shapely.box(left + a * scale, top - height * scale, left + b * scale, top) if along_x
                    else shapely.box(left, top - b * scale, left + width * scale, top - a * scale))
            geom = poly.intersection(band)
            if geom.is_empty:
                continue
            gx0, gy0, gx1, gy1 = geom.bounds
            if along_x:
                c0, c1 = a, b
                r0 = max(0, int(np.floor((top - gy1) / scale)))
                r1 = min(height, int(np.ceil((top - gy0) / scale)))
            else:
                r0, r1 = a, b
                c0 = max(0, int(np.floor((gx0 - left) / scale)))
                c1 = min(width, int(np.ceil((gx1 - left) / scale)))
            # plain Python ints: Earth Engine cannot encode numpy integers
            pieces.append((geom, (int(c0), int(r0), int(c1 - c0), int(r1 - r0))))
        return pieces

    n = 1
    while True:
        pieces = split(n)
        if max(w * h for _, (_, _, w, h) in pieces) * bytes_per_px <= max_piece_bytes or n >= 1024:
            return transform, width, height, pieces
        n *= 2


def download_ee_footprint(image, points, out_path, crs, scale, dtype, points_crs='EPSG:4326', buffer_m=0.0,
                          max_piece_gb=1.0):
    """Downloads an Earth Engine image for a footprint polygon to one GeoTIFF, in pieces.

    A long, tilted frame fills only a small part of its bounding box, but an Earth Engine export always covers
    a whole rectangle. So the footprint (points, grown by buffer_m metres) is cut into pieces along its long
    side; each piece is exported for its own bounding box only, at most max_piece_gb, and written into its
    window of one GeoTIFF on a shared pixel grid. Areas outside the footprint are nodata and take almost no
    disk space. Uses the geedim ee.Image.gd accessor. Call ee.Initialize(project=...) first.

    image: ee.Image. points: (x, y) outline of the footprint in points_crs. crs, scale: grid of the output.
    dtype: output data type ('uint8' for NAIP, 'float32' for a DEM). Nodata is 0 for unsigned
    types and -9999 otherwise.
    """
    import ee
    import geedim  # noqa: F401  (registers the ee.Image.gd accessor)
    crs = rasterio.crs.CRS.from_user_input(crs)
    count = len(image.bandNames().getInfo())
    itemsize = np.dtype(dtype).itemsize
    nodata = 0 if np.dtype(dtype).kind == 'u' else -9999
    transform, width, height, pieces = _footprint_pieces(points, crs, scale, buffer_m, points_crs,
                                                         count * itemsize, max_piece_gb * 1e9)
    total = sum(w * h for _, (_, _, w, h) in pieces) * count * itemsize
    print(f'{len(pieces)} pieces, {total / 1e9:.1f} GB in total (the bounding box would be '
          f'{width * height * count * itemsize / 1e9:.1f} GB)', flush=True)

    profile = dict(driver='GTiff', width=width, height=height, count=count, dtype=dtype, crs=crs,
                   transform=transform, nodata=nodata, tiled=True, blockxsize=512, blockysize=512,
                   compress='deflate', BIGTIFF='YES', SPARSE_OK='TRUE')
    # Written to a temporary file first, so a stopped download leaves no file at out_path
    part = Path(out_path).with_suffix('.part.tif')
    with rasterio.open(part, 'w', **profile) as dst:
        for i, (geom, (c0, r0, w, h)) in enumerate(pieces, 1):
            ee_geom = ee.Geometry(shapely_mapping(geom), crs.to_string(), False)
            piece_tf = [float(v) for v in (scale, 0, transform.c + c0 * scale, 0, -scale, transform.f - r0 * scale)]
            prepared = image.clip(ee_geom).gd.prepareForExport(crs=crs.to_string(), crs_transform=piece_tf,
                                                                shape=(h, w), dtype=dtype)
            array = prepared.gd.toNumPy(masked=True)                      # rows, cols, bands
            data = np.moveaxis(np.ma.filled(array, nodata), -1, 0).astype(dtype)
            dst.write(data, window=rasterio.windows.Window(c0, r0, w, h))
            print(f'  piece {i} of {len(pieces)} written ({w} x {h} px)', flush=True)
    os.replace(part, out_path)


def shapely_mapping(geom):
    """GeoJSON dictionary of a shapely geometry (lazy import, so shapely is only needed for downloads)."""
    import shapely.geometry
    return shapely.geometry.mapping(geom)


def crop_naip_to_points(naip_path, points, points_crs='EPSG:4326', buffer=0.0, out_shape=None,
                        out_path=None, resampling=Resampling.bilinear):
    """Crops naip_path to the box that encloses points, and returns (data, meta).

    points: (x, y) pairs that enclose the area, e.g. get_scene_corners(...).values() or
        [(left, bottom), (right, top)]. Default CRS is lon/lat (EPSG:4326).
    buffer: pads each side by this fraction of the box width/height (0.1 = 10%).
        Use it when the input location is approximate, so the crop still holds the true area.
    out_shape: (height, width) to resample to. None keeps naip's native resolution.
    out_path: if given, also writes the crop to this .tif.
    meta is naip's metadata with the height, width and transform of the crop, ready for rasterio.open(..., 'w', **meta).
    """
    xs, ys = [p[0] for p in points], [p[1] for p in points]
    with rasterio.open(naip_path) as naip:
        left, bottom, right, top = min(xs), min(ys), max(xs), max(ys)
        if rasterio.crs.CRS.from_user_input(points_crs) != naip.crs:
            left, bottom, right, top = transform_bounds(points_crs, naip.crs, left, bottom, right, top)

        pad_x = (right - left) * buffer
        pad_y = (top - bottom) * buffer
        window = from_bounds(left - pad_x, bottom - pad_y, right + pad_x, top + pad_y, transform=naip.transform)

        height, width = out_shape if out_shape is not None else (round(window.height), round(window.width))
        data = naip.read(out_shape=(naip.count, height, width), window=window, resampling=resampling)

        # Scale the transform so the resampled pixels still cover the same ground as the window
        transform = naip.window_transform(window) * rasterio.Affine.scale(window.width / width, window.height / height)
        meta = naip.meta.copy()
        meta.update({'height': height, 'width': width, 'transform': transform})

    if out_path is not None:
        with rasterio.open(out_path, 'w', **meta) as dst:
            dst.write(data)
    return data, meta


# Reads a Long,Lat csv into (lon, lat) tuples. utf-8-sig strips the BOM these files carry.
def read_points_csv(path):
    with open(path, newline='', encoding='utf-8-sig') as f:
        return [(float(r['Long']), float(r['Lat'])) for r in csv.DictReader(f) if r.get('Long')]


# Writes (lon, lat) tuples back out in the same Long,Lat format
def write_points_csv(path, points):
    with open(path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['Long', 'Lat'])
        writer.writerows(points)


# Uses a raster's existing georeferencing to find which (col, row) pixel each lat/long sits on.
# Inverts the affine directly instead of using .index() so the result keeps sub-pixel precision.
def latlon_to_pixels(points, raster_path):
    with rasterio.open(raster_path) as src:
        xs, ys = warp_transform('EPSG:4326', src.crs, [p[0] for p in points], [p[1] for p in points])
        inv = ~src.transform
        return [inv * (x, y) for x, y in zip(xs, ys)]


# Pushes (col, row) pixels through an affine transform into world coords, then out to lat/long
def pixels_to_latlon(pixels, affine_transform, src_crs):
    xs, ys = [], []
    for col, row in pixels:
        x, y = affine_transform * (col, row)
        xs.append(x)
        ys.append(y)
    lons, lats = warp_transform(src_crs, 'EPSG:4326', xs, ys)
    return list(zip(lons, lats))


# True geodesic separation (meters) between two matched sets of lat/long points, plus summary stats
def compare_points(points_a, points_b, label=''):
    geod = pyproj.Geod(ellps='WGS84')
    dists = np.array([geod.inv(a[0], a[1], b[0], b[1])[2] for a, b in zip(points_a, points_b)])
    print(f'{label} n={len(dists)} mean={dists.mean():.1f}m median={np.median(dists):.1f}m '
          f'min={dists.min():.1f}m max={dists.max():.1f}m rmse={np.sqrt((dists**2).mean()):.1f}m')
    return dists


# Plots benchmark residuals over the corona imagery. Each point gets a red dotted line from
# where it started to where the fit moved it, then a second cyan line from there to where it should
# actually be. Unfortunately residuals are tiny compare to the scaled pixel GSD, as a pixel represnts 60m while errors are roughly less than 20m, so that error is artifically increased so it's visible for human comparison.
def display_benchmark_residuals(corona_path, before_points, after_points, truth_points,
                                label='', downscale=8, residual_scale=4):
    with rasterio.open(corona_path) as src:
        out_height = max(1, src.height // downscale)
        out_width = max(1, src.width // downscale)
        img = src.read(out_shape=(src.count, out_height, out_width),
                       resampling=Resampling.bilinear)

    before = np.array(latlon_to_pixels(before_points, corona_path)) / downscale
    after = np.array(latlon_to_pixels(after_points, corona_path)) / downscale
    truth = np.array(latlon_to_pixels(truth_points, corona_path)) / downscale
    shown_truth = after + (truth - after) * residual_scale

    geod = pyproj.Geod(ellps='WGS84')
    residuals = np.array([geod.inv(a[0], a[1], t[0], t[1])[2]
                          for a, t in zip(after_points, truth_points)])

    plt.figure(figsize=(16, 8))
    if img.shape[0] == 1:
        plt.imshow(img[0], cmap='gray')
    else:
        plt.imshow(np.moveaxis(img, 0, -1))

    for i in range(len(before)):
        plt.plot([before[i, 0], after[i, 0]], [before[i, 1], after[i, 1]],
                 color='#E8443A', linestyle=':', linewidth=1.5, zorder=2)
        plt.plot([after[i, 0], shown_truth[i, 0]], [after[i, 1], shown_truth[i, 1]],
                 color='#00B4D8', linestyle='-', linewidth=1.5, zorder=3)

    # distinct marker shapes so identity never rests on colour alone, white edges for
    # legibility against imagery that runs from black ocean to bright land
    plt.scatter(before[:, 0], before[:, 1], s=45, marker='o', c='white',
                edgecolors='black', linewidths=0.8, zorder=4, label='before (rough georef)')
    plt.scatter(after[:, 0], after[:, 1], s=55, marker='X', c='#E8443A',
                edgecolors='white', linewidths=0.8, zorder=5, label='after fit')
    plt.scatter(shown_truth[:, 0], shown_truth[:, 1], s=55, marker='P', c='#00B4D8',
                edgecolors='white', linewidths=0.8, zorder=5,
                label=f'truth (residual x{residual_scale:g})')

    # true (unscaled) residual written beside each cyan leg; the dark outline keeps cyan
    # text readable over bright land as well as dark water
    for i, d in enumerate(residuals):
        plt.annotate(f'{d:.0f} m', xy=(shown_truth[i, 0], shown_truth[i, 1]),
                     xytext=(5, 5), textcoords='offset points', color='#00B4D8',
                     fontsize=8, fontweight='bold', zorder=6,
                     path_effects=[patheffects.withStroke(linewidth=2.5, foreground='black')])

    plt.legend(loc='upper right', framealpha=0.85)
    plt.title(f'{label}residuals vs NAIP truth - n={len(residuals)}  '
              f'median={np.median(residuals):.1f}m  mean={residuals.mean():.1f}m  '
              f'max={residuals.max():.1f}m')
    plt.axis('off')
    plt.tight_layout()
    plt.show()
    return residuals


# Reads a GCP csv written by export_gcps_csv in Workflow.ipynb back into GroundControlPoints in gcp_crs
def read_gcps_csv(path, gcp_crs):
    with open(path, newline='') as f:
        rows = list(csv.DictReader(f))
    xs, ys = warp_transform('EPSG:4326', gcp_crs, [float(r['longitude']) for r in rows],
                            [float(r['latitude']) for r in rows])
    # float, not int: the GCPs can hold sub-pixel positions
    return [GroundControlPoint(float(r['corona_row']), float(r['corona_col']), x, y) for r, x, y in zip(rows, xs, ys)]


def pipeline_paths(entity_id='auto', preprocessing_dir='data/preprocessing'):
    """Returns the file paths that Workflow.ipynb and TerrainAwareModel.ipynb share, as a dict.
    Both notebooks call this function, so they always read and write the same files.

    entity_id: a USGS entity id (e.g. 'DS1026-1078DA011') uses the product of Preprocessing.ipynb,
        <preprocessing_dir>/<entity_id>_rough.tif. Every other file of that frame gets the entity id in its path.
    entity_id='auto': uses the newest *_rough.tif in preprocessing_dir. If there is none, it uses the
        manually georeferenced image (the same as entity_id=None).
    entity_id=None: uses the manually georeferenced image data/source/CoronaCoverage.tif and the original paths.
    """
    preprocessing_dir = Path(preprocessing_dir)
    if entity_id == 'auto':
        products = sorted(preprocessing_dir.glob('*_rough.tif'), key=lambda f: f.stat().st_mtime)
        entity_id = products[-1].name[:-len('_rough.tif')] if products else None

    if entity_id is None:
        return dict(entity_id=None,
                    corona=Path('data/source/CoronaCoverage.tif'), naip=Path('data/source/NAIPCoverage.tif'),
                    dem=Path('data/source/DEMCoverage.tif'), results_dir=Path('data/results'),
                    tiles_dir=Path('data/tiles'), tiles_pass2_dir=Path('data/tiles_pass2'),
                    benchmark_dir=Path('data/benchmark'))

    corona = preprocessing_dir / f'{entity_id}_rough.tif'
    if not corona.is_file():
        raise FileNotFoundError(f'{corona} does not exist. Run Preprocessing.ipynb for {entity_id} first.')
    return dict(entity_id=entity_id, corona=corona,
                naip=Path(f'data/source/{entity_id}_NAIP.tif'), dem=Path(f'data/source/{entity_id}_DEM.tif'),
                results_dir=Path(f'data/results/{entity_id}'),
                tiles_dir=Path(f'data/tiles_{entity_id}'), tiles_pass2_dir=Path(f'data/tiles_pass2_{entity_id}'),
                benchmark_dir=Path(f'data/benchmark/{entity_id}'))


def utm_crs_for_raster(raster_path):
    """Returns the EPSG code of the UTM zone at the centre of a raster, e.g. 'EPSG:32610'.
    UTM is a metric CRS, so distances in it are ground metres."""
    with rasterio.open(raster_path) as src:
        b = src.bounds
        lon, lat = warp_transform(src.crs, 'EPSG:4326', [(b.left + b.right) / 2], [(b.bottom + b.top) / 2])
    zone = int((lon[0] + 180) // 6) % 60 + 1
    return f'EPSG:{(32600 if lat[0] >= 0 else 32700) + zone}'


# ---- Residual error visualization ----
# A global model (affine or projective) is fitted to the GCPs, and the residual of each GCP is drawn as an
# arrow on the image. The arrow points from where the GCP is in the image to where the model says its
# NAIP ground position should be in the image. A global model cannot follow local distortion, so the
# residual field shows what the model leaves out: film distortion, panoramic geometry, relief, and wrong matches.

def _fit_residual_model(pixels, world, kind):
    """Least-squares fit of a global model, image pixel -> world. kind is 'affine' (6 parameters) or
    'projective' (8 parameters, a homography fitted by the normalised DLT method).
    Returns (forward, inverse): functions that map (N, 2) arrays."""
    # Normalise both sides (mean 0, mean distance sqrt 2). Without this the large pixel and world values
    # make the fit lose precision, and the homography fit is badly conditioned.
    def normaliser(p):
        mean = p.mean(0)
        scale = np.sqrt(2) / np.mean(np.hypot(*(p - mean).T))
        return np.array([[scale, 0, -scale * mean[0]], [0, scale, -scale * mean[1]], [0, 0, 1]])

    Tp, Tw = normaliser(pixels), normaliser(world)
    ph = np.c_[pixels, np.ones(len(pixels))] @ Tp.T
    wh = np.c_[world, np.ones(len(world))] @ Tw.T
    if kind == 'affine':
        coef, *_ = np.linalg.lstsq(ph, wh[:, :2], rcond=None)
        Hn = np.vstack([coef.T, [0, 0, 1]])
    elif kind == 'projective':
        x, y, u, v = ph[:, 0], ph[:, 1], wh[:, 0], wh[:, 1]
        zeros, ones = np.zeros_like(x), np.ones_like(x)
        A = np.vstack([np.c_[x, y, ones, zeros, zeros, zeros, -u * x, -u * y, -u],
                       np.c_[zeros, zeros, zeros, x, y, ones, -v * x, -v * y, -v]])
        Hn = np.linalg.svd(A)[2][-1].reshape(3, 3)
    else:
        raise ValueError(f"kind must be 'affine' or 'projective', not {kind!r}")
    H = np.linalg.inv(Tw) @ Hn @ Tp
    H_inv = np.linalg.inv(H)

    def apply(M, p):
        q = np.c_[p, np.ones(len(p))] @ M.T
        return q[:, :2] / q[:, 2:]
    return (lambda p: apply(H, np.asarray(p, float))), (lambda w: apply(H_inv, np.asarray(w, float)))


def display_residual_errors(pixels, world, image_path, models=('affine', 'projective'), keep=None,
                            ground_m_per_unit=1.0, downscale=32, title='', max_arrows=400, grid_cells=80,
                            show_field=True, field_cells=60):
    """Plots the GCP residuals of global models, as arrows on the image and as components along the image.

    pixels: (N, 2) GCP image positions (col, row) in image_path. world: (N, 2) the matched NAIP positions.
    models: any of 'affine' and 'projective'. Each one gets a row of plots.
    keep: optional True/False per GCP. Only these GCPs are used and drawn, for example to leave out
        known wrong matches, so that they do not dominate the fit and the colour scale.
    ground_m_per_unit: metres per world unit, for the labels (EPSG:3857 units are not ground metres).
    max_arrows, grid_cells: with more than max_arrows GCPs, the arrow map shows one median arrow per
        grid cell; the long image side is cut into grid_cells cells.
    For each model, three plots in two rows:
      1. Arrow map, over the full width: each arrow points from the GCP's image position to where the model
         puts its NAIP position, in image pixels, exaggerated so it is visible. Colour is the residual size.
      2. and 3., side by side below it: the residual x component (along the image) and y component
         (across the image) against image column.
    Plots 2 and 3 show how the error changes along the film. A smooth curve is a systematic effect
    (scale change along the panoramic scan, film bending, image motion compensation). Scatter around
    the curve is matching noise. Single large values are wrong matches or relief displacement.
    show_field: True also draws the smooth residual field: the x and y residual of each model as a
        continuous colour map over the image, from the median residual of each grid cell (field_cells
        cells along the long image side). It shows where the error changes across the image, not only
        along it, and where there are no GCPs.
    Returns {model: (N, 2) residuals in image pixels}.
    """
    pixels, world = np.asarray(pixels, float), np.asarray(world, float)
    if keep is not None:
        pixels, world = pixels[np.asarray(keep)], world[np.asarray(keep)]
    if len(pixels) < 5:
        print("Fewer than 5 GCPs - nothing to show")
        return {}

    with rasterio.open(image_path) as src:
        src_w, src_h = src.width, src.height
        h, w = max(1, src.height // downscale), max(1, src.width // downscale)
        img = src.read(1, out_shape=(h, w), resampling=Resampling.average)

    # Each model gets two rows: the arrow map over the full figure width, then the two residual curves.
    # The image row's height follows the image shape, so a long, thin frame is drawn as wide as possible.
    map_h, curve_h = max(2.5, 18 * h / w) + 0.8, 3.8
    fig = plt.figure(figsize=(20, len(models) * (map_h + curve_h)))
    gs = fig.add_gridspec(2 * len(models), 2, height_ratios=[map_h, curve_h] * len(models))
    out = {}
    for i, kind in enumerate(models):
        forward, inverse = _fit_residual_model(pixels, world, kind)
        res_px = inverse(world) - pixels                        # image pixels
        size_px = np.hypot(*res_px.T)
        size_m = np.hypot(*(forward(pixels) - world).T) * ground_m_per_unit
        out[kind] = res_px
        vmax = np.percentile(size_px, 95)

        ax = fig.add_subplot(gs[2 * i, :])
        ax.imshow(img, cmap='gray')
        # With many GCPs the arrows overlap. Then one arrow per grid cell shows the median residual of the
        # GCPs in that cell (cells with fewer than 3 GCPs are left out).
        if len(pixels) > max_arrows:
            cell = max(src_w, src_h) / grid_cells
            key = (pixels // cell).astype(int)
            cells = {}
            for k, p, r in zip(map(tuple, key), pixels, res_px):
                cells.setdefault(k, []).append((p, r))
            groups = [np.array(v) for v in cells.values() if len(v) >= 3]
            arrow_at = np.array([np.median(g[:, 0], axis=0) for g in groups])
            arrow = np.array([np.median(g[:, 1], axis=0) for g in groups])
            note = f'median of each {cell:.0f} px cell'
        else:
            arrow_at, arrow, note = pixels, res_px, 'one arrow per GCP'
        arrow_size = np.hypot(*arrow.T)
        # Arrow length: the 90th percentile residual is drawn 1.5 grid cells long (cell = long image side /
        # grid_cells), so neighbouring arrows do not overlap, also on a long, thin frame
        target = 1.5 * max(src_w, src_h) / grid_cells / downscale
        scale = target / max(np.percentile(arrow_size, 90) / downscale, 1e-9)
        q = ax.quiver(arrow_at[:, 0] / downscale, arrow_at[:, 1] / downscale,
                      arrow[:, 0] / downscale * scale, arrow[:, 1] / downscale * scale, arrow_size,
                      angles='xy', scale_units='xy', scale=1, width=0.0025, cmap='viridis', clim=(0, vmax))
        fig.colorbar(q, ax=ax, fraction=0.02, pad=0.01, label='residual (image px)')
        ax.set_title(f'{title}{kind}: residual arrows ({note}), exaggerated {scale:.0f} times\n'
                     f'median {np.median(size_px):.1f} px ({np.median(size_m):.0f} m), '
                     f'rms {np.sqrt((size_px ** 2).mean()):.1f} px')
        ax.axis('off')

        for j, (comp, name) in enumerate(((0, 'x (along the image)'), (1, 'y (across the image)'))):
            ax = fig.add_subplot(gs[2 * i + 1, j])
            ax.scatter(pixels[:, 0], res_px[:, comp], s=4, alpha=0.4, c=size_px, cmap='viridis', vmax=vmax)
            # Median in 30 bins along the image, to show the systematic part
            bins = np.linspace(pixels[:, 0].min(), pixels[:, 0].max(), 31)
            idx = np.digitize(pixels[:, 0], bins) - 1
            centres, medians = [], []
            for b in range(30):
                if (idx == b).sum() >= 3:
                    centres.append((bins[b] + bins[b + 1]) / 2)
                    medians.append(np.median(res_px[idx == b, comp]))
            ax.plot(centres, medians, c='#E8443A', lw=2, label='median in 30 bins')
            ax.axhline(0, c='k', lw=0.6)
            lim = np.percentile(np.abs(res_px[:, comp]), 98) * 1.2
            ax.set_ylim(-lim, lim)
            ax.set_xlabel('image column (px)')
            ax.set_ylabel(f'residual {name} (px)')
            ax.set_title(f'{kind}: residual {name}')
            ax.legend(loc='upper right')
    fig.tight_layout()
    plt.show()

    if show_field:
        _display_residual_field(pixels, out, img, src_w, src_h, downscale, field_cells, title)
    return out


def _display_residual_field(pixels, residuals, img, src_w, src_h, downscale, cells, title):
    """Smooth residual field: the x and y residual as a continuous colour map over the image.
    1. The image is cut into a grid (cells along the long side). Each cell gets the median residual of its
       GCPs; the median removes matching noise and single wrong matches.
    2. The cell medians are interpolated linearly to every display pixel.
    3. Display pixels farther than 3 cells from every GCP are left empty, because there is no data there.
    Blue and red are opposite directions; white is no error. The colour range is the same for x and y."""
    from scipy.interpolate import griddata
    from scipy.spatial import cKDTree

    h, w = img.shape
    cell = max(src_w, src_h) / cells
    key = (pixels // cell).astype(int)
    grid_c, grid_r = np.meshgrid(np.arange(w) * downscale + downscale / 2, np.arange(h) * downscale + downscale / 2)
    far = cKDTree(pixels).query(np.c_[grid_c.ravel(), grid_r.ravel()])[0].reshape(h, w) > 3 * cell

    # One full-width row per map (x and y of each model), so a long, thin frame is drawn as wide as possible
    row_h = max(2.5, 18 * h / w) + 0.8
    fig, axes = plt.subplots(2 * len(residuals), 1, figsize=(20, 2 * len(residuals) * row_h), squeeze=False)
    for i, (kind, res) in enumerate(residuals.items()):
        groups = {}
        for k, p, r in zip(map(tuple, key), pixels, res):
            groups.setdefault(k, []).append((p, r))
        groups = [np.array(v) for v in groups.values() if len(v) >= 3]
        if len(groups) < 4:
            print(f'{kind}: too few grid cells with GCPs for a residual field')
            continue
        at = np.array([np.median(g[:, 0], axis=0) for g in groups])
        med = np.array([np.median(g[:, 1], axis=0) for g in groups])
        lim = np.percentile(np.abs(med), 98)
        for j, (comp, name) in enumerate(((0, 'x (along the image)'), (1, 'y (across the image)'))):
            field = griddata(at, med[:, comp], (grid_c, grid_r), method='linear')
            field[far] = np.nan
            ax = axes[2 * i + j, 0]
            ax.imshow(img, cmap='gray')
            f = ax.imshow(field, cmap='RdBu_r', vmin=-lim, vmax=lim, alpha=0.75)
            fig.colorbar(f, ax=ax, fraction=0.02, pad=0.01, label='residual (image px)')
            ax.set_title(f'{title}{kind}: residual {name}, median of each {cell:.0f} px cell, interpolated')
            ax.axis('off')
    fig.tight_layout()
    plt.show()


def raster_footprint(raster_path, max_points=200):
    """Outline of the data in a raster (the pixels that are not nodata), as a convex polygon in the
    raster's CRS: a list of (x, y) points in order. Read from a scaled-down mask, so it is fast also for
    a full frame. For a tilted frame this is much smaller than the bounding box."""
    import cv2
    with rasterio.open(raster_path) as src:
        f = max(1, max(src.width, src.height) // 4000)
        mask = src.read_masks(1, out_shape=(src.height // f, src.width // f))
        tf = src.transform * rasterio.Affine.scale(src.width / mask.shape[1], src.height / mask.shape[0])
    rows, cols = np.nonzero(mask)
    if len(rows) == 0:
        raise ValueError(f'{raster_path} has no valid pixels')
    hull = cv2.convexHull(np.c_[cols, rows].astype(np.float32))[:, 0]
    # pixel corners: grow the hull by one scaled-down pixel so it encloses the data fully
    centre = hull.mean(0)
    hull = hull + np.sign(hull - centre)
    if len(hull) > max_points:
        hull = hull[np.linspace(0, len(hull) - 1, max_points).astype(int)]
    return [tuple(tf * (c, r)) for c, r in hull]
