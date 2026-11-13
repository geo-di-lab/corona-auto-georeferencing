# Functions shared by Workflow.ipynb and TerrainAwareModel.ipynb.
import csv

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patheffects as patheffects
import pyproj
import rasterio
from rasterio.control import GroundControlPoint
from rasterio.enums import Resampling
from rasterio.warp import transform as warp_transform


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
    return [GroundControlPoint(int(r['corona_row']), int(r['corona_col']), x, y) for r, x, y in zip(rows, xs, ys)]
