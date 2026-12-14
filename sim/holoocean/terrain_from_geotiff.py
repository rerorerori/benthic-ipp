"""Export one evaluation window of USGS bathymetry as a textured OBJ mesh for Unreal/HoloOcean.

Outputs (in <out_dir>/<window_id>/):
  terrain.obj / terrain.mtl : regular-grid triangle mesh, metres, Z up, origin at window SW corner
  substrate.png             : texture, one pixel per 5 m cell, coloured by reference substrate class
  backscatter.png           : alternative grey texture from backscatter
  preview.png               : hillshade + class overlay for a quick visual check
  meta.json                 : grid, CRS, origin, depth range, class colours

Usage: python -I terrain_from_geotiff.py <processed_root> <windows.csv> <window_id> <out_dir> [--zscale 1.0]
"""

import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
from matplotlib.colors import LightSource
from PIL import Image

CLASS_RGB = {0: (225, 205, 150), 1: (176, 140, 90), 2: (70, 70, 80)}  # smooth_low_bs, smooth_high_bs, rugose
NODATA_RGB = (0, 0, 0)


def read_window(path, r0, c0, h, w):
    with rasterio.open(path) as src:
        a = src.read(1, window=((r0, r0 + h), (c0, c0 + w))).astype(np.float64)
        nod = src.nodata
        res = src.res
        crs = str(src.crs)
        tr = src.window_transform(((r0, r0 + h), (c0, c0 + w)))
    if nod is not None:
        a[a == nod] = np.nan
    return a, res, crs, tr


def fill_nan(z):
    """Fill holes with the nearest valid value (rows then columns) so the mesh has no gaps."""
    z = z.copy()
    if np.isnan(z).all():
        raise ValueError("window has no valid depth")
    for axis in (1, 0):
        zz = np.moveaxis(z, axis, -1)
        for line in zz.reshape(-1, zz.shape[-1]):
            ok = ~np.isnan(line)
            if ok.any() and not ok.all():
                idx = np.arange(line.size)
                line[~ok] = np.interp(idx[~ok], idx[ok], line[ok])
    z[np.isnan(z)] = np.nanmean(z)
    return z


def write_obj(path, z, cell, zscale, tex_name):
    h, w = z.shape
    # vertex (i, j): x = j*cell (east), y = (h-1-i)*cell (north), z = depth (negative down)
    lines = [f"mtllib {os.path.basename(path)[:-4]}.mtl", "o terrain"]
    for i in range(h):
        y = (h - 1 - i) * cell
        for j in range(w):
            lines.append(f"v {j * cell:.3f} {y:.3f} {z[i, j] * zscale:.3f}")
    for i in range(h):
        for j in range(w):
            lines.append(f"vt {(j + 0.5) / w:.6f} {1 - (i + 0.5) / h:.6f}")
    lines.append("usemtl substrate")

    def vid(i, j):
        return i * w + j + 1

    for i in range(h - 1):
        for j in range(w - 1):
            a, b, c, d = vid(i, j), vid(i, j + 1), vid(i + 1, j), vid(i + 1, j + 1)
            # counter-clockwise seen from above (+Z)
            lines.append(f"f {c}/{c} {b}/{b} {a}/{a}")
            lines.append(f"f {c}/{c} {d}/{d} {b}/{b}")
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")
    with open(path[:-4] + ".mtl", "w") as f:
        f.write(f"newmtl substrate\nKd 1 1 1\nmap_Kd {tex_name}\n")


def main():
    proc, windows_csv, wid, out = sys.argv[1:5]
    zscale = float(sys.argv[sys.argv.index("--zscale") + 1]) if "--zscale" in sys.argv else 1.0
    win = pd.read_csv(windows_csv).set_index("window_id").loc[wid]
    blk, r0, c0, h, w = win.block, int(win.row0), int(win.col0), int(win.h), int(win.w)
    d = f"{proc}/{blk}"
    z, res, crs, tr = read_window(f"{d}/bathy.tif", r0, c0, h, w)
    lab, *_ = read_window(f"{d}/label.tif", r0, c0, h, w)
    bs, *_ = read_window(f"{d}/bs.tif", r0, c0, h, w)
    cell = float(res[0])
    holes = float(np.isnan(z).mean())
    zf = fill_nan(z)

    od = f"{out}/{wid}"
    os.makedirs(od, exist_ok=True)
    rgb = np.zeros((h, w, 3), np.uint8)
    rgb[:] = NODATA_RGB
    for k, c in CLASS_RGB.items():
        rgb[lab == k] = c
    Image.fromarray(rgb).save(f"{od}/substrate.png")
    b = np.where(np.isnan(bs), np.nanmin(bs), bs)
    b = (255 * (b - np.nanpercentile(b, 1)) / (np.nanpercentile(b, 99) - np.nanpercentile(b, 1) + 1e-9)).clip(0, 255)
    Image.fromarray(b.astype(np.uint8)).save(f"{od}/backscatter.png")
    write_obj(f"{od}/terrain.obj", zf, cell, zscale, "substrate.png")

    ls = LightSource(azdeg=315, altdeg=45)
    shade = ls.hillshade(zf, vert_exag=3, dx=cell, dy=cell)
    fig, ax = plt.subplots(1, 2, figsize=(10, 4.6))
    ax[0].imshow(shade, cmap="gray")
    ax[0].set_title(f"{wid}: hillshade (depth {np.nanmin(z):.0f} to {np.nanmax(z):.0f} m)")
    ax[1].imshow(shade, cmap="gray")
    ax[1].imshow(rgb, alpha=0.55)
    ax[1].set_title("reference: smooth low-bs (sand), smooth high-bs (tan), rugose (dark)")
    for a in ax:
        a.set_axis_off()
    fig.tight_layout()
    fig.savefig(f"{od}/preview.png", dpi=110)

    meta = dict(
        window_id=wid, block=blk, row0=r0, col0=c0, h=h, w=w, cell_m=cell, crs=crs,
        origin_sw_xy=[tr.c, tr.f + tr.e * h], depth_min=float(np.nanmin(z)), depth_max=float(np.nanmax(z)),
        hole_frac=holes, zscale=zscale, n_vertices=h * w, n_triangles=2 * (h - 1) * (w - 1),
        class_rgb=CLASS_RGB, axes="x east, y north, z up (depth negative), metres; Unreal uses cm and left-handed",
    )
    with open(f"{od}/meta.json", "w") as f:
        json.dump(meta, f, indent=1)
    print(json.dumps({k: meta[k] for k in ["window_id", "depth_min", "depth_max", "hole_frac", "n_triangles"]}))


if __name__ == "__main__":
    main()
