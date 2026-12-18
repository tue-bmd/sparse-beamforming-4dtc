"""Off-screen 3D panels with PyVista, shared by Figs. 3 and 6 and the rotating GIFs.

Volumes are [Z, X, Y]; positions are in mm, with depth increasing downwards.
"""

import matplotlib
import numpy as np
import pyvista as pv
from scipy.ndimage import distance_transform_edt
from vtkmodules.vtkCommonDataModel import vtkPiecewiseFunction

matplotlib.use("Agg")

WINDOW = (1400, 1400)
AZIMUTH_DEG = 29
ELEVATION_DEG = 21.5
ZOOM = 0.85
TITLE_FONT = 36

# Opacity at evenly spaced intensities between -60 and 0 dB.
OPACITY = [0.0, 0.0, 0.002, 0.005, 0.012, 0.025, 0.050, 0.095, 0.17, 0.27, 0.40, 0.55, 0.70, 0.82]
OPACITY_SPECKLE = [0.0, 0.0, 0.0, 0.0, 0.0, 0.01, 0.04, 0.10, 0.18, 0.26, 0.34, 0.42, 0.50, 0.60]


class Panel:
    """One black 3D panel. Panels with the same geometry share the same camera."""

    def __init__(self, axes, window=WINDOW):
        z, x, y = axes
        self.origin = (x[0], y[0], z[0])
        self.spacing = (x[1] - x[0], y[1] - y[0], z[1] - z[0])
        self.bounds = (x[0], x[-1], y[0], y[-1], z[0], z[-1])
        self.plotter = pv.Plotter(off_screen=True, window_size=window)
        self.plotter.set_background("black")

    def _image_data(self, volume):
        nz, nx, ny = volume.shape
        grid = pv.ImageData(dimensions=(nx, ny, nz), spacing=self.spacing, origin=self.origin)
        grid.point_data["v"] = np.ascontiguousarray(volume.transpose(1, 2, 0)).ravel(order="F")
        return grid

    def add_volume(self, volume, opacity):
        """Volume rendering of intensities in [0, 1]."""
        self.plotter.add_volume(self._image_data(volume), scalars="v", cmap="gray", clim=(0, 1),
                                opacity=opacity, shade=False, show_scalar_bar=False)

    def add_points(self, volume, size=6):
        """Non-zero pixels as points, slightly jittered to avoid moire patterns."""
        iz, ix, iy = np.nonzero(volume > 0)
        points = (np.stack([ix, iy, iz], -1) * self.spacing).astype(np.float32)
        jitter = np.random.default_rng(0).uniform(-0.5, 0.5, points.shape)
        cloud = pv.PolyData(points + (jitter * self.spacing).astype(np.float32)
                            + np.asarray(self.origin, np.float32))
        cloud["v"] = volume[iz, ix, iy]
        self.plotter.add_points(cloud, scalars="v", cmap="gray", clim=(0, 1), point_size=size,
                                render_points_as_spheres=True, show_scalar_bar=False)

    def add_xz_planes(self, volume, limits, cmap="RdBu_r", opacity=0.15):
        """Every x-z plane, semi-transparent; NaN pixels are invisible."""
        grid = self._image_data(volume.astype(np.float32))
        nx, ny, nz = grid.dimensions
        for iy in range(ny):
            plane = grid.extract_subset((0, nx - 1, iy, iy, 0, nz - 1))
            self.plotter.add_mesh(plane, scalars="v", cmap=cmap, clim=limits, lighting=False,
                                  opacity=opacity, nan_opacity=0.0, show_scalar_bar=False)

    def add_velocity_volume(self, volume, limits, cmap="RdBu_r", opacity=0.4):
        """Like `add_xz_planes`, but as a volume, which can be viewed from every side.
        `opacity` applies per plane spacing; it is higher than that of the planes, so that
        the near side hides the velocities behind it."""
        region = np.isfinite(volume)
        # extend the colours beyond the region, so that interpolation does not darken its edge
        nearest = distance_transform_edt(~region, return_distances=False, return_indices=True)
        normalized = np.clip((volume[tuple(nearest)] - limits[0]) / (limits[1] - limits[0]), 0, 1)
        rgba = matplotlib.colormaps[cmap](normalized, bytes=True)
        rgba[..., 3] = np.where(region, 255, 0)
        nz, nx, ny = volume.shape
        grid = pv.ImageData(dimensions=(nx, ny, nz), spacing=self.spacing, origin=self.origin)
        grid.point_data["rgba"] = rgba.transpose(1, 2, 0, 3).reshape(-1, 4, order="F")
        actor = self.plotter.add_volume(grid, scalars="rgba", shade=False, show_scalar_bar=False)
        transfer = vtkPiecewiseFunction()
        transfer.AddPoint(0, 0.0)
        transfer.AddPoint(255, opacity)
        actor.prop.SetScalarOpacity(transfer)
        actor.prop.SetScalarOpacityUnitDistance(self.spacing[1])

    def _set_camera(self, azimuth_deg):
        b = self.bounds
        centre = np.array([(b[0] + b[1]) / 2, (b[2] + b[3]) / 2, (b[4] + b[5]) / 2])
        az, el = np.deg2rad(azimuth_deg), np.deg2rad(ELEVATION_DEG)
        direction = np.array([np.sin(az) * np.cos(el), np.cos(az) * np.cos(el), -np.sin(el)])
        self.plotter.camera_position = [tuple(centre + 10 * direction * (b[5] - b[4])), tuple(centre), (0, 0, -1)]
        self.plotter.reset_camera()

    def rotate(self, azimuths_deg, zoom=0.98):
        """RGB images of the panel and its outline, seen from each azimuth."""
        self.plotter.add_mesh(pv.Box(bounds=self.bounds).outline(), color="dimgray", line_width=1)
        images = []
        for azimuth in azimuths_deg:
            self.plotter.camera.view_angle = 30      # zoom() changes it
            self._set_camera(azimuth)
            self.plotter.camera.zoom(zoom)
            images.append(self.plotter.screenshot(return_img=True)[..., :3])
        self.plotter.close()
        return images

    def screenshot(self, tick_font=26, show_depth=True):
        """Add the axes, set the camera and return the RGB image."""
        p, b = self.plotter, self.bounds
        box = pv.Box(bounds=b)
        p.add_mesh(box, opacity=0.0)
        axes = p.show_bounds(mesh=box, xtitle="x (mm)", ytitle="y (mm)",
                             ztitle="Depth (mm)" if show_depth else " ", color="white",
                             font_size=TITLE_FONT, n_xlabels=4, n_ylabels=4, n_zlabels=4, fmt="%.0f",
                             location="outer", grid=False, ticks="outside", bold=False)
        for i in range(3):
            axes.GetTitleTextProperty(i).SetFontSize(TITLE_FONT)
            axes.GetLabelTextProperty(i).SetFontSize(tick_font)
        axes.SetTitleOffset([60, 60])
        axes.SetLabelOffset(15)
        if not show_depth:
            axes.SetZAxisLabelVisibility(False)
        self._set_camera(AZIMUTH_DEG)
        p.camera.zoom(ZOOM)
        image = p.screenshot(return_img=True, transparent_background=False)[..., :3]
        p.close()
        return image


def crop_together(images, pad=0):
    """Crop all images to the bounding box of their joint content."""
    boxes = []
    for image in images:
        rows, cols = np.nonzero(np.abs(image.astype(int) - image[0, 0].astype(int)).sum(-1) > 30)
        boxes.append((rows.min(), rows.max() + 1, cols.min(), cols.max() + 1))
    boxes = np.array(boxes)
    y0, x0 = max(boxes[:, 0].min() - pad, 0), max(boxes[:, 2].min() - pad, 0)
    y1, x1 = boxes[:, 1].max() + pad, boxes[:, 3].max() + pad
    return [image[y0:y1, x0:x1] for image in images]


def envelope_to_intensity(envelope, reference_max, dynamic_range=60, floor_db=-55):
    """Envelope to [0, 1] on a logarithmic scale; 0 below `floor_db`."""
    db = 20 * np.log10(np.maximum(envelope, 1e-12) / reference_max)
    intensity = np.clip((db + dynamic_range) / dynamic_range, 0, 1)
    return np.where(db < floor_db, 0, intensity).astype(np.float32)
