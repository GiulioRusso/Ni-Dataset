#!/usr/bin/env python3
"""
Regenerate the before/after figures in docs/images/ops/.

Every figure is made by running the real nidataset function on a synthetic head
(no patient data) and plotting its real input and output files.

    python docs/make_images.py                 # all figures
    python docs/make_images.py mip windowing   # only these

Needs FSL (``bet`` on PATH) for skull_CTA; that figure is skipped without it.
"""

import io
import json
import logging
import os
import shlex
import shutil
import sys
import tempfile
import textwrap
import time
import traceback
import warnings
from multiprocessing import get_context

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)  # an older nidataset may be installed in site-packages
os.environ["TQDM_DISABLE"] = "1"

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import nibabel as nib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import SimpleITK as sitk  # noqa: E402
from matplotlib.patches import FancyArrowPatch, Rectangle  # noqa: E402
from PIL import Image  # noqa: E402

import nidataset as nid  # noqa: E402
from nidataset import cli as nii_cli  # noqa: E402
from nidataset.qc import cli as qc_cli  # noqa: E402

OUT = os.path.join(ROOT, "docs", "images", "ops")
INK, GREY = "#222222", "#555555"
RED, BLUE, GREEN, ORANGE = "#D55E00", "#0072B2", "#009E73", "#E69F00"
SPACING = (1.2, 1.2, 1.8)
SHAPE = (128, 160, 96)
AFFINE = np.diag([*SPACING, 1.0])
AFFINE[:3, 3] = [-(n - 1) * s / 2 for n, s in zip(SHAPE, SPACING)]
BRAIN = (0, 90)  # display window for the brain
# (label, centre mm, radius mm): right anterior, left posterior, small right posterior
LESIONS = [(1, (27, 24, 4), 12), (2, (-25, -28, 2), 9), (1, (24, -32, 2), 5)]

W = ""  # work directory, set in every process


def work(*parts):
    return os.path.join(W, *parts)


# --------------------------------------------------------------------- phantom


def _grid():
    ijk = np.indices(SHAPE, dtype=np.float32)
    return [ijk[a] * SPACING[a] + AFFINE[a, 3] for a in range(3)]


def _ell(g, centre, radii):
    return sum(((g[a] - centre[a]) / radii[a]) ** 2 for a in range(3)) <= 1


def _tube(g, p0, p1, r):
    p0, d = np.array(p0, np.float32), np.subtract(p1, p0).astype(np.float32)
    rel = [g[a] - p0[a] for a in range(3)]
    t = np.clip(sum(rel[a] * d[a] for a in range(3)) / float(d @ d), 0, 1)
    return sum((rel[a] - t * d[a]) ** 2 for a in range(3)) <= r * r


def save(path, data, affine=AFFINE):
    img = nib.Nifti1Image(data, affine)
    img.set_sform(affine, 1)
    img.set_qform(affine, 1)
    nib.save(img, path)
    return path


def make_phantom():
    rng = np.random.default_rng(0)
    g = x, y, z = _grid()
    hu = np.full(SHAPE, -1000.0, np.float32)
    # neck, nose and scalp (fat, so they stay outside a brain threshold)
    hu[((x / 36) ** 2 + ((y + 8) / 40) ** 2 <= 1) & (z < -40)] = -20
    hu[_ell(g, (0, 78, -8), (11, 16, 24))] = -20
    hu[_ell(g, (0, 0, 0), (66, 81, 77))] = -20
    hu[_ell(g, (0, 0, 0), (61, 76, 72))] = 900  # skull
    hu[_ell(g, (0, 0, 0), (55, 70, 66))] = 8  # CSF
    brain = _ell(g, (0, 0, 0), (52, 67, 63))
    folds = np.sin(x / 5.5) * np.sin(y / 6.0) * np.sin(z / 6.5)
    hu[brain] = 42
    hu[_ell(g, (0, 0, 0), (40, 54, 50)) & brain | (brain & (folds > 0.45))] = 28  # white matter
    hu[brain & (np.abs(x) < 1.3) & (z > 14)] = 8  # falx gap
    for side in (-1, 1):  # ventricles
        hu[_ell(g, (side * 9, 8, 6), (6, 20, 9))] = 8
        hu[_ell(g, (side * 14, -16, 2), (6, 12, 8))] = 8
    lesions = np.zeros(SHAPE, np.uint8)
    for label, centre, r in LESIONS:
        blob = _ell(g, centre, (r, r, r))
        hu[blob], lesions[blob] = 72, label
    # CTA vessels: circle of Willis, ACA, MCA and PCA branches
    ring = [(0, 20, -14), (13, 10, -14), (12, -6, -14), (0, -13, -14), (-12, -6, -14), (-13, 10, -14)]
    segments = [(ring[i], ring[(i + 1) % 6], 2.4) for i in range(6)]
    segments += [((0, 20, -14), (3, 45, -4), 2.2), ((3, 45, -4), (3, 56, 14), 1.8)]
    for s in (-1, 1):
        segments += [
            ((s * 13, 10, -14), (s * 30, 14, -12), 2.4),
            ((s * 30, 14, -12), (s * 43, 28, -2), 1.9),
            ((s * 30, 14, -12), (s * 46, -4, 0), 1.9),
            ((s * 46, -4, 0), (s * 44, -26, 10), 1.6),
            ((s * 12, -6, -14), (s * 20, -36, -8), 1.8),
            ((s * 9, -8, -14), (s * 7, -8, -52), 2.4),
        ]
    for p0, p1, r in segments:
        hu[_tube(g, p0, p1, r)] = 300
    hu[_ell(g, (68, 22, 0), (6, 6, 6))] = 1500  # fiducial marker on the RIGHT
    hu += rng.normal(0, 2.0, SHAPE).astype(np.float32) * (hu > -900)
    save(work("scan.nii.gz"), np.round(hu).astype(np.int16))
    save(work("brain_mask.nii.gz"), brain.astype(np.uint8))
    save(work("labels.nii.gz"), lesions)
    save(work("lesions_mask.nii.gz"), (lesions > 0).astype(np.uint8))


# ------------------------------------------------------------------ plotting


class Vol:
    def __init__(self, path):
        self.path = path
        self.img = nib.load(path)
        self.data = np.asanyarray(self.img.dataobj)
        self.affine = self.img.affine
        self.shape = self.data.shape
        self.zooms = tuple(float(v) for v in self.img.header.get_zooms()[:3])
        self.code = "".join(nib.aff2axcodes(self.affine))
        self.dtype = self.img.get_data_dtype().name

    def at(self, axis, mm):
        """Index of the slice at world coordinate *mm* (axis-aligned volumes)."""
        world = next(a for a in range(3) if abs(self.affine[a, axis]) > 1e-6)
        i = round((mm - self.affine[world, 3]) / self.affine[world, axis])
        return int(np.clip(i, 0, self.shape[axis] - 1))

    def facts(self, extra=""):
        first = f"{'×'.join(map(str, self.shape))} · {'×'.join(f'{z:.3g}' for z in self.zooms)} mm · {self.dtype}"
        return f"{first}\n{extra}" if extra else first

    def range(self):
        return f"values {self.data.min() + 0:.4g} to {self.data.max() + 0:.4g}"  # + 0: no "-0"


OPPOSITE = dict(zip("LRPAIS", "RLAPSI"))


def plane(vol, axis, index):
    """The slice as stored: first remaining array axis to the right, second upwards."""
    h, v = [a for a in range(3) if a != axis]
    return np.take(vol.data, index, axis=axis).T, vol.zooms[h], vol.zooms[v], vol.code[h], vol.code[v]


def show(ax, vol, axis=2, index=None, window=BRAIN, canvas=None, letters=True, cmap="gray"):
    index = vol.at(axis, 0) if index is None else index
    sl, sh, sv, ch, cv = plane(vol, axis, index)
    w, h = sl.shape[1] * sh, sl.shape[0] * sv
    ax.imshow(
        sl,
        cmap=cmap,
        vmin=window[0],
        vmax=window[1],
        origin="lower",
        extent=(-w / 2, w / 2, -h / 2, h / 2),
        interpolation="nearest",
    )
    cw, chh = canvas or (w, h)
    ax.set_xlim(-cw / 2, cw / 2)
    ax.set_ylim(-chh / 2, chh / 2)
    if letters:
        style = dict(color="white", fontsize=15, fontweight="bold", ha="center", va="center", zorder=9)
        box = dict(facecolor="#000000", alpha=0.65, edgecolor="none", pad=1.5)
        for px, py, t in [
            (w / 2 - 0.05 * w, 0, ch),
            (-w / 2 + 0.05 * w, 0, OPPOSITE[ch]),
            (0, h / 2 - 0.05 * h, cv),
            (0, -h / 2 + 0.05 * h, OPPOSITE[cv]),
        ]:
            ax.text(px, py, t, bbox=box, **style)
    return (-w / 2, sh, -h / 2, sv)  # x0, dx, y0, dy of the drawn slice


def overlay(ax, mask2d, geom, color, alpha=0.45, width=1.8, style="-"):
    """Semi-transparent mask with outline on a slice drawn by show()/imshow()."""
    if not mask2d.any():
        return
    x0, dx, y0, dy = geom
    h, w = mask2d.shape
    rgba = np.zeros((h, w, 4))
    rgba[mask2d > 0] = (*matplotlib.colors.to_rgb(color), alpha)
    ax.imshow(rgba, origin="lower", extent=(x0, x0 + w * dx, y0, y0 + h * dy), interpolation="nearest", zorder=2)
    ax.contour(
        x0 + (np.arange(w) + 0.5) * dx,
        y0 + (np.arange(h) + 0.5) * dy,
        (mask2d > 0).astype(float),
        levels=[0.5],
        colors=[color],
        linewidths=width,
        linestyles=style,
        zorder=3,
    )


def stored(ax, array, window=None, canvas=None):
    """A 2D image file exactly as a viewer shows it (row 0 on top)."""
    kw = dict(cmap="gray", vmin=window[0], vmax=window[1]) if window else {}
    ax.imshow(array, interpolation="nearest", **kw)
    if canvas:
        ax.set_xlim(*canvas[0])
        ax.set_ylim(*canvas[1])


def fit(fig, text, max_w, max_h=None):
    renderer = fig.canvas.get_renderer()
    while text.get_fontsize() > 7:
        box = text.get_window_extent(renderer)
        if box.width <= max_w and (max_h is None or box.height <= max_h):
            break
        text.set_fontsize(text.get_fontsize() - 0.5)


def check_command(command):
    """Fail if a displayed ``nii`` / ``niqc`` line is not accepted by the real parser."""
    for line in command.replace("\\\n", " ").split("\n"):
        words = shlex.split(line, comments=True)
        if words[:1] in (["nii"], ["niqc"]):
            parser = nii_cli._build_parser() if words[0] == "nii" else qc_cli._build_parser()
            try:
                parser.parse_args(words[1:])
            except SystemExit:
                raise ValueError(f"invalid command in figure header: {line}") from None


class Figure:
    """Command line on top, 2-4 titled panels in a row with facts underneath."""

    def __init__(self, command, n, height=4.6, arrows=None, widths=None):
        check_command(command)
        top = 0.45 * (command.count("\n") + 1) + 0.25
        title_h, facts_h = 0.55, 0.85
        total = top + title_h + height + facts_h
        self.fig = plt.figure(figsize=(16, total), dpi=100, facecolor="white")
        widths = widths or [1] * n
        margin, gap = 0.015, 0.04
        unit = (1 - 2 * margin - gap * (n - 1)) / sum(widths)
        cmd = self.fig.text(
            0.5,
            1 - 0.14 / total,
            command,
            family="monospace",
            fontsize=20,
            color=INK,
            ha="center",
            va="top",
            linespacing=1.5,
            multialignment="left",
            bbox=dict(facecolor="#f1f1f1", edgecolor="#d0d0d0", boxstyle="round,pad=0.35"),
        )
        fit(self.fig, cmd, 1540)
        self.axes, self.cols = [], []
        x = margin
        for i in range(n):
            w = unit * widths[i]
            ax = self.fig.add_axes([x, facts_h / total, w, height / total])
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_facecolor("#e9e9e9")
            for s in ax.spines.values():
                s.set_visible(False)
            self.axes.append(ax)
            self.cols.append((x, w))
            x += w + gap
        for i in range(n - 1) if arrows is None else arrows:
            a = self.cols[i][0] + self.cols[i][1]
            y = (facts_h + height / 2) / total
            self.fig.add_artist(
                FancyArrowPatch(
                    (a + 0.006, y),
                    (a + gap - 0.006, y),
                    transform=self.fig.transFigure,
                    arrowstyle="simple",
                    mutation_scale=28,
                    color="#777777",
                )
            )
        self.title_y = (facts_h + height + 0.12) / total
        self.facts_y = (facts_h - 0.1) / total
        self.total = total

    def label(self, i, title, facts=""):
        x, w = self.cols[i]
        room = (w + 0.02) * 1600
        t = self.fig.text(
            x + w / 2, self.title_y, title, ha="center", va="bottom", fontsize=18, color=INK, fontweight="bold"
        )
        fit(self.fig, t, room)
        if facts:
            f = self.fig.text(
                x + w / 2, self.facts_y, facts, ha="center", va="top", fontsize=15, color=GREY, linespacing=1.4
            )
            fit(self.fig, f, room)

    def text(self, i, body, size=16, colors=None):
        """Monospace block (file list, JSON, CSV) filling panel *i*."""
        ax = self.axes[i]
        ax.set_facecolor("#f6f6f6")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        lines = body.split("\n")
        box = ax.get_window_extent()
        px = min(
            size * 100 / 72, box.height * 0.92 / (len(lines) * 1.35), box.width * 0.9 / (max(map(len, lines)) * 0.61)
        )
        step = px * 1.35 / box.height
        for row, line in enumerate(lines):
            color = INK
            for key, value in (colors or {}).items():
                if key in line:
                    color = value
            ax.text(
                0.05,
                0.96 - row * step,
                line,
                family="monospace",
                fontsize=px * 72 / 100,
                color=color,
                va="top",
            )

    def save(self, name):
        buf = io.BytesIO()
        self.fig.savefig(buf, format="png", dpi=100, facecolor="white")
        plt.close(self.fig)
        img = Image.open(buf).convert("RGB")
        path = os.path.join(OUT, f"{name}.png")
        for colors in (256, 128, 64, 32):
            img.quantize(colors, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE).save(path, optimize=True)
            if os.path.getsize(path) <= 250_000:
                break


FIGURES = {}


def figure(func):
    FIGURES[func.__name__] = func
    return func


def scan():
    return Vol(work("scan.nii.gz"))


def mm(vol):
    """Physical width/height of the axial plane, for a shared canvas."""
    return vol.shape[0] * vol.zooms[0], vol.shape[1] * vol.zooms[1]


# ------------------------------------------------------------------- spatial


def _voxel_op(name, command, output):
    a, b = scan(), Vol(output)
    side = max(mm(a))
    f = Figure(command, 2, height=5.6)
    for i, (title, v) in enumerate([("Input", a), ("Output", b)]):
        show(f.axes[i], v, index=v.at(2, 0), canvas=(side, side))
        f.label(i, f"{title} · {v.code}", v.facts("array slice [:, :, middle], shown as stored"))
    f.save(name)


@figure
def rotate_volume():
    out = nid.rotate_volume(work("scan.nii.gz"), work("out"), k=1, axes=(0, 1))
    _voxel_op("rotate_volume", "nii rotate scan.nii.gz out/ --k 1 --axes 0 1", out)


@figure
def flip_volume():
    out = nid.flip_volume(work("scan.nii.gz"), work("out"), axis=0)
    _voxel_op("flip_volume", "nii flip scan.nii.gz out/ --axis 0", out)


def _crop(name, command, out, box, extra):
    """Draw the kept box on the input; show the output at the same physical scale."""
    a, b = scan(), Vol(out)
    f = Figure(command, 2, height=5.6)
    k = a.at(2, 0)
    x0, dx, y0, dy = show(f.axes[0], a, index=k, canvas=mm(a))
    f.axes[0].add_patch(
        Rectangle(
            (x0 + box[0] * dx, y0 + box[2] * dy),
            (box[1] - box[0]) * dx,
            (box[3] - box[2]) * dy,
            fill=False,
            edgecolor=ORANGE,
            linewidth=3.5,
        )
    )
    show(f.axes[1], b, index=b.at(2, 0), canvas=mm(a))
    f.label(0, f"Input · {a.code}", a.facts("orange: the box that is kept"))
    f.label(1, "Output (same scale)", b.facts(extra))
    f.save(name)


@figure
def crop_volume():
    box = (48, 118, 58, 138, 20, 76)
    out = nid.crop_volume(work("scan.nii.gz"), work("out"), bbox=box)
    command = "nii crop scan.nii.gz out/ --bbox " + " ".join(map(str, box))
    _crop("crop_volume", command, out, box, f"voxels x {box[0]}:{box[1]}, y {box[2]}:{box[3]}, z {box[4]}:{box[5]}")


@figure
def crop_to_content():
    out = nid.crop_to_content(work("scan.nii.gz"), work("out"), threshold=-500, margin=2)
    a, b = scan(), Vol(out)
    start = np.round(np.linalg.solve(a.affine[:3, :3], b.affine[:3, 3] - a.affine[:3, 3])).astype(int)
    box = [int(v) for axis in range(3) for v in (start[axis], start[axis] + b.shape[axis])]
    _crop(
        "crop_to_content",
        "nii crop-content scan.nii.gz out/ --threshold -500 --margin 2",
        out,
        box,
        "air above threshold -500 trimmed, margin 2",
    )


@figure
def reorient():
    a = scan()
    ornt = nib.orientations.ornt_transform(
        nib.orientations.io_orientation(a.affine), nib.orientations.axcodes2ornt(("P", "I", "L"))
    )
    nib.save(a.img.as_reoriented(ornt), work("scan_pil.nii.gz"))
    out = nid.reorient(work("scan_pil.nii.gz"), work("out"), orientation="RAS")
    p, b = Vol(work("scan_pil.nii.gz")), Vol(out)
    f = Figure("nii reorient scan.nii.gz out/ --orientation RAS", 2, height=5.6)
    for i, (title, v) in enumerate([("Input", p), ("Output", b)]):
        show(f.axes[i], v, index=v.shape[2] // 2, canvas=(232, 232))
        f.label(i, f"{title} · {v.code}", v.facts("same call data[:, :, middle] on both"))
    f.save("reorient")


# ---------------------------------------------------------------- transforms


@figure
def windowing():
    a = scan()
    brain = Vol(nid.windowing(a.path, work("out"), preset="brain"))
    bone = Vol(nid.windowing(a.path, work("out"), preset="bone"))
    f = Figure("nii window scan.nii.gz out/ --preset brain", 3, arrows=[0])
    k = a.at(2, 2)
    show(f.axes[0], a, index=k, window=(a.data.min(), a.data.max()))
    show(f.axes[1], brain, index=k, window=(0, 1))
    show(f.axes[2], bone, index=k, window=(0, 1))
    f.label(0, "Input · full HU range", a.facts(a.range()))
    for i, (preset, v) in enumerate([("brain", brain), ("bone", bone)], 1):
        c, w = nid.CT_WINDOW_PRESETS[preset]
        f.label(i, f"--preset {preset}", f"HU {c - w / 2:g} to {c + w / 2:g} → 0 to 1\n{v.dtype}")
    f.save("windowing")


def axis_below(ax, label, left=0.0):
    """Make room under (and left of) a histogram panel for readable tick labels."""
    box = ax.get_position()
    drop = 0.85 / ax.figure.get_figheight()  # inches
    ax.set_position([box.x0 + left, box.y0 + drop, box.width - left, box.height - drop])
    ax.tick_params(labelsize=15, colors=INK)
    ax.set_xlabel(label, fontsize=15, color=GREY)
    for side in ("bottom", "left") if left else ("bottom",):
        ax.spines[side].set_visible(True)


@figure
def intensity_normalization():
    a = scan()
    z = Vol(nid.intensity_normalization(a.path, work("z"), method="zscore"))
    p = Vol(nid.intensity_normalization(a.path, work("p"), method="percentile", percentile_range=(1, 99)))
    f = Figure("nii normalize scan.nii.gz out/ --method zscore", 3, arrows=[0], height=4.4)
    for i, (title, v, color, ticks, unit, note) in enumerate(
        [
            ("Input", a, "#777777", [-1000, 0, 1000], "HU", "raw CT values"),
            ("--method zscore", z, BLUE, [0, 1, 2, 3], "standard deviations from the mean", "mean 0, std 1"),
            ("--method percentile", p, GREEN, [0, 0.5, 1], "fraction of the 1–99 percentile range", "clipped"),
        ]
    ):
        ax = f.axes[i]
        ax.set_facecolor("white")
        ax.hist(v.data.ravel(), bins=80, color=color, log=True)
        ax.set_xticks(ticks, [f"{t:g}" for t in ticks])
        axis_below(ax, unit, left=0.028)
        ax.set_ylim(0.5, v.data.size * 3)
        ax.set_yticks([1, 100, 10_000, 1_000_000], ["1", "100", "10k", "1M"])
        ax.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
        f.label(i, title, f"{v.range()}\n{note} · voxel count per value (log)")
    f.save("intensity_normalization")


@figure
def rescale_intensity():
    a = scan()
    b = Vol(nid.rescale_intensity(a.path, work("out"), out_min=0, out_max=255, in_min=0, in_max=80))
    f = Figure("nii rescale scan.nii.gz out/ --in-min 0 --in-max 80 --out-min 0 --out-max 255", 2, height=5.4)
    for i, (title, v) in enumerate([("Input", a), ("Output", b)]):
        show(f.axes[i], v, window=(0, 255))
        f.label(i, title, v.facts(v.range() + " · both drawn with grey 0–255"))
    f.save("rescale_intensity")


def _world(ax, v, z, window=BRAIN, lim=(-100, 100, -105, 110)):
    """Axial slice placed at its world position (RAS, axis-aligned grids)."""
    k = v.at(2, z)
    o, s, n = v.affine[:3, 3], v.zooms, v.shape
    extent = (o[0] - s[0] / 2, o[0] + (n[0] - 0.5) * s[0], o[1] - s[1] / 2, o[1] + (n[1] - 0.5) * s[1])
    ax.imshow(
        v.data[:, :, k].T,
        cmap="gray",
        vmin=window[0],
        vmax=window[1],
        origin="lower",
        extent=extent,
        interpolation="nearest",
    )
    ax.set_xlim(lim[0], lim[1])
    ax.set_ylim(lim[2], lim[3])
    return extent


@figure
def resample_to_reference():
    a = scan()
    aff = np.diag([2.5, 2.5, 3.0, 1.0])
    aff[:3, 3] = [-25, -35, -45]
    save(work("reference.nii.gz"), np.zeros((40, 44, 30), np.int16), aff)
    ref = Vol(work("reference.nii.gz"))
    b = Vol(nid.resample_to_reference(a.path, ref.path, work("out")))
    f = Figure("nii resample-to scan.nii.gz out/ --reference reference.nii.gz", 3, arrows=[1])
    e = _world(f.axes[0], a, 0)
    box = dict(fill=False, edgecolor=ORANGE, linewidth=3)
    s, o, n = ref.zooms, ref.affine[:3, 3], ref.shape
    xy, wh = (o[0] - s[0] / 2, o[1] - s[1] / 2), (n[0] * s[0], n[1] * s[1])
    f.axes[0].add_patch(Rectangle(xy, *wh, **box))
    ax = f.axes[1]
    _world(ax, ref, 0)
    for i in range(0, n[0] + 1, 4):
        ax.plot([xy[0] + i * s[0]] * 2, [xy[1], xy[1] + wh[1]], color=ORANGE, lw=0.8)
    for j in range(0, n[1] + 1, 4):
        ax.plot([xy[0], xy[0] + wh[0]], [xy[1] + j * s[1]] * 2, color=ORANGE, lw=0.8)
    ax.add_patch(Rectangle(xy, *wh, **box))
    _world(f.axes[2], b, 0)
    f.axes[2].add_patch(Rectangle(xy, *wh, **box))
    del e
    f.label(0, "Moving", a.facts("orange: reference field of view"))
    f.label(1, "Reference grid", ref.facts("only its grid is used (lines every 4 voxels)"))
    f.label(2, "Output", b.facts("moving image on the reference grid"))
    f.save("resample_to_reference")


@figure
def apply_transform():
    a = scan()
    t = sitk.Euler3DTransform()
    t.SetRotation(0, 0, np.radians(22))
    t.SetTranslation((10, -12, 0))
    sitk.WriteTransform(t, work("transform.tfm"))
    b = Vol(nid.apply_transform(a.path, work("transform.tfm"), a.path, work("out")))
    f = Figure(
        "nii apply-transform scan.nii.gz out/ \\\n    --transform transform.tfm --reference reference.nii.gz",
        3,
        arrows=[0],
    )
    k = a.at(2, 0)
    show(f.axes[0], a, index=k)
    g = show(f.axes[1], b, index=k)
    show(f.axes[2], b, index=k)
    overlay(f.axes[2], np.take(Vol(work("brain_mask.nii.gz")).data, k, 2).T, g, GREEN, alpha=0.0, width=3)
    f.label(0, "Input", a.facts())
    f.label(1, "Output", b.facts("transform.tfm: 22° about z + (10, −12, 0) mm"))
    f.label(2, "How far it moved", "green: brain outline of the input\nreference grid here is scan.nii.gz itself")
    f.save("apply_transform")


def _dicom():
    return nid.nifti_to_dicom(work("scan.nii.gz"), work("dicom_" + str(os.getpid())), series_description="CTA head")


def _file_list(folder):
    names = sorted(os.listdir(folder))
    return names, "\n".join([f"  {n}" for n in names[:7]] + ["  ..."] + [f"  {n}" for n in names[-3:]])


@figure
def dicom_to_nifti():
    folder = _dicom()
    series = nid.transforms.list_dicom_series(folder)[0]
    v = Vol(nid.dicom_to_nifti(folder, work("from_dicom")))
    names, listing = _file_list(folder)
    f = Figure("nii from-dicom dicom/scan/ out/", 2, height=5.2)
    f.text(0, f"dicom/scan/\n{listing}\n\nseries: {series['description']}\nslices: {series['n_slices']}")
    show(f.axes[1], v)
    f.label(0, f"Input · {len(names)} DICOM files", "one file per slice")
    f.label(1, f"Output · one volume · {v.code}", v.facts(v.range()))
    f.save("dicom_to_nifti")


@figure
def nifti_to_dicom():
    a = scan()
    folder = _dicom()
    names, listing = _file_list(folder)
    name = names[a.at(2, 0)]
    one = sitk.ReadImage(os.path.join(folder, name))
    arr = sitk.GetArrayFromImage(one)[0]
    f = Figure("nii to-dicom scan.nii.gz out/", 3, height=5.0)
    show(f.axes[0], a)
    f.text(1, f"out/scan/\n{listing}")
    stored(f.axes[2], arr, BRAIN)
    f.label(0, f"Input · {a.code}", a.facts())
    f.label(1, f"Output · {len(names)} files", "one .dcm per slice")
    f.label(2, f"out/scan/{name}", f"{arr.shape[1]}×{arr.shape[0]} · {arr.dtype}\nas a DICOM viewer shows it")
    f.save("nifti_to_dicom")


@figure
def nifti_to_numpy():
    a = scan()
    npz = nid.nifti_to_numpy(a.path, work("np"), compressed=True)
    arr = np.load(npz)["data"]
    back = Vol(nid.numpy_to_nifti(npz, work("np_back"), reference_nifti=a.path))
    f = Figure(
        "nii to-numpy scan.nii.gz out/\nnii from-numpy out/scan.npz back/ --reference scan.nii.gz", 3, height=4.8
    )
    show(f.axes[0], a)
    i, j, k = 90, 96, 48
    rows = "\n".join(" ".join(f"{v:4.0f}" for v in row) for row in arr[i : i + 6, j : j + 5, k])
    f.text(
        1,
        f"data = np.load(\n  'scan.npz')['data']\n\ndata.shape\n{arr.shape}\ndata.dtype\n{arr.dtype}\n\n"
        f"data[{i}:{i + 6}, {j}:{j + 5}, {k}]\n{rows}",
    )
    show(f.axes[2], back)
    f.label(0, "scan.nii.gz", a.facts())
    f.label(1, "scan.npz", "plain NumPy array, no geometry")
    f.label(2, "back/scan.nii.gz", back.facts("geometry copied from --reference"))
    f.save("nifti_to_numpy")


# ------------------------------------------------------------- preprocessing


@figure
def resampling():
    a = scan()
    b = Vol(nid.resampling(a.path, work("out"), desired_volume=(48, 60, 32)))
    f = Figure("nii resample scan.nii.gz out/ --size 48 60 32", 2, height=5.6)
    for i, (title, v) in enumerate([("Input", a), ("Output", b)]):
        show(f.axes[i], v, canvas=mm(a))
        f.label(i, title, v.facts("same field of view, " + ("as acquired" if i == 0 else "new voxel count")))
    f.save("resampling")


@figure
def resample_to_spacing():
    a = scan()
    b = Vol(nid.preprocessing.resample_to_spacing(a.path, work("out"), spacing=(3, 3, 3)))
    f = Figure("nii resample scan.nii.gz out/ --spacing 3 3 3", 2, height=5.6)
    for i, (title, v) in enumerate([("Input", a), ("Output", b)]):
        ax = f.axes[i]
        show(ax, v, axis=1, index=v.at(1, 24), letters=False)
        x0, x1, z0, z1 = 8, 50, -16, 22  # zoom (mm) around the lesion, coronal plane
        ax.set_xlim(x0, x1)
        ax.set_ylim(z0, z1)
        w, h = v.shape[0] * v.zooms[0], v.shape[2] * v.zooms[2]
        for e in np.arange(-w / 2, w / 2 + 0.1, v.zooms[0]):
            ax.axvline(e, color=ORANGE, lw=0.6)
        for e in np.arange(-h / 2, h / 2 + 0.1, v.zooms[2]):
            ax.axhline(e, color=ORANGE, lw=0.6)
        f.label(i, title, v.facts("coronal zoom, one orange cell = one voxel"))
    f.save("resample_to_spacing")


@figure
def mip():
    a = scan()
    one = Vol(nid.mip(a.path, work("m1"), window_size=1, view="axial"))
    ten = Vol(nid.mip(a.path, work("m10"), window_size=10, view="axial"))
    f = Figure("nii mip scan.nii.gz out/ --window 10 --view axial", 3, arrows=[0])
    k = a.at(2, -12)
    for i, (title, v, extra) in enumerate(
        [
            ("Input slice", a, "vessels appear as dots and pieces"),
            ("--window 1", one, "max of 3 slices (±1)"),
            ("--window 10", ten, "max of 21 slices (±10): vessel tree"),
        ]
    ):
        show(f.axes[i], v, index=k, window=(0, 320))
        f.label(i, title, f"slice {k} of {v.shape[2]}\n{extra}")
    f.save("mip")


@figure
def skull_CTA():
    if not (shutil.which("bet") and shutil.which("fslmaths")):
        raise RuntimeError("SKIP: FSL (bet, fslmaths) not on PATH")
    a = scan()
    b = Vol(nid.skull_CTA(a.path, work("skull"), cleanup=True))
    mask = Vol(work("skull", "scan_skulled_mask.nii.gz"))
    truth = Vol(work("brain_mask.nii.gz")).data > 0
    pred = mask.data > 0
    dice = 2 * (truth & pred).sum() / (truth.sum() + pred.sum())
    if dice < 0.85:
        raise RuntimeError(f"SKIP: BET result on the phantom is poor (dice {dice:.2f})")
    f = Figure("nii skull-strip scan.nii.gz out/", 3)
    k = a.at(2, 2)
    show(f.axes[0], a, index=k, window=(0, 120))
    g = show(f.axes[1], a, index=k, window=(0, 120))
    overlay(f.axes[1], mask.data[:, :, k].T, g, GREEN)
    show(f.axes[2], b, index=k, window=(0, 120))
    f.label(0, "Input", a.facts("skull and scalp included"))
    f.label(1, "Brain mask (FSL BET)", "scan_skulled_mask.nii.gz\nDice with the true brain: " + f"{dice:.2f}")
    f.label(2, "Output", "scan_skulled_clipped.nii.gz\n" + b.range())
    f.save("skull_CTA")


def registration():
    """Move the phantom, register it back to the original (the template). Run once."""
    a = scan()
    t = sitk.Euler3DTransform()
    t.SetRotation(0, 0, np.radians(17))
    t.SetTranslation((9, -11, 3))
    for src, dst, interp, fill in [
        ("scan", "moving", sitk.sitkLinear, -1000),
        ("brain_mask", "moving_mask", sitk.sitkNearestNeighbor, 0),
        ("lesions_mask", "moving_lesions_mask", sitk.sitkNearestNeighbor, 0),
    ]:
        img = sitk.ReadImage(work(f"{src}.nii.gz"))
        sitk.WriteImage(sitk.Resample(img, img, t, interp, fill, img.GetPixelID()), work(f"{dst}.nii.gz"))
    registered = nid.register_CTA(
        work("moving.nii.gz"),
        work("moving_mask.nii.gz"),
        a.path,
        work("brain_mask.nii.gz"),
        work("reg"),
        number_iterations=150,
    )
    shutil.copy(registered, work("registered.nii.gz"))


def _transform():
    return work("reg", "moving_transformation.tfm")


@figure
def register_CTA():
    a, m, r = scan(), Vol(work("moving.nii.gz")), Vol(work("registered.nii.gz"))
    outline = Vol(work("brain_mask.nii.gz"))
    f = Figure(
        "nii register moving.nii.gz out/ --mask moving_mask.nii.gz \\\n    --template template.nii.gz --template-mask template_mask.nii.gz",
        4,
        height=4.0,
        arrows=[1],
    )
    k = a.at(2, 2)
    for i, v in enumerate([a, m, r]):
        g = show(f.axes[i], v, index=k)
        overlay(f.axes[i], outline.data[:, :, k].T, g, GREEN, alpha=0, width=2.5)
    tiles = (np.indices(a.shape[:2]) // 20).sum(0) % 2
    check = np.where(tiles, r.data[:, :, k], a.data[:, :, k])
    save(work("checker.nii.gz"), check[:, :, None].astype(np.float32))
    show(f.axes[3], Vol(work("checker.nii.gz")), index=0)
    f.label(0, "Template", "green: template brain outline")
    f.label(1, "Moving", "rotated and shifted head\n(17°, about 14 mm)")
    f.label(2, "Registered", "moving image in template space\n" + "×".join(map(str, r.shape)))
    f.label(3, "Checkerboard", "tiles alternate template and\nregistered: edges line up")
    f.save("register_CTA")


@figure
def register_mask():
    m, r = Vol(work("moving.nii.gz")), Vol(work("registered.nii.gz"))
    out = nid.register_mask(
        work("moving_mask.nii.gz"), _transform(), r.path, work("out", "moving_registered_mask.nii.gz")
    )
    k = r.at(2, 2)
    f = Figure(
        "nii register-mask moving_mask.nii.gz out/ \\\n    --transform moving_transformation.tfm --reference moving_registered.nii.gz",
        3,
        arrows=[1],
    )
    before = Vol(work("moving_mask.nii.gz")).data[:, :, k].T
    for i, (v, mask) in enumerate([(m, before), (r, before), (r, Vol(out).data[:, :, k].T)]):
        g = show(f.axes[i], v, index=k)
        overlay(f.axes[i], mask, g, GREEN, alpha=0.3)
    f.label(0, "Input: mask on moving image", "moving_mask.nii.gz")
    f.label(1, "Without the transform", "old mask on the registered image\ndoes not fit")
    f.label(2, "Output", "out/moving_registered_mask.nii.gz\nnearest neighbour, stays binary")
    f.save("register_mask")


@figure
def register_annotation():
    boxes = work("moving_bbox.nii.gz")
    shutil.copy(
        nid.extract_bounding_boxes(work("moving_lesions_mask.nii.gz"), work("moving_boxes"), volume_threshold=0),
        boxes,
    )
    m, r = Vol(work("moving.nii.gz")), Vol(work("registered.nii.gz"))
    out = Vol(nid.register_annotation(boxes, _transform(), r.path, work("out", "moving_registered_bbox.nii.gz")))
    src = Vol(boxes)
    k = r.at(2, 2)
    f = Figure(
        "nii register-annotation moving_bbox.nii.gz out/ \\\n    --transform moving_transformation.tfm --reference moving_registered.nii.gz",
        2,
        height=5.6,
    )
    from scipy.ndimage import label

    for i, (v, ann, title) in enumerate([(m, src, "Input"), (r, out, "Output")]):
        g = show(f.axes[i], v, index=k)
        overlay(f.axes[i], ann.data[:, :, k].T, g, ORANGE, alpha=0.2, width=3)
        n = label(ann.data > 0)[1]
        where = "on the moving image" if i == 0 else "on the registered image, boxes rebuilt"
        f.label(i, title, f"{n} separate lesion boxes\n{where}")
    f.save("register_annotation")


# -------------------------------------------------------------------- volume


@figure
def apply_mask():
    a, m = scan(), Vol(work("brain_mask.nii.gz"))
    b = Vol(nid.apply_mask(a.path, m.path, work("out"), outside_value=-1000))
    f = Figure("nii apply-mask scan.nii.gz out/ --mask brain_mask.nii.gz --outside -1000", 3)
    k = a.at(2, 2)
    show(f.axes[0], a, index=k)
    g = show(f.axes[1], a, index=k)
    overlay(f.axes[1], m.data[:, :, k].T, g, GREEN)
    show(f.axes[2], b, index=k)
    f.label(0, "Input", a.facts())
    f.label(1, "Mask", "brain_mask.nii.gz\nvoxels > 0 are kept")
    f.label(2, "Output", b.facts("outside the mask = -1000"))
    f.save("apply_mask")


@figure
def remap_labels():
    a, lab = scan(), Vol(work("labels.nii.gz"))
    merged = Vol(nid.remap_labels(lab.path, work("m"), mapping={2: 1}))
    binary = Vol(nid.remap_labels(lab.path, work("b"), binarize=True))
    f = Figure("nii remap-labels labels.nii.gz out/ --map 2=1", 3, arrows=[0])
    k = a.at(2, 2)
    for i, (title, v, colors, note) in enumerate(
        [
            ("Input", lab, {1: RED, 2: BLUE}, "orange = 1, blue = 2"),
            ("--map 2=1", merged, {1: RED}, "label 2 became 1"),
            ("--binarize", binary, {1: GREEN}, "every label > 0 became 1"),
        ]
    ):
        g = show(f.axes[i], a, index=k, window=(-20, 120))
        for value, color in colors.items():
            overlay(f.axes[i], v.data[:, :, k].T == value, g, color, alpha=0.65)
        f.label(i, title, f"labels present: {[int(x) for x in np.unique(v.data) if x]}\n{note}")
    f.save("remap_labels")


@figure
def generate_brain_mask():
    a = scan()
    m = Vol(nid.generate_brain_mask(a.path, work("out"), threshold=(15, 100)))
    f = Figure("nii brain-mask scan.nii.gz out/ --threshold 15 100", 3)
    k = a.at(2, 2)
    show(f.axes[0], a, index=k)
    sel = ((a.data >= 15) & (a.data <= 100))[:, :, k].T
    g = show(f.axes[1], a, index=k)
    overlay(f.axes[1], sel, g, ORANGE, alpha=0.7, width=0.6)
    g = show(f.axes[2], a, index=k)
    overlay(f.axes[2], m.data[:, :, k].T, g, GREEN)
    f.label(0, "Input", a.facts())
    f.label(1, "1. Threshold 15–100 HU", "holes: ventricles, falx, vessels")
    f.label(
        2, "Output: scan_mask.nii.gz", "holes filled, closed, largest part\n" + f"values {np.unique(m.data).tolist()}"
    )
    f.save("generate_brain_mask")


@figure
def crop_and_pad():
    stripped = nid.apply_mask(work("scan.nii.gz"), work("brain_mask.nii.gz"), work("cp"), outside_value=0)
    a = Vol(stripped)
    target = (128, 128, 80)
    b = Vol(nid.crop_and_pad(stripped, work("out"), target_shape=target))
    f = Figure("nii crop-pad scan_masked.nii.gz out/ --size 128 128 80", 2, height=5.6)
    side = max(mm(a))
    for i, (title, v) in enumerate([("Input (skull-stripped)", a), ("Output", b)]):
        show(f.axes[i], v, index=v.shape[2] // 2, canvas=(side, side))
        note = "brain inside a large empty grid" if i == 0 else "cropped to values > 0, then padded with 0"
        f.label(i, title, v.facts(note))
    f.save("crop_and_pad")


@figure
def extract_bounding_boxes():
    m = Vol(work("lesions_mask.nii.gz"))
    out = Vol(nid.extract_bounding_boxes(m.path, work("out"), volume_threshold=1000))
    a = scan()
    k = a.at(2, 2)
    f = Figure("nii bbox lesions_mask.nii.gz out/ --min-volume 1000", 2, height=5.6)
    from scipy.ndimage import find_objects, label

    labelled, n = label(m.data > 0)
    g = show(f.axes[0], a, index=k)
    overlay(f.axes[0], m.data[:, :, k].T, g, RED, alpha=0.6)
    for c, box in enumerate(find_objects(labelled), 1):
        vol = (labelled == c).sum() * np.prod(m.zooms)
        x = g[0] + (box[0].start + box[0].stop) / 2 * g[1]
        y = g[2] + box[1].start * g[3] - 7
        f.axes[0].text(
            x, y, f"{vol:.0f} mm³", color="white", fontsize=14, ha="center", va="top",
            bbox=dict(facecolor="black", alpha=0.7, edgecolor="none", pad=2),
        )  # fmt: skip
    g = show(f.axes[1], a, index=k)
    overlay(f.axes[1], out.data[:, :, k].T, g, ORANGE, alpha=0.35, width=3)
    f.label(0, "Input mask", f"{n} separate components")
    f.label(1, "Output boxes", f"{label(out.data > 0)[1]} boxes (value 255): the one\nunder 1000 mm³ is dropped")
    f.save("extract_bounding_boxes")


@figure
def swap_nifti_views():
    a = scan()
    b = Vol(nid.swap_nifti_views(a.path, work("out"), "axial", "coronal"))
    f = Figure('nid.swap_nifti_views("scan.nii.gz", "out/", source_view="axial", target_view="coronal")', 2, height=5.6)
    for i, (title, v) in enumerate([("Input", a), ("Output", b)]):
        show(f.axes[i], v, index=v.shape[2] // 2, canvas=(232, 232))
        f.label(i, f"{title} · {v.code}", v.facts("array slice [:, :, middle]"))
    f.save("swap_nifti_views")


@figure
def generate_heatmap_volume():
    g = _grid()
    folder = work("cohort")
    os.makedirs(folder, exist_ok=True)
    rng = np.random.default_rng(3)
    for i in range(12):
        centre = np.array([27, 20, 2]) + rng.normal(0, (7, 9, 2))
        save(os.path.join(folder, f"p{i:02d}.nii.gz"), _ell(g, centre, (rng.uniform(9, 15),) * 3).astype(np.uint8))
    heat = Vol(nid.generate_heatmap_volume(folder, work("out"), use_mean=True))
    a = scan()
    k = a.at(2, 2)
    f = Figure('nid.generate_heatmap_volume("cohort_masks/", "out/", use_mean=True)', 3, arrows=[1])
    for i, name in enumerate(["p00", "p01"]):
        geom = show(f.axes[i], a, index=k)
        overlay(f.axes[i], Vol(os.path.join(folder, f"{name}.nii.gz")).data[:, :, k].T, geom, RED)
        f.label(i, f"Input mask {name}", "one binary mask per case\n(drawn on a head for reference)")
    geom = show(f.axes[2], a, index=k)
    hm = heat.data[:, :, k].T
    x0, dx, y0, dy = geom
    f.axes[2].imshow(
        np.ma.masked_where(hm <= 0, hm), cmap="inferno", vmin=0, vmax=1, alpha=0.85, origin="lower",
        extent=(x0, -x0, y0, -y0), interpolation="nearest",
    )  # fmt: skip
    f.label(
        2,
        "Output: heatmap of 12 masks",
        f"fraction of cases per voxel, max {heat.data.max():.2f}\ndark purple = rare, yellow = common",
    )
    f.save("generate_heatmap_volume")


# -------------------------------------------------------------------- slices


def _tif(path):
    return np.array(Image.open(path))


@figure
def extract_slices():
    a = scan()
    f = Figure("nii slices scan.nii.gz out/ --view axial      # or coronal, sagittal", 4, height=4.2, arrows=[0])
    show(f.axes[0], a)
    f.label(0, "Input volume", a.facts())
    for i, (view, axis, pos) in enumerate([("axial", 2, 2), ("coronal", 1, 20), ("sagittal", 0, 20)], 1):
        paths = nid.extract_slices(a.path, work("sl_" + view), view=view)
        k = a.at(axis, pos)
        arr = _tif(paths[k])
        stored(f.axes[i], arr, BRAIN)
        f.label(
            i,
            f"--view {view}",
            f"{os.path.basename(paths[k])} ({len(paths)} files)\n{arr.shape[1]}×{arr.shape[0]} px, as a viewer opens it",
        )
    f.save("extract_slices")


@figure
def extract_annotations():
    a = scan()
    paths = nid.extract_annotations(
        work("lesions_mask.nii.gz"), work("ann"), view="axial", saving_mode="slice", data_mode="radius"
    )
    k = a.at(2, 2)
    csv_path = next(p for p in paths if p.endswith(f"_{k:03d}.csv"))
    rows = pd.read_csv(csv_path)
    f = Figure("nii annotations lesions_mask.nii.gz out/ --view axial --format radius", 3, arrows=[0])
    m = Vol(work("lesions_mask.nii.gz"))
    stored(f.axes[0], m.data[:, :, k], (0, 1))
    stored(f.axes[1], a.data[:, :, k], BRAIN)
    for _, r in rows.iterrows():
        cx, cy, rx, ry = r.CENTER_X, r.CENTER_Y, r.RADIUS_X, r.RADIUS_Y
        ax = f.axes[1]
        ax.add_patch(Rectangle((cx - rx, cy - ry), 2 * rx, 2 * ry, fill=False, edgecolor=ORANGE, lw=2.5))
        ax.plot(cx, cy, "+", color=RED, ms=12, mew=2.5)
        ax.plot([cx, cx + rx], [cy, cy], color=RED, lw=2.5)
    body = open(csv_path).read().strip().replace("\r", "")
    f.text(2, f"{os.path.basename(csv_path)}\n\n{body}")
    f.label(0, "Input mask", f"slice {k}, one of {m.shape[2]}")
    f.label(1, "Rows drawn on the image slice", "box, centre + and radius line\nx = column, y = row")
    f.label(2, "Output: one CSV per slice", f"{len(paths)} CSV files written")
    f.save("extract_annotations")


# ---------------------------------------------------------------------- draw


def _slice_png(path, k):
    a = scan()
    arr = (np.clip((a.data[:, :, k] - BRAIN[0]) / (BRAIN[1] - BRAIN[0]), 0, 1) * 255).astype(np.uint8)
    Image.fromarray(arr).save(path)
    return path


@figure
def draw_2D_annotations():
    a = scan()
    k = a.at(2, 2)
    paths = nid.extract_annotations(
        work("lesions_mask.nii.gz"), work("ann2"), view="axial", saving_mode="slice", data_mode="box"
    )
    csv_path = next(p for p in paths if p.endswith(f"_{k:03d}.csv"))
    png = _slice_png(work(f"scan_axial_{k:03d}.png"), k)
    out = nid.draw_2D_annotations(csv_path, png, work("out"))
    f = Figure('nid.draw_2D_annotations("boxes_slice.csv", "slice.png", "out/")', 3)
    stored(f.axes[0], np.array(Image.open(png)), (0, 255))
    f.text(1, "CSV\n\n" + open(csv_path).read().strip().replace("\r", ""))
    stored(f.axes[2], np.array(Image.open(out).convert("RGB")))
    f.label(0, "Input image", os.path.basename(png))
    f.label(1, "Input annotations", "box, center or radius columns")
    f.label(2, "Output PNG", os.path.basename(out))
    f.save("draw_2D_annotations")


@figure
def draw_3D_boxes():
    a = scan()
    from scipy.ndimage import find_objects, label

    boxes = find_objects(label(Vol(work("lesions_mask.nii.gz")).data)[0])
    df = pd.DataFrame(
        [[b[0].start, b[1].start, b[2].start, b[0].stop - 1, b[1].stop - 1, b[2].stop - 1] for b in boxes],
        columns=["X_MIN", "Y_MIN", "Z_MIN", "X_MAX", "Y_MAX", "Z_MAX"],
    )
    out = Vol(nid.draw_3D_boxes(df, a.path, work("out")))
    f = Figure('nid.draw_3D_boxes(df, "scan.nii.gz", "out/")', 3, arrows=[0], widths=[1.15, 1, 1])
    table = "X_MIN Y_MIN Z_MIN X_MAX Y_MAX Z_MAX\n" + "\n".join(" ".join(f"{v:5d}" for v in r) for r in df.values)
    f.text(0, "df\n\n" + table)
    for i, (axis, pos, name) in enumerate([(2, 2, "axial"), (0, 25, "sagittal")], 1):
        k = a.at(axis, pos)
        g = show(f.axes[i], a, axis=axis, index=k)
        overlay(f.axes[i], np.take(out.data, k, axis).T, g, ORANGE, alpha=0.4, width=3)
        f.label(
            i,
            f"Output, {name} view",
            f"scan_boxes.nii.gz over the scan\n{'×'.join(map(str, out.shape))}, box voxels = 1",
        )
    f.label(0, "Input table (voxels)", "one row per 3D box")
    f.save("draw_3D_boxes")


@figure
def from_2D_to_3D_coords():
    a = scan()
    f = Figure("nid.from_2D_to_3D_coords(df, view)      # df columns: X, Y, SLICE_NUMBER", 3, arrows=[], height=5.0)
    point = np.array([a.at(0, 27), a.at(1, 24), a.at(2, 4)])  # the lesion centre
    for i, (view, axis) in enumerate([("axial", 2), ("coronal", 1), ("sagittal", 0)]):
        arr = np.take(a.data, point[axis], axis=axis)  # the slice image as extract_slices stores it
        rest = [d for d in range(3) if d != axis]
        x2, y2 = int(point[rest[1]]), int(point[rest[0]])
        res = nid.from_2D_to_3D_coords(pd.DataFrame([{"X": x2, "Y": y2, "SLICE_NUMBER": int(point[axis])}]), view)
        got = [int(v) for v in res.iloc[0][["X", "Y", "Z"]]]
        assert got == point.tolist(), (view, got, point)
        ax = f.axes[i]
        side = max(a.shape[:2])
        h, w = arr.shape
        stored(ax, arr, BRAIN, canvas=(((w - side) / 2 - 26, (w + side) / 2), ((h + side) / 2, (h - side) / 2 - 26)))
        ax.plot(x2, y2, "+", color=ORANGE, ms=18, mew=3)
        for dx, dy, text, tx, ty, ha, va in [
            (w * 0.6, 0, f"2D x → 3D {'XYZ'[rest[1]]}", w * 0.3, -18, "center", "center"),
            (0, h * 0.6, f"2D y → 3D {'XYZ'[rest[0]]}", -18, h * 0.3, "center", "center"),
        ]:
            ax.annotate(
                "", (-6 + dx, -6 + dy), (-6, -6), arrowprops=dict(arrowstyle="-|>", color=BLUE, lw=3, mutation_scale=22)
            )
            ax.text(tx, ty, text, color=BLUE, fontsize=15, fontweight="bold", ha=ha, va=va, rotation=90 if dy else 0)
        f.label(i, view, f"(X={x2}, Y={y2}, SLICE={point[axis]})\n→ 3D (X={got[0]}, Y={got[1]}, Z={got[2]})")
    f.save("from_2D_to_3D_coords")


# ------------------------------------------------------------- visualization


def _windowed():
    return nid.windowing(work("scan.nii.gz"), work("win_" + str(os.getpid())), preset="brain")


@figure
def overlay_mask_on_volume():
    vol = _windowed()
    paths = nid.overlay_mask_on_volume(vol, work("lesions_mask.nii.gz"), work("ov"), alpha=0.5)
    a = Vol(vol)
    k = a.at(2, 2)
    f = Figure("nii overlay scan_windowed_brain.nii.gz out/ --mask lesions_mask.nii.gz --alpha 0.5", 3)
    stored(f.axes[0], a.data[:, :, k], (0, 1))
    stored(f.axes[1], Vol(work("lesions_mask.nii.gz")).data[:, :, k], (0, 1))
    stored(f.axes[2], np.array(Image.open(paths[k])))
    f.label(0, "Input volume", "slice " + str(k))
    f.label(1, "Input mask", "lesions_mask.nii.gz")
    f.label(2, "Output PNG", f"{os.path.basename(paths[k])}\n{len(paths)} files, one per slice")
    f.save("overlay_mask_on_volume")


@figure
def create_slice_montage():
    vol = _windowed()
    out = nid.create_slice_montage(vol, work("montage"), view="axial", num_slices=16, cols=4)
    a, img = Vol(vol), np.array(Image.open(out))
    f = Figure(
        "nii preview scan_windowed_brain.nii.gz out/ --view axial --num-slices 16 --cols 4",
        2,
        height=8.0,
        widths=[1, 1.5],
    )
    show(f.axes[0], a, window=(0, 1))
    stored(f.axes[1], img, None if img.ndim == 3 else (0, 255))
    f.label(0, "Input volume (one slice)", a.facts())
    f.label(
        1,
        "Output PNG",
        f"{os.path.basename(out)} · {img.shape[1]}×{img.shape[0]} px\n16 slices spread over the volume, array orientation",
    )
    f.save("create_slice_montage")


# ------------------------------------------------------------------ analysis


@figure
def compare_volumes():
    g = _grid()
    a = scan()
    ma = _ell(g, (27, 24, 4), (13, 13, 13))
    mb = _ell(g, (33, 17, 4), (15, 11, 13))
    pa, pb = save(work("mask_a.nii.gz"), ma.astype(np.uint8)), save(work("mask_b.nii.gz"), mb.astype(np.uint8))
    res = nid.compare_volumes(pa, pb, metrics=["dice", "jaccard", "hausdorff_mm"])
    k = a.at(2, 2)
    f = Figure("nii compare mask_a.nii.gz mask_b.nii.gz --metrics dice jaccard hausdorff_mm", 3, arrows=[1])

    def draw(ax, layers):
        geom = show(ax, a, index=k, letters=False)
        for mask, color in layers:
            overlay(ax, mask[:, :, k].T, geom, color, alpha=0.6)
        ax.set_xlim(2, 62)
        ax.set_ylim(-5, 55)

    draw(f.axes[0], [(ma, RED)])
    draw(f.axes[1], [(mb, BLUE)])
    f.label(0, "mask_a", f"{ma.sum()} voxels")
    f.label(1, "mask_b", f"{mb.sum()} voxels")
    f.text(2, "result\n\n" + "\n".join(f"{key:<13}{value:.3f}" for key, value in res.items()), size=22)
    f.label(2, "Numbers returned", "hausdorff_mm: worst surface\ndistance in millimetres")
    f.save("compare_volumes")


@figure
def compute_volume_statistics():
    a, m = scan(), Vol(work("brain_mask.nii.gz"))
    st = nid.compute_volume_statistics(a.path, mask_path=m.path)
    f = Figure("nii stats scan.nii.gz --mask brain_mask.nii.gz", 3, widths=[1, 1.7, 0.9])
    k = a.at(2, 2)
    g = show(f.axes[0], a, index=k)
    overlay(f.axes[0], m.data[:, :, k].T, g, GREEN, alpha=0.35)
    ax = f.axes[1]
    ax.set_facecolor("white")
    ax.hist(a.data[m.data > 0], bins=np.arange(0, 100, 1.5), color=GREEN)
    top = ax.get_ylim()[1]
    ax.set_ylim(0, top * 1.3)
    for i, (key, name) in enumerate(
        [
            ("percentile_5", "p5"),
            ("percentile_25", "p25"),
            ("median", "median"),
            ("percentile_75", "p75"),
            ("percentile_95", "p95"),
        ]
    ):
        ax.axvline(st[key], color=INK, lw=1.8, ls="-" if key == "median" else "--")
        ax.text(st[key], top * (1.25 - 0.07 * (i % 3)), f" {name} {st[key]:.0f} ", fontsize=13, color=INK, va="top",
                ha="right" if i < 2 else "left", bbox=dict(facecolor="white", edgecolor="none", pad=0))  # fmt: skip
    ax.set_xticks([0, 20, 40, 60, 80])
    axis_below(ax, "HU")
    keys = ["mean", "std", "min", "max", "median", "percentile_5", "percentile_95", "total_voxels"]
    f.text(
        2,
        "\n".join(
            f"{key:<14}{st[key]:>8.6g}" if key == "total_voxels" else f"{key:<14}{st[key]:>8.1f}" for key in keys
        ),
    )
    f.label(0, "Input + mask", "only voxels in the mask count")
    f.label(1, "Intensities inside the mask (HU)", "lines: returned percentiles")
    f.label(2, "Returned dict", f"{len(st)} keys, some shown")
    f.save("compute_volume_statistics")


@figure
def split_dataset():
    folder = work("scans")
    os.makedirs(folder, exist_ok=True)
    scans = [2, 1, 3, 1, 2, 1, 1, 2, 1, 1]
    for p, n in enumerate(scans, 1):
        for s in range(1, n + 1):
            save(os.path.join(folder, f"p{p:02d}_scan{s}.nii.gz"), np.zeros((2, 2, 2), np.uint8))
    res = nid.split_dataset(folder, work("split"), ratios=(0.6, 0.2, 0.2), seed=42, patient_regex=r"(p\d+)")
    f = Figure(
        'nii split scans/ out/ --ratios 0.6 0.2 0.2 --seed 42 --patient-regex "(p\\d+)"', 4, arrows=[0], height=5.6
    )
    palette = [RED, BLUE, GREEN, "#AA4499", "#8a6d00", "#117a8b", "#777777", "#000000", "#b03060", "#4b0082"]
    colors = {f"p{p:02d}_": palette[p - 1] for p in range(1, 11)}
    names = sorted(os.listdir(folder))
    f.text(0, "\n".join(n.replace(".nii.gz", "") for n in names), colors=colors)
    f.label(0, f"Input: scans/ ({len(names)} files)", "10 patients, one colour each")
    for i, key in enumerate(["train", "val", "test"], 1):
        files = sorted(res[key])
        f.text(i, "\n".join(n.replace(".nii.gz", "") for n in files), colors=colors)
        f.label(i, f"{key} ({len(files)} files)", f"{len({n[:3] for n in files})} patients\nnever split across sets")
    f.save("split_dataset")


# ------------------------------------------------------------------- utility


@figure
def volume_info():
    a = scan()
    info = nid.utility.volume_info(a.path)
    body = "{\n" + ",\n".join(
        f'  "{k}": ' + json.dumps([round(x, 2) for x in v] if isinstance(v, list) and k != "shape" else v)
        for k, v in info.items()
    ) + "\n}"  # fmt: skip
    f = Figure("nii info scan.nii.gz", 2, height=5.2)
    show(f.axes[0], a)
    f.text(1, body, size=20)
    f.label(0, "Input file", "scan.nii.gz")
    f.label(1, "Output", "header and value facts, no file written")
    f.save("volume_info")


@figure
def dataset_images_info():
    folder = work("three")
    os.makedirs(folder, exist_ok=True)
    a = scan()
    shutil.copy(a.path, os.path.join(folder, "case01.nii.gz"))
    save(os.path.join(folder, "case02.nii.gz"), a.data[::2, ::2, ::2], a.affine @ np.diag([2, 2, 2, 1]))
    brain = Vol(work("brain_mask.nii.gz")).data > 0
    save(os.path.join(folder, "case03.nii.gz"), np.where(brain, a.data, 0).astype(np.int16))
    nid.utility.dataset_images_info(folder, work("info"))
    df = pd.read_csv(work("info", "dataset_images_info.csv"))
    f = Figure('nid.dataset_images_info("scans/", "out/")', 2, height=3.6, widths=[1, 2.6])
    f.text(0, "scans/\n  " + "\n  ".join(sorted(os.listdir(folder))), size=20)
    cols = list(df.columns[[0, 1, 4, 5, 7]])
    heads = ["FILENAME", "SHAPE", "MIN", "MAX", "BRAIN mm³"]
    rows = [
        [r[cols[0]], r[cols[1]], f"{r[cols[2]]:.0f}", f"{r[cols[3]]:.0f}", f"{r[cols[4]]:,.0f}"]
        for _, r in df.iterrows()
    ]
    f.axes[1].set_facecolor("white")
    table = f.axes[1].table(cellText=rows, colLabels=heads, bbox=[0, 0.2, 1, 0.65], cellLoc="center",
                            colWidths=[0.27, 0.27, 0.13, 0.13, 0.2])  # fmt: skip
    table.auto_set_font_size(False)
    table.set_fontsize(15)
    f.label(0, "Input folder", "3 volumes")
    f.label(
        1,
        "Output: dataset_images_info.csv",
        f"{len(df.columns)} columns, 5 shown · one row per volume\nBRAIN = non-zero voxels, air at -1000 counts too",
    )
    f.save("dataset_images_info")


# ------------------------------------------------------------------------ qc


@figure
def qc_check_volume():
    a = scan()
    folder = work("qc")
    os.makedirs(folder, exist_ok=True)
    good = os.path.join(folder, "good.nii.gz")
    shutil.copy(a.path, good)
    ornt = np.array([[0, -1], [1, 1], [2, 1]])
    nib.save(a.img.as_reoriented(ornt), os.path.join(folder, "flipped.nii.gz"))
    bad = a.data.astype(np.float32)
    bad[60:100, 70:110, 40:56] = np.nan
    save(os.path.join(folder, "nan.nii.gz"), bad)
    raw = open(good, "rb").read()
    with open(os.path.join(folder, "truncated.nii.gz"), "wb") as fh:
        fh.write(raw[: len(raw) // 2])
    config = nid.qc.QCConfig(expected_orientation="RAS", isotropy_tol=1.0)
    f = Figure("niqc file.nii.gz --config qc.json      # qc.json: expected_orientation = RAS", 4, height=4.2, arrows=[])
    for i, name in enumerate(["good", "flipped", "nan", "truncated"]):
        path = os.path.join(folder, f"{name}.nii.gz")
        report = nid.qc.check_volume(path, config)
        issues = sorted(report.issues(), key=lambda c: c.status != "ERROR")
        ax = f.axes[i]
        try:
            v = Vol(path)
            show(ax, v, index=v.shape[2] // 2 if name != "nan" else 48)
        except Exception:
            ax.text(
                0.5,
                0.5,
                "voxel data\ncannot be read",
                ha="center",
                va="center",
                fontsize=20,
                color=GREY,
                transform=ax.transAxes,
            )
        color = {"OK": GREEN, "WARNING": ORANGE, "ERROR": RED}[report.status.upper()]
        reason = "all checks passed"
        if issues:
            cut = issues[0].name == "readable_data"
            text = "Failed to read voxel data (file cut short)." if cut else issues[0].message
            reason = "\n".join(textwrap.wrap(text, 34)[:2])
        f.label(i, f"{name}.nii.gz: {report.status.upper()}", reason)
        ax.add_patch(
            Rectangle(
                (0, 0), 1, 1, transform=ax.transAxes, fill=False, edgecolor=color, lw=10, clip_on=False, zorder=20
            )
        )
    f.save("qc_check_volume")


# ------------------------------------------------------------------ pipeline


@figure
def pipeline_steps():
    base = work("pipe")
    os.makedirs(os.path.join(base, "scans"), exist_ok=True)
    shutil.copy(work("scan.nii.gz"), os.path.join(base, "scans", "case01.nii.gz"))
    cfg = {
        "dataset": {"scans": "scans"},
        "output": "out",
        "steps": [
            {"op": "resample", "nii_folder": "{scans}", "desired_volume": [96, 120, 64], "saving_mode": "folder"},
            {"op": "mip", "nii_folder": "{output}/resample", "window_size": 6, "saving_mode": "view"},
            {"op": "extract_slices", "nii_folder": "{output}/mip/axial"},
            {"op": "qc_dataset", "dataset_path": "{output}/mip/axial"},
        ],
    }
    manifest = nid.run_pipeline(cfg, base_dir=base)
    out = os.path.join(base, "out")
    with open(os.path.join(out, "run_manifest.json")) as fh:
        manifest = json.load(fh)
    secs = {s["step"]: s["seconds"] for s in manifest["steps"]}

    def files(folder):
        return sorted(os.path.join(r, n) for r, _, ns in os.walk(folder) for n in ns)

    res = Vol(next(p for p in files(os.path.join(out, "resample")) if p.endswith(".nii.gz")))
    m = Vol(next(p for p in files(os.path.join(out, "mip")) if p.endswith(".nii.gz")))
    tifs = [p for p in files(os.path.join(out, "extract_slices")) if p.endswith(".tif")]
    with open(os.path.join(out, "qc_dataset", "qc_dataset.json")) as fh:
        qc = json.load(fh)
    f = Figure("nii run pipeline.json", 4, height=4.2)
    k = res.at(2, -12)
    show(f.axes[0], res, index=k, window=(0, 320))
    show(f.axes[1], m, index=k, window=(0, 320))
    stored(f.axes[2], _tif(tifs[k]), (0, 320))
    status = qc.get("status", qc.get("summary", ""))
    f.text(
        3,
        f"qc_dataset.json\n\nstatus: {status.upper()}\n\nrun_manifest.json\n  status: {manifest['status']}\n  steps: {len(manifest['steps'])}",
    )
    notes = [
        res.facts().split(" · ")[0] + " voxels",
        "window_size 6",
        f"{len(tifs)} TIFF files",
        "checks the MIP folder",
    ]
    for i, (step, note) in enumerate(zip(secs, notes)):
        f.label(i, f"{i + 1}. {step}", f"{note}\n{secs[step]:.2f} s")
    f.save("pipeline_steps")


# ---------------------------------------------------------------------- main

NEEDS_REGISTRATION = {"register_CTA", "register_mask", "register_annotation"}


def _init(folder):
    global W
    W = folder
    logging.disable(logging.WARNING)
    warnings.simplefilter("ignore", FutureWarning)
    plt.rcParams["font.family"] = ["Helvetica", "Arial", "DejaVu Sans"]  # per-glyph fallback


def _run(name):
    try:
        FIGURES[name]()
        return name, None
    except Exception as exc:
        return name, str(exc) if str(exc).startswith("SKIP") else traceback.format_exc()


def main(names):
    unknown = [n for n in names if n not in FIGURES]
    if unknown:
        sys.exit(f"unknown figures {unknown}; available: {' '.join(FIGURES)}")
    names = names or list(FIGURES)
    os.makedirs(OUT, exist_ok=True)
    start = time.time()
    failed = 0
    with tempfile.TemporaryDirectory(prefix="nid_docs_") as folder:
        _init(folder)
        os.makedirs(work("out"))
        make_phantom()
        if NEEDS_REGISTRATION & set(names):
            registration()
        with get_context("spawn").Pool(min(4, len(names)), initializer=_init, initargs=(folder,)) as pool:
            for name, error in pool.imap_unordered(_run, names):
                if error:
                    print(f"{name}: {error}")
                    failed += not error.startswith("SKIP")
    print(f"{len(names)} figures, {failed} failed, {time.time() - start:.0f} s -> {OUT}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
