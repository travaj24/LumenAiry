"""
Standard plotting utilities for optical propagation simulations.

Provides publication-ready plots tailored to coherent optical fields:

- ``plot_intensity``            -- 2D intensity map (linear or log)
- ``plot_phase``                -- 2D phase map with optional masking
- ``plot_amplitude_phase``      -- side-by-side amplitude and phase
- ``plot_field``                -- general 2-panel (intensity + phase)
- ``plot_cross_section``        -- 1D cut (x or y) through a field
- ``plot_planes_grid``          -- grid of intensity maps for multiple planes
- ``plot_mtf``                  -- radial MTF profile with diffraction limit
- ``plot_psf``                  -- 2D PSF with log-scale option
- ``plot_stokes``               -- 4-panel Stokes parameter map
- ``plot_polarization_ellipses`` -- local polarization ellipses overlaid on intensity
- ``plot_beam_profile``         -- 1D intensity cross-section with D4sigma overlay

All functions return the matplotlib ``Figure`` so they can be further
customized or saved. They do not call ``plt.show()``.

Requires the optional ``matplotlib`` dependency::

    pip install matplotlib

Author: Andrew Traverso
"""

from __future__ import annotations

import importlib.util as _importlib_util
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

_MPL_AVAILABLE = _importlib_util.find_spec('matplotlib') is not None
plt = None
Ellipse = Rectangle = None
LogNorm = Normalize = TwoSlopeNorm = None


__all__ = [
    # field / PSF / MTF
    'plot_intensity',
    'plot_phase',
    'plot_field',
    'plot_amplitude_phase',
    'plot_cross_section',
    'plot_planes_grid',
    'plot_psf',
    'plot_mtf',
    'plot_beam_profile',
    # wavefront map (v4.14.0)
    'plot_wavefront',
    # OPD fan + summary panels (v4.15.4)
    'plot_opd_fan',
    'plot_opd_summary',
    # polarization
    'plot_stokes',
    'plot_polarization_ellipses',
    # Jones pupil (vector / Richards-Wolf)
    'compute_jones_pupil',
    'plot_jones_pupil',
    # Lens-layout cross-section (4.7)
    'plot_lens_layout',
    # Glass map / Abbe diagram (4.7)
    'abbe_diagram',
    'plot_glass_map',
]


def _require_mpl():
    global plt, Ellipse, Rectangle, LogNorm, Normalize, TwoSlopeNorm
    if not _MPL_AVAILABLE:
        raise ImportError("matplotlib is required for plotting. "
                          "Install with: pip install matplotlib")
    if plt is None:
        import matplotlib.pyplot as _plt
        from matplotlib.colors import (
            LogNorm as _LogNorm,
            Normalize as _Normalize,
            TwoSlopeNorm as _TwoSlopeNorm,
        )
        from matplotlib.patches import Ellipse as _Ellipse, Rectangle as _Rectangle
        plt = _plt
        Ellipse, Rectangle = _Ellipse, _Rectangle
        LogNorm, Normalize, TwoSlopeNorm = _LogNorm, _Normalize, _TwoSlopeNorm
        # Update module globals so other functions in this file see them.
        globals().update(plt=plt, Ellipse=Ellipse, Rectangle=Rectangle,
                          LogNorm=LogNorm, Normalize=Normalize,
                          TwoSlopeNorm=TwoSlopeNorm)


def _auto_extent(N, dx, unit='auto'):
    """
    Pick plot extent and unit label from grid size and spacing.

    Returns (extent_tuple, unit_label, scale_factor).
    The scale_factor multiplies meters to reach the chosen display unit.

    The extent addresses the OUTER EDGES of the first and last pixel,
    while this library samples fields on the centred grid
    ``(arange(N) - N / 2) * dx`` -- so the edges sit half a sample outside
    the first and last SAMPLE, at ``-(N / 2 + 1 / 2) * dx`` and
    ``+(N / 2 - 1 / 2) * dx``.  The symmetric ``+/- N / 2 * dx`` this used
    to return put every drawn pixel centre half a sample to the RIGHT of
    the sample it displays (samples ``[-4..3] * dx`` drew at
    ``[-3.5..3.5] * dx``), while ``plot_psf``'s ``(x[0], x[-1])`` form put
    them half a sample to the LEFT -- so the same field plotted two ways
    landed a whole pixel apart.  Both now address the same edges.
    """
    L = N * dx  # grid extent in meters
    if unit == 'auto':
        if L < 1e-4:
            unit, scale = 'um', 1e6
        elif L < 0.1:
            unit, scale = 'mm', 1e3
        else:
            unit, scale = 'm', 1.0
    else:
        scales = {'m': 1.0, 'mm': 1e3, 'um': 1e6, 'nm': 1e9}
        if unit not in scales:
            raise ValueError(f"Unknown unit {unit!r}")
        scale = scales[unit]

    d = dx * scale
    lo = -(N / 2 + 0.5) * d
    hi = (N / 2 - 0.5) * d
    extent = (lo, hi, lo, hi)
    return extent, unit, scale


# =============================================================================
# BASIC FIELD DISPLAYS
# =============================================================================

def plot_intensity(
    E: np.ndarray,
    dx: float,
    dy: Optional[float] = None,
    log: bool = False,
    vmin: Optional[float] = None,
    vmax: Optional[float] = None,
    unit: str = 'auto',
    cmap: str = 'inferno',
    title: Optional[str] = None,
    ax: Optional[Any] = None,
    figsize: Tuple[float, float] = (6, 5),
    colorbar: bool = True,
) -> Tuple[Any, Any]:
    """
    Plot the intensity of a complex field as a 2D image.

    Parameters
    ----------
    E : ndarray (complex, Ny×Nx)
    dx : float
        Grid spacing in x [m].
    dy : float, optional
        Grid spacing in y [m]. Defaults to dx.
    log : bool, default False
        Use log-scale color map. Handles zero by clipping below
        ``max(I) * 1e-6``.
    vmin, vmax : float or None
        Color scale limits (absolute intensity values). If None, auto-scaled.
    unit : {'auto', 'm', 'mm', 'um', 'nm'}
        Display unit for axes. 'auto' picks based on grid size.
    cmap : str
        Matplotlib colormap name.
    title : str, optional
    ax : matplotlib Axes, optional
        Plot onto an existing axes. If None, a new figure is created.
    figsize : tuple
    colorbar : bool, default True

    Returns
    -------
    fig : matplotlib Figure
    ax  : matplotlib Axes
    """
    _require_mpl()
    if dy is None:
        dy = dx
    I = np.abs(E)**2
    Ny, Nx = I.shape

    extent, unit_label, _ = _auto_extent(Nx, dx, unit)
    extent_y, _, _ = _auto_extent(Ny, dy, unit_label)
    full_extent = (extent[0], extent[1], extent_y[2], extent_y[3])

    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.get_figure()

    if log:
        I_max = I.max() if I.max() > 0 else 1.0
        floor = I_max * 1e-6
        I_disp = np.maximum(I, floor)
        norm = LogNorm(vmin=vmin or floor, vmax=vmax or I_max)
        im = ax.imshow(I_disp, extent=full_extent, origin='lower',
                       cmap=cmap, norm=norm, aspect='equal')
    else:
        im = ax.imshow(I, extent=full_extent, origin='lower',
                       cmap=cmap, vmin=vmin, vmax=vmax, aspect='equal')

    ax.set_xlabel(f'x [{unit_label}]')
    ax.set_ylabel(f'y [{unit_label}]')
    if title:
        ax.set_title(title)
    if colorbar:
        cb = fig.colorbar(im, ax=ax, shrink=0.85)
        cb.set_label('Intensity' + (' (log)' if log else ''))
    return fig, ax


def plot_phase(
    E: np.ndarray,
    dx: float,
    dy: Optional[float] = None,
    mask_threshold: float = 0.01,
    unit: str = 'auto',
    cmap: str = 'twilight',
    title: Optional[str] = None,
    ax: Optional[Any] = None,
    figsize: Tuple[float, float] = (6, 5),
    colorbar: bool = True,
) -> Tuple[Any, Any]:
    """
    Plot the phase of a complex field.

    Parameters
    ----------
    E : ndarray (complex)
    dx, dy : float
    mask_threshold : float, default 0.01
        Intensity threshold (fraction of peak) below which phase is masked
        (shown as transparent / NaN). Set to 0 to show all phases.
    unit : str
    cmap : str, default 'twilight'
        Cyclic colormap recommended for phase.
    title : str, optional
    ax : matplotlib Axes, optional
    figsize : tuple
    colorbar : bool

    Returns
    -------
    fig, ax
    """
    _require_mpl()
    if dy is None:
        dy = dx
    I = np.abs(E)**2
    phi = np.angle(E)
    Ny, Nx = phi.shape

    if mask_threshold > 0 and I.max() > 0:
        phi = np.where(I > mask_threshold * I.max(), phi, np.nan)

    extent, unit_label, _ = _auto_extent(Nx, dx, unit)
    extent_y, _, _ = _auto_extent(Ny, dy, unit_label)
    full_extent = (extent[0], extent[1], extent_y[2], extent_y[3])

    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.get_figure()

    im = ax.imshow(phi, extent=full_extent, origin='lower',
                   cmap=cmap, vmin=-np.pi, vmax=np.pi, aspect='equal')
    ax.set_xlabel(f'x [{unit_label}]')
    ax.set_ylabel(f'y [{unit_label}]')
    if title:
        ax.set_title(title)
    if colorbar:
        cb = fig.colorbar(im, ax=ax, shrink=0.85,
                          ticks=[-np.pi, -np.pi/2, 0, np.pi/2, np.pi])
        cb.ax.set_yticklabels(['-π', '-π/2', '0', 'π/2', 'π'])
        cb.set_label('Phase [rad]')
    return fig, ax


def plot_field(
    E: np.ndarray,
    dx: float,
    dy: Optional[float] = None,
    log_intensity: bool = False,
    mask_phase: float = 0.01,
    unit: str = 'auto',
    title: Optional[str] = None,
    figsize: Tuple[float, float] = (12, 5),
) -> Tuple[Any, Any]:
    """
    Plot intensity and phase of a field side-by-side.

    Parameters
    ----------
    E : ndarray (complex)
    dx, dy : float
    log_intensity : bool
    mask_phase : float
        Phase masking threshold (fraction of peak intensity).
    unit : str
    title : str, optional
        Overall figure title (suptitle).
    figsize : tuple

    Returns
    -------
    fig : matplotlib Figure
    axes : tuple of 2 Axes (intensity, phase)
    """
    _require_mpl()
    fig, axes = plt.subplots(1, 2, figsize=figsize)
    plot_intensity(E, dx, dy, log=log_intensity, unit=unit,
                   title='Intensity', ax=axes[0])
    plot_phase(E, dx, dy, mask_threshold=mask_phase, unit=unit,
               title='Phase', ax=axes[1])
    if title:
        fig.suptitle(title, fontsize=13, fontweight='bold')
    fig.tight_layout()
    return fig, axes


def plot_amplitude_phase(
    E: np.ndarray,
    dx: float,
    dy: Optional[float] = None,
    unit: str = 'auto',
    title: Optional[str] = None,
    figsize: Tuple[float, float] = (12, 5),
) -> Tuple[Any, Any]:
    """Alias for :func:`plot_field` (intensity + phase side-by-side)."""
    return plot_field(E, dx, dy, unit=unit, title=title, figsize=figsize)


# =============================================================================
# CROSS SECTIONS
# =============================================================================

def plot_cross_section(
    E: np.ndarray,
    dx: float,
    dy: Optional[float] = None,
    axis: str = 'x',
    position: float = 0.0,
    unit: str = 'auto',
    log: bool = False,
    show_phase: bool = False,
    title: Optional[str] = None,
    ax: Optional[Any] = None,
    figsize: Tuple[float, float] = (8, 5),
) -> Tuple[Any, Any]:
    """
    Plot a 1D cross section of a field along x or y.

    Parameters
    ----------
    E : ndarray (complex, Ny×Nx)
    dx : float
    dy : float, optional
    axis : {'x', 'y'}
        Direction of the cut (the other axis is held fixed at ``position``).
    position : float
        Position along the perpendicular axis [m]. 0 = center.
    unit : str
    log : bool, default False
        Log-scale y-axis for the intensity plot.
    show_phase : bool, default False
        If True, overlay the phase on a twin axis.
    title : str, optional
    ax : matplotlib Axes, optional
    figsize : tuple

    Returns
    -------
    fig, ax
    """
    _require_mpl()
    if dy is None:
        dy = dx

    I = np.abs(E)**2
    phi = np.angle(E)
    Ny, Nx = I.shape

    # Find row/col index nearest the requested position
    if axis == 'x':
        j = int(round(Ny / 2 + position / dy))
        j = np.clip(j, 0, Ny - 1)
        I_cut = I[j, :]
        phi_cut = phi[j, :]
        coords = (np.arange(Nx) - Nx / 2) * dx
    elif axis == 'y':
        i = int(round(Nx / 2 + position / dx))
        i = np.clip(i, 0, Nx - 1)
        I_cut = I[:, i]
        phi_cut = phi[:, i]
        coords = (np.arange(Ny) - Ny / 2) * dy
    else:
        raise ValueError(f"axis must be 'x' or 'y', got {axis!r}")

    extent, unit_label, scale = _auto_extent(len(coords), dx if axis == 'x' else dy, unit)
    coords_disp = coords * scale

    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.get_figure()

    if log:
        # 4.10: guard against all-zero / negative I_cut so semilogy
        # doesn't raise on the boundary case where the entire cross-
        # section is below the floor.
        peak_for_floor = float(I.max())
        if peak_for_floor <= 0:
            # Fall back to linear plot for a degenerate input.
            ax.plot(coords_disp, I_cut, 'r-', lw=1.2, label='Intensity')
        else:
            floor = max(peak_for_floor * 1e-6, 1e-20)
            I_safe = np.where(I_cut > floor, I_cut, floor)
            ax.semilogy(coords_disp, I_safe, 'r-', lw=1.2, label='Intensity')
            ax.set_ylim(bottom=floor)
    else:
        ax.plot(coords_disp, I_cut, 'r-', lw=1.2, label='Intensity')

    ax.set_xlabel(f'{axis} [{unit_label}]')
    ax.set_ylabel('Intensity', color='r')
    ax.tick_params(axis='y', labelcolor='r')
    ax.grid(alpha=0.3)

    if show_phase:
        ax2 = ax.twinx()
        # Mask phase outside the beam
        mask = I_cut > I_cut.max() * 0.01 if I_cut.max() > 0 else np.zeros_like(I_cut, dtype=bool)
        phi_disp = np.where(mask, phi_cut, np.nan)
        ax2.plot(coords_disp, phi_disp, 'b-', lw=1.0, label='Phase')
        ax2.set_ylabel('Phase [rad]', color='b')
        ax2.set_ylim([-np.pi, np.pi])
        ax2.tick_params(axis='y', labelcolor='b')

    if title:
        ax.set_title(title)
    return fig, ax


# =============================================================================
# MULTI-PLANE GRIDS
# =============================================================================

def plot_planes_grid(
    planes: Sequence[Dict[str, Any]],
    n_cols: int = 4,
    log: bool = False,
    unit: str = 'auto',
    cmap: str = 'inferno',
    auto_crop: bool = True,
    figsize: Optional[Tuple[float, float]] = None,
    suptitle: Optional[str] = None,
) -> Tuple[Any, Any]:
    """
    Plot a grid of intensity maps for multiple propagation planes.

    Parameters
    ----------
    planes : list of dict
        Each dict must have keys 'field' and 'dx'. Optional: 'dy', 'label',
        'z'. This is the same format produced by :func:`load_planes_h5`.
    n_cols : int, default 4
        Number of columns in the grid.
    log : bool, default False
    unit : str
    cmap : str
    auto_crop : bool, default True
        Crop each panel to the region containing significant intensity.
    figsize : tuple or None
    suptitle : str, optional

    Returns
    -------
    fig : matplotlib Figure
    axes : ndarray of Axes
    """
    _require_mpl()
    n = len(planes)
    n_rows = (n + n_cols - 1) // n_cols
    if figsize is None:
        figsize = (4 * n_cols, 4 * n_rows)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=figsize)
    if n_rows == 1 and n_cols == 1:
        axes = np.array([[axes]])
    elif n_rows == 1:
        axes = axes.reshape(1, -1)
    elif n_cols == 1:
        axes = axes.reshape(-1, 1)

    for i, plane in enumerate(planes):
        r, c = divmod(i, n_cols)
        ax = axes[r, c]
        E = plane['field']
        dx = plane['dx']
        dy = plane.get('dy', dx)
        label = plane.get('label', f'Plane {i}')
        z = plane.get('z', None)

        I = np.abs(E)**2
        Ny, Nx = I.shape

        if auto_crop and I.max() > 0:
            thresh = I.max() * 1e-4
            rows_on = np.any(I > thresh, axis=1)
            cols_on = np.any(I > thresh, axis=0)
            if np.any(rows_on) and np.any(cols_on):
                r0, r1 = np.where(rows_on)[0][[0, -1]]
                c0, c1 = np.where(cols_on)[0][[0, -1]]
                # 4.10: pad each axis from its own extent so elongated
                # beams get a sensible margin on both sides; pre-4.10
                # used the row extent for both axes, leaving uneven
                # margins or cropping into columnar features.
                pad_r = max((r1 - r0) * 0.15, 20)
                pad_c = max((c1 - c0) * 0.15, 20)
                r0 = max(0, int(r0 - pad_r))
                r1 = min(Ny - 1, int(r1 + pad_r))
                c0 = max(0, int(c0 - pad_c))
                c1 = min(Nx - 1, int(c1 + pad_c))
                I = I[r0:r1 + 1, c0:c1 + 1]
                x = (np.arange(Nx) - Nx / 2) * dx
                y = (np.arange(Ny) - Ny / 2) * dy
                _, unit_label, scale = _auto_extent(Nx, dx, unit)
                ext = (x[c0] * scale, x[c1] * scale,
                       y[r0] * scale, y[r1] * scale)
            else:
                _, unit_label, scale = _auto_extent(Nx, dx, unit)
                ext = (-(Nx / 2) * dx * scale, (Nx / 2) * dx * scale,
                       -(Ny / 2) * dy * scale, (Ny / 2) * dy * scale)
        else:
            _, unit_label, scale = _auto_extent(Nx, dx, unit)
            ext = (-(Nx / 2) * dx * scale, (Nx / 2) * dx * scale,
                   -(Ny / 2) * dy * scale, (Ny / 2) * dy * scale)

        if log:
            I_max = I.max() if I.max() > 0 else 1.0
            norm = LogNorm(vmin=I_max * 1e-4, vmax=I_max)
            ax.imshow(np.maximum(I, I_max * 1e-4), extent=ext, origin='lower',
                      cmap=cmap, norm=norm, aspect='equal')
        else:
            ax.imshow(I, extent=ext, origin='lower', cmap=cmap, aspect='equal')

        title = label
        if z is not None:
            title += f'\nz = {z * 1e3:.1f} mm'
        ax.set_title(title, fontsize=10)
        ax.set_xlabel(f'x [{unit_label}]', fontsize=8)
        ax.set_ylabel(f'y [{unit_label}]', fontsize=8)
        ax.tick_params(labelsize=7)

    # Hide unused axes
    for i in range(n, n_rows * n_cols):
        r, c = divmod(i, n_cols)
        axes[r, c].set_visible(False)

    if suptitle:
        fig.suptitle(suptitle, fontsize=13, fontweight='bold')
    fig.tight_layout()
    return fig, axes


# =============================================================================
# PSF / MTF
# =============================================================================

def plot_psf(
    psf: np.ndarray,
    dx_psf: Optional[float] = None,
    log: bool = True,
    extent_um: Optional[float] = None,
    cmap: str = 'inferno',
    title: str = 'PSF',
    ax: Optional[Any] = None,
    figsize: Tuple[float, float] = (6, 5),
) -> Tuple[Any, Any]:
    """
    Plot a 2D PSF.

    Parameters
    ----------
    psf : ndarray (real, N×N)
        Intensity PSF (real, non-negative), e.g. from ``compute_psf``
        (which defaults to ``normalize='power'``, NOT peak).  The input
        normalization is cosmetic here: the log display re-clips relative
        to ``psf.max()``, so power- / peak- / un-normalized inputs render
        the same.
    dx_psf : float, optional
        PSF-plane grid spacing [m]. Used for axis labels in micrometers.
    log : bool, default True
        Log-scale (clipped at peak*1e-6).
    extent_um : float, optional
        Half-extent to show in micrometers. If None, shows full array.
    cmap : str
    title : str
    ax : matplotlib Axes, optional
    figsize : tuple

    Returns
    -------
    fig, ax
    """
    _require_mpl()
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.get_figure()

    N = psf.shape[0]
    if dx_psf is not None:
        x_um = (np.arange(N) - N / 2) * dx_psf * 1e6
        # imshow's extent addresses pixel EDGES; x_um holds pixel CENTRES,
        # so the edges are half a sample outside both ends.  Matches
        # ``_auto_extent`` exactly.
        h = 0.5 * dx_psf * 1e6
        extent = (x_um[0] - h, x_um[-1] + h, x_um[0] - h, x_um[-1] + h)
        ax.set_xlabel('x [µm]')
        ax.set_ylabel('y [µm]')
    else:
        extent = None
        ax.set_xlabel('pixel')
        ax.set_ylabel('pixel')

    if log:
        disp = np.maximum(psf, psf.max() * 1e-6)
        im = ax.imshow(disp, extent=extent, origin='lower', cmap=cmap,
                       norm=LogNorm(vmin=psf.max() * 1e-6, vmax=psf.max()))
    else:
        im = ax.imshow(psf, extent=extent, origin='lower', cmap=cmap)

    if extent_um is not None and dx_psf is not None:
        ax.set_xlim([-extent_um, extent_um])
        ax.set_ylim([-extent_um, extent_um])

    fig.colorbar(im, ax=ax, shrink=0.85)
    ax.set_title(title)
    return fig, ax


def plot_mtf(
    freq: np.ndarray,
    mtf_profile: np.ndarray,
    diffraction_limit: Optional[float] = None,
    title: str = 'MTF',
    ax: Optional[Any] = None,
    figsize: Tuple[float, float] = (8, 5),
) -> Tuple[Any, Any]:
    """
    Plot a radial MTF profile.

    Parameters
    ----------
    freq : ndarray
        Spatial frequency in cycles/mm (from mtf_radial).
    mtf_profile : ndarray
        MTF values, normalized to 1 at DC.
    diffraction_limit : float, optional
        Cutoff frequency [cycles/mm] for the diffraction limit. If given,
        a theoretical MTF curve is overlaid for comparison.
    title : str
    ax : matplotlib Axes, optional
    figsize : tuple

    Returns
    -------
    fig, ax
    """
    _require_mpl()
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.get_figure()

    ax.plot(freq, mtf_profile, 'b-', lw=1.5, label='Measured')

    if diffraction_limit is not None:
        # Theoretical MTF for a circular aperture
        nu = freq / diffraction_limit
        nu_clip = np.clip(nu, 0, 1)
        theory = (2 / np.pi) * (np.arccos(nu_clip)
                                - nu_clip * np.sqrt(1 - nu_clip**2))
        theory[nu > 1] = 0.0
        ax.plot(freq, theory, 'k--', lw=1.0, label='Diffraction limit')
        ax.axvline(diffraction_limit, color='gray', ls=':',
                   label=f'Cutoff = {diffraction_limit:.0f} cyc/mm')

    ax.set_xlabel('Spatial frequency [cycles/mm]')
    ax.set_ylabel('MTF')
    ax.set_ylim([0, 1.05])
    ax.set_xlim([0, freq.max()])
    ax.grid(alpha=0.3)
    ax.legend(loc='upper right')
    ax.set_title(title)
    return fig, ax


# =============================================================================
# POLARIZATION
# =============================================================================

def plot_stokes(
    jones_field: Any,
    dx: Optional[float] = None,
    unit: str = 'auto',
    figsize: Tuple[float, float] = (12, 10),
    suptitle: str = 'Stokes parameters',
    dy: Optional[float] = None,
) -> Tuple[Any, Any]:
    """
    Plot the four Stokes parameters (S0, S1, S2, S3) for a JonesField.

    Parameters
    ----------
    jones_field : JonesField
    dx : float, optional
        Grid spacing in x. If None, uses ``jones_field.dx``.
    unit : str
    figsize : tuple
    suptitle : str
    dy : float, optional
        Grid spacing in y.  Defaults to ``jones_field.dy`` when the field
        carries one, else to ``dx``.  Needed because the y axis is drawn
        from ``Ny`` and ``dy``: taking the x extent for both axes
        mislabels every ``Ny != Nx`` or anamorphic Jones field, and
        ``_auto_extent(64, 1e-6)`` and ``_auto_extent(32, 2e-6)`` are
        indistinguishable, so the error is invisible in the drawn figure.

    Returns
    -------
    fig, axes
    """
    _require_mpl()
    from ..elements.polarization import stokes_parameters
    S = stokes_parameters(jones_field)
    if dx is None:
        dx = jones_field.dx
    if dy is None:
        dy = getattr(jones_field, 'dy', None)
    if dy is None:
        dy = dx

    Ny, Nx = S['S0'].shape
    extent_x, unit_label, _ = _auto_extent(Nx, dx, unit)
    extent_y, _, _ = _auto_extent(Ny, dy, unit_label)
    extent = (extent_x[0], extent_x[1], extent_y[2], extent_y[3])

    fig, axes = plt.subplots(2, 2, figsize=figsize)
    names = ['S0', 'S1', 'S2', 'S3']
    titles = [
        'S0 (total intensity)',
        'S1 (H vs V)',
        'S2 (±45° linear)',
        'S3 (circular)',
    ]
    for i, (name, t) in enumerate(zip(names, titles)):
        r, c = divmod(i, 2)
        ax = axes[r, c]
        data = S[name]
        if name == 'S0':
            im = ax.imshow(data, extent=extent, origin='lower',
                           cmap='inferno', aspect='equal')
        else:
            vmax = max(abs(data.min()), abs(data.max()))
            vmax = vmax if vmax > 0 else 1.0
            im = ax.imshow(data, extent=extent, origin='lower',
                           cmap='RdBu_r', vmin=-vmax, vmax=vmax,
                           aspect='equal')
        fig.colorbar(im, ax=ax, shrink=0.8)
        ax.set_title(t)
        ax.set_xlabel(f'x [{unit_label}]')
        ax.set_ylabel(f'y [{unit_label}]')

    fig.suptitle(suptitle, fontsize=13, fontweight='bold')
    fig.tight_layout()
    return fig, axes


def plot_polarization_ellipses(
    jones_field: Any,
    n_ellipses: int = 16,
    unit: str = 'auto',
    ellipse_scale: float = 0.8,
    intensity_alpha: float = 0.7,
    cmap: str = 'inferno',
    title: str = 'Polarization ellipses',
    figsize: Tuple[float, float] = (8, 8),
) -> Tuple[Any, Any]:
    """
    Plot the local polarization ellipse on top of the intensity image.

    Parameters
    ----------
    jones_field : JonesField
    n_ellipses : int, default 16
        Number of ellipses per side (a grid of n_ellipses × n_ellipses).
    unit : str
    ellipse_scale : float, default 0.8
        Scale factor for the ellipse size (fraction of grid-cell spacing).
    intensity_alpha : float, default 0.7
    cmap : str
    title : str
    figsize : tuple

    Returns
    -------
    fig, ax
    """
    _require_mpl()
    from ..elements.polarization import polarization_ellipse

    fig, ax = plt.subplots(figsize=figsize)

    I = jones_field.intensity()
    Ny, Nx = I.shape
    dx = jones_field.dx
    dy = jones_field.dy

    extent, unit_label, scale = _auto_extent(Nx, dx, unit)
    ext_y, _, _ = _auto_extent(Ny, dy, unit_label)
    full_extent = (extent[0], extent[1], ext_y[2], ext_y[3])

    ax.imshow(I, extent=full_extent, origin='lower', cmap=cmap,
              alpha=intensity_alpha, aspect='equal')

    orientation, ellipticity = polarization_ellipse(jones_field)

    step_x = max(1, Nx // n_ellipses)
    step_y = max(1, Ny // n_ellipses)
    cell_size_x = step_x * dx * scale
    cell_size_y = step_y * dy * scale
    ellipse_size = min(cell_size_x, cell_size_y) * ellipse_scale

    x = (np.arange(Nx) - Nx / 2) * dx * scale
    y = (np.arange(Ny) - Ny / 2) * dy * scale

    I_thresh = I.max() * 0.01 if I.max() > 0 else 0.0

    for iy in range(step_y // 2, Ny, step_y):
        for ix in range(step_x // 2, Nx, step_x):
            if I[iy, ix] < I_thresh:
                continue
            psi = orientation[iy, ix]
            chi = ellipticity[iy, ix]
            # Major axis = ellipse_size/2, minor = (ellipse_size/2)*|tan(chi)|
            a = ellipse_size / 2
            b = a * abs(np.tan(chi))
            e = Ellipse(
                (x[ix], y[iy]),
                width=2 * a, height=2 * b,
                angle=np.degrees(psi),
                edgecolor='cyan', facecolor='none', lw=0.8,
            )
            ax.add_patch(e)

    ax.set_xlabel(f'x [{unit_label}]')
    ax.set_ylabel(f'y [{unit_label}]')
    ax.set_title(title)
    return fig, ax


# =============================================================================
# BEAM PROFILE
# =============================================================================

def plot_beam_profile(
    E: np.ndarray,
    dx: float,
    dy: Optional[float] = None,
    axis: str = 'x',
    show_d4sigma: bool = True,
    fit_gaussian: bool = False,
    unit: str = 'auto',
    title: Optional[str] = None,
    ax: Optional[Any] = None,
    figsize: Tuple[float, float] = (8, 5),
) -> Tuple[Any, Any]:
    """
    Plot a 1D beam intensity profile through the centroid.

    Parameters
    ----------
    E : ndarray (complex)
    dx, dy : float
    axis : {'x', 'y'}
    show_d4sigma : bool, default True
        Overlay D4σ markers.
    fit_gaussian : bool, default False
        Fit and overlay a Gaussian profile.
    unit : str
    title : str, optional
    ax : matplotlib Axes, optional
    figsize : tuple

    Returns
    -------
    fig, ax
    """
    _require_mpl()
    from .core import beam_centroid, beam_d4sigma

    if dy is None:
        dy = dx

    I = np.abs(E)**2
    Ny, Nx = I.shape
    cx, cy = beam_centroid(E, dx, dy)

    # Cross-section through the centroid
    if axis == 'x':
        j = int(round(Ny / 2 + cy / dy))
        j = np.clip(j, 0, Ny - 1)
        I_cut = I[j, :]
        coords = (np.arange(Nx) - Nx / 2) * dx
    else:
        i = int(round(Nx / 2 + cx / dx))
        i = np.clip(i, 0, Nx - 1)
        I_cut = I[:, i]
        coords = (np.arange(Ny) - Ny / 2) * dy

    # 4.10: use dy for the y-axis-pitch when axis='y' so the axis
    # label / scaling matches the actual sample pitch on anamorphic
    # grids (dx != dy).
    axis_dx = dx if axis == 'x' else dy
    _, unit_label, scale = _auto_extent(len(coords), axis_dx, unit)
    coords_disp = coords * scale

    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.get_figure()

    ax.plot(coords_disp, I_cut, 'b-', lw=1.5, label='Intensity')

    if show_d4sigma:
        d4x, d4y = beam_d4sigma(E, dx, dy)
        d4 = d4x if axis == 'x' else d4y
        c = cx if axis == 'x' else cy
        ax.axvline((c - d4 / 2) * scale, color='r', ls='--',
                   label=f'D4σ = {d4 * scale:.1f} {unit_label}')
        ax.axvline((c + d4 / 2) * scale, color='r', ls='--')

    if fit_gaussian:
        peak = I_cut.max()
        if peak > 0:
            # Simple moment fit
            norm = I_cut.sum()
            if norm > 0:
                mean = (coords * I_cut).sum() / norm
                var = ((coords - mean)**2 * I_cut).sum() / norm
                sigma = np.sqrt(var)
                gauss = peak * np.exp(-(coords - mean)**2 / (2 * sigma**2))
                ax.plot(coords_disp, gauss, 'g--', lw=1.0,
                        label=f'Gaussian fit (σ={sigma * scale:.1f} {unit_label})')

    ax.set_xlabel(f'{axis} [{unit_label}]')
    ax.set_ylabel('Intensity')
    ax.grid(alpha=0.3)
    ax.legend(loc='upper right', fontsize=9)
    if title:
        ax.set_title(title)
    return fig, ax


# =============================================================================
# WAVEFRONT MAP (v4.14.0)
# =============================================================================

def plot_wavefront(
    opd: np.ndarray,
    dx: float,
    *,
    dy: Optional[float] = None,
    aperture: Optional[np.ndarray] = None,
    units: str = 'waves',
    wavelength: Optional[float] = None,
    cmap: str = 'RdBu_r',
    show_stats: bool = True,
    ax: Optional[Any] = None,
    fig: Optional[Any] = None,
    title: Optional[str] = None,
) -> Tuple[Any, Any]:
    """Plot a 2-D wavefront / OPD map (Zemax-style).

    Renders an OPD array with a divergent colormap centred at zero, the
    grid axes labelled in physical units, and (optionally) a PV / RMS
    annotation overlaid on the plot.  Pixels outside the supplied
    ``aperture`` mask are rendered as ``NaN`` so they show as the
    figure's background colour (matching standard wavefront-map
    conventions in Zemax / Code V / Synopsys CODE V).

    Parameters
    ----------
    opd : ndarray, shape (Ny, Nx)
        Optical-path-difference map.  Units are interpreted via the
        ``units`` / ``wavelength`` kwargs.  ``NaN`` entries are passed
        through unchanged so callers that have pre-masked their OPD
        can still annotate stats correctly.
    dx : float
        Grid spacing in x [m].
    dy : float, optional
        Grid spacing in y [m].  Defaults to ``dx``.
    aperture : ndarray bool, optional
        Boolean (or 0/1) mask the same shape as ``opd``.  Pixels with
        ``aperture == False`` are set to ``NaN`` before plotting so
        they are visually suppressed.  If ``None``, the full grid is
        rendered.
    units : {'waves', 'nm', 'um', 'm'}, default 'waves'
        Units for the colour scale and the PV / RMS annotation.
        ``'waves'`` requires a ``wavelength`` keyword; the input OPD
        is divided by ``wavelength`` to convert metres to waves.  The
        other unit choices apply a fixed scale factor to the OPD
        before plotting (``'nm'`` x 1e9, ``'um'`` x 1e6).
    wavelength : float, optional
        Vacuum wavelength [m].  Required when ``units == 'waves'``.
    cmap : str, default ``'RdBu_r'``
        Matplotlib colormap.  Divergent colormaps are recommended so
        zero OPD shows as a neutral mid-tone.
    show_stats : bool, default True
        Overlay a "PV: ..., RMS: ..." annotation in the upper-left of
        the plot.  Stats are computed on the (masked) OPD in the
        chosen display units.
    ax : matplotlib Axes, optional
        Plot onto an existing axes.  A new figure is created if
        ``ax`` is ``None``.
    fig : matplotlib Figure, optional
        Existing figure handle.  Used when ``ax`` is also supplied
        from the same figure; otherwise derived from ``ax`` or a new
        figure.
    title : str, optional
        Plot title.

    Returns
    -------
    fig : matplotlib Figure
    ax : matplotlib Axes

    Examples
    --------
    >>> import numpy as np
    >>> from lumenairy.analysis import plot_wavefront
    >>> import matplotlib
    >>> matplotlib.use('Agg')
    >>> N = 64
    >>> x = (np.arange(N) - N / 2) / (N / 2)
    >>> X, Y = np.meshgrid(x, x)
    >>> ap = (X**2 + Y**2) <= 1.0
    >>> opd = 0.5 * (X**2 + Y**2)               # defocus, in waves
    >>> fig, ax = plot_wavefront(
    ...     opd, dx=1e-6, aperture=ap,
    ...     units='waves', wavelength=632.8e-9)  # doctest: +SKIP
    """
    _require_mpl()
    if dy is None:
        dy = dx
    if opd.ndim != 2:
        raise ValueError(
            f"plot_wavefront: opd must be 2-D; got shape {opd.shape!r}.")

    # Resolve display units.
    if units == 'waves':
        if wavelength is None or not np.isfinite(wavelength) \
                or wavelength <= 0:
            raise ValueError(
                "plot_wavefront: units='waves' requires a positive "
                "'wavelength' keyword [m].")
        scale = 1.0 / float(wavelength)
        units_label = 'waves'
    elif units == 'nm':
        scale = 1e9
        units_label = 'nm'
    elif units == 'um':
        scale = 1e6
        units_label = 'um'
    elif units == 'm':
        scale = 1.0
        units_label = 'm'
    else:
        raise ValueError(
            f"plot_wavefront: units must be one of "
            f"{{'waves', 'nm', 'um', 'm'}}; got {units!r}.")

    opd_disp = np.asarray(opd, dtype=float) * scale

    # Aperture masking -- set pixels outside the aperture to NaN so
    # they're suppressed in the imshow.
    if aperture is not None:
        if aperture.shape != opd.shape:
            raise ValueError(
                f"plot_wavefront: aperture shape {aperture.shape!r} "
                f"!= opd shape {opd.shape!r}.")
        mask = np.asarray(aperture).astype(bool)
        opd_disp = np.where(mask, opd_disp, np.nan)

    # Figure / axes plumbing -- match plot_intensity / plot_phase.
    if ax is None:
        if fig is None:
            fig, ax = plt.subplots(figsize=(6, 5))
        else:
            ax = fig.add_subplot(111)
    else:
        if fig is None:
            fig = ax.get_figure()

    Ny, Nx = opd_disp.shape
    extent, unit_label, _ = _auto_extent(Nx, dx, 'auto')
    # Resolve y in the SAME unit x picked; two independent 'auto' calls
    # can land on different units and silently mix them on one figure.
    extent_y, _, _ = _auto_extent(Ny, dy, unit_label)
    full_extent = (extent[0], extent[1], extent_y[2], extent_y[3])

    # Symmetric colour limits about zero so the divergent colormap
    # reads as "positive vs negative OPD".  Use TwoSlopeNorm to keep
    # the centre at exactly zero even when the data is asymmetric;
    # fall back to a symmetric vmin/vmax for all-NaN inputs.
    finite = opd_disp[np.isfinite(opd_disp)]
    if finite.size == 0:
        vlim = 1.0
    else:
        vlim = float(np.nanmax(np.abs(finite)))
        if vlim == 0.0 or not np.isfinite(vlim):
            vlim = 1.0

    im = ax.imshow(opd_disp, extent=full_extent, origin='lower',
                   cmap=cmap, vmin=-vlim, vmax=vlim, aspect='equal')

    ax.set_xlabel(f'x [{unit_label}]')
    ax.set_ylabel(f'y [{unit_label}]')
    if title:
        ax.set_title(title)

    cbar = fig.colorbar(im, ax=ax, shrink=0.85)
    cbar.set_label(f'OPD [{units_label}]')

    if show_stats:
        # Compute PV / RMS on the *displayed* (masked, scaled) array
        # so the annotation matches the colour-bar units.  Use NaN-
        # aware reductions so masked pixels don't leak in.
        if finite.size > 0:
            pv = float(np.nanmax(opd_disp) - np.nanmin(opd_disp))
            rms = float(np.sqrt(np.nanmean(
                (opd_disp - np.nanmean(opd_disp)) ** 2)))
            ax.text(
                0.02, 0.98,
                f'PV: {pv:.3g} {units_label}\n'
                f'RMS: {rms:.3g} {units_label}',
                transform=ax.transAxes,
                ha='left', va='top',
                fontsize=9,
                bbox=dict(boxstyle='round,pad=0.3',
                          facecolor='white', alpha=0.75,
                          edgecolor='gray', lw=0.5),
            )

    return fig, ax


# =============================================================================
# OPD FAN + SUMMARY PANELS (v4.15.4)
# =============================================================================


def _resolve_opd_units(
    units: str,
    wavelength: Optional[float],
    *,
    fn_name: str = 'plot_opd_fan',
) -> Tuple[float, str]:
    """Convert ``units`` kwarg to a (scale, units_label) pair.

    Mirrors the unit-resolution block inside :func:`plot_wavefront` so
    the OPD-fan helpers display data on the same axes.  ``scale``
    multiplies the input OPD (assumed in metres) to land in the chosen
    display unit.
    """
    if units == 'waves':
        if wavelength is None or not np.isfinite(wavelength) \
                or wavelength <= 0:
            raise ValueError(
                f"{fn_name}: units='waves' requires a positive "
                "'wavelength' keyword [m].")
        return 1.0 / float(wavelength), 'waves'
    if units == 'nm':
        return 1e9, 'nm'
    if units == 'um':
        return 1e6, 'um'
    if units == 'm':
        return 1.0, 'm'
    raise ValueError(
        f"{fn_name}: units must be one of "
        f"{{'waves', 'nm', 'um', 'm'}}; got {units!r}.")


def _opd_pv_rms_1d(arr: np.ndarray) -> Tuple[float, float]:
    """Compute (PV, RMS) of a 1-D OPD fan over its finite (alive)
    samples.  Returns ``(nan, nan)`` if no finite values exist.

    PV = max - min over the finite mask; RMS is the unbiased
    deviation about the in-aperture mean (matches the convention in
    :func:`plot_wavefront`).
    """
    arr = np.asarray(arr, dtype=float)
    finite = arr[np.isfinite(arr)]
    if finite.size == 0:
        return float('nan'), float('nan')
    pv = float(finite.max() - finite.min())
    rms = float(np.sqrt(np.mean((finite - finite.mean()) ** 2)))
    return pv, rms


def _render_opd_fan_panel(
    ax: Any,
    p: np.ndarray,
    opd: np.ndarray,
    units_label: str,
    title: str,
    show_stats: bool,
) -> None:
    """Render a single OPD-fan panel onto an existing matplotlib axis.

    Internal helper used by both :func:`plot_opd_fan` and
    :func:`plot_opd_summary` so the panels share a consistent look
    (solid line, zero reference, grid, optional PV / RMS overlay).
    """
    ax.plot(p, opd, color='C0', lw=1.5)
    ax.axhline(0.0, color='gray', lw=0.5, alpha=0.5)
    ax.grid(alpha=0.3)
    ax.set_xlabel('Normalised pupil coordinate')
    ax.set_ylabel(f'OPD ({units_label})')
    ax.set_title(title)

    if show_stats:
        pv, rms = _opd_pv_rms_1d(opd)
        if np.isfinite(pv) and np.isfinite(rms):
            ax.text(
                0.02, 0.98,
                f'PV: {pv:.3g} {units_label}\n'
                f'RMS: {rms:.3g} {units_label}',
                transform=ax.transAxes,
                ha='left', va='top',
                fontsize=9,
                bbox=dict(boxstyle='round,pad=0.3',
                          facecolor='white', alpha=0.75,
                          edgecolor='gray', lw=0.5),
            )


def plot_opd_fan(
    py: np.ndarray,
    opd_y: np.ndarray,
    px: np.ndarray,
    opd_x: np.ndarray,
    *,
    wavelength: Optional[float] = None,
    units: str = 'waves',
    fan_units: str = 'm',
    show_stats: bool = True,
    title: Optional[str] = None,
    fig: Optional[Any] = None,
    axes: Optional[Tuple[Any, Any]] = None,
) -> Tuple[Any, Tuple[Any, Any]]:
    """Plot OPD ray-fan curves (tangential + sagittal).

    Renders the canonical two-panel OPD-vs-pupil diagram used in
    classical Fourier-optics references and in the cross-check
    figures at ``<crosscheck>/fig_variety_L*.png``.
    The left panel shows the tangential (y-fan, ``opd_y`` vs ``py``);
    the right panel shows the sagittal (x-fan, ``opd_x`` vs ``px``).

    Parameters
    ----------
    py : ndarray, shape (n_rays,)
        Normalised pupil y-coordinate of the tangential fan in
        ``[-1, 1]``.
    opd_y : ndarray, shape (n_rays,)
        Tangential-fan OPD samples.  Interpreted in the unit
        selected by ``fan_units`` (METRES by default, or WAVES if
        ``fan_units='waves'``).  ``NaN`` entries (rays outside the
        aperture, vignetted, or TIR'd) are passed through unchanged
        so the PV / RMS overlay reports stats over the in-aperture
        portion only.
    px : ndarray, shape (n_rays,)
        Normalised pupil x-coordinate of the sagittal fan in
        ``[-1, 1]``.
    opd_x : ndarray, shape (n_rays,)
        Sagittal-fan OPD samples.  Same unit handling as ``opd_y``.
    wavelength : float, optional
        Vacuum wavelength [m].  Required when ``units == 'waves'``
        or when ``fan_units == 'waves'`` and ``units != 'waves'``.
    units : {'waves', 'nm', 'um', 'm'}, default 'waves'
        DISPLAY unit for the y-axis and the PV / RMS overlay.
        Controls how the (already-converted-to-metres) OPD is
        re-scaled before plotting.  ``'waves'`` requires a positive
        ``wavelength`` and divides by it; ``'nm'`` / ``'um'`` apply
        a fixed scale factor; ``'m'`` is the identity.
    fan_units : {'m', 'waves'}, default ``'m'``
        INPUT unit of ``opd_y`` / ``opd_x``.  ``'m'`` (the v4.15.4
        default; preserved here for back-compatibility) interprets
        the arrays as metres.  ``'waves'`` interprets them as waves
        of the trace wavelength -- this matches what
        :func:`lumenairy.raytrace.opd_fan_data` returns natively, so
        the canonical pipeline

            py, opd_y, px, opd_x = la.opd_fan_data(...)
            plot_opd_fan(py, opd_y, px, opd_x,
                         units='waves', wavelength=wl,
                         fan_units='waves')

        renders without the silent double-conversion trap.  Common
        pitfall (v4.15.4 audit): mixing ``opd_fan_data`` (returns
        waves) with the default ``fan_units='m'`` divides by
        ``wavelength`` twice, producing values smaller by ~6e5 than
        intended.  v4.15.5 (P1-NEW-V2-1): introduce ``fan_units``
        so the trap is callable-out via a single kwarg.
    show_stats : bool, default True
        Overlay a "PV: ..., RMS: ..." annotation in the upper-left
        of each panel, computed over the finite (alive) samples.
        PV: max - min over finite (in-aperture) pixels.
        RMS: centered RMS about the in-aperture mean (matches
        :func:`plot_wavefront` convention so the 2-D heatmap and
        the 1-D fan RMS numbers reconcile).
    title : str, optional
        Optional figure-level suptitle (passed to ``fig.suptitle``).
        Per-panel titles are always "y-fan (tangential)" and
        "x-fan (sagittal)".
    fig : matplotlib Figure, optional
        Existing figure handle.  When supplied without ``axes``, two
        new subplots are added to it.  Otherwise a new ``(12, 4.5)``
        figure is created.
    axes : tuple of 2 Axes, optional
        Existing ``(ax_y, ax_x)`` axes to render into.  Both must
        belong to the same figure (``fig`` is inferred from
        ``axes[0]`` when not supplied).

    Returns
    -------
    fig : matplotlib Figure
    axes : tuple ``(ax_y, ax_x)``
        ``ax_y`` is the tangential panel, ``ax_x`` is the sagittal
        panel.

    See Also
    --------
    lumenairy.raytrace.opd_fan_data : compute the input fans (returns
        OPD in WAVES; pass ``fan_units='waves'`` here).
    plot_opd_summary : 4-panel 2-D heatmap + radial RMS + 2 fans.
    plot_wavefront : 2-D OPD heatmap.

    Examples
    --------
    >>> import numpy as np
    >>> import matplotlib
    >>> matplotlib.use('Agg')
    >>> from lumenairy.analysis import plot_opd_fan
    >>> n = 51
    >>> p = np.linspace(-1, 1, n)
    >>> opd_y = 0.5 * p ** 2  # defocus, in waves
    >>> opd_x = 0.5 * p ** 2
    >>> fig, (ax_y, ax_x) = plot_opd_fan(
    ...     p, opd_y, p, opd_x,
    ...     units='waves', wavelength=633e-9,
    ...     fan_units='waves')  # doctest: +SKIP
    """
    _require_mpl()

    if fan_units not in ('m', 'waves'):
        raise ValueError(
            f"plot_opd_fan: fan_units must be 'm' or 'waves'; "
            f"got {fan_units!r}.")

    py = np.asarray(py, dtype=float)
    opd_y_arr = np.asarray(opd_y, dtype=float)
    px = np.asarray(px, dtype=float)
    opd_x_arr = np.asarray(opd_x, dtype=float)

    if py.ndim != 1 or opd_y_arr.ndim != 1 \
            or px.ndim != 1 or opd_x_arr.ndim != 1:
        raise ValueError(
            "plot_opd_fan: py, opd_y, px, opd_x must all be 1-D arrays; "
            f"got shapes {py.shape!r}, {opd_y_arr.shape!r}, "
            f"{px.shape!r}, {opd_x_arr.shape!r}.")
    if py.shape != opd_y_arr.shape:
        raise ValueError(
            f"plot_opd_fan: py and opd_y must have the same shape; "
            f"got {py.shape!r} vs {opd_y_arr.shape!r}.")
    if px.shape != opd_x_arr.shape:
        raise ValueError(
            f"plot_opd_fan: px and opd_x must have the same shape; "
            f"got {px.shape!r} vs {opd_x_arr.shape!r}.")

    # v4.15.5 (P1-NEW-V2-1): pre-convert ``fan_units='waves'`` inputs
    # to metres so the existing metres-based ``_resolve_opd_units``
    # branch stays the single source of truth for display scaling.
    # ``fan_units='waves'`` requires a positive wavelength regardless
    # of the display ``units`` (we need it to go waves -> metres
    # first), so we validate it explicitly here.
    if fan_units == 'waves':
        if (wavelength is None or not np.isfinite(wavelength)
                or wavelength <= 0):
            raise ValueError(
                "plot_opd_fan: fan_units='waves' requires a positive "
                "'wavelength' keyword [m] to convert input waves to "
                "metres before the display-units conversion.")
        opd_y_arr = opd_y_arr * float(wavelength)
        opd_x_arr = opd_x_arr * float(wavelength)

    scale, units_label = _resolve_opd_units(units, wavelength,
                                            fn_name='plot_opd_fan')
    opd_y_disp = opd_y_arr * scale
    opd_x_disp = opd_x_arr * scale

    if axes is not None:
        ax_y, ax_x = axes
        if fig is None:
            fig = ax_y.get_figure()
    else:
        if fig is None:
            fig, (ax_y, ax_x) = plt.subplots(1, 2, figsize=(12, 4.5))
        else:
            ax_y = fig.add_subplot(1, 2, 1)
            ax_x = fig.add_subplot(1, 2, 2)

    _render_opd_fan_panel(ax_y, py, opd_y_disp, units_label,
                          'y-fan (tangential)', show_stats)
    _render_opd_fan_panel(ax_x, px, opd_x_disp, units_label,
                          'x-fan (sagittal)', show_stats)

    if title:
        fig.suptitle(title)

    try:
        fig.tight_layout()
    except (ValueError, RuntimeError):
        # tight_layout can refuse on degenerate layouts (e.g. an
        # already-laid-out parent figure passed in by the caller).
        # The figure is still returned and renderable.
        pass

    return fig, (ax_y, ax_x)


def _radial_rms_profile(
    opd: np.ndarray,
    dx: float,
    dy: float,
    aperture: Optional[np.ndarray],
    n_bins: int = 32,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute centered RMS(OPD) as a function of normalised pupil radius.

    Bins the (masked) 2-D OPD into ``n_bins`` annular rings between
    radius 0 and 1 (normalised by the maximum in-aperture radius).
    Returns ``(r_centres, rms_per_bin)`` with NaN-handling for empty
    or all-NaN bins.

    v4.15.5 (P1-NEW-V2-2): the per-bin reduction is centered about
    the SINGLE in-aperture mean of the entire OPD (the same baseline
    used by :func:`plot_wavefront`'s 2-D RMS annotation and by the
    1-D fan RMS in :func:`_opd_pv_rms_1d`).  Pre-v4.15.5 used the
    uncentered form ``sqrt(mean(opd**2))`` per bin, which made the
    radial curve piston-dominated and irreconcilable with the
    heatmap annotation on the same 4-panel figure.

    Using the GLOBAL in-aperture mean (rather than a per-annulus
    local mean) preserves the radial structure: a per-bin local mean
    would zero-out every annulus by construction, returning a flat
    line at machine epsilon for any axisymmetric OPD.

    Internal helper used by :func:`plot_opd_summary`.
    """
    Ny, Nx = opd.shape
    yy, xx = np.mgrid[0:Ny, 0:Nx]
    # S11-6f NOT-CHANGED (AUDIT_SIBLING_PATTERN_SWEEP_2026_07_25 §1): this
    # radial anchor is the ARRAY centre ``(N-1)/2`` while the library's field
    # grids are centred on ``N/2`` (``x_j = (j - N/2)*dx``), a half-pixel
    # disagreement for even N.  Changing it shifts every radial bin on every
    # even-N input, so it is NOT bit-identical and is left for a deliberate
    # grid-convention pass; the two differ by dx/2, well inside the annulus
    # width this profile bins into.
    cy = (Ny - 1) / 2.0
    cx = (Nx - 1) / 2.0
    rx = (xx - cx) * dx
    ry = (yy - cy) * dy
    r = np.sqrt(rx ** 2 + ry ** 2)

    if aperture is not None:
        mask = np.asarray(aperture, dtype=bool)
    else:
        mask = np.isfinite(opd)

    if not np.any(mask):
        edges = np.linspace(0.0, 1.0, n_bins + 1)
        centres = 0.5 * (edges[:-1] + edges[1:])
        return centres, np.full(n_bins, np.nan)

    r_max = float(r[mask].max())
    if r_max <= 0.0 or not np.isfinite(r_max):
        edges = np.linspace(0.0, 1.0, n_bins + 1)
        centres = 0.5 * (edges[:-1] + edges[1:])
        return centres, np.full(n_bins, np.nan)

    r_norm = r / r_max
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    centres = 0.5 * (edges[:-1] + edges[1:])

    # v4.15.5: compute the in-aperture mean ONCE so every annulus is
    # centered about the same baseline (matches plot_wavefront RMS
    # and the 1-D fan RMS).
    in_aperture_values = opd[mask]
    in_aperture_values = in_aperture_values[np.isfinite(in_aperture_values)]
    if in_aperture_values.size == 0:
        return centres, np.full(n_bins, np.nan)
    in_aperture_mean = float(in_aperture_values.mean())

    out = np.full(n_bins, np.nan, dtype=float)
    for i in range(n_bins):
        bin_mask = mask & (r_norm >= edges[i]) & (r_norm < edges[i + 1])
        if i == n_bins - 1:
            # Include the right endpoint in the last bin.
            bin_mask = mask & (r_norm >= edges[i]) & (r_norm <= edges[i + 1])
        values = opd[bin_mask]
        values = values[np.isfinite(values)]
        if values.size > 0:
            centered = values - in_aperture_mean
            out[i] = float(np.sqrt(np.mean(centered ** 2)))
    return centres, out


def _auto_n_bins(n_in_aperture: int, ceiling: int = 32) -> int:
    """Pick a sensible ``n_bins`` for :func:`_radial_rms_profile`.

    v4.15.5 (P3-NEW-F1-5): on tiny pupil grids (e.g. 16x16) a fixed
    32-bin radial profile produces a visibly fragmented line because
    11 of 32 bins are empty.  Clamp to ``min(ceiling,
    int(sqrt(N_in_aperture)) // 2)`` so the resolution scales with
    the available pixel count.  Always returns ``>= 1``.
    """
    if n_in_aperture <= 0:
        return 1
    candidate = int(np.sqrt(float(n_in_aperture))) // 2
    return max(1, min(int(ceiling), candidate))


def plot_opd_summary(
    opd_2d: np.ndarray,
    dx: float,
    *,
    dy: Optional[float] = None,
    aperture: Optional[np.ndarray] = None,
    wavelength: Optional[float] = None,
    py: Optional[np.ndarray] = None,
    opd_y: Optional[np.ndarray] = None,
    px: Optional[np.ndarray] = None,
    opd_x: Optional[np.ndarray] = None,
    units: str = 'waves',
    cmap: str = 'RdBu_r',
    show_stats: bool = True,
    title: Optional[str] = None,
    fig: Optional[Any] = None,
    radial_rms_n_bins: Any = 'auto',
) -> Tuple[Any, Tuple[Tuple[Any, Any], Tuple[Any, Any]]]:
    """Plot a 4-panel OPD summary: heatmap + radial RMS + 2 fans.

    Lays out a 2x2 grid:

    +-----------------------+----------------------+
    | (0, 0) 2-D OPD map    | (0, 1) Radial RMS    |
    +-----------------------+----------------------+
    | (1, 0) Tangential fan | (1, 1) Sagittal fan  |
    +-----------------------+----------------------+

    The heatmap panel delegates to :func:`plot_wavefront`; the fan
    panels delegate to the same internal renderer used by
    :func:`plot_opd_fan`.  When ``(py, opd_y, px, opd_x)`` are all
    supplied (e.g., from :func:`lumenairy.raytrace.opd_fan_data`) the
    fans are taken from those arrays directly -- preferred because
    the ray-trace pipeline already references the chief ray.  If the
    fan arrays are not supplied, the function falls back to the
    central row and column of ``opd_2d`` so the figure still
    populates for callers that only have the 2-D OPD.

    Parameters
    ----------
    opd_2d : ndarray, shape (Ny, Nx)
        2-D OPD map in METRES (same convention as
        :func:`plot_wavefront`).

        .. note::

           The input is in METRES regardless of the ``units`` kwarg.
           ``units`` controls only the DISPLAY conversion -- it does
           NOT alter the interpretation of ``opd_2d``.  v4.15.4
           docstring said "interpreted in the units system" which
           was misleading; v4.15.5 (P2-NEW-V2-3) corrects the
           wording.
    dx : float
        Pupil grid spacing in x [m].
    dy : float, optional
        Pupil grid spacing in y [m].  Defaults to ``dx``.
    aperture : ndarray bool, optional
        Boolean mask the same shape as ``opd_2d``.  Used both for
        the heatmap (passed through to :func:`plot_wavefront`) and
        for the radial-RMS binning (rays outside the mask are
        ignored).
    wavelength : float, optional
        Vacuum wavelength [m].  Required when ``units == 'waves'``.
    py, opd_y, px, opd_x : ndarray, optional
        Pre-computed tangential / sagittal fans IN METRES.  When
        all four are supplied they are rendered directly.  When any
        of them is ``None`` the function extracts the central row +
        column of ``opd_2d`` as a fallback.  If you are working
        directly from :func:`lumenairy.raytrace.opd_fan_data` (which
        returns WAVES) and want sub-pixel-accurate chief-ray
        referencing, prefer :func:`plot_opd_fan` with
        ``fan_units='waves'`` over this 2-D fallback.
    units : {'waves', 'nm', 'um', 'm'}, default 'waves'
        DISPLAY units for all panels (passed through to
        :func:`plot_wavefront` and to the fan unit conversion).
        The 2-D OPD is always interpreted in metres internally.
    cmap : str, default ``'RdBu_r'``
        Colormap for the 2-D heatmap panel.
    show_stats : bool, default True
        Overlay PV / RMS annotations on the heatmap and on each fan
        panel.  RMS is the centered RMS about the in-aperture mean
        (matches :func:`plot_wavefront`); PV is max - min over
        finite (in-aperture) pixels.
    title : str, optional
        Figure-level suptitle.
    fig : matplotlib Figure, optional
        Existing figure handle.  When supplied, four new subplots are
        added in a 2x2 grid.  Otherwise a new ``(12, 10)`` figure is
        created.
    radial_rms_n_bins : int or ``'auto'``, default ``'auto'``
        Number of radial bins in the (0, 1) profile panel.
        ``'auto'`` (v4.15.5 default) clamps to
        ``min(32, int(sqrt(N_in_aperture)) // 2)`` so the resolution
        scales with the in-aperture pixel count; a fixed integer
        overrides the auto-clamp.  Coarser grids look smoother;
        finer grids preserve the historic v4.15.4 behaviour.

    Returns
    -------
    fig : matplotlib Figure
    axes : tuple of tuples
        ``((ax_hm, ax_rms), (ax_y, ax_x))`` -- the 2x2 axes grid.

    Notes
    -----
    Central-row / column fallback (when explicit fans are omitted):
    the fallback uses ``(Nx - 1) // 2`` and ``(Ny - 1) // 2`` so the
    extracted index lines up with the same geometric centre that
    :func:`_radial_rms_profile` uses for ``(Nx - 1) / 2.0`` /
    ``(Ny - 1) / 2.0``.  For odd N the result is the unique central
    sample; for even N it picks the lower of the two centre-adjacent
    indices.  For sub-pixel-accurate chief-ray referencing, prefer
    explicit ``(py, opd_y, px, opd_x)`` from
    :func:`lumenairy.raytrace.opd_fan_data`.

    See Also
    --------
    plot_wavefront : 2-D OPD heatmap (used internally for the (0, 0)
        panel).
    plot_opd_fan : 2-panel OPD fan plot (the rendering logic for the
        (1, 0) and (1, 1) panels).
    lumenairy.raytrace.opd_fan_data : compute the fan inputs.

    Examples
    --------
    >>> import numpy as np
    >>> import matplotlib
    >>> matplotlib.use('Agg')
    >>> from lumenairy.analysis import plot_opd_summary
    >>> N = 64
    >>> x = (np.arange(N) - N / 2) / (N / 2)
    >>> X, Y = np.meshgrid(x, x)
    >>> ap = (X ** 2 + Y ** 2) <= 1.0
    >>> opd = 0.5 * (X ** 2 + Y ** 2)  # defocus, waves
    >>> fig, axes = plot_opd_summary(
    ...     opd, dx=1e-6, aperture=ap,
    ...     units='waves', wavelength=633e-9)  # doctest: +SKIP
    """
    _require_mpl()

    if opd_2d.ndim != 2:
        raise ValueError(
            f"plot_opd_summary: opd_2d must be 2-D; got shape "
            f"{opd_2d.shape!r}.")
    if dy is None:
        dy = dx

    scale, units_label = _resolve_opd_units(units, wavelength,
                                            fn_name='plot_opd_summary')

    # Decide whether to use supplied fans or extract from the 2-D OPD.
    fan_sources = (py, opd_y, px, opd_x)
    use_supplied_fans = all(a is not None for a in fan_sources)

    if use_supplied_fans:
        py_arr = np.asarray(py, dtype=float)
        opd_y_arr = np.asarray(opd_y, dtype=float)
        px_arr = np.asarray(px, dtype=float)
        opd_x_arr = np.asarray(opd_x, dtype=float)
    else:
        # v4.15.5 (P2-NEW-V2-5): align the central-row / column index
        # to ``(N - 1) // 2`` so it matches the geometric centre used
        # by ``_radial_rms_profile`` (``(N - 1) / 2.0``) on both odd
        # and even N.  Pre-v4.15.5 used ``N // 2`` which sat one
        # half-pixel right of centre on even N (a 3% offset for
        # N = 32); the new convention picks the lower of the two
        # centre-adjacent samples on even N, sub-pixel error <= 0.5
        # pixel either way.
        Ny, Nx = opd_2d.shape
        col_centre = (Nx - 1) // 2
        row_centre = (Ny - 1) // 2
        py_arr = (np.arange(Ny) - (Ny - 1) / 2.0) / max((Ny - 1) / 2.0, 1.0)
        px_arr = (np.arange(Nx) - (Nx - 1) / 2.0) / max((Nx - 1) / 2.0, 1.0)
        opd_y_arr = np.asarray(opd_2d, dtype=float)[:, col_centre]
        opd_x_arr = np.asarray(opd_2d, dtype=float)[row_centre, :]
        if aperture is not None:
            ap_arr = np.asarray(aperture, dtype=bool)
            opd_y_arr = np.where(ap_arr[:, col_centre], opd_y_arr, np.nan)
            opd_x_arr = np.where(ap_arr[row_centre, :], opd_x_arr, np.nan)

    # Build figure with 2x2 grid.
    if fig is None:
        fig, axarr = plt.subplots(2, 2, figsize=(12, 10))
        ax_hm, ax_rms = axarr[0, 0], axarr[0, 1]
        ax_y, ax_x = axarr[1, 0], axarr[1, 1]
    else:
        ax_hm = fig.add_subplot(2, 2, 1)
        ax_rms = fig.add_subplot(2, 2, 2)
        ax_y = fig.add_subplot(2, 2, 3)
        ax_x = fig.add_subplot(2, 2, 4)

    # Panel (0, 0): 2-D heatmap -- delegate to plot_wavefront.
    plot_wavefront(
        opd_2d, dx=dx, dy=dy,
        aperture=aperture,
        units=units,
        wavelength=wavelength,
        cmap=cmap,
        show_stats=show_stats,
        ax=ax_hm,
        fig=fig,
        title='OPD map',
    )

    # Panel (0, 1): radial RMS profile.
    # v4.15.5 (P3-NEW-F1-5): resolve ``radial_rms_n_bins`` -- auto-
    # clamp on tiny grids to avoid the fragmented-line UX failure.
    if isinstance(radial_rms_n_bins, str) and radial_rms_n_bins == 'auto':
        if aperture is not None:
            n_in_ap = int(np.count_nonzero(np.asarray(aperture, dtype=bool)))
        else:
            n_in_ap = int(np.count_nonzero(np.isfinite(opd_2d)))
        n_bins_eff = _auto_n_bins(n_in_ap, ceiling=32)
    else:
        n_bins_eff = int(radial_rms_n_bins)
        if n_bins_eff < 1:
            raise ValueError(
                f"plot_opd_summary: radial_rms_n_bins must be 'auto' "
                f"or a positive integer; got {radial_rms_n_bins!r}.")
    r_centres, rms_radial = _radial_rms_profile(
        opd_2d, dx, dy, aperture, n_bins=n_bins_eff)
    rms_disp = rms_radial * scale  # convert metres -> display units
    ax_rms.plot(r_centres, rms_disp, color='C0', lw=1.5)
    ax_rms.set_xlabel('Normalised pupil radius')
    ax_rms.set_ylabel(f'RMS OPD ({units_label})')
    ax_rms.set_title('Radial RMS profile')
    ax_rms.grid(alpha=0.3)
    ax_rms.set_xlim(0.0, 1.0)

    # Panels (1, 0) and (1, 1): fan plots.
    opd_y_disp = opd_y_arr * scale
    opd_x_disp = opd_x_arr * scale

    _render_opd_fan_panel(ax_y, py_arr, opd_y_disp, units_label,
                          'y-fan (tangential)', show_stats)
    _render_opd_fan_panel(ax_x, px_arr, opd_x_disp, units_label,
                          'x-fan (sagittal)', show_stats)

    if title:
        fig.suptitle(title)

    try:
        fig.tight_layout()
    except (ValueError, RuntimeError):
        pass

    return fig, ((ax_hm, ax_rms), (ax_y, ax_x))


# =============================================================================
# JONES PUPIL (polarization ray-trace exit-pupil Jones matrix)
# =============================================================================


def compute_jones_pupil(
    apply_fn: Callable[..., Any],
    N: int,
    dx: float,
    wavelength: float,
    dy: Optional[float] = None,
) -> Tuple[np.ndarray, float, float]:
    """Extract the full 2x2 Jones pupil from a polarization-capable system.

    Probes the system with two orthogonal input polarizations -- a pure
    x-polarized plane wave and a pure y-polarized plane wave -- and
    records each outgoing JonesField.  Stacked, they form the
    spatially-resolved 2x2 Jones matrix at the exit pupil:

        J[y, x] = [[Ex(x_input),  Ex(y_input)],
                   [Ey(x_input),  Ey(y_input)]]

    where ``x_input`` / ``y_input`` are the two probe polarizations.
    Rows are the output component; columns are the input polarization,
    matching the convention in standard polarization-ray-trace
    references.

    Parameters
    ----------
    apply_fn : callable
        Takes a :class:`polarization.JonesField` and applies the
        full optical system in place (or returns a new one).
        Typically ``lambda jf: jf.apply_real_lens(pres, wavelength)``.
    N : int
        Grid side length.
    dx : float
        Grid pitch [m].
    wavelength : float
        Vacuum wavelength [m].
    dy : float, optional
        Grid pitch in y [m].  Defaults to ``dx``.

    Returns
    -------
    J : ndarray complex, shape (N, N, 2, 2)
        Exit-pupil Jones matrix at every grid point.  Index order:
        ``J[row_out, col_in]``, i.e. ``J[..., 0, 0]`` is output-x from
        input-x, ``J[..., 0, 1]`` is output-x from input-y, etc.

    dx_out, dy_out : float
        Pitch of the returned array -- equal to ``dx`` / ``dy`` for
        a real-lens pipeline that preserves grid pitch.
    """
    from ..elements.polarization import JonesField

    if dy is None:
        dy = dx

    # Probe 1: x-polarized plane wave
    Ex1 = np.ones((N, N), dtype=np.complex128)
    Ey1 = np.zeros((N, N), dtype=np.complex128)
    jf1 = JonesField(Ex=Ex1, Ey=Ey1, dx=dx, dy=dy)
    out1 = apply_fn(jf1)
    if out1 is None:
        out1 = jf1

    # Probe 2: y-polarized plane wave
    Ex2 = np.zeros((N, N), dtype=np.complex128)
    Ey2 = np.ones((N, N), dtype=np.complex128)
    jf2 = JonesField(Ex=Ex2, Ey=Ey2, dx=dx, dy=dy)
    out2 = apply_fn(jf2)
    if out2 is None:
        out2 = jf2

    J = np.stack([
        np.stack([out1.Ex, out2.Ex], axis=-1),  # row 0: Ex(in=x), Ex(in=y)
        np.stack([out1.Ey, out2.Ey], axis=-1),  # row 1: Ey(in=x), Ey(in=y)
    ], axis=-2)  # shape (N, N, 2, 2)

    return J, dx, dy


def plot_jones_pupil(
    J: np.ndarray,
    dx: Optional[float] = None,
    dy: Optional[float] = None,
    unit: str = 'auto',
    show_amplitude: bool = True,
    show_phase: bool = True,
    mask_amplitude_threshold: float = 0.01,
    amp_scale: str = 'linear',
    phase_cmap: str = 'twilight',
    amp_cmap: str = 'inferno',
    figsize: Optional[Tuple[float, float]] = None,
    title: str = 'Jones pupil',
) -> Tuple[Any, Any]:
    """Plot the 2x2 Jones pupil as amplitude + phase spatial maps.

    Produces either a 2x2 grid (amplitude-only or phase-only) or a
    2x4 grid (both).  Each subplot shows the spatial variation of one
    Jones matrix element across the exit pupil, in the standard
    polarization-ray-trace convention:

    +---------------+---------------+
    | J_xx (out=x,  | J_xy (out=x,  |
    |   in=x)       |   in=y)       |
    +---------------+---------------+
    | J_yx (out=y,  | J_yy (out=y,  |
    |   in=x)       |   in=y)       |
    +---------------+---------------+

    Parameters
    ----------
    J : ndarray, shape (Ny, Nx, 2, 2) complex
        Jones pupil array.  Can be produced by :func:`compute_jones_pupil`
        or built manually from two JonesFields.
    dx, dy : float, optional
        Grid pitch [m].  If None, axes are shown in pixels.
    unit : str
        Axis-unit selector passed to :func:`_auto_extent`.
    show_amplitude : bool, default True
        Include the four amplitude subplots ``|J_ij|``.
    show_phase : bool, default True
        Include the four phase subplots ``arg(J_ij)``.
    mask_amplitude_threshold : float, default 0.01
        Fraction of max |J| below which phase is not drawn (those
        pixels are shown as neutral grey).  Prevents phase noise
        from dominating the colour scale outside the illuminated
        region.
    amp_scale : {'linear', 'log'}, default 'linear'
        Amplitude colour scaling.
    phase_cmap : str
        Matplotlib colormap for phase (``'twilight'`` / ``'hsv'`` /
        ``'twilight_shifted'`` recommended for cyclic data).
    amp_cmap : str
        Colormap for amplitude.
    figsize : tuple, optional
        Figure size.  Defaults adapt to ``show_amplitude`` /
        ``show_phase``.
    title : str
        Figure suptitle.

    Returns
    -------
    fig, axes
    """
    _require_mpl()

    if J.ndim != 4 or J.shape[-2:] != (2, 2):
        raise ValueError(
            f"plot_jones_pupil: expected J of shape (Ny, Nx, 2, 2), "
            f"got {J.shape}")

    Ny, Nx = J.shape[:2]

    if dx is not None:
        extent, unit_label, _ = _auto_extent(Nx, dx, unit)
        if dy is not None:
            ext_y, _, _ = _auto_extent(Ny, dy, unit_label)
        else:
            ext_y = extent
        full_extent = (extent[0], extent[1], ext_y[2], ext_y[3])
    else:
        full_extent = None
        unit_label = 'pixel'

    if not (show_amplitude or show_phase):
        raise ValueError(
            "plot_jones_pupil: at least one of show_amplitude / "
            "show_phase must be True.")

    labels = [['J_xx  (out=x, in=x)', 'J_xy  (out=x, in=y)'],
              ['J_yx  (out=y, in=x)', 'J_yy  (out=y, in=y)']]

    if show_amplitude and show_phase:
        ncols = 4
        fs = figsize or (16, 8)
    else:
        ncols = 2
        fs = figsize or (9, 8)
    fig, axes = plt.subplots(2, ncols, figsize=fs)
    if axes.ndim == 1:
        axes = axes[None, :]

    amp = np.abs(J)
    amp_max = float(amp.max()) if amp.max() > 0 else 1.0
    # Phase mask: only show phase where amplitude exceeds threshold.
    mask = amp > mask_amplitude_threshold * amp_max

    col_offset = 0
    if show_amplitude:
        vmax_amp = amp_max
        vmin_amp = (1e-6 * vmax_amp) if amp_scale == 'log' else 0.0
        for r in range(2):
            for c in range(2):
                ax = axes[r, col_offset + c]
                if amp_scale == 'log':
                    from matplotlib.colors import LogNorm
                    im = ax.imshow(amp[..., r, c] + 1e-30,
                                   extent=full_extent, origin='lower',
                                   cmap=amp_cmap,
                                   norm=LogNorm(vmin=vmin_amp,
                                                vmax=vmax_amp),
                                   aspect='equal')
                else:
                    im = ax.imshow(amp[..., r, c],
                                   extent=full_extent, origin='lower',
                                   cmap=amp_cmap,
                                   vmin=vmin_amp, vmax=vmax_amp,
                                   aspect='equal')
                fig.colorbar(im, ax=ax, shrink=0.75)
                ax.set_title(f'|{labels[r][c]}|')
                if full_extent is not None:
                    ax.set_xlabel(f'x [{unit_label}]')
                    ax.set_ylabel(f'y [{unit_label}]')
        col_offset = 2

    if show_phase:
        phase = np.angle(J)
        for r in range(2):
            for c in range(2):
                ax = axes[r, col_offset + c]
                ph = np.where(mask[..., r, c], phase[..., r, c], np.nan)
                im = ax.imshow(ph, extent=full_extent, origin='lower',
                               cmap=phase_cmap, vmin=-np.pi, vmax=np.pi,
                               aspect='equal')
                cbar = fig.colorbar(im, ax=ax, shrink=0.75,
                                    ticks=[-np.pi, -np.pi/2, 0,
                                           np.pi/2, np.pi])
                cbar.ax.set_yticklabels(['-π', '-π/2', '0', 'π/2', 'π'])
                ax.set_title(f'arg({labels[r][c]})')
                if full_extent is not None:
                    ax.set_xlabel(f'x [{unit_label}]')
                    ax.set_ylabel(f'y [{unit_label}]')

    fig.suptitle(title, fontsize=13, fontweight='bold')
    fig.tight_layout()
    return fig, axes


# =========================================================================
# Lens-layout 2-D cross section (H.4 4.7)
# =========================================================================

# Measured envelope for the S5.3 runaway-focus guard below
# (AUDIT_PLOT_LENS_LAYOUT_RAY_OVERLAY_2026_08_19 S5.3, remeasured
# 2026-08-22 and again 2026-09-12 on this build).
# ``|image_z| / max(track, aperture, |efl|)`` over every in-tree
# prescription, at the infinite conjugate:
#
#   LA1050-C 0.9729   LA1509-C 0.9762   LA1301-C 0.9910
#   AC254-050-C 0.8664   AC254-100-C 0.9508   AC254-200-C 0.9805
#   f/1 biconvex 0.8928   f/40 plano-convex 0.9995   f/100 0.9998
#
# The 2026-09-12 re-measurement is of the SIX CATALOGUE rows only, after
# AUDIT_ADVERSARIAL_EXHAUSTIVE_2026_09_11 corrected the ``LA1509-C``
# radius (R1 103.29 -> 51.5 mm, EFL 199 -> 99.65 mm, see
# io/prescriptions_builders.py): that row moves 0.9883 -> 0.9762 and the
# other five drift by <= 0.0013.  The three synthetic rows carry their
# 2026-08-22 values (a reconstruction of those fixtures measures
# 0.8910 / 0.9980 / 0.9992, the same envelope).  Max over the census
# 0.9992, so the bar below is untouched.
#
# i.e. every focusing system sits at or below 1.0, because for an
# infinite conjugate the ratio reduces to |A| (the ABCD ray-height
# magnification) whenever |efl| dominates the scale.  The runaway shape
# S5.3 describes -- a near-afocal system fed collimated -- is exactly
# |A| >> 1, and is unbounded above.  A bar at 10 therefore sits a full
# decade above the measured sane envelope with the real signal decades
# further up.
#
# NOTE (deviation from the audit, deliberate): S5.3 proposed comparing
# against the TRACK LENGTH alone at the same 10x.  That was remeasured
# and REJECTED -- ``|image_z| / track`` is 74.8 for a stock LA1301-C and
# 24.3 for an LA1050-C, so a 10x-of-track bar fires on ordinary catalog
# singlets purely because they are thin.  The track length is kept in
# the scale (a long relay must not be flagged either) but it is the
# MAX against the aperture and the focal length that carries the bar.
_LAYOUT_FOCUS_RUNAWAY_RATIO = 10.0

# s1-layout: a surface with no ``semi_diameter`` of its own is drawn to its
# loader aperture record (a circular clear / floating aperture radius, or a
# rectangular / elliptical aperture's half-width in y, the meridional plane)
# before the single fallback value is used.
_LAYOUT_APERTURE_KEYS = (
    'clear_aperture_radius_m', 'floating_aperture_radius_m',
    'rectangular_aperture_half_width_y_m',
    'elliptical_aperture_half_width_y_m',
)


# The failures ``plot_lens_layout`` turns into a warning (and draws the
# elements without the ray overlay / image plane): what the paraxial solve
# and the tracer raise for a prescription they cannot evaluate -- above all
# a glass missing from the registry (ValueError).  Anything else is a bug and
# propagates.
_LAYOUT_OVERLAY_FAILURES = (ValueError, ZeroDivisionError,
                            FloatingPointError, np.linalg.LinAlgError)


def _layout_overlay_skip_message(what, exc):
    """The warning ``plot_lens_layout`` emits when it cannot draw ``what``
    -- naming a missing glass in plain words, else the exception."""
    import re
    m = re.search(r"Glass '([^']+)' not in registry", str(exc))
    if m:
        return (f"plot_lens_layout: glass {m.group(1)} is not in the glass "
                f"registry: no {what} drawn (add it to "
                f"lumenairy.glass.GLASS_REGISTRY to trace the system).")
    return (f"plot_lens_layout: no {what} drawn -- "
            f"{type(exc).__name__}: {exc}")


def _layout_surface_labels(prescription, n):
    """``(labels, after_mirror)`` for the ``n`` drawn (lens-only) surfaces:
    ``'SURF k'`` (the Zemax surface number) when the prescription's
    ``'elements'`` carry it for every drawn surface, else ``'drawn surface
    i'`` -- never a bare index a reader could take for a Zemax number.
    ``after_mirror[i]`` is True for a surface on the path after an undrawn
    mirror (it is then drawn where the lens-only thicknesses put it)."""
    elems = [e for e in (prescription.get('elements') or [])
             if isinstance(e, dict)]
    refr = [e for e in elems if e.get('element_type') == 'surface']
    mirrors = [e.get('surf_num') for e in elems
               if e.get('element_type') == 'mirror'
               and e.get('surf_num') is not None]
    if len(refr) == n and all(e.get('surf_num') is not None for e in refr):
        nums = [int(e['surf_num']) for e in refr]
        labels = [f'SURF {k}' for k in nums]
        first_m = min(mirrors) if mirrors else None
        after = [first_m is not None and k > first_m for k in nums]
    else:
        labels = [f'drawn surface {i}' for i in range(n)]
        after = [False] * n
    return labels, after


def _layout_not_drawn_notes(prescription, overlay=False, stale=False):
    """What ``plot_lens_layout`` cannot show for this prescription (review
    C2): mirrors, decentred / tilted surfaces (drawn centred on one axis), an
    off-axis source (drawn on the axis).  Empty for a centred, unfolded,
    refracting system."""
    notes = []
    elems = prescription.get('elements') or []
    mirrors = [e.get('surf_num') for e in elems
               if isinstance(e, dict) and e.get('element_type') == 'mirror']
    if mirrors:
        notes.append(f"{len(mirrors)} mirror(s) (SURF "
                     f"{', '.join(str(m) for m in mirrors)}) are not drawn; "
                     f"the refracting surfaces are drawn unfolded on one "
                     f"axis, the elements after a mirror where the unfolded "
                     f"path puts them (a return pass runs back over the "
                     f"forward one)")
    cbs = [cb.get('surf_num') for cb in (prescription.get('coord_breaks')
                                          or [])
           if isinstance(cb, dict) and not cb.get('expressed_by')
           and any(float(cb.get(k) or 0.0) for k in (
               'decenter_x_m', 'decenter_y_m', 'tilt_x_deg', 'tilt_y_deg'))]
    if cbs:
        notes.append(f"coordinate breaks with a decenter or tilt (SURF "
                     f"{', '.join(str(c) for c in cbs)}) are not drawn: the "
                     f"surfaces after them are drawn centred")
    lens_dt = [r.get('surf_num') for r in
               (prescription.get('ignored_lens_decenter_tilt') or [])
               if isinstance(r, dict)]
    if lens_dt:
        notes.append(f"decentred / tilted lens surface(s) (SURF "
                     f"{', '.join(str(n) for n in lens_dt)}) are drawn "
                     f"centred")
    # a stale offset (surfaces changed after loading) is not this system's
    if overlay:
        dif = [d.get('surf_num') for d in (prescription.get('diffractives')
                                            or []) if isinstance(d, dict)]
        ign = sorted({str(sf.get('ignored_surface_type'))
                      for sf in (prescription.get('surfaces') or [])
                      if isinstance(sf, dict)
                      and sf.get('ignored_surface_type')})
        if dif or ign:
            what = []
            if dif:
                what.append(f"the grating orders of DGRATING SURF "
                            f"{', '.join(str(d) for d in dif)}")
            if ign:
                what.append(f"the diffractive / phase terms of the "
                            f"{', '.join(ign)} surface(s) drawn as their "
                            f"base conic")
            notes.append(f"the rays and the image plane ignore "
                         f"{' and '.join(what)}: they are the undiffracted "
                         f"refractive path, not the real ray paths")
    off = None if stale else prescription.get('object_offset_m')
    try:
        ox, oy = (float(off[0]), float(off[1])) if off is not None else (0, 0)
    except (TypeError, ValueError, IndexError):
        ox = oy = 0.0
    if ox or oy:
        notes.append(f"the off-axis source at (x, y) = ({ox * 1e3:+.3f}, "
                     f"{oy * 1e3:+.3f}) mm is drawn on the axis")
    return notes


def _layout_surface_half_height(ps, surf, fallback):
    """The half-height [m] ``plot_lens_layout`` draws one surface to: the
    prescription surface's own ``semi_diameter``, else its aperture record
    (``_LAYOUT_APERTURE_KEYS``), else the traced Surface's semi-diameter
    when finite (an ``'elements'`` aperture), else ``fallback``."""
    for key in ('semi_diameter',) + _LAYOUT_APERTURE_KEYS:
        try:
            v = float(ps.get(key))
        except (TypeError, ValueError):
            continue
        if np.isfinite(v) and v > 0.0:
            return v
    v = getattr(surf, 'semi_diameter', None)
    try:
        v = float(v)
    except (TypeError, ValueError):
        v = np.inf
    if np.isfinite(v) and v > 0.0:
        return v
    return float(fallback)


def _layout_object_conjugate(prescription, stale=False):
    """Object-to-first-vertex distance [m] for ``plot_lens_layout``; 0.0
    means an object at infinity.

    A loaded ``.zmx`` carries the TRUE conjugate in
    ``object_to_first_vertex_m`` / ``object_at_infinity`` (its
    ``object_distance`` is the legacy launch plane, which differs when the
    stop lies in front of the first lens); it is read through the same
    helper as ``field_of_view`` / ``eval_image_plane_wfe``, so an edited or
    inconsistent key is refused, and a virtual object (negative) or an
    object at the first vertex (0) from those keys is refused too.
    Without them: the legacy ``object_distance``, where 0.0 / missing /
    non-finite / negative all mean "object at infinity" (unchanged).
    ``stale``: the loader's object keys no longer describe this surface list
    (cut / reordered / reversed after loading) -- no object (0.0)."""
    if stale:
        return 0.0
    if (prescription.get('object_to_first_vertex_m') is not None
            or prescription.get('object_at_infinity') is not None):
        from ..raytrace.paraxial import _object_conjugate
        v = _object_conjugate(prescription, 'plot_lens_layout')
        if v is None or not np.isfinite(float(v)):
            return 0.0
        v = float(v)
        if v <= 0.0:
            raise ValueError(
                f"plot_lens_layout: the object conjugate "
                f"(object_to_first_vertex_m) is {v!r} m -- "
                + ("an object at the first vertex" if v == 0.0
                   else "a virtual object")
                + ", not supported by plot_lens_layout.  Give a real "
                  "object distance (> 0), or set object_at_infinity True "
                  "with inf.")
        return v
    obj_d = prescription.get('object_distance', 0.0)
    try:
        obj_d = float(obj_d) if obj_d is not None else 0.0
    except (TypeError, ValueError):
        obj_d = 0.0
    if not np.isfinite(obj_d) or obj_d <= 0.0:
        obj_d = 0.0
    return obj_d


def _layout_finite_conjugate_image_distance(surfaces, wavelength, obj_d):
    """Paraxial image distance from the last vertex for a FINITE object.

    ``find_paraxial_focus`` returns the BFL, which is the
    infinite-conjugate special case.  For an object ``obj_d`` metres in
    front of the first vertex the conjugate must be solved at the
    principal planes with the terminal indices threaded, because
    ``efl`` is the REDUCED focal length while ``u``/``v`` are geometric
    distances:

        n_obj / u_pp  +  n_img / v_pp  =  1 / efl

    This is the same derivation ``analysis.image_plane_wfe`` uses (see
    its W4c note, which pins it against an exact real-ray oracle to
    <= 5.3e-12 on immersed object and image spaces alike); it is
    reproduced here rather than imported so the layout renderer keeps no
    dependency on the WFE stack.
    """
    from ..raytrace.seidel import (
        _image_space_index,
        _object_space_index,
        first_order_data,
    )

    fod = first_order_data(surfaces, wavelength)
    if not np.isfinite(fod.efl) or fod.efl == 0.0:
        raise ValueError('degenerate EFL; no finite conjugate')
    u_pp = float(obj_d) + fod.pp_object_z
    if u_pp == 0.0:
        raise ValueError('object at the object principal plane')
    n_obj_g = _object_space_index(surfaces, wavelength)
    n_img_g = _image_space_index(surfaces, wavelength)
    denom = (1.0 / fod.efl) - (n_obj_g / u_pp)
    if denom == 0.0:
        raise ValueError('object at the front focal plane; image at infinity')
    return float(n_img_g / denom + fod.pp_image_z)


def _layout_finite_object_fan(semi_aperture, n_rays, field_angle,
                              wavelength, obj_d):
    """Build a fan DIVERGING from a finite object point.

    ``make_fan`` launches a collimated fan (object at infinity).  With a
    finite object the layout's rays must leave a single object point at
    ``z = -obj_d`` and fill the aperture, with the field angle setting
    the object HEIGHT (``y_obj = -obj_d * tan(theta)``) so the ray
    through the first vertex still makes ``theta`` with the axis.

    Built in the y-z plane, matching ``make_fan``'s own convention --
    see the fan-plane note in :func:`plot_lens_layout`.
    """
    from ..raytrace.trace import _make_bundle

    y_obj = -float(obj_d) * np.tan(float(field_angle))
    y_pupil = np.linspace(-1.0, 1.0, int(n_rays)) * float(semi_aperture)
    dy = y_pupil - y_obj
    dz = float(obj_d)
    norm = np.sqrt(dy ** 2 + dz ** 2)
    bundle = _make_bundle(
        x=np.zeros(int(n_rays)),
        y=np.full(int(n_rays), y_obj),
        L=np.zeros(int(n_rays)),
        M=dy / norm,
        wavelength=wavelength,
    )
    bundle.z = np.full(int(n_rays), -float(obj_d), dtype=np.float64)
    return bundle


def plot_lens_layout(
    prescription: Dict[str, Any],
    *,
    ax: Optional[Any] = None,
    wavelength: Optional[float] = None,
    show_rays: bool = True,
    n_field_angles: int = 3,
    max_field_deg: float = 0.0,
    rays_per_fan: int = 5,
    semi_diameter: Optional[float] = None,
    show_optical_axis: bool = True,
    show_image_plane: bool = True,
    title: Optional[str] = None,
    renormalize: Optional[str] = None,
    sphere_normal: Optional[str] = None,
) -> Tuple[Any, Any]:
    """Draw a 2-D cross-section of a lens prescription.

    Standalone script/notebook equivalent of the GUI's
    ``Layout2DView`` widget: each refracting surface is drawn as the
    sag curve over the clear aperture, glass regions are shaded, and
    (optionally) chief + marginal rays are traced through the system
    using :func:`lumenairy.raytrace.trace`.

    Parameters
    ----------
    prescription : dict
        Prescription dict (``surfaces``, ``thicknesses``,
        ``aperture_diameter`` ...) as accepted by
        :func:`apply_real_lens` and the raytrace.
    ax : matplotlib Axes, optional
        Where to draw.  A new figure is created if ``None``.
    wavelength : float, optional
        Wavelength [m] used for ray tracing.  Defaults to
        ``prescription.get('wavelength', 1.31e-6)``.
    show_rays : bool, default True
        Trace and overlay rays for ``n_field_angles`` field positions
        from on-axis to ``max_field_deg`` degrees.
    n_field_angles : int, default 3
        Number of field-angle ray fans to draw (on-axis + N-1
        off-axis).
    max_field_deg : float, default 0.0
        Maximum field half-angle [deg] for the off-axis fans.
        Ignored when ``n_field_angles == 1`` or ``show_rays`` is
        False.
    rays_per_fan : int, default 5
        Rays per field-angle fan, including the chief ray.  The fans are
        traced with :func:`lumenairy.raytrace.trace` through the refracting
        surfaces of :func:`lumenairy.raytrace.surfaces_from_prescription`
        only: they apply no
        grating orders (a DGRATING / ``prescription['diffractives']``) and
        no diffractive-lens phase, so a design with a DOE or a hybrid
        surface shows the undiffracted geometric path.
    semi_diameter : float, optional
        Override for the per-surface clear-aperture half-height [m]: when
        given, every surface is drawn to it (and the fans fill it).  By
        default each surface is drawn over ITS OWN clear aperture -- the
        prescription surface's ``semi_diameter``, else its loader aperture
        record (``clear_aperture_radius_m``, ``floating_aperture_radius_m``
        or the y half-width of a rectangular / elliptical aperture), and
        only failing those the single fallback (``aperture_diameter / 2``,
        else the largest per-surface semi-diameter), which is also the
        fans' semi-aperture.  The two surfaces of one glass element are
        joined by a flat step from the smaller surface's rim out to the
        larger semi-diameter, and an edge line between the two rims.  A
        surface with air on both sides (a dummy plane, the stop plane, a
        grating in air) bounds no glass and is drawn as a light dashed
        line, so it does not read as a glass edge.
    show_optical_axis : bool, default True
    show_image_plane : bool, default True
    title : str, optional
    renormalize : ``None`` (default) | ``'exit'`` | ``'surface'``
        Forwarded verbatim to the internal :func:`trace` call -- WP-C2's
        way back, one keyword per flipped default.  ``None`` means
        "whatever the library's default is", so an unkeyworded call is
        unchanged and no call site pins today's default.
    sphere_normal : ``None`` (default) | ``'analytic'`` | ``'generic'``
        Forwarded verbatim to the same call.  Pass
        ``renormalize='surface'`` and ``sphere_normal='generic'`` together
        for the arithmetic this entry point produced before WP-C2 moved
        the two tracer defaults -- byte-identical, pinned archive to
        archive.

    Returns
    -------
    fig : matplotlib Figure
    ax : matplotlib Axes

    Warns
    -----
    UserWarning
        When the derived paraxial image plane sits more than
        ``10x`` the system's own scale
        (``max(track length, aperture, |efl|)``) from the last vertex.
        A near-afocal system fed collimated has no usable image plane,
        and autoscaling to the runaway focus draws the whole lens stack
        as a line at the origin.  Pass ``show_image_plane=False,
        show_rays=False`` -- or a finite ``object_distance`` -- for a
        readable panel.

    Notes
    -----
    The drawing is the **y-z section** (the meridional plane, matching
    :func:`lumenairy.raytrace.make_fan`): the vertical axis is ``y``
    (labelled so), and a rectangular or elliptical aperture is drawn to
    its y half-width.  It shows the refracting surfaces only, centred and
    unfolded on one axis: mirrors are NOT drawn (a prescription of mirrors
    only raises), a decentred or tilted surface is drawn centred, and an
    off-axis source (``object_offset_m``) is drawn on the axis -- one
    warning lists whichever of these applies to the prescription.  Use
    the GUI's Layout3DView for folded systems.  Impossible geometry (glass
    whose rim sags exceed its centre thickness, a semi-diameter beyond
    the height where the sag is defined) is still drawn, with a warning
    naming the surface and the two numbers -- except on the path after an
    undrawn mirror, where a return pass is drawn back over the forward one
    (the unfolded note says so) and no crossing is reported.  Every warning
    names a surface by its Zemax number (``SURF k``) when the
    prescription's ``'elements'`` carry it, else as ``drawn surface n``.
    The ray fans trace refraction only: when the prescription carries
    diffractive content (``'diffractives'``, or surfaces imported as their
    base conic under ``ignore_surface_types``) the "not shown" warning says
    the rays and the image plane ignore it, and when every off-axis ray of
    a fan is vignetted a warning names the surface that stops them, so a
    single drawn ray is not read as the beam.

    The ray overlay's ``y`` on the vertical axis is the ray's ``y``.  This coupling is load-bearing and pinned by
    ``tests/unit/test_plot_lens_layout_ray_overlay.py``; see
    ``docs/audits/AUDIT_PLOT_LENS_LAYOUT_RAY_OVERLAY_2026_08_19.md``.

    **Object conjugate.**  A loaded ``.zmx`` carries the true conjugate
    in ``object_to_first_vertex_m`` / ``object_at_infinity``; when present
    they are used (an edited ``object_distance``, inconsistent keys, a
    virtual object or an object at the first vertex are refused, as in
    :func:`field_of_view`).  When those keys are STALE -- the surfaces were
    cut, reordered or reversed after loading (``as_loaded_surfaces`` no
    longer matches) -- the elements are drawn with no object plane and an
    object at infinity, and one warning says so.  Otherwise ``prescription['object_distance']``
    is honoured when it is finite and ``> 0``.  For a finite object the
    object plane is drawn at ``z = -distance`` (labelled ``object``), the
    fans are launched diverging from an object point there (the field
    angle then sets the object *height*), and the image plane is the
    finite conjugate solved at the principal planes rather than the BFL.
    An object at infinity -- or a missing, zero, ``None``, non-finite or
    negative ``object_distance`` without the conjugate keys -- keeps the
    historical infinite-conjugate behaviour (collimated fans launched at
    the first vertex, image plane at
    :func:`lumenairy.raytrace.find_paraxial_focus`, no object plane).

    **Units (P3).**  Both axes are in metres, per the library's SI
    convention.  Relabelling them to mm without rescaling the data puts
    a factor-1000 error on the figure.  Leave the data in metres and
    attach a tick formatter instead::

        from matplotlib.ticker import FuncFormatter
        mm = FuncFormatter(lambda v, p: '%.4g' % (v * 1e3))
        ax.xaxis.set_major_formatter(mm)
        ax.yaxis.set_major_formatter(mm)
        ax.set_xlabel('z [mm]'); ax.set_ylabel('h [mm]')

    **Aspect / zoom (P3).**  This function ends with
    ``ax.set_aspect('equal', adjustable='datalim')``, which is the right
    default for a layout (a ~215 mm track against ~26 mm of aperture
    must not be stretched).  It does, however, mean a later
    ``ax.set_xlim(...)`` by the caller is silently discarded -- with
    only a matplotlib console message, ``Ignoring fixed x limits to
    fulfill fixed data aspect``.  To zoom into the tail, release the
    aspect first::

        fig, ax = plot_lens_layout(rx)
        ax.set_aspect('auto')
        ax.set_xlim(z0, z1)
    """
    _require_mpl()
    import warnings

    from ..elements.lenses import surface_sag_general
    from ..raytrace import (
        find_paraxial_focus,
        make_fan,
        surfaces_from_prescription,
        system_abcd,
        trace,
    )
    from ..raytrace.trace import _way_back_kwargs

    if ax is None:
        fig, ax = plt.subplots(figsize=(10, 4))
    else:
        fig = ax.figure

    if wavelength is None:
        wavelength = prescription.get('wavelength', 1.31e-6)

    if not prescription.get('surfaces') and any(
            isinstance(e, dict) and e.get('element_type') == 'mirror'
            for e in (prescription.get('elements') or [])):
        raise ValueError(
            "plot_lens_layout draws refracting surfaces only and does not "
            "draw mirrors: this prescription has no refracting surface (its "
            "elements are mirrors).")
    surfaces = surfaces_from_prescription(prescription)
    thicknesses = prescription.get('thicknesses', [])
    # s1-layout R1: a copy cut / reordered / reversed after loading still
    # carries the loaded system's object keys -- say so once, draw no object
    from ..raytrace.paraxial import _stale_conjugate_message
    _stale = _stale_conjugate_message(prescription, 'plot_lens_layout')
    if _stale:
        warnings.warn(
            _stale + '  No object plane drawn; the fans and the image plane '
            'are those of an object at infinity.', UserWarning, stacklevel=2)
    _notes = _layout_not_drawn_notes(
        prescription, overlay=bool(show_rays or show_image_plane), stale=bool(_stale))
    if _notes:
        warnings.warn(
            'plot_lens_layout: drawn as a centred, unfolded y-z section -- '
            + '; '.join(_notes) + '.', UserWarning, stacklevel=2)
    p_surfs = prescription.get('surfaces') or []
    # ONE value for the ray fans' semi-aperture (and the drawing fallback
    # for a surface with no aperture of its own): the keyword, else
    # aperture_diameter / 2, else the largest per-surface semi-diameter.
    # Each SURFACE is drawn over its own clear aperture (s1-layout: one
    # shared half-height drew small, strongly curved surfaces far past
    # their rims and through the next element); the keyword, when given,
    # still overrides every surface.
    if semi_diameter is None:
        ap = prescription.get('aperture_diameter')
        if ap is not None:
            fan_semi = float(ap) / 2.0
        else:
            sds = [float(s.semi_diameter) for s in surfaces
                   if np.isfinite(s.semi_diameter)]
            fan_semi = max(sds) if sds else 5e-3
        draw_sd = [_layout_surface_half_height(
            p_surfs[i] if i < len(p_surfs) else {}, s, fan_semi)
            for i, s in enumerate(surfaces)]
    else:
        fan_semi = float(semi_diameter)
        draw_sd = [fan_semi] * len(surfaces)
    semi_diameter = fan_semi

    z_vertex = [0.0]
    for t in thicknesses:
        z_vertex.append(z_vertex[-1] + float(t))
    track_length = float(z_vertex[-1] - z_vertex[0])

    # S5.3 / s1-layout: the object conjugate -- the TRUE one
    # (object_to_first_vertex_m / object_at_infinity) when the prescription
    # carries it, else the legacy object_distance (0.0 / missing /
    # non-finite / negative all mean "object at infinity").
    obj_d = _layout_object_conjugate(prescription, stale=bool(_stale))

    _labels, _after_mirror = _layout_surface_labels(prescription,
                                                    len(surfaces))
    surf_curves = []
    for i, s in enumerate(surfaces):
        h = np.linspace(-draw_sd[i], draw_sd[i], 81)
        sag = surface_sag_general(
            h ** 2, s.radius, s.conic, s.aspheric_coeffs)
        z_curve = z_vertex[i] + sag
        surf_curves.append((z_curve, h))
        if not np.all(np.isfinite(sag)):
            # the conic base sag is defined for (1 + k) c^2 h^2 <= 1
            r_i, k_i = float(s.radius), float(s.conic or 0.0)
            if np.isfinite(r_i) and r_i != 0.0 and 1.0 + k_i > 0.0:
                h_ok = abs(r_i) / np.sqrt(1.0 + k_i)
            else:
                ok = np.abs(h[np.isfinite(sag)])
                h_ok = float(np.max(ok)) if ok.size else 0.0
            warnings.warn(
                f"plot_lens_layout: {_labels[i]} (R = "
                f"{float(s.radius) * 1e3:.4g} mm): its semi-diameter "
                f"{draw_sd[i] * 1e3:.4g} mm exceeds the height where the "
                f"sag is defined ({h_ok * 1e3:.4g} mm) -- impossible "
                f"geometry; the curve is drawn only up to there.",
                UserWarning, stacklevel=2)
        # a surface with air on BOTH sides (a dummy plane, the stop plane,
        # a grating in air) bounds no glass: light and dashed, so it cannot
        # read as a glass edge
        air_air = all((g or 'air').lower() == 'air' for g in (
            getattr(s, 'glass_before', None), getattr(s, 'glass_after', None)))
        if air_air:
            ax.plot(z_curve, h, color='#8fa3bf', lw=0.8, ls='--',
                    gid=f'surface_{i}')
        else:
            ax.plot(z_curve, h, color='#1f3a73', lw=1.2,
                    gid=f'surface_{i}')

    # Glass shading between adjacent surfaces.  The two surfaces of one
    # element are joined at their rims: the smaller one is extended by a
    # flat step (perpendicular to the axis, at its rim sag) out to the
    # larger semi-diameter, and an edge line joins the two at that height.
    for i in range(len(surfaces) - 1):
        glass_in = (surfaces[i].glass_after or '').lower()
        if glass_in in ('', 'air', None):
            continue
        z_i, h_i = surf_curves[i]
        z_ip1, h_ip1 = surf_curves[i + 1]
        a, b = draw_sd[i], draw_sd[i + 1]
        e = max(a, b)
        # impossible geometry: the back surface in front of the front one
        # somewhere inside the common aperture (rim sags exceed the centre
        # thickness)
        hc = np.linspace(0.0, min(a, b), 81)
        with np.errstate(invalid='ignore'):
            tz = (z_vertex[i + 1] - z_vertex[i]
                  + surface_sag_general(hc ** 2, surfaces[i + 1].radius,
                                        surfaces[i + 1].conic,
                                        surfaces[i + 1].aspheric_coeffs)
                  - surface_sag_general(hc ** 2, surfaces[i].radius,
                                        surfaces[i].conic,
                                        surfaces[i].aspheric_coeffs))
        # not after an undrawn mirror: a return pass is drawn backwards
        # over the forward one (the unfolded note says so) -- not an
        # impossible lens
        if (not (_after_mirror[i] or _after_mirror[i + 1])
                and np.any(tz[np.isfinite(tz)] < 0.0)):
            k = int(np.nanargmin(tz))
            warnings.warn(
                f"plot_lens_layout: the glass between {_labels[i]} and "
                f"{_labels[i + 1]} ({surfaces[i].glass_after}) is "
                f"{tz[k] * 1e3:.4g} mm thick at h = {hc[k] * 1e3:.4g} mm "
                f"(centre thickness {(z_vertex[i + 1] - z_vertex[i]) * 1e3:.4g}"
                f" mm) -- impossible geometry; the drawn glass crosses "
                f"itself.", UserWarning, stacklevel=2)
        zi_rim, zj_rim = float(z_i[-1]), float(z_ip1[-1])
        top = [(zi_rim, a)]
        if a < e:
            top.append((zi_rim, e))
        if b < e:
            top.append((zj_rim, e))
        top.append((zj_rim, b))
        bottom = [(z, -hh) for z, hh in reversed(top)]
        z_poly = np.concatenate([z_i, [p[0] for p in top[1:-1]],
                                 z_ip1[::-1], [p[0] for p in bottom[1:-1]]])
        h_poly = np.concatenate([h_i, [p[1] for p in top[1:-1]],
                                 h_ip1[::-1], [p[1] for p in bottom[1:-1]]])
        for patch in ax.fill(z_poly, h_poly, color='#a8c8e5', alpha=0.4,
                             edgecolor='none'):
            patch.set_gid(f'glass_{i}')
        for side in (top, bottom):
            ax.plot([p[0] for p in side], [p[1] for p in side],
                    color='#1f3a73', lw=1.2, gid=f'edge_{i}')

    if obj_d > 0.0:
        h_obj = max(draw_sd) if draw_sd else semi_diameter
        ax.plot([-obj_d, -obj_d], [-h_obj, h_obj], color='#2e7d32',
                lw=1.0, ls='-.', gid='object_plane')
        ax.text(-obj_d, 1.05 * h_obj, 'object', ha='center', va='bottom',
                fontsize=8, color='#2e7d32')

    if show_optical_axis:
        ax.axhline(0.0, color='gray', lw=0.5, ls='--', alpha=0.6)

    image_z = None
    if show_image_plane or show_rays:
        try:
            if obj_d > 0.0:
                image_z = _layout_finite_conjugate_image_distance(
                    surfaces, wavelength, obj_d)
            else:
                image_z = float(find_paraxial_focus(surfaces, wavelength))
            if not np.isfinite(image_z):
                image_z = None
                warnings.warn(
                    'plot_lens_layout: the paraxial image plane is at '
                    'infinity (the system is afocal at this conjugate): no '
                    'rays or image plane drawn.', UserWarning, stacklevel=2)
        except _LAYOUT_OVERLAY_FAILURES as exc:
            # never silent: the elements are drawn, the overlay is not, and
            # the caller is told why (e.g. a glass missing from the registry)
            image_z = None
            warnings.warn(_layout_overlay_skip_message(
                'rays or image plane', exc), UserWarning, stacklevel=2)

    # S5.3: warn instead of silently autoscaling to a runaway focus.
    #
    # ADJUDICATION of the audit's "contributing factor" (section 3): the
    # broad ``except`` in the ray loop below STAYS -- a best-effort
    # overlay should not take the whole figure down with it -- but this
    # warning is emitted HERE, outside that try, so the guard cannot
    # swallow it.  (It would not even under ``-W error``: the caught
    # tuple has no ``Warning`` member.  Keeping it structurally outside
    # means that stays true if the tuple is ever widened.)
    if image_z is not None:
        try:
            _, _efl, _, _ = system_abcd(surfaces, wavelength)
        except _LAYOUT_OVERLAY_FAILURES:
            _efl = 0.0     # scale falls back to track / aperture only
        _scale = max(abs(track_length), 2.0 * float(semi_diameter),
                     abs(_efl) if np.isfinite(_efl) else 0.0)
        if _scale > 0.0 and (abs(image_z) / _scale
                             > _LAYOUT_FOCUS_RUNAWAY_RATIO):
            warnings.warn(
                f'plot_lens_layout: the paraxial image plane is '
                f'{abs(image_z) / _scale:.3g}x the system\'s own scale '
                f'(image distance {image_z:.6g} m vs scale {_scale:.6g} m, '
                f'bar {_LAYOUT_FOCUS_RUNAWAY_RATIO:g}x).  This system is '
                f'near-afocal at this conjugate, so the layout would '
                f'autoscale to the runaway focus and draw the lens stack '
                f'as a line at the origin.  Pass show_image_plane=False '
                f'and show_rays=False, or set a finite '
                f'prescription["object_distance"], to get a readable '
                f'panel.',
                UserWarning, stacklevel=2)

    if show_image_plane and image_z is not None:
        z_img_world = z_vertex[-1] + image_z
        ax.axvline(z_img_world, color='black', lw=0.8, ls=':',
                   alpha=0.7)
        ax.text(z_img_world, 1.05 * semi_diameter, 'image',
                ha='center', va='bottom', fontsize=8, color='black')

    _vignetted = {}
    if show_rays and image_z is not None:
        for fa_idx in range(int(n_field_angles)):
            if n_field_angles > 1:
                fa = (fa_idx / (n_field_angles - 1)) * float(max_field_deg)
            else:
                fa = 0.0
            fa_rad = float(np.radians(fa))
            color = plt.cm.viridis(
                fa_idx / max(1, n_field_angles - 1)) \
                if n_field_angles > 1 else 'tab:orange'
            try:
                if obj_d > 0.0:
                    fan = _layout_finite_object_fan(
                        semi_diameter, int(rays_per_fan), fa_rad,
                        wavelength, obj_d)
                else:
                    fan = make_fan(
                        semi_aperture=semi_diameter,
                        n_rays=int(rays_per_fan),
                        field_angle=fa_rad, wavelength=wavelength)
                r = trace(fan, surfaces, wavelength,
                          **_way_back_kwargs(renormalize,
                                             sphere_normal))
            except _LAYOUT_OVERLAY_FAILURES as exc:
                # The trace failed for this field angle (e.g. vignetted at
                # every surface): skip this fan, SAY so, and continue.
                warnings.warn(_layout_overlay_skip_message(
                    f'rays for field angle {fa:g} deg', exc),
                    UserWarning, stacklevel=2)
                continue
            _alive = np.asarray(r.image_rays.alive, dtype=bool)
            if int(rays_per_fan) > 1 and int(_alive.sum()) <= 1:
                # every off-axis ray of the fan is vignetted: name where
                _stop = []
                for k in np.flatnonzero(~_alive):
                    for i_s, rb in enumerate(r.ray_history):
                        if not bool(np.asarray(rb.alive)[k]):
                            _stop.append(i_s)
                            break
                if _stop:
                    i_s = max(set(_stop), key=_stop.count)
                    _vignetted.setdefault(i_s, set()).add(fa)
            for k in range(int(rays_per_fan)):
                if not r.image_rays.alive[k]:
                    continue
                z_world = []
                hs = []
                if obj_d > 0.0:
                    # Draw the object-space leg too, so the finite
                    # conjugate is visible rather than implied.
                    z_world.append(-obj_d)
                    hs.append(float(fan.y[k]))
                for i_s, rb in enumerate(r.ray_history):
                    sag_at_ray = surface_sag_general(
                        np.array([float(rb.x[k]) ** 2
                                   + float(rb.y[k]) ** 2]),
                        surfaces[i_s].radius, surfaces[i_s].conic,
                        surfaces[i_s].aspheric_coeffs)[0]
                    z_world.append(z_vertex[i_s] + float(sag_at_ray))
                    # FAN-PLANE COUPLING -- read ``y``/``M``, NOT
                    # ``x``/``L``.  ``make_fan`` (and
                    # ``_layout_finite_object_fan``) build the fan
                    # entirely in the y-z plane: every launched ray has
                    # x = 0 and L = 0, with both the aperture spread and
                    # the field angle living in y / M.  Plotting ``x``
                    # here -- as this function did through 5.39.1 --
                    # renders every ray as a flat line at h = 0: a
                    # silent-wrong figure showing a "converging" system
                    # whose rays all travel on the axis.  See
                    # docs/audits/AUDIT_PLOT_LENS_LAYOUT_RAY_OVERLAY_2026_08_19.md
                    # and its FIX_ appendix.  Pinned by
                    # tests/unit/test_plot_lens_layout_ray_overlay.py
                    # (which also pins ``make_fan``'s plane, so a
                    # re-planing of the fan breaks loudly HERE).
                    #
                    # The ``surface_sag_general`` call above correctly
                    # uses x**2 + y**2 -- sag is rotationally symmetric,
                    # so it needs no change.
                    hs.append(float(rb.y[k]))
                ir = r.image_rays
                if ir.alive[k]:
                    z_img_world = z_vertex[-1] + image_z
                    Mf = float(ir.M[k])
                    Nf = float(ir.N[k]) if hasattr(ir, 'N') else 1.0
                    dz = z_img_world - z_world[-1]
                    h_image = hs[-1] + (Mf / max(abs(Nf), 1e-9)) * dz
                    z_world.append(z_img_world)
                    hs.append(h_image)
                ax.plot(z_world, hs, color=color, lw=0.8, alpha=0.7,
                        gid='ray')

    for i_s, fas in sorted(_vignetted.items()):
        warnings.warn(
            f"plot_lens_layout: at field angle(s) "
            f"{', '.join('%g' % f for f in sorted(fas))} deg every off-axis "
            f"ray of the fan is vignetted at {_labels[i_s]} (semi-diameter "
            f"{draw_sd[i_s] * 1e3:.4g} mm): the ray drawn is not the beam.",
            UserWarning, stacklevel=2)

    ax.set_xlabel('z [m]')
    ax.set_ylabel('y [m]')
    if title is None:
        title = prescription.get('name', 'Lens layout')
    ax.set_title(title)
    ax.set_aspect('equal', adjustable='datalim')
    ax.grid(True, alpha=0.2)

    return fig, ax


# =========================================================================
# Glass map / Abbe diagram (H.5 4.7)
# =========================================================================

def abbe_diagram(
    glasses: Optional[Sequence[str]] = None,
    *,
    wavelengths_nm: Tuple[float, float, float] = (587.6, 486.1, 656.3),
    ax: Optional[Any] = None,
    annotate: bool = True,
    title: str = 'Abbe diagram',
) -> Tuple[Any, Any, List[Tuple[str, float, float]]]:
    """Plot a refractive-index vs Abbe-number (n_d vs V_d) diagram.

    The classical Abbe diagram is a 2-D scatter of glass-catalogue
    entries with the d-line index ``n_d`` on the y-axis and the
    Abbe number ``V_d = (n_d - 1) / (n_F - n_C)`` on the x-axis (note:
    *higher* dispersion is to the *left*).  Used in lens design to
    pick complementary glass pairs for achromatic doublets.

    Parameters
    ----------
    glasses : list of str, optional
        Glass names from :data:`lumenairy.GLASS_REGISTRY`.  Defaults
        to every bundled glass with a successful index lookup at
        all three wavelengths.
    wavelengths_nm : tuple of 3 floats
        ``(d, F, C)`` lines in nm.  Defaults to the standard
        ``(587.6, 486.1, 656.3)``; the d line is sodium-D, F is
        hydrogen-F, C is hydrogen-C.
    ax : matplotlib Axes, optional
    annotate : bool, default True
        Label each point with the glass name.
    title : str

    Returns
    -------
    fig : matplotlib Figure
    ax : matplotlib Axes
    data : list of (name, n_d, V_d) tuples for the entries that
        were successfully evaluated.
    """
    _require_mpl()
    from ..glass import get_glass_index, list_glasses

    if glasses is None:
        glasses = list_glasses()

    lam_d, lam_F, lam_C = (w * 1e-9 for w in wavelengths_nm)

    data = []
    for name in glasses:
        try:
            n_d = float(get_glass_index(name, lam_d))
            n_F = float(get_glass_index(name, lam_F))
            n_C = float(get_glass_index(name, lam_C))
        except (KeyError, ValueError, TypeError):
            # Glass not in registry or wavelength out of Sellmeier
            # range -- silently drop from the Abbe diagram.
            continue
        if (n_F - n_C) == 0:
            continue
        V_d = (n_d - 1.0) / (n_F - n_C)
        if not (np.isfinite(n_d) and np.isfinite(V_d)):
            continue
        data.append((name, n_d, V_d))

    if not data:
        raise ValueError(
            'abbe_diagram: no glasses successfully evaluated; pass a '
            'subset of GLASS_REGISTRY keys via the `glasses=` arg.')

    if ax is None:
        fig, ax = plt.subplots(figsize=(9, 6))
    else:
        fig = ax.figure

    Vs = [d[2] for d in data]
    ns = [d[1] for d in data]
    ax.scatter(Vs, ns, c='#1f3a73', s=42, alpha=0.75,
               edgecolors='black', linewidths=0.6)

    if annotate:
        for name, n_d, V_d in data:
            ax.annotate(name, xy=(V_d, n_d),
                        xytext=(3, 3), textcoords='offset points',
                        fontsize=7, alpha=0.85)

    ax.invert_xaxis()  # Abbe-diagram convention: high dispersion left
    ax.set_xlabel(r'Abbe number $V_d = (n_d - 1) / (n_F - n_C)$')
    ax.set_ylabel(r'$n_d$ (d-line refractive index)')
    ax.set_title(title)
    ax.grid(True, alpha=0.3)

    return fig, ax, data


def plot_glass_map(
    glasses: Optional[Sequence[str]] = None,
    *,
    wavelengths_nm: Tuple[float, float, float] = (587.6, 486.1, 656.3),
    figsize: Tuple[float, float] = (11, 6),
    annotate: bool = True,
) -> Tuple[Any, Any]:
    """Two-panel figure: Abbe diagram (left) + ``n(lambda)`` dispersion
    curves (right) for the same glass set.

    A handy starting screen for lens-design exploration.
    """
    _require_mpl()
    from ..glass import get_glass_index, list_glasses

    if glasses is None:
        glasses = list_glasses()

    fig, axes = plt.subplots(1, 2, figsize=figsize)
    _, _, data = abbe_diagram(
        glasses=glasses, wavelengths_nm=wavelengths_nm,
        ax=axes[0], annotate=annotate,
        title='Abbe diagram (n_d vs V_d)')

    # Right panel: n(lambda) curves over a visible+IR sweep
    wl_grid = np.linspace(0.4e-6, 1.8e-6, 80)
    cmap = plt.cm.viridis
    for i, (name, _, _) in enumerate(data):
        ns = []
        for wl in wl_grid:
            try:
                ns.append(float(get_glass_index(name, wl)))
            except (KeyError, ValueError, TypeError):
                # Glass not in registry or wavelength out of Sellmeier
                # range -- NaN entry will be hidden by the isfinite
                # filter on the plot.
                ns.append(np.nan)
        ns = np.array(ns)
        if np.isfinite(ns).any():
            color = cmap(i / max(1, len(data) - 1))
            axes[1].plot(wl_grid * 1e9, ns, color=color, lw=0.9,
                         label=name)
    axes[1].set_xlabel('Wavelength [nm]')
    axes[1].set_ylabel('Refractive index n')
    axes[1].set_title('Dispersion curves')
    axes[1].grid(True, alpha=0.3)
    if annotate and len(data) <= 20:
        axes[1].legend(fontsize=6, ncols=2, loc='upper right')

    fig.tight_layout()
    return fig, axes
