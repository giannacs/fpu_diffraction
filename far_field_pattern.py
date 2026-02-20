

import numpy as np
import os
try:
    import matplotlib.pyplot as plt
except Exception:
    plt = None


def compute_far_field(
    frequency=95e9,
    plate_scale_mm_per_deg=14.8,
    fpu_diam_deg=35.16,
    tile_diag_deg=7.552,
    tile_side_mm=79.0,
    detectors_per_tile=8,
    rows=5,
    cols=5,
    occupancy=None,
    sigma_deg=0.166,
    frame_height_mm=5.0,
    frame_thickness_mm=12.0,
    grid_N=1024,
    truc_fact=5,
    pad_factor=2,
    # Slot-antenna (grating) parameters to simulate slot arrays inside tiles
    slot_enabled=False,
    slot_orientations_deg=(45.0, -45.0),
    slot_pitches_m=(0.01402, 0.04525),
    slot_width_m=0.0005,
    slot_transmission=0.05,
    slot_phase_shift=0.0,
    slots_per_pixel=128,
    slot_length_m=None,
    # Optional metal-mesh filter placed in front of the aperture. `mesh_wavenumber_cm`
    # is in units of cm^{-1} (e.g. 4.0 for a 4 cm^{-1} mesh). If provided, a
    # square grid of metal wires with period p = 1/(mesh_wavenumber_cm*100)
    # meters is created. `mesh_wire_width_m` may be set (defaults to 0.1*p), and
    # `mesh_transmission` sets the amplitude transmission where wires are
    # present (0..1). The mesh multiplies the aperture field.
    mesh_wavenumber_cm=None,
    mesh_wire_width_m=None,
    mesh_transmission=0.01,
    # Optional low-pass cutoff (cm^{-1}) applied to the mesh pattern in the
    # spatial-frequency domain. If provided, the aperture-plane wire mask is
    # filtered so only spatial-frequency components <= mesh_cutoff_cm are kept.
    mesh_cutoff_cm=4.0,
    frame_enabled=True,
    # Tile boundary/frame appearance: if `frame_amplitude` is not None it multiplies
    # the frame region by this amplitude (0..1). Otherwise, `frame_height_mm` is
    # used to apply a phase step as before.
    frame_amplitude=None,
    # Test pattern: add symmetric sideband ramps to produce localized features
    # at specified angles (deg). When True, the aperture field is replaced by
    # a superposition of phase ramps that generate spots at ±4° and ±13°.
    test_sidebands=False,
    # Sector mesh: add localized periodic wire sectors (annular wedges)
    # that scatter energy into selected rings/azimuths.
    sector_mesh=False,
):
    """Return (intensity, theta_x_deg, theta_y_deg, aperture_field, x_m, y_m).

    - intensity: 2D numpy array (shape = (Npad, Npad)) of power (|E|^2)
    - theta_x_deg, theta_y_deg: 1D arrays (deg) for the far-field angular axes
    - aperture_field: complex focal-plane field (meters units)
    - x_m, y_m: 1D arrays of aperture-plane coordinates (meters)
    """

    # Physical constants
    c = 299792458.0
    lam = c / frequency  # meters

    # Convert sizes from degrees -> mm -> meters using plate scale
    fpu_diam_mm = float(fpu_diam_deg) * float(plate_scale_mm_per_deg)
    tile_diag_mm = float(tile_diag_deg) * float(plate_scale_mm_per_deg)
    # Allow explicit tile side in mm (physical measurement). If provided,
    # `tile_side_mm` takes precedence; otherwise derive from diagonal.
    if tile_side_mm is None:
        tile_side_mm_use = tile_diag_mm / np.sqrt(2.0)
    else:
        tile_side_mm_use = float(tile_side_mm)
    tile_side_m = tile_side_mm_use * 1e-3
    fpu_diam_m = fpu_diam_mm * 1e-3

    # Convert desired far-field sigma (deg) to aperture Gaussian sigma (meters)
    sigma_theta_rad = np.radians(sigma_deg)
    if sigma_theta_rad <= 0:
        sigma_x_m = fpu_diam_m / 2.0
    else:
        sigma_x_m = lam / (2.0 * np.sqrt(2.0) * np.pi * sigma_theta_rad)
    
    N = int(grid_N)
    L = fpu_diam_m
    dx = L / N
    x = (np.arange(N) - N // 2) * dx
    X, Y = np.meshgrid(x, x)

    R = np.sqrt(X * X + Y * Y)
    # Circular FPU aperture mask
    circle_mask = (R <= (fpu_diam_m / truc_fact)).astype(float)

    # Truncated Gaussian illumination centered on focal plane
    gauss = np.exp(-0.5 * (R ** 2) / (sigma_x_m ** 2))
    gauss[R > (fpu_diam_m / 2.0)] = 0.0
    if gauss.max() > 0:
        gauss = gauss / gauss.max()

    # Build focal-plane field from 5x5 square tiles with frames
    field = np.zeros((N, N), dtype=complex)
    # Track which pixels belong to any tile interior (global mask)
    tiles_mask = np.zeros((N, N), dtype=bool)
    # Track the union of per-tile "band" regions so we can apply the
    # frame appearance exactly once per location after populating tiles.
    band_union = np.zeros((N, N), dtype=bool)

    # Default occupancy: 5x5 with corners empty (21 tiles)
    def default_tile_occupancy(rows=5, cols=5):
        occ = np.ones((rows, cols), dtype=bool)
        occ[0, 0] = True
        occ[4, 0] = True
        occ[0, 4] = True
        occ[4, 4] = True
        return occ

    if occupancy is None:
        occupancy = default_tile_occupancy(rows, cols)

    # Tile pitch: place tiles so the frame (border) of width `frame_thickness_mm`
    # sits between tiles. Center-to-center pitch = tile_side + frame_thickness.
    frame_thickness_m = (frame_thickness_mm * 1e-3)
    # If frames are disabled, force zero thickness so tiles abut and no
    # frame region is generated or applied.
    if not frame_enabled:
        frame_thickness_m = 0.0
    pitch_m = tile_side_m + frame_thickness_m
    cx = (np.arange(cols) - (cols - 1) / 2.0) * pitch_m
    cy = (np.arange(rows) - (rows - 1) / 2.0) * pitch_m

    for i_col, x0 in enumerate(cx):
        for j_row, y0 in enumerate(cy):
            if not occupancy[j_row, i_col]:
                continue

            Xr = X - x0
            Yr = Y - y0
            half_side = tile_side_m / 2.0
            half_px = dx / 2.0
            if frame_enabled:
                # When frames are enabled we shrink the interior slightly so
                # pixels on tile boundaries fall into the frame band and the
                # global frame_region logic can correctly apply frame effects.
                inside_tile = (np.abs(Xr) <= (half_side - half_px)) & (np.abs(Yr) <= (half_side - half_px))
                # Define per-tile band and accumulate for later frame application
                band = (
                    (np.abs(Xr) <= (half_side + frame_thickness_m + half_px))
                    & (np.abs(Yr) <= (half_side + frame_thickness_m + half_px))
                )
                field[inside_tile] += 1.0
                tiles_mask[inside_tile] = True
                band_union |= band
            else:
                # With frames disabled we want tiles to abut perfectly and
                # produce a continuous aperture. Set interiors directly (no
                # additive accumulation) to avoid doubling on shared edges.
                inside_tile = (np.abs(Xr) <= half_side) & (np.abs(Yr) <= half_side)
                field[inside_tile] = 1.0
                tiles_mask[inside_tile] = True

            # Optionally add periodic slot arrays inside the tile to model slot antennas
            if slot_enabled:
                # Xr, Yr are coordinates relative to tile center
                for theta_deg in slot_orientations_deg:
                    th = np.deg2rad(float(theta_deg))
                    # project coordinates along slot orientation axis
                    proj = Xr * np.cos(th) + Yr * np.sin(th)
                    # allow multiple pitch scales
                    for pitch in slot_pitches_m:
                        p = float(pitch)
                        if p <= 0:
                            continue
                        # Arrange slots per-tile: start periodicity at tile left-edge in
                        # the projected coordinate so the slot array is localized to
                        # each tile instead of continuing across tile boundaries.
                        # proj is centered on the tile (Xr,Yr); shift by half tile
                        # side so proj_local runs from 0..tile_side_m across the tile.
                        proj_local = proj + (tile_side_m / 2.0)
                        # make narrow periodic slot lines within tile
                        slot_mask = (np.mod(proj_local, p) < slot_width_m) & inside_tile
                        if slot_phase_shift != 0.0:
                            field[slot_mask] *= np.exp(1j * float(slot_phase_shift))
                        else:
                            field[slot_mask] *= float(slot_transmission)

            # (frame application moved after tile loop)

    # Multiply by illumination and FPU circular mask
    # Optionally apply a metal mesh filter (periodic square grid of wires)
    if mesh_wavenumber_cm is not None and mesh_wavenumber_cm > 0:
        p_m = 1.0 / (float(mesh_wavenumber_cm) * 100.0)
        if mesh_wire_width_m is None:
            mesh_wire_width_m_use = 0.1 * p_m
        else:
            mesh_wire_width_m_use = float(mesh_wire_width_m)

        # Create a symmetric grid of wires centered on the aperture.
        # Rotate the square mesh by 45 degrees so wires run at +/-45° to the tile axes.
        theta = np.deg2rad(45.0)
        cosT = np.cos(theta)
        sinT = np.sin(theta)
        Xr = X * cosT - Y * sinT
        Yr = X * sinT + Y * cosT
        # Use modulus relative to p_m on rotated coordinates and create wires
        modxr = np.mod(Xr + 0.5 * p_m, p_m) - 0.5 * p_m
        modyr = np.mod(Yr + 0.5 * p_m, p_m) - 0.5 * p_m
        wire_x = np.abs(modxr) <= (mesh_wire_width_m_use / 2.0)
        wire_y = np.abs(modyr) <= (mesh_wire_width_m_use / 2.0)
        mesh_wires = wire_x | wire_y
        mesh_mask = np.ones_like(field, dtype=float)
        mesh_mask[mesh_wires] = float(mesh_transmission)
        # Apply the raw aperture-plane wire grid to the field; the mesh cutoff
        # (e.g. 4 cm^-1) will be applied in the far-field (FFT) domain below.
        field = field * mesh_mask

    field = field * gauss * circle_mask

    # Optional test pattern: replace the aperture with a small set of phase
    # ramps that produce four localized far-field features at angular
    # coordinates (±theta_x, ±theta_y). Here we place spots at
    # combinations (±4°, ±13°) so the four spots appear in each quadrant.
    if test_sidebands:
        # radii (deg) and azimuths (deg) for spots
        radii_deg = [4.0, 13.0]
        azimuths_deg = [45.0, 135.0, 225.0, 315.0]
        # amplitudes per ring (tune as needed)
        amp_by_radius = {4.0: 0.12, 13.0: 0.08}
        A0 = 1.0
        phi_spot = 0.0
        pattern = A0 * np.ones_like(field, dtype=complex)
        for r_deg in radii_deg:
            r_rad = np.deg2rad(r_deg)
            A_r = amp_by_radius.get(r_deg, 0.08)
            # radial synthesis: sum over nearby radii to elongate features radially
            # Increase radial width to elongate features more
            rad_width_deg = 6.0
            n_rad = 61
            rad_degs = np.linspace(r_deg - rad_width_deg/2.0, r_deg + rad_width_deg/2.0, n_rad)
            # gaussian radial weighting
            rad_sigma = rad_width_deg / 4.0
            rad_weights = np.exp(-0.5 * ((rad_degs - r_deg) ** 2) / (rad_sigma ** 2))
            rad_weights = rad_weights / rad_weights.sum()
            # small azimuthal spread to avoid perfectly symmetric radial spokes
            # Reduce angular width to make lobes narrower in azimuth
            ang_width_deg = 3.0
            n_ang = 7
            for az_deg in azimuths_deg:
                az0 = np.deg2rad(az_deg)
                angs = np.linspace(az0 - np.deg2rad(ang_width_deg)/2.0, az0 + np.deg2rad(ang_width_deg)/2.0, n_ang)
                ang_sigma = np.deg2rad(ang_width_deg) / 4.0
                ang_weights = np.exp(-0.5 * ((angs - az0) ** 2) / (ang_sigma ** 2))
                ang_weights = ang_weights / ang_weights.sum()
                for w_ang, ang in zip(ang_weights, angs):
                    # for each angular ray, sum over a small radial band
                    for w_rad, r_sample_deg in zip(rad_weights, rad_degs):
                        f_r = np.sin(np.deg2rad(r_sample_deg)) / lam
                        fx = f_r * np.cos(ang)
                        fy = f_r * np.sin(ang)
                        pattern += A_r * (w_rad * w_ang) * np.exp(1j * (2.0 * np.pi * (fx * X + fy * Y) + phi_spot))
        field = pattern * gauss * circle_mask

    # Compute global frame region (band around tiles but excluding tile interiors)
    if frame_enabled:
        frame_region = band_union & (~tiles_mask)
        if frame_region.any():
            ys_fr, xs_fr = np.nonzero(frame_region)
            if ys_fr.size:
                y0_fr, y1_fr = ys_fr.min(), ys_fr.max()
                x0_fr, x1_fr = xs_fr.min(), xs_fr.max()
                sub_fr = frame_region[y0_fr : y1_fr + 1, x0_fr : x1_fr + 1]
                if frame_amplitude is not None:
                    field[y0_fr : y1_fr + 1, x0_fr : x1_fr + 1][sub_fr] *= float(frame_amplitude)
                elif frame_height_mm != 0:
                    k = 2.0 * np.pi / lam
                    phase = np.exp(1j * k * (frame_height_mm * 1e-3))
                    field[y0_fr : y1_fr + 1, x0_fr : x1_fr + 1][sub_fr] = phase

    # Zero-pad for better sampling in Fourier domain
    Npad = int(pad_factor * N)
    A_padded = np.zeros((Npad, Npad), dtype=complex)
    start = (Npad - N) // 2
    A_padded[start : start + N, start : start + N] = field

    # Compute FFT (Fraunhofer): scale by sampling area dx*dx
    E = np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(A_padded))) * (dx * dx)

    # Optionally apply a low-pass cutoff in the spatial-frequency domain to
    # the far-field spectrum (mesh_cutoff_cm in cm^{-1}). This suppresses
    # contributions at spatial frequencies above the cutoff, modeling the
    # mesh filter's limited passband.
    if mesh_wavenumber_cm is not None and mesh_cutoff_cm is not None and mesh_cutoff_cm > 0:
        fx = np.fft.fftshift(np.fft.fftfreq(Npad, d=dx))
        fy = fx.copy()
        FX, FY = np.meshgrid(fx, fy)
        freq_rad = np.sqrt(FX * FX + FY * FY)
        cutoff_m = float(mesh_cutoff_cm) * 100.0
        Fmask = (freq_rad <= cutoff_m).astype(float)
        E = E * Fmask

    intensity = np.abs(E) ** 2

    # Spatial frequency axes -> angle (radians) via sin(theta) = lambda * f
    fx = np.fft.fftshift(np.fft.fftfreq(Npad, d=dx))
    fy = fx.copy()
    argx = lam * fx
    argy = lam * fy
    argx = np.clip(argx, -0.999999, 0.999999)
    argy = np.clip(argy, -0.999999, 0.999999)
    theta_x = np.degrees(np.arcsin(argx))
    theta_y = np.degrees(np.arcsin(argy))

    return intensity, theta_x, theta_y, field, x, x.copy()


def save_plot(intensity, theta_x, theta_y, outpath="far_field_truncated_gaussian.png", db=True, db_floor=-60.0, theta_lim=(-23.0, 23.0)):
    if plt is None:
        print("matplotlib not available; skipping image save")
        return

    eps = 1e-12
    Ipeak = intensity.max() if intensity.size else 1.0
    if Ipeak <= 0:
        Ipeak = eps

    if db:
        with np.errstate(divide="ignore"):
            I_db = 10.0 * np.log10(np.maximum(intensity, eps) / Ipeak)
        I_db = np.maximum(I_db, db_floor)
        disp = I_db
        vmin, vmax = db_floor, 0.0
        cb_label = "dB (rel. peak)"
    else:
        disp = intensity / Ipeak
        vmin, vmax = None, None
        cb_label = "Rel. intensity"

    # transpose so that x->horizontal axis, y->vertical (imshow expects [rows,cols])
    disp_plot = np.transpose(disp)
    x_axis = theta_x
    y_axis = theta_y

    # Slice to requested theta range
    tmin, tmax = float(theta_lim[0]), float(theta_lim[1])
    ix = np.where((x_axis >= tmin) & (x_axis <= tmax))[0]
    iy = np.where((y_axis >= tmin) & (y_axis <= tmax))[0]
    if ix.size and iy.size:
        disp_plot = disp_plot[iy[0] : iy[-1] + 1, ix[0] : ix[-1] + 1]
        extent = [x_axis[ix[0]], x_axis[ix[-1]], y_axis[iy[0]], y_axis[iy[-1]]]
    else:
        extent = [x_axis[0], x_axis[-1], y_axis[0], y_axis[-1]]

    plt.figure(figsize=(6, 6))
    ax = plt.gca()
    im = ax.imshow(disp_plot, origin="lower", extent=extent, cmap="inferno", aspect="equal", vmin=vmin, vmax=vmax)
    cbar = plt.colorbar(im, label=cb_label)
    ax.set_xlabel("Theta X (deg)")
    ax.set_ylabel("Theta Y (deg)")
    ax.set_title("Far-field: truncated Gaussian aperture")
    plt.tight_layout()
    plt.savefig(outpath, dpi=300)
    plt.close()


def save_aperture_plot(aperture, x_m, y_m, out_amp="aperture_amplitude.png", out_phase="aperture_phase.png", amp_db_floor=-60.0, unwrap_phase=False):
    if plt is None:
        print("matplotlib not available; skipping aperture save")
        return

    amp = np.abs(aperture)
    ph = np.angle(aperture)

    eps = 1e-12
    apeak = amp.max() if amp.size else eps
    apeak = max(apeak, eps)
    amp_db = 10.0 * np.log10(np.maximum(amp, eps) / apeak)
    amp_db = np.maximum(amp_db, amp_db_floor)

    ph_deg = np.degrees(ph)
    if unwrap_phase:
        ph_deg = np.unwrap(ph_deg, axis=0)
        ph_deg = np.unwrap(ph_deg, axis=1)

    extent = [x_m[0], x_m[-1], y_m[0], y_m[-1]]

    # Amplitude (dB)
    plt.figure(figsize=(6, 5))
    im1 = plt.imshow(amp_db, origin="lower", extent=extent, cmap="inferno", aspect="auto", vmin=amp_db_floor, vmax=0.0)
    c1 = plt.colorbar(im1, label="Amplitude (dB rel. peak)")
    ticks = np.linspace(amp_db_floor, 0.0, int(abs(amp_db_floor) // 10) + 1)
    c1.set_ticks(ticks)
    plt.xlabel("Aperture X (m)")
    plt.ylabel("Aperture Y (m)")
    plt.title("Aperture amplitude (dB, rel. peak)")
    plt.tight_layout()
    plt.savefig(out_amp, dpi=300)
    plt.close()

    # Phase (deg)
    plt.figure(figsize=(6, 5))
    im2 = plt.imshow(ph_deg, origin="lower", extent=extent, cmap="twilight", aspect="auto", vmin=-180.0, vmax=180.0)
    c2 = plt.colorbar(im2, label="Phase (deg)")
    c2.set_ticks(np.linspace(-180, 180, 9))
    plt.xlabel("Aperture X (m)")
    plt.ylabel("Aperture Y (m)")
    plt.title("Aperture phase (deg)")
    plt.tight_layout()
    plt.savefig(out_phase, dpi=300)
    plt.close()


if __name__ == "__main__":
    # Default instrument: 95 GHz, FPU tiled layout per specs
    intensity, tx, ty, aperture, x_m, y_m = compute_far_field(
        frequency=95e9,
        plate_scale_mm_per_deg=14.8,
        fpu_diam_deg=35.16,
        tile_diag_deg=7.552,
        rows=5,
        cols=5,
        occupancy=None,
        sigma_deg=0.166,
        frame_height_mm=4.0,
        frame_thickness_mm=12.0,
        grid_N=2048,
        truc_fact=4,
        pad_factor=2,
    )

    out = "far_field_beam.png"
    # Save aperture amplitude & phase before saving far-field
    save_aperture_plot(aperture, x_m, y_m, out_amp="aperture_amplitude.png", out_phase="aperture_phase.png", amp_db_floor=-2)
    save_plot(intensity, tx, ty, outpath=out, db=True, db_floor=-70.0, theta_lim=(-23.0, 23.0))
    print(f"Saved far-field image: {out}. Shapes: aperture={aperture.shape}, farfield={intensity.shape}")
