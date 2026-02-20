#!/usr/bin/env python3
"""Interactive far-field viewer with three panels and sliders below.

Left: far-field (dB rel. peak)
Center: aperture amplitude (dB)
Right: aperture phase (deg)

Sliders sit below each panel and update all panels when changed.
"""
import numpy as np
import inspect
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider, Button

from far_field_pattern import compute_far_field, save_plot, save_aperture_plot


def compute_and_update_all(truc_fact, slot_pitch_mm, frame_amp, mesh_on, mesh_period_mm, bw_pct, nsamp,
                           im_ff, im_amp, im_phase,
                           ax_ff, cbar_ff, cbar_amp, cbar_phase,
                           db_floor, amp_db_floor, theta_lim):
    """Compute far-field and aperture, update the three images and colorbars."""
    # convert slot pitch from mm -> m and pass as first pitch (keep second pitch fixed)
    slot_pitch_m = float(slot_pitch_mm) * 1e-3
    # Convert mesh period (mm) to mesh wavenumber (cm^-1): mesh_k_cm = 10 / p_mm
    mesh_wavenumber = (10.0 / float(mesh_period_mm)) if bool(mesh_on) else None
    # Spectral averaging: if bw_pct>0 and nsamp>1, average monochromatic
    # intensities across the requested fractional bandwidth (in percent).
    f0 = 95e9
    bw_frac = float(bw_pct) / 100.0
    if (bw_frac > 0.0) and (int(nsamp) > 1):
        I_accum = None
        for i in range(int(nsamp)):
            frac = (i / (int(nsamp) - 1)) - 0.5
            fi = f0 * (1.0 + frac * bw_frac)
            intensity_i, tx, ty, aperture, x_m, y_m = compute_far_field(
                frequency=fi,
                plate_scale_mm_per_deg=14.8,
                fpu_diam_deg=35.16,
                tile_diag_deg=7.552,
                rows=5,
                cols=5,
                occupancy=None,
                sigma_deg=0.166,
                frame_height_mm=0.0,
                frame_thickness_mm=0.0,
                grid_N=1024,
                truc_fact=float(truc_fact),
                pad_factor=2,
                slot_enabled=False,
                slot_pitches_m=(slot_pitch_m, 0.04525),
                slots_per_pixel=128,
                slot_width_m=0.0005,
                frame_amplitude=float(frame_amp) if frame_amp is not None else None,
                frame_enabled=False,
                mesh_wavenumber_cm=mesh_wavenumber,
                mesh_cutoff_cm=4.0,
            )
            if I_accum is None:
                I_accum = np.array(intensity_i, dtype=float)
            else:
                I_accum += intensity_i
        intensity = I_accum / float(nsamp)
    else:
        intensity, tx, ty, aperture, x_m, y_m = compute_far_field(
            frequency=f0,
            plate_scale_mm_per_deg=14.8,
            fpu_diam_deg=35.16,
            tile_diag_deg=7.552,
            rows=5,
            cols=5,
            occupancy=None,
            sigma_deg=0.166,
            frame_height_mm=0.0,
            frame_thickness_mm=0.0,
            grid_N=1024,
            truc_fact=float(truc_fact),
            pad_factor=2,
            slot_enabled=False,
            slot_pitches_m=(slot_pitch_m, 0.04525),
            slots_per_pixel=128,
            slot_width_m=0.0005,
            frame_amplitude=float(frame_amp) if frame_amp is not None else None,
            frame_enabled=False,
            mesh_wavenumber_cm=mesh_wavenumber,
            mesh_cutoff_cm=4.0,
        )

    eps = 1e-12
    Ipeak = intensity.max() if intensity.size else 1.0
    if Ipeak <= 0:
        Ipeak = eps
    with np.errstate(divide='ignore'):
        I_db = 10.0 * np.log10(np.maximum(intensity, eps) / Ipeak)
    I_db = np.maximum(I_db, db_floor)
    ff_disp = np.transpose(I_db)

    # slice to theta limits
    tmin, tmax = float(theta_lim[0]), float(theta_lim[1])
    fx = np.where((tx >= tmin) & (tx <= tmax))[0]
    fy = np.where((ty >= tmin) & (ty <= tmax))[0]
    if fx.size and fy.size:
        ff_plot = ff_disp[fy[0]: fy[-1] + 1, fx[0]: fx[-1] + 1]
        extent_ff = [tx[fx[0]], tx[fx[-1]], ty[fy[0]], ty[fy[-1]]]
    else:
        ff_plot = ff_disp
        extent_ff = [tx[0], tx[-1], ty[0], ty[-1]]

    im_ff.set_data(ff_plot)
    im_ff.set_extent(extent_ff)
    im_ff.set_clim(db_floor, 0.0)
    try:
        cbar_ff.update_normal(im_ff)
    except Exception:
        pass

    # Aperture amplitude (dB)
    amp = np.abs(aperture)
    apeak = amp.max() if amp.size else eps
    apeak = max(apeak, eps)
    amp_db = 10.0 * np.log10(np.maximum(amp, eps) / apeak)
    amp_db = np.maximum(amp_db, amp_db_floor)
    im_amp.set_data(np.transpose(amp_db))
    im_amp.set_extent([x_m[0]*1e3, x_m[-1]*1e3, y_m[0]*1e3, y_m[-1]*1e3])
    im_amp.set_clim(amp_db_floor, 0.0)
    try:
        cbar_amp.update_normal(im_amp)
    except Exception:
        pass

    # Aperture phase (deg)
    ph = np.angle(aperture)
    ph_deg = np.degrees(ph)
    im_phase.set_data(np.transpose(ph_deg))
    im_phase.set_extent([x_m[0]*1e3, x_m[-1]*1e3, y_m[0]*1e3, y_m[-1]*1e3])
    try:
        cbar_phase.update_normal(im_phase)
    except Exception:
        pass

    frame_amp_str = f"{frame_amp:.2f}" if frame_amp is not None else "N/A"
    mesh_str = 'on' if mesh_on else 'off'
    mesh_p_str = f"{mesh_period_mm:.2f} mm" if mesh_period_mm is not None else "N/A"
    bw_str = f"{bw_pct:.2f}%/{int(nsamp)}" if bw_pct is not None else "N/A"
    ax_ff.set_title(f"truc_fact={truc_fact:.2f}, slot_pitch={slot_pitch_mm:.2f} mm, frame_amp={frame_amp_str}, mesh={mesh_str} ({mesh_p_str}) bw={bw_str}")
    plt.draw()
    return intensity, tx, ty, aperture, x_m, y_m


def main():
    # Defaults
    init_truc = 4.0
    init_slot_pitch = 14.02  # mm
    init_frame_amp = 0.0
    db_floor = -70.0
    amp_db_floor = -10.0
    theta_lim = (-23.0, 23.0)

    # Determine whether slots are available by default in compute_far_field
    sig = inspect.signature(compute_far_field)
    slots_default = bool(sig.parameters['slot_enabled'].default)
    default_slot_pitches = sig.parameters['slot_pitches_m'].default
    default_slot_pitch_mm = float(default_slot_pitches[0]) * 1e3

    # Figure with 3 panels using GridSpec: top row panels, bottom row sliders
    fig = plt.figure(figsize=(15, 6), constrained_layout=True)
    gs = fig.add_gridspec(2, 3, height_ratios=[10, 1], hspace=0.05)
    ax_ff = fig.add_subplot(gs[0, 0])
    ax_amp = fig.add_subplot(gs[0, 1])
    ax_phase = fig.add_subplot(gs[0, 2])

    # initial compute (fix frame height and width to 0; enable slots with initial pitch)
    intensity0, tx0, ty0, aperture0, x_m0, y_m0 = compute_far_field(
        frequency=95e9,
        plate_scale_mm_per_deg=14.8,
        fpu_diam_deg=35.16,
        tile_diag_deg=7.552,
        rows=5,
        cols=5,
        occupancy=None,
        sigma_deg=0.166,
        frame_height_mm=0.0,
        frame_thickness_mm=0.0,
        grid_N=256,
        truc_fact=init_truc,
        pad_factor=2,
        slot_enabled=False,
        slot_pitches_m=(init_slot_pitch*1e-3, 0.04525),
        frame_enabled=False,
        mesh_cutoff_cm=4.0,
    )

    # Far-field initial image
    with np.errstate(divide='ignore'):
        Ipeak0 = intensity0.max() if intensity0.size else 1.0
        if Ipeak0 <= 0:
            Ipeak0 = 1e-12
        I_db0 = 10.0 * np.log10(np.maximum(intensity0, 1e-12) / Ipeak0)
    I_db0 = np.maximum(I_db0, db_floor)
    ff_disp0 = np.transpose(I_db0)
    tmin, tmax = float(theta_lim[0]), float(theta_lim[1])
    ix0 = np.where((tx0 >= tmin) & (tx0 <= tmax))[0]
    iy0 = np.where((ty0 >= tmin) & (ty0 <= tmax))[0]
    if ix0.size and iy0.size:
        ff_plot0 = ff_disp0[iy0[0]: iy0[-1] + 1, ix0[0]: ix0[-1] + 1]
        extent0 = [tx0[ix0[0]], tx0[ix0[-1]], ty0[iy0[0]], ty0[iy0[-1]]]
    else:
        ff_plot0 = ff_disp0
        extent0 = [tx0[0], tx0[-1], ty0[0], ty0[-1]]
    im_ff = ax_ff.imshow(ff_plot0, origin='lower', extent=extent0, cmap='inferno', aspect='equal', vmin=db_floor, vmax=0.0)
    ax_ff.set_xlabel('Theta X (deg)')
    ax_ff.set_ylabel('Theta Y (deg)')
    cbar_ff = fig.colorbar(im_ff, ax=ax_ff, label='dB (rel. peak)', fraction=0.046, pad=0.02)

    # Aperture amplitude initial
    amp0 = np.abs(aperture0)
    apeak0 = amp0.max() if amp0.size else 1e-12
    apeak0 = max(apeak0, 1e-12)
    amp_db0 = 10.0 * np.log10(np.maximum(amp0, 1e-12) / apeak0)
    amp_db0 = np.maximum(amp_db0, amp_db_floor)
    im_amp = ax_amp.imshow(np.transpose(amp_db0), origin='lower', extent=[x_m0[0]*1e3, x_m0[-1]*1e3, y_m0[0]*1e3, y_m0[-1]*1e3], cmap='inferno', aspect='equal', vmin=amp_db_floor, vmax=0.0)
    ax_amp.set_xlabel('Aperture X (mm)')
    ax_amp.set_ylabel('Aperture Y (mm)')
    cbar_amp = fig.colorbar(im_amp, ax=ax_amp, label='Amplitude (dB rel. peak)', fraction=0.046, pad=0.02)

    # Aperture phase initial
    ph0 = np.angle(aperture0)
    ph_deg0 = np.degrees(ph0)
    im_phase = ax_phase.imshow(np.transpose(ph_deg0), origin='lower', extent=[x_m0[0]*1e3, x_m0[-1]*1e3, y_m0[0]*1e3, y_m0[-1]*1e3], cmap='twilight', aspect='equal', vmin=-180.0, vmax=180.0)
    ax_phase.set_xlabel('Aperture X (mm)')
    cbar_phase = fig.colorbar(im_phase, ax=ax_phase, label='Phase (deg)', fraction=0.046, pad=0.02)

    # Bottom row: truncation slider (left), mesh period slider (center), mesh toggle (right)
    axcolor = 'lightgoldenrodyellow'
    ax_truc = fig.add_subplot(gs[1, 0])
    ax_mesh_p = fig.add_subplot(gs[1, 1])
    ax_mesh = fig.add_subplot(gs[1, 2])
    for a in (ax_truc, ax_mesh_p, ax_mesh):
        a.set_facecolor(axcolor)
        a.set_xticks([])
        a.set_yticks([])

    s_truc = Slider(ax_truc, 'truc_fact', 1.0, 10.0, valinit=init_truc, valstep=0.1)
    # Mesh period slider (mm)
    s_mesh_p = Slider(ax_mesh_p, 'mesh_p_mm', 1, 5, valinit=0.005, valstep=0.1)
    # Mesh on/off slider (0 or 1)
    s_mesh = Slider(ax_mesh, 'mesh', 0.0, 1.0, valinit=0.0, valstep=1.0)
    # No slot or frame sliders in this UI — use defaults from compute_far_field
    s_slot = None

    # Timer-based debounce for responsive updates
    timer = fig.canvas.new_timer(interval=200)

    # Additional sliders for spectral averaging (bandwidth percent and samples)
    ax_bw = fig.add_axes([0.72, 0.92, 0.18, 0.03])
    ax_nspec = fig.add_axes([0.72, 0.88, 0.18, 0.03])
    ax_bw.set_facecolor(axcolor)
    ax_nspec.set_facecolor(axcolor)
    s_bw = Slider(ax_bw, 'BW %', 0.0, 20.0, valinit=1.0, valstep=0.1)
    s_nspec = Slider(ax_nspec, 'samples', 1, 21, valinit=11, valstep=1)

    def on_timer():
        tf = s_truc.val
        sp = default_slot_pitch_mm
        fa = None
        mesh_on = bool(s_mesh.val)
        mesh_p = s_mesh_p.val
        bw_pct = s_bw.val
        nsamp = int(s_nspec.val)
        compute_and_update_all(tf, sp, fa, mesh_on, mesh_p, bw_pct, nsamp, im_ff, im_amp, im_phase, ax_ff, cbar_ff, cbar_amp, cbar_phase, db_floor, amp_db_floor, theta_lim)

    timer.add_callback(on_timer)

    def schedule_update(val):
        try:
            timer.stop()
        except Exception:
            pass
        timer.start()

    s_truc.on_changed(schedule_update)
    s_mesh.on_changed(schedule_update)
    s_mesh_p.on_changed(schedule_update)
    s_bw.on_changed(schedule_update)
    s_nspec.on_changed(schedule_update)

    # Save button
    ax_save = fig.add_axes([0.92, 0.92, 0.06, 0.05])
    b_save = Button(ax_save, 'Save')

    def on_save(event):
        tf = s_truc.val
        sp = s_slot.val if s_slot is not None else default_slot_pitch_mm
        # Save using the selected frame thickness and toggles
        mesh_on = bool(s_mesh.val)
        mesh_p = s_mesh_p.val
        bw_pct = s_bw.val
        nsamp = int(s_nspec.val)
        intensity, tx, ty, aperture_local, x_m_local, y_m_local = compute_and_update_all(
            tf, sp, fa, mesh_on, mesh_p, bw_pct, nsamp,
            im_ff, im_amp, im_phase, ax_ff, cbar_ff, cbar_amp, cbar_phase,
            db_floor, amp_db_floor, theta_lim)
        save_aperture_plot(aperture_local, x_m_local, y_m_local, out_amp='interactive_aperture_amp.png', out_phase='interactive_aperture_phase.png')
        save_plot(intensity, tx, ty, outpath='interactive_farfield.png', db=True, db_floor=db_floor, theta_lim=theta_lim)
        print('Saved interactive_aperture_amp.png, interactive_aperture_phase.png, interactive_farfield.png')

    b_save.on_clicked(on_save)

    plt.show()


if __name__ == '__main__':
    main()
