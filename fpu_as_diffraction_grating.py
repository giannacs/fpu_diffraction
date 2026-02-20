"""
Compute far-field diffraction pattern from an FPU acting like a diffraction grating.

Produces a 2D Fraunhofer (far-field) intensity pattern for a focal-plane
array of square tiles inside a circular FPU. Tile frames have a small
height (phase step) which creates diffraction/grating effects.

Example: run the script to save `diffraction_pattern.png` and print a brief summary.
"""

import numpy as np
import os
try:
	import matplotlib.pyplot as plt
except Exception:
	plt = None


def default_tile_occupancy(rows=5, cols=5):
	# True = tile present
	occ = np.ones((rows, cols), dtype=bool)
	# First and last columns: only rows 1,2,3 populated (0-based rows 1..3)
	occ[0, 0] = False
	occ[4, 0] = False
	occ[0, 4] = False
	occ[4, 4] = False
	return occ

frequency=95e9
c = 299792458.0
lam = c / frequency  # meters
lam_mm = lam * 1e3
def compute_far_field(
	frequency=95e9,
	plate_scale_mm_per_deg=14.8,
	fpu_diam_deg=25.5,
	tile_deg=3.5,
	rows=5,
	cols=5,
	occupancy=None,
	sigma_deg=0.166,
	frame_height_mm=lam_mm,
	frame_thickness_mm=2.0,
	grid_N=1024,
	pad_factor=2,
):
	"""Return (intensity, theta_x_deg, theta_y_deg) arrays.

	intensity: 2D numpy array (shape = (Npad, Npad))
	theta_x_deg, theta_y_deg: 1D arrays giving angular coordinates in degrees
	"""

	c = 299792458.0
	lam = c / frequency  # meters
	lam_mm = lam * 1e3

	# Convert sizes to mm
	fpu_diam_mm = fpu_diam_deg * plate_scale_mm_per_deg
	tile_mm = tile_deg * plate_scale_mm_per_deg

	# Interpret `sigma_deg` as the desired far-field beam sigma (degrees).
	# For a Gaussian aperture illumination with sigma_x (length), the
	# far-field intensity is Gaussian with sigma_theta = lambda / (2*sqrt(2)*pi*sigma_x).
	# Solve for sigma_x given desired sigma_theta (in radians).
	sigma_theta_rad = np.radians(sigma_deg)
	if sigma_theta_rad <= 0:
		sigma_x_mm = fpu_diam_mm / 2.0
	else:
		sigma_x_m = (lam) / (2.0 * np.sqrt(2.0) * np.pi * sigma_theta_rad)
		sigma_x_mm = sigma_x_m * 1e3

	# The aperture is illuminated by a truncated Gaussian (the circular FPU
	# aperture will truncate this Gaussian). Use sigma_x_mm for the focal-plane
	# illumination width.
	sigma_mm = sigma_x_mm

	if occupancy is None:
		occupancy = default_tile_occupancy(rows, cols)

	# Set computational grid covering the FPU circle
	N = grid_N
	L = fpu_diam_mm
	dx = L / N
	x = (np.arange(N) - N // 2) * dx
	X, Y = np.meshgrid(x, x)

	# Circular FPU aperture mask
	R = np.sqrt(X * X + Y * Y)
	circle_mask = (R <= (fpu_diam_mm / 2)).astype(float)

	# Gaussian illumination centered on the focal plane
	gauss = np.exp(-0.5 * (R ** 2) / (sigma_mm ** 2))

	# Start with zero complex field on the focal plane
	field = np.zeros((N, N), dtype=complex)

	# Tile grid centers (tile pitch assumed equal to tile size)
	pitch = tile_mm
	cx = (np.arange(cols) - (cols - 1) / 2.0) * pitch
	cy = (np.arange(rows) - (rows - 1) / 2.0) * pitch

	# For each tile, add tile area (flat) and frame (phase step)
	for i_col, x0 in enumerate(cx):
		for j_row, y0 in enumerate(cy):
			if not occupancy[j_row, i_col]:
				continue

			# Local coordinates relative to tile center
			Xr = X - x0
			Yr = Y - y0
			inside_tile = (np.abs(Xr) <= tile_mm / 2) & (np.abs(Yr) <= tile_mm / 2)

			# Frame: narrow border around the tile
			inner_half = (tile_mm / 2) - frame_thickness_mm
			if inner_half <= 0:
				inner_half = 0
			inside_inner = (np.abs(Xr) <= inner_half) & (np.abs(Yr) <= inner_half)
			frame_region = inside_tile & (~inside_inner)

			# Tile area (no phase shift)
			field[inside_tile] += 1.0

			# Apply a phase step in frame region due to raised frame height
			if frame_height_mm != 0:
				k = 2 * np.pi / lam_mm
				phase = np.exp(1j * k * frame_height_mm)
				field[frame_region] = phase

	# Multiply by illumination and FPU circular mask
	field = field * gauss * circle_mask

	# Zero-pad for better sampling in Fourier domain
	Npad = int(pad_factor * N)
	A_padded = np.zeros((Npad, Npad), dtype=complex)
	start = (Npad - N) // 2
	A_padded[start : start + N, start : start + N] = field

	# Compute FFT (Fraunhofer): scale by sampling area dx*dx
	E = np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(A_padded))) * (dx * dx)
	intensity = np.abs(E) ** 2

	# Spatial frequency axes -> angle (radians) via sin(theta) = lambda * f
	fx = np.fft.fftshift(np.fft.fftfreq(Npad, d=dx))
	fy = fx.copy()
	# keep argument in [-1,1] for arcsin
	argx = lam_mm * fx
	argy = lam_mm * fy
	argx = np.clip(argx, -0.999999, 0.999999)
	argy = np.clip(argy, -0.999999, 0.999999)
	theta_x = np.degrees(np.arcsin(argx))
	theta_y = np.degrees(np.arcsin(argy))

	# Also return the focal-plane complex field and focal-plane coords (deg)
	x_deg = x / plate_scale_mm_per_deg
	y_deg = x_deg.copy()

	return intensity, theta_x, theta_y, field, x_deg, y_deg


def save_plot(
	intensity,
	theta_x,
	theta_y,
	outpath="diffraction_pattern.png",
	db=True,
	db_floor=-60.0,
	swap_xy=True,
	cb_top_zero=True,
	theta_lim=(-20.0, 20.0),
):
	if plt is None:
		print("matplotlib not available; skipping image save")
		return

	# Normalize to peak and convert to dB if requested
	eps = 1e-12
	Ipeak = intensity.max() if intensity.size else 1.0
	if Ipeak <= 0:
		Ipeak = eps

	if db:
		with np.errstate(divide="ignore"):
			I_db = 10.0 * np.log10(np.maximum(intensity, eps) / Ipeak)
		I_db = np.maximum(I_db, db_floor)
		disp = I_db
		cmap = "inferno"
		cb_label = r"dB $B_T^{(\mathrm{peak})}$"
		title = r"$\hat{B}_T$"
	else:
		disp = intensity / Ipeak
		cmap = "inferno"
		cb_label = "Intensity (rel. to peak)"
		title = "Far-field diffraction pattern (normalized)"

	# Optionally swap axes to display y' horizontal, x' vertical as in attached figure
	if swap_xy:
		disp_plot = np.transpose(disp)
		x_axis = theta_y
		y_axis = theta_x
		xlabel = "y' [deg]"
		ylabel = "x' [deg]"
	else:
		disp_plot = disp
		x_axis = theta_x
		y_axis = theta_y
		xlabel = "Theta X (deg)"
		ylabel = "Theta Y (deg)"

	# Limit axes to requested angular range by slicing the array
	tmin, tmax = float(theta_lim[0]), float(theta_lim[1])
	# find indices in x_axis (columns) and y_axis (rows)
	ix = np.where((x_axis >= tmin) & (x_axis <= tmax))[0]
	iy = np.where((y_axis >= tmin) & (y_axis <= tmax))[0]
	if ix.size and iy.size:
		disp_plot = disp_plot[iy[0] : iy[-1] + 1, ix[0] : ix[-1] + 1]
		extent = [x_axis[ix[0]], x_axis[ix[-1]], y_axis[iy[0]], y_axis[iy[-1]]]
	else:
		# fallback to full extent
		extent = [x_axis[0], x_axis[-1], y_axis[0], y_axis[-1]]

	plt.figure(figsize=(8, 8), facecolor="0.2")
	ax = plt.gca()
	if db:
		im = ax.imshow(
			disp_plot,
			origin="lower",
			extent=extent,
			cmap=cmap,
			aspect="equal",
			vmin=db_floor,
			vmax=0.0,
		)
	else:
		im = ax.imshow(disp_plot, origin="lower", extent=extent, cmap=cmap, aspect="equal")
	cbar = plt.colorbar(im, label=cb_label)
	# colorbar ticks: from floor to 0 dB
	if db and cb_top_zero:
		ticks = np.linspace(db_floor, 0.0, num=int(abs(db_floor) // 10) + 1)
		cbar.set_ticks(ticks)
	ax.set_xlabel(xlabel)
	ax.set_ylabel(ylabel)
	ax.set_title(title, pad=12)
	plt.tight_layout()
	plt.savefig(outpath, dpi=300)
	plt.close()


def save_aperture_plot(
	field,
	x_deg,
	y_deg,
	out_amp="aperture_amplitude.png",
	out_phase="aperture_phase.png",
	amp_db_floor=-60.0,
	unwrap_phase=False,
):
	if plt is None:
		print("matplotlib not available; skipping aperture save")
		return

	amp = np.abs(field)
	ph = np.angle(field)

	# Convert amplitude to dB relative to peak: 10*log10(|E|/|E|_max)
	eps = 1e-12
	apeak = amp.max() if amp.size else eps
	apeak = max(apeak, eps)
	amp_db = 10.0 * np.log10(np.maximum(amp, eps) / apeak)
	amp_db = np.maximum(amp_db, amp_db_floor)

	# Phase in degrees
	ph_deg = np.degrees(ph)
	if unwrap_phase:
		ph_deg = np.unwrap(ph_deg, axis=0)
		ph_deg = np.unwrap(ph_deg, axis=1)

	extent = [x_deg[0], x_deg[-1], y_deg[0], y_deg[-1]]

	# Amplitude (dB)
	plt.figure(figsize=(6, 5))
	im1 = plt.imshow(amp_db, origin="lower", extent=extent, cmap="inferno", aspect="auto", vmin=amp_db_floor, vmax=0.0)
	c1 = plt.colorbar(im1, label="Amplitude (dB rel. peak)")
	c1.set_ticks(np.linspace(amp_db_floor, 0.0, int(abs(amp_db_floor) // 10) + 1))
	plt.xlabel("Focal-plane X (deg)")
	plt.ylabel("Focal-plane Y (deg)")
	plt.title("Aperture amplitude (dB, rel. peak)")
	plt.tight_layout()
	plt.savefig(out_amp, dpi=300)
	plt.close()

	# Phase (degrees)
	plt.figure(figsize=(6, 5))
	im2 = plt.imshow(ph_deg, origin="lower", extent=extent, cmap="twilight", aspect="auto", vmin=-180.0, vmax=180.0)
	c2 = plt.colorbar(im2, label="Phase (deg)")
	c2.set_ticks(np.linspace(-180, 180, 9))
	plt.xlabel("Focal-plane X (deg)")
	plt.ylabel("Focal-plane Y (deg)")
	plt.title("Aperture phase (deg)")
	plt.tight_layout()
	plt.savefig(out_phase, dpi=300)
	plt.close()


if __name__ == "__main__":
		intensity, tx, ty, field, x_deg, y_deg = compute_far_field()
		# Save aperture amplitude and phase (focal-plane) prior to FFT
		save_aperture_plot(field, x_deg, y_deg, out_amp="aperture_amplitude.png", out_phase="aperture_phase.png",amp_db_floor=-3.5)
		# Save a dB-scaled, peak-normalized far-field image (colorscale -70..0 dB)
		out_db = "diffraction_pattern_db.png"
		save_plot(intensity, tx, ty, outpath=out_db, db=True, db_floor=-70.0)
		print(f"Saved aperture images and dB diffraction image. Shapes: aperture={field.shape}, farfield={intensity.shape}")

