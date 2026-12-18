"""Simulated rotating ring: channel data from the frequency-domain simulator of zea.

A thick-walled tube along the elevational axis (y) rotates about its own axis in
weak static background speckle, so that the axial velocity varies linearly across
the ring.
"""

import os

os.environ.setdefault("KERAS_BACKEND", "jax")
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

from dataclasses import dataclass

import numpy as np


@dataclass
class RotatingRing:
    """Acquisition and phantom; the defaults are those of the paper. SI units."""

    n_elements: int = 32                   # per side of the matrix array
    pitch: float = 0.3e-3
    center_frequency: float = 3.0e6
    sound_speed: float = 1540.0
    angles_deg: tuple = (-12, -6, 0, 6, 12)  # all combinations in x and y
    virtual_source: float = -12e-3         # behind the array
    volume_rate: float = 1000.0
    prf: float = 10_000.0                  # within one volume (stored only)
    noise_db: float = -50.0                # relative to the peak RF amplitude

    centre: tuple = (0.0, 0.0, 18e-3)
    radius: float = 6e-3                   # mean radius of the wall
    half_wall: float = 1.2e-3
    length: float = 10e-3                  # along y
    ring_density: float = 10.0             # scatterers per mm^3
    background_density: float = 2.0
    background_db: float = -30.0           # background speckle relative to the ring
    nyquist_fraction: float = 0.6          # peak axial velocity / Doppler Nyquist velocity
    xlims: tuple = (-10e-3, 10e-3)         # region filled with background scatterers
    ylims: tuple = (-10e-3, 10e-3)
    zlims: tuple = (6e-3, 30e-3)
    seed: int = 0

    @property
    def sampling_frequency(self):
        return 4 * self.center_frequency

    @property
    def nyquist_velocity(self):
        return self.sound_speed * self.volume_rate / (4 * self.center_frequency)

    @property
    def omega(self):
        """Angular velocity about +y (rad/s)."""
        return self.nyquist_fraction * self.nyquist_velocity / (self.radius + self.half_wall)

    # -- phantom ------------------------------------------------------------
    def _rotation(self, frame):
        a = self.omega * frame / self.volume_rate
        return np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])

    def in_wall(self, points):
        """Points [..., 3] at the radius of the wall, at any y. Rotation leaves this unchanged."""
        q = points - np.array(self.centre)
        return np.abs(np.hypot(q[..., 0], q[..., 2]) - self.radius) < self.half_wall

    def inside(self, points):
        """Points [..., 3] inside the ring."""
        return self.in_wall(points) & (np.abs(points[..., 1] - self.centre[1]) < self.length / 2)

    def velocity_towards_probe(self, points):
        """True axial velocity (m/s) of points [..., 3], positive towards the probe."""
        return self.omega * (points[..., 0] - self.centre[0])

    def _build_scatterers(self, rng):
        r_in, r_out = self.radius - self.half_wall, self.radius + self.half_wall
        volume_mm3 = np.pi * ((r_out * 1e3) ** 2 - (r_in * 1e3) ** 2) * self.length * 1e3
        n = int(self.ring_density * volume_mm3)
        r = np.sqrt(rng.uniform(r_in ** 2, r_out ** 2, n))
        angle = 2 * np.pi * rng.random(n)
        y = rng.uniform(-self.length / 2, self.length / 2, n)
        ring = np.stack([r * np.cos(angle), y, r * np.sin(angle)], -1)
        ring_amplitude = rng.standard_normal(n).astype(np.float32)

        margin = 1.5e-3
        low, high = (np.array([lim[i] for lim in (self.xlims, self.ylims, self.zlims)]) for i in (0, 1))
        low, high = low - margin, high + margin
        background = rng.uniform(low, high, (int(self.background_density * np.prod((high - low) * 1e3)), 3))
        background = background[~self.inside(background)]
        # the speckle level scales with the square root of the scatterer density
        level = 10 ** (self.background_db / 20) * np.sqrt(self.ring_density / self.background_density)
        amplitude = (level * rng.standard_normal(len(background))).astype(np.float32)
        return ring, ring_amplitude, background.astype(np.float32), amplitude

    # -- acquisition ----------------------------------------------------------
    def _acquisition(self):
        from zea.beamform.delays import compute_t0_delays_focused

        e = (np.arange(self.n_elements) - (self.n_elements - 1) / 2) * self.pitch
        ex, ey = np.meshgrid(e, e, indexing="ij")
        probe = np.stack([ex.ravel(), ey.ravel(), np.zeros(ex.size)], -1).astype(np.float32)
        ax, ay = np.meshgrid(np.deg2rad(self.angles_deg), np.deg2rad(self.angles_deg), indexing="ij")
        sx, sy = np.sin(ax.ravel()), np.sin(ay.ravel())
        polar = np.arcsin(np.clip(np.hypot(sx, sy), 0, 1)).astype(np.float32)
        azimuth = np.arctan2(sy, sx).astype(np.float32)
        n_tx = len(polar)
        origins = np.zeros((n_tx, 3), np.float32)
        focus = np.full(n_tx, self.virtual_source, np.float32)
        delays = compute_t0_delays_focused(origins, focus, probe, polar, azimuth,
                                           sound_speed=self.sound_speed).astype(np.float32)
        return dict(
            probe_geometry=probe, center_frequency=self.center_frequency,
            sampling_frequency=self.sampling_frequency, demodulation_frequency=self.center_frequency,
            sound_speed=self.sound_speed, polar_angles=polar, azimuth_angles=azimuth, t0_delays=delays,
            initial_times=np.zeros(n_tx, np.float32), focus_distances=focus, transmit_origins=origins,
            tx_apodizations=np.ones((n_tx, len(probe)), np.float32))

    @property
    def n_samples(self):
        depth = np.sqrt(self.xlims[1] ** 2 + self.ylims[1] ** 2 + self.zlims[1] ** 2)
        return int(np.ceil(2.4 * depth / self.sound_speed * self.sampling_frequency / 64) * 64)

    def parameters(self):
        """zea.Parameters of the acquisition; set a grid with `beamforming.set_grid`."""
        import zea

        acq = self._acquisition()
        return zea.Parameters(**acq, n_el=len(acq["probe_geometry"]), n_tx=len(acq["polar_angles"]),
                              n_ax=self.n_samples, n_ch=1, element_width=self.pitch)

    def simulate(self, n_frames, chunk=512, verbose=True):
        """Channel data [T, tx, samples, elements, 1], float32."""
        import jax
        from zea.simulator import simulate_rf

        acq = self._acquisition()
        n_tx, n_el = acq["tx_apodizations"].shape
        t_peak = np.asarray(self.parameters().t_peak, np.float32)
        simulator = jax.jit(simulate_rf, static_argnames=["apply_lens_correction", "n_ax",
                                                          "noise_level_db", "tgc_max_db"])
        fixed = dict(probe_geometry=acq["probe_geometry"], apply_lens_correction=False, lens_thickness=1e-3,
                     lens_sound_speed=1000.0, sound_speed=self.sound_speed, n_ax=self.n_samples,
                     center_frequency=self.center_frequency, sampling_frequency=self.sampling_frequency,
                     element_width=self.pitch, attenuation_coef=0.0, initial_times=np.zeros(1, np.float32))
        ring, ring_amp, background, background_amp = self._build_scatterers(np.random.default_rng(self.seed))
        amplitude = np.concatenate([background_amp, ring_amp])
        n_pad = -len(amplitude) % chunk                          # equal chunks: one compilation
        amplitude = np.concatenate([amplitude, np.zeros(n_pad, np.float32)])

        rf = np.zeros((n_frames, n_tx, self.n_samples, n_el, 1), np.float32)
        for f in range(n_frames):
            moved = (ring @ self._rotation(f).T + np.array(self.centre)).astype(np.float32)
            position = np.concatenate([background, moved])
            position = np.concatenate([position, np.tile(position[:1], (n_pad, 1))])
            for tx in range(n_tx):
                for i in range(0, len(position), chunk):
                    rf[f, tx] += np.asarray(simulator(
                        scatterer_positions=position[i:i + chunk], scatterer_magnitudes=amplitude[i:i + chunk],
                        t0_delays=acq["t0_delays"][tx:tx + 1], tx_apodizations=acq["tx_apodizations"][tx:tx + 1],
                        t_peak=t_peak[tx:tx + 1], **fixed))[0]
            noise = np.random.default_rng(self.seed + 1000 + f).standard_normal(rf[f].shape)
            rf[f] += (10 ** (self.noise_db / 20) * np.abs(rf[f]).max()) * noise.astype(np.float32)
            if verbose:
                print(f"\r  simulated volume {f + 1}/{n_frames}", end="" if f + 1 < n_frames else "\n", flush=True)
        return rf

    def save(self, path, rf):
        """Write channel data to a zea .hdf5 file."""
        import zea

        acq = self._acquisition()
        probe = acq.pop("probe_geometry")
        n_tx = rf.shape[1]
        intervals = np.full((len(rf), n_tx), 1.0 / self.prf, np.float32)
        intervals[:, -1] = 1.0 / self.volume_rate - (n_tx - 1) / self.prf
        zea.File.create(
            path, data={"raw_data": rf}, scan=dict(acq, time_to_next_transmit=intervals),
            probe=dict(name=f"simulated_matrix_{self.n_elements}x{self.n_elements}", type="matrix",
                       probe_center_frequency=self.center_frequency, probe_geometry=probe,
                       element_width=self.pitch, element_height=self.pitch),
            us_machine="zea simulate_rf", description="Simulated rotating ring",
            overwrite=True, ignore_warnings=True)
