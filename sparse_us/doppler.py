"""Axial Doppler velocity from complex IQ blocks [Z, X, Y, T]."""

import numpy as np


def remove_clutter(iq, n_components=2):
    """Remove the leading singular components of the spatiotemporal Casorati matrix."""
    casorati = iq.reshape(-1, iq.shape[-1]).astype(np.complex128)
    _, v = np.linalg.eigh(casorati.conj().T @ casorati)
    v = v[:, ::-1][:, :n_components]
    return (casorati - (casorati @ v) @ v.conj().T).reshape(iq.shape).astype(np.complex64)


def axial_velocity(iq, sound_speed, center_frequency, volume_rate):
    """Lag-one autocorrelation estimate. Returns the velocity in m/s (positive
    towards the probe) and the power."""
    r1 = np.sum(iq[..., :-1] * np.conj(iq[..., 1:]), axis=-1)
    power = np.sum(np.abs(iq).astype(np.float64) ** 2, axis=-1)
    nyquist = sound_speed * volume_rate / (4 * center_frequency)
    return (-nyquist * np.angle(r1) / np.pi).astype(np.float32), power.astype(np.float32)


def read_acquisition(path):
    """Sound speed, centre frequency and volume rate stored in a zea .hdf5 file."""
    import h5py
    import hdf5plugin  # noqa: F401  (registers the compression filters used by zea)

    with h5py.File(path, "r") as f:
        scans = []
        f.visititems(lambda name, obj: scans.append(name) if name.split("/")[-1] == "scan"
                     and isinstance(obj, h5py.Group) and "sound_speed" in obj else None)
        if not scans:
            raise ValueError(f"no scan parameters in {path}")
        scan = f[scans[0]]
        intervals = np.atleast_2d(np.asarray(scan["time_to_next_transmit"], float))
        return float(scan["sound_speed"][()]), float(scan["center_frequency"][()]), 1.0 / intervals[0].sum()
