"""Azimuth recovery from synthetic complex snapshots with a coherent reflection."""

import numpy as np

GRID = np.arange(-70, 71)
ARRAY = np.indices((4, 4)).reshape(2, -1)
SUBARRAY = np.indices((3, 3)).reshape(2, -1)


def steering(degrees, elements):
    """Half-wavelength spacing, known elevation of 20 degrees."""
    a = np.deg2rad(degrees)
    uv = np.stack([np.cos(a), np.sin(a)], axis=-1) * np.cos(np.deg2rad(20))
    return np.exp(1j * np.pi * (uv @ elements))


def smooth(cov):
    """Average four overlapping subarrays and their reversed conjugates."""
    indices = np.arange(16).reshape(4, 4)
    blocks = []
    for i in (0, 1):
        for j in (0, 1):
            ix = indices[i : i + 3, j : j + 3].ravel()
            blocks.append(cov[:, ix, :][:, :, ix])
    mean = np.mean(blocks, axis=0)
    return (mean + mean[:, ::-1, ::-1].conj()) / 2


def peaks(cov, method, paths=1):
    if method == "smoothed":
        cov = smooth(cov)
        grid = steering(GRID, SUBARRAY)
    else:
        grid = steering(GRID, ARRAY)
    if method == "bartlett":
        power = np.einsum("gm,nmg->ng", grid.conj(), cov @ grid.T).real
    else:
        # A coherent pair has rank one until subarray averaging decorrelates it.
        count = paths if method == "smoothed" else 1
        vectors = np.linalg.eigh(cov)[1][:, :, -count:]
        power = (abs(grid.conj() @ vectors) ** 2).sum(-1)
    if method == "smoothed" and paths == 2:
        # Estimate two peaks then select the stronger path by least-squares power.
        peak1 = power.argmax(1)
        masked = np.where(abs(GRID[None, :] - GRID[peak1, None]) < 10, -np.inf, power)
        peak2 = masked.argmax(1)
        pair = np.stack([peak1, peak2], axis=-1)
        inv = np.linalg.pinv(grid[pair].transpose(0, 2, 1))
        gain = np.diagonal(
            inv @ cov @ inv.conj().transpose(0, 2, 1), axis1=1, axis2=2
        ).real
        return GRID[pair[np.arange(len(pair)), gain.argmax(1)]]
    return GRID[power.argmax(1)]


def experiment():
    rng = np.random.default_rng(123)
    n = 240
    direct = rng.uniform(-50, 50, n)
    reflected = direct - np.sign(direct) * rng.uniform(22, 57, n)
    phase = np.exp(2j * np.pi * rng.random((n, 1)))
    tone = np.exp(2j * np.pi * rng.random((n, 1, 24)))
    noise = (
        rng.normal(size=(n, 16, 24)) + 1j * rng.normal(size=(n, 16, 24))
    ) / np.sqrt(2)
    scores = []
    for gain in (0.0, 0.65):
        channel = steering(direct, ARRAY) + gain * phase * steering(reflected, ARRAY)
        for snr in (0, 10, 20):
            iq = channel[:, :, None] * tone + noise * 10 ** (-snr / 20)
            cov = iq @ iq.conj().transpose(0, 2, 1) / iq.shape[-1]
            row = {"reflection_amplitude": gain, "snr_db": snr}
            for method in ("bartlett", "music", "smoothed"):
                error = peaks(cov, method, 1 + int(gain > 0)) - direct
                row[method + "_rmse_deg"] = round(float(np.sqrt(np.mean(error**2))), 3)
            scores.append(row)
    return scores
