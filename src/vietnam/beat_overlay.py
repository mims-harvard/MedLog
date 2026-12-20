"""Figure 3i (Vietnam): median beat morphology of dismissed alerts vs. the non-alert baseline.

Analysis: for the representative subject, the dismissed alerts (within 6 h before the Ablett 4 transition)
and the non-alert baseline windows are defined as for panel a (:mod:`src.vietnam.waveforms`). For each of
the two groups the medoid window is found the same way, and its middle beat (peak to next peak, min-max
normalised) is exported in real time from the systolic peak, with the heart rate implied by its length.

Plot: the two beats overlaid, drawn from ``fig3i_beat_morphology.csv`` alone.
"""

from __future__ import annotations

import logging
import warnings
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.signal import find_peaks

from src.figures.style import save_pdf_svg_png
from src.vietnam.waveforms import (
    FS,
    WAVEFORM_RC,
    WINDOW_ROWS,
    PPGRecording,
    bandpass,
    baseline_times,
    dismissed_alerts,
    open_recording,
    stitch_pleth,
    subject_alerts,
    waveform_subject,
)

logger = logging.getLogger(__name__)

C_ORANGE = "#F28E2B"
C_GREEN = "#59A14F"

# The style of panel a, with Arial as the only sans-serif font.
BEAT_OVERLAY_RC = {**WAVEFORM_RC, "font.sans-serif": ["Arial"]}


def medoid_middle_beat(
    recording: PPGRecording, times: list[pd.Timestamp]
) -> tuple[np.ndarray | None, np.ndarray | None, float | None, int]:
    """(time from the systolic peak in ms, normalised beat, heart rate, windows used) of the medoid window.

    The beat runs from the middle peak of the medoid window to the next peak; the heart rate is 60 s
    divided by the beat length.
    """
    dt, n_entries = recording.medoid_window(times)
    if dt is None:
        return None, None, None, 0

    chunk = recording.chunk(dt, WINDOW_ROWS // 2)
    if chunk is None:
        return None, None, None, n_entries
    signal = stitch_pleth(chunk)
    if len(signal) < 300:
        return None, None, None, n_entries
    try:
        sig = bandpass(signal)
    except Exception:  # a window that cannot be filtered gives no beat
        return None, None, None, n_entries

    sig_z = (sig - sig.mean()) / (sig.std() + 1e-9)
    peaks, _ = find_peaks(sig_z, distance=int(0.33 * FS), prominence=0.4)
    if len(peaks) < 4:
        return None, None, None, n_entries

    mid = len(peaks) // 2
    beat = sig[peaks[mid] : peaks[mid + 1]]
    if len(beat) < 20:
        return None, None, None, n_entries

    bmin, bmax = beat.min(), beat.max()
    if bmax > bmin:
        beat = (beat - bmin) / (bmax - bmin)

    t_ms = np.arange(len(beat)) / FS * 1000
    hr = 60.0 / (len(beat) / FS)
    return t_ms, beat, hr, n_entries


def compute_source_data() -> dict[str, pd.DataFrame]:
    """The middle beat of the medoid window of the dismissed alerts and of the baseline."""
    subject = waveform_subject()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # scipy and pandas warnings of windows that are skipped anyway
        sa = subject_alerts(subject)
        recording = open_recording(subject)
        t_b, beat_b, hr_b, n_b = medoid_middle_beat(recording, list(dismissed_alerts(sa)["alert_dt"]))
        t_d, beat_d, hr_d, n_d = medoid_middle_beat(recording, baseline_times(sa))

    for name, hr, n in (("Dismissed", hr_b, n_b), ("Baseline", hr_d, n_d)):
        if hr is None:
            logger.info("%-10s no beat (medoid of %d windows)", f"{name}:", n)
        else:
            logger.info("%-10s HR=%.0f, medoid of %d windows", f"{name}:", hr, n)

    rows = []
    for condition, t_arr, beat, hr in [
        ("Dismissed alert", t_b, beat_b, hr_b),
        ("Non-alert baseline", t_d, beat_d, hr_d),
    ]:
        if t_arr is None or beat is None:
            continue
        for ti, bi in zip(t_arr, beat):
            rows.append({
                "condition": condition,
                "time_from_systolic_peak_ms": ti,
                "normalized_ppg_amplitude": bi,
                "heart_rate_bpm": round(hr, 1) if hr else np.nan,
            })
    return {"fig3i_beat_morphology.csv": pd.DataFrame(rows)}


def plot_beat_overlay(tables: dict[str, pd.DataFrame], out_dir: Path) -> None:
    """Panel i: the dismissed-alert beat (orange) and the baseline beat (green), overlaid."""
    table = tables["fig3i_beat_morphology.csv"]
    mpl.rcParams.update(BEAT_OVERLAY_RC)
    dismissed = table[table["condition"] == "Dismissed alert"]
    baseline = table[table["condition"] == "Non-alert baseline"]
    t_b, beat_b = dismissed["time_from_systolic_peak_ms"].to_numpy(), dismissed["normalized_ppg_amplitude"].to_numpy()
    t_d, beat_d = baseline["time_from_systolic_peak_ms"].to_numpy(), baseline["normalized_ppg_amplitude"].to_numpy()

    fig, ax = plt.subplots(figsize=(1.5, 2.8))
    fig.subplots_adjust(left=0.15, right=0.95, top=0.95, bottom=0.25)
    ax.plot(t_b, beat_b, color=C_ORANGE, lw=2.0, label="Dismissed alert")
    ax.plot(t_d, beat_d, color=C_GREEN, lw=2.0, label="Non-alert baseline")

    ax.set_xlim(0, max(t_b.max(), t_d.max()))  # tight to the longer beat
    ax.set_xlabel("Time from systolic peak (ms)")
    ax.set_ylabel("Normalized PPG amplitude")
    ax.set_ylim(-0.08, 1.08)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.yaxis.grid(True, linestyle="--", linewidth=0.4, alpha=0.5, color="#ccc")
    ax.set_axisbelow(True)
    ax.legend(fontsize=5.5, loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=1, frameon=False)
    save_pdf_svg_png(fig, out_dir / "fig3i_beat_morphology")
