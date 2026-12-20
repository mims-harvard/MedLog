"""Figure 3a (Vietnam): raw PPG waveforms of a representative patient, by alert group.

Analysis: for the configured subject (``conf.vietnam.waveform_subject``, Subject 2 in the paper) the
alerts in the raw alert export are split into four groups:

* confirmed alerts: "Change Ablett score" at recorded grade 4. The first of them is taken as the subject's
  Ablett 4 transition;
* dismissed alerts: "False Alert" or "No Idea" at recorded grade 3, within 6 h before that transition;
* false positive alerts: recorded grade 3 and a label other than "Change Ablett score" or a noise label
  (any label containing "noise"), more than 6 h from the transition;
* non-alert baseline: one window per minute in six stable grade 3 periods.

Every window (30 one-second rows of the SmartCare PPG export around the target time) is reduced to its
median resampled beat. The group's medoid window (smallest summed correlation distance to the others) is
shown as a band-passed, min-max normalised waveform with its heart rate.

Plot: a 2x2 grid with the first 5 s of the four medoid waveforms, drawn from ``fig3a_ppg_waveforms.csv``
alone.

The PPG helpers (file index, windows, median beats, medoid) are shared with panel i
(:mod:`src.vietnam.beat_overlay`).
"""

from __future__ import annotations

import contextlib
import json
import logging
import warnings
from collections.abc import Iterable
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt, find_peaks, resample
from scipy.spatial.distance import pdist, squareform

from src.figures.style import save_pdf_svg_png

logger = logging.getLogger(__name__)

FS = 100  # PPG sampling rate (Hz); every row of a SmartCare CSV holds one second (100 samples)
WINDOW_ROWS = 30  # rows (seconds) around the target time used to find beats
WAVEFORM_SEC = 10  # length of the window that is filtered and normalised
PANEL_SEC = 5  # the panel shows, and the source data hold, the first 5 s of that window
BEAT_RESAMPLE = 80  # samples per resampled beat
TIMEZONE = "Asia/Bangkok"  # the export's local time (ICT)

# Stable Ablett grade 3 periods of the representative subject, chosen by inspecting its recording days.
# They are meaningful for this subject only.
BASELINE_SUBJECT = "24EIc-003-002"
BASELINE_PERIODS = [
    ("2025-03-05 10:15", "2025-03-05 11:30"),
    ("2025-03-12 08:45", "2025-03-12 12:50"),
    ("2025-03-13 08:55", "2025-03-13 13:00"),
    ("2025-03-14 08:35", "2025-03-14 11:50"),
    ("2025-03-18 08:55", "2025-03-18 11:05"),
    ("2025-03-19 08:45", "2025-03-19 11:00"),
]
BASELINE_MIN_GAP_SEC = 300  # minimum distance (s) of a baseline window from an alert

C_ORANGE = "#e07a5f"
C_GREEN = "#81b29a"

# Panel order (2x2, row by row) and line colour of each alert group.
COHORTS = [
    ("Confirmed alerts", C_ORANGE),
    ("Dismissed alerts", C_ORANGE),
    ("False positive alert", C_GREEN),
    ("Non-alert baseline", C_GREEN),
]

# matplotlib style of panels a and i (panel i with Arial as the only sans-serif font).
WAVEFORM_RC = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 7,
    "axes.titlesize": 8,
    "axes.labelsize": 7,
    "xtick.labelsize": 6.5,
    "ytick.labelsize": 6.5,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.05,
    "axes.linewidth": 0.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "xtick.major.width": 0.5,
    "ytick.major.width": 0.5,
    "xtick.major.size": 2.5,
    "ytick.major.size": 2.5,
}


# ---------------------------------------------------------------------------
# Raw PPG: file index, windows, beats and medoids (shared with panel i)
# ---------------------------------------------------------------------------


def bandpass(sig: np.ndarray, lo: float = 0.5, hi: float = 8.0, fs: int = FS, order: int = 3) -> np.ndarray:
    """Zero-phase Butterworth band-pass filter (0.5-8 Hz)."""
    b, a = butter(order, [lo / (fs / 2), hi / (fs / 2)], btype="band")
    return filtfilt(b, a, sig)


def stitch_pleth(chunk: pd.DataFrame) -> np.ndarray:
    """Concatenate the one-second ``pleth`` arrays of a chunk; unreadable rows become NaN and are dropped."""
    signal: list[float] = []
    for val in chunk["pleth"]:
        try:
            signal.extend(json.loads(val) if isinstance(val, str) else [val])
        except Exception:  # a malformed row counts as one second of missing samples
            signal.extend([np.nan] * 100)
    signal_arr = np.array(signal, dtype=float)
    return signal_arr[~np.isnan(signal_arr)]


class PPGRecording:
    """The SmartCare PPG export of one subject: an index of its CSV files and a cache of the files read."""

    def __init__(self, subject_dir: Path) -> None:
        self.files = self._build_file_index(subject_dir)
        self._frames: dict[Path, pd.DataFrame] = {}

    @staticmethod
    def _build_file_index(subject_dir: Path) -> list[tuple[pd.Timestamp, pd.Timestamp, Path]]:
        """(first, last, path) of every PPG file of at least 5 kB, in path order; unreadable files are skipped."""
        index = []
        for fp in sorted(subject_dir.rglob("PPG/SmartCareCsv_*.csv")):
            if fp.stat().st_size < 5000:
                continue
            with contextlib.suppress(Exception):
                df = pd.read_csv(fp, usecols=["timestamp"])
                first = pd.to_datetime(df["timestamp"].iloc[0], utc=True).tz_convert(TIMEZONE)
                last = pd.to_datetime(df["timestamp"].iloc[-1], utc=True).tz_convert(TIMEZONE)
                index.append((first, last, fp))
        return index

    def _frame(self, fpath: Path) -> pd.DataFrame:
        if fpath not in self._frames:
            df = pd.read_csv(fpath, usecols=["timestamp", "pleth"])
            df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True).dt.tz_convert(TIMEZONE)
            self._frames[fpath] = df
        return self._frames[fpath]

    def chunk(self, target_dt: pd.Timestamp, half_rows: int) -> pd.DataFrame | None:
        """Up to ``2 * half_rows`` rows around the row closest to ``target_dt`` (None if it is > 2 min away)."""
        for first, last, fp in self.files:
            if first <= target_dt <= last:
                df = self._frame(fp)
                diffs = (df["timestamp"] - target_dt).abs()
                c = diffs.idxmin()
                if diffs.loc[c].total_seconds() > 120:
                    return None
                return df.iloc[max(0, c - half_rows) : min(len(df), c + half_rows)]
        return None

    def window_median_beat(self, target_dt: pd.Timestamp) -> np.ndarray | None:
        """Median beat of a window: beats cut peak to peak (0.2-2 s), min-max normalised, resampled to 80 samples.

        None when the window is missing, shorter than 5 s, or has fewer than 4 peaks or 3 usable beats.
        """
        chunk = self.chunk(target_dt, WINDOW_ROWS // 2)
        if chunk is None:
            return None
        signal = stitch_pleth(chunk)
        if len(signal) < 500:
            return None
        try:
            sig = bandpass(signal)
        except Exception:  # a window that cannot be filtered is skipped
            return None
        sig_norm = (sig - sig.mean()) / (sig.std() + 1e-9)
        peaks, _ = find_peaks(sig_norm, distance=int(0.33 * FS), prominence=0.4)
        if len(peaks) < 4:
            return None
        beats = []
        for i in range(len(peaks) - 1):
            beat = sig[peaks[i] : peaks[i + 1]]
            if len(beat) < 20 or len(beat) > 200:
                continue
            bmin, bmax = beat.min(), beat.max()
            if bmax <= bmin:
                continue
            beats.append(resample((beat - bmin) / (bmax - bmin), BEAT_RESAMPLE))
        if len(beats) < 3:
            return None
        return np.median(np.array(beats), axis=0)

    def medoid_window(self, times: Iterable[pd.Timestamp]) -> tuple[pd.Timestamp | None, int]:
        """The medoid of the windows that yield a median beat (correlation distance), and how many did.

        With a single usable window that window is returned; with none, ``(None, 0)``.
        """
        entries = []
        for dt in times:
            beat = self.window_median_beat(dt)
            if beat is not None:
                entries.append((dt, beat))
        if not entries:
            return None, 0
        if len(entries) == 1:
            return entries[0][0], 1
        dists = squareform(pdist(np.array([beat for _, beat in entries]), metric="correlation"))
        return entries[int(np.argmin(dists.sum(axis=1)))][0], len(entries)

    def raw_waveform(
        self, target_dt: pd.Timestamp
    ) -> tuple[np.ndarray | None, np.ndarray | None, float | np.floating | None]:
        """(time in s, band-passed min-max normalised signal, heart rate in bpm) of a 10 s window.

        The heart rate is 60 s over the mean inter-beat interval, counting intervals between 0.3 and 2 s
        (None if there are fewer than 3 peaks or 2 such intervals).
        """
        chunk = self.chunk(target_dt, WAVEFORM_SEC // 2 + 1)
        if chunk is None:
            return None, None, None
        signal = stitch_pleth(chunk)
        if len(signal) < 300:
            return None, None, None
        try:
            sig = bandpass(signal)
        except Exception:  # a window that cannot be filtered is skipped
            return None, None, None
        smin, smax = sig.min(), sig.max()
        if smax > smin:
            sig = (sig - smin) / (smax - smin)
        sig_z = (sig - sig.mean()) / (sig.std() + 1e-9)
        peaks, _ = find_peaks(sig_z, distance=int(0.33 * FS), prominence=0.4)
        hr = None
        if len(peaks) >= 3:
            ibis = np.diff(peaks) / FS
            ibis = ibis[(ibis > 0.3) & (ibis < 2.0)]
            if len(ibis) >= 2:
                hr = 60.0 / np.mean(ibis)
        n = min(len(sig), WAVEFORM_SEC * FS)
        return np.arange(n) / FS, sig[:n], hr


# ---------------------------------------------------------------------------
# Alert groups of the representative subject
# ---------------------------------------------------------------------------


def waveform_subject() -> str:
    """The configured representative subject; warns when the baseline periods do not belong to it."""
    from src.config import conf

    subject = conf.vietnam.waveform_subject
    if subject != BASELINE_SUBJECT:
        logger.warning(
            "the baseline periods were picked for subject %s; they are not meaningful for %s", BASELINE_SUBJECT, subject
        )
    return subject


def open_recording(subject: str) -> PPGRecording:
    """Index the subject's PPG files, or raise SourceDataUnavailableError if there are none."""
    from src.config import conf
    from src.figures import SourceDataUnavailableError

    subject_dir = Path(conf.vietnam.waveforms_dir) / subject
    recording = PPGRecording(subject_dir) if subject_dir.is_dir() else None
    if recording is None or not recording.files:
        raise SourceDataUnavailableError(  # noqa: TRY003
            f"no PPG files (PPG/SmartCareCsv_*.csv) found under {subject_dir}; panels a and i need the raw "
            "SmartCare waveform export of the representative subject (conf.vietnam.waveforms_dir)"
        )
    return recording


def subject_alerts(subject: str) -> pd.DataFrame:
    """The subject's rows of the raw alert export (not the cleaned records), with ``alert_dt`` in local time."""
    from src.config import conf
    from src.figures import SourceDataUnavailableError

    path = Path(conf.vietnam.alert_records_path)
    if not path.exists():
        raise SourceDataUnavailableError(  # noqa: TRY003
            f"{path} is missing; panels a and i need the raw alert export of the Vietnam pilot"
        )
    alerts = pd.read_csv(path, sep=";")
    sa = alerts[alerts["studyID"] == subject].copy()
    sa["alert_dt"] = pd.to_datetime(sa["date_alert"] + " " + sa["time_alert"]).dt.tz_localize(TIMEZONE)
    return sa


def confirmed_alerts(sa: pd.DataFrame) -> pd.DataFrame:
    """Alerts the clinician labelled "Change Ablett score" at recorded grade 4."""
    return sa[(sa["possible_reason"] == "Change Ablett score") & (sa["current_ablett"] == 4)]


def ablett4_transition(sa: pd.DataFrame) -> pd.Timestamp:
    """The subject's Ablett 4 transition: the first confirmed alert."""
    return confirmed_alerts(sa)["alert_dt"].min()


def dismissed_alerts(sa: pd.DataFrame) -> pd.DataFrame:
    """Alerts labelled "False Alert" or "No Idea" at recorded grade 3, within 6 h before the Ablett 4 transition."""
    ab4_dt = ablett4_transition(sa)
    pre = sa[(sa["possible_reason"].isin(["False Alert", "No Idea"])) & (sa["current_ablett"] == 3)].copy()
    pre["h"] = (ab4_dt - pre["alert_dt"]).dt.total_seconds() / 3600
    return pre[(pre["h"] > 0) & (pre["h"] <= 6)]


def false_positive_alerts(sa: pd.DataFrame) -> pd.DataFrame:
    """Labelled alerts at recorded grade 3 more than 6 h from the Ablett 4 transition.

    Progression ("Change Ablett score") and noise labels (any label containing "noise") are excluded.
    """
    ab4_dt = ablett4_transition(sa)
    exclude_reasons = {"Change Ablett score", "Noised data"}
    for reason in sa["possible_reason"].dropna().unique():
        if "noised" in reason.lower() or "noise" in reason.lower():
            exclude_reasons.add(reason)
    labelled = sa[
        (~sa["possible_reason"].isin(exclude_reasons)) & (sa["current_ablett"] == 3) & (sa["possible_reason"].notna())
    ].copy()
    labelled["h_abs"] = ((labelled["alert_dt"] - ab4_dt).dt.total_seconds() / 3600).abs()
    return labelled[labelled["h_abs"] > 6]


def baseline_times(sa: pd.DataFrame) -> list[pd.Timestamp]:
    """One time per minute in the baseline periods, at least 5 min from the subject's alert times."""
    all_alert_ts = [
        pd.Timestamp(t).tz_convert(TIMEZONE) if pd.Timestamp(t).tzinfo else pd.Timestamp(t).tz_localize(TIMEZONE)
        for t in sa["alert_dt"].values
    ]

    def is_away_from_alerts(dt: pd.Timestamp) -> bool:
        # `not any(< gap)` rather than `all(>= gap)`: alerts with a missing time (NaT) are ignored.
        return not any(abs((a_dt - dt).total_seconds()) < BASELINE_MIN_GAP_SEC for a_dt in all_alert_ts)

    times = []
    for start, end in BASELINE_PERIODS:
        for dt in pd.date_range(start, end, freq="1min", tz=TIMEZONE):
            if is_away_from_alerts(dt):
                times.append(dt)
    return times


# ---------------------------------------------------------------------------
# Analysis: raw PPG -> source-data table
# ---------------------------------------------------------------------------


def compute_source_data() -> dict[str, pd.DataFrame]:
    """The medoid waveform of each alert group: 5 s of normalised PPG, its heart rate and window count."""
    subject = waveform_subject()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # scipy and pandas warnings of windows that are skipped anyway
        sa = subject_alerts(subject)
        recording = open_recording(subject)
        baseline = baseline_times(sa)
        logger.info("Baseline: %d alert-free windows across %d day-periods", len(baseline), len(BASELINE_PERIODS))
        times = {
            "Confirmed alerts": list(confirmed_alerts(sa)["alert_dt"]),
            "Dismissed alerts": list(dismissed_alerts(sa)["alert_dt"]),
            "False positive alert": list(false_positive_alerts(sa)["alert_dt"]),
            "Non-alert baseline": baseline,
        }

        rows = []
        for title, _colour in COHORTS:
            medoid_dt, n_used = recording.medoid_window(times[title])
            t, sig, hr = recording.raw_waveform(medoid_dt) if medoid_dt is not None else (None, None, None)
            if hr:
                logger.info(
                    "  %-25s (%d windows) -> medoid from %d windows, HR=%.0f", title, len(times[title]), n_used, hr
                )
            else:
                logger.info("  %-25s (%d windows) -> no data", title, len(times[title]))
            if t is None or sig is None:
                continue
            n = min(len(sig), PANEL_SEC * FS)
            for ti, si in zip(t[:n], sig[:n]):
                rows.append({
                    "cohort": title,
                    "time_seconds": ti,
                    "normalized_ppg": si,
                    "heart_rate_bpm": round(hr, 1) if hr else np.nan,
                    "n_windows": n_used,
                })
    return {"fig3a_ppg_waveforms.csv": pd.DataFrame(rows)}


# ---------------------------------------------------------------------------
# Plot: source-data table -> panel
# ---------------------------------------------------------------------------


# Layout: the margins and the gap between the two rows are those of a 5 x 3.5 in grid with these subplot
# parameters; the four plots are then drawn AXES_HEIGHT_IN tall.
REFERENCE_SIZE = (5, 3.5)  # in
REFERENCE_ADJUST = {"hspace": 0.40, "wspace": 0.25, "left": 0.10, "right": 0.97, "top": 0.95, "bottom": 0.10}
AXES_HEIGHT_IN = 0.76


def _waveform_layout() -> tuple[tuple[float, float], dict[str, float]]:
    """Figure size and subplot parameters of the 2x2 grid."""
    width, height = REFERENCE_SIZE
    adj = REFERENCE_ADJUST
    top_in, bottom_in = (1 - adj["top"]) * height, adj["bottom"] * height
    gap_in = adj["hspace"] * (adj["top"] - adj["bottom"]) * height / (2 + adj["hspace"])
    new_height = 2 * AXES_HEIGHT_IN + gap_in + top_in + bottom_in
    return (width, new_height), {
        **adj,
        "top": 1 - top_in / new_height,
        "bottom": bottom_in / new_height,
        "hspace": gap_in / AXES_HEIGHT_IN,
    }


def plot_waveforms(tables: dict[str, pd.DataFrame], out_dir: Path) -> None:
    """Panel a: the first 5 s of the medoid PPG waveform of each alert group.

    The heart rate in each title is the exported value (rounded to 0.1 bpm) shown to the nearest bpm.
    """
    table = tables["fig3a_ppg_waveforms.csv"]
    mpl.rcParams.update(WAVEFORM_RC)
    figsize, adjust = _waveform_layout()
    fig, axes = plt.subplots(2, 2, figsize=figsize)
    fig.subplots_adjust(**adjust)

    for i, (title, colour) in enumerate(COHORTS):
        ax = axes[i // 2, i % 2]
        rows = table[table["cohort"] == title]
        hr = rows["heart_rate_bpm"].iloc[0] if len(rows) else None

        if len(rows):
            ax.plot(rows["time_seconds"].to_numpy(), rows["normalized_ppg"].to_numpy(), color=colour, lw=1.5, alpha=0.9)
            ax.set_xlim(0, PANEL_SEC)
            ax.set_ylim(-0.05, 1.05)
            ax.set_yticks([0, 0.5, 1.0])
        else:
            ax.text(0.5, 0.5, "No data", transform=ax.transAxes, ha="center", va="center", fontsize=8, color="#999")

        if i % 2 == 0:  # y label on the left column only
            ax.set_ylabel("Normalized PPG waveform")
        if i // 2 == 1:  # x label on the bottom row only
            ax.set_xlabel("Time (s)")

        hr_str = f" (HR ≈ {hr:.0f} bpm)" if hr is not None and pd.notna(hr) and hr else ""
        ax.set_title(title + hr_str, fontsize=6, fontweight="bold", color="black", loc="left", pad=3)

    # The plots are shorter than their y labels: keep the labels whole in the export.
    save_pdf_svg_png(fig, out_dir / "fig3a_ppg_waveforms", extra_artists=[ax.yaxis.label for ax in axes.flat])
