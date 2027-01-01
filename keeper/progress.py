"""Console progress for long runs: timed stages and a live status line with an ETA.

Nothing here touches the GPU. Callers pass in numbers they already have as
Python floats, so printing adds no device syncs and nothing measurable to a
run.

On a terminal the status line rewrites itself in place, at most ``refresh``
times a second. When stdout is redirected (a log file, ``nohup``, a test) it
prints a fresh line at most every ``every`` seconds instead, plus a final
line, so logs stay short.

Example::

    with stage("[cache] encoding LIBERO-90 episodes"):
        ...                                   # prints "... done in 2s" at the end
    bar = Progress("[train] epoch 1", total=1000)
    for step in range(1, 1001):
        bar.update(step, f"step {step}/1000 | loss 0.4120")
    bar.finish("1000 steps")
"""

from __future__ import annotations

import sys
import time
from contextlib import contextmanager
from typing import Iterator, TextIO


def fmt_time(seconds: float) -> str:
    """Seconds -> "42s", "3:05" or "1:02:03"."""
    s = int(round(seconds))                                         # round to nearest whole second for compact display
    if s < 60:                                                      # under one minute: display plain seconds
        return f"{s}s"
    h, rem = divmod(s, 3600)                                        # split total seconds into hours and remaining seconds
    m, s = divmod(rem, 60)                                          # split remainder into minutes and seconds
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"          # omit hours when zero; zero-pad minutes and seconds


def fmt_rate(sec_per_unit: float, unit: str = "it") -> str:
    """Seconds per unit -> "2.3s/it" (when >= 1s) or "4.2it/s" (when faster)."""
    if sec_per_unit <= 0.0:                                         # guard against zero/negative durations
        return f"--{unit}/s"                                        # placeholder rate instead of ZeroDivisionError
    if sec_per_unit >= 1.0:                                         # slow steps read better as seconds per unit
        return f"{sec_per_unit:.1f}s/{unit}"
    return f"{1.0 / sec_per_unit:.1f}{unit}/s"                      # fast steps read better as units per second


def log(msg: str, stream: TextIO | None = None) -> None:
    """Print one line and flush, so it shows up at once even when stdout is a pipe."""
    print(msg, file=stream or sys.stdout, flush=True)               # flush immediately so redirected/nohup logs stay live


@contextmanager
def stage(msg: str, stream: TextIO | None = None) -> Iterator[None]:
    """Print ``msg`` when a stage starts and how long it took when it ends.

    On a terminal both go on one line ("msg ... done in 2s"); otherwise the
    start and the end are separate lines, so a long stage is visible in a log
    while it runs.
    """
    # Print the stage-start banner (inline on a TTY, standalone line in redirected logs).
    stream = stream or sys.stdout                                   # default to stdout when no custom stream is passed
    tty = hasattr(stream, "isatty") and stream.isatty()             # interactive terminal supports inline completion
    if tty:                                                         # leave cursor on the same line for "... done in Xs"
        stream.write(f"{msg} ... ")
        stream.flush()                                              # push partial line before potentially slow work
    else:
        log(f"{msg} ...", stream)                                   # standalone line so pipes/log files show progress immediately

    # Time the wrapped body and finish the line cleanly even if an exception aborts the stage.
    t0 = time.time()                                                # wall-clock start timestamp in seconds
    try:
        yield                                                       # execute caller's stage block
    except BaseException:                                           # end the partial TTY line before any traceback prints
        if tty:
            stream.write("\n")                                      # break line so traceback starts at column 0
            stream.flush()
        raise                                                       # propagate the original exception untouched
    took = fmt_time(time.time() - t0)                               # formatted elapsed wall-clock duration
    log(f"done in {took}" if tty else f"{msg}: done in {took}", stream)  # finish inline on TTY, repeat label in logs


class Progress:
    """A status line for ``total`` units of work: done/total, percent, elapsed, EMA ETA and rate.

    Args:
        prefix: printed at the start of every line, e.g. "[train] epoch 1".
        total: units of work, e.g. optimizer steps or evaluation episodes.
        every: seconds between lines when not on a terminal.
        refresh: seconds between in-place redraws on a terminal.
        stream: output stream (defaults to ``sys.stdout``).
        warmup: ignore the first ``warmup`` completed units when computing the
            ETA rate (e.g. ``warmup=1`` skips ``torch.compile`` warmup on step 1
            and prevents off-by-one ETA jumps when the bar is opened lazily).
            ``elapsed`` still measures from construction time.
        smoothing: exponential moving average weight in ``[0, 1]`` for the step
            rate (``0.3`` matches ``tqdm``: adapts within a few steps if GPU
            clocks throttle mid-run; ``0.0`` falls back to cumulative average).
        unit: short label for one unit of work in the rate suffix (e.g. ``"it"`` or ``"ep"``).
    """

    def __init__(self, prefix: str, total: int, every: float = 10.0, refresh: float = 0.1,
                 stream: TextIO | None = None, warmup: int = 0, smoothing: float = 0.3,
                 unit: str = "it"):
        """Start the clock; nothing is printed until the first ``update``."""
        # Validate EMA weight and store display, throttling, and terminal settings.
        if not 0.0 <= smoothing <= 1.0:                             # EMA weight must lie in [0, 1]
            raise ValueError(f"smoothing must be in [0, 1], got {smoothing}")
        self.prefix, self.total = prefix, max(int(total), 1)        # clamp total >= 1 to guard percentage division
        self.every, self.refresh = every, refresh                   # non-TTY print cadence vs. TTY redraw cadence (s)
        self.stream = stream or sys.stdout                          # output stream (stdout by default)
        self.tty = hasattr(self.stream, "isatty") and self.stream.isatty()  # True enables carriage-return redraws
        self.warmup = max(int(warmup), 0)                           # completed units excluded from initial ETA rate
        self.smoothing = float(smoothing)                           # EMA alpha (0.0 disables EMA -> cumulative avg)
        self.unit = unit                                            # label printed in rate suffix (e.g. "it" or "ep")

        # Initialize wall-clock anchors and EMA rate state (None while warming up).
        self.t0 = time.time()                                       # construction timestamp; elapsed always counts from here
        self._warm_done: int | None = None if self.warmup > 0 else 0  # units completed at warmup end
        self._warm_t: float | None = None if self.warmup > 0 else self.t0  # timestamp at warmup end
        self._prev_done: int | None = self._warm_done               # last unit count folded into the EMA
        self._prev_t: float | None = self._warm_t                   # timestamp of _prev_done
        self._sec_per_unit: float | None = None                     # EMA seconds per unit (None until first timed step)
        self.last = 0.0                                             # wall-clock timestamp of the last drawn line
        self.width = 0                                              # length of the last in-place line, to blank it fully

    def _record_step(self, done: int, now: float) -> None:
        """Advance warmup tracking and fold the latest interval into the EMA step rate."""
        if done <= 0:                                               # nothing completed yet; no interval to time
            return
        # Wait until warmup units finish; also advance across sibling items finishing in the same warmup chunk.
        if self.warmup > 0:
            if done < self.warmup:                                  # still inside the excluded warmup window
                return
            if self._warm_done is None:                             # first completion at/past warmup anchors the post-warmup clock
                self._warm_done = self._prev_done = done            # baseline unit count after warmup
                self._warm_t = self._prev_t = now                   # baseline timestamp after warmup
                return
            # Keep _warm_t anchored so sub-millisecond updates still accumulate past 1 ms and exit warmup.
            if self._sec_per_unit is None and done > self._warm_done and now - self._warm_t < 1e-3:
                self._warm_done = self._prev_done = done            # absorb same-tick warmup callbacks into baseline
                return

        # Compute elapsed time since the previous EMA anchor and update the smoothed seconds-per-unit estimate.
        if self._prev_done is None or self._prev_t is None:         # defensive guard when no baseline exists yet
            return
        d_done = done - self._prev_done                             # units completed since the last EMA sample
        dt = now - self._prev_t                                     # wall-clock seconds elapsed since the last EMA sample
        # Ignore zero/sub-millisecond gaps (e.g. simultaneous batch callbacks) so d_done
        # accumulates across the whole chunk and never drags the EMA toward 0.
        if d_done <= 0 or dt < 1e-3:                                # wait for positive work and >= 1 ms resolution
            return
        if self.smoothing > 0.0:                                    # EMA mode: blend latest interval into running estimate
            sample = dt / d_done                                    # instantaneous seconds per unit over this chunk
            self._sec_per_unit = sample if self._sec_per_unit is None else (
                self.smoothing * sample + (1.0 - self.smoothing) * self._sec_per_unit
            )                                                       # seed on first sample, then apply alpha*x + (1-alpha)*prev
        self._prev_done, self._prev_t = done, now                   # advance anchor for the next interval

    def _rate(self, done: int, now: float) -> float | None:
        """Current estimated seconds per unit, or None while warming up."""
        if done <= 0:                                               # no completed units to derive a rate from
            return None
        if self.smoothing == 0.0:                                   # cumulative average mode: total post-warmup time / units
            if self._warm_done is None or self._warm_t is None or done <= self._warm_done:
                return None                                         # still warming up or no post-warmup work yet
            return (now - self._warm_t) / (done - self._warm_done)  # cumulative seconds per unit since warmup ended
        if self._sec_per_unit is not None:                          # steady-state EMA estimate is ready
            return self._sec_per_unit
        # Sub-millisecond first update with warmup=0 (e.g. fast tests): fall back to elapsed/done.
        if self.warmup == 0:                                        # no warmup suppression requested
            return (now - self.t0) / done                           # coarse elapsed-per-unit fallback
        return None                                                 # still warming up; suppress noisy early ETA

    def _eta(self, done: int, now: float) -> tuple[float | None, float | None]:
        """Return ``(eta_seconds, sec_per_unit)``, or ``(None, None)`` while warming up or finished."""
        if done <= 0 or done >= self.total:                         # no ETA before work starts or once 100% done
            return None, None
        rate = self._rate(done, now)                                # estimated seconds per remaining unit
        if rate is None:                                            # suppress ETA until warmup completes
            return None, None
        return rate * (self.total - done), rate                     # remaining seconds = (sec/unit) * remaining units

    def _line(self, done: int, text: str, now: float) -> str:
        """The status text: prefix, percent done, the caller's text, then elapsed time, ETA and rate."""
        elapsed = now - self.t0                                     # total wall-clock seconds since Progress creation
        eta, rate = self._eta(done, now)                            # remaining seconds and seconds-per-unit (or None)
        timing = f"{fmt_time(elapsed)} elapsed"                     # always show elapsed time
        if eta is not None:                                         # append ETA once a valid rate exists
            timing += f", ETA {fmt_time(eta)}"
            if rate is not None and rate >= 1e-3:                   # omit noisy rate on sub-millisecond synthetic ticks
                timing += f" ({fmt_rate(rate, self.unit)})"         # human-readable throughput or latency suffix
        return f"{self.prefix} {100 * done / self.total:3.0f}% | {text} | {timing}"  # assemble full status line

    def update(self, done: int, text: str = "") -> None:
        """Report ``done`` units finished. Cheap: returns at once unless a redraw is due."""
        now = time.time()                                           # capture wall-clock time once per update
        self._record_step(done, now)                                # record before throttling so every step updates warmup & EMA
        if now - self.last < (self.refresh if self.tty else self.every) and done < self.total:  # throttle output except final unit
            return
        self.last = now                                             # remember when we last emitted a line
        line = self._line(done, text, now)                          # format the updated status string
        if self.tty:                                                # rewrite the same terminal line in place
            self.stream.write("\r" + line.ljust(self.width))        # pad with spaces to erase leftover chars from wider lines
            self.stream.flush()                                     # push update immediately to the terminal
            self.width = len(line)                                  # track visible width for the next overwrite
        else:
            log(line, self.stream)                                  # redirected stream: emit a clean newline-terminated record

    def finish(self, text: str = "") -> None:
        """Print the final line (on a terminal, end the in-place line) with the total time."""
        line = f"{self.prefix} done in {fmt_time(time.time() - self.t0)}" + (f" | {text}" if text else "")  # final elapsed summary
        if self.tty:                                                # overwrite the live status bar and move to the next line
            self.stream.write("\r" + line.ljust(self.width) + "\n")  # blank trailing chars from the last update, then newline
            self.stream.flush()
        else:
            log(line, self.stream)                                  # redirected stream: write final summary line
