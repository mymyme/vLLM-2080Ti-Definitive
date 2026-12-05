# SPDX-License-Identifier: Apache-2.0
"""Private request snapshots from a vLLM autoregressive scheduler."""

from collections import deque
from dataclasses import dataclass, field
import fcntl
from itertools import islice
import json
import logging
import os
from pathlib import Path
import re
import stat
import tempfile
import threading
import time


LOG = logging.getLogger(__name__)
ENV_PATH = "CILAI_MODEL_RUNTIME_FILE"
MODEL_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_./:@+-]{0,119}")
MAX_REQUESTS = 64
BUCKETS_PER_SECOND = 4
DECODE_BUCKETS = 5 * BUCKETS_PER_SECOND
PUBLISH_SECONDS = 1
STATE_ATTR = "_cilai_observed_request"


@dataclass
class RequestState:
    slot: int
    cached: int = 0
    pending_cache: int = 0
    first_output: float | None = None
    output_buckets: deque = field(default_factory=lambda: deque(maxlen=DECODE_BUCKETS + 1))

    def reset_decode(self):
        self.first_output = None
        self.output_buckets.clear()


def confirmed_input(request, pending_cache=0):
    # A scheduler can enqueue subsequent steps before their outputs return.
    # In-flight positions from an older scheduling epoch do not belong to the
    # current computed cursor.
    current_inflight = max(0, request.num_in_flight_tokens - request.num_stale_output_tokens)
    return max(0, min(request.num_prompt_tokens,
                      request.num_computed_tokens - current_inflight - pending_cache))


def decode_speed(first_output, buckets, now):
    end = int(now * BUCKETS_PER_SECOND)
    start = end - DECODE_BUCKETS
    elapsed = end / BUCKETS_PER_SECOND - max(first_output, start / BUCKETS_PER_SECOND)
    if elapsed <= 0:
        return None
    accepted = sum(count for index, count in buckets if start <= index < end)
    return round(accepted / elapsed, 3)


class RequestSnapshots:
    def __init__(self, path, model, clock=time.monotonic, wall=time.time):
        self.path = Path(path)
        self.model = model
        self.clock = clock
        self.wall = wall
        self.stop = threading.Event()
        self._slot = 0
        self._next_capture = 0.0
        # Only the scheduler thread reads Request objects. The writer holds a
        # detached reference to the most recent set of immutable observations.
        self._rows = ()

    def _state(self, request):
        state = getattr(request, STATE_ATTR, None)
        if state is None:
            self._slot += 1
            state = RequestState(self._slot)
            setattr(request, STATE_ATTR, state)
        return state

    def admit(self, request, local_prefix, external_prefix):
        if request.sampling_params is None:
            return
        state = self._state(request)
        state.reset_decode()
        # None means this admission already carries known progress, such as a
        # renewed input chunk or a completed asynchronous cache transfer.
        if local_prefix is not None:
            state.cached = local_prefix
            state.pending_cache = external_prefix

    def cache_ready(self, request):
        if request.sampling_params is not None:
            state = self._state(request)
            state.cached = confirmed_input(request)
            state.pending_cache = 0

    def cache_invalidated(self, request):
        state = getattr(request, STATE_ATTR, None)
        if state is not None:
            state.cached = min(state.cached + state.pending_cache, max(0, request.num_computed_tokens))
            state.pending_cache = 0
            state.reset_decode()

    def preempt(self, request):
        state = getattr(request, STATE_ATTR, None)
        if state is not None:
            state.cached = 0
            state.pending_cache = 0
            state.reset_decode()

    def complete(self, request, accepted, now):
        state = getattr(request, STATE_ATTR, None)
        if state is None:
            return
        # This callback is reached only for a returned, non-stale and valid
        # worker output. A synchronous KV transfer on this step is now usable.
        state.cached += state.pending_cache
        state.pending_cache = 0
        if not accepted:
            return
        if state.first_output is None:
            state.first_output = now
            accepted -= 1
        if accepted:
            index = int(now * BUCKETS_PER_SECOND)
            buckets = state.output_buckets
            if buckets and buckets[-1][0] == index:
                buckets[-1] = (index, buckets[-1][1] + accepted)
            else:
                buckets.append((index, accepted))

    def capture(self, running, *, force=False):
        now = self.clock()
        if running and not force and now < self._next_capture:
            return
        if not running and not self._rows:
            return
        self._next_capture = now + 1 / BUCKETS_PER_SECOND
        observed = (
            (request, getattr(request, STATE_ATTR, None))
            for request in running
            if request.sampling_params is not None and not request.is_finished()
        )
        rows = []
        for request, state in islice(((rq, state) for rq, state in observed if state), MAX_REQUESTS):
            total = request.num_prompt_tokens
            done = confirmed_input(request, state.pending_cache)
            cached = min(done, state.cached)
            decode_at = state.first_output if done == total else None
            row = dict(slot=state.slot, phase="decode" if decode_at is not None else "prefill",
                       total=total, done=done, cached=cached, computed=done-cached,
                       remaining=total-done, generated=request.num_output_tokens,
                       image=any(feature.modality == "image" for feature in request.mm_features))
            rows.append((row, decode_at, tuple(state.output_buckets)))
        self._rows = tuple(rows)

    def snapshot(self):
        now = self.clock()
        rows = []
        for values, decode_at, buckets in self._rows:
            row = dict(values)
            if decode_at is not None:
                rate = decode_speed(decode_at, buckets, now)
                if rate is not None:
                    row["decode_tps"] = rate
            rows.append(row)
        return dict(at=self.wall(), model=self.model, requests=rows)

    def _write(self):
        fd, name = tempfile.mkstemp(dir=self.path.parent, prefix=f".{self.path.name}.")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as file:
                json.dump(self.snapshot(), file, separators=(",", ":"), allow_nan=False)
            os.replace(name, self.path)
        finally:
            Path(name).unlink(missing_ok=True)

    def _publish(self):
        lock_path = self.path.with_name(self.path.name + ".lock")
        try:
            fd = os.open(lock_path, os.O_CREAT | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_WRONLY, 0o600)
            with os.fdopen(fd, "w") as lock:
                if not stat.S_ISREG(os.fstat(lock.fileno()).st_mode):
                    raise ValueError("snapshot lease must be a regular file")
                fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                failed = False
                while not self.stop.is_set():
                    try:
                        self._write()
                        failed = False
                    except OSError as error:
                        if not failed:
                            LOG.warning("Cilai request snapshot write unavailable: %s", type(error).__name__)
                        failed = True
                    self.stop.wait(PUBLISH_SECONDS)
        except (OSError, ValueError) as error:
            LOG.warning("Cilai request snapshot publisher unavailable: %s", type(error).__name__)

    def start(self):
        threading.Thread(target=self._publish, name="cilai-request-snapshots", daemon=True).start()

    def close(self):
        self.stop.set()


def maybe_start(model, data_parallel_size, sampled_tokens_per_step):
    path = os.environ.get(ENV_PATH)
    if not path:
        return None
    target = Path(path)
    if not target.is_absolute() or not target.name or ".." in target.parts:
        raise ValueError(f"{ENV_PATH} must name an absolute private snapshot path")
    directory = target.parent
    if not directory.is_dir() or directory.stat().st_uid != os.getuid() or directory.stat().st_mode & 0o077:
        raise ValueError("snapshot directory must already be private and owned by the engine user")
    if not isinstance(model, str) or not MODEL_ID.fullmatch(model):
        raise ValueError("a valid served model name is required for request snapshots")
    if data_parallel_size != 1 or sampled_tokens_per_step != 1:
        raise ValueError("request snapshots require one autoregressive scheduler")
    observer = RequestSnapshots(target, model)
    observer.start()
    return observer
