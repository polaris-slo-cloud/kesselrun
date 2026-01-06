from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional

import numpy as np
import pandas as pd

from framework.Layer import Layer
from framework.Simulation import ServerlessSimulator
from framework.Task import Task
from framework.Workflow import Workflow


@dataclass(slots=True, eq=False, repr=False)
class WorkflowTemplate:
    name: str
    sim: ServerlessSimulator
    tasks: List[Task]
    start_layer: Layer


class RequestManager:
    __slots__ = [
        "get_next_interval",
        "sim",
        "request_id",
        "interval",
        "pattern_args",
        "rng",
        "workflow_template",
    ]

    def __init__(self, sim: ServerlessSimulator, workflow_template: WorkflowTemplate):
        self.get_next_interval: Optional[Callable[[], float]] = None
        self.sim: ServerlessSimulator = sim
        self.request_id: int = 0
        self.interval: float = 1.0
        self.pattern_args: Dict[str, Any] = {}
        self.rng = np.random.default_rng(1)
        self.workflow_template: WorkflowTemplate = workflow_template

    def next_uniform(self) -> float:
        return float(self.interval)

    def next_poisson(self) -> float:
        # numpy poisson returns int-like; convert to float for scheduler
        return float(self.rng.poisson(self.interval))

    def next_exponential(self) -> float:
        return float(self.rng.exponential(self.interval))

    def _build_trace_state(self) -> Dict[str, Any]:
        """
        Build and return a cached trace state with absolute request times.
        """
        trace_path = self.pattern_args.get(
            "trace_path",
            "/Users/kenia/workspace/kesselrun/data/trace_minute_counts.csv",
        )
        bin_seconds = float(self.pattern_args.get("bin_seconds", 60.0))
        scale = float(self.pattern_args.get("scale", 1.0))
        cap_per_bin = self.pattern_args.get("cap_per_bin", None)
        seed = int(self.pattern_args.get("seed", 1))
        time_col = self.pattern_args.get("time_col", "bin")
        count_col = self.pattern_args.get("count_col", "count")
        debug_trace = bool(self.pattern_args.get("debug_trace", False))

        sim_end = float(self.sim.max_time)

        # Rebuild when any relevant parameter changes
        cache_key = (
            str(trace_path),
            float(bin_seconds),
            float(scale),
            None if cap_per_bin is None else int(cap_per_bin),
            int(seed),
            str(time_col),
            str(count_col),
            float(sim_end),
        )

        df = pd.read_csv(trace_path)
        if time_col not in df.columns or count_col not in df.columns:
            raise ValueError(
                f"Trace CSV must contain columns '{time_col}' and '{count_col}'. "
                f"Got: {list(df.columns)}"
            )

        # Separate RNGs so debugging and reproducibility stay stable
        rng_round = np.random.default_rng(seed)
        rng_jitter = np.random.default_rng(seed + 1)

        abs_times: List[float] = []
        bins = df[time_col].to_numpy()
        counts = df[count_col].to_numpy()

        for b, c in zip(bins, counts):
            b_int = int(b)

            # probabilistic rounding: preserves expected totals when scale is small
            scaled = float(c) * float(scale)
            c_int = int(scaled)
            frac = scaled - c_int
            if frac > 0.0 and rng_round.random() < frac:
                c_int += 1

            if cap_per_bin is not None:
                c_int = min(c_int, int(cap_per_bin))

            if c_int <= 0:
                continue

            start = float(b_int) * bin_seconds
            end = min(start + bin_seconds, sim_end)

            if end <= 0.0 or start >= sim_end:
                continue

            # jitter uniformly inside the bin
            abs_times.extend(rng_jitter.uniform(start, end, size=c_int).tolist())

        abs_arr = np.array(sorted(abs_times), dtype=float)

        st: Dict[str, Any] = {
            "_cache_key": cache_key,
            "abs_times": abs_arr,
            "idx": 0,
            "prev_t": 0.0,
            # keep for debug
            "_trace_meta": {
                "trace_path": trace_path,
                "bin_seconds": bin_seconds,
                "scale": scale,
                "cap_per_bin": cap_per_bin,
                "seed": seed,
                "time_col": time_col,
                "count_col": count_col,
                "sim_end": sim_end,
            },
        }

        if debug_trace:
            # Compare the generated per-bin histogram with the source (scaled) counts
            gen_bins = (abs_arr // bin_seconds).astype(int) if abs_arr.size > 0 else np.array([], dtype=int)
            gen_counts = pd.Series(gen_bins).value_counts().sort_index()

            src = df[[time_col, count_col]].copy()
            src[count_col] = src[count_col].astype(float) * scale
            src_counts = src.set_index(time_col)[count_col]

            aligned = pd.concat([src_counts, gen_counts], axis=1).fillna(0.0)
            aligned.columns = ["src_scaled", "gen"]

            corr = aligned["src_scaled"].corr(aligned["gen"]) if len(aligned) > 1 else float("nan")

            print("[trace] meta:", st["_trace_meta"])
            print("[trace] generated_total:", int(abs_arr.size))
            print("[trace] src_total_scaled:", float(src[count_col].sum()))
            print("[trace] corr(src_scaled, gen):", corr)

        return st

    def next_from_trace(self) -> float:
        """
        Generate inter-arrival times from a (time_bin, count) trace CSV.

        pattern_args:
          - trace_path: str
          - bin_seconds: float (default 60.0)
          - scale: float (default 1.0)
          - cap_per_bin: int|None
          - seed: int (default 1)
          - time_col: str (default "bin")
          - count_col: str (default "count")
          - debug_trace: bool (default False)

        Returns float("inf") when the trace is exhausted.
        """
        st = self.pattern_args.get("_trace_state")

        # If no state yet or key changed, rebuild
        if st is None:
            st = self._build_trace_state()
            self.pattern_args["_trace_state"] = st
        else:
            # Check if cache key still matches current parameters
            trace_path = self.pattern_args.get(
                "trace_path",
                "/Users/kenia/workspace/kesselrun/data/trace_minute_counts.csv",
            )
            bin_seconds = float(self.pattern_args.get("bin_seconds", 60.0))
            scale = float(self.pattern_args.get("scale", 1.0))
            cap_per_bin = self.pattern_args.get("cap_per_bin", None)
            seed = int(self.pattern_args.get("seed", 1))
            time_col = self.pattern_args.get("time_col", "bin")
            count_col = self.pattern_args.get("count_col", "count")
            sim_end = float(self.sim.max_time)

            cache_key = (
                str(trace_path),
                float(bin_seconds),
                float(scale),
                None if cap_per_bin is None else int(cap_per_bin),
                int(seed),
                str(time_col),
                str(count_col),
                float(sim_end),
            )

            if st.get("_cache_key") != cache_key:
                st = self._build_trace_state()
                self.pattern_args["_trace_state"] = st

        abs_times: np.ndarray = st["abs_times"]
        idx: int = st["idx"]

        if idx >= abs_times.size:
            return float("inf")

        t = float(abs_times[idx])
        st["idx"] = idx + 1

        d = t - float(st["prev_t"])
        if d < 0.0:
            d = 0.0

        st["prev_t"] = t
        return float(d)

    def start_generating_requests(
        self,
        interval: float = 1.0,
        start_delay: float = 0.0,
        pattern: str = "uniform",
        **kwargs,
    ):
        self.interval = float(interval)
        self.pattern_args = dict(kwargs)  # copy to avoid external mutation

        if pattern == "uniform":
            self.get_next_interval = self.next_uniform
        elif pattern == "poisson":
            self.get_next_interval = self.next_poisson
        elif pattern == "exponential":
            self.get_next_interval = self.next_exponential
        elif pattern == "trace":
            self.get_next_interval = self.next_from_trace
        elif pattern == "other":
            other_fn = self.pattern_args.get("other_function")
            if other_fn is None:
                raise ValueError("other_function must be provided for pattern='other'")
            self.get_next_interval = other_fn
        else:
            raise ValueError(f"Unknown pattern: {pattern}")

        # schedule first request
        self.sim.schedule(start_delay, self.generate_request, "Initial request generation")

    def generate_request(self):
        self.request_id += 1

        if self.sim.current_time >= self.sim.max_time:
            return

        cloned_tasks = [t.clone() for t in self.workflow_template.tasks]

        self.sim.start_workflow(
            Workflow(
                self.workflow_template.name + str(self.request_id),
                self.workflow_template.sim,
                cloned_tasks,
                self.workflow_template.start_layer,
            )
        )

        if self.get_next_interval is None:
            raise RuntimeError("RequestManager is not initialized. Call start_generating_requests(...) first.")

        next_dt = float(self.get_next_interval())
        self.sim.schedule(next_dt, self.generate_request, f"Generate request {self.request_id}")
