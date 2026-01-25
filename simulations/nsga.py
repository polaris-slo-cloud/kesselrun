import itertools
import os
import time
from dataclasses import dataclass

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
import seaborn as sns

from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.core.problem import ElementwiseProblem
from pymoo.indicators.hv import Hypervolume
from pymoo.optimize import minimize
from pymoo.termination import get_termination
from pymoo.util.running_metric import RunningMetricAnimation

from framework.EventType import EventType
from framework.LayerConfig import LayerConfig
from framework.RequesstManager import RequestManager, WorkflowTemplate
from framework.Simulation import ServerlessSimulator
from framework.SimulatorHistory import history
from framework.SimulatorHistoryPlotter import SimulatorHistoryPlotter
from framework.Task import Task

# -----------------------------------------------------------------------------
# Config
# -----------------------------------------------------------------------------
TRACE_PATH = "data/trace_minute_counts.csv"
TRACE_BIN_SECONDS = 60.0
#TRACE_SCALE = 0.1
TRACE_SCALE = 1
TRACE_SEED = 42
TRACE_TIME_COL = "bin"
TRACE_COUNT_COL = "count"

MAX_EVALS = 2          # set None for "no limit" (use n_gen directly)
POP_SIZE = 2          # 90 orig value keep small for quick tests
N_GEN_DEFAULT = 111    # used only if MAX_EVALS is None

DEBUG_TRACE = True

LOG_DIR = "logs"
os.makedirs(LOG_DIR, exist_ok=True)

# -----------------------------------------------------------------------------
# Combinations (placement search space)
# -----------------------------------------------------------------------------
movable_tasks = [
    ("video_compress", ["edge_device", "satellite"]),
    ("preprocess", ["edge_device", "satellite"]),
    ("compress", ["satellite"]),
    ("compute", ["satellite", "cloud"]),
]
layer_order = {"edge_device": 0, "satellite": 1, "cloud": 2}
layer_order_lookup = {v: k for k, v in layer_order.items()}
layer_order_name = ["edge_device", "satellite", "cloud"]

task_allowed_layers = [[layer_order[n] for n in allowed] for _, allowed in movable_tasks]
all_combinations = [
    (t0, t1, t2, t3)
    for t0, t1, t2, t3 in itertools.product(*task_allowed_layers)
    if t0 <= t1 <= t2 <= t3
]

# -----------------------------------------------------------------------------
# Globals for NSGA bookkeeping
# -----------------------------------------------------------------------------
sim_runs_data: list[dict] = []
sim_runs_data_not_normalized: list[dict] = []
normalize_baseline: dict[str, float] = {}


def normalize(metric_name: str, value: float) -> float:
    if metric_name not in normalize_baseline:
        normalize_baseline[metric_name] = float(value)
    ref = float(normalize_baseline[metric_name])
    if ref == 0:
        return 0.0
    return float(value) / ref


# -----------------------------------------------------------------------------
# Helpers: logs + summaries
# -----------------------------------------------------------------------------
def write_per_workflow_summary_csv(plotter: SimulatorHistoryPlotter, out_csv: str) -> pd.DataFrame:
    df = plotter.to_dataframe().copy()

    # 1) Latency per workflow
    wf_begin = (
        df[df["event_type"] == EventType.WORKFLOW_BEGIN][["workflow_id", "time"]]
        .drop_duplicates(subset=["workflow_id"])
        .set_index("workflow_id")["time"]
    )
    wf_end = (
        df[df["event_type"] == EventType.WORKFLOW_COMPLETED][["workflow_id", "time"]]
        .drop_duplicates(subset=["workflow_id"])
        .set_index("workflow_id")["time"]
    )
    wf_latency_s = (wf_end - wf_begin).dropna()

    # 2) Transfer per workflow
    transfer_df = df[df["event_type"] == EventType.WORKFLOW_START_TRANSFER_DATA].copy()
    print("TRANSFER columns:", list(transfer_df.columns))
    print(transfer_df.head(3))

    transfer_mb_col = None
    for c in ["data_mb", "mb", "size_mb", "transfer_mb"]:
        if c in transfer_df.columns:
            transfer_mb_col = c
            break
    if transfer_mb_col is None or transfer_df.empty:
        wf_transfer_mb = pd.Series(dtype=float)
    else:
        wf_transfer_mb = transfer_df.groupby("workflow_id")[transfer_mb_col].sum()

    # 3) Cost per workflow (approx): exec_time * cpu_cost_per_sec
    task_key = "task_id" if "task_id" in df.columns else ("task_name" if "task_name" in df.columns else "task")

    started = df[df["event_type"] == EventType.TASK_STARTED][["workflow_id", task_key, "time", "layer"]].rename(
        columns={"time": "t_start", "layer": "layer_start"}
    )
    done = df[df["event_type"] == EventType.TASK_COMPLETED][["workflow_id", task_key, "time", "layer"]].rename(
        columns={"time": "t_end", "layer": "layer_end"}
    )

    task_times = started.merge(done, on=["workflow_id", task_key], how="inner")
    task_times["exec_time_s"] = task_times["t_end"] - task_times["t_start"]
    task_times = task_times[task_times["exec_time_s"] >= 0]

    layer_cpu_cost_per_sec = {
        "edge_device": 0.000018,
        "satellite": 0.0339,
        "cloud": 0.000018,
    }

    if len(task_times):
        task_times["cost_usd"] = task_times["exec_time_s"] * task_times["layer_start"].map(layer_cpu_cost_per_sec).fillna(0.0)
        wf_cost_usd = task_times.groupby("workflow_id")["cost_usd"].sum()
    else:
        wf_cost_usd = pd.Series(dtype=float)

    summary = pd.DataFrame(index=sorted(set(df["workflow_id"].dropna().astype(str))))
    summary.index.name = "workflow_id"
    summary["latency_s"] = wf_latency_s
    summary["transfer_mb"] = wf_transfer_mb
    summary["cost_usd"] = wf_cost_usd
    summary = summary.fillna(0.0)

    summary.to_csv(out_csv, index=True)
    return summary


def validate_trace_stream(
    plotter: SimulatorHistoryPlotter,
    trace_path: str,
    scale: float,
    bin_seconds: float = 60.0,
    time_col: str = "bin",
    count_col: str = "count",
    workflow_prefix: str = "img_proc",
    out_prefix: str = "",
) -> pd.DataFrame:
    df = plotter.to_dataframe().copy()
    BIN_SECONDS = 60
    df["minute"] = (df["time"] // BIN_SECONDS).astype(int)

    wf_begin = df[df["event_type"] == EventType.WORKFLOW_BEGIN][["workflow_id", "time"]].copy()
    wf_begin = wf_begin.drop_duplicates(subset=["workflow_id"])
    wf_begin["begin_minute"] = (wf_begin["time"] // BIN_SECONDS).astype(int)
    counts = wf_begin.groupby("begin_minute").size().rename("count").reset_index()

    wf_end = df[df["event_type"] == EventType.WORKFLOW_COMPLETED][["workflow_id", "time"]].copy()
    wf_end = wf_end.drop_duplicates(subset=["workflow_id"])
    lat = wf_begin.merge(wf_end, on="workflow_id", how="inner", suffixes=("_begin", "_end"))
    lat["latency_s"] = lat["time_end"] - lat["time_begin"]
    lat_bin = (
        lat.groupby("begin_minute")["latency_s"]
        .agg(latency_s_mean="mean", latency_s_sum="sum", latency_s_p95=lambda s: s.quantile(0.95))
        .reset_index()
    )

    # --- 3) Transfer MB per workflow: sum WORKFLOW_START_TRANSFER_DATA.data_mb, then group by begin_minute
    transfer_df = df[df["event_type"] == EventType.WORKFLOW_START_TRANSFER_DATA].copy()

    if len(transfer_df):
        # pick the correct column name for transfer MB
        mb_col = None
        for c in ["data_mb", "mb", "size_mb", "transfer_mb"]:
            if c in transfer_df.columns:
                mb_col = c
                break

        if mb_col is not None:
            wf_transfer = (
                transfer_df.groupby("workflow_id")[mb_col]
                .sum()
                .rename("transfer_mb")
                .reset_index()
            )
        else:
            wf_transfer = pd.DataFrame(columns=["workflow_id", "transfer_mb"])
    else:
        wf_transfer = pd.DataFrame(columns=["workflow_id", "transfer_mb"])

    # attach transfer to workflows, then aggregate by the SAME key: begin_minute
    transfer = (
        wf_begin[["workflow_id", "begin_minute"]]
        .merge(wf_transfer, on="workflow_id", how="left")
        .fillna({"transfer_mb": 0.0})
    )

    transfer_bin = (
        transfer.groupby("begin_minute")["transfer_mb"]
        .agg(
            transfer_mb_mean="mean",
            transfer_mb_sum="sum",
            transfer_mb_p95=lambda s: s.quantile(0.95),
        )
        .reset_index()
    )

    started = df[df["event_type"] == EventType.TASK_STARTED].copy()
    done = df[df["event_type"] == EventType.TASK_COMPLETED].copy()

    layer_cpu_cost = {"edge_device": 0.000018, "satellite": 0.0339, "cloud": 0.000018}

    # pick a task identifier that actually exists in your dataframe
    task_key = (
        "task_id" if "task_id" in df.columns
        else ("task_name" if "task_name" in df.columns
              else ("task" if "task" in df.columns else None))
    )

    if task_key is not None and len(started) and len(done):
        started2 = df[df["event_type"] == EventType.TASK_STARTED][["workflow_id", task_key, "time", "layer"]].rename(
            columns={"time": "t_start", "layer": "layer_start"}
        )
        done2 = df[df["event_type"] == EventType.TASK_COMPLETED][["workflow_id", task_key, "time", "layer"]].rename(
            columns={"time": "t_end", "layer": "layer_end"}
        )

        tt = started2.merge(done2, on=["workflow_id", task_key], how="inner")
        tt["exec_time"] = (tt["t_end"] - tt["t_start"]).clip(lower=0)
        tt["cpu_cost_per_sec"] = tt["layer_start"].map(layer_cpu_cost).fillna(0.0)
        tt["cost"] = tt["exec_time"] * tt["cpu_cost_per_sec"]

        wf_cost = tt.groupby("workflow_id")["cost"].sum().rename("cost").reset_index()
    else:
        wf_cost = pd.DataFrame(columns=["workflow_id", "cost"])

    cost = (
        wf_begin[["workflow_id", "begin_minute"]]
        .merge(wf_cost, on="workflow_id", how="left")
        .fillna({"cost": 0.0})
    )

    cost_bin = (
        cost.groupby("begin_minute")["cost"]
        .agg(cost_mean="mean", cost_sum="sum", cost_p95=lambda s: s.quantile(0.95))
        .reset_index()
    )

    bin_summary = counts.merge(lat_bin, on="begin_minute", how="left")
    bin_summary = bin_summary.merge(transfer_bin, on="begin_minute", how="left")
    bin_summary = bin_summary.merge(cost_bin, on="begin_minute", how="left")
    bin_summary = bin_summary.fillna(0)
    bin_summary = bin_summary.rename(columns={"begin_minute": "minute"}).sort_values("minute")

    out_csv = os.path.join(LOG_DIR, f"{out_prefix}per_minute_summary.csv")
    bin_summary.to_csv(out_csv, index=False)
    print(f"Wrote CSV: {out_csv}")

    df_req = df[df["event_type"] == EventType.WORKFLOW_BEGIN].copy()
    if workflow_prefix is not None:
        df_req = df_req[df_req["workflow_id"].astype(str).str.startswith(workflow_prefix)]
    df_req["minute"] = (df_req["time"] // bin_seconds).astype(int)
    gen = df_req.groupby("minute").size().rename("gen").reset_index()

    trace = pd.read_csv(trace_path)
    if time_col not in trace.columns or count_col not in trace.columns:
        raise ValueError(f"Trace CSV must contain '{time_col}' and '{count_col}'. Got {list(trace.columns)}")
    trace = trace[[time_col, count_col]].copy()
    trace["src_scaled"] = trace[count_col].astype(float) * float(scale)

    check = trace.merge(gen, left_on=time_col, right_on="minute", how="left").fillna({"gen": 0})
    out_path = os.path.join(LOG_DIR, f"{out_prefix}trace_check_per_minute.csv")
    check.to_csv(out_path, index=False)
    print(f"[trace-check] wrote {out_path}")

    total_gen = int(check["gen"].sum())
    total_src_scaled = float(check["src_scaled"].sum())
    corr = check[["src_scaled", "gen"]].corr().iloc[0, 1]
    corr = float(corr) if pd.notna(corr) else float("nan")
    print(f"[trace-check] total_gen={total_gen}")
    print(f"[trace-check] total_src_scaled={total_src_scaled:.1f}")
    print(f"[trace-check] corr(src_scaled, gen)={corr}")

    return check


# -----------------------------------------------------------------------------
# Baseline selection (no simulation)
# -----------------------------------------------------------------------------
@dataclass(frozen=True)
class BaselinePick:
    name: str
    task_placement_combination: int


def choose_baselines_no_simulation(all_combos: list[tuple[int, int, int, int]], seed: int = 42) -> list[BaselinePick]:
    """
    IMPORTANT: no simulation is run here.
    These are heuristic picks based only on placement structure + layer costs.
    You will simulate them later once, after NSGA is done and logs are written.
    """
    rng = np.random.default_rng(seed)

    # Random placement
    random_comb = int(rng.integers(0, len(all_combos)))

    # Greedy latency proxy: push to earliest possible layers (edge/sat) subject to constraints.
    # Since compress must be satellite, and monotonic constraint holds, this often yields:
    #   video_compress=edge, preprocess=edge, compress=sat, compute=sat
    best_latency_proxy = None
    best_latency_proxy_score = float("inf")

    # Greedy cost proxy: minimize compute-weighted layer cpu cost (satellite is expensive).
    # approximate compute times for the 4 movable tasks in your template
    compute_time_s = np.array([30.0, 5.0, 30.0, 50.0])  # video_compress, preprocess, compress, compute
    cpu_cost = {0: 0.000018, 1: 0.0339, 2: 0.000018}    # edge_device=0, satellite=1, cloud=2

    best_cost_proxy = None
    best_cost_proxy_score = float("inf")

    for idx, (t0, t1, t2, t3) in enumerate(all_combos):
        # latency proxy: prefer earlier layers
        # weights: later stage tasks count more (compute is last)
        latency_proxy = (1.0 * t0) + (1.5 * t1) + (2.0 * t2) + (3.0 * t3)
        if latency_proxy < best_latency_proxy_score:
            best_latency_proxy_score = latency_proxy
            best_latency_proxy = idx

        # cost proxy: compute_time * cpu_cost_of_layer
        cost_proxy = (
            compute_time_s[0] * cpu_cost[t0]
            + compute_time_s[1] * cpu_cost[t1]
            + compute_time_s[2] * cpu_cost[t2]
            + compute_time_s[3] * cpu_cost[t3]
        )
        if cost_proxy < best_cost_proxy_score:
            best_cost_proxy_score = cost_proxy
            best_cost_proxy = idx

    return [
        BaselinePick(name="baseline_random", task_placement_combination=random_comb),
        BaselinePick(name="baseline_latency_greedy_proxy", task_placement_combination=int(best_latency_proxy)),
        BaselinePick(name="baseline_cost_greedy_proxy", task_placement_combination=int(best_cost_proxy)),
    ]


# -----------------------------------------------------------------------------
# Simulator + objective evaluation
# -----------------------------------------------------------------------------
def build_simulator(
    simulation_time: float,
    sat_idle: int,
    edge_server_idle: int,
    sat_max: int,
    edge_server_max: int,
) -> ServerlessSimulator:
    sim = ServerlessSimulator(
        max_time=simulation_time,
        detailed_transfer_active=True,
        print_logs=False,
    )

    sim.add_layer(
        LayerConfig(
            name="edge_device",
            idle_timeout=0,
            max_instances=float("inf"),
            compute_time_multiplier=1.5,
            cold_start_time=0,
            layer_transfer_to_info={"satellite": {"bandwidth": 300, "base_latency": 0.05}},
            memory_gb=4,
            vcpu=2,
            instance_based_cost_cpu_per_sec=0.000018,
            instanced_based_cost_cost_memory_gb_per_sec=0.00000200,
            request_based_cost_cpu_per_sec=0.00002400,
            request_based_cost_cost_memory_gb_per_sec=0.00000250,
            cost_per_million_request=0.40,
        )
    )

    sim.add_layer(
        LayerConfig(
            name="satellite",
            idle_timeout=1,
            max_instances=sat_max,
            compute_time_multiplier=1.5,
            cold_start_time=1,
            layer_transfer_to_info={
                "satellite": {"bandwidth": 100000, "base_latency": 0.04},
                "cloud": {"bandwidth": 300, "base_latency": 0.07},
            },
            memory_gb=4,
            vcpu=2,
            instance_based_cost_cpu_per_sec=0.0339,
            instanced_based_cost_cost_memory_gb_per_sec=0.00377,
            request_based_cost_cpu_per_sec=0,
            request_based_cost_cost_memory_gb_per_sec=0,
            cost_per_million_request=0,
        )
    )

    sim.add_layer(
        LayerConfig(
            name="cloud",
            idle_timeout=1,
            max_instances=float("inf"),
            compute_time_multiplier=1,
            cold_start_time=1,
            layer_transfer_to_info={},
            memory_gb=4,
            vcpu=2,
            instance_based_cost_cpu_per_sec=0.000018,
            instanced_based_cost_cost_memory_gb_per_sec=0.00000200,
            request_based_cost_cpu_per_sec=0.00002400,
            request_based_cost_cost_memory_gb_per_sec=0.00000250,
            cost_per_million_request=0.40,
        )
    )

    return sim


def build_workflow_tasks(sim: ServerlessSimulator, placement_combination: int) -> tuple[list[Task], str]:
    comb = int(round(placement_combination))
    t0, t1, t2, t3 = all_combinations[comb]

    if not (t0 <= t1 <= t2 <= t3):
        raise ValueError(f"Invalid combination: {t0}, {t1}, {t2}, {t3}")

    task_0_layer_name = layer_order_lookup[t0]
    task_1_layer_name = layer_order_lookup[t1]
    task_2_layer_name = layer_order_lookup[t2]
    task_3_layer_name = layer_order_lookup[t3]

    edge_device = sim.get_layer("edge_device")

    task_0_layer = sim.get_layer(task_0_layer_name)
    task_1_layer = sim.get_layer(task_1_layer_name)
    task_2_layer = sim.get_layer(task_2_layer_name)
    task_3_layer = sim.get_layer(task_3_layer_name)

    placement_str = f"video_compress={task_0_layer_name};preprocess={task_1_layer_name};compress={task_2_layer_name};compute={task_3_layer_name}"

    tasks = [
        Task(
            name="video_capture",
            data_mb=150,
            base_compute_time=0,
            max_retries=0,
            retry_delay=0,
            preferred_layer=edge_device,
            latest_layer=edge_device,
            placement_mode="exact",
        ),
        Task(
            name="video_compress",
            data_mb=50,
            base_compute_time=30,
            max_retries=0,
            retry_delay=0,
            preferred_layer=task_0_layer,
            latest_layer=task_0_layer,
            placement_mode="exact",
        ),
        Task(
            name="preprocess",
            data_mb=10,
            base_compute_time=5,
            max_retries=0,
            retry_delay=0,
            preferred_layer=task_1_layer,
            latest_layer=task_1_layer,
            placement_mode="exact",
        ),
        Task(
            name="compress",
            data_mb=5,
            base_compute_time=30,
            max_retries=3,
            retry_delay=2,
            preferred_layer=task_2_layer,
            latest_layer=task_2_layer,
            placement_mode="exact",
        ),
        Task(
            name="compute",
            data_mb=2,
            base_compute_time=50,
            max_retries=3,
            retry_delay=2,
            preferred_layer=task_3_layer,
            latest_layer=task_3_layer,
            placement_mode="exact",
        ),
    ]

    return tasks, placement_str


def run_simulation_once(
    sat_idle: int,
    edge_server_idle: int,
    sat_max: int,
    edge_server_max: int,
    task_placement_combination: int,
    tag: str,
    debug_trace: bool = True,
    store_run: bool = True,
) -> dict:
    """
    Runs a single simulation and writes all CSVs with a tag prefix.
    """
    start = time.time()

    history.reset()
    simulation_time = 60 * 60 * 24

    sim = build_simulator(
        simulation_time=simulation_time,
        sat_idle=sat_idle,
        edge_server_idle=edge_server_idle,
        sat_max=max(sat_max, int(round(sat_max))),
        edge_server_max=max(edge_server_max, int(round(edge_server_max))),
    )

    tasks, placement_str = build_workflow_tasks(sim, task_placement_combination)
    edge_device = sim.get_layer("edge_device")

    request_manager = RequestManager(
        sim,
        WorkflowTemplate(
            name="img_proc",
            sim=sim,
            tasks=tasks,
            start_layer=edge_device,
        ),
    )

    #total_requests = 200
    total_requests = int(pd.read_csv(TRACE_PATH)["count"].sum() * TRACE_SCALE)
    interval = simulation_time / total_requests

    request_manager.start_generating_requests(
        interval,
        pattern="trace",
        trace_path=TRACE_PATH,
        bin_seconds=TRACE_BIN_SECONDS,
        scale=TRACE_SCALE,
        seed=TRACE_SEED,
        time_col=TRACE_TIME_COL,
        count_col=TRACE_COUNT_COL,
        debug_trace=debug_trace,
    )

    sim.run()

    plotter = SimulatorHistoryPlotter(history, layer_order_name)
    metrics = plotter.metrics

    prefix = f"{tag}_"
    per_workflow_csv = os.path.join(LOG_DIR, f"{prefix}per_workflow_summary.csv")
    write_per_workflow_summary_csv(plotter, per_workflow_csv)

    if debug_trace:
        validate_trace_stream(
            plotter,
            trace_path=TRACE_PATH,
            scale=TRACE_SCALE,
            bin_seconds=TRACE_BIN_SECONDS,
            time_col=TRACE_TIME_COL,
            count_col=TRACE_COUNT_COL,
            workflow_prefix="img_proc",
            out_prefix=prefix,
        )

    total_cost = float(metrics.total_instance_based_cost)
    drop_rate = float(metrics.workflow.drop_rate)
    cold_start_ratio = float(metrics.instance.cold_start_ratio)
    #avg_completion = float(metrics.workflow.average_completion_time)

    df = plotter.to_dataframe()

    wf_begin = (
        df[df["event_type"] == EventType.WORKFLOW_BEGIN][["workflow_id", "time"]]
        .drop_duplicates(subset=["workflow_id"])
        .set_index("workflow_id")["time"]
    )
    wf_end = (
        df[df["event_type"] == EventType.WORKFLOW_COMPLETED][["workflow_id", "time"]]
        .drop_duplicates(subset=["workflow_id"])
        .set_index("workflow_id")["time"]
    )

    wf_lat = (wf_end - wf_begin).dropna()
    avg_completion = float(wf_lat.mean()) if len(wf_lat) else 0.0

    # store normalization only for NSGA runs
    norm_cost = normalize("total_cost", total_cost) if tag.startswith("nsga") else (total_cost / normalize_baseline.get("total_cost", total_cost) if normalize_baseline.get("total_cost", 0) else 0.0)
    norm_lat = normalize("average_workflow_completion_time", avg_completion) if tag.startswith("nsga") else (avg_completion / normalize_baseline.get("average_workflow_completion_time", avg_completion) if normalize_baseline.get("average_workflow_completion_time", 0) else 0.0)

    penalties = 0.0
    score = (1 * norm_cost) + (1 * norm_lat) + (1 * drop_rate) + (0 * cold_start_ratio) + penalties

    sim_run = {
        "tag": tag,
        "cost": total_cost,
        "workflow_completion_time": avg_completion,
        "dropped_workflows_ratio": drop_rate,
        "cold_start_ratio": cold_start_ratio,
        "score": -float(score),
        "transfer_data_size": metrics.task.transfer_data_size_per_layer["sum"]["total"],
        "transfer_time": metrics.task.transfer_times_per_layer["sum"]["total"],
        "sat_max": int(round(sat_max)),
        "edge_server_max": int(round(edge_server_max)),
        "sat_idle": int(round(sat_idle)),
        "edge_server_idle": int(round(edge_server_idle)),
        "task_placement_combination": int(round(task_placement_combination)),
        "placement_str": placement_str,
    }

    if store_run:
        sim_runs_data.append(sim_run.copy())
        sim_runs_data_not_normalized.append(sim_run.copy())

    end = time.time()
    print(f"[{tag}] Simulation took {end - start:.2f} seconds.")
    print(sim_run)
    return sim_run


# -----------------------------------------------------------------------------
# NSGA problem definition
# -----------------------------------------------------------------------------
class SimulatorProblem(ElementwiseProblem):
    def __init__(self):
        super().__init__(
            n_var=5,
            n_obj=3,
            xl=np.array([1, 1, 1, 1, 0]),
            xu=np.array([150, 150, 20, 10, len(all_combinations) - 1]),
        )

    def _evaluate(self, x, out, *args, **kwargs):
        sat_idle, edge_server_idle, sat_max, edge_server_max, placement_comb = x

        m = run_simulation_once(
            sat_idle=int(round(sat_idle)),
            edge_server_idle=int(round(edge_server_idle)),
            sat_max=int(round(sat_max)),
            edge_server_max=int(round(edge_server_max)),
            task_placement_combination=int(round(placement_comb)),
            tag="nsga_eval",
            debug_trace=True,
            store_run=True,
        )

        out["F"] = [m["cost"], m["workflow_completion_time"], m["dropped_workflows_ratio"]]


# -----------------------------------------------------------------------------
# Main execution
# -----------------------------------------------------------------------------
# 1) Baseline picks WITHOUT simulation (only picking combinations)
baseline_picks = choose_baselines_no_simulation(all_combinations, seed=42)
print("Baseline picks (no simulation):")
for b in baseline_picks:
    combo_layers = all_combinations[b.task_placement_combination]
    combo_layers_named = [layer_order_lookup[i] for i in combo_layers]
    print(f"  {b.name}: comb={b.task_placement_combination} layers={combo_layers_named}")

# 2) Base run for normalization + trace sanity (single simulation)
BASE_SAT_IDLE = 8000
BASE_EDGE_IDLE = 1100
BASE_SAT_MAX = 8000
BASE_EDGE_MAX = 1100

run_simulation_once(
    sat_idle=BASE_SAT_IDLE,
    edge_server_idle=BASE_EDGE_IDLE,
    sat_max=BASE_SAT_MAX,
    edge_server_max=BASE_EDGE_MAX,
    task_placement_combination=1,
    tag="nsga_base",
    debug_trace=DEBUG_TRACE,
    store_run=True,
)

# 3) Run NSGA (all evaluations are simulated and logged through nsga_eval tag)
problem = SimulatorProblem()
algorithm = NSGA2(pop_size=POP_SIZE)

if MAX_EVALS is None:
    termination = get_termination("n_gen", N_GEN_DEFAULT)
else:
    n_gen = int(np.ceil(float(MAX_EVALS) / float(POP_SIZE)))
    termination = get_termination("n_gen", n_gen)
    print(f"[nsga] MAX_EVALS={MAX_EVALS} POP_SIZE={POP_SIZE} => n_gen={n_gen} (planned evals={POP_SIZE*n_gen})")

res = minimize(problem, algorithm, termination, seed=1, save_history=True, verbose=True)
print(f"[nsga] actual evals: {res.algorithm.evaluator.n_eval}")

# 4) Pick one "best" NSGA solution and run it once with full debug logs
F = np.array(res.F)
min_vals = F.min(axis=0)
max_vals = F.max(axis=0)
denom = max_vals - min_vals
normF = np.divide(F - min_vals, denom, out=np.zeros_like(F), where=denom != 0)
best_index = int(np.argmin(np.sum(normF, axis=1)))
best_solution = res.X[best_index]
sat_idle, edge_server_idle, sat_max, edge_server_max, placement_comb = best_solution

run_simulation_once(
    sat_idle=int(round(sat_idle)),
    edge_server_idle=int(round(edge_server_idle)),
    sat_max=int(round(sat_max)),
    edge_server_max=int(round(edge_server_max)),
    task_placement_combination=int(round(placement_comb)),
    tag="nsga_best",
    debug_trace=True,
    store_run=True,
)

# 5) Now simulate baselines ONCE each (after NSGA is done)
# This is where you "reset" and run only these few comparison runs.
for b in baseline_picks:
    run_simulation_once(
        sat_idle=BASE_SAT_IDLE,
        edge_server_idle=BASE_EDGE_IDLE,
        sat_max=BASE_SAT_MAX,
        edge_server_max=BASE_EDGE_MAX,
        task_placement_combination=b.task_placement_combination,
        tag=b.name,
        debug_trace=True,
        store_run=True,
    )

# 6) Save combined runs CSVs
df_runs = pd.DataFrame(sim_runs_data_not_normalized)
df_runs.to_csv(os.path.join(LOG_DIR, "all_runs.csv"), index=False)
print(f"Wrote {os.path.join(LOG_DIR, 'all_runs.csv')}")

# 7) Plots: Pareto, history, etc (use last run history only, but sim_runs_data has all runs)
# For plots that rely on `history`, you should call them on the plotter from the run you want.
# Here we keep your existing behavior: plot using the current global `history` (last sim run).

# Pareto plots of res.F
fig = plt.figure(figsize=(8, 6))
ax = fig.add_subplot(111, projection="3d")
ax.scatter(F[:, 0], F[:, 1], F[:, 2], s=50)
ax.set_xlabel("Cost")
ax.set_ylabel("Latency")
ax.set_zlabel("Drop Rate")
plt.show()

fig = plt.figure(figsize=(8, 6))
ax = fig.add_subplot(111)
ax.scatter(F[:, 0], F[:, 1], s=50)
ax.set_xlabel("Cost")
ax.set_ylabel("Latency")
plt.show()

# Plotter on the last history (baseline last). If you want nsga_best plots, run it last or store/restore histories.
plotter = SimulatorHistoryPlotter(history, layer_order_name)
plotter.print_stats()

# These should work if your plotter expects numeric columns and ignores "tag"
# If it still breaks, update plotter to only use numeric cols or pass a filtered df.
plotter.plot_pareto_plots(sim_runs_data)
plotter.plot_latency_metrics()

# 8) Hypervolume curve from NSGA history
F_all = np.array(res.F)


def export_and_plot_hv_convergence(
    res,
    F_all,
    out_csv_path: str = "logs/nsga_hv_convergence.csv",
    title: str = "Convergence",
    ref_point=None,
    use_monotonic: bool = False,
    fill_missing: bool = True,
):
    """
    Writes hypervolume (HV) over time to CSV and plots a convergence curve.

    x-axis: function evaluations (n_eval)
    y-axis: hypervolume
    """
    import os
    import numpy as np
    import pandas as pd
    from matplotlib import pyplot as plt
    from pymoo.indicators.hv import Hypervolume

    hist = getattr(res, "history", None)
    if hist is None or len(hist) == 0:
        raise ValueError("res.history is empty. Ensure minimize(..., save_history=True).")

    F_all = np.asarray(F_all)
    if F_all.ndim != 2 or F_all.shape[0] == 0:
        raise ValueError("F_all must be a non-empty 2D array, e.g., np.array(res.F).")

    n_obj = F_all.shape[1]

    approx_ideal = np.min(F_all, axis=0)
    approx_nadir = np.max(F_all, axis=0)

    if ref_point is None:
        ref_point = np.ones(n_obj) * 1.1
    else:
        ref_point = np.asarray(ref_point, dtype=float)
        if ref_point.shape != (n_obj,):
            raise ValueError(f"ref_point must have shape ({n_obj},), got {ref_point.shape}")

    metric = Hypervolume(
        ref_point=ref_point,
        norm_ref_point=False,
        zero_to_one=True,
        ideal=approx_ideal,
        nadir=approx_nadir,
    )

    rows = []
    for gen_idx, algo in enumerate(hist):
        n_eval = int(getattr(algo.evaluator, "n_eval", -1))

        opt = getattr(algo, "opt", None)
        if opt is None:
            rows.append({"generation": gen_idx, "n_eval": n_eval, "hypervolume": np.nan})
            continue

        F_gen = opt.get("F")
        feas = opt.get("feasible")

        if F_gen is None:
            rows.append({"generation": gen_idx, "n_eval": n_eval, "hypervolume": np.nan})
            continue

        F_gen = np.asarray(F_gen)
        if F_gen.ndim != 2 or F_gen.shape[0] == 0:
            rows.append({"generation": gen_idx, "n_eval": n_eval, "hypervolume": np.nan})
            continue

        # Make feasible a 1D row-mask if it exists
        F_use = F_gen
        if feas is not None:
            feas = np.asarray(feas)

            # Common pymoo quirk: feas can be shape (n, 1). Make it (n,)
            feas_1d = feas.ravel().astype(bool)

            # Only apply if it matches number of rows
            if feas_1d.shape[0] == F_gen.shape[0]:
                F_use = F_gen[feas_1d]
            else:
                # If it doesn't match, ignore feasibility mask to avoid crashing
                F_use = F_gen

        hv = float(metric.do(F_use)) if F_use is not None and len(F_use) else np.nan
        rows.append({"generation": gen_idx, "n_eval": n_eval, "hypervolume": hv})

    df = pd.DataFrame(rows).sort_values(["n_eval", "generation"]).reset_index(drop=True)

    if fill_missing:
        df["hypervolume"] = df["hypervolume"].ffill()

    if use_monotonic:
        df["hypervolume_monotonic"] = df["hypervolume"].cummax()

    out_dir = os.path.dirname(out_csv_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    df.to_csv(out_csv_path, index=False)
    print(f"Wrote: {out_csv_path}")

    plt.figure(figsize=(6.5, 4.5))
    plt.plot(df["n_eval"], df["hypervolume"], marker="o", linewidth=0.8, markersize=3)
    if use_monotonic:
        plt.plot(df["n_eval"], df["hypervolume_monotonic"], marker="o", linewidth=0.8, markersize=3)

    plt.title(title)
    plt.xlabel("Function Evaluations")
    plt.ylabel("Hypervolume")
    plt.tight_layout()
    plt.show()

    return df

export_and_plot_hv_convergence(res, F_all, out_csv_path="logs/nsga_hv_convergence.csv")