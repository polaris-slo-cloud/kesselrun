import itertools
import os
import time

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
TRACE_PATH = "../data/trace_minute_counts.csv"
TRACE_BIN_SECONDS = 60.0
TRACE_SCALE = 0.1
TRACE_SEED = 42
TRACE_TIME_COL = "bin"
TRACE_COUNT_COL = "count"

MAX_EVALS = 10          # set None for "no limit" (use n_gen directly)
POP_SIZE = 20            # keep small for quick tests
N_GEN_DEFAULT = 111      # used only if MAX_EVALS is None

# Turn this off for full NSGA runs (it can print a lot)
DEBUG_TRACE = True

# Ensure logs dir exists
os.makedirs("logs", exist_ok=True)

# -----------------------------------------------------------------------------
# Combinations
# -----------------------------------------------------------------------------
movable_tasks = [
    ("preprocess", ["satellite", "edge_server", "cloud"]),
    ("compress", ["edge_server", "cloud"]),
    ("compute", ["edge_server", "cloud"]),
]
layer_order = {"edge_device": 0, "satellite": 1, "edge_server": 2, "cloud": 3}
layer_order_lookup = {v: k for k, v in layer_order.items()}
layer_order_name = ["edge_device", "satellite", "edge_server", "cloud"]

task_allowed_layers = [[layer_order[n] for n in allowed] for _, allowed in movable_tasks]
all_combinations = [
    (t0, t1, t2)
    for t0, t1, t2 in itertools.product(*task_allowed_layers)
    if t0 <= t1 <= t2
]

# -----------------------------------------------------------------------------
# Results buffers
# -----------------------------------------------------------------------------
sim_runs_data = []
sim_runs_data_not_normalized = []
normalize_baseline = {}


def normalize(metric_name, value):
    if metric_name not in normalize_baseline:
        normalize_baseline[metric_name] = value
    if normalize_baseline[metric_name] == 0:
        return 0.0
    return value / normalize_baseline[metric_name]


def validate_trace_stream(
    plotter: SimulatorHistoryPlotter,
    trace_path: str,
    scale: float,
    bin_seconds: float = 60.0,
    time_col: str = "bin",
    count_col: str = "count",
    workflow_prefix: str = "img_proc",
):
    """
    Compare generated WORKFLOW_BEGIN counts per minute to the (scaled) trace.
    This avoids the earlier bug where you binned into 50 wide bins and mixed events.
    """
    df = plotter.to_dataframe()
    df_req = df[df["event_type"] == EventType.WORKFLOW_BEGIN].copy()

    if workflow_prefix is not None:
        df_req = df_req[
            df_req["workflow_id"].astype(str).str.startswith(workflow_prefix)
        ]

    df_req["minute"] = (df_req["time"] // bin_seconds).astype(int)
    gen = df_req.groupby("minute").size().rename("gen").reset_index()

    trace = pd.read_csv(trace_path)
    if time_col not in trace.columns or count_col not in trace.columns:
        raise ValueError(
            f"Trace CSV must contain '{time_col}' and '{count_col}'. Got {list(trace.columns)}"
        )
    trace = trace[[time_col, count_col]].copy()
    trace["src_scaled"] = trace[count_col].astype(float) * float(scale)

    check = trace.merge(gen, left_on=time_col, right_on="minute", how="left").fillna(
        {"gen": 0}
    )
    total_gen = int(check["gen"].sum())
    total_src_scaled = float(check["src_scaled"].sum())

    corr = check[["src_scaled", "gen"]].corr().iloc[0, 1]
    corr = float(corr) if pd.notna(corr) else float("nan")

    print(f"[trace-check] total_gen={total_gen}")
    print(f"[trace-check] total_src_scaled={total_src_scaled:.1f}")
    print(f"[trace-check] corr(src_scaled, gen)={corr}")

    # store for debugging
    out_path = "../logs/trace_check_per_minute.csv"
    check.to_csv(out_path, index=False)
    print(f"[trace-check] wrote {out_path}")

    return check


class SimulatorProblem(ElementwiseProblem):
    def __init__(self):
        super().__init__(
            n_var=5,
            n_obj=3,  # cost, latency, drop rate
            xl=np.array([1, 1, 1, 1, 0]),
            xu=np.array([150, 150, 20, 10, len(all_combinations) - 1]),
        )

    def _evaluate(self, x, out, *args, **kwargs):
        sat_idle, edge_server_idle, sat_max, edge_server_max, task_placement_combination = x

        sim_metrics = run_nsga_sim(
            sat_idle=sat_idle,
            edge_server_idle=edge_server_idle,
            sat_max=sat_max,
            edge_server_max=edge_server_max,
            task_placement_combination=task_placement_combination,
            debug_trace=False,  # keep silent during NSGA
        )

        out["F"] = [
            sim_metrics["cost"],
            sim_metrics["workflow_completion_time"],
            sim_metrics["dropped_workflows_ratio"],
        ]


def run_nsga_sim(
    sat_idle,
    edge_server_idle,
    sat_max,
    edge_server_max,
    task_placement_combination,
    debug_trace: bool = False,
):
    start = time.time()

    task_placement_combination = int(round(task_placement_combination))
    task_0, task_1, task_2 = all_combinations[task_placement_combination]

    if not (task_0 <= task_1 <= task_2):
        raise Exception(f"Invalid combination: {task_0}, {task_1}, {task_2}")

    task_0 = layer_order_lookup[task_0]
    task_1 = layer_order_lookup[task_1]
    task_2 = layer_order_lookup[task_2]

    sat_max = max(1, int(round(sat_max)))
    edge_server_max = max(1, int(round(edge_server_max)))
    sat_idle = int(round(sat_idle))
    edge_server_idle = int(round(edge_server_idle))

    history.reset()
    simulation_time = 60 * 60 * 24

    # interval is irrelevant for pattern="trace", kept for signature compatibility
    total_requests = 200
    interval = simulation_time / total_requests

    serverlessSimulator = ServerlessSimulator(
        max_time=simulation_time,
        detailed_transfer_active=True,
        print_logs=False,
    )

    serverlessSimulator.add_layer(
        LayerConfig(
            name="edge_device",
            idle_timeout=0,
            max_instances=float("inf"),
            compute_time_multiplier=1,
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
    serverlessSimulator.add_layer(
        LayerConfig(
            name="satellite",
            idle_timeout=1,
            max_instances=float("inf"),
            compute_time_multiplier=2,
            cold_start_time=1,
            layer_transfer_to_info={"edge_server": {"bandwidth": 300, "base_latency": 0.05}},
            memory_gb=4,
            vcpu=2,
            instance_based_cost_cpu_per_sec=0.0018,
            instanced_based_cost_cost_memory_gb_per_sec=0.000200,
            request_based_cost_cpu_per_sec=0.002400,
            request_based_cost_cost_memory_gb_per_sec=0.000250,
            cost_per_million_request=40,
        )
    )
    serverlessSimulator.add_layer(
        LayerConfig(
            name="edge_server",
            idle_timeout=1,
            max_instances=float("inf"),
            compute_time_multiplier=1,
            cold_start_time=0.05,
            layer_transfer_to_info={"cloud": {"bandwidth": 100, "base_latency": 0.02}},
            memory_gb=4,
            vcpu=2,
            instance_based_cost_cpu_per_sec=0.00018,
            instanced_based_cost_cost_memory_gb_per_sec=0.0000200,
            request_based_cost_cpu_per_sec=0.0002400,
            request_based_cost_cost_memory_gb_per_sec=0.0000250,
            cost_per_million_request=4.0,
        )
    )
    serverlessSimulator.add_layer(
        LayerConfig(
            name="cloud",
            idle_timeout=1,
            max_instances=float("inf"),
            compute_time_multiplier=0.5,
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

    edge_device = serverlessSimulator.get_layer("edge_device")
    satellite = serverlessSimulator.get_layer("satellite")

    task_0_layer = serverlessSimulator.get_layer(task_0)
    task_1_layer = serverlessSimulator.get_layer(task_1)
    task_2_layer = serverlessSimulator.get_layer(task_2)

    tasks = [
        Task(
            name="video_capture",
            data_mb=0,
            base_compute_time=0,
            max_retries=0,
            retry_delay=0,
            preferred_layer=edge_device,
            latest_layer=edge_device,
            placement_mode="exact",
        ),
        Task(
            name="video_compress",
            data_mb=30,
            base_compute_time=30,
            max_retries=0,
            retry_delay=0,
            preferred_layer=satellite,
            latest_layer=satellite,
            placement_mode="exact",
        ),
        Task(
            name="preprocess",
            data_mb=30,
            base_compute_time=5,
            max_retries=0,
            retry_delay=0,
            preferred_layer=task_0_layer,
            latest_layer=task_0_layer,
            placement_mode="exact",
        ),
        Task(
            name="compress",
            data_mb=30,
            base_compute_time=30,
            max_retries=3,
            retry_delay=2,
            preferred_layer=task_1_layer,
            latest_layer=task_1_layer,
            placement_mode="exact",
        ),
        Task(
            name="compute",
            data_mb=30,
            base_compute_time=50,
            max_retries=3,
            retry_delay=2,
            preferred_layer=task_2_layer,
            latest_layer=task_2_layer,
            placement_mode="exact",
        ),
    ]

    request_manager = RequestManager(
        serverlessSimulator,
        WorkflowTemplate(
            name="img_proc",
            sim=serverlessSimulator,
            tasks=tasks,
            start_layer=edge_device,
        ),
    )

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

    serverlessSimulator.run()

    plotter = SimulatorHistoryPlotter(history, layer_order_name)
    metrics = plotter.metrics

    if debug_trace:
        validate_trace_stream(
            plotter,
            trace_path=TRACE_PATH,
            scale=TRACE_SCALE,
            bin_seconds=TRACE_BIN_SECONDS,
            time_col=TRACE_TIME_COL,
            count_col=TRACE_COUNT_COL,
            workflow_prefix="img_proc",
        )

    total_cost = metrics.total_instance_based_cost
    drop_rate = metrics.workflow.drop_rate
    cold_start_ratio = metrics.instance.cold_start_ratio
    average_workflow_completion_time = metrics.workflow.average_completion_time

    normalized_total_cost = normalize("total_cost", total_cost)
    normalized_average_workflow_completion_time = normalize(
        "average_workflow_completion_time",
        average_workflow_completion_time,
    )

    penalties = 0.0
    score = (
        1 * normalized_total_cost
        + 1 * normalized_average_workflow_completion_time
        + 1 * drop_rate
        + 0 * cold_start_ratio
        + penalties
    )

    sim_run_not_normalized = {
        "cost": total_cost,
        "workflow_completion_time": average_workflow_completion_time,
        "dropped_workflows_ratio": drop_rate,
        "penalties": penalties,
        "score": -score,
        "transfer_data_size": metrics.task.transfer_data_size_per_layer["sum"]["total"],
        "transfer_time": metrics.task.transfer_times_per_layer["sum"]["total"],
        "sat_max": sat_max,
        "edge_server_max": edge_server_max,
        "sat_idle": sat_idle,
        "edge_server_idle": edge_server_idle,
    }

    sim_runs_data.append(sim_run_not_normalized.copy())
    sim_runs_data_not_normalized.append(sim_run_not_normalized.copy())

    end = time.time()
    print(f"Simulation took {end - start:.2f} seconds.")
    print(sim_run_not_normalized)

    return sim_run_not_normalized


# -----------------------------------------------------------------------------
# Base run for normalization + trace sanity check
# -----------------------------------------------------------------------------
run_nsga_sim(
    sat_idle=8000,
    edge_server_idle=1100,
    sat_max=8000,
    edge_server_max=1100,
    task_placement_combination=1,
    debug_trace=DEBUG_TRACE,
)

# -----------------------------------------------------------------------------
# NSGA-II
# -----------------------------------------------------------------------------
problem = SimulatorProblem()

algorithm = NSGA2(pop_size=POP_SIZE)

if MAX_EVALS is None:
    termination = get_termination("n_gen", N_GEN_DEFAULT)
else:
    # n_gen chosen so pop_size * n_gen >= MAX_EVALS
    n_gen = int(np.ceil(float(MAX_EVALS) / float(POP_SIZE)))
    termination = get_termination("n_gen", n_gen)
    print(f"[nsga] MAX_EVALS={MAX_EVALS} POP_SIZE={POP_SIZE} => n_gen={n_gen} (planned evals={POP_SIZE*n_gen})")

res = minimize(problem, algorithm, termination, seed=1, save_history=True, verbose=True)

print(f"[nsga] actual evals: {res.algorithm.evaluator.n_eval}")

# -----------------------------------------------------------------------------
# Pick a "best" solution by sum of normalized objectives
# -----------------------------------------------------------------------------
min_vals = res.F.min(axis=0)
max_vals = res.F.max(axis=0)
denom = max_vals - min_vals
normalized = np.divide(
    res.F - min_vals,
    denom,
    out=np.zeros_like(res.F),
    where=denom != 0,
)
row_sums = np.sum(normalized, axis=1)
best_index = int(np.argmin(row_sums))

best_solution = res.X[best_index]
sat_idle, edge_server_idle, sat_max, edge_server_max, task_placement_combination = best_solution

sim_metrics = run_nsga_sim(
    sat_idle=sat_idle,
    edge_server_idle=edge_server_idle,
    sat_max=sat_max,
    edge_server_max=edge_server_max,
    task_placement_combination=task_placement_combination,
    debug_trace=True,  # validate trace for the chosen solution
)

# -----------------------------------------------------------------------------
# Pareto plots
# -----------------------------------------------------------------------------
F = np.array(res.F)
fig = plt.figure(figsize=(8, 6))
ax = fig.add_subplot(111, projection="3d")
ax.scatter(F[:, 0], F[:, 1], F[:, 2], c="red", s=50)
ax.set_xlabel("Cost")
ax.set_ylabel("Latency")
ax.set_zlabel("Drop Rate")
plt.show()

fig = plt.figure(figsize=(8, 6))
ax = fig.add_subplot(111)
ax.scatter(F[:, 0], F[:, 1], c="red", s=50)
ax.set_xlabel("Cost")
ax.set_ylabel("Latency")
plt.show()

# -----------------------------------------------------------------------------
# History + metrics plots (your plotter)
# -----------------------------------------------------------------------------
plotter = SimulatorHistoryPlotter(history, layer_order_name)
metrics = plotter.metrics
plotter.print_stats()

plotter.plot_bayesian_optimization(sim_run_data=sim_runs_data)
plotter.plot_pareto_plots(sim_runs_data)
plotter.plot_latency_metrics()

print(f"Total evaluations in sim_runs_data: {len(sim_runs_data)}")
print(f"Pareto front solutions in res.F: {len(res.F)}")
print(f"Total function evaluations: {res.algorithm.evaluator.n_eval}")
print(
    "Task placement combination:",
    [layer_order_lookup[i] for i in all_combinations[int(round(task_placement_combination))]],
)

plotter.plot_events_over_time()
plotter.plot_events_over_time_by_layer(layers=["edge_device", "satellite", "edge_server"])

# -----------------------------------------------------------------------------
# FIXED: Requests over time (WORKFLOW_BEGIN only), binned per-minute
# -----------------------------------------------------------------------------
df = plotter.to_dataframe()
df_req = df[df["event_type"] == EventType.WORKFLOW_BEGIN].copy()
df_req["workflow"] = df_req["workflow_id"].astype(str).str.extract(r"([a-zA-Z_]+)")[0]
df_req["minute"] = (df_req["time"] // 60).astype(int)

event_counts = (
    df_req.groupby(["minute", "workflow"], observed=True)
    .size()
    .reset_index(name="count")
)

out_csv = "../logs/requests_over_time_per_minute.csv"
event_counts.to_csv(out_csv, index=False)
print(f"Wrote CSV: {out_csv}")

sns.lineplot(data=event_counts, x="minute", y="count", hue="workflow", marker="o")
plt.xlabel("Minute of day")
plt.ylabel("Requests (workflow starts)")
plt.title("Requests over time (per-minute)")
plt.show()

# -----------------------------------------------------------------------------
# Transfer plot (kept same, but avoid hardcoded colors if you care)
# -----------------------------------------------------------------------------
fig, ax1 = plt.subplots(figsize=(7, 5))

transfer_times = plotter.metrics.task.transfer_times_per_layer["sum"].reindex(
    layer_order_name, fill_value=0
)
transfer_sizes = plotter.metrics.task.transfer_data_size_per_layer["sum"].reindex(
    layer_order_name, fill_value=0
)

x = np.arange(len(layer_order_name))
width = 0.35

ax1.bar(x - width / 2, transfer_times, width)
ax1.set_xlabel("Layer")
ax1.set_ylabel("Total Transfer Time (s)")
ax1.set_xticks(x)
ax1.set_xticklabels(layer_order_name)

ax2 = ax1.twinx()
ax2.bar(x + width / 2, transfer_sizes, width)
ax2.set_ylabel("Total Transfer Size (MB)")

fig.tight_layout()
plt.show()

# -----------------------------------------------------------------------------
# pymoo running metric (unchanged)
# -----------------------------------------------------------------------------
running = RunningMetricAnimation(delta_gen=5, n_plots=5, key_press=False, do_show=True)
for algo in res.history:
    running.update(algo)

X, F = res.opt.get("X", "F")
hist = res.history
print(len(hist))

n_evals = []
hist_F = []

for algo in hist:
    n_evals.append(algo.evaluator.n_eval)
    opt = algo.opt
    feas = np.where(opt.get("feasible"))[0]
    hist_F.append(opt.get("F")[feas])

approx_ideal = F.min(axis=0)
approx_nadir = F.max(axis=0)

metric = Hypervolume(
    ref_point=np.array([1.1, 1.1, 1.1]),
    norm_ref_point=False,
    zero_to_one=True,
    ideal=approx_ideal,
    nadir=approx_nadir,
)

hv = [metric.do(_F) for _F in hist_F]

plt.figure(figsize=(7, 5))
plt.plot(n_evals, hv, lw=0.7)
plt.scatter(n_evals, hv, facecolor="none", edgecolor="black", marker="p")
plt.title("Convergence")
plt.xlabel("Function Evaluations")
plt.ylabel("Hypervolume")
plt.show()

# -----------------------------------------------------------------------------
# Optional: re-run each Pareto solution (expensive)
# -----------------------------------------------------------------------------
best_population_data = []
for i, solution in enumerate(res.X):
    print(f"\nRunning Pareto solution {i + 1}:")
    sat_idle, edge_server_idle, sat_max, edge_server_max, task_placement_combination = solution

    sim_metrics = run_nsga_sim(
        sat_idle=sat_idle,
        edge_server_idle=edge_server_idle,
        sat_max=sat_max,
        edge_server_max=edge_server_max,
        task_placement_combination=task_placement_combination,
        debug_trace=False,
    )
    best_population_data.append(sim_metrics)

    print(f"Parameters: {solution}")
    print(f"Objectives: {res.F[i]}")
    print(f"Metrics: {sim_metrics}")

df_best = pd.DataFrame(best_population_data)
df_best.to_csv("../logs/pareto_sim_data.csv", index=False)
plotter.plot_pareto_plots(best_population_data)

df_runs = pd.DataFrame(sim_runs_data_not_normalized)
df_runs.to_csv("../logs/nsga_sim_runs_data_not_normalized.csv", index=False)

df_runs_norm = pd.DataFrame(sim_runs_data)
df_runs_norm.to_csv("../logs/nsga_sim_runs_data.csv", index=False)
