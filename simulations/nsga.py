import itertools
import time

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.core.problem import ElementwiseProblem
from pymoo.indicators.hv import Hypervolume
from pymoo.optimize import minimize
from pymoo.termination import get_termination
from pymoo.util.running_metric import RunningMetricAnimation
import seaborn as sns

from framework.EventType import EventType
from framework.LayerConfig import LayerConfig
from framework.RequesstManager import RequestManager, WorkflowTemplate
from framework.Simulation import ServerlessSimulator
from framework.SimulatorHistory import history
from framework.SimulatorHistoryPlotter import SimulatorHistoryPlotter
from framework.Task import Task

movable_tasks = [("preprocess", ["satellite", "edge_server", "cloud"]),
                 ("compress", ["edge_server", "cloud"]), ("compute", ["edge_server", "cloud"])]
layer_order = {"edge_device": 0, "satellite": 1, "edge_server": 2, "cloud": 3}
layer_order_lookup = {v: k for k, v in layer_order.items()}
layer_order_name = ["edge_device", "satellite", "edge_server", "cloud"]
task_allowed_layers = [[layer_order[n] for n in allowed] for _, allowed in movable_tasks]
all_combinations = [(t0, t1, t2) for t0, t1, t2 in itertools.product(*task_allowed_layers) if t0 <= t1 <= t2]

sim_runs_data = []
sim_runs_data_not_normalized = []
normalize_baseline = {}


def normalize(metric_name, value):
    if metric_name not in normalize_baseline:
        normalize_baseline[metric_name] = value
    if normalize_baseline[metric_name] == 0:
        return 0.0
    return value / normalize_baseline[metric_name]


class SimulatorProblem(ElementwiseProblem):
    def __init__(self):
        super().__init__(n_var=5,  # 2 idle times + 2 max instances + task_placement_combination
            n_obj=3,  # objectives: cost, latency, drop rate
            xl=np.array([1, 1, 1, 1, 0]),
            # lower bounds for [sat_idle, edge_server_idle, sat_max, edge_server_max]
            xu=np.array([150, 150, 20, 10, len(all_combinations) - 1])  # upper bounds
        )

    def _evaluate(self, x, out, *args, **kwargs):

        sat_idle, edge_server_idle, sat_max, edge_server_max, task_placement_combination = x

        sim_metrics = run_nsga_sim(sat_idle=sat_idle, edge_server_idle=edge_server_idle, sat_max=sat_max, edge_server_max=edge_server_max, task_placement_combination=task_placement_combination)

        # minimize all
        out["F"] = [sim_metrics["cost"], sim_metrics["workflow_completion_time"],
            sim_metrics["dropped_workflows_ratio"]]


def run_nsga_sim(sat_idle, edge_server_idle, sat_max, edge_server_max, task_placement_combination):
    start = time.time()
    task_placement_combination = round(task_placement_combination)
    task_0 = all_combinations[task_placement_combination][0]
    task_1 = all_combinations[task_placement_combination][1]
    task_2 = all_combinations[task_placement_combination][2]

    if not (task_0 <= task_1 <= task_2):
        raise Exception(f"Should never happen with filtered combinations: {task_0}, {task_1}, {task_2}")

    task_0 = layer_order_lookup[task_0]
    task_1 = layer_order_lookup[task_1]
    task_2 = layer_order_lookup[task_2]

    sat_max = max(1, int(round(sat_max)))
    edge_server_max = max(1, int(round(edge_server_max)))

    sat_idle = int(round(sat_idle))
    edge_server_idle = int(round(edge_server_idle))

    history.reset()
    simulation_time = 60 * 60 * 24

    total_requests = 200
    interval = simulation_time / total_requests

    serverlessSimulator = ServerlessSimulator(max_time=simulation_time, detailed_transfer_active=True, print_logs=False)

    serverlessSimulator.add_layer(
        LayerConfig(name="edge_device", idle_timeout=0, max_instances=float('inf'), compute_time_multiplier=1,
                    cold_start_time=0, layer_transfer_to_info={"satellite": {"bandwidth": 300, "base_latency": 0.05}},
                    memory_gb=4, vcpu=2, instance_based_cost_cpu_per_sec=0.000018,
                    instanced_based_cost_cost_memory_gb_per_sec=0.00000200, request_based_cost_cpu_per_sec=0.00002400,
                    request_based_cost_cost_memory_gb_per_sec=0.00000250, cost_per_million_request=0.40, ))
    serverlessSimulator.add_layer(
        LayerConfig(name="satellite", idle_timeout=sat_idle, max_instances=sat_max, compute_time_multiplier=2,
                    cold_start_time=1,
                    layer_transfer_to_info={"edge_server": {"bandwidth": 300, "base_latency": 0.05}}, memory_gb=4,
                    vcpu=2, instance_based_cost_cpu_per_sec=0.0018,
                    instanced_based_cost_cost_memory_gb_per_sec=0.000200, request_based_cost_cpu_per_sec=0.002400,
                    request_based_cost_cost_memory_gb_per_sec=0.000250, cost_per_million_request=40, ))
    serverlessSimulator.add_layer(
        LayerConfig(name="edge_server", idle_timeout=edge_server_idle, max_instances=edge_server_max, compute_time_multiplier=1,
                    cold_start_time=0.05, layer_transfer_to_info={"cloud": {"bandwidth": 100, "base_latency": 0.02}},
                    memory_gb=4, vcpu=2, instance_based_cost_cpu_per_sec=0.00018,
                    instanced_based_cost_cost_memory_gb_per_sec=0.0000200, request_based_cost_cpu_per_sec=0.0002400,
                    request_based_cost_cost_memory_gb_per_sec=0.0000250, cost_per_million_request=4.0, ))
    serverlessSimulator.add_layer(
        LayerConfig(name="cloud", idle_timeout=1, max_instances=float('inf'), compute_time_multiplier=0.5,
                    cold_start_time=1, layer_transfer_to_info={}, memory_gb=4, vcpu=2,
                    instance_based_cost_cpu_per_sec=0.000018, instanced_based_cost_cost_memory_gb_per_sec=0.00000200,
                    request_based_cost_cpu_per_sec=0.00002400, request_based_cost_cost_memory_gb_per_sec=0.00000250,
                    cost_per_million_request=0.40, ))

    edge_device = serverlessSimulator.get_layer("edge_device")
    satellite = serverlessSimulator.get_layer("satellite")
    edge_server = serverlessSimulator.get_layer("edge_server")
    cloud = serverlessSimulator.get_layer("cloud")

    task_0_layer = serverlessSimulator.get_layer(task_0)
    task_1_layer = serverlessSimulator.get_layer(task_1)
    task_2_layer = serverlessSimulator.get_layer(task_2)

    # firstt wo task are fixed
    tasks = [Task(name="video_capture", data_mb=0, base_compute_time=0, max_retries=3, retry_delay=2,
                  preferred_layer=edge_device, latest_layer=edge_device, placement_mode="exact"),
        Task(name="video_compress", data_mb=3000, base_compute_time=30, max_retries=3, retry_delay=2,
             preferred_layer=satellite, latest_layer=satellite, placement_mode="exact"),
        Task(name="preprocess", data_mb=1500, base_compute_time=5, max_retries=3, retry_delay=2,
             preferred_layer=task_0_layer, latest_layer=task_0_layer, placement_mode="exact"),
        Task(name="compress", data_mb=100, base_compute_time=30, max_retries=3, retry_delay=2,
             preferred_layer=task_1_layer, latest_layer=task_1_layer, placement_mode="exact"),
        Task(name="compute", data_mb=5, base_compute_time=50, max_retries=3, retry_delay=2,
             preferred_layer=task_2_layer, latest_layer=task_2_layer, placement_mode="exact")]

    penalties = 0.0
    # large data task should be handled before cloud
    if task_0 == "cloud":
        #penalties += 0.25  # pass
        pass

    request_manager = RequestManager(serverlessSimulator,
                                     WorkflowTemplate(name="img_proc", sim=serverlessSimulator, tasks=tasks,
                                                      start_layer=edge_device))

    request_manager.start_generating_requests(interval, pattern='exponential')
    serverlessSimulator.run()

    plotter = SimulatorHistoryPlotter(history, layer_order_name)
    metrics = plotter.metrics
    # plotter.print_stats()

    total_cost = metrics.total_instance_based_cost
    drop_rate = metrics.workflow.drop_rate
    cold_start_ratio = metrics.instance.cold_start_ratio
    average_workflow_completion_time = metrics.workflow.average_completion_time

    normalized_total_cost = normalize("total_cost", total_cost)
    normalized_average_workflow_completion_time = normalize("average_workflow_completion_time",
                                                            average_workflow_completion_time)

    weight_cost, weight_average_workflows_completed, weight_dropped_workflows, weight_ratio_coldstarts = 1, 1, 1, 0
    score = (
            weight_cost * normalized_total_cost + weight_average_workflows_completed * normalized_average_workflow_completion_time + weight_dropped_workflows * drop_rate + weight_ratio_coldstarts * cold_start_ratio + penalties)

    sim_run = {"cost": normalized_total_cost, "workflow_completion_time": normalized_average_workflow_completion_time,
         "dropped_workflows_ratio": drop_rate,  "penalties": penalties, "score": -score}

    sim_run_not_normalized = {
        "cost": total_cost,
        "workflow_completion_time": average_workflow_completion_time,
        "dropped_workflows_ratio": drop_rate,
        "penalties": penalties,
        "score": -score
    }
    sim_runs_data.append(sim_run_not_normalized.copy())

    sim_run_not_normalized["transfer_data_size"] = metrics.task.transfer_data_size_per_layer["sum"]["total"]
    sim_run_not_normalized["transfer_time"] = metrics.task.transfer_times_per_layer["sum"]["total"]
    sim_run_not_normalized["sat_max"] = sat_max
    sim_run_not_normalized["edge_server_max"] = edge_server_max
    sim_run_not_normalized["sat_idle"] = sat_idle
    sim_run_not_normalized["edge_server_idle"] = edge_server_idle
    sim_runs_data_not_normalized.append(sim_run_not_normalized)

    end = time.time()
    print(f"Simulation for bayesian iteration took {end - start:.2f} seconds to run. ")
    print(sim_run_not_normalized)

    return sim_run_not_normalized

# base run for normalization
run_nsga_sim(sat_idle=10, edge_server_idle=10, sat_max=10,
    edge_server_max=10, task_placement_combination=1)




problem = SimulatorProblem()
algorithm = NSGA2(pop_size=90)  # adjust population size
termination = get_termination("n_gen", 111)  # adjust generations

res = minimize(problem, algorithm, termination, seed=1, save_history=True, verbose=True)

print("Decision variables for Pareto solutions:")
print(res.X)
print("Pareto front objectives:")
print(res.F)

#normalized = (res.F - res.F.min(axis=0)) / (res.F.max(axis=0) - res.F.min(axis=0))
min_vals = res.F.min(axis=0)
max_vals = res.F.max(axis=0)
denom = max_vals - min_vals
normalized = np.divide(
    res.F - min_vals,
    denom,
    out=np.zeros_like(res.F),
    where=denom != 0
)
row_sums = np.sum(normalized, axis=1)
best_index = np.argmin(row_sums)


#best_cost_idx = np.argmin(res.F[:, 0])
best_solution = res.X[best_index]
sat_idle, edge_server_idle, sat_max, edge_server_max, task_placement_combination = best_solution
sim_metrics = run_nsga_sim(sat_idle=sat_idle, edge_server_idle=edge_server_idle, sat_max=sat_max,
    edge_server_max=edge_server_max, task_placement_combination=task_placement_combination)

F = np.array(res.F)
fig = plt.figure(figsize=(8, 6))
ax = fig.add_subplot(111, projection='3d')
ax.scatter(F[:, 0], F[:, 1], F[:, 2], c='red', s=50)
ax.set_xlabel("Cost")
ax.set_ylabel("Latency")
ax.set_zlabel("Drop Rate")
plt.show()

F = np.array(res.F)
fig = plt.figure(figsize=(8, 6))
ax = fig.add_subplot(111)
ax.scatter(F[:, 0], F[:, 1], c='red', s=50)
ax.set_xlabel("Cost")
ax.set_ylabel("Latency")
plt.show()

plotter = SimulatorHistoryPlotter(history, layer_order_name)
metrics = plotter.metrics
plotter.print_stats()

plotter.plot_bayesian_optimization(sim_run_data=sim_runs_data)
plotter.plot_pareto_plots(sim_runs_data)
plotter.plot_latency_metrics()
print(f"Total evaluations in sim_runs_data: {len(sim_runs_data)}")
print(f"Pareto front solutions in res.F: {len(res.F)}")
print(f"Total function evaluations: {res.algorithm.evaluator.n_eval}")
print(f" Task placement combination: {[layer_order_lookup[i] for i in all_combinations[round(task_placement_combination)]]}")
plotter.plot_events_over_time()
plotter.plot_events_over_time_by_layer(layers=["edge_device", "satellite", "edge_server"])

df = plotter.to_dataframe()
df['workflow_id'] = df[df['event_type'] == EventType.WORKFLOW_BEGIN]["workflow_id"].str.extract(
    r'([a-zA-Z]+)')

df['time_bin'] = pd.cut(df['time'], bins=50)
event_counts = df.groupby(['time_bin', 'workflow_id'], observed=True).size().reset_index(name='count')
event_counts['bin_center'] = event_counts['time_bin'].apply(lambda x: x.left + (x.right - x.left) / 2)

sns.lineplot(data=event_counts, x='bin_center', y='count', marker='o')

plt.xlabel("Seconds")
plt.ylabel("Requests")
plt.title("Requests over time")
plt.show()

# --- data plot
fig, ax1 = plt.subplots(figsize=(7, 5))

# Extract sum of transfer times and data sizes
transfer_times = plotter.metrics.task.transfer_times_per_layer['sum'].reindex(layer_order_name, fill_value=0)
transfer_sizes = plotter.metrics.task.transfer_data_size_per_layer['sum'].reindex(layer_order_name, fill_value=0)

x = np.arange(len(layer_order_name))
width = 0.35

# Plot transfer times
rects1 = ax1.bar(x - width/2, transfer_times, width, color='blue')
ax1.set_xlabel('Layer')
ax1.set_ylabel('Total Transfer Time (s)', color='blue')
ax1.tick_params(axis='y', labelcolor='blue')
ax1.set_xticks(x)
ax1.set_xticklabels(layer_order_name)

ax2 = ax1.twinx()
rects2 = ax2.bar(x + width/2, transfer_sizes, width, color='red')
ax2.set_ylabel('Total Transfer Size (MB)', color='red')
ax2.tick_params(axis='y', labelcolor='red')
fig.tight_layout()
plt.show()

#plotter.plot_metrics_dashboard()
#### part rom the pymoo docs

running = RunningMetricAnimation(delta_gen=5, n_plots=5, key_press=False, do_show=True)

for algorithm in res.history:
    running.update(algorithm)

X, F = res.opt.get("X", "F")

hist = res.history
print(len(hist))

n_evals = []  # corresponding number of function evaluations\
hist_F = []  # the objective space values in each generation
hist_cv = []  # constraint violation in each generation
hist_cv_avg = []  # average constraint violation in the whole population

for algo in hist:
    # store the number of function evaluations
    n_evals.append(algo.evaluator.n_eval)

    # retrieve the optimum from the algorithm
    opt = algo.opt

    # store the least contraint violation and the average in each population
    hist_cv.append(opt.get("CV").min())
    hist_cv_avg.append(algo.pop.get("CV").mean())

    # filter out only the feasible and append and objective space values
    feas = np.where(opt.get("feasible"))[0]
    hist_F.append(opt.get("F")[feas])

approx_ideal = F.min(axis=0)
approx_nadir = F.max(axis=0)
metric = Hypervolume(ref_point=np.array([1.1, 1.1, 1.1]), norm_ref_point=False, zero_to_one=True, ideal=approx_ideal,
                     nadir=approx_nadir)

hv = [metric.do(_F) for _F in hist_F]
# hv = [metric.do(_F) for _F in hist_F if _F.shape[0] > 0 and _F.shape[1] == 3]

plt.figure(figsize=(7, 5))
plt.plot(n_evals, hv, color='black', lw=0.7, label="Avg. CV of Pop")
plt.scatter(n_evals, hv, facecolor="none", edgecolor='black', marker="p")
plt.title("Convergence")
plt.xlabel("Function Evaluations")
plt.ylabel("Hypervolume")
plt.show()

best_population_data = []
for i, solution in enumerate(res.X):
    print(f"\nRunning Pareto solution {i + 1}:")
    sat_idle, edge_server_idle, sat_max, edge_server_max, task_placement_combination = solution

    sim_metrics = run_nsga_sim(sat_idle=sat_idle, edge_server_idle=edge_server_idle, sat_max=sat_max,
        edge_server_max=edge_server_max, task_placement_combination=task_placement_combination)
    best_population_data.append(sim_metrics)

    print(f"Parameters: {solution}")
    print(f"Objectives: {res.F[i]}")
    print(f"Metrics: {sim_metrics}")

df = pd.DataFrame(best_population_data)
df.to_csv("pareto_sim_data.csv", index=False)
plotter.plot_pareto_plots(best_population_data)

df = pd.DataFrame(sim_runs_data_not_normalized)
df.to_csv("nsga_sim_runs_data_not_normalized.csv", index=False)
df = pd.DataFrame(sim_runs_data)
df.to_csv("nsga_sim_runs_data.csv", index=False)


