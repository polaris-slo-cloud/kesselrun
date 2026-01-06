import itertools
import time

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from bayes_opt import BayesianOptimization

from framework.EventType import EventType
from framework.LayerConfig import LayerConfig
from framework.RequesstManager import RequestManager, WorkflowTemplate
from framework.Simulation import ServerlessSimulator
from framework.SimulatorHistory import history, SimulatorHistory
from framework.SimulatorHistoryPlotter import SimulatorHistoryPlotter
from framework.Task import Task

movable_tasks = [("preprocess", ["satellite", "groundstation", "edge", "cloud"]),
                 ("compress", ["groundstation", "edge", "cloud"]),
                 ("compute", ["groundstation", "edge", "cloud"])]
layer_order = {"drone": 0, "satellite": 1, "groundstation": 2, "edge": 3, "cloud":4}
layer_order_lookup = {v: k for k, v in layer_order.items()}

task_allowed_layers = [[layer_order[n] for n in allowed] for _, allowed in movable_tasks]
all_combinations = [(t0, t1, t2) for t0, t1, t2 in itertools.product(*task_allowed_layers) if t0 <= t1 <= t2]

sim_runs_data = []
normalize_baseline = {}


def normalize(metric_name, value):
    if metric_name not in normalize_baseline:
        normalize_baseline[metric_name] = value
    if normalize_baseline[metric_name] == 0:
        return 0.0
    return value / normalize_baseline[metric_name]


def run_bayesian_sim(sat_idle, sat_max, gs_idle, gs_max, edge_idle, edge_max, task_placement_combination):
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
    gs_max = max(1, int(round(gs_max)))
    edge_max = max(1, int(round(edge_max)))

    sat_idle = int(round(sat_idle))
    gs_idle = int(round(gs_idle))
    edge_idle = int(round(edge_idle))

    history.reset()
    simulation_time = 60 * 60




    trace_df = pd.read_csv('data/trace_minute_counts.csv')

    total_requests = int(trace_df["count"].sum())

    bin_seconds = 60.0

    t0 = float(trace_df["bin"].min())
    t1 = float(trace_df["bin"].max())

    simulation_time = int((t1 - t0 + 1) * bin_seconds)

    interval = simulation_time / total_requests



    serverlessSimulator = ServerlessSimulator(max_time=simulation_time, detailed_transfer_active=True, print_logs=False)

    serverlessSimulator.add_layer(
        LayerConfig(name="drone", idle_timeout=0, max_instances=float('inf'), compute_time_multiplier=1,
                    cold_start_time=0, layer_transfer_to_info={"satellite": {"bandwidth": 300, "base_latency": 0.05}},
                    memory_gb=4, vcpu=2, instance_based_cost_cpu_per_sec=0.000018,
                    instanced_based_cost_cost_memory_gb_per_sec=0.00000200, request_based_cost_cpu_per_sec=0.00002400,
                    request_based_cost_cost_memory_gb_per_sec=0.00000250, cost_per_million_request=0.40, ))
    serverlessSimulator.add_layer(
        LayerConfig(name="satellite", idle_timeout=sat_idle, max_instances=sat_max, compute_time_multiplier=2,
                    cold_start_time=1,
                    layer_transfer_to_info={"groundstation": {"bandwidth": 300, "base_latency": 0.05}}, memory_gb=4,
                    vcpu=2, instance_based_cost_cpu_per_sec=0.0018,
                    instanced_based_cost_cost_memory_gb_per_sec=0.000200, request_based_cost_cpu_per_sec=0.002400,
                    request_based_cost_cost_memory_gb_per_sec=0.000250, cost_per_million_request=40, ))
    serverlessSimulator.add_layer(
        LayerConfig(name="groundstation", idle_timeout=gs_idle, max_instances=gs_max, compute_time_multiplier=1.5,
                    cold_start_time=0.1, layer_transfer_to_info={"edge": {"bandwidth": 100, "base_latency": 0.02}},
                    memory_gb=4, vcpu=2, instance_based_cost_cpu_per_sec=0.000018,
                    instanced_based_cost_cost_memory_gb_per_sec=0.00000200, request_based_cost_cpu_per_sec=0.00002400,
                    request_based_cost_cost_memory_gb_per_sec=0.00000250, cost_per_million_request=0.40, ))
    serverlessSimulator.add_layer(
        LayerConfig(name="edge", idle_timeout=edge_idle, max_instances=edge_max, compute_time_multiplier=1,
                    cold_start_time=0.05, layer_transfer_to_info={"cloud": {"bandwidth": 100, "base_latency": 0.02}},
                    memory_gb=4, vcpu=2, instance_based_cost_cpu_per_sec=0.000018,
                    instanced_based_cost_cost_memory_gb_per_sec=0.0000200, request_based_cost_cpu_per_sec=0.0002400,
                    request_based_cost_cost_memory_gb_per_sec=0.0000250, cost_per_million_request=4.0, ))
    serverlessSimulator.add_layer(
        LayerConfig(name="cloud", idle_timeout=float('inf'), max_instances=5, compute_time_multiplier=0.5,
                    cold_start_time=1, layer_transfer_to_info={}, memory_gb=4, vcpu=2,
                    instance_based_cost_cpu_per_sec=0.000018, instanced_based_cost_cost_memory_gb_per_sec=0.00000200,
                    request_based_cost_cpu_per_sec=0.00002400, request_based_cost_cost_memory_gb_per_sec=0.00000250,
                    cost_per_million_request=0.40, ))

    drone = serverlessSimulator.get_layer("drone")
    satellite = serverlessSimulator.get_layer("satellite")
    groundstation = serverlessSimulator.get_layer("groundstation")
    edge = serverlessSimulator.get_layer("edge")
    cloud = serverlessSimulator.get_layer("cloud")

    task_0_layer = serverlessSimulator.get_layer(task_0)
    task_1_layer = serverlessSimulator.get_layer(task_1)
    task_2_layer = serverlessSimulator.get_layer(task_2)

    # firstt wo task are fixed
    tasks = [Task(name="video_capture", data_mb=0, base_compute_time=0, max_retries=3, retry_delay=2,
                  preferred_layer=drone, latest_layer=drone, placement_mode="exact"),
             Task(name="video_compress", data_mb=3000, base_compute_time=60, max_retries=3, retry_delay=2,
                  preferred_layer=satellite, latest_layer=satellite, placement_mode="exact"),
             Task(name="preprocess", data_mb=5000, base_compute_time=5, max_retries=3, retry_delay=2,
                  preferred_layer=task_0_layer, latest_layer=task_0_layer, placement_mode="exact"),
             Task(name="compress", data_mb=10, base_compute_time=20, max_retries=3, retry_delay=2,
                  preferred_layer=task_1_layer, latest_layer=task_1_layer, placement_mode="exact"),
             Task(name="compute", data_mb=5, base_compute_time=10, max_retries=3, retry_delay=2,
                  preferred_layer=task_2_layer, latest_layer=task_2_layer, placement_mode="exact")]

    penalties = 0.0
    # large data task should be handled before cloud
    if task_0 == "cloud":
        penalties += 0.25#pass

    request_manager = RequestManager(serverlessSimulator,
                                     WorkflowTemplate(name="img_proc", sim=serverlessSimulator, tasks=tasks,
                                                      start_layer=drone))

    request_manager.start_generating_requests(interval, pattern='trace')
    serverlessSimulator.run()

    plotter = SimulatorHistoryPlotter(history)
    metrics = plotter.metrics
    plotter.print_stats()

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
         "dropped_workflows_ratio": drop_rate, "coldstart_ratio": cold_start_ratio, "penalties": penalties, "score": -score}
    sim_runs_data.append(sim_run)

    end = time.time()
    print(f"Simulation for bayesian iteration took {end - start:.2f} seconds to run. ")
    print(sim_run)
    return -score


def start_bayesian():
    history.reset()

    # base run for normalization
    run_bayesian_sim(sat_idle=10, gs_idle=10, edge_idle=10, sat_max=10, gs_max=10,
                 edge_max=10, task_placement_combination=1)



    pbounds = {"sat_idle": (1, 150), "sat_max": (1, 5), "gs_idle": (10, 150), "gs_max": (1, 5), "edge_idle": (1, 150),
               "edge_max": (1, 5), "task_placement_combination": (0, len(all_combinations)-1), }
    optimizer = BayesianOptimization(f=run_bayesian_sim, pbounds=pbounds, random_state=1, verbose=2)
    optimizer.maximize(init_points=15, n_iter=50)


    run_bayesian_sim(**optimizer.max['params'])

    plotter = SimulatorHistoryPlotter(history)
    metrics = plotter.metrics
    plotter.print_stats()
    print(f" simulation run data results with score: {sim_runs_data}")
    print(f" Best run score: {optimizer.max['target']}")
    print(f"Best simulation run: {sim_runs_data[-1]}")
    print("Best run pbounds:", optimizer.max)
    print("Best task placement combination:",
          all_combinations[round(optimizer.max['params']['task_placement_combination'])])
    print("Best task placement combination (layer names):",
          [layer_order_lookup[i] for i in all_combinations[round(optimizer.max['params']['task_placement_combination'])]])
    plotter.plot_events_over_time()
    plotter.plot_events_over_time_by_layer()
    plotter.plot_event_counts_by_layer()
    plotter.plot_cumulative_events()
    plotter.plot_cumulative_events(event_type=[EventType.WORKFLOW_BEGIN, EventType.WORKFLOW_COMPLETED,
                                            EventType.WORKFLOW_DROPPED_TASK_HAS_MAX_RETRIES])
    plotter.plot_cumulative_events(event_type=[EventType.TASK_STARTED, EventType.TASK_COMPLETED, EventType.TASK_FAILED])

    df = pd.DataFrame([{**res["params"], "target": res["target"]} for res in optimizer.res])

    sns.pairplot(df, vars=list(pbounds.keys()), hue="target", palette="viridis")
    plt.show()


    df = pd.DataFrame(sim_runs_data)
    sns.pairplot(df, vars=[k for k in sim_runs_data[1].keys() if k != "score"], hue="score", palette="viridis")
    plt.show()

    plotter.plot_bayesian_optimization(optimizer.res, sim_runs_data)
    plotter.plot_pareto_plots(sim_runs_data)
    plotter.plot_user_relevant_events()
    plotter.plot_latency_metrics()
    plotter.plot_metrics_dashboard()

    dataframe = plotter.to_dataframe()
    df_csv = dataframe.to_csv("logs/simulation_results_bayesian.csv", index=False)

    return optimizer
