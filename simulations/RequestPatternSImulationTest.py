import threading
import time

import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib import pyplot as plt
from tqdm import tqdm

from framework.EventType import EventType
from framework.LayerConfig import LayerConfig
from framework.RequesstManager import RequestManager, WorkflowTemplate
from framework.Simulation import ServerlessSimulator
from framework.SimulatorHistory import history, SimulatorHistory
from framework.SimulatorHistoryPlotter import SimulatorHistoryPlotter
from framework.Task import Task


def run_with_progress(serverlessSimulator):
    pbar = tqdm(total=serverlessSimulator.max_time, desc="Simulation", unit="sim-sec", ncols=80)

    stop_flag = threading.Event()

    def poll():
        last = 0
        while not stop_flag.is_set():
            current = serverlessSimulator.current_time
            if current > last:
                pbar.update(current - last)
                last = current
            if current >= serverlessSimulator.max_time:
                break
            time.sleep(0.1)
        final_time = serverlessSimulator.current_time
        if final_time < serverlessSimulator.max_time:
            pbar.update(serverlessSimulator.max_time - final_time)
        pbar.close()

    t = threading.Thread(target=poll, daemon=True)
    t.start()

    serverlessSimulator.run()

    stop_flag.set()
    t.join()
    print("Simulation complete.")


def start_simulation():
    history.reset()

    simulation_time = 60 * 60 * 24

    requests = 200
    interval = simulation_time / requests

    serverlessSimulator = ServerlessSimulator(max_time=simulation_time, detailed_transfer_active=True, print_logs=False)

    serverlessSimulator.add_layer(
        LayerConfig(name="cloud", idle_timeout=0, max_instances=99, compute_time_multiplier=1, cold_start_time=0,
                    layer_transfer_to_info={}, memory_gb=4, vcpu=2, instance_based_cost_cpu_per_sec=0.000018,
                    instanced_based_cost_cost_memory_gb_per_sec=0, request_based_cost_cpu_per_sec=0,
                    request_based_cost_cost_memory_gb_per_sec=0, cost_per_million_request=0,

                    ))

    cloud = serverlessSimulator.get_layer("cloud")
    tasks = [Task(name="task1", data_mb=0, base_compute_time=0.1, max_retries=3, retry_delay=2,
                  preferred_layer=cloud, latest_layer=cloud, placement_mode="exact")]

    request_manager1 = RequestManager(serverlessSimulator,
                                      WorkflowTemplate(name="uniform", sim=serverlessSimulator, tasks=tasks,
                                                       start_layer=cloud))
    request_manager2 = RequestManager(serverlessSimulator,
                                      WorkflowTemplate(name="poisson", sim=serverlessSimulator, tasks=tasks,
                                                       start_layer=cloud))
    request_manager3 = RequestManager(serverlessSimulator,
                                      WorkflowTemplate(name="exponential", sim=serverlessSimulator, tasks=tasks,
                                                       start_layer=cloud))
    request_manager4 = RequestManager(serverlessSimulator,
                                      WorkflowTemplate(name="other", sim=serverlessSimulator, tasks=tasks,
                                                       start_layer=cloud))

    start = time.time()
    request_manager1.start_generating_requests(interval, pattern='uniform')
    request_manager2.start_generating_requests(interval, pattern='poisson')
    request_manager3.start_generating_requests(interval, pattern='exponential')
    other_function = lambda: np.random.normal(loc=interval, scale=interval / 2)

    def wave_function(simulation_time, requests, amplitude=0.8, cycles=3):
        resolution = 20000

        points = np.linspace(0, 1, resolution)
        sine_wave = 1 + amplitude * np.sin(2 * np.pi * cycles * points )
        cdf = np.cumsum(sine_wave)
        cdf /= cdf[-1]

        q = (np.arange(1, requests +1) - 0.5) / requests

        absolute_time = simulation_time * np.interp(q, cdf, points)

        absolute_time = [0.0] + list(absolute_time)
        deltas = np.diff(absolute_time)

        counter = [0]

        def next_delta():
            counter[0] += 1
            if counter[0] >= requests:
                return float("inf")
            return deltas[counter[0]]

        return next_delta


    other_function = wave_function(simulation_time, requests, amplitude=0.1, cycles=4)
    request_manager4.start_generating_requests(interval, pattern='other', other_function=other_function)

    run_with_progress(serverlessSimulator)
    end = time.time()

    print(f"Simulation took {end - start:.2f} seconds to run.")
    plotter = SimulatorHistoryPlotter(history)
    metrics = plotter.metrics

    df = plotter.to_dataframe()
    df['workflow_id'] = df[df['event_type'] == EventType.WORKFLOW_BEGIN]["workflow_id"].str.extract(
        r'([a-zA-Z]+)')

    df['time_bin'] = pd.cut(df['time'], bins=50)
    event_counts = df.groupby(['time_bin', 'workflow_id'], observed=True).size().reset_index(name='count')
    event_counts['bin_center'] = event_counts['time_bin'].apply(lambda x: x.left + (x.right - x.left) / 2)

    sns.lineplot(data=event_counts, x='bin_center', y='count', hue='workflow_id', marker='o')

    plt.xlabel("Seconds")
    plt.ylabel("Requests")
    plt.title("Requests over time")
    plt.show()
