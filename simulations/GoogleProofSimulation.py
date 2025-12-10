import threading
import time

from tqdm import tqdm

from framework.LayerConfig import LayerConfig
from framework.RequesstManager import RequestManager, WorkflowTemplate
from framework.Simulation import ServerlessSimulator
from framework.SimulatorHistory import history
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


# Proof
# Google Example 4:
# https://web.archive.org/web/20250625155641/https://cloud.google.com/run/pricing?hl=en
# Example 4: Process records from a database at the beginning of each hour: Let's assume that you deployed a Cloud Run Job in asia-east1.
# Your Job is configured with 2 vCPU, 4 GiB, is triggered once per hour, contains 10 tasks and each task requires 2 minutes to complete.
#
# Total charge
#
# When excluding the vCPU & Memory free tiers, the total charge for this workload is as follows:
#
# ($0.00 Request charges) + ($31.536 vCPU charges) + ($7.008 Memory charges) = $38.544.
def start_simulation():
    history.reset()

    simulation_time = 60 * 60 * 730

    requests = 730  # one request every hour for 30 days
    interval = simulation_time / requests

    serverlessSimulator = ServerlessSimulator(max_time=simulation_time, detailed_transfer_active=True, print_logs=False)

    serverlessSimulator.add_layer(
        LayerConfig(name="cloud", idle_timeout=0, max_instances=1, compute_time_multiplier=1, cold_start_time=0,
                    layer_transfer_to_info={}, memory_gb=4, vcpu=2, instance_based_cost_cpu_per_sec=0.000018,
                    # google cloud function cost per vCPU per second
                    instanced_based_cost_cost_memory_gb_per_sec=0.00000200,
                    # google cloud function cost per GB of memory per second
                    request_based_cost_cpu_per_sec=0.00002400,  # google cloud function cost per vCPU per second
                    request_based_cost_cost_memory_gb_per_sec=0.00000250,
                    # google cloud function cost per GB of memory per second
                    cost_per_million_request=0.40,  # google cloud function cost per million requests

                    ))

    cloud = serverlessSimulator.get_layer("cloud")
    tasks = [Task(name="task1", data_mb=0, base_compute_time=120, max_retries=3, retry_delay=2,
                  preferred_layer=cloud, latest_layer=cloud, placement_mode="exact"),
             Task(name="task2", data_mb=0, base_compute_time=120, max_retries=3, retry_delay=2,
                  preferred_layer=cloud, latest_layer=cloud, placement_mode="exact"),
             Task(name="task3", data_mb=0, base_compute_time=120, max_retries=3, retry_delay=2,
                  preferred_layer=cloud, latest_layer=cloud, placement_mode="exact"),
             Task(name="task4", data_mb=0, base_compute_time=120, max_retries=3, retry_delay=2,
                  preferred_layer=cloud, latest_layer=cloud, placement_mode="exact"),
             Task(name="task5", data_mb=0, base_compute_time=120, max_retries=3, retry_delay=2,
                  preferred_layer=cloud, latest_layer=cloud, placement_mode="exact"),
             Task(name="task6", data_mb=0, base_compute_time=120, max_retries=3, retry_delay=2,
                  preferred_layer=cloud, latest_layer=cloud, placement_mode="exact"),
             Task(name="task7", data_mb=0, base_compute_time=120, max_retries=3, retry_delay=2,
                  preferred_layer=cloud, latest_layer=cloud, placement_mode="exact"),
             Task(name="task8", data_mb=0, base_compute_time=120, max_retries=3, retry_delay=2,
                  preferred_layer=cloud, latest_layer=cloud, placement_mode="exact"),
             Task(name="task9", data_mb=0, base_compute_time=120, max_retries=3, retry_delay=2,
                  preferred_layer=cloud, latest_layer=cloud, placement_mode="exact"),
             Task(name="task10", data_mb=0, base_compute_time=120, max_retries=3, retry_delay=2,
                  preferred_layer=cloud, latest_layer=cloud, placement_mode="exact")]

    request_manager = RequestManager(serverlessSimulator,
                                     WorkflowTemplate(name="google_example_4", sim=serverlessSimulator, tasks=tasks,
                                                      start_layer=cloud))

    start = time.time()
    request_manager.start_generating_requests(interval, pattern='uniform')
    run_with_progress(serverlessSimulator)
    end = time.time()

    print(f"Simulation took {end - start:.2f} seconds to run.")
    plotter = SimulatorHistoryPlotter(history, layer_order=["cloud"])
    metrics = plotter.metrics
    plotter.print_stats()
