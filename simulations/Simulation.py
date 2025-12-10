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


def benchmark_simulation():
    runs = 5
    durations = []
    for i in range(runs):
        print(f"\n=== Run {i + 1}/{runs} ===")
        history.reset()
        run_duration = start_simulation()
        durations.append(run_duration)
    total_time = sum(durations)
    avg_time = total_time / runs if runs else 0.0
    print("\n=== Summary ===")
    print(f"Total time over {runs} runs: {total_time:.2f} s")
    print(f"Average per run: {avg_time:.2f} s")
    print(f"Min run: {min(durations):.2f} s | Max run: {max(durations):.2f} s")


def start_simulation():
    history.reset()

    simulation_time = 60 * 60  # 65

    requests = 200
    interval = simulation_time / requests
    # interval = 1 / 5

    serverlessSimulator = ServerlessSimulator(max_time=simulation_time, detailed_transfer_active=True, print_logs=False)

    serverlessSimulator.add_layer(
        LayerConfig(name="drone", idle_timeout=0, max_instances=float('inf'), compute_time_multiplier=1,
            cold_start_time=0, layer_transfer_to_info={"satellite": {"bandwidth": 1000, "base_latency": 0.1}},
            memory_gb=4, vcpu=2, instance_based_cost_cpu_per_sec=0.000018,
            instanced_based_cost_cost_memory_gb_per_sec=0.00000200, request_based_cost_cpu_per_sec=0.00002400,
            request_based_cost_cost_memory_gb_per_sec=0.00000250, cost_per_million_request=0.40, ))
    serverlessSimulator.add_layer(
        LayerConfig(name="satellite", idle_timeout=5, max_instances=3, compute_time_multiplier=2, cold_start_time=1,
            layer_transfer_to_info={"groundstation": {"bandwidth": 1000, "base_latency": 0.1}}, memory_gb=4, vcpu=2,
            instance_based_cost_cpu_per_sec=0.0018, instanced_based_cost_cost_memory_gb_per_sec=0.000200,
            request_based_cost_cpu_per_sec=0.002400, request_based_cost_cost_memory_gb_per_sec=0.000250,
            cost_per_million_request=40, ))
    serverlessSimulator.add_layer(
        LayerConfig(name="groundstation", idle_timeout=60, max_instances=5, compute_time_multiplier=1.5,
            cold_start_time=0.1, layer_transfer_to_info={"edge": {"bandwidth": 100, "base_latency": 0.2}}, memory_gb=4,
            vcpu=2, instance_based_cost_cpu_per_sec=0.000018, instanced_based_cost_cost_memory_gb_per_sec=0.00000200,
            request_based_cost_cpu_per_sec=0.00002400, request_based_cost_cost_memory_gb_per_sec=0.00000250,
            cost_per_million_request=0.40, ))
    serverlessSimulator.add_layer(
        LayerConfig(name="edge", idle_timeout=5, max_instances=1, compute_time_multiplier=1, cold_start_time=0.05,
            layer_transfer_to_info={"cloud": {"bandwidth": 250, "base_latency": 0.5}}, memory_gb=4, vcpu=2,
            instance_based_cost_cpu_per_sec=0.000018, instanced_based_cost_cost_memory_gb_per_sec=0.00000200,
            request_based_cost_cpu_per_sec=0.00002400, request_based_cost_cost_memory_gb_per_sec=0.00000250,
            cost_per_million_request=0.40, ))
    serverlessSimulator.add_layer(
        LayerConfig(name="cloud", idle_timeout=float('inf'), max_instances=5, compute_time_multiplier=0.5,
            cold_start_time=1, layer_transfer_to_info={}, memory_gb=4, vcpu=2, instance_based_cost_cpu_per_sec=0.000018,
            # google cloud function cost per vCPU per second
            instanced_based_cost_cost_memory_gb_per_sec=0.00000200,
            # google cloud function cost per GB of memory per second
            request_based_cost_cpu_per_sec=0.00002400,  # google cloud function cost per vCPU per second
            request_based_cost_cost_memory_gb_per_sec=0.00000250,
            # google cloud function cost per GB of memory per second
            cost_per_million_request=0.40,  # google cloud function cost per million requests

        ))

    drone = serverlessSimulator.get_layer("drone")
    satellite = serverlessSimulator.get_layer("satellite")
    groundstation = serverlessSimulator.get_layer("groundstation")
    edge = serverlessSimulator.get_layer("edge")
    cloud = serverlessSimulator.get_layer("cloud")
    tasks = [Task(name="video_capture", data_mb=0, base_compute_time=0, max_retries=3, retry_delay=2,
                  preferred_layer=drone, latest_layer=drone, placement_mode="exact"),
             Task(name="video_compress", data_mb=3000, base_compute_time=60, max_retries=3,
                  retry_delay=2, preferred_layer=satellite, latest_layer=satellite, placement_mode="exact"),
             Task(name="preprocess", data_mb=500, base_compute_time=5, max_retries=3, retry_delay=2,
                  preferred_layer=groundstation, latest_layer=groundstation, placement_mode="exact"),
             Task(name="compress", data_mb=10, base_compute_time=20, max_retries=3, retry_delay=2,
                  preferred_layer=edge, latest_layer=edge, placement_mode="exact"),
             Task(name="compute", data_mb=5, base_compute_time=10, max_retries=3, retry_delay=2,
                  preferred_layer=cloud, latest_layer=cloud, placement_mode="exact")]

    request_manager = RequestManager(serverlessSimulator,
                                     WorkflowTemplate(name="img_proc", sim=serverlessSimulator, tasks=tasks,
                                         start_layer=drone))

    tasks2 = [Task(name="busy_task1", data_mb=0, base_compute_time=2, max_retries=3, retry_delay=2,
                   preferred_layer=cloud, latest_layer=cloud, placement_mode="exact"),
              Task(name="busy_task2", data_mb=0, base_compute_time=2, max_retries=3, retry_delay=2,
                   preferred_layer=cloud, latest_layer=cloud, placement_mode="exact")]

    request_manager2 = RequestManager(serverlessSimulator,
                                      WorkflowTemplate(name="busy_workflow", sim=serverlessSimulator, tasks=tasks2,
                                          start_layer=cloud))

    start = time.time()
    request_manager.start_generating_requests(interval, pattern='uniform')
    # request_manager2.start_generating_requests(interval, start_delay=0.01, pattern='uniform')

    run_with_progress(serverlessSimulator)

    end = time.time()

    print(f"Simulation took {end - start:.2f} seconds to run.")


    plotter = SimulatorHistoryPlotter(history)
    metrics = plotter.metrics
    plotter.print_stats()
    dataframe = plotter.to_dataframe()
    #df_csv = dataframe.to_csv("simulation_results.csv", index=False)
    #print("Dataframe saved to simulation_results.csv")


    #plotter.plot_cumulative_events(event_type=SimulatorHistory.TASK_COMPLETED)
    #plotter.plot_cumulative_events(event_type=SimulatorHistory.INSTANCE_COLD_START)
    #plotter.plot_events_over_time(layer="edge")

    plotter.plot_event_counts_by_layer()
    plotter.plot_events_over_time()
    plotter.plot_events_over_time_by_layer()
    plotter.plot_cumulative_events()

    plotter.plot_user_relevant_events()
    plotter.plot_metrics_dashboard()
    plotter.plot_latency_metrics()


    return end - start