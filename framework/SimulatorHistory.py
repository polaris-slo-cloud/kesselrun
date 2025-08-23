import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from framework.LayerConfig import LayerConfig


# class LogEntry(NamedTuple):
#     time: float
#     layer: str
#     event_type: str
#     workflow_id: str | None = None
#     task_id: str | None = None
#     instance_id: str | None = None
#     duration: float | None = None
#     value: float | None = None

class SimulatorHistory:
    WORKFLOW_START_TRANSFER_DATA = "workflow_start_transfer_data"  # duration = transfer time, value = mb transferred
    WORKFLOW_COMPLETED = "workflow_completed"
    TASK_STARTED = "task_started"
    TASK_COMPLETED = "task_completed"
    TASK_FAILED = "task_failed"  # value = retry_count of task
    TASK_ASSIGNED = "task_assigned"

    WORKFLOW_BEGIN = "workflow_begin"
    TASK_NO_INSTANCE_FOUND_DO_RETRY = "task_no_instance_found_do_retry"  # value = retry_count of task
    INSTANCE_WORKING = "instance_working"
    WORKFLOW_DROPPED_TASK_HAS_MAX_RETRIES = "workflow_dropped_task_has_max_retries"  # value = retry_count of all tasks in workflow

    INSTANCE_COLD_START = "instance_cold_start"
    INSTANCE_COLD_START_FINISHED = "instance_cold_start_finished"  # duration = cold start time
    INSTANCE_WARM_START = "instance_warm_start"

    INSTANCE_CREATED = "instance_created"
    INSTANCE_DESTROYED = "instance_destroyed"

    INSTANCES_COUNT = "instances_count"
    INSTANCES_IDLE_DURATION = "instances_idle_duration"
    INSTANCES_BUSY_DURATION = "instances_busy_duration"

    def __init__(self):
        self.events = []
        self.layerConfigs = {}

    def reset(self):
        self.events = []
        self.layerConfigs = {}

    def add_layer_config(self, layer_name: str, config: LayerConfig):
        self.layerConfigs[layer_name] = config

    def log(self, time, layer, event_type, workflow_id=None, task_id=None, instance_id=None, duration=None, value=None):
        self.events.append(
            {"time": time, "layer": layer, "event_type": event_type, "workflow_id": workflow_id, "task_id": task_id,
             "instance_id": instance_id, "duration": duration,
             "metric_value": value})  # self.events.append(LogEntry(time, layer, event_type, workflow_id, task_id, instance_id, duration, value))

    def to_dataframe(self):
        return pd.DataFrame(self.events)


history = SimulatorHistory()


class SimulatorHistoryPlotter:
    def __init__(self, history):
        self.history = history
        self.df = self.to_dataframe()

        self.metrics_calculated = {}

    def reset(self):
        history.reset()
        self.df = {}
        self.metrics_calculated = {}

    def to_dataframe(self):
        df = pd.DataFrame(self.history.events)
        return df

    def plot_event_counts_by_layer(self):
        if self.df.empty:
            raise Exception("No events to plot.")
        plt.figure(figsize=(12, 6))
        ax = sns.countplot(data=self.df, x="layer", hue="event_type", legend=True)
        plt.title("Event counts per layer")
        plt.ylabel("Count")
        plt.xlabel("Layer")
        sns.move_legend(ax, "upper left", bbox_to_anchor=(1.05, 1.1))
        plt.subplots_adjust(right=0.8)
        plt.tight_layout()

        plt.show()

    def plot_events_over_time(self, layer=None):
        if self.df.empty:
            raise Exception("No events to plot.")
        plot_df = self.df
        if layer:
            plot_df = plot_df[plot_df["layer"] == layer]

        plt.figure(figsize=(12, 6))
        ax = sns.histplot(data=plot_df, x="time", hue="event_type", multiple="stack", bins=50, legend=True)
        title = f"Events over time{' for layer ' + layer if layer else ''}"
        plt.title(title)
        plt.xlabel("Time")
        plt.ylabel("Event count")
        sns.move_legend(ax, "upper left", bbox_to_anchor=(1.05, 1.1))
        plt.subplots_adjust(right=0.8)

        plt.show()

    def plot_events_over_time_by_layer(self):
        if self.df.empty:
            raise Exception("No events to plot.")
        layers = self.df['layer'].unique()
        layer_size = len(layers)

        fig, axes = plt.subplots(layer_size, 1, figsize=(12, 6 * layer_size))

        if layer_size == 1:
            axes = [axes]

        event_types = self.df['event_type'].unique()
        palette = sns.color_palette(n_colors=len(event_types))
        color_dict = dict(zip(event_types, palette))

        layer_groups = self.df.groupby('layer')
        for ax, (layer, layer_df) in zip(axes, layer_groups):
            ax = sns.histplot(data=layer_df, x="time", hue="event_type", multiple="stack", bins=50, palette=color_dict,
                              ax=ax, legend=True)
            ax.set_title(f"Events over time - {layer}")
            ax.set_ylabel("Event Count")
            ax.set_xlabel("Time")
            sns.move_legend(ax, "upper left", bbox_to_anchor=(1.05, 1.1))
        plt.subplots_adjust(right=0.8)
        plt.tight_layout()
        plt.show()

    def plot_cumulative_events(self, layer=None, event_type=None):
        if self.df.empty:
            raise Exception("No events to plot.")
        plot_df = self.df
        if layer:
            plot_df = plot_df[plot_df["layer"] == layer]
        if event_type:
            plot_df = plot_df[plot_df["event_type"] == event_type]

        agg_df = self.df.sort_values("time")
        agg_df["cumulative"] = agg_df.groupby("event_type").cumcount()

        plt.figure(figsize=(12, 6))
        sns.lineplot(data=agg_df, x="time", y="cumulative", hue="event_type")
        title = f"Cumulative events over time"
        if layer:
            title += f" for layer {layer}"
        if event_type:
            title += f" of type {event_type}"
        plt.title(title)
        plt.xlabel("Time")
        plt.ylabel("Cumulative count")
        # sns.move_legend(ax, "upper left", bbox_to_anchor=(1.05, 1.1))
        # plt.subplots_adjust(right=0.8)
        plt.tight_layout()
        plt.show()

    def plot_instance_cold_start_by_layer(self):
        plot_df = self.df[self.df["event_type"] == SimulatorHistory.INSTANCE_COLD_START_FINISHED]
        agg_df = plot_df.groupby("layer")["duration"].sum().reset_index()

        sns.barplot(data=agg_df, x="layer", y="duration", )
        plt.ylabel("Total Cold Start Time")
        plt.title("Total Cold Start Time per Layer")
        plt.show()

    def calc_metrics(self):
        for attr_name in dir(SimulatorHistory):
            if attr_name.isupper():
                event_name = getattr(SimulatorHistory, attr_name)
                self.metrics_calculated[event_name] = 0

        event_counts = self.df['event_type'].value_counts()
        event_counts_by_layer = self.df.groupby(['layer', 'event_type']).size().unstack(fill_value=0)
        # event_durations_by_layer = (
        #     self.df.groupby(["layer", "event_type"])["duration"].agg(["sum", "mean", "min", "max"]))
        event_durations_by_layer = self.df.dropna(subset=["duration"]).groupby(["layer", "event_type"])["duration"].agg(
            ["sum", "mean", "min", "max", "count"]).unstack(fill_value=0)

        self.metrics_calculated = self.metrics_calculated | event_counts.to_dict()

        # self.print_event_stats(event_durations_by_layer, "workflow_completed")
        self.metrics_calculated["workflow_retries_count_per_layer"] = event_durations_by_layer["count"].get(
            SimulatorHistory.WORKFLOW_DROPPED_TASK_HAS_MAX_RETRIES,
            pd.Series(0, index=event_durations_by_layer.index)).to_dict()
        self.metrics_calculated["workflow_dropped_task_has_max_retries"] = event_durations_by_layer["count"].get(
            SimulatorHistory.WORKFLOW_DROPPED_TASK_HAS_MAX_RETRIES, pd.Series(0, index=event_durations_by_layer.index)).sum()
        self.metrics_calculated["average_workflow_completion_time"] = event_durations_by_layer["mean"].get(
            SimulatorHistory.WORKFLOW_COMPLETED, pd.Series(0, index=event_durations_by_layer.index)).mean()
        total_starts = self.metrics_calculated["instance_cold_start"] + self.metrics_calculated["instance_warm_start"]
        self.metrics_calculated["cold_start_ratio"] = (
                self.metrics_calculated["instance_cold_start"] / total_starts) if total_starts > 0 else 0
        self.metrics_calculated["workflow_drop_rate"] = (
                self.metrics_calculated[SimulatorHistory.WORKFLOW_DROPPED_TASK_HAS_MAX_RETRIES] / self.metrics_calculated[SimulatorHistory.WORKFLOW_BEGIN]) if self.metrics_calculated[SimulatorHistory.WORKFLOW_BEGIN] > 0 else 0

        busy = event_durations_by_layer["sum"][SimulatorHistory.INSTANCES_BUSY_DURATION]
        idle = event_durations_by_layer["sum"][SimulatorHistory.INSTANCES_IDLE_DURATION]
        cold = event_durations_by_layer["sum"][SimulatorHistory.INSTANCE_COLD_START_FINISHED]
        completed = event_durations_by_layer["count"][SimulatorHistory.WORKFLOW_COMPLETED]
        total_time = busy + idle + cold
        self.metrics_calculated["instances_idle_duration"] = busy
        self.metrics_calculated["INSTANCES_IDLE_DURATION"] = idle
        self.metrics_calculated["instance_cold_start_finished"] = cold
        self.metrics_calculated["total_time"] = total_time

        self.metrics_calculated["instance_based_cost"] = {}
        self.metrics_calculated["request_based_cost"] = {}
        self.metrics_calculated["job_based_cost"] = {}
        all_layers = self.df['layer'].unique()
        for layer in all_layers:
            self.metrics_calculated["instance_based_cost"][layer] = history.layerConfigs[layer].instance_based_cost(
                total_time[layer])
            self.metrics_calculated["request_based_cost"][layer] = history.layerConfigs[layer].request_based_cost(
                completed[layer], event_counts_by_layer[SimulatorHistory.WORKFLOW_BEGIN][layer])
            self.metrics_calculated["job_based_cost"][layer] = history.layerConfigs[layer].instance_based_cost(
                busy[layer])

    def print_stats(self):
        all_layers = self.df['layer'].unique()

        df = history.to_dataframe()

        # Total requests processed
        workflow_begin = self.metrics_calculated["workflow_begin"]
        workflow_dropped_task_has_max_retries = self.metrics_calculated["workflow_dropped_task_has_max_retries"]
        print(f"Total workflows: {workflow_begin}")
        print(
            f"Dropped workflows: {workflow_dropped_task_has_max_retries} ({workflow_dropped_task_has_max_retries / workflow_begin:.2%})" if workflow_begin else "Dropped requests: 0")
        workflows_completed = self.metrics_calculated["workflow_completed"]
        print(
            f"Workflows completed: {workflows_completed} ({workflows_completed / workflow_begin:.2%})" if workflow_begin else "Workflows completed: 0")
        print(f"Task Retries per layer {self.metrics_calculated["workflow_retries_count_per_layer"]}")

        task_started = self.metrics_calculated["task_started"]
        task_failed = self.metrics_calculated["task_failed"]
        task_completed = self.metrics_calculated["task_completed"]
        print(f"Started tasks: {task_started}")
        print(
            f"Dropped tasks: {task_failed} ({task_failed / task_started if task_started else 0:.2%})" if task_started else "Dropped tasks: 0")
        print(
            f"Completed tasks: {task_completed} ({task_completed / task_started:.2%})" if task_started else "Completed tasks: 0")

        # Cold starts and warm-ups
        instance_cold_start = self.metrics_calculated["instance_cold_start"]
        warm_ups = df[df['event_type'] == SimulatorHistory.INSTANCES_BUSY_DURATION].shape[0] - \
                   df[df['event_type'] == SimulatorHistory.INSTANCE_COLD_START].shape[0]
        print(f"Cold starts: {instance_cold_start}")
        print(f"Warm starts: {warm_ups}")

        print(
            f"Created instances: {df[df['event_type'] == SimulatorHistory.INSTANCE_CREATED].groupby('layer').size().reindex(all_layers, fill_value=0).to_dict()}")
        print(
            f"Destroyed instances: {df[df['event_type'] == SimulatorHistory.INSTANCE_DESTROYED].groupby('layer').size().reindex(all_layers, fill_value=0).to_dict()}")

        # COUNT STATS
        for event, title in [(SimulatorHistory.TASK_ASSIGNED, "Tasks assigned"),
                             (SimulatorHistory.TASK_FAILED, "Tasks failed"),
                             (SimulatorHistory.TASK_COMPLETED, "Tasks completed"),
                             (SimulatorHistory.INSTANCE_COLD_START, "Cold Starts"),
                             (SimulatorHistory.INSTANCE_WARM_START, "Warm Starts")]:
            print(f"\n{'-' * 0}{title.upper()} counts per layer {'-' * 20}")
            stats = df[df['event_type'] == event].groupby('layer').size().reindex(all_layers, fill_value=0)
            stats.loc['total'] = stats.sum()
            print(stats.to_string())

        # DURATION STATS
        for event, title in [(SimulatorHistory.INSTANCES_IDLE_DURATION, "Idle"),
                             (SimulatorHistory.INSTANCES_BUSY_DURATION, "Busy"),
                             (SimulatorHistory.INSTANCE_COLD_START_FINISHED, "Cold Start")]:
            print(f"\n{'-' * 0}{title.upper()} times per layer {'-' * 20}")
            stats = df[df['event_type'] == event].groupby('layer')['duration'].agg(
                ['mean', 'min', 'max', 'sum']).reindex(all_layers, fill_value=0)
            stats.loc['total'] = df[df['event_type'] == event]['duration'].agg(['mean', 'min', 'max', 'sum'])
            print(stats)

        print("------------------------------------------------")
        print("Workflow Completion Time:")
        stats = df[df['event_type'] == SimulatorHistory.WORKFLOW_COMPLETED].groupby('layer')['duration'].agg(
            ['mean', 'min', 'max', 'sum'])
        print(stats)
        print("------------------------------------------------")
        print("Cost for each Layer:")

        for layer in all_layers:
            print(f"total time for layer '{layer}': {self.metrics_calculated["total_time"][layer]:.22f}s")
            print(f"Instance based price for '{layer}': ${self.metrics_calculated["instance_based_cost"][layer]:.22f}")
            print(
                f"Job based price for '{layer}': ${self.metrics_calculated["job_based_cost"][layer]}")  # TODO min runtime 1 minute
            print(f"Request based price for '{layer}': ${self.metrics_calculated["request_based_cost"][layer]}")
        print("------------------------------------------------")
