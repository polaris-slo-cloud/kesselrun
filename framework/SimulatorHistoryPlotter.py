import numpy as np
import pandas as pd
import seaborn as sns
import os
from matplotlib import pyplot as plt
from matplotlib.gridspec import GridSpec
from pandas.plotting import parallel_coordinates

from framework.EventType import EventType
from framework.MetricsCalculator import MetricsCalculator, SimulationMetrics
from framework.SimulatorHistory import history


class SimulatorHistoryPlotter:
    def __init__(self, history, layer_order=None):
        self.history = history
        self.df = self.to_dataframe()
        self._metrics_calculator = None
        self._metrics = None
        self.layer_order = layer_order

    @property
    def metrics_calculator(self) -> MetricsCalculator:
        if self._metrics_calculator is None:
            self._metrics_calculator = MetricsCalculator(self.df, self.history.layerConfigs, self.layer_order)
        return self._metrics_calculator

    @property
    def metrics(self) -> SimulationMetrics:
        if self._metrics is None:
            self._metrics = self.metrics_calculator.calculate_all_metrics()
        return self._metrics


    def _write_csv(self, df: pd.DataFrame, filename: str, out_dir: str = "../logs"):
        os.makedirs(out_dir, exist_ok=True)
        path = os.path.join(out_dir, filename)
        df.to_csv(path, index=False)
        print(f"Wrote CSV: {path}")


    def reset(self):
        history.reset()
        self.df = None
        self._metrics_calculator = None
        self._metrics = None

    def to_dataframe(self):
        df = self.history.to_dataframe()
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

        csv_df = (
            self.df.groupby(["layer", "event_type"], dropna=False)
            .size()
            .reset_index(name="count")
        )
        self._write_csv(csv_df, "plot_event_counts_by_layer.csv")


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

        csv_df = (
            plot_df.groupby(["event_type"], dropna=False)
            .agg(count=("event_type", "size"), t_min=("time", "min"), t_max=("time", "max"))
            .reset_index()
        )
        self._write_csv(csv_df, f"plot_events_over_time{'_' + layer if layer else ''}_agg.csv")
        plt.show()

    def plot_events_over_time_by_layer(self, layers=None):
        if layers is None:
            layers = ["drone", "satellite", "groundstation", "edge", "cloud"]
            if self.layer_order:
                layers = self.layer_order

        if self.df.empty:
            raise Exception("No events to plot.")
        layer_size = len(layers)

        fig, axes = plt.subplots(layer_size, 1, figsize=(12, 6 * layer_size))

        if layer_size == 1:
            axes = [axes]

        # Build palette only from event types that actually appear
        if "event_type" not in self.df.columns:
            raise Exception("Missing column 'event_type' in history dataframe.")

        event_types = list(pd.Series(self.df["event_type"]).dropna().unique())
        palette = sns.color_palette(n_colors=max(1, len(event_types)))
        color_dict = dict(zip(event_types, palette))

        # Iterate requested layers in order, but pull data from df
        for i, layer in enumerate(layers):
            ax = axes[i]
            layer_df = self.df[self.df["layer"] == layer]

            if layer_df.empty:
                ax.text(0.5, 0.5, "no events", ha="center", va="center", transform=ax.transAxes)
                ax.set_title(f"Events over time - {layer}")
                ax.set_axis_off()
                continue

            # If event_type unusable, fallback to no-hue plot
            if layer_df["event_type"].isna().all():
                sns.histplot(data=layer_df, x="time", bins=50, ax=ax)
            else:
                # Ensure hue is consistent
                layer_df = layer_df.copy()
                layer_df["event_type"] = layer_df["event_type"].astype(str)

                task_complete_df = layer_df[
                    layer_df["event_type"].str.contains("task_completed")
                ]
                if task_complete_df.empty:
                    print("[plot] no task_completed events → skipping plot")
                    return
                sns.histplot(
                    data=task_complete_df,
                    x="time",
                    hue="event_type",
                    multiple="stack",
                    bins=50,
                    palette=color_dict,
                    ax=ax,
                    legend=True,
                )
                sns.move_legend(ax, "upper left", bbox_to_anchor=(1.05, 1.1))

            ax.set_title(f"Events over time - {layer}")
            ax.set_ylabel("Event Count")
            ax.set_xlabel("Time")

        plt.subplots_adjust(right=0.8)
        plt.tight_layout()

        csv_df = (
            self.df[self.df["layer"].isin(layers)]
            .groupby(["layer", "event_type"], dropna=False)
            .size()
            .reset_index(name="count")
        )
        self._write_csv(csv_df, "plot_events_over_time_by_layer_counts.csv")

        plt.show()

    def plot_cumulative_events(self, layer=None, event_type=None):
        if self.df.empty:
            raise Exception("No events to plot.")
        plot_df = self.df
        if layer:
            plot_df = plot_df[plot_df["layer"] == layer]
        if event_type:
            if isinstance(event_type, list):
                plot_df = plot_df[plot_df["event_type"].isin(event_type)]
            else:
                plot_df = plot_df[plot_df["event_type"] == event_type]

        agg_df = plot_df.sort_values("time")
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

        self._write_csv(agg_df[["time", "event_type", "cumulative"]].copy(),
                        f"plot_cumulative_events{'_' + layer if layer else ''}.csv")

        plt.show()

    def print_stats(self):
        metrics = self.metrics
        all_layers = self.df["layer"].unique()

        print("================================================")
        print("Simulation Metrics Summary")
        print(f"Layers in simulation: {', '.join(all_layers)}")
        print("------------------------------------------------")
        print("WORKFLOW METRICS SUMMARY")
        print(f"  Workflow total: {metrics.workflow.total_workflows}")
        print(f"  Workflow dropped: {metrics.workflow.dropped_workflows} ({metrics.workflow.drop_rate:.2%})")
        print(f"  Workflow completed: {metrics.workflow.completed_workflows} ({metrics.workflow.completion_rate:.2%})")
        print(f"  Workflow average completion time: {metrics.workflow.average_completion_time:.2f}s")
        print(
            f"  Workflow completion times: \n{'\n'.join(['    ' + line for line in str(metrics.workflow.workflow_completion_times_agg).split('\n')])}")

        print("------------------------------------------------")
        print("TASK METRICS SUMMARY")
        print(f"  Task started: {metrics.task.started_tasks} -> {metrics.task.started_tasks_per_layer}")
        print(f"  Task assigned: {metrics.task.assigned_tasks} -> {metrics.task.assigned_tasks_per_layer}")
        print(f"  Task retries: {metrics.task.task_retries} -> {metrics.task.task_retries_per_layer}")
        print(
            f"  Task failed: {metrics.task.failed_tasks} ({metrics.task.failure_rate:.2%}) -> {metrics.task.failed_tasks_per_layer}")
        print(
            f"  Task completed: {metrics.task.completed_tasks} ({metrics.task.completion_rate:.2%}) -> {metrics.task.completed_tasks_per_layer}")
        print(
            f" Task transfer time: {metrics.task.transfer_times_per_layer["sum"]["total"]:.2f}s ->  {metrics.task.transfer_times_per_layer["sum"].to_dict()}")
        print(
            f" Task data transferred: {metrics.task.transfer_data_size_per_layer["sum"]["total"]:.2f}MB ->  {metrics.task.transfer_data_size_per_layer["sum"].to_dict()}")

        print("------------------------------------------------")
        print("INSTANCE METRICS SUMMARY")
        print(f"  Instance created: {metrics.instance.cold_starts} -> {metrics.instance.cold_starts_per_layer}")
        print(
            f"  Instance destroyed: {metrics.instance.destroyed_instances} -> {metrics.instance.destroyed_instances_per_layer}")
        print(f"  Instance warm starts: {metrics.instance.warm_starts} -> {metrics.instance.warm_starts_per_layer}")
        print(f"  Instance cold start ratio: {metrics.instance.cold_start_ratio:.2%}")
        print(
            f"  Instance idle time: {metrics.instance.idle_time:.2f}s ->  \n{'\n'.join(['    ' + line for line in str(metrics.instance.idle_time_per_layer).split('\n')])}")
        print(
            f"  Instance busy time: {metrics.instance.busy_time:.2f}s ->  \n{'\n'.join(['    ' + line for line in str(metrics.instance.busy_time_per_layer).split('\n')])}")

        print("------------------------------------------------")
        print("Cost for each Layer:")
        for layer, costs in metrics.layer_costs.items():
            print(f"  Layer '{layer}':")
            print(f"    Total time: {costs.total_time:.2f}s")
            print(f"    Instance based cost: ${costs.instance_based_cost:.2f}")
            print(f"    Job based cost: ${costs.job_based_cost:.2f}")
            print(f"    Request based cost: ${costs.request_based_cost:.2f}")
        print("------------------------------------------------")
        print("Cost totals across all layers:")
        print(f"  Total instance based cost: ${metrics.total_instance_based_cost:.2f}")
        print(f"  Total job based cost: ${metrics.total_job_based_cost:.2f}")
        print(f"  Total request based cost: ${metrics.total_request_based_cost:.2f}")


    def plot_bayesian_optimization(self, optimization_history = None, sim_run_data = None):

        fig = plt.figure(figsize=(15, 15))
        gs = fig.add_gridspec(4, 1, height_ratios=[1, 1, 1.2, 1], hspace=0.4)
        ax1 = fig.add_subplot(gs[0, 0])
        ax2 = fig.add_subplot(gs[1, 0])
        ax3 = fig.add_subplot(gs[2, 0], polar=True)
        ax4 = fig.add_subplot(gs[3, 0])

        if optimization_history is not None:
            iterations = list(range(len(optimization_history)))
            objective_values = [result["target"] for result in optimization_history]

            ax1.plot(iterations, objective_values, alpha=0.7)
            ax1.plot(iterations, [max(objective_values[:i + 1]) for i in range(len(objective_values))], linewidth=3,
                     label="Best So Far")
            ax1.set_title("Bayesian Optimization")
            ax1.set_xlabel("Iteration")
            ax1.set_ylabel("Score")
            ax1.legend()
            ax1.grid(True, alpha=0.3)


        df = pd.DataFrame(sim_run_data)
        best_run_index = len(sim_run_data) - 1

        cols = ["cost", "dropped_workflows_ratio", "workflow_completion_time"]
        df["score"] = df["score"].astype(str)
        parallel_coordinates(df, class_column="score", cols=cols, ax=ax2)
        ax2.get_legend().remove()
        best_row = df.loc[best_run_index]
        ax2.plot(
            cols,
            best_row[cols],
            color="black",
            linewidth=5,
            marker="o",
            markersize=8,
            label=f"Best Run (id={best_row["score"]})"
        )

        exclude = {"id", "score", "baseline", "placement_str"}
        metrics = [k for k in sim_run_data[-1].keys() if k not in exclude]

        # keep only numeric metrics
        def is_num(v):
            return isinstance(v, (int, float, np.number)) and np.isfinite(v)

        metrics = [k for k in metrics if is_num(sim_run_data[-1].get(k, np.nan))]

        values = [[float(d.get(m, 0.0)) for m in metrics] for d in sim_run_data]

        angles = np.linspace(0, 2 * np.pi, len(metrics), endpoint=False)
        angles = np.concatenate([angles, [angles[0]]])  # close loop

        for i, run in enumerate(values):
            run = np.concatenate((run, [run[0]]))  # close loop
            ax3.plot(angles, run, color="grey", alpha=0.3)

        best_run = np.concatenate((values[best_run_index], [values[best_run_index][0]]))
        ax3.plot(angles, best_run, color="gold", label=f"Best run")
        ax3.fill(angles, best_run, color="gold", alpha=0.3)

        ax3.set_xticks(angles[:-1])
        ax3.set_xticklabels(metrics)
        plt.title("Metrics per run")


        ax4.boxplot([df[col] for col in cols])
        best_row = df.loc[best_run_index]
        ax4.set_xticklabels(cols)
        ax4.plot(
            range(1, len(cols) + 1),
            best_row[cols],
            color="red",
            linewidth=0,
            marker="o",
            markersize=8,
            label=f"Best Run (id={best_row["score"]})"
        )

        if optimization_history is not None:
            hist_df = pd.DataFrame({
                "iteration": list(range(len(optimization_history))),
                "target": [r["target"] for r in optimization_history],
            })
            self._write_csv(hist_df, "plot_bayesian_optimization_history.csv")

        if sim_run_data is not None:
            self._write_csv(pd.DataFrame(sim_run_data), "plot_bayesian_optimization_sim_run_data.csv")
        plt.show()


    def plot_pareto_plots(self, sim_run_data):
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 10))

        costs = [item["cost"] for item in sim_run_data]
        workflow_completion_time = [item["workflow_completion_time"] for item in sim_run_data]
        dropped_workflows_ratio = [item["dropped_workflows_ratio"] for item in sim_run_data]
        scores = [item["score"] for item in sim_run_data]

        df = pd.DataFrame({"cost": costs, "workflow_completion_time": workflow_completion_time, "score": scores})
        df_sorted = df.sort_values("cost")
        pareto_mask = df_sorted["workflow_completion_time"].cummin() == df_sorted["workflow_completion_time"]
        pareto_front = df_sorted[pareto_mask]

        scatter1 = ax1.scatter(costs, workflow_completion_time, c=scores, cmap="viridis", alpha=0.7, s=50)
        ax1.plot(pareto_front["cost"], pareto_front["workflow_completion_time"], color="red", linewidth=2, marker="o", label="Pareto Front")
        ax1.set_title("Pareto Front: Cost vs Latency")
        ax1.set_xlabel("Cost ($)")
        ax1.set_ylabel("Latency (s)")
        ax1.legend()
        plt.colorbar(scatter1, ax=ax1, label="Score")

        ax2 = plt.subplot(2,1,2, projection="3d")
        scatter3 = ax2.scatter(costs, workflow_completion_time, dropped_workflows_ratio, c=scores, cmap="viridis", alpha=0.7)
        ax2.set_xlabel("Cost ($)")
        ax2.set_ylabel("Latency (s)")
        ax2.set_zlabel("Drop Rate")
        plt.colorbar(scatter1, ax=ax2, label="Score")


        plt.tight_layout()

        csv_df = pd.DataFrame({
            "cost": costs,
            "workflow_completion_time": workflow_completion_time,
            "dropped_workflows_ratio": dropped_workflows_ratio,
            "score": scores,
        })
        self._write_csv(csv_df, "plot_pareto_plots_points.csv")
        self._write_csv(pareto_front.reset_index(drop=True), "plot_pareto_plots_front.csv")

        plt.show()

    def plot_user_relevant_events(self, user_relevant_events=None):
        if user_relevant_events is None:
            user_relevant_events = [EventType.WORKFLOW_BEGIN, EventType.WORKFLOW_COMPLETED,
                                    EventType.WORKFLOW_DROPPED_TASK_HAS_MAX_RETRIES, EventType.TASK_STARTED,
                                    EventType.TASK_COMPLETED, EventType.TASK_FAILED]

        df_filtered = self.df[self.df["event_type"].isin(user_relevant_events)]

        layers = self.history.layer_order
        fig, axes = plt.subplots(len(layers), 1, figsize=(15, 3 * len(layers)))


        palette = sns.color_palette(n_colors=len(user_relevant_events))
        color_dict = dict(zip(user_relevant_events, palette))

        for i, layer in enumerate(layers):
            layer_data = df_filtered[df_filtered["layer"] == layer]

            for j, event_type in enumerate(user_relevant_events):
                event_data = layer_data[layer_data["event_type"] == event_type]
                if not event_data.empty:
                    sns.scatterplot(data=event_data, x="time", y="event_type", hue="event_type", palette=color_dict,
                                    ax=axes[i], s=60, alpha=0.7, legend=False)
            axes[i].set_title(f"{layer}")
            axes[i].grid(True, alpha=0.3)
            #axes[i].legend(bbox_to_anchor=(1.05, 1), loc="upper left)

        plt.tight_layout()

        csv_df = df_filtered.copy()
        self._write_csv(csv_df, "plot_user_relevant_events.csv")

        plt.show()

    def plot_metrics_dashboard(self):
        metrics = self.metrics
        layers = self.history.layer_order

        def to_long_df(data_dict, id_col="Layer"):
            return pd.DataFrame(data_dict).melt(id_vars=id_col, var_name="Type", value_name="Value")

        def barplot(ax, df, x, y, hue="Layer", title="", rotation=45, orient="v"):
            sns.barplot(data=df, x=x, y=y, hue=hue, ax=ax, orient=orient)
            ax.set_title(title)
            if rotation:
                ax.tick_params(axis="x", rotation=rotation)

        def pie(ax, values, labels, title):
            ax.pie(values, labels=labels, autopct="%1.1f%%")
            ax.set_title(title)

        def safe_drop_total(df_or_series):
            return df_or_series.drop("total", errors="ignore").fillna(0)

        layer_metrics = pd.DataFrame(
            {"Layer": layers,
             "Started": [metrics.task.started_tasks_per_layer.get(l, 0) for l in layers],
             "Assigned": [metrics.task.assigned_tasks_per_layer.get(l, 0) for l in layers],
             "Completed": [metrics.task.completed_tasks_per_layer.get(l, 0) for l in layers],
             "Failed": [metrics.task.failed_tasks_per_layer.get(l, 0) for l in layers],
             "Retries": [metrics.task.task_retries_per_layer.get(l, 0) for l in layers],
             "Cold Starts": [metrics.instance.cold_starts_per_layer.get(l, 0) for l in layers],
             "Warm Starts": [metrics.instance.warm_starts_per_layer.get(l, 0) for l in layers],
             "Destroyed": [metrics.instance.destroyed_instances_per_layer.get(l, 0) for l in layers],
             "Cold Time": safe_drop_total(metrics.instance.cold_start_time_per_layer)["sum"].values,
             "Busy Time": safe_drop_total(metrics.instance.busy_time_per_layer)["sum"].values,
             "Idle Time": safe_drop_total(metrics.instance.idle_time_per_layer)["sum"].values,
             "Transfer Time": safe_drop_total(metrics.task.transfer_times_per_layer)["sum"].values,
             "Transfer Size": safe_drop_total(metrics.task.transfer_data_size_per_layer)["sum"].values,
             "Workflow Min": safe_drop_total(metrics.workflow.workflow_completion_times_agg)["min"].values,
             "Workflow Mean": safe_drop_total(metrics.workflow.workflow_completion_times_agg)["mean"].values,
             "Workflow Max": safe_drop_total(metrics.workflow.workflow_completion_times_agg)["max"].values, })

        idle = safe_drop_total(metrics.instance.idle_time_per_layer)[["min", "mean", "max"]].add_prefix("Idle ")
        busy = safe_drop_total(metrics.instance.busy_time_per_layer)[["min", "mean", "max"]].add_prefix("Busy ")
        cold = safe_drop_total(metrics.instance.cold_start_time_per_layer)[["min", "mean", "max"]].add_prefix(
            "Cold Start ")
        df_time = pd.concat([idle, busy, cold], axis=1)
        df_time["Layer"] = df_time.index
        instance_time_usage_agg_df = df_time.melt(id_vars="Layer", var_name="Type_Stat", value_name="Time")
        instance_time_usage_agg_df[["Type", "Stat"]] = instance_time_usage_agg_df["Type_Stat"].str.rsplit(
            " ", n=1, expand=True
        )

        total_costs_df = pd.DataFrame({
            "Cost Type": ["Instance Cost", "Job Cost", "Request Cost"],
            "Value": [metrics.total_instance_based_cost, metrics.total_job_based_cost, metrics.total_request_based_cost]
        })

        # -----------------------------
        # BUGFIX: make cost_df lengths consistent with `layers`
        # metrics.layer_costs may:
        # - not include all layers
        # - be in a different order than `layers`
        # So we build rows per layer and fill missing with 0.
        # -----------------------------
        job_costs = []
        request_costs = []
        instance_costs = []
        for l in layers:
            c = metrics.layer_costs.get(l, None) if hasattr(metrics, "layer_costs") and metrics.layer_costs else None
            if c is None:
                job_costs.append(0.0)
                request_costs.append(0.0)
                instance_costs.append(0.0)
            else:
                job_costs.append(float(getattr(c, "job_based_cost", 0.0) or 0.0))
                request_costs.append(float(getattr(c, "request_based_cost", 0.0) or 0.0))
                instance_costs.append(float(getattr(c, "instance_based_cost", 0.0) or 0.0))

        cost_df = pd.DataFrame({
            "Layer": layers * 3,
            "Cost ($)": job_costs + request_costs + instance_costs,
            "Type": ["Job"] * len(layers) + ["Request"] * len(layers) + ["Instance"] * len(layers)
        })

        total_cost = sum(
            [metrics.total_instance_based_cost, metrics.total_job_based_cost, metrics.total_request_based_cost])
        efficiency_df = pd.DataFrame({
            "Metric": ["Cost/Workflow", "Cost/Task", "Total Cost"],
            "Value": [
                total_cost / max(1, metrics.workflow.completed_workflows),
                total_cost / max(1, metrics.task.completed_tasks),
                total_cost
            ]
        })

        performance_df = pd.DataFrame({
            "Performance": ["Workflow\nCompletion", "Task\nSuccess", "Instance\nEfficiency", "Cold Start\nRatio"],
            "Ratio": [
                metrics.workflow.completion_rate * 100,
                metrics.task.completion_rate * 100,
                (metrics.instance.busy_time / max(1e-12, (
                            metrics.instance.busy_time + metrics.instance.idle_time + metrics.instance.cold_start_time))) * 100,
                metrics.instance.cold_start_ratio * 100
            ]
        })

        success_df = pd.DataFrame({
            "Layer": self.history.layer_order,
            "Success Rate": [
                metrics.task.completed_tasks_per_layer.get(layer, 0) / max(1, metrics.task.started_tasks_per_layer.get(
                    layer, 0))
                for layer in self.history.layer_order
            ]
        })

        fig, axes = plt.subplots(4, 4, figsize=(20, 20))
        axes = axes.flatten()
        fig.tight_layout(pad=1.0)
        plt.suptitle("Metrics Dashboard", fontsize=16)

        # ---- Workflow Metrics ----
        pie(
            axes[0],
            [metrics.workflow.completed_workflows, metrics.workflow.dropped_workflows],
            ["Completed", "Dropped"],
            f"Workflow Completion Rate\n(Total: {metrics.workflow.total_workflows})"
        )

        workflow_long = layer_metrics[["Layer", "Workflow Min", "Workflow Mean", "Workflow Max"]]
        barplot(
            axes[1],
            to_long_df(workflow_long, id_col="Layer"),
            x="Layer", y="Value", hue="Type",
            title="Workflow Completion Time per Layer"
        )

        # ---- Data Transfer Metrics ----
        x = range(len(layers))
        width = 0.4
        axes[2].bar([i - width / 2 for i in x], layer_metrics["Transfer Time"], width=width, color="blue", alpha=0.7)
        ax2 = axes[2].twinx()
        ax2.bar([i + width / 2 for i in x], layer_metrics["Transfer Size"], width=width, color="red", alpha=0.7)
        axes[2].set_xticks(x)
        axes[2].set_xticklabels(layers, rotation=45)
        axes[2].set_ylabel("Time (s)", color="blue")
        ax2.set_ylabel("Size (MB)", color="red")
        axes[2].set_title("Data Transfer Metrics")

        # ---- Task Metrics ----
        other_tasks = max(0, metrics.task.started_tasks - metrics.task.completed_tasks - metrics.task.failed_tasks)
        pie(
            axes[3],
            [metrics.task.completed_tasks, metrics.task.failed_tasks, other_tasks],
            ["Completed", "Failed", "Other"],
            f"Task Status\n(Started: {metrics.task.started_tasks})"
        )

        task_long = to_long_df(layer_metrics[["Layer", "Started", "Assigned", "Completed", "Failed", "Retries"]])
        barplot(axes[4], task_long, x="Layer", y="Value", hue="Type", title="Task Metrics per Layer")

        # ---- Instance Metrics ----
        pie(axes[5], [metrics.instance.cold_starts, metrics.instance.warm_starts], ["Cold Starts", "Warm Starts"],
            "Instance Start Types")

        instance_count_long = to_long_df(layer_metrics[["Layer", "Cold Starts", "Warm Starts", "Destroyed"]])
        barplot(axes[6], instance_count_long, x="Layer", y="Value", hue="Type", title="Instance Starts per Layer")

        barplot(
            axes[7],
            instance_time_usage_agg_df,
            x="Layer", y="Time", hue="Type_Stat",
            title="Instance Time Usage Aggregates Metrics per Layer"
        )

        instance_time_sum_long = to_long_df(layer_metrics[["Layer", "Cold Time", "Busy Time", "Idle Time"]])
        barplot(axes[8], instance_time_sum_long, x="Layer", y="Value", hue="Type",
                title="Instance Time Usage Metrics per Layer")

        # ---- Cost Metrics ----
        # Keep it similar, but align total_time to `layers` too (avoids future mismatches)
        total_time = []
        for l in layers:
            c = metrics.layer_costs.get(l, None) if hasattr(metrics, "layer_costs") and metrics.layer_costs else None
            total_time.append(float(getattr(c, "total_time", 0.0) or 0.0) if c is not None else 0.0)

        barplot(
            axes[9],
            pd.DataFrame({"Layer": layers, "Total Time": total_time}),
            x="Layer", y="Total Time",
            title="Total Time per Layer"
        )

        barplot(axes[10], total_costs_df, x="Cost Type", y="Value", hue="Cost Type", title="Total Costs ($)",
                rotation=0)
        barplot(axes[11], cost_df, x="Layer", y="Cost ($)", hue="Type", title="Costs by Layer")

        barplot(axes[12], efficiency_df, x="Value", y="Metric", title="Cost Efficiency Metrics", hue="Metric",
                orient="h")
        for container in axes[12].containers:
            axes[12].bar_label(container, fmt="%.2f")

        barplot(axes[13], performance_df, y="Performance", x="Ratio", title="Performance Metrics", hue="Performance",
                orient="h")
        axes[13].set_xlim(0, 100)
        for container in axes[13].containers:
            axes[13].bar_label(container, fmt="%.1f%%")

        barplot(axes[14], success_df, x="Layer", y="Success Rate", title="Task Success Rate by Layer")

        axes[15].axis("off")

        plt.tight_layout()

        self._write_csv(layer_metrics.reset_index(drop=True), "metrics_dashboard_layer_metrics.csv")
        self._write_csv(cost_df.reset_index(drop=True), "metrics_dashboard_costs_by_layer.csv")
        self._write_csv(total_costs_df.reset_index(drop=True), "metrics_dashboard_total_costs.csv")
        self._write_csv(efficiency_df.reset_index(drop=True), "metrics_dashboard_efficiency.csv")
        self._write_csv(performance_df.reset_index(drop=True), "metrics_dashboard_performance.csv")
        self._write_csv(success_df.reset_index(drop=True), "metrics_dashboard_success_rate.csv")
        self._write_csv(instance_time_usage_agg_df.reset_index(drop=True), "metrics_dashboard_instance_time_usage.csv")
        plt.show()

    def plot_latency_metrics(self):
        metrics = self.metrics
        layers = self.history.layer_order
        n_layers = len(layers)

        workflow_completed = self.df[self.df["event_type"] == EventType.WORKFLOW_COMPLETED]
        workflow_completed_duration = workflow_completed["duration"].dropna()
        task_latencies = self.df[self.df["event_type"] == EventType.TASK_COMPLETED].copy()
        task_latencies["duration"] = task_latencies["duration"].round(5)
        task_retries = self.df[self.df["event_type"] == EventType.TASK_NO_INSTANCE_FOUND_DO_RETRY]
        dropped_workflows = self.df[self.df["event_type"] == EventType.WORKFLOW_DROPPED_TASK_HAS_MAX_RETRIES]
        plot_df = pd.concat([workflow_completed, dropped_workflows])

        plt.figure(figsize=(7, 5))
        sns.histplot(workflow_completed_duration, kde=True)
        plt.axvline(workflow_completed_duration.mean(), color="red", linestyle="--",
                        label=f"Mean: {workflow_completed_duration.mean():.2f}s")
        plt.title("Workflow Completion Time")
        plt.xlabel("Completion Time (s)")
        plt.legend()
        plt.tight_layout()
        plt.show()

        layer_data = [task_latencies[task_latencies["layer"] == layer]["duration"].dropna().values for layer in layers]

        plt.figure(figsize=(7, 5))
        plt.boxplot(layer_data, labels=layers)
        plt.xlabel("Layer")
        plt.ylabel("Task Duration (s)")
        plt.title("Task Completion Time by Layer")
        plt.xticks(rotation=45)

        for i, layer in enumerate(layers):
            dropped_count = len(dropped_workflows[dropped_workflows["layer"] == layer])
            plt.text(i + 1, plt.ylim()[1] * 0.99, f"{dropped_count} dropped",
                             ha="center", va="top", fontsize=10, fontweight="bold")
        plt.tight_layout()
        plt.show()

        plt.figure(figsize=(7, 5))
        sns.lineplot(data=workflow_completed, x="time", y="duration", hue="event_type", markers=True)
        plt.title("Workflow Completion Time Over Time")
        plt.xlabel("Time")
        plt.ylabel("Duration (s)")
        plt.tight_layout()
        plt.show()

        plt.figure(figsize=(7, 5))
        sns.lineplot(data=task_latencies, x="time", y="duration", hue="task_id")
        plt.title("Task Latencies Over Time")
        plt.xlabel("Time")
        plt.ylabel("Duration (s)")
        plt.tight_layout()

        self._write_csv(workflow_completed.copy(), "latency_metrics_workflow_completed.csv")
        self._write_csv(dropped_workflows.copy(), "latency_metrics_dropped_workflows.csv")
        self._write_csv(task_latencies.copy(), "latency_metrics_task_latencies.csv")
        self._write_csv(task_retries.copy(), "latency_metrics_task_retries.csv")
        plt.show()

