from dataclasses import dataclass
from typing import Dict

import pandas as pd

from framework.EventType import EventType
from framework.LayerConfig import LayerConfig


@dataclass
class WorkflowMetrics:
    total_workflows: int
    completed_workflows: int
    dropped_workflows: int
    completion_rate: float
    drop_rate: float
    average_completion_time: float
    workflow_completion_times_agg: Dict[str, Dict[str, float]]


@dataclass
class TaskMetrics:
    started_tasks: int
    started_tasks_per_layer: Dict[str, int]
    assigned_tasks: int
    assigned_tasks_per_layer: Dict[str, int]
    completed_tasks: int
    completed_tasks_per_layer: Dict[str, int]
    failed_tasks: int
    failed_tasks_per_layer: Dict[str, int]
    task_retries: int
    task_retries_per_layer: Dict[str, int]
    completion_rate: float
    failure_rate: float
    transfer_times_per_layer: Dict[str, Dict[str, float]]
    transfer_data_size_per_layer: Dict[str, Dict[str, float]]


@dataclass
class InstanceMetrics:
    cold_starts: int
    cold_starts_per_layer: Dict[str, int]
    warm_starts: int
    warm_starts_per_layer: Dict[str, int]
    cold_start_ratio: float
    destroyed_instances: int
    destroyed_instances_per_layer: Dict[str, int]
    idle_time: float
    idle_time_per_layer: Dict[str, Dict[str, float]]
    busy_time: float
    busy_time_per_layer: Dict[str, Dict[str, float]]
    cold_start_time: float
    cold_start_time_per_layer: Dict[str, Dict[str, float]]


@dataclass
class LayerCostMetrics:
    instance_based_cost: float
    request_based_cost: float
    job_based_cost: float
    total_time: float


@dataclass
class SimulationMetrics:
    workflow: WorkflowMetrics
    task: TaskMetrics
    instance: InstanceMetrics
    layer_costs: Dict[str, LayerCostMetrics]
    total_instance_based_cost: float
    total_job_based_cost: float
    total_request_based_cost: float


class MetricsCalculator:
    """ Calculates various metrics from the SimulatorHistory simulation log. Use by calling calculate_all_metrics() to access all calculations at once"""
    def __init__(self, df: pd.DataFrame, layer_configs: Dict[str, LayerConfig], layer_order=None):
        self.df = df
        self.layer_configs = layer_configs

        if layer_order is None:
            self.layer_order = ["drone", "satellite", "groundstation", "edge", "cloud"]
        else:
            self.layer_order = layer_order

        self.event_counts = self.df['event_type'].value_counts()
        self.event_counts_by_layer = self.df.groupby(['layer', 'event_type'], observed=False).size().unstack(fill_value=0)

        self.event_durations_grouped = (
            self.df.dropna(subset=["duration"]).groupby(["layer", "event_type"], observed=False)["duration"].agg(
                ['mean', 'min', 'max', 'sum']))

        total_durations_by_event = (
            self.df.dropna(subset=["duration"]).groupby("event_type", observed=False)["duration"].agg(['mean', 'min', 'max', 'sum']))

        for event_type in total_durations_by_event.index:
            self.event_durations_grouped.loc[("total", event_type), :] = total_durations_by_event.loc[event_type, :]

        self.event_durations_by_layer = self.event_durations_grouped.unstack(fill_value=0)

        self.event_metric_values_grouped = (
            self.df.dropna(subset=["metric_value"]).groupby(["layer", "event_type"], observed=False)["metric_value"].agg(
                ['mean', 'min', 'max', 'sum']))

        total_metric_values_by_event = (
            self.df.dropna(subset=["metric_value"]).groupby("event_type", observed=False)["metric_value"].agg(
                ['mean', 'min', 'max', 'sum']))

        for event_type in total_metric_values_by_event.index:
            self.event_metric_values_grouped.loc[("total", event_type), :] = total_metric_values_by_event.loc[
                event_type, :]

        self.event_metric_values_by_layer = self.event_metric_values_grouped.unstack(fill_value=0)

    def get_event_count(self, event_type: str) -> int:
        """Get total count for an event type"""
        return self.event_counts.get(event_type, 0)

    def get_event_count_by_layer(self, event_type: str) -> pd.Series:
        """Get counts by layer for an event type"""
        if event_type in self.event_counts_by_layer.columns:
            return self.event_counts_by_layer[event_type].reindex(self.layer_order, fill_value=0)
        return pd.Series(0, index=self.layer_order)

    def get_duration_stat(self, event_type: str, stat: str) -> pd.Series:
        """Get duration statistics(mean,min,max,sum) by layer for an event type"""
        try:
            return self.event_durations_by_layer[(stat, event_type)]
        except (KeyError, AttributeError):
            return pd.Series(0, index=self.layer_order)

    def get_duration_stats(self, event_type: str) -> pd.DataFrame:
        """Get all duration statistics(mean,min,max,sum) by layer for an event type"""
        full_index = list(self.layer_order) + ["total"]
        try:
            return self.event_durations_grouped.xs(event_type, level="event_type").reindex(full_index, fill_value=0)
        except (KeyError, IndexError):
            return pd.DataFrame(0, index=full_index, columns=['mean', 'min', 'max', 'sum'])

    def get_metric_value_stat(self, event_type: str, stat: str) -> pd.Series:
        """Get metric_value statistics(mean,min,max,sum) by layer for an event type"""
        try:
            return self.event_metric_values_by_layer[(stat, event_type)]
        except (KeyError, AttributeError):
            return pd.Series(0, index=self.layer_order)

    def get_metric_value_stats(self, event_type: str) -> pd.DataFrame:
        """Get all metric_value statistics(mean,min,max,sum) by layer for an event type"""
        full_index = list(self.layer_order) + ["total"]
        try:
            return self.event_metric_values_grouped.xs(event_type, level="event_type").reindex(full_index, fill_value=0)
        except (KeyError, IndexError):
            return pd.DataFrame(0, index=full_index, columns=['mean', 'min', 'max', 'sum'])

    def calculate_all_metrics(self) -> SimulationMetrics:
        """Calculate all metrics and return as a SimulationMetrics object"""

        return SimulationMetrics(workflow=self.calculate_workflow_metrics(), task=self.calculate_task_metrics(),
                                 instance=self.calculate_instance_metrics(), layer_costs=self.calculate_layer_costs(),
                                 total_instance_based_cost=sum(cost.instance_based_cost for cost in self.calculate_layer_costs().values()),
                                 total_job_based_cost=sum(cost.job_based_cost for cost in self.calculate_layer_costs().values()),
                                 total_request_based_cost=sum(cost.request_based_cost for cost in self.calculate_layer_costs().values()))

    def calculate_workflow_metrics(self) -> WorkflowMetrics:
        """Calculate workflow metrics and return as a WorkflowMetrics object"""
        total = self.get_event_count(EventType.WORKFLOW_BEGIN)
        completed = self.get_event_count(EventType.WORKFLOW_COMPLETED)
        dropped = self.get_event_count(EventType.WORKFLOW_DROPPED_TASK_HAS_MAX_RETRIES)

        avg_time = self.get_duration_stat(EventType.WORKFLOW_COMPLETED, "mean").mean()

        completion_times_stats = self.get_duration_stats(EventType.WORKFLOW_COMPLETED)


        return WorkflowMetrics(total_workflows=total, completed_workflows=completed, dropped_workflows=dropped,
                               completion_rate=completed / total if total > 0 else 0, drop_rate=dropped / total if total > 0 else 0,
                               average_completion_time=avg_time, workflow_completion_times_agg=completion_times_stats)

    def calculate_task_metrics(self) -> TaskMetrics:
        """Calculate task metrics and return as a TaskMetrics object"""
        started = self.get_event_count(EventType.TASK_STARTED)
        assigned = self.get_event_count(EventType.TASK_ASSIGNED)
        completed = self.get_event_count(EventType.TASK_COMPLETED)
        failed = self.get_event_count(EventType.TASK_FAILED)
        retries = self.get_event_count(EventType.TASK_NO_INSTANCE_FOUND_DO_RETRY)
        started_by_layer = self.get_event_count_by_layer(EventType.TASK_STARTED).to_dict()
        assigned_by_layer = self.get_event_count_by_layer(EventType.TASK_ASSIGNED).to_dict()
        completed_by_layer = self.get_event_count_by_layer(EventType.TASK_COMPLETED).to_dict()
        failed_by_layer = self.get_event_count_by_layer(EventType.TASK_FAILED).to_dict()
        retries_by_layer = self.get_event_count_by_layer(EventType.TASK_NO_INSTANCE_FOUND_DO_RETRY).to_dict()

        transfer_times_by_layer = self.get_duration_stats(EventType.WORKFLOW_START_TRANSFER_DATA)
        transfer_data_size_by_layer = self.get_metric_value_stats(EventType.WORKFLOW_START_TRANSFER_DATA)

        return TaskMetrics(started_tasks=started, started_tasks_per_layer=started_by_layer, assigned_tasks=assigned,
            assigned_tasks_per_layer=assigned_by_layer, completed_tasks=completed,
            completed_tasks_per_layer=completed_by_layer, failed_tasks=failed, failed_tasks_per_layer=failed_by_layer,
            task_retries=retries, task_retries_per_layer=retries_by_layer,
            completion_rate=completed / started if started > 0 else 0,
            failure_rate=failed / started if started > 0 else 0, transfer_times_per_layer=transfer_times_by_layer,
            transfer_data_size_per_layer=transfer_data_size_by_layer,

        )

    def calculate_instance_metrics(self) -> InstanceMetrics:
        """Calculate instance metrics and return as an InstanceMetrics object"""
        cold_starts = self.get_event_count(EventType.INSTANCE_COLD_START)
        warm_starts = self.get_event_count(EventType.INSTANCE_WARM_START)
        destroyed_instances = self.get_event_count(EventType.INSTANCE_DESTROYED)
        cold_starts_by_layer = self.get_event_count_by_layer(EventType.INSTANCE_COLD_START).to_dict()
        warm_starts_by_layer = self.get_event_count_by_layer(EventType.INSTANCE_WARM_START).to_dict()
        destroyed_by_layer = self.get_event_count_by_layer(EventType.INSTANCE_DESTROYED).to_dict()

        total_starts = cold_starts + warm_starts
        cold_start_ratio = cold_starts / total_starts if total_starts > 0 else 0

        idle_time_by_layer = self.get_duration_stats(EventType.INSTANCES_IDLE_DURATION)
        busy_time_by_layer = self.get_duration_stats(EventType.INSTANCES_BUSY_DURATION)
        cold_start_time_by_layer = self.get_duration_stats(EventType.INSTANCE_COLD_START_FINISHED)
        idle_time = idle_time_by_layer['sum']["total"]
        busy_time = busy_time_by_layer['sum']["total"]
        cold_start_time = cold_start_time_by_layer['sum']["total"]

        return InstanceMetrics(cold_starts=cold_starts, cold_starts_per_layer=cold_starts_by_layer,
            warm_starts=warm_starts, warm_starts_per_layer=warm_starts_by_layer, cold_start_ratio=cold_start_ratio,
            destroyed_instances=destroyed_instances, destroyed_instances_per_layer=destroyed_by_layer,
            idle_time=idle_time, idle_time_per_layer=idle_time_by_layer, busy_time=busy_time,
            busy_time_per_layer=busy_time_by_layer, cold_start_time=cold_start_time,
            cold_start_time_per_layer=cold_start_time_by_layer, )

    def calculate_layer_costs(self) -> Dict[str, LayerCostMetrics]:
        """Calculate cost metrics per layer and return as a dict of LayerCostMetrics objects"""
        busy = self.get_duration_stat(EventType.INSTANCES_BUSY_DURATION, "sum")
        idle = self.get_duration_stat(EventType.INSTANCES_IDLE_DURATION, "sum")
        cold = self.get_duration_stat(EventType.INSTANCE_COLD_START_FINISHED, "sum")
        completed = self.get_duration_stat(EventType.WORKFLOW_COMPLETED, "sum")
        started = self.get_event_count_by_layer(EventType.WORKFLOW_BEGIN)

        total_time = busy + idle + cold

        costs = {}
        for layer in self.df['layer'].unique():
            config = self.layer_configs[layer]
            costs[layer] = LayerCostMetrics(instance_based_cost=config.instance_based_cost(total_time[layer]),
                request_based_cost=config.request_based_cost((busy + cold)[layer], started[layer]),
                job_based_cost=config.instance_based_cost(busy[layer]), total_time=total_time[layer])

        return costs
