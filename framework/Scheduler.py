from framework.Layer import Layer
from framework.SimulatorHistory import history, SimulatorHistory
from framework.Task import Task
from framework.Workflow import Workflow


class Scheduler():
    def __init__(self, simulator):
        self.sim = simulator

    def get_transfer_bandwidth(self, current_task: Task, from_layer: Layer, to_layer: Layer) -> tuple[float, float]:
        if from_layer is None or to_layer is None:
            raise Exception("From layer or to layer is None.")
        if current_task is None:
            raise Exception("Current task is None.")
        if from_layer.name == to_layer.name:
            raise Exception("From layer and to layer are the same.")

        layer_transfer_info = from_layer.config.layer_transfer_to_info.get(to_layer.name)
        if layer_transfer_info is None:
            raise Exception("no layer transfer info")
        delay_bandwidth = current_task.input_mb / layer_transfer_info["bandwidth"]
        return layer_transfer_info["base_latency"] + delay_bandwidth, current_task.input_mb

    def total_transfer_bandwidth(self, current_task: Task, current_layer: Layer, target_layer: Layer) -> tuple[
        float, float]:
        if current_layer is None or target_layer is None:
            raise Exception("Current layer or target layer is None.")

        total_latency = 0.0
        total_mb = 0.0
        layer_iter = current_layer
        while layer_iter.name != target_layer.name:
            latency, mb = self.get_transfer_bandwidth(current_task, iter, target_layer)
            total_latency += latency
            total_mb += mb
            layer_iter = layer_iter.next_layer
            if layer_iter is None:
                raise Exception(f"Layer '{target_layer.name}' not found in the path from '{current_layer.name}'.")
        return total_latency, total_mb

    def handle_workflow_start(self, workflow: Workflow):
        self.sim.log(
            f"REQUEST: New workflow '{workflow.name}' arrives in layer '{workflow.current_layer.name}' at time {self.sim.current_time:.2f}")
        history.log(self.sim.current_time, workflow.current_layer.name, SimulatorHistory.WORKFLOW_BEGIN,
                    workflow_id=workflow.name, task_id=workflow.current_task.name)
        current_task = workflow.current_task
        if current_task is None:
            raise Exception(f"Workflow '{workflow.name}' has no tasks to process.")

        workflow.start_time = self.sim.current_time

        if workflow.current_layer.name != current_task.preferred_layer.name:
            self.sim.log(
                f"WORKFLOW:'{workflow.name}:{current_task.name}' starts on layer '{workflow.current_layer.name}'. Moving to preferred layer '{current_task.preferred_layer.name}'.")
            self.transfer(workflow, current_task.preferred_layer)
            return

        self.process_task(workflow)

    def transfer(self, workflow: Workflow, target_layer: Layer):
        if target_layer.name not in self.sim.layers:
            raise Exception(f"Layer '{target_layer.config.name}' does not exist in the simulation.")

        current_layer = workflow.current_layer
        current_task = workflow.current_task
        if current_layer.name == target_layer.name:
            self.sim.log(
                f"WORKFLOW:'{workflow.name}:{current_task.name}' landed on layer '{current_layer.name}'. Starting task '{current_task.name}'.")
            self.process_task(workflow)
            return

        if self.sim.detailed_transfer_active:
            next_layer = current_layer.next_layer
            if next_layer is None:
                raise Exception(
                    f"No next layer found for current layer '{current_layer.name}' in workflow '{workflow.name}:{current_task.name}'. With target layer '{target_layer.name}' and layer order {self.sim.layerOrder}.")
            latency, mb = self.get_transfer_bandwidth(current_task, current_layer, next_layer)
            self.sim.log(
                f"TRANSFER: '{workflow.name}:{current_task.name}' transfer '{current_layer.name}' -> '{next_layer.name}' with (latency={latency:.2f}s, data_size={mb:.2f}mb)  ")
            history.log(time=self.sim.current_time, layer=current_layer.name,
                        event_type=SimulatorHistory.WORKFLOW_START_TRANSFER_DATA, workflow_id=workflow.name,
                        duration=latency, value=mb)
            workflow.current_layer = current_layer.next_layer
            self.sim.schedule(latency, lambda: self.transfer(workflow, target_layer),
                              f"transfer {workflow.name}:{current_task} to {target_layer.name}")
        else:
            latency, mb = self.total_transfer_bandwidth(current_task, workflow.current_layer, target_layer)
            self.sim.log(
                f"TRANSFER: '{workflow.name}:{current_task.name}' transfer '{current_layer.name}' -> '{target_layer.name}' with (latency={latency:.2f}s, data_size={mb:.2f}mb)  ")
            history.log(time=self.sim.current_time, layer=current_layer.name,
                        event_type=SimulatorHistory.WORKFLOW_START_TRANSFER_DATA, workflow_id=workflow.name,
                        duration=latency, value=mb)
            workflow.current_layer = target_layer

            self.sim.schedule(latency, lambda: self.process_task(workflow),
                              f"transfer {workflow.name}:{current_task} to {target_layer.name}")

    def process_task(self, workflow: Workflow):
        current_task = workflow.current_task
        current_layer = workflow.current_layer
        if current_task is None:
            workflow.end_time = self.sim.current_time
            self.sim.log(
                f"WORKFLOW: '{workflow.name}' has no more tasks to process. Ending workflow (completed in {workflow.end_time - workflow.start_time} seconds).")
            history.log(time=self.sim.current_time, layer=current_layer.name,
                        event_type=SimulatorHistory.WORKFLOW_COMPLETED, workflow_id=workflow.name,
                        duration=workflow.end_time - workflow.start_time)
            return

        if workflow.current_layer.name != current_task.preferred_layer.name:
            self.sim.log(
                f"TASK: '{workflow.name}:{current_task.name}' prefers='{current_task.preferred_layer.name}', current='{current_layer.name}'. Transferring.")
            self.transfer(workflow, current_task.preferred_layer)
            return

        if current_task.start_time is None:
            current_task.start()

        self.sim.log(
            f"TASK: Try processing '{workflow.name}:{current_task.name}' on '{workflow.current_layer.name}', (retry_attempt={current_task.retry_attempt}/{current_task.max_retries}, retry_delay={current_task.retry_delay}s).")

        instances = current_layer.select_instance()
        if instances is None:
            layer_size = len(current_layer.instances)
            if current_layer.config.max_instances is not None and layer_size >= current_layer.config.max_instances:
                self.sim.log(
                    f"EVENT: No available instances({layer_size}/{current_layer.config.max_instances}) in '{current_layer.name}' for '{workflow.name}:{current_task.name}'. (retry_attempt={current_task.retry_attempt}/{current_task.max_retries}, retry_delay={current_task.retry_delay}s).")
                if current_task.retry_attempt >= current_task.max_retries:
                    self.sim.log(
                        f"EVENT: Workflow '{workflow.name}' failed after {current_task.retry_attempt} retries. Giving up.")
                    workflow.end_time = self.sim.current_time
                    current_task.end_time = self.sim.current_time
                    history.log(self.sim.current_time, workflow.current_layer.name, SimulatorHistory.TASK_FAILED,
                                workflow_id=workflow.name, task_id=workflow.current_task.name,
                                duration=current_task.end_time - current_task.start_time,
                                value=current_task.retry_attempt)
                    history.log(self.sim.current_time, workflow.current_layer.name,
                                SimulatorHistory.WORKFLOW_DROPPED_TASK_HAS_MAX_RETRIES, workflow_id=workflow.name,
                                task_id=workflow.current_task.name, duration=workflow.end_time - workflow.start_time,
                                value=workflow.retry_count)

                    workflow.failed_stage = current_layer.name
                    return

                current_task.retry_attempt += 1
                workflow.retry_count += 1
                history.log(self.sim.current_time, workflow.current_layer.name,
                            SimulatorHistory.TASK_NO_INSTANCE_FOUND_DO_RETRY, workflow_id=workflow.name,
                            task_id=workflow.current_task.name, value=workflow.current_task.retry_attempt)
                self.sim.schedule(current_task.retry_delay, lambda: self.process_task(workflow), "queued_request")
                return
            self.sim.log(
                f"SCHEDULER: No available instances in layer '{current_layer.name}' for task '{workflow.name}:{current_task.name}'. Creating new cold start instance ({layer_size}/{current_layer.config.max_instances}).")
            # current_task.retry_count = 0
            self.sim.schedule(0, lambda: current_layer.create_new_cold_instance(workflow),
                              "created_new_coldstart_instance")
            return
        self.sim.log(
            f"SCHEDULER: Task '{workflow.name}:{current_task.name}' assigned to instance '{current_layer.name}:{instances.name}'.")
        history.log(self.sim.current_time, current_layer.name, SimulatorHistory.INSTANCE_WARM_START,
                    workflow_id=workflow.name, task_id=workflow.current_task.name, instance_id=instances.name)
        history.log(self.sim.current_time, current_layer.name, SimulatorHistory.TASK_ASSIGNED,
                    workflow_id=workflow.name, task_id=workflow.current_task.name, instance_id=instances.name)
        instances.start_new_request(workflow)
