from enum import Enum, auto
from typing import TYPE_CHECKING

from framework.LayerConfig import LayerConfig
from framework.SimulatorHistory import history, SimulatorHistory
from framework.Workflow import Workflow

if TYPE_CHECKING:
    pass


class InstanceState(Enum):
    COLD = auto()
    WARM = auto()
    BUSY = auto()


class Instance:
    __slots__ = ("sim", "layer", "layer_config", "layer_name", "layer_cold_start_time", "layer_compute_time_multiplier",
                 "last_used", "busy_until", "state", "name", "current_request", "past_requests", "expiration_event",)

    def __init__(self, sim: 'ServerlessSimulator', layer: 'Layer', layer_config: LayerConfig, name: str, req: Workflow):
        self.sim = sim
        self.layer = layer
        self.layer_config = layer_config
        self.layer_name = self.layer_config.name
        self.layer_cold_start_time = self.layer_config.cold_start_time
        self.layer_compute_time_multiplier = self.layer_config.compute_time_multiplier
        self.last_used = self.sim.current_time
        self.busy_until = self.layer_cold_start_time + self.sim.current_time
        self.state = InstanceState.COLD
        self.name = name
        self.current_request = req
        self.past_requests = []
        self.expiration_event = None

        self.sim.log(
            f"INSTANCE: '{self.name}' created with state 'COLD' to work on '{self.current_request.name}:{self.current_request.current_task.name}' at {self.sim.current_time:.2f}")
        history.log(time=self.sim.current_time, layer=self.layer_name, event_type=SimulatorHistory.INSTANCE_COLD_START,
                    workflow_id=req.name, task_id=req.current_task.name, instance_id=self.name)
        self.sim.schedule(self.layer_cold_start_time, self.warm_up, "Warm up instance after creation")

    def start_new_request(self, req: Workflow):
        if self.state != InstanceState.WARM:
            self.sim.log(
                f"WARNING: Instance '{self.name}' is not in WARM state, cannot start new request. Current state: {self.state.name}")
            raise Exception(
                f"Instance '{self.name}' is not in WARM state, cannot start new request. Current state: {self.state.name}")

        if self.current_request is not None:
            self.sim.log(
                f"WARNING: Instance '{self.name}' already has a current request '{self.current_request.name}'. Cannot start new request '{req.name}'.")
            raise Exception(
                f"Instance '{self.name}' already has a current request '{self.current_request.name}'. Cannot start new request '{req.name}'.")

        self.current_request = req
        self.set_busy()

    def warm_up(self):
        self.state_required(InstanceState.COLD, InstanceState.WARM)

        history.log(time=self.sim.current_time, layer=self.layer_name,
                    event_type=SimulatorHistory.INSTANCE_COLD_START_FINISHED, instance_id=self.name,
                    workflow_id=self.current_request.name, task_id=self.current_request.current_task.name,
                    duration=self.layer_cold_start_time)
        self.sim.log(
            f"INSTANCE: '{self.name}' '{self.state.name}' -> 'WARM' (task={self.current_request.name}:{self.current_request.current_task.name})")

        self.last_used = self.sim.current_time
        self.busy_until = self.sim.current_time
        self.state = InstanceState.WARM
        self.set_busy()

    def set_busy(self):
        current_time = self.sim.current_time
        self.state_required(InstanceState.WARM, InstanceState.BUSY)

        # if its new last_used = current_time, else it was idle in queue
        if self.last_used != self.sim.current_time:
            history.log(time=self.sim.current_time, layer=self.layer_name,
                        event_type=SimulatorHistory.INSTANCES_IDLE_DURATION, instance_id=self.name,
                        workflow_id=self.current_request.name, task_id=self.current_request.current_task.name,
                        duration=current_time - self.last_used)
        history.log(time=self.sim.current_time, layer=self.layer_name, event_type=SimulatorHistory.INSTANCE_WORKING,
                    workflow_id=self.current_request.name, task_id=self.current_request.current_task.name,
                    instance_id=self.name)
        real_compute_time = self.current_request.current_task.base_compute_time * self.layer_compute_time_multiplier
        self.sim.log(
            f"INSTANCE: '{self.name}' '{self.state.name}' -> 'BUSY'  (task='{self.current_request.name}:{self.current_request.current_task.name}, real_compute_time={real_compute_time}, until={(real_compute_time + current_time):.2f}, last_used={self.last_used:.2f})")

        self.layer.mark_instance_not_warm(self)
        self.busy_until = real_compute_time + current_time
        self.last_used = self.busy_until
        self.state = InstanceState.BUSY
        self.sim.schedule(real_compute_time, self.set_idle, "Set instance to idle")

    def state_required(self, should_be: InstanceState, will_be: InstanceState):
        if self.state != should_be:
            msg = f"Instance '{self.name}' is not in {should_be.name} state, cannot set to {will_be.name}. Current state: {self.state.name}"
            self.sim.log(f"WARNING: {msg}")
            raise Exception(msg)

    def set_idle(self):
        self.state_required(InstanceState.BUSY, InstanceState.WARM)
        current_time = self.sim.current_time
        curren_task = self.current_request.current_task
        self.sim.log(
            f"INSTANCE: '{self.name}' '{self.state.name}' -> 'WARM' finished task '{self.current_request.name}:{curren_task.name}'")
        history.log(time=self.sim.current_time, layer=self.layer_name,
                    event_type=SimulatorHistory.INSTANCES_BUSY_DURATION, instance_id=self.name,
                    workflow_id=self.current_request.name, task_id=self.current_request.current_task.name,
                    duration=self.layer_compute_time_multiplier * curren_task.base_compute_time)

        self.sim.log(
            f"TASK: '{self.current_request.name}:{curren_task.name}' finished processing at {current_time:.2f}, total_time={current_time - curren_task.start_time}. Instance '{self.name}' is now idle.")
        history.log(time=self.sim.current_time, layer=self.layer_name, event_type=SimulatorHistory.TASK_COMPLETED,
                    workflow_id=self.current_request.name, task_id=self.current_request.current_task.name,
                    instance_id=self.name, duration=current_time - curren_task.start_time)

        self.sim.schedule(0, self.current_request.finish_task, "Process next task in request")

        self.current_request = None
        self.layer.mark_instance_warm(self)
        if self.expiration_event:
            self.expiration_event.cancel()
        self.expiration_event = self.sim.schedule(self.layer_config.idle_timeout, self.check_if_expired,
                                                  "Check if instance expired due to inactivity")
        self.state = InstanceState.WARM
        self.last_used = current_time

    def check_if_expired(self):
        if self.state == InstanceState.WARM and self.sim.current_time - self.last_used >= self.layer_config.idle_timeout:
            self.sim.log(
                f"INSTANCE: '{self.name}' has expired due to inactivity. Last used at {self.last_used:.2f}, current time {self.sim.current_time:.2f}. Delta: {(self.sim.current_time - self.last_used):.2f}, idle_timeout: {self.layer_config.idle_timeout} Destroying instance.")
            self.destroy()
        else:
            self.sim.log(
                f"INSTANCE: '{self.name}' is still active. Last used at {self.last_used:.2f}, current time {self.sim.current_time:.2f}. No action taken.")

    def destroy(self):
        if self.current_request is not None:
            raise Exception(
                f"Cannot destroy instance '{self.name}' while it is processing request '{self.current_request.name}'. Please ensure the instance is idle before destroying.")
        self.state_required(InstanceState.WARM, InstanceState.WARM)

        self.sim.log(f"INSTANCE: '{self.name}' destroyed at {self.sim.current_time:.2f}")

        history.log(time=self.sim.current_time, layer=self.layer_name,
                    event_type=SimulatorHistory.INSTANCES_IDLE_DURATION, instance_id=self.name,
                    duration=self.sim.current_time - self.last_used)
        history.log(time=self.sim.current_time, layer=self.layer_name, event_type=SimulatorHistory.INSTANCE_DESTROYED,
                    instance_id=self.name, )

        self.layer.mark_instance_not_warm(self)
        self.layer.instances.remove(self)

        history.log(time=self.sim.current_time, layer=self.layer_name, event_type=SimulatorHistory.INSTANCES_COUNT,
                    value=len(self.layer.instances))

    def stop_simulation(self):
        if self.expiration_event:
            self.expiration_event.cancel()
        if self.state == InstanceState.WARM:
            self.sim.log(
                f"INSTANCE: '{self.name}' is being cleaned up. Last used at {self.last_used:.2f}, current time {self.sim.current_time:.2f}. Counting idle duration({self.sim.current_time - self.last_used:.2f}s).")
            history.log(time=self.sim.current_time, layer=self.layer_name,
                        event_type=SimulatorHistory.INSTANCES_IDLE_DURATION, instance_id=self.name,
                        duration=self.sim.current_time - self.last_used)
        elif self.state == InstanceState.BUSY:
            self.sim.log(
                f"INSTANCE: '{self.name}' is being cleaned up while busy. Counting BUSY duration({(self.layer_compute_time_multiplier * self.current_request.current_task.base_compute_time) - (self.busy_until - self.sim.current_time):.2f}s).")
        else:
            self.sim.log(f"INSTANCE: '{self.name}' is being cleaned up while in COLD state.")

    def __lt__(self, other):
        return self.busy_until < other.busy_until
