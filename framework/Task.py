from dataclasses import dataclass, field
from typing import Literal, Optional

from framework.Layer import Layer
from framework.SimulatorHistory import history, SimulatorHistory

LAYER_ORDER = ["drone", "satellite", "groundstation", "edge", "cloud"]
LAYER_INDEX = {layer: i for i, layer in enumerate(LAYER_ORDER)}


@dataclass(slots=True, eq=False, repr=False)
class Task:
    # static configuration
    name: str
    input_mb: float
    output_mb: float
    base_compute_time: float
    max_retries: int
    retry_delay: float
    preferred_layer: Optional[Layer] = None
    latest_layer: Optional[Layer] = None
    placement_mode: Literal['exact', 'at_least'] = 'exact'

    # runtime
    workflow: Optional['Workflow'] = field(default=None, init=False, repr=False)
    retry_attempt: int = field(default=0, init=False, repr=False)
    start_time: Optional[float] = field(default=None, init=False, repr=False)
    end_time: Optional[float] = field(default=None, init=False, repr=False)
    completed: bool = field(default=False, init=False, repr=False)
    failed: bool = field(default=False, init=False, repr=False)

    def clone(self) -> "Task":
        # only clone static configuration, not runtime state
        return Task(
            name=self.name,
            input_mb=self.input_mb,
            output_mb=self.output_mb,
            base_compute_time=self.base_compute_time,
            max_retries=self.max_retries,
            retry_delay=self.retry_delay,
            preferred_layer=self.preferred_layer,
            latest_layer=self.latest_layer,
            placement_mode=self.placement_mode,
        )

    def increment_retry(self) -> bool:
        self.retry_attempt += 1
        self.failed = self.retry_attempt >= self.max_retries
        return not self.failed

    def start(self):
        if self.start_time is not None:
            raise Exception('Task already started')
        self.start_time = self.workflow.sim.current_time
        history.log(self.workflow.sim.current_time, self.workflow.current_layer.name, SimulatorHistory.TASK_STARTED,
                    workflow_id=self.workflow.name, task_id=self.name)

    def complete(self) -> bool:
        if self.completed:
            return False
        self.completed = True
        self.end_time = self.workflow.sim.current_time
        return True
