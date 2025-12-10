from collections import OrderedDict
from typing import TYPE_CHECKING

from framework.EventType import EventType
from framework.Instance import Instance
from framework.LayerConfig import LayerConfig
from framework.SimulatorHistory import history, SimulatorHistory
from framework.Workflow import Workflow

if TYPE_CHECKING:
    pass


class Layer:
    def __init__(self, sim: 'ServerlessSimulator', config: LayerConfig):
        self.sim = sim
        self.config = config
        self.name = config.name
        self.instances = []
        self.warm_instances: OrderedDict['Instance', None] = OrderedDict()
        self.instances_created_count = 0

        self.previous_layer: Layer | None = None
        self.next_layer: Layer | None = None

    def mark_instance_warm(self, instance):
        self.warm_instances[instance] = None

    def mark_instance_not_warm(self, instance):
        self.warm_instances.pop(instance, None)

    def select_instance(self):
        return next(iter(self.warm_instances), None)

    def create_new_cold_instance(self, req: Workflow):
        history.log(time=self.sim.current_time, layer=self.config.name, event_type=EventType.INSTANCE_CREATED,
                    workflow_id=req.name, task_id=req.current_task.name, )
        history.log(self.sim.current_time, self.config.name, EventType.INSTANCES_COUNT,
                    value=len(self.instances) + 1)

        instance = Instance(self.sim, self, self.config, f"{self.config.name}_instance_{self.instances_created_count}",
                            req)

        self.instances_created_count += 1
        self.instances.append(instance)

        history.log(time=self.sim.current_time, layer=self.config.name, event_type=EventType.TASK_ASSIGNED,
                    workflow_id=req.name, task_id=req.current_task.name, instance_id=instance.name)
