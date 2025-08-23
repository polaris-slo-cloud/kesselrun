from typing import List, Optional, TYPE_CHECKING

if TYPE_CHECKING:
    pass


class Request:
    def __init__(self, request_id: int, function_name: str, user_region: str):
        self.request_id = request_id
        self.function_name = function_name
        self.user_region = user_region


class Workflow:
    __slots__ = ["name", "sim", "tasks", "current_layer", "current_task_index", "current_task", "task_count",
        "start_time", "end_time", "retry_count", "max_retries", "retry_delay", "failed_stage"]

    def __init__(self, name, sim: 'ServerlessSimulator', tasks: List['Task'], start_layer: 'Layer' = None):
        self.name = name
        self.sim = sim
        self.tasks = tasks
        for task in self.tasks:
            task.workflow = self

        if start_layer is None:
            self.current_layer = self.sim.layers[self.sim.layerOrder[0]]
        else:
            self.current_layer = start_layer

        self.current_task_index = 0
        self.task_count = len(self.tasks)
        self.current_task = self.tasks[self.current_task_index]

        self.start_time = None
        self.end_time = None

        self.retry_count = 0
        self.failed_stage = None

    def get_current_task(self) -> Optional['Task']:
        if self.current_task_index < len(self.tasks):
            return self.tasks[self.current_task_index]
        return None

    def get_previous_task(self) -> Optional['Task']:
        if self.current_task_index > 0:
            return self.tasks[self.current_task_index - 1]
        return None

    def next_task(self) -> Optional['Task']:
        self.current_task_index += 1
        self.current_task = (self.tasks[self.current_task_index] if self.current_task_index < self.task_count else None)
        self.sim.schedule(0, lambda: self.sim.scheduler.process_task(self), "next_task")

    def finish_task(self):
        self.current_task.completed = True
        self.current_task.end_time = self.sim.current_time
        self.next_task()
