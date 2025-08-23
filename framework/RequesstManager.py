from dataclasses import dataclass
from typing import List

import numpy as np

from framework.Layer import Layer
from framework.Simulation import ServerlessSimulator
from framework.Task import Task
from framework.Workflow import Workflow


@dataclass(slots=True, eq=False, repr=False)
class WorkflowTemplate:
    name: str
    sim: ServerlessSimulator
    tasks: List[Task]
    start_layer: Layer


class RequestManager:
    __slots__ = ["get_next_interval", "sim", "request_id", "current_time", "interval", "pattern_args", "rng",
                 "workflow_template"]

    def __init__(self, sim: ServerlessSimulator, workflow_template: WorkflowTemplate):
        self.get_next_interval = None
        self.sim = sim
        self.request_id = 0
        self.interval = 1.0
        self.pattern_args = {}
        self.rng = np.random.default_rng(1)

        self.workflow_template: WorkflowTemplate = workflow_template

    def next_uniform(self):
        return self.interval

    def next_poisson(self):
        return self.rng.poisson(self.interval)

    def next_exponential(self):
        return self.rng.exponential(self.interval)

    def start_generating_requests(self, interval: float = 1.0, start_delay: float = 0.0, pattern='uniform', **kwargs):
        self.interval = interval
        self.pattern_args = kwargs

        if pattern == 'uniform':
            self.get_next_interval = self.next_uniform
        elif pattern == 'poisson':
            self.get_next_interval = self.next_poisson
        elif pattern == 'exponential':
            self.get_next_interval = self.next_exponential
        elif pattern == 'other':
            if self.pattern_args.get("other_function") is None:
                raise Exception("other_function must be provided in pattern_args for 'other' pattern")
            self.get_next_interval = self.pattern_args.get("other_function")

        self.sim.schedule(start_delay, self.generate_request, "Initial request generation")

    def generate_request(self):
        self.request_id += 1

        cloned_tasks = [t.clone() for t in self.workflow_template.tasks]
        if self.sim.current_time < self.sim.max_time:
            self.sim.start_workflow(
                Workflow(self.workflow_template.name + str(self.request_id), self.workflow_template.sim, cloned_tasks,
                         self.workflow_template.start_layer))
            self.sim.schedule(self.get_next_interval(), self.generate_request, f"Generate request {self.request_id}")
