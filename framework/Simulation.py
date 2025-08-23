from typing import Callable

from sortedcontainers import SortedList

from framework.Event import Event
from framework.Layer import Layer
from framework.LayerConfig import LayerConfig
from framework.Scheduler import Scheduler
from framework.SimulatorHistory import history
from framework.Workflow import Workflow


class ServerlessSimulator:
    def __init__(self, max_time=1000, detailed_transfer_active=True, print_logs=False):
        self.max_time = max_time
        self.detailed_transfer_active = detailed_transfer_active
        self.print_logs = print_logs

        self.logs = []
        self._count = 0
        self.flush_logs_every = 100000

        self.current_time = 0.0  # sim time in seconds
        self.scheduler = Scheduler(self)

        self.layers: dict[str, Layer] = {}
        self.layerOrder = []
        # self.event_queue: List[Event] = []
        self.event_queue = SortedList(key=lambda e: e.time)

    def log(self, message):
        if self.print_logs:
            self.logs.append((self.current_time, message))
            self._count += 1
            if self._count >= self.flush_logs_every:
                self.flush_log()

    def flush_log(self):
        print("\n".join(f"[{t:.2f}] {m}" for t, m in self.logs))
        self.logs.clear()
        self._count = 0

    def schedule(self, delay: float, action: Callable[[], None], name: str = "") -> Event:
        event_time = self.current_time + delay
        event = Event(event_time, action, name)
        # heapq.heappush(self.event_queue, event)
        self.event_queue.add(event)
        return event

    def start_workflow(self, workflow: Workflow):
        self.scheduler.handle_workflow_start(workflow)

    def run(self):
        # link up layers
        layers_list = list(self.layers.values())
        prev_layer = layers_list[0]
        for layer in layers_list[1:]:
            layer.previous_layer = prev_layer
            prev_layer.next_layer = layer
            prev_layer = layer
        self.log(
            f"Layers linked: {[(layer.name, layer.previous_layer.name if layer.previous_layer else None, layer.next_layer.name if layer.next_layer else None) for layer in layers_list]}")
        # main loop
        while self.event_queue and self.current_time < self.max_time:
            # event = heapq.heappop(self.event_queue)
            event = self.event_queue.pop(0)
            if event.cancelled:
                continue
            self.current_time = event.time
            event.action()

        self.finalize_simulation()

    def finalize_simulation(self):
        self.log(f"Simulation ended at {self.current_time:.2f} seconds")
        self.log("Finalizing simulation and cleaning up resources...")
        for layer in self.layers.values():
            for instance in layer.instances:
                ### instance.stop_simulation()
                pass
        self.flush_log()
        self.log("Simulation finalized.")
        self.log("------------------------------------------------")
        self.log("------------------------------------------------")
        self.log("------------------------------------------------")

    def add_layer(self, config: LayerConfig):
        self.layers[config.name] = Layer(self, config)
        self.layerOrder.append(config.name)
        history.add_layer_config(config.name, config)
        self.log(f"Layer '{config.name}' added with config: {config}")

    def get_layer(self, name: str) -> Layer:
        if name not in self.layers:
            raise Exception(f"Layer '{name}' does not exist in the simulation.")
        return self.layers[name]

    def get_next_layer(self, current_layer: Layer) -> Layer | None:
        current_index = self.layerOrder.index(current_layer.name)
        if current_index + 1 < len(self.layerOrder):
            next_layer_name = self.layerOrder[current_index + 1]
            return self.layers[next_layer_name]
        return None
