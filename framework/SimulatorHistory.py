import pandas as pd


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
    def __init__(self):
        self.time = []
        self.layer = []
        self.event_type = []
        self.workflow_id = []
        self.task_id = []
        self.instance_id = []
        self.duration = []
        self.metric_value = []

        self.layerConfigs = {}
        self.layer_order = []

        self.df = None

        self.counter = 0

    def reset(self):
        self.time.clear()
        self.layer.clear()
        self.event_type.clear()
        self.workflow_id.clear()
        self.task_id.clear()
        self.instance_id.clear()
        self.duration.clear()
        self.metric_value.clear()

        self.layerConfigs.clear()
        self.layer_order = []
        self.df = None



    def add_layer_config(self, layer_name: str, config):
        self.layerConfigs[layer_name] = config
        self.layer_order.append(layer_name)


    def log(self, time, layer, event_type, workflow_id=None, task_id=None, instance_id=None, duration=None,value=None):
        self.time.append(time)
        self.layer.append(layer)
        self.event_type.append(event_type)
        self.workflow_id.append(workflow_id)
        self.task_id.append(task_id)
        self.instance_id.append(instance_id)
        self.duration.append(duration)
        self.metric_value.append(value)


    def to_dataframe(self):
        if self.df is None:
            self.df = pd.DataFrame({
            "time": self.time,
             "layer": self.layer,
             "event_type": self.event_type,
             "workflow_id": self.workflow_id,
             "task_id": self.task_id,
             "instance_id": self.instance_id,
             "duration": self.duration,
             "metric_value": self.metric_value
        })
            self.df["layer"] = pd.Categorical(self.df["layer"], categories=self.layer_order, ordered=True)
        return self.df

history = SimulatorHistory()


