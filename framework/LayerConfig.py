class LayerConfig:
    def __init__(self, name, idle_timeout, max_instances, compute_time_multiplier, cold_start_time, memory_gb, vcpu,
                 instance_based_cost_cpu_per_sec, instanced_based_cost_cost_memory_gb_per_sec,
                 request_based_cost_cpu_per_sec, request_based_cost_cost_memory_gb_per_sec, cost_per_million_request,
                 layer_transfer_to_info=None):
        self.name = name
        self.idle_timeout = idle_timeout
        self.max_instances = max_instances
        self.compute_time_multiplier = compute_time_multiplier
        self.cold_start_time = cold_start_time
        self.layer_transfer_to_info = layer_transfer_to_info or {}

        self.memory_gb = memory_gb
        self.vcpu = vcpu
        self.instance_based_cost_cpu_per_sec = instance_based_cost_cpu_per_sec
        self.instanced_based_cost_cost_memory_gb_per_sec = instanced_based_cost_cost_memory_gb_per_sec
        self.request_based_cost_cpu_per_sec = request_based_cost_cpu_per_sec
        self.request_based_cost_cost_memory_gb_per_sec = request_based_cost_cost_memory_gb_per_sec
        self.cost_per_million_request = cost_per_million_request

        self.instance_based_total_cost_per_sec = self.instance_based_cost_cpu_per_sec * self.vcpu + self.instanced_based_cost_cost_memory_gb_per_sec * self.memory_gb
        self.request_based_total_cost_per_sec = self.request_based_cost_cpu_per_sec * self.vcpu + self.request_based_cost_cost_memory_gb_per_sec * self.memory_gb

    def instance_based_cost(self, total_latency: float) -> float:
        return self.instance_based_total_cost_per_sec * total_latency

    def request_based_cost(self, work_time: float, total_requests: int) -> float:
        return self.cost_per_million_request * total_requests / 1E6 + self.request_based_total_cost_per_sec * work_time
