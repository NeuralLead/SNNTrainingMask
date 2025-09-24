import torch

class Homeostasis:
    def __init__(self, min_threshold=0.5, max_threshold=1.0, beta_plus=0.01, beta_min=0.01):
        self.min_threshold = min_threshold
        self.max_threshold = max_threshold
        self.beta_plus = beta_plus
        self.beta_min = beta_min

    def apply(self, post_spike_times, run_duration_ms, weights, group_size):
        '''
        post_spike_times: dict {neuron_id: [t_spike1,...]}   (t_spike1 in ms, list or tensor)
        run_duration_ms: int                                 (quanto dura questa "finestra", ad es. 100 ms)
        weights: torch.Tensor [N_post, N_pre]
        group_size: int                                      (numero neuroni nel gruppo)
        '''
        step_window = max([max(times) if times else 0 for times in post_spike_times.values()]) - run_duration_ms

        spikes = 0.0
        for times in post_spike_times.values():
            spike_step = sum(1 for t in times if t >= step_window)
            spikes += spike_step / float(run_duration_ms)
        spikes_avg = spikes / float(group_size)

        # Homeostatic plasticity
        if spikes_avg > self.max_threshold:
            e = (1.0 - (self.max_threshold / spikes_avg)) * self.beta_min
            # Applica e decrementa TUTTI i pesi pre-sinaptici del gruppo (come la C++ qui sotto)
            with torch.no_grad():
                weights -= e
        elif spikes_avg < self.min_threshold:
            e = (1.0 - (spikes_avg / self.min_threshold)) * self.beta_plus
            with torch.no_grad():
                weights += e

        return weights