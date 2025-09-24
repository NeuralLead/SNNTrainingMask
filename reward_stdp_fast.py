import torch

class RewardSTDP:
    def __init__(self, lr=0.0001, alpha_plus=0.1, alpha_minus=-0.12,
                 tau_plus=20.0, tau_minus=20.0, max_window=20):
        self.lr = lr
        self.alpha_plus = alpha_plus
        self.alpha_minus = alpha_minus
        self.tau_plus = tau_plus
        self.tau_minus = tau_minus
        self.max_window = max_window
        self.nearest = True

    def stdp(self, delta_t):
        out = torch.zeros_like(delta_t, dtype=torch.float32)
        mask_pos = delta_t > 0
        mask_neg = delta_t < 0
        mask_eq  = delta_t == 0
        # Potenziamento
        mask_pos_win = mask_pos & (delta_t <= self.max_window)
        out[mask_pos_win] = self.alpha_plus * torch.exp(-delta_t[mask_pos_win] / self.tau_plus)
        # Depressione
        mask_neg_win = mask_neg & (delta_t >= -self.max_window)
        out[mask_neg_win] = self.alpha_minus * torch.exp(delta_t[mask_neg_win] / self.tau_minus)
        # Simultanei
        out[mask_eq] = self.alpha_plus
        return out

    def update_weights(self, pre_spike_times, post_spike_times, weights, reward):
        '''
        pre_spike_times: dict {neuron_id: [t1,t2,...]}
        post_spike_times: dict {neuron_id: [t1,t2,...]}
        weights: torch.Tensor [N_post, N_pre]
        reward: float
        '''
        dW = torch.zeros_like(weights)
        if self.nearest:
            # Vettorizzazione
            for j, post_times in post_spike_times.items():
                if len(post_times) == 0:
                    continue
                post_times_t = torch.tensor(post_times, dtype=torch.float32)
                for i, pre_times in pre_spike_times.items():
                    if len(pre_times) == 0:
                        continue
                    pre_times_t = torch.tensor(pre_times, dtype=torch.float32)
                    # Pre x Post => [N_pre, N_post]
                    dt = post_times_t[None, :] - pre_times_t[:, None]  # shape [N_pre, N_post]
                    stdp_vals = self.stdp(dt)
                    # Trova massimo per ciascun pre_spike
                    nearest = torch.abs(stdp_vals).max(dim=1)[0].sum()
                    dW[j, i] = reward * nearest
        else:
            # Vettorizzazione piena, ma somma su tutti i delta_t
            for j, post_times in post_spike_times.items():
                if len(post_times) == 0:
                    continue
                post_times_t = torch.tensor(post_times, dtype=torch.float32)
                for i, pre_times in pre_spike_times.items():
                    if len(pre_times) == 0:
                        continue
                    pre_times_t = torch.tensor(pre_times, dtype=torch.float32)
                    dt = post_times_t[None, :] - pre_times_t[:, None]
                    total = self.stdp(dt).sum()
                    dW[j, i] = reward * total

        with torch.no_grad():
            weights += self.lr * dW
        return weights