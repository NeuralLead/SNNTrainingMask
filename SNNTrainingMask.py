import torch

from reward_stdp_fast import RewardSTDP
from homeostasis import Homeostasis
import torch.nn as nn

def get_activation_types(model):
    """
    Restituisce una lista degli activation types (string) presenti nel modello,
    nell'ordine in cui appaiono tra i submodules.
    """
    
    TYPES_MAP = {
        nn.ReLU: nn.ReLU(),
        nn.Sigmoid: nn.Sigmoid(),
        nn.Tanh: nn.Tanh(),
        # Aggiungi altre se vuoi supportarle
    }
    
    act_types = []
    for m in model.modules():
        for act_cls, act_name in TYPES_MAP.items():
            if isinstance(m, act_cls):
                act_types.append(act_name)
                break
    return act_types

def get_linear_layers(model):
    """
    Restituisce una lista degli oggetti nn.Linear (in ordine) del modello.
    """
    return [m for m in model.modules() if isinstance(m, nn.Linear)]

# =======================
# Funzione spike train (come prima, ridotta a sigmoid/relu per semplicità)
# =======================
def activations_to_spiketrains_auto(activations, activation_type, timesteps=20, method='deterministic'):
    #batch, neurons = activations.shape
    batch, neurons = activations.size(0), activations.numel()

    while len(activations.shape) > 2:
        activations = activations.squeeze(0)

    if activations.size(0) > 1:
        activations = activations.view((batch, activations.numel()))

    device = activations.device
    spikes = torch.zeros((batch, neurons, timesteps), dtype=torch.uint8, device=device)
    
    if isinstance(activation_type, torch.nn.Sigmoid):
        min_val, max_val = 0.0, 1.0
    elif isinstance(activation_type, torch.nn.ReLU):
        min_val, max_val = 0.0, activations.max().item() + 1e-6
    elif isinstance(activation_type, torch.nn.Tanh):
        min_val, max_val = -1.0, 1.0
    else:
        raise ValueError("activation_type not supported in this toy example")
    
    norm = (activations - min_val) / (max_val - min_val)
    norm = norm.clamp(0, 1)
    
    if method == 'poisson':
        p = norm.unsqueeze(-1).expand(batch, neurons, timesteps)
        rand = torch.rand_like(p)
        spikes = (rand < p).to(torch.uint8)
    else:  # deterministic
        N = torch.round(norm * timesteps).long()
        for b in range(batch):
            for n in range(neurons):
                k = int(N[b, n].item())
                if k <= 0:
                    continue
                if k >= timesteps:
                    spikes[b, n, :] = 1
                    continue
                positions = torch.linspace(0, timesteps-1, steps=k, device=device).round().long()
                spikes[b, n, positions] = 1
    return spikes

# =======================
# Classe SNNTrainingMask con Reward-STDP
# =======================
class SNNTrainingMask:
    def __init__(self, model, device, timesteps: int, lr: float):
        self.device = device
        self.model = model
        self.act_types = get_activation_types(self.model)
        self.linear_layers = get_linear_layers(self.model)
        self.timesteps = timesteps
        self.lr = lr
        self.stdp = RewardSTDP(lr=lr)
        self.homeostasis = Homeostasis(min_threshold=0.2, max_threshold=1.0, beta_plus=0.01, beta_min=0.0)

    def spikes_to_times(self, spikes):
        """
        spikes: tensor [neurons, timesteps] o [1, neurons, timesteps]
        return: dict {neuron_id: [t1, t2, ...]}
        """
        if spikes.dim() == 3:
            spikes = spikes.squeeze(0)  # batch=1
        times = {}
        for i in range(spikes.size(0)):
            times[i] = torch.where(spikes[i] == 1)[0].tolist()
        return times

    def new_changes(self):
        self.change_weights = []

        for ll in self.linear_layers:
            self.change_weights.append(torch.zeros_like(ll.weight))

    def apply_changes(self):
        with torch.no_grad():
            for ii, ll in enumerate(self.linear_layers):
                ll.weight += self.change_weights[ii]        

    def train(self, dataloader, reward_mode, epochs=100, training_inputs=None, training_outputs=None):
        loss_history = []
        accuracy_history = []

        reward_proportional = reward_mode == 'pr'
        reward_threshold    = reward_mode == 'ths'

        for epoch in range(epochs):
            total_loss = 0.0
            self.new_changes() # Reset weight changes
            
            for xi, yi in dataloader:
                xi, yi = xi.to(self.device), yi.to(self.device)

                # forward pass
                activations = self.model(xi)
                layers_spikes = []
                layers_spike_times = []

                # genera spike trains per ogni layer
                x_spikes = activations_to_spiketrains_auto(xi, nn.ReLU(), timesteps=self.timesteps)
                pre_times_fc1 = self.spikes_to_times(x_spikes)
                    
                for i, a in enumerate(activations):
                    # Get Spikes from ANN
                    spikes = activations_to_spiketrains_auto(a, self.act_types[i], timesteps=self.timesteps)
                    layers_spikes.append(spikes)

                    # converte spike → times
                    layers_spike_times.append(
                        self.spikes_to_times(spikes)
                    )                

                # output ANN e reward
                if reward_proportional:
                    # reward proportional beetween expected output, is better usually for binary data
                    y_pred = activations[-1].item()
                    reward = yi.item() - y_pred  # segnale proporzionale all'errore
                    total_loss += abs(yi.item() - y_pred)
                    #pred_label = 1.0 if y_pred > 0.25 else 0.0
                elif reward_threshold:
                    y_pred = float(activations[-1].item() > 0.5)
                    reward = 1.0 if yi.item() == y_pred else -1.0  # segnale proporzionale all'errore
                    total_loss += 1-int(yi.item() == y_pred)
                else:
                    # Take index of largest
                    y_pred = activations[-1].argmax()
                    reward = 1.0 if yi.item() == y_pred.item() else -1.0  # segnale proporzionale all'errore
                    total_loss += 1-int(yi.item() == y_pred.item())
                
                # STDP update fc1 e fc2
                self.stdp.update_weights(pre_times_fc1, layers_spike_times[1], self.change_weights[0], reward)
                for i in range(len(layers_spike_times)):
                    if i > 0:
                        self.stdp.update_weights(layers_spike_times[i-1], layers_spike_times[i], self.change_weights[i], reward)
                    self.homeostasis.apply(layers_spike_times[i], self.timesteps, self.change_weights[i], torch.numel(activations[i]))
            
            # Apply all synaptic changes at batch end
            self.apply_changes()

            if epoch==0:
                #print(f'Epoch {epoch}, loss {total_loss} | input {xi.tolist()}, outputs [{activations[-1].item()}]   ')
                print(f'Epoch {epoch}, loss {total_loss}  | learning_rate {self.lr}  ')
            print(f'\rEpoch {epoch}, loss {total_loss} | learning_rate {self.lr} | outputs [{activations[-1].tolist()}]   ', end='')
            #print(f'\rEpoch {epoch}, loss {total_loss} | input {xi.tolist()}, outputs [{activations[-1].item()}]   ', end='')
            loss_history.append(total_loss / len(dataloader))

            preds = (self.model(training_inputs.to(self.device))[-1] > 0.5).float().squeeze(1)
            labels = training_outputs.to(self.device).float()
            accuracy = (torch.sum(preds == labels) / len(dataloader.dataset)).item()
            accuracy_history.append(
                accuracy
            )

        return loss_history, accuracy_history