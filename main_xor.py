import torch
import plot_system
from SNNTrainingMask import SNNTrainingMask

device = 'cuda'
torch.manual_seed(0)

EPOCHS = 2000
TIMESTEPS = 50
lr = 0.01 # LearningRate
THRESHOLD = 0.5

# =======================
# Rete ANN 2→32→1 con attivazioni (ReLU→Sigmoid)
# =======================
class SimpleANN(torch.nn.Module):
    def __init__(self, actFunction:str):
        super().__init__()
        self.fc1 = torch.nn.Linear(2, 32)
        self.fc2 = torch.nn.Linear(32, 1)

        if actFunction == 'sigmoid':
            self.act1 = torch.nn.Sigmoid()
            self.act2 = torch.nn.Sigmoid()
        elif actFunction == 'relu':
            self.act1 = torch.nn.ReLU()
            self.act2 = torch.nn.ReLU()
        elif actFunction == 'tanh':
            self.act1 = torch.nn.Tanh()
            self.act2 = torch.nn.Tanh()
        elif actFunction == 'mixed':
            self.act1 = torch.nn.ReLU()
            self.act2 = torch.nn.Sigmoid()
    
    def forward(self, x):
        a1 = self.act1(self.fc1(x))
        a2 = self.act2(self.fc2(a1))
        return [a1, a2]

from torch.utils.data import DataLoader, TensorDataset

# =======================
# Dataset XOR con shuffle
# =======================
X = torch.tensor([[0.,0.],[0.,1.],[1.,0.],[1.,1.]])
y = torch.tensor([0.,1.,1.,0.])

dataset = TensorDataset(X, y)
dataloader = DataLoader(dataset, batch_size=1, shuffle=True)

# =======================
# Test con funzione XOR
# =======================

# Sigmoid NN
print('Sigmoid')
model = SimpleANN('sigmoid').to(device)
trainer = SNNTrainingMask(model, device, timesteps=TIMESTEPS, lr=lr)
history, accuracy_history = trainer.train(dataloader, epochs=EPOCHS, reward_mode='pr', training_inputs=X, training_outputs=y)
plot_system.show_loss_plot(history, accuracy_history)
print()
p = model(X.to(device))
print("Final predictions:", (p[-1] > THRESHOLD).float().squeeze().tolist())

# ReLu NN
print('ReLu')
model = SimpleANN('relu').to(device)
trainer = SNNTrainingMask(model, device, timesteps=TIMESTEPS, lr=lr)
history, accuracy_history = trainer.train(dataloader, epochs=EPOCHS, reward_mode='pr', training_inputs=X, training_outputs=y)
plot_system.show_loss_plot(history, accuracy_history)
print()
p = model(X.to(device))
print("Final predictions:", (p[-1] > THRESHOLD).float().squeeze().tolist())

# Tanh NN
print('Tanh')
model = SimpleANN('tanh').to(device)
trainer = SNNTrainingMask(model, device, timesteps=TIMESTEPS, lr=lr)
history, accuracy_history = trainer.train(dataloader, epochs=EPOCHS, reward_mode='pr', training_inputs=X, training_outputs=y)
plot_system.show_loss_plot(history, accuracy_history)
print()
p = model(X.to(device))
print("Final predictions:", (p[-1] > THRESHOLD).float().squeeze().tolist())

# Mixed Relu+Sigmoid NN
print('Mixed')
model = SimpleANN('mixed').to(device)
trainer = SNNTrainingMask(model, device, timesteps=TIMESTEPS, lr=lr)
history, accuracy_history = trainer.train(dataloader, epochs=EPOCHS, reward_mode='pr', training_inputs=X, training_outputs=y)
plot_system.show_loss_plot(history, accuracy_history)
print()
p = model(X.to(device))
print("Final predictions:", (p[-1] > THRESHOLD).float().squeeze().tolist())