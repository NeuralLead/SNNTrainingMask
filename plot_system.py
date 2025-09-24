import matplotlib.pyplot as plt

# Visualizza l'andamento del loss
'''def show_loss_plot(history, accuracy_history):
    plt.figure(figsize=(8,5))
    plt.plot(history, label="Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss medio")
    plt.title("Andamento del training loss")
    plt.legend()
    plt.grid(True)
    plt.show()
'''
def show_loss_plot(loss_history, accuracy_history):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))  # 1 riga, 2 colonne

    # Loss plot (left)
    axes[0].plot(loss_history, label="Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Average Loss")
    axes[0].set_title("Training Loss Trend")
    axes[0].legend()
    axes[0].grid(True)

    # Accuracy plot (right)
    axes[1].plot(accuracy_history, label="Accuracy", color="orange")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].set_title("Training Accuracy Trend")
    axes[1].legend()
    axes[1].grid(True)

    plt.tight_layout()
    plt.show()