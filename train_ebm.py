import torch
import torch.optim as optim

from helper_lib.data_loader import get_cifar10_loader_normalized
from helper_lib.model import get_model
from helper_lib.trainer import train_energy
from helper_lib.generator import generate_energy_samples
from helper_lib.utils import save_model

device = (
    torch.device('mps') if torch.backends.mps.is_available()
    else torch.device('cuda') if torch.cuda.is_available()
    else torch.device('cpu')
)
print(f"Using device: {device}")

train_loader = get_cifar10_loader_normalized('./data', batch_size=128)

model = get_model("EBM")
model.to(device)

optimizer = optim.Adam(model.parameters(), lr=0.0001, betas=(0.0, 0.999))

trained_model = train_energy(
    model,
    train_loader,
    optimizer,
    device=device,
    epochs=30,
    alpha=0.1,
    steps=60,
    step_size=10,
    noise=0.005
)

generate_energy_samples(trained_model, device, num_samples=10)

save_model(trained_model, 'energy_model.pth')
print("Energy model saved to energy_model.pth")
