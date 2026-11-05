import torch
import torch.optim as optim

from helper_lib.data_loader import get_cifar10_loader_normalized
from helper_lib.model import get_model
from helper_lib.trainer import train_diffusion
from helper_lib.generator import generate_diffusion_samples
from helper_lib.utils import save_model

device = (
    torch.device('mps') if torch.backends.mps.is_available()
    else torch.device('cuda') if torch.cuda.is_available()
    else torch.device('cpu')
)
print(f"Using device: {device}")

train_loader = get_cifar10_loader_normalized('./data', batch_size=128)

model = get_model("Diffusion")
model.to(device)

optimizer = optim.Adam(model.network.parameters(), lr=1e-3)

trained_model = train_diffusion(
    model,
    train_loader,
    optimizer,
    device=device,
    epochs=50,
    ema=0.999
)

generate_diffusion_samples(trained_model, device, num_samples=10, diffusion_steps=20)

save_model(trained_model, 'diffusion_model.pth')
print("Diffusion model saved to diffusion_model.pth")
