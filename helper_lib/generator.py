import torch
import matplotlib.pyplot as plt
from torchvision.utils import make_grid

from helper_lib.trainer import langevin_dynamics

def generate_gan_samples(model, device, num_samples=10):
    generator = model
    generator.eval()
    with torch.no_grad():
        noise = torch.randn(num_samples, 100, device=device)
        images = generator(noise)

    grid = make_grid(images, normalize=True)
    plt.imshow(grid.permute(1, 2, 0).cpu())
    plt.axis('off')
    plt.show()


def generate_energy_samples(model, device, num_samples=10, steps=256, step_size=10.0, noise_std=0.01):
    model.eval()
    init_imgs = torch.rand((num_samples, 3, 32, 32), device=device) * 2 - 1

    images = langevin_dynamics(model, init_imgs, steps, step_size, noise_std)

    grid = make_grid(images, normalize=True)
    plt.imshow(grid.permute(1, 2, 0).cpu())
    plt.axis('off')
    plt.show()


def generate_diffusion_samples(model, device, num_samples=10, diffusion_steps=20):
    model.eval()
    with torch.no_grad():
        images = model.generate(num_samples, diffusion_steps, device)

    grid = make_grid(images, normalize=True)
    plt.imshow(grid.permute(1, 2, 0).cpu())
    plt.axis('off')
    plt.show()




