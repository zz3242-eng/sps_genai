import random

import numpy as np
import torch
import torch.nn.functional as F

from helper_lib.model import offset_cosine_diffusion_schedule

def train_model(model, data_loader, criterion, optimizer, device='cpu', epochs=10):
    model.to(device)
    model.train()

    for epoch in range(epochs):
        running_loss = 0.0
        running_correct, running_total = 0, 0

        for inputs, labels in data_loader:
            inputs = inputs.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            _, predicted = torch.max(outputs.data, 1)
            running_correct += (predicted == labels).sum().item()
            running_total += labels.size(0)
            running_loss += loss.item()

        epoch_loss = running_loss / len(data_loader)
        epoch_accuracy = 100 * running_correct / running_total
        print(f"Epoch {epoch+1}/{epochs}: Loss={epoch_loss:.4f}, Accuracy={epoch_accuracy:.2f}%")

    return model

def train_gan(model, data_loader, criterion, optimizer, device='cpu', epochs=10):
    generator, discriminator = model
    optimizer_g, optimizer_d = optimizer
    generator.to(device)
    discriminator.to(device)

    for epoch in range(epochs):
        for real_images, _ in data_loader:
            real_images = real_images.to(device)
            batch_size = real_images.size(0)

            real_labels = torch.ones(batch_size, 1, device=device)
            fake_labels = torch.zeros(batch_size, 1, device=device)

            # === Discriminator ===
            noise = torch.randn(batch_size, 100, device=device)
            fake_images = generator(noise)

            d_real = discriminator(real_images)
            d_fake = discriminator(fake_images.detach())
            d_loss = criterion(d_real, real_labels) + criterion(d_fake, fake_labels)

            optimizer_d.zero_grad()
            d_loss.backward()
            optimizer_d.step()

            # === Generator ===
            d_fake_for_g = discriminator(fake_images)
            g_loss = criterion(d_fake_for_g, real_labels)

            optimizer_g.zero_grad()
            g_loss.backward()
            optimizer_g.step()

        print(f"Epoch {epoch+1}/{epochs} done")

    return generator, discriminator



def langevin_dynamics(model, inp_imgs, steps, step_size, noise_std):
    model.eval()

    for _ in range(steps):
        with torch.no_grad():
            noise = torch.randn_like(inp_imgs) * noise_std
            inp_imgs = (inp_imgs + noise).clamp(-1.0, 1.0)

        inp_imgs.requires_grad_(True)

        energy = model(inp_imgs)
        grads, = torch.autograd.grad(energy, inp_imgs, grad_outputs=torch.ones_like(energy))

        with torch.no_grad():
            grads = grads.clamp(-0.03, 0.03)
            inp_imgs = (inp_imgs - step_size * grads).clamp(-1.0, 1.0)

    return inp_imgs.detach()

class Buffer:
    def __init__(self, model, device, buffer_size=128):
        self.model = model
        self.device = device
        self.buffer_size = buffer_size
        self.examples = [torch.rand((1, 3, 32, 32), device=self.device) * 2 - 1 for _ in range(buffer_size)]

    def sample_new_exmps(self, steps, step_size, noise):
        n_new = np.random.binomial(self.buffer_size, 0.05)

        new_rand_imgs = torch.rand((n_new, 3, 32, 32), device=self.device) * 2 - 1
        old_imgs = torch.cat(random.choices(self.examples, k=self.buffer_size - n_new), dim=0)
        inp_imgs = torch.cat([new_rand_imgs, old_imgs], dim=0)

        new_imgs = langevin_dynamics(self.model, inp_imgs, steps, step_size, noise)

        self.examples = list(torch.split(new_imgs, 1, dim=0)) + self.examples
        self.examples = self.examples[:8192]

        return new_imgs

def train_energy(model, data_loader, optimizer, device='cpu', epochs=10,
                  alpha=0.1, steps=60, step_size=10, noise=0.005):
    model.to(device)
    buffer = Buffer(model, device=device)

    for epoch in range(epochs):
        running_loss = 0.0
        for real_imgs, _ in data_loader:
            real_imgs = real_imgs.to(device)
            real_imgs = real_imgs + torch.randn_like(real_imgs) * noise
            real_imgs = torch.clamp(real_imgs, -1.0, 1.0)

            fake_imgs = buffer.sample_new_exmps(steps=steps, step_size=step_size, noise=noise)

            inp_imgs = torch.cat([real_imgs, fake_imgs], dim=0)
            inp_imgs = inp_imgs.clone().detach().to(device).requires_grad_(False)

            out_scores = model(inp_imgs)
            real_out, fake_out = torch.split(out_scores, [real_imgs.size(0), fake_imgs.size(0)], dim=0)

            cdiv_loss = real_out.mean() - fake_out.mean()
            reg_loss = alpha * (real_out.pow(2).mean() + fake_out.pow(2).mean())
            loss = cdiv_loss + reg_loss

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=0.1)
            optimizer.step()

            running_loss += loss.item()

        epoch_loss = running_loss / len(data_loader)
        print(f"Epoch {epoch+1}/{epochs}: Loss={epoch_loss:.4f}")

    return model



def train_diffusion(model, data_loader, optimizer, device='cpu', epochs=10, ema=0.999):
    model.to(device)
    model.train()

    for epoch in range(epochs):
        running_loss = 0.0
        for images, _ in data_loader:
            images = images.to(device)
            batch_size = images.size(0)

            noises = torch.randn_like(images)
            diffusion_times = torch.rand(batch_size, 1, 1, 1, device=device)
            noise_rates, signal_rates = offset_cosine_diffusion_schedule(diffusion_times)
            noisy_images = signal_rates * images + noise_rates * noises

            pred_noises, pred_images = model.denoise(noisy_images, noise_rates, signal_rates, training=True)
            loss = F.mse_loss(pred_noises, noises)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            with torch.no_grad():
                net_state = model.network.state_dict()
                for name, ema_tensor in model.ema_network.state_dict().items():
                    net_tensor = net_state[name]
                    if ema_tensor.dtype.is_floating_point:
                        ema_tensor.mul_(ema).add_(net_tensor, alpha=1 - ema)
                    else:
                        ema_tensor.copy_(net_tensor)

            running_loss += loss.item()

        epoch_loss = running_loss / len(data_loader)
        print(f"Epoch {epoch+1}/{epochs}: Loss={epoch_loss:.4f}")

    return model



