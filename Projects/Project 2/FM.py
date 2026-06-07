import torch
import torch.nn as nn
import torch.nn.functional as F
from ResUNet import ConditionalUnet
from tqdm import tqdm

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class ConditionalFM(nn.Module):
    def __init__(self, modelconfig):
        super().__init__()
        self.modelconfig = modelconfig
        self.loss_fn = nn.MSELoss()
        self.network = ConditionalUnet(
            self.modelconfig.num_channels,
            self.modelconfig.num_feat,
            self.modelconfig.num_classes,
            self.modelconfig.input_dim,
        )

    def forward(self, images, conditions):
        # ==================================================== #
        # YOUR CODE HERE:
        #   Complete the training forward process based on the
        #   given training algorithm.
        #   Inputs:
        #       images: real images from the dataset, with size (B,1,28,28).
        #       conditions: condition labels, with size (B). You should
        #                   convert it to one-hot encoded labels with size (B,10)
        #                   before making it as the input of the denoising network.
        #   Outputs:
        #       noise_loss: loss computed by the self.loss_fn function.  


        B = images.shape[0]
        x_1 = images
        x_0 = torch.randn_like(x_1)
        t = torch.rand(B, 1, device=images.device)
        x_t = (1 - t.view(B, 1, 1, 1)) * x_0 + t.view(B, 1, 1, 1) * x_1
        target_velocity = x_1 - x_0

        conditions = F.one_hot(conditions.to(images.device).long(), num_classes=self.modelconfig.num_classes).float()
        mask = torch.rand(B, device=images.device) < self.modelconfig.mask_p
        conditions[mask] = self.modelconfig.condition_mask_value

        pred_velocity = self.network(x_t, t, conditions)
        loss = self.loss_fn(pred_velocity, target_velocity)



        # ==================================================== #
        return loss

    def sample(self, conditions, omega):
        # ==================================================== #
        # YOUR CODE HERE:
        #   Complete the training forward process based on the
        #   given sampling algorithm.
        #   Inputs:
        #       conditions: condition labels, with size (B). You should
        #                   convert it to one-hot encoded labels with size (B,10)
        #                   before making it as the input of the denoising network.
        #       omega: conditional guidance weight.
        #   Outputs:
        #       generated_images  


        T = self.modelconfig.T
        model_device = next(self.parameters()).device
        B = conditions.shape[0]
        x = torch.randn(
            B,
            self.modelconfig.num_channels,
            self.modelconfig.input_dim,
            self.modelconfig.input_dim,
            device=model_device
        )
        conditions = conditions.to(model_device)
        conditions = F.one_hot(conditions.long(), num_classes=self.modelconfig.num_classes).float()
        empty_conditions = torch.ones_like(conditions) * self.modelconfig.condition_mask_value
        dt = 1 / T

        with torch.no_grad():
            for k in range(T):
                t = torch.full((B, 1), k * dt, device=model_device)
                velocity_cond = self.network(x, t, conditions)
                velocity_uncond = self.network(x, t, empty_conditions)
                guided_velocity = (1 + omega) * velocity_cond - omega * velocity_uncond
                x = x + dt * guided_velocity


        # ==================================================== #
        generated_images = (x * 0.3081 + 0.1307).clamp(0, 1)
        return generated_images
