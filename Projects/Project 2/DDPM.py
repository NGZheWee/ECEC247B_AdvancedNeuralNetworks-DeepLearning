import torch
import torch.nn as nn
import torch.nn.functional as F
from ResUNet import ConditionalUnet
from tqdm import tqdm

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class ConditionalDDPM(nn.Module):
    def __init__(self, modelconfig):
        super().__init__()
        self.modelconfig = modelconfig
        self.loss_fn = nn.MSELoss()
        self.network = ConditionalUnet(
            self.modelconfig.num_channels, 
            self.modelconfig.num_feat, 
            self.modelconfig.num_classes, 
            self.modelconfig.input_dim
        )

    def scheduler(self, t_s):
        beta_1, beta_T, T = self.modelconfig.beta_1, self.modelconfig.beta_T, self.modelconfig.T
        # ==================================================== #
        # YOUR CODE HERE:
        #   Inputs:
        #       t_s: the input time steps, with shape (B,1).
        #   Outputs:
        #       one dictionary containing the variance schedule
        #       $\beta_t$ along with other potentially useful constants.

        t_shape = t_s.shape
        t_s = t_s.long().view(-1)
        beta_schedule = torch.linspace(beta_1, beta_T, T, device=t_s.device)
        alpha_schedule = 1 - beta_schedule
        alpha_bar_schedule = torch.cumprod(alpha_schedule, dim=0)

        t_index = t_s - 1
        beta_t = beta_schedule[t_index].view(t_shape)
        alpha_t = alpha_schedule[t_index].view(t_shape)
        alpha_t_bar = alpha_bar_schedule[t_index].view(t_shape)
        sqrt_beta_t = torch.sqrt(beta_t)
        sqrt_alpha_bar = torch.sqrt(alpha_t_bar)
        oneover_sqrt_alpha = 1 / torch.sqrt(alpha_t)
        sqrt_oneminus_alpha_bar = torch.sqrt(1 - alpha_t_bar)

        # ==================================================== #
        return {
            'beta_t': beta_t,
            'sqrt_beta_t': sqrt_beta_t,
            'alpha_t': alpha_t,
            'sqrt_alpha_bar': sqrt_alpha_bar,
            'oneover_sqrt_alpha': oneover_sqrt_alpha,
            'alpha_t_bar': alpha_t_bar,
            'sqrt_oneminus_alpha_bar': sqrt_oneminus_alpha_bar
        }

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
        T = self.modelconfig.T
        t_s = torch.randint(1, T + 1, (B, 1), device=images.device)
        schedule_dict = self.scheduler(t_s)

        noise = torch.randn_like(images)
        sqrt_alpha_bar = schedule_dict['sqrt_alpha_bar'].view(B, 1, 1, 1)
        sqrt_oneminus_alpha_bar = schedule_dict['sqrt_oneminus_alpha_bar'].view(B, 1, 1, 1)
        X_t = sqrt_alpha_bar * images + sqrt_oneminus_alpha_bar * noise

        conditions = F.one_hot(conditions.to(images.device).long(), num_classes=self.modelconfig.num_classes).float()
        mask = torch.rand(B, device=images.device) < self.modelconfig.mask_p
        conditions[mask] = self.modelconfig.condition_mask_value

        t_input = t_s.float() / T
        noise_pred = self.network(X_t, t_input, conditions)
        noise_loss = self.loss_fn(noise_pred, noise)



        # ==================================================== #
        return noise_loss

    def sample(self, conditions, omega):
        T = self.modelconfig.T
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


        model_device = next(self.parameters()).device
        B = conditions.shape[0]
        X_t = torch.randn(
            B,
            self.modelconfig.num_channels,
            self.modelconfig.input_dim,
            self.modelconfig.input_dim,
            device=model_device
        )
        conditions = conditions.to(model_device)
        conditions = F.one_hot(conditions.long(), num_classes=self.modelconfig.num_classes).float()
        empty_conditions = torch.ones_like(conditions) * self.modelconfig.condition_mask_value

        with torch.no_grad():
            for t in range(T, 0, -1):
                t_s = torch.full((B, 1), t, device=model_device)
                schedule_dict = self.scheduler(t_s)
                z = torch.randn_like(X_t) if t > 1 else torch.zeros_like(X_t)

                t_input = t_s.float() / T
                noise_cond = self.network(X_t, t_input, conditions)
                noise_uncond = self.network(X_t, t_input, empty_conditions)
                noise_pred = (1 + omega) * noise_cond - omega * noise_uncond

                alpha_t = schedule_dict['alpha_t'].view(B, 1, 1, 1)
                sqrt_beta_t = schedule_dict['sqrt_beta_t'].view(B, 1, 1, 1)
                oneover_sqrt_alpha = schedule_dict['oneover_sqrt_alpha'].view(B, 1, 1, 1)
                sqrt_oneminus_alpha_bar = schedule_dict['sqrt_oneminus_alpha_bar'].view(B, 1, 1, 1)
                X_t = oneover_sqrt_alpha * (
                    X_t - (1 - alpha_t) / sqrt_oneminus_alpha_bar * noise_pred
                ) + sqrt_beta_t * z


        # ==================================================== #
        generated_images = (X_t * 0.3081 + 0.1307).clamp(0,1)
        return generated_images
