import torch
import torch.nn as nn
from .quantizer import ResidualProductScalerQuantizer

class MLPVQAutoEncoder(nn.Module):
    def __init__(self, input_dim, hidden_dim=512, latent_dim=192,
                 sub_dim=64, n_embeddings=1024, beta=0.25,
                 num_quantizers=2, sq_hidden_dim=64, freeze_vq=True):
        """
        n_embeddings: Codebook 的大小 (即有几个 vector)
        beta: VQ loss 中的 commitment cost，通常设置为 0.25
        """
        super().__init__()

        self.g_a = nn.Sequential(
            nn.Linear(input_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, latent_dim)
        )

        self.g_s = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, input_dim)
        )

        self.vq = ResidualProductScalerQuantizer(n_embed=n_embeddings,
                                           channel_dim=latent_dim,
                                           sub_dim=sub_dim,
                                           beta=beta,
                                           num_quantizers=num_quantizers,
                                           sq_hidden_dim=sq_hidden_dim,
                                           freeze_vq=freeze_vq)

    def forward(self, x, n_quantizers=None, use_sq=True):

        y = self.g_a(x)

        y_vq_in = y.permute(0, 2, 1).unsqueeze(-1)

        y_q_out, vq_loss, vq_info = self.vq(y_vq_in,
                                            n_quantizers=n_quantizers,
                                            use_sq=use_sq)

        y_q = y_q_out.squeeze(-1).permute(0, 2, 1)

        x_hat = self.g_s(y_q)

        total_bits = vq_info[3]["total_bit"]

        return {
            "x_hat": x_hat,
            "vq_loss": vq_loss,
            "y_q": y_q,
            "vq_info": vq_info,
            "total_bits": total_bits,
        }
