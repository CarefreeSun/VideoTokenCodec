import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
import numpy as np

class EmbeddingEMA(nn.Module):

    def __init__(self, num_tokens, codebook_dim, decay=0.995, eps=1e-5):
        super().__init__()
        self.decay = decay
        self.eps = eps

        weight = torch.randn(num_tokens, codebook_dim) * 0.02
        self.weight = nn.Parameter(weight, requires_grad=False)
        self.cluster_size = nn.Parameter(torch.zeros(num_tokens), requires_grad=False)
        self.embed_avg = nn.Parameter(weight.clone(), requires_grad=False)
        self.update = True

    def forward(self, embed_id):
        return F.embedding(embed_id, self.weight)

    def cluster_size_ema_update(self, new_cluster_size):
        self.cluster_size.data.mul_(self.decay).add_(new_cluster_size, alpha=1 - self.decay)

    def embed_avg_ema_update(self, new_embed_avg):
        self.embed_avg.data.mul_(self.decay).add_(new_embed_avg, alpha=1 - self.decay)

    def weight_update(self, num_tokens, z_flattened, min_distances):
        n = self.cluster_size.sum()
        smoothed_cluster_size = (
                (self.cluster_size + self.eps) / (n + num_tokens * self.eps) * n
            )

        embed_normalized = self.embed_avg / smoothed_cluster_size.unsqueeze(1)
        self.weight.data.copy_(embed_normalized)

        if self.training:
            batch_size = z_flattened.shape[0]

            expected_usage = batch_size / num_tokens
            dynamic_threshold = expected_usage * 0.05

            threshold = max(0.01, dynamic_threshold)

            dead_indices = (self.cluster_size < threshold).nonzero(as_tuple=False).squeeze(-1)

            if len(dead_indices) > 0:
                num_dead = len(dead_indices)
                num_samples = min(num_dead, batch_size)

                _, furthest_indices = torch.topk(min_distances, k=num_samples, largest=True)
                sampled_vectors = z_flattened[furthest_indices].detach()

                if num_samples < num_dead:
                    sampled_vectors = sampled_vectors.repeat((num_dead // num_samples) + 1, 1)[:num_dead]

                self.weight.data[dead_indices] = sampled_vectors

                reset_usage = max(1.0, expected_usage)
                self.cluster_size.data[dead_indices] = reset_usage
                self.embed_avg.data[dead_indices] = sampled_vectors.clone() * reset_usage
