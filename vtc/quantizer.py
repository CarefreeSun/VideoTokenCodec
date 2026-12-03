import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
import numpy as np
import lzma
import struct
import math
from .embedding import EmbeddingEMA
from compressai.entropy_models import EntropyBottleneck, GaussianConditional

class SimpleEntropyCoder:
    def __init__(self, compression_level=9):
        self.compression_level = compression_level

    def encode(self, indices_dict):
        vq_indices = indices_dict["vq_indices"]
        sq_indices = indices_dict["sq_indices"]

        vq_np = vq_indices.cpu().numpy().astype(np.uint16)
        vq_bytes = vq_np.tobytes()

        sq_np = sq_indices.cpu().numpy().astype(np.int8)
        sq_bytes = sq_np.tobytes()

        vq_compressed = lzma.compress(vq_bytes, preset=self.compression_level)
        sq_compressed = lzma.compress(sq_bytes, preset=self.compression_level)

        header = struct.pack(">I", len(vq_compressed))
        bitstream = header + vq_compressed + sq_compressed

        return bitstream, len(vq_compressed), len(sq_compressed)

    def decode(self, bitstream, vq_shape, sq_shape):
        vq_comp_len = struct.unpack(">I", bitstream[:4])[0]

        vq_compressed = bitstream[4: 4 + vq_comp_len]
        sq_compressed = bitstream[4 + vq_comp_len:]

        vq_bytes = lzma.decompress(vq_compressed)
        sq_bytes = lzma.decompress(sq_compressed)

        vq_np = np.frombuffer(vq_bytes, dtype=np.uint16).reshape(vq_shape)
        sq_np = np.frombuffer(sq_bytes, dtype=np.int8).reshape(sq_shape)

        vq_indices = torch.from_numpy(vq_np).long()
        sq_indices = torch.from_numpy(sq_np).long()

        return {"vq_indices": vq_indices, "sq_indices": sq_indices}

class ResidualProductScalerQuantizer(nn.Module):
    def __init__(self, n_embed, channel_dim, sub_dim, beta, num_quantizers=4,
                 decay=0.99, eps=1e-5,
                 sq_hidden_dim=None, freeze_vq=False):
        super().__init__()

        self.channel_dim = channel_dim
        self.sub_dim = sub_dim
        self.num_groups = channel_dim // sub_dim
        self.num_tokens = n_embed
        self.beta = beta

        self.num_quantizers = num_quantizers
        self.num_vq_layers = num_quantizers

        self.layers = nn.ModuleList([
            nn.ModuleList([
                EmbeddingEMA(self.num_tokens, self.sub_dim, decay, eps)
                for _ in range(self.num_groups)
            ])
            for _ in range(num_quantizers)
        ])

        self.entropy_coder = SimpleEntropyCoder()
        self.freeze_vq_flag = freeze_vq

        self.sq_encoder = nn.Sequential(
            nn.Conv2d(channel_dim, channel_dim, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(channel_dim, channel_dim, kernel_size=1)
        )

        self.sq_decoder = nn.Sequential(
            nn.Conv2d(channel_dim, channel_dim, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(channel_dim, channel_dim, kernel_size=1)
        )

        self.hyper_dim = max(channel_dim // 4, 4)

        self.hyper_encoder = nn.Sequential(
            nn.Conv2d(channel_dim, self.hyper_dim, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(self.hyper_dim, self.hyper_dim, kernel_size=1)
        )

        self.hyper_decoder = nn.Sequential(
            nn.Conv2d(self.hyper_dim, self.hyper_dim, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(self.hyper_dim, channel_dim, kernel_size=1)
        )

        self.entropy_bottleneck = EntropyBottleneck(channels=self.hyper_dim)
        self.gaussian_conditional = GaussianConditional(None)

    def set_vq_freeze(self, freeze=True):
        self.freeze_vq_flag = freeze
        for layer in self.layers:
            for emb in layer:
                for param in emb.parameters():
                    param.requires_grad = not freeze
        print(f"[*] VQ 层已{'冻结 (Stage 2)' if freeze else '解冻 (Stage 1)'}")

    def forward(self, z, n_quantizers=None, use_sq=True):
        b, c, h, w = z.shape
        z_bhwc = rearrange(z, 'b c h w -> b h w c')

        residual = z_bhwc.clone()
        quantized_out = torch.zeros_like(z_bhwc)

        total_loss = 0.0
        all_encoding_indices = []
        all_encodings = []
        mean_perplexity = 0.0

        num_q = n_quantizers if n_quantizers is not None else self.num_quantizers
        num_vq_to_use = num_q - 1 if use_sq else num_q

        for layer_idx in range(num_vq_to_use):
            layer_embs = self.layers[layer_idx]
            residual_grouped = residual.view(-1, self.num_groups, self.sub_dim)

            z_q_list_layer = []
            encoding_indices_list_layer = []
            encodings_list_layer = []

            for g in range(self.num_groups):
                z_g = residual_grouped[:, g, :]
                emb = layer_embs[g]

                d = z_g.pow(2).sum(dim=1, keepdim=True) +\
                    emb.weight.pow(2).sum(dim=1) - 2 *\
                    torch.einsum('bd,nd->bn', z_g, emb.weight)

                min_distances, encoding_indices = torch.min(d, dim=1)
                z_q_g = emb(encoding_indices)

                encodings = F.one_hot(encoding_indices, self.num_tokens).type(z.dtype)
                avg_probs = torch.mean(encodings, dim=0)
                mean_perplexity += torch.exp(-torch.sum(avg_probs * torch.log(avg_probs + 1e-10))) / (self.num_groups * num_vq_to_use)

                if self.training and emb.update and not self.freeze_vq_flag:
                    encodings_sum = encodings.sum(0)
                    emb.cluster_size_ema_update(encodings_sum)
                    embed_sum = encodings.transpose(0,1) @ z_g
                    emb.embed_avg_ema_update(embed_sum)
                    emb.weight_update(self.num_tokens, z_g, min_distances)

                z_q_list_layer.append(z_q_g)
                encoding_indices_list_layer.append(encoding_indices)
                encodings_list_layer.append(encodings)

            z_q_layer_flattened = torch.stack(z_q_list_layer, dim=1)
            z_q_layer_bhwc = z_q_layer_flattened.view(b, h, w, c)

            if not self.freeze_vq_flag:
                total_loss += self.beta * F.mse_loss(z_q_layer_bhwc.detach(), residual)

            quantized_out = quantized_out + z_q_layer_bhwc
            residual = residual - z_q_layer_bhwc

            layer_indices = torch.stack(encoding_indices_list_layer, dim=1).view(b, h, w, self.num_groups).permute(0, 3, 1, 2)
            all_encoding_indices.append(layer_indices)
            all_encodings.append(torch.stack(encodings_list_layer, dim=1))

        sq_indices_out = torch.tensor(0, device=z.device, dtype=torch.int8)
        z_q_sq_bhwc = torch.zeros_like(residual)

        if use_sq:
            residual_nchw = rearrange(residual, 'b h w c -> b c h w')

            y = self.sq_encoder(residual_nchw)

            z_hyper = self.hyper_encoder(y)

            z_hat, z_likelihoods = self.entropy_bottleneck(z_hyper)

            scales = self.hyper_decoder(z_hat)
            scales = F.softplus(scales) + 1e-4

            y_hat, y_likelihoods = self.gaussian_conditional(y, scales)

            decoded_sq_nchw = self.sq_decoder(y_hat)

            bits_y = -torch.log2(torch.clamp(y_likelihoods, min=1e-9))
            bits_z = -torch.log2(torch.clamp(z_likelihoods, min=1e-9))
            rate_loss = bits_y.mean() + bits_z.mean()

            total_loss = total_loss + rate_loss

            z_q_sq_bhwc = rearrange(decoded_sq_nchw, 'b c h w -> b h w c')

        vq_out = z_bhwc - residual

        vq_out_ste = z_bhwc + (vq_out - z_bhwc).detach()

        if use_sq:
            quantized_out_final = vq_out_ste + z_q_sq_bhwc
        else:
            quantized_out_final = vq_out_ste

        z_q = rearrange(quantized_out_final, 'b h w c -> b c h w')

        if len(all_encoding_indices) > 0:
            all_encoding_indices = torch.stack(all_encoding_indices, dim=0)

        indices_dict = {
            "vq_indices": all_encoding_indices,
            "sq_indices": sq_indices_out
        }

        bitrate_info = {}

        if not self.training:
            bitstream, vq_bytes, _ = self.entropy_coder.encode(indices_dict)

            sq_bytes = 0
            if use_sq:
                try:

                    residual_nchw = rearrange(residual, 'b h w c -> b c h w')
                    z_strings, y_strings = self.compress_sq(residual_nchw)
                    sq_bytes = sum(len(s) for s in z_strings) + sum(len(s) for s in y_strings)
                except Exception as e:

                    sq_bytes = float((bits_y.sum().item() + bits_z.sum().item()) / 8.0)

            vq_bit = vq_bytes * 8
            sq_bit = sq_bytes * 8 if sq_bytes > 0 else 0.0

            bitrate_info = {
                "vq_bytes": vq_bytes,
                "sq_bytes": sq_bytes,
                "vq_bit": vq_bit,
                "sq_bit": sq_bit,
                "total_bit": vq_bit + sq_bit
            }

        bitrate_info["vq_residual"] = residual.detach()

        return z_q, total_loss, (mean_perplexity, all_encodings, indices_dict, bitrate_info)

    def update(self, scale_table=None, force=False):
        if scale_table is None:
            scale_table = torch.exp(torch.linspace(math.log(0.11), math.log(256), 64)).tolist()

        updated = self.entropy_bottleneck.update(force=force)
        updated |= self.gaussian_conditional.update_scale_table(scale_table, force=force)
        return updated

    @torch.no_grad()
    def compress_sq(self, residual_bhwc):
        if residual_bhwc.dim() == 4 and residual_bhwc.shape[-1] == self.channel_dim:
            residual_nchw = rearrange(residual_bhwc, 'b h w c -> b c h w')
        else:
            residual_nchw = residual_bhwc

        y = self.sq_encoder(residual_nchw)
        z = self.hyper_encoder(y)

        z_strings = self.entropy_bottleneck.compress(z)

        z_hat = self.entropy_bottleneck.decompress(z_strings, z.size()[-2:])
        scales = self.hyper_decoder(z_hat)
        scales = F.softplus(scales) + 1e-4

        indexes = self.gaussian_conditional.build_indexes(scales)
        y_strings = self.gaussian_conditional.compress(y, indexes)

        return z_strings, y_strings

    @torch.no_grad()
    def decompress_sq(self, strings, spatial_shape):
        z_strings, y_strings = strings

        z_hat = self.entropy_bottleneck.decompress(z_strings, spatial_shape)

        scales = self.hyper_decoder(z_hat)
        scales = F.softplus(scales) + 1e-4

        indexes = self.gaussian_conditional.build_indexes(scales)
        y_hat = self.gaussian_conditional.decompress(y_strings, indexes, z_hat.dtype)

        decoded_z_hat = self.sq_decoder(y_hat)
        z_hat_bhwc = rearrange(decoded_z_hat, 'b c h w -> b h w c')

        return z_hat_bhwc
