import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional
from .vq_model import MLPVQAutoEncoder

class TokenPruner(nn.Module):
    def __init__(self, keep_ratio: float, compressor: Optional[nn.Module] = None):
        super().__init__()
        self.keep_ratio = keep_ratio
        self.compressor = compressor

    def get_keep_k(self, total_tokens: int) -> int:
        return max(1, int(round(total_tokens * self.keep_ratio)))

    @staticmethod
    def _batch_zscore(
        scores: torch.Tensor,
        valid_mask: Optional[torch.Tensor] = None,
        eps: float = 1e-8,
    ) -> torch.Tensor:
        """
        对 [B, L] 分数做逐 batch z-score。

        如果 valid_mask 不为 None，则只使用 valid_mask=True 的 token
        估计均值和方差。这样可以避免 outlier 的极大值污染标准化尺度。

        Args:
            scores: [B, L]
            valid_mask: Optional[[B, L]]
            eps: 数值稳定项

        Returns:
            z_scores: [B, L]
        """
        if valid_mask is None:
            mean = scores.mean(dim=1, keepdim=True)
            var = ((scores - mean) ** 2).mean(dim=1, keepdim=True)
            std = torch.sqrt(var + eps)
            return (scores - mean) / (std + eps)

        valid_mask = valid_mask.bool()

        valid_count = valid_mask.sum(dim=1, keepdim=True)
        fallback_mask = torch.ones_like(valid_mask)
        safe_mask = torch.where(valid_count >= 2, valid_mask, fallback_mask)

        mask_float = safe_mask.float()
        count = mask_float.sum(dim=1, keepdim=True).clamp_min(1.0)

        mean = (scores * mask_float).sum(dim=1, keepdim=True) / count
        var = ((scores - mean) ** 2 * mask_float).sum(dim=1, keepdim=True) / count
        std = torch.sqrt(var + eps)

        return (scores - mean) / (std + eps)

    def get_codec_distortion_gap(
        self,
        current_tokens: torch.Tensor,
        prev_kept_tokens: torch.Tensor,
        x_hat: torch.Tensor,
        eps: float = 1e-8,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        计算 Codec-Guided Distortion Gap。

        对当前帧每个 token：

            pruning_degradation = - max cosine(current_token, previous_kept_tokens)

            encoding_degradation = - cosine(current_token, x_hat_token)

            codec_gap = pruning_degradation - encoding_degradation

        Args:
            current_tokens: [B, L, C]
            prev_kept_tokens: [B, K_prev, C]
                前一帧已经保留的 token。
            x_hat: [B, L, C]
                当前帧 token 经过 VQ 编码器得到的重建 token。
            eps:
                cosine similarity 的数值稳定项。

        Returns:
            codec_gap: [B, L]
            pruning_degradation: [B, L]
            encoding_degradation: [B, L]
        """
        B, L, C = current_tokens.shape
        B_prev, K_prev, C_prev = prev_kept_tokens.shape

        assert B == B_prev, f"B mismatch: current B={B}, prev B={B_prev}"
        assert C == C_prev, f"C mismatch: current C={C}, prev C={C_prev}"
        assert K_prev > 0, "prev_kept_tokens must contain at least one token"
        assert x_hat.shape == current_tokens.shape, (
            f"x_hat shape {x_hat.shape} must match current_tokens shape {current_tokens.shape}"
        )

        current_norm = F.normalize(current_tokens, p=2, dim=-1, eps=eps)
        prev_norm = F.normalize(prev_kept_tokens, p=2, dim=-1, eps=eps)

        sim_to_prev = torch.bmm(
            current_norm,
            prev_norm.transpose(1, 2),
        )

        max_prev_sim, _ = sim_to_prev.max(dim=-1)

        pruning_degradation = -max_prev_sim

        encoding_degradation = -F.cosine_similarity(
            current_tokens,
            x_hat,
            dim=-1,
            eps=eps,
        )

        codec_gap = pruning_degradation - encoding_degradation

        return codec_gap, pruning_degradation, encoding_degradation

    def _select_with_outlier_prefix_and_suffix(
        self,
        scores: torch.Tensor,
        is_outlier: torch.Tensor,
        k: int,
        prefix_keep_tokens: int = 0,
        suffix_keep_tokens: int = 0,
    ) -> torch.Tensor:
        """
        选择 token index。

        选择优先级：
        1. outlier token 强制保留
        2. 每帧开头 prefix_keep_tokens 个 token 强制保留
        3. 每帧结尾 suffix_keep_tokens 个 token 强制保留
        4. 剩余 budget 按 scores top-k 选择

        Args:
            scores: [B, L]，越大越应该保留
            is_outlier: [B, L]，True 表示强制保留的 outlier
            k: 每帧最终保留 token 数
            prefix_keep_tokens: 强制保留每帧最开始的 token 数量
            suffix_keep_tokens: 强制保留每帧最后的 token 数量

        Returns:
            topk_indices: [B, k]
        """
        B, L = scores.shape
        device = scores.device

        k = min(max(k, 0), L)
        prefix_keep_tokens = max(0, min(prefix_keep_tokens, L))
        suffix_keep_tokens = max(0, min(suffix_keep_tokens, L))

        if k == 0:
            return torch.empty((B, 0), device=device, dtype=torch.long)

        prefix_mask = torch.zeros(B, L, dtype=torch.bool, device=device)
        if prefix_keep_tokens > 0:
            prefix_mask[:, :prefix_keep_tokens] = True

        suffix_mask = torch.zeros(B, L, dtype=torch.bool, device=device)
        if suffix_keep_tokens > 0:
            suffix_mask[:, L - suffix_keep_tokens:] = True

        forced_mask = is_outlier | prefix_mask | suffix_mask

        all_selected = []

        for b in range(B):
            forced_idx = torch.nonzero(forced_mask[b], as_tuple=False).flatten()

            if forced_idx.numel() >= k:
                forced_scores = scores[b, forced_idx]
                _, local_top = torch.topk(forced_scores, k, dim=0)
                selected = forced_idx[local_top]
            else:
                remaining_budget = k - forced_idx.numel()

                candidate_scores = scores[b].clone()
                candidate_scores[forced_mask[b]] = -float("inf")

                _, extra_idx = torch.topk(candidate_scores, remaining_budget, dim=0)
                selected = torch.cat([forced_idx, extra_idx], dim=0)

            selected, _ = torch.sort(selected)
            all_selected.append(selected)

        topk_indices = torch.stack(all_selected, dim=0)
        return topk_indices

    def ot_based_prune_with_prefilter(
        self,
        current_tokens: torch.Tensor,
        prev_tokens: torch.Tensor,
        codec_gap: Optional[torch.Tensor] = None,
        gamma_vq: float = 1.0,
        epsilon: float = 0.1,
        spatial_weight: float = 0.,
        sinkhorn_iters: int = 5,
        outlier_alpha: float = 1.5,
        target_k: Optional[int] = None,
        prefix_keep_tokens: int = 0,
        suffix_keep_tokens: int = 0,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        带有 outlier prefilter 的 OT 剪枝算法，并融合 codec_gap。

        保留原有 OT 主干：
        1. 计算前一帧 token 到当前帧 token 的 feature cost。
        2. 使用 base_error 检测 outlier token。
        3. outlier token 强制保留。
        4. 当 outlier 数量小于 target_k 时，使用 Sinkhorn OT 得到 OT 分数。
        5. 最后结合 prefix / suffix 强制保留机制进行 top-k 选择。

        新增 codec_gap 融合：

            final_score = zscore(ot_score) + gamma_vq * zscore(codec_gap)

        当 codec_gap is None 时，退化为纯 OT 剪枝。

        Args:
            current_tokens: [B, L, C]
            prev_tokens: [B, L_prev, C]
                OT 主干使用的前一帧 token。
                通常传完整前一帧 token，以保持原 OT 逻辑。
            codec_gap: Optional[[B, L]]
                编码引导差值。
            gamma_vq:
                codec_gap 的融合权重。
                为兼容旧接口，保留参数名 gamma_vq。
            epsilon:
                Sinkhorn 熵正则系数。
            spatial_weight:
                兼容旧接口保留，当前未使用。
            sinkhorn_iters:
                Sinkhorn 迭代次数。
            outlier_alpha:
                outlier 阈值系数。
            target_k:
                当前帧最终保留 token 数。
            prefix_keep_tokens:
                强制保留当前帧前缀 token 数。
            suffix_keep_tokens:
                强制保留当前帧后缀 token 数。

        Returns:
            pruned_tokens: [B, k, C]
            topk_indices: [B, k]
        """
        B, L, C = current_tokens.shape
        L_prev = prev_tokens.shape[1]

        k = target_k if target_k is not None else self.get_keep_k(L)
        k = min(max(k, 0), L)

        if k == 0:
            return (
                torch.empty((B, 0, C), device=current_tokens.device, dtype=current_tokens.dtype),
                torch.empty((B, 0), device=current_tokens.device, dtype=torch.long),
            )

        if k >= L:
            all_indices = torch.arange(L, device=current_tokens.device).unsqueeze(0).expand(B, -1)
            return current_tokens, all_indices

        feature_cost = torch.cdist(prev_tokens, current_tokens) ** 2
        base_error, _ = feature_cost.min(dim=1)

        mean_cost = base_error.mean(dim=1, keepdim=True)
        var_cost = ((base_error - mean_cost) ** 2).mean(dim=1, keepdim=True)
        std_cost = torch.sqrt(var_cost + 1e-8)

        outlier_thresh = mean_cost + outlier_alpha * std_cost
        is_outlier = base_error > outlier_thresh

        num_outliers = is_outlier.sum(dim=1)
        need_ot_mask = num_outliers < k

        ot_score = base_error.clone()

        if need_ot_mask.any():
            total_cost = feature_cost

            cost_scale = total_cost.mean(dim=(1, 2), keepdim=True).detach() + 1e-8
            total_cost = total_cost / cost_scale

            K_matrix = torch.exp(-total_cost / epsilon)

            nu = (~is_outlier).float() / L

            valid_mass = nu.sum(dim=1, keepdim=True)
            valid_mass = torch.clamp(valid_mass, min=1e-5)

            mu = valid_mass.expand(-1, L_prev) / L_prev

            u = torch.ones(
                B,
                L_prev,
                device=current_tokens.device,
                dtype=current_tokens.dtype,
            ) / L_prev

            v = torch.ones(
                B,
                L,
                device=current_tokens.device,
                dtype=current_tokens.dtype,
            ) / L

            for _ in range(sinkhorn_iters):
                u = mu / (torch.bmm(K_matrix, v.unsqueeze(-1)).squeeze(-1) + 1e-8)
                v = nu / (torch.bmm(K_matrix.transpose(1, 2), u.unsqueeze(-1)).squeeze(-1) + 1e-8)

            recon_error = epsilon * torch.log(v + 1e-8)

            ot_error = torch.where(is_outlier, base_error + 10000.0, recon_error)

            mask_expanded = need_ot_mask.unsqueeze(-1).expand_as(ot_score)
            ot_score = torch.where(mask_expanded, ot_error, ot_score)

        if codec_gap is not None:
            assert codec_gap.shape == ot_score.shape, (
                f"codec_gap shape {codec_gap.shape} must match ot_score shape {ot_score.shape}"
            )

            valid_mask = ~is_outlier

            ot_z = self._batch_zscore(
                ot_score,
                valid_mask=valid_mask,
            )

            codec_z = self._batch_zscore(
                codec_gap,
                valid_mask=valid_mask,
            )

            final_score = ot_z + gamma_vq * codec_z

            max_score = final_score.max(dim=1, keepdim=True)[0]
            final_score = torch.where(is_outlier, max_score + 10.0, final_score)
        else:

            final_score = ot_score

        topk_indices = self._select_with_outlier_prefix_and_suffix(
            scores=final_score,
            is_outlier=is_outlier,
            k=k,
            prefix_keep_tokens=prefix_keep_tokens,
            suffix_keep_tokens=suffix_keep_tokens,
        )

        gather_indices = topk_indices.unsqueeze(-1).expand(-1, -1, C)
        pruned_tokens = torch.gather(current_tokens, 1, gather_indices)

        return pruned_tokens, topk_indices

    def norm_prune(
        self,
        x: torch.Tensor,
        target_k: Optional[int] = None,
        norm: float = 2,
        gamma: float = 1.0,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        基于 token norm 的剪枝。

        当前主要用于每个 segment 的段首帧。

        Args:
            x: [B, L, C]
            target_k: 目标保留 token 数
            norm:
                norm >= 0 时使用 torch.norm(x, p=norm)
                norm < 0 时使用 log1p 形式的非线性 norm proxy
            gamma:
                兼容旧接口保留，当前未使用。

        Returns:
            kept_feat: [B, k, C]
            sorted_indices: [B, k]
        """
        B, L, C = x.shape
        k = target_k if target_k is not None else self.get_keep_k(L)
        k = min(max(k, 0), L)

        if k >= L:
            return x, torch.arange(L, device=x.device).unsqueeze(0).expand(B, -1)

        if k == 0:
            return (
                torch.empty((B, 0, C), device=x.device, dtype=x.dtype),
                torch.empty((B, 0), device=x.device, dtype=torch.long),
            )

        if norm < 0:
            alpha = -norm
            token_norms = torch.log1p(alpha * (x ** 2)).sum(dim=-1)
        else:
            token_norms = torch.norm(x, p=norm, dim=-1)

        _, topk_indices = torch.topk(token_norms, k, dim=1)
        sorted_indices, _ = torch.sort(topk_indices, dim=1)

        gather_indices = sorted_indices.unsqueeze(-1).expand(-1, -1, C)
        kept_feat = torch.gather(x, 1, gather_indices)

        return kept_feat, sorted_indices

class OTPrunerWithVQSQ(nn.Module):
    def __init__(
        self,
        feature_dim: int,
        num_tokens: int,
        keep_ratio: float = 0.5,
        compressor: Optional[nn.Module] = None,
    ):
        super().__init__()
        self.C = feature_dim
        self.L = num_tokens

        if compressor is None:
            self.compressor = MLPVQAutoEncoder(input_dim=feature_dim)
        else:
            self.compressor = compressor

        self.pruner = TokenPruner(keep_ratio, self.compressor)
        self.current_bpp = 0.0

    def forward_seg_real_comp(
        self,
        x: torch.Tensor,
        epsilon: float = 0.1,
        spatial_weight: float = 0.,
        sinkhorn_iters: int = 5,
        outlier_alpha: float = 2,
        segment_size: int = 8,
        delta_x: int = 5,
        n_quantizers=None,
        norm: float = 2,
        use_sq: bool = False,
        k_spatial: float = 0.5,
        k_dz: float = 1.5,
        use_compressor: bool = True,
        gamma_vq: float = 1.0,
        prefix_keep_tokens: int = 1,
        suffix_keep_tokens: int = 1,
    ) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor]]:
        """
        分段 OT 剪枝 + 编码引导 token 压缩。

        Args:
            x:
                输入 video token，形状 [B, T, L, C]。
                当前实现要求 B == 1。

            epsilon:
                Sinkhorn OT 熵正则系数。

            spatial_weight:
                兼容旧接口保留，当前未使用。

            sinkhorn_iters:
                Sinkhorn 迭代次数。

            outlier_alpha:
                outlier 阈值系数。

            segment_size:
                segment 长度。
                t % segment_size == 0 的帧视为 segment 段首帧。

            delta_x:
                token budget 重分配量。
                段首帧保留 base_k + (segment_size - 1) * delta_x。
                非段首帧保留 base_k - delta_x。

            n_quantizers:
                传给 VQ compressor 的 quantizer 数量。

            norm:
                段首帧 norm_prune 使用的 norm 类型。

            use_sq:
                传给 compressor 的 use_sq 参数。

            k_spatial:
                兼容旧接口保留，当前未使用。

            k_dz:
                兼容旧接口保留，当前未使用。

            use_compressor:
                True 时：
                1. 非段首帧会先用 compressor 得到当前帧 x_hat；
                2. 计算 codec_gap；
                3. 使用 OT score + gamma_vq * codec_gap score 进行剪枝；
                4. 最终拼接 token 后再次进行真实编码。

                False 时：
                非段首帧退化为纯 OT 剪枝，最终不做真实编码。

            gamma_vq:
                codec_gap 的融合权重。
                为兼容旧代码，参数名仍叫 gamma_vq。

                final_score = zscore(ot_score) + gamma_vq * zscore(codec_gap)

            prefix_keep_tokens:
                仅作用于非 segment 段首帧。
                在 outlier 强制保留后，额外强制保留每帧开头指定数量 token。

            suffix_keep_tokens:
                仅作用于非 segment 段首帧。
                在 outlier 强制保留后，额外强制保留每帧结尾指定数量 token。

        Returns:
            residual:
                compressor 输出中的 vq_residual。
                use_compressor=False 时返回 None。

            x_hat:
                最终保留 token 经过 compressor 后的重建结果。
                use_compressor=False 时返回 final_tokens_b。

            final_indices:
                全局 token index，形状 [1, Total_Tokens]。
        """
        B, T, L, C = x.shape

        assert B == 1, "全局拉平拼接要求 batch size 严格为 1"

        assert C == self.C, f"输入特征维 C={C} 与初始化 feature_dim={self.C} 不一致"
        assert segment_size >= 1, "segment_size must be >= 1"
        assert prefix_keep_tokens >= 0, "prefix_keep_tokens must be >= 0"
        assert suffix_keep_tokens >= 0, "suffix_keep_tokens must be >= 0"

        base_k = self.pruner.get_keep_k(L)

        assert base_k - delta_x >= 1, (
            f"delta_x ({delta_x}) 设置过大，导致非段首帧保留数 <= 0"
        )

        pruned_frames_list = []
        indices_list = []

        for t in range(T):
            real_frame = x[:, t, :, :]
            is_segment_head = (t % segment_size == 0)

            if is_segment_head:
                target_k = base_k + (segment_size - 1) * delta_x
                target_k = min(target_k, L)

                pruned_tokens, kept_idx = self.pruner.norm_prune(
                    real_frame,
                    target_k=target_k,
                    norm=norm,
                )

            else:
                target_k = base_k - delta_x
                target_k = min(target_k, L)

                prev_frame = x[:, t - 1, :, :]

                prev_kept_tokens = pruned_frames_list[-1].unsqueeze(0)

                codec_gap = None

                if use_compressor:

                    with torch.no_grad():
                        comp_step = self.compressor(
                            real_frame,
                            n_quantizers=n_quantizers,
                            use_sq=use_sq,
                        )
                        real_frame_hat = comp_step["x_hat"]

                        codec_gap, _, _ = self.pruner.get_codec_distortion_gap(
                            current_tokens=real_frame,
                            prev_kept_tokens=prev_kept_tokens,
                            x_hat=real_frame_hat,
                        )

                pruned_tokens, kept_idx = self.pruner.ot_based_prune_with_prefilter(
                    current_tokens=real_frame,
                    prev_tokens=prev_frame,
                    codec_gap=codec_gap,
                    gamma_vq=gamma_vq,
                    epsilon=epsilon,
                    spatial_weight=spatial_weight,
                    sinkhorn_iters=sinkhorn_iters,
                    outlier_alpha=outlier_alpha,
                    target_k=target_k,
                    prefix_keep_tokens=prefix_keep_tokens,
                    suffix_keep_tokens=suffix_keep_tokens,
                )

            pruned_tokens_sq = pruned_tokens.squeeze(0)
            kept_idx_sq = kept_idx.squeeze(0)
            global_idx = kept_idx_sq + t * L

            pruned_frames_list.append(pruned_tokens_sq)
            indices_list.append(global_idx)

        final_tokens = torch.cat(pruned_frames_list, dim=0)
        final_indices = torch.cat(indices_list, dim=0)
        final_tokens_b = final_tokens.unsqueeze(0)

        if not use_compressor:
            self.current_bpp = 0.0
            return None, final_tokens_b, final_indices.unsqueeze(0)

        comp_out = self.compressor(
            final_tokens_b,
            n_quantizers=n_quantizers,
            use_sq=use_sq,
        )

        x_hat = comp_out["x_hat"]

        total_bits = comp_out["total_bits"]
        bpp = total_bits / (T * 384 * 384)
        self.current_bpp = bpp

        residual = comp_out["vq_info"][3]["vq_residual"]

        return residual, x_hat, final_indices.unsqueeze(0)
