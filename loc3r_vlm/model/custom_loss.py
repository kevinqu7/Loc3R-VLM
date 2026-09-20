"""Auxiliary BEV losses. LayoutReconstruction* supervises visual tokens;
Situation* supervises the position/orientation tokens. Each forward returns
{"loss", ...logging metrics}."""

import math
from typing import Optional, Dict

import torch
import torch.nn as nn
import torch.nn.functional as F

from loc3r_vlm.utils import rank0_print


class SituationPositionGaussianNLL(nn.Module):
    """
    Diagonal 2D Gaussian NLL loss for (x, z) with stable scale parameterization.

    pred[..., :2] = mu_x, mu_z
    pred[..., 2:] = unconstrained scale parameters -> σ = softplus(raw) + sigma_floor
    target_pose[..., :2] = x, z  (cos/sin ignored)
    """

    def __init__(self, config):
        super().__init__()
        # Minimum standard deviation to avoid σ -> 0 and exploding grads.
        self.sigma_floor: float = float(
            getattr(config, "situation_gauss_min_sigma_m", 0.4)
        )
        # Optional extra regularization on σ (usually keep 0.0).
        self.reg_tr: float = float(getattr(config, "situation_gauss_reg_tr", 0.0))

    def forward(
        self,
        pred: torch.Tensor,  # (..., 4) -> μx, μz, raw_scale_x, raw_scale_z
        target_pose: torch.Tensor,  # (..., 4) = (x, z, cos, sin) — uses only x,z
    ) -> Dict[str, torch.Tensor]:

        # Validate shapes
        if pred.shape[:-1] != target_pose.shape[:-1]:
            raise ValueError(
                f"pred and target_pose batch dims must match: {pred.shape} vs {target_pose.shape}"
            )
        if pred.shape[-1] != 4:
            raise ValueError(
                f"pred last dim must be 4 = [mu_x, mu_z, raw_x, raw_z], got {pred.shape[-1]}"
            )

        # Split prediction and target
        mu = pred[..., :2]  # (..., 2)
        scale_raw = pred[..., 2:]  # (..., 2), unconstrained
        # Positive σ with a floor; smooth grads (no hard clamp)
        sigma = F.softplus(scale_raw) + self.sigma_floor  # (..., 2)
        log_sigma = sigma.log()  # (..., 2)
        xz_gt = target_pose[..., :2]  # (..., 2)

        # Negative log-likelihood (diagonal Gaussian)
        diff = xz_gt - mu  # (..., 2)
        quad = (diff.pow(2) / sigma.pow(2)).sum(dim=-1)  # (...)
        log_det = 2.0 * log_sigma.sum(dim=-1)  # (...)
        nll = 0.5 * (quad + log_det)  # (...)

        # Optional regularization to discourage large sigmas
        if self.reg_tr > 0:
            nll = nll + self.reg_tr * sigma.sum(dim=-1)

        loss = nll.mean()

        # Metrics for logging
        with torch.no_grad():
            pos_l2 = diff.norm(dim=-1).mean()
            sigma_x = sigma[..., 0].mean()
            sigma_z = sigma[..., 1].mean()

        return {
            "loss": loss,
            "position_error_m": pos_l2.detach(),
            "sigma_x": sigma_x.detach(),
            "sigma_z": sigma_z.detach(),
        }


class SituationOrientationClassificationLoss(nn.Module):
    """
    Orientation (yaw) classification with soft circular targets.

    Expects logits over `num_bins` uniform yaw bins; targets are a wrapped Gaussian
    around the ground-truth yaw (from cos/sin).

    situation_orientation_sigma is given in BIN UNITS (1.0 -> spread of ~1 bin) and converted
    to radians internally using 2*pi/num_bins.
    """

    def __init__(self, config):
        super().__init__()
        self.num_bins = config.situation_orientation_num_bins
        self.sigma_bins = config.situation_orientation_sigma

        self.kl_loss = nn.KLDivLoss(reduction="batchmean")

        # Precompute bin centers in radians over [-pi, pi)
        bin_width = 2 * math.pi / self.num_bins
        centers = (
            -math.pi
            + (torch.arange(self.num_bins, dtype=torch.float32) + 0.5) * bin_width
        )
        self.register_buffer("bin_centers", centers)  # shape: [num_bins]

    @staticmethod
    def _wrap_angle(angle: torch.Tensor) -> torch.Tensor:
        """Wrap angles to [-pi, pi] in a differentiable way."""
        # Using atan2(sin, cos) for stable wrapping
        return torch.atan2(torch.sin(angle), torch.cos(angle))

    def _soft_targets_from_yaw(self, yaw: torch.Tensor) -> torch.Tensor:
        """Create wrapped-Gaussian soft targets around yaw.

        Args:
            yaw: tensor of shape (...), radians in [-pi, pi].

        Returns:
            Tensor of shape (..., num_bins), probabilities summing to 1 along last dim.
        """
        # Convert sigma from bins to radians
        sigma_rad = max(self.sigma_bins, 1e-8) * (2 * math.pi / self.num_bins)
        # Compute angular difference to each bin center with wrapping
        # yaw[..., None] broadcasts against [num_bins]
        diff = self._wrap_angle(yaw[..., None] - self.bin_centers)
        gauss = torch.exp(-0.5 * (diff / sigma_rad) ** 2)
        # Normalize to a proper distribution
        targets = gauss / (gauss.sum(dim=-1, keepdim=True) + 1e-8)
        return targets

    def forward(
        self,
        pred: torch.Tensor,  # [..., num_bins] logits
        target_pose: torch.Tensor,  # [..., 4] = (x, y|z, cos, sin)
    ) -> Dict[str, torch.Tensor]:
        """Compute KL loss between predicted logits and soft circular targets.

        Returns a dict with: loss, pred_bin, gt_bin, pred_softbins, gt_softbins.
        """
        if pred.shape[:-1] != target_pose.shape[:-1]:
            raise ValueError(
                f"pred and target_pose batch dims must match: {pred.shape} vs {target_pose.shape}"
            )
        if pred.shape[-1] != self.num_bins:
            raise ValueError(
                f"pred last dim must equal num_bins={self.num_bins}, got {pred.shape[-1]}"
            )

        # Recover yaw from cos/sin
        cos_yaw = target_pose[..., 2]
        sin_yaw = target_pose[..., 3]
        yaw = torch.atan2(sin_yaw, cos_yaw)  # (...)

        # Build soft targets
        targets = self._soft_targets_from_yaw(yaw)  # (..., num_bins)

        # KL loss: input must be log-probabilities
        log_preds = F.log_softmax(pred, dim=-1)
        loss = self.kl_loss(log_preds, targets)

        # Metrics
        pred_bin = torch.argmax(pred, dim=-1)  # (...)
        # Nearest bin to GT (smallest wrapped angle)
        diff = self._wrap_angle(yaw[..., None] - self.bin_centers)
        gt_bin = torch.argmin(diff.abs(), dim=-1)
        pred_softbins = log_preds.exp()

        return {
            "loss": loss,
            "pred_bin": pred_bin.detach(),
            "gt_bin": gt_bin.detach(),
            "pred_softbins": pred_softbins.detach(),
            "gt_softbins": targets.detach(),
        }


class LayoutReconstructionGaussianNLLLoss(nn.Module):
    """
    Continuous BEV location loss for per-token predictions.

    pred: [T, 4] => [mu_x, mu_z, raw_scale_x, raw_scale_z]  (raw, unconstrained)
    target['valid_token_mask']: [T] bool
    target['bev_coords_gt']: [T, 2] metric (x, z) coordinates

    σ is parameterized as softplus(raw) + sigma_floor for stability.
    """

    def __init__(self, config):
        super().__init__()
        self.sigma_floor = float(getattr(config, "situation_gauss_min_sigma_m", 0.4))
        self.reg_tr = float(getattr(config, "situation_gauss_reg_tr", 0.0))

    def forward(
        self, pred: torch.Tensor, target: Dict[str, torch.Tensor]
    ) -> Optional[Dict[str, torch.Tensor]]:
        """Returns None if no token has ground truth."""
        # Validate last dimension
        if pred.shape[-1] != 4:
            raise ValueError(
                f"pred last dim must be 4 = [mu_x, mu_z, raw_x, raw_z], got {pred.shape[-1]}"
            )

        T = pred.shape[0]
        valid_mask = target["valid_token_mask"][:T]
        preds = pred[valid_mask]
        if preds.numel() == 0:
            rank0_print("no valid BEV layout target tokens")
            return None

        xz_gt = target["bev_coords_gt"][:T][valid_mask]

        # Split prediction and compute stable sigma/log_sigma
        mu = preds[..., :2]  # [N, 2]
        scale_raw = preds[..., 2:]  # [N, 2], unconstrained
        sigma = F.softplus(scale_raw) + self.sigma_floor  # [N, 2], strictly > 0
        log_sigma = sigma.log()  # [N, 2]

        # Diagonal Gaussian NLL on x,z (use the SAME sigma/log_sigma for both terms)
        diff = xz_gt - mu  # [N, 2]
        quad = (diff.pow(2) / sigma.pow(2)).sum(dim=-1)  # [N]
        log_det = 2.0 * log_sigma.sum(dim=-1)  # [N]
        nll = 0.5 * (quad + log_det)  # [N]

        if self.reg_tr > 0:
            nll = nll + self.reg_tr * sigma.sum(dim=-1)

        loss = nll.mean()

        # Metrics (detached)
        with torch.no_grad():
            pos_l2 = diff.norm(dim=-1).mean()
            sigma_x = sigma[..., 0].mean()
            sigma_z = sigma[..., 1].mean()

        return {
            "loss": loss,
            "position_error_m": pos_l2.detach(),
            "layout_sigma_x": sigma_x.detach(),
            "layout_sigma_z": sigma_z.detach(),
        }
