import torch
import torch.nn as nn
import math
import torch.nn.functional as F


class video_3d_llm_fusion_block(nn.Module):
    def __init__(self, patch_size=14, latent_dim=3584, temperature=10000):
        """
        Args:
            patch_size (int): patch side length (H and W must both be divisible by it).
            latent_dim (int): target dimension of the visual features and the encoding.
            temperature (int): temperature of the sinusoidal encoding.
        """
        super(video_3d_llm_fusion_block, self).__init__()
        self.patch_size = patch_size
        self.latent_dim = latent_dim
        self.temperature = temperature

    def sinusoidal_3d_encoding(self, coords, embedding_dim):
        """Sinusoidal positional encoding of 3D coordinates, tolerating an
        embedding_dim that is not divisible by 3.

        Args:
            coords (torch.Tensor): coordinates, shape [B, N, 3].
            embedding_dim (int): target dimension of the encoding (e.g. 3584).

        Returns:
            torch.Tensor: the encoding, shape [B, N, embedding_dim].
        """
        B, N, _ = coords.shape

        # Base number of features per coordinate axis (floor division).
        num_feats = embedding_dim // 3
        if num_feats == 0:  # too few dimensions to split across the three axes
            print("Warning: embedding_dim is too small for sinusoidal 3D encoding.")
            return torch.zeros(
                (B, N, embedding_dim), dtype=coords.dtype, device=coords.device
            )

        # At least one sin/cos pair per axis is needed.
        num_sin_cos_pairs = num_feats // 2
        if num_sin_cos_pairs == 0:
            print(
                "Warning: num_feats per dimension is less than 2, cannot perform sin/cos encoding properly."
            )
            return torch.zeros(
                (B, N, embedding_dim), dtype=coords.dtype, device=coords.device
            )

        # Frequencies, one per sin/cos pair.
        dim_t = torch.arange(
            num_sin_cos_pairs, dtype=torch.float32, device=coords.device
        )
        dim_t = self.temperature ** (2 * dim_t / num_sin_cos_pairs)  # [num_feats/2]

        # Coordinates over frequencies: [B, N, 3, num_feats/2]
        pos_input = coords.unsqueeze(-1) / dim_t

        # Interleave sin and cos: [B, N, 3, num_feats/2, 2] -> [B, N, 3, num_feats]
        pos_emb_pairs = torch.stack((pos_input.sin(), pos_input.cos()), dim=4).flatten(
            3
        )

        # Concatenate the x, y and z encodings.
        pos = pos_emb_pairs.flatten(2)  # [B, N, 3 * num_feats]
        calculated_dim = pos.shape[-1]

        # Pad up to embedding_dim, since 3 * num_feats may fall short of it.
        final_emb = torch.zeros(
            (B, N, embedding_dim), dtype=coords.dtype, device=coords.device
        )
        final_emb[:, :, :calculated_dim] = pos

        return final_emb

    def forward(self, clip_features, points):
        """
        Args:
            clip_features (torch.Tensor): visual features, shape [B, num_patches, latent_dim].
            points (torch.Tensor): dense 3D coordinates, shape [B, 3, H, W].

        Returns:
            torch.Tensor: fused features, shape [B, num_patches, latent_dim].
        """
        # points shape: [B, 3, H, W]
        B, _, H, W = points.shape
        num_patches_in = clip_features.shape[1]

        # 1. Patch centres
        patch_h = H // self.patch_size
        patch_w = W // self.patch_size
        num_patches = patch_h * patch_w
        resized_height = patch_h * self.patch_size
        resized_width = patch_w * self.patch_size
        # resize points to [B, 3, resized_height, resized_width]
        points = F.interpolate(
            points, size=(resized_height, resized_width), mode="nearest"
        )

        assert num_patches == num_patches_in, (
            f"Number of patches mismatch: calculated {num_patches} vs input {num_patches_in}"
        )

        # [B, 3, patch_h, patch_size, patch_w, patch_size]
        patches = points.view(B, 3, patch_h, self.patch_size, patch_w, self.patch_size)

        # Mean coordinate per patch: [B, 3, patch_h, patch_w]
        patch_center_points = patches.mean(dim=(3, 5))

        # [B, num_patches, 3], ready to encode
        patch_center_points_flat = patch_center_points.view(B, 3, num_patches).permute(
            0, 2, 1
        )

        # 2. Encode the centres
        # encoded_centers: [B, num_patches, latent_dim]
        encoded_centers = self.sinusoidal_3d_encoding(
            patch_center_points_flat, self.latent_dim
        )

        # 3. Fuse into the visual features by addition
        fused_features = clip_features + encoded_centers

        return fused_features


# --- example usage ---
if __name__ == "__main__":
    batch_size = 2
    height, width = 224, 224
    patch_size = 14
    latent_dim = 768

    num_patches = (height // patch_size) * (width // patch_size)
    mock_clip_features = torch.randn(batch_size, num_patches, latent_dim)
    mock_points = torch.randn(batch_size, height, width, 3) * 10

    fusion_block = video_3d_llm_fusion_block(
        patch_size=patch_size, latent_dim=latent_dim
    )

    fused_output = fusion_block(mock_clip_features, mock_points)

    print("clip_features shape:", mock_clip_features.shape)
    print("points shape:", mock_points.shape)
    print("fused_features shape:", fused_output.shape)
    # expected: [2, 256, 768] for a 224x224 input and 14x14 patches
