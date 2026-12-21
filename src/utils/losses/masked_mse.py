import torch
import torch.nn as nn
import torch.nn.functional as F
import logging


def _safe_mse_loss(pred: torch.Tensor, tgt: torch.Tensor, reduction: str) -> torch.Tensor:
    """
    Compute MSE loss, returning 0.0 when no elements are selected (avoids NaN from empty tensors).
    Returns a grad-connected 0 so backward() does not crash on empty masks.
    """
    if pred.numel() == 0:
        # pred is an empty tensor but still carries a grad_fn (from boolean indexing).
        # sum() over the empty tensor gives scalar 0.0 with grad_fn preserved.
        return pred.sum() * 0.0
    return F.mse_loss(pred, tgt, reduction=reduction)


class MaskedMSELoss(nn.Module):
    """
    Masked Mean Squared Error loss for JEMPA.
    Computes MSE only on tokens specified by loss_idx mask.
    Handles dropped modalities (empty masks) without returning NaN.
    """
    
    def __init__(self, reduction: str = "mean"):
        """
        Args:
            reduction: Reduction method for loss computation. Options: "mean", "sum", "none"
        """
        super().__init__()
        self.reduction = reduction
    
    def forward(
        self,
        predictions: torch.Tensor,
        targets: torch.Tensor,
        loss_idx: torch.Tensor,
        modality_idx: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """
        Compute masked MSE loss.
        
        Args:
            predictions: Predicted embeddings of shape (B, N, D)
            targets: Target embeddings of shape (B, N, D)
            loss_idx: Boolean mask of shape (B, N) indicating which tokens to use for loss (1 = use, 0 = ignore)
            modality_idx: Optional tensor of shape (B, N) indicating modality (0 = audio, 1 = text)
                         If provided, computes separate losses per modality
        
        Returns:
            Dictionary with loss components:
                - total_loss: Total MSE loss
                - audio_loss: MSE loss on audio tokens (if modality_idx provided)
                - text_loss: MSE loss on text tokens (if modality_idx provided)
        """
        # Ensure loss_idx is boolean
        loss_idx = loss_idx.bool()
    
        total_loss = _safe_mse_loss(
            predictions[loss_idx], targets[loss_idx], self.reduction
        )
        
        loss_dict = {"total_loss": total_loss}
        
        # Compute per-modality losses if modality_idx is provided
        if modality_idx is not None:
            audio_mask = (modality_idx == 0) & loss_idx  # Audio tokens used in loss
            text_mask = (modality_idx == 1) & loss_idx  # Text tokens used in loss
            
            # Audio loss (0.0 when modality fully dropped)
            audio_loss = _safe_mse_loss(
                predictions[audio_mask], targets[audio_mask], self.reduction
            )
            # Text loss (0.0 when modality fully dropped)
            text_loss = _safe_mse_loss(
                predictions[text_mask], targets[text_mask], self.reduction
            )

            loss_dict["audio_loss"] = audio_loss
            loss_dict["text_loss"] = text_loss
        
        return loss_dict

