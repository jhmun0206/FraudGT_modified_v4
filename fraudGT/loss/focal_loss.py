"""
Focal Loss for addressing class imbalance.
Implements the Focal Loss from "Focal Loss for Dense Object Detection" (Lin et al., 2017).
"""
import torch
import torch.nn.functional as F
from fraudGT.graphgym.config import cfg
from fraudGT.graphgym.register import register_loss


@register_loss('focal_loss')
def focal_loss(pred, true, epoch=None):
    """
    Focal Loss for addressing class imbalance.
    
    Focal Loss: FL(p_t) = -alpha * (1 - p_t)^gamma * log(p_t)
    where p_t is the predicted probability for the true class.
    
    Args:
        pred: Unnormalized predictions (logits)
        true: True labels (class indices for multiclass, binary labels for binary)
        epoch: Current epoch (optional, not used)
        
    Returns:
        (loss, pred_score) tuple if cfg.model.loss_fun == 'focal_loss', else None
    """
    if cfg.model.loss_fun != 'focal_loss':
        return None
    
    # Get hyperparameters
    alpha = getattr(cfg.model, 'focal_alpha', 0.25)
    gamma = getattr(cfg.model, 'focal_gamma', 2.0)
    
    # Ensure tensors are on the same device
    device = pred.device
    true = true.to(device)
    
    # Handle multiclass case (pred.ndim > 1 and true.ndim == 1)
    if pred.ndim > 1 and true.ndim == 1:
        # Multiclass classification
        num_classes = pred.size(1)
        
        # Compute softmax probabilities
        probs = F.softmax(pred, dim=1)
        
        # Get probabilities for the true class
        # true: (batch_size,), probs: (batch_size, num_classes)
        # Create one-hot encoding of true labels
        true_one_hot = torch.zeros_like(probs)
        true_one_hot.scatter_(1, true.unsqueeze(1), 1.0)
        
        # p_t: probability of the true class
        p_t = (probs * true_one_hot).sum(dim=1)  # (batch_size,)
        
        # Compute focal weight: (1 - p_t)^gamma
        focal_weight = (1 - p_t) ** gamma
        
        # Compute log probabilities
        log_probs = F.log_softmax(pred, dim=1)
        log_p_t = (log_probs * true_one_hot).sum(dim=1)  # (batch_size,)
        
        # Compute focal loss: -alpha * (1 - p_t)^gamma * log(p_t)
        loss = -alpha * focal_weight * log_p_t
        
        # Average over batch
        loss = loss.mean()
        
        # Return log_softmax for prediction score (consistent with other losses)
        pred_score = log_probs
        
        return loss, pred_score
    
    # Handle binary classification case
    else:
        # Binary classification
        # pred: (batch_size,) or (batch_size, 1)
        # true: (batch_size,) with values 0 or 1
        
        # Ensure pred is 1D
        if pred.ndim > 1:
            pred = pred.squeeze(-1)
        true = true.float()
        
        # Compute sigmoid probabilities
        probs = torch.sigmoid(pred)
        
        # p_t: probability of the true class
        # For binary: p_t = probs if true == 1, else (1 - probs)
        p_t = probs * true + (1 - probs) * (1 - true)
        
        # Compute focal weight: (1 - p_t)^gamma
        focal_weight = (1 - p_t) ** gamma
        
        # Compute binary cross entropy with logits
        bce = F.binary_cross_entropy_with_logits(pred, true, reduction='none')
        
        # Compute focal loss: alpha * (1 - p_t)^gamma * BCE
        # Note: alpha is applied to positive class, (1-alpha) to negative class
        alpha_t = alpha * true + (1 - alpha) * (1 - true)
        loss = alpha_t * focal_weight * bce
        
        # Average over batch
        loss = loss.mean()
        
        # Return sigmoid for prediction score (consistent with other losses)
        pred_score = torch.sigmoid(pred)
        
        return loss, pred_score

