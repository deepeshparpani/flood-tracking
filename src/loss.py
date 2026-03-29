import torch
import torch.nn as nn
import torch.nn.functional as F

class PopulationWeightedCE(nn.Module):
    def __init__(self):
        super(PopulationWeightedCE, self).__init__()

    def forward(self, logits, targets, pop_weights):
        """
        logits: (Batch, 2, Height, Width)
        targets: (Batch, Height, Width) - containing 0 or 1
        pop_weights: (Batch, Height, Width)
        """
        # Ensure pop_weights is on the same device as logits
        pop_weights = pop_weights.to(logits.device)
        
        # Add a small epsilon to population weights to ensure empty fields get marginal gradient
        weights = pop_weights + 1e-8
        
        # Get pixel-wise loss matrix: shape (Batch, Height, Width)
        ce_loss = F.cross_entropy(logits, targets, reduction='none')
        
        # Multiply pixel-wise loss by the population weights
        weighted_loss = ce_loss * weights
        
        # Return the mean of the weighted loss across all dimensions
        return weighted_loss.mean()
