import torch

def calculate_piou(preds, targets, pop_weights):
    """
    Computes Population-weighted Intersection over Union (pIoU).
    preds: (Batch, Height, Width) - binary 0/1
    targets: (Batch, Height, Width) - binary 0/1
    pop_weights: (Batch, Height, Width)
    """
    # intersection and union masks
    intersection = (preds == 1) & (targets == 1)
    union = (preds == 1) | (targets == 1)
    
    # Multiply the boolean masks by pop_weights
    weighted_intersection = intersection.float() * pop_weights
    weighted_union = union.float() * pop_weights
    
    # Sum over the batch
    sum_intersection = weighted_intersection.sum()
    sum_union = weighted_union.sum()
    
    # pIoU = weighted_intersection / (weighted_union + 1e-8)
    piou = sum_intersection / (sum_union + 1e-8)
    
    return piou.item()

def calculate_miou(preds, targets):
    """
    Standard Intersection over Union (IoU) for the Flooded class.
    preds: (Batch, Height, Width) - binary 0/1
    targets: (Batch, Height, Width) - binary 0/1
    """
    # intersection and union masks
    intersection = (preds == 1) & (targets == 1)
    union = (preds == 1) | (targets == 1)
    
    # Sum over the batch
    sum_intersection = intersection.float().sum()
    sum_union = union.float().sum()
    
    iou = sum_intersection / (sum_union + 1e-8)
    
    return iou.item()
