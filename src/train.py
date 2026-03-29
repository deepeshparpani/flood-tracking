import os
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
import wandb

from dataset import UrbanFloodsDataset
from model import UrbanPrestoMapper
from loss import PopulationWeightedCE
from metrics import calculate_piou, calculate_miou

def train():
    # Detect device (CUDA, MPS, or CPU)
    if torch.cuda.is_available():
        device = torch.device('cuda')
    elif torch.backends.mps.is_available():
        device = torch.device('mps')
    else:
        device = torch.device('cpu')
        
    print(f"Using device: {device}")
    
    # Initialize wandb
    wandb.init(project="presto-urban-floods")
    
    # Config
    num_epochs = 1
    batch_size = 2
    learning_rate = 1e-3
    weight_decay = 1e-4
    data_dir = "./data" # Placeholder
    
    # Instantiate DataLoaders
    # train_dataset = FloodFusionDataset(data_dir=data_dir, split="train")
    # val_dataset = FloodFusionDataset(data_dir=data_dir, split="val")
    # In your train.py file
    train_dataset = UrbanFloodsDataset(base_dir="./data/raw/urbansar/urban_sar_floods", split="train")
    val_dataset = UrbanFloodsDataset(base_dir="./data/raw/urbansar/urban_sar_floods", split="val")
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    
    # Model instantiation and device transfer
    model = UrbanPrestoMapper().to(device)
    
    # Optimizer (CRITICAL: Only pass mlp_head parameters to AdamW)
    optimizer = torch.optim.AdamW(
        model.mlp_head.parameters(), 
        lr=learning_rate, 
        weight_decay=weight_decay
    )
    
    # Loss function
    criterion = PopulationWeightedCE()
    
    best_val_piou = -1.0
    
    # Training Loop
    for epoch in range(num_epochs):
        model.train()
        train_loss_accum = 0.0
        
        train_pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{num_epochs} [Train]")
        for batch in train_pbar:
            # Move data to the designated compute device
            features = batch["features"].to(device)
            mask = batch["mask"].to(device)
            pop_weight = batch["pop_weight"].to(device)
            
            optimizer.zero_grad()
            
            # Forward pass
            logits = model(features)
            loss = criterion(logits, mask, pop_weight)
            
            # Backward pass & optimize
            loss.backward()
            optimizer.step()
            
            train_loss_accum += loss.item() * features.size(0)
            
        avg_train_loss = train_loss_accum / len(train_dataset)
        
        # Validation Loop
        model.eval()
        val_loss_accum = 0.0
        val_piou_accum = 0.0
        val_miou_accum = 0.0
        
        val_pbar = tqdm(val_loader, desc=f"Epoch {epoch+1}/{num_epochs} [Val]")
        with torch.no_grad():
            for batch in val_pbar:
                features = batch["features"].to(device)
                mask = batch["mask"].to(device)
                pop_weight = batch["pop_weight"].to(device)
                
                # Forward pass
                logits = model(features)
                val_loss = criterion(logits, mask, pop_weight)
                val_loss_accum += val_loss.item() * features.size(0)
                
                # Compute predictions: shape is (Batch, 2, Height, Width) for CrossEntropy
                preds = torch.argmax(logits, dim=1)
                
                # Calculate metrics for the batch
                piou = calculate_piou(preds, mask, pop_weight)
                miou = calculate_miou(preds, mask)
                
                val_piou_accum += piou
                val_miou_accum += miou
                
        avg_val_loss = val_loss_accum / len(val_dataset)
        avg_val_piou = val_piou_accum / len(val_loader)
        avg_val_miou = val_miou_accum / len(val_loader)
        
        # Logging & Saving
        wandb.log({
            "epoch": epoch + 1,
            "train_loss": avg_train_loss,
            "val_loss": avg_val_loss,
            "val_pIoU": avg_val_piou,
            "val_mIoU": avg_val_miou
        })
        
        print(f"Epoch {epoch+1}: Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f} | Val pIoU: {avg_val_piou:.4f} | Val mIoU: {avg_val_miou:.4f}")
        
        if avg_val_piou > best_val_piou:
            print(f"New best val_pIoU ({best_val_piou:.4f} -> {avg_val_piou:.4f}). Saving model to best_urban_model.pth...")
            best_val_piou = avg_val_piou
            torch.save(model.state_dict(), "best_urban_model.pth")
            
    print("Training Pipeline Full Loop Complete.")
    wandb.finish()

if __name__ == "__main__":
    train()
