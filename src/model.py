import torch
import torch.nn as nn

class UrbanPrestoMapper(nn.Module):
    def __init__(self, presto_embed_dim=128):
        super(UrbanPrestoMapper, self).__init__()
        
        # Placeholder: Assume a local `presto` module exists that returns a pre-trained Transformer encoder.
        # We use a 1x1 Conv2d here to mock the encoder's dense prediction output format (Batch, 128, H, W).
        self.encoder = nn.Conv2d(in_channels=10, out_channels=presto_embed_dim, kernel_size=1)
        
        # CRITICAL: Freeze the encoder
        for p in self.encoder.parameters():
            p.requires_grad = False
            
        # Define MLP Head
        self.mlp_head = nn.Sequential(
            nn.Linear(presto_embed_dim, 512),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Linear(256, 2)
        )

    def forward(self, x, mask=None):
        # Pass multi-modal input tensors `x` through the frozen encoder.
        with torch.no_grad():
            features = self.encoder(x)
            
        # `features` is assumed to be reshaped to dense prediction structure: (Batch, 128, Height, Width)
        # To pass it through `self.mlp_head`, permute it so the channel dimension is last.
        # Permuted shape: (Batch, Height, Width, 128)
        features_permuted = features.permute(0, 2, 3, 1)
        
        # Pass the dense embeddings through the MLP head
        logits = self.mlp_head(features_permuted)
        
        # Finally, permute the output back to (Batch, 2, Height, Width)
        out = logits.permute(0, 3, 1, 2)
        
        return out
