import torch
import torch.nn as nn
import logging

# Configure basic logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# Log script entry or module import
logging.info("Loading model/transformer.py module")

class TradeTransformer(nn.Module):
    """A Transformer model for classifying trades and predicting ROI.

    The model uses a Transformer encoder to process sequences of trade-related features.
    It has two heads: one for classification (positive/negative trade) and one for regression (predicting ROI).
    """
    def __init__(self, seq_len=50, d_model=128, n_layers=6, n_heads=8, dropout=0.1, ff_dim=512):
        """Initializes the TradeTransformer model.

        Args:
            seq_len (int): The length of the input sequences (number of time steps or trades in a sequence).
            d_model (int): The dimensionality of the input embeddings and the model's hidden states.
            n_layers (int): The number of Transformer encoder layers.
            n_heads (int): The number of attention heads in the multi-head attention mechanism.
            dropout (float): The dropout rate used in the Transformer encoder layers and positional encoding.
            ff_dim (int): The dimensionality of the feed-forward network within each Transformer encoder layer.
        """
        super().__init__()
        logging.info(f"Initializing TradeTransformer with: seq_len={seq_len}, d_model={d_model}, n_layers={n_layers}, n_heads={n_heads}, dropout={dropout}, ff_dim={ff_dim}")

        # Positional Encoding: Learnable parameter for adding positional information to the input sequence.
        # `pos` is a tensor of shape (1, seq_len, d_model) that will be added to the input embeddings.
        # Using nn.Parameter makes this tensor a learnable parameter of the model.
        self.pos = nn.Parameter(torch.randn(1, seq_len, d_model))
        logging.info(f"Initialized positional encoding parameter (self.pos) with shape: {self.pos.shape}")

        # Transformer Encoder Layer: Defines a single layer of the Transformer encoder.
        # - d_model: The number of expected features in the input (required).
        # - n_heads: The number of heads in the multiheadattention models (required).
        # - dim_feedforward: The dimension of the feedforward network model (default=2048, here set by ff_dim).
        # - dropout: The dropout value (default=0.1).
        # - batch_first=True: Indicates that input and output tensors are provided as (batch, seq, feature).
        encoder_layer_config = {
            'd_model': d_model,
            'nhead': n_heads,
            'dim_feedforward': ff_dim,
            'dropout': dropout,
            'batch_first': True # Crucial for (batch, seq, feature) input format
        }
        logging.info(f"Creating TransformerEncoderLayer with config: {encoder_layer_config}")
        enc_layer = nn.TransformerEncoderLayer(**encoder_layer_config)
        
        # Transformer Encoder: Stacks multiple TransformerEncoderLayers.
        # - encoder_layer: An instance of nn.TransformerEncoderLayer.
        # - num_layers: The number of sub-encoder-layers in the encoder (required, here n_layers).
        logging.info(f"Creating TransformerEncoder with {n_layers} layers.")
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=n_layers)

        # Classification Head: A linear layer to predict class logits (e.g., positive/negative trade).
        # Takes the pooled output of the Transformer encoder (mean-pooled over sequence length) of size d_model.
        # Outputs 2 values for a binary classification (logits for each class).
        self.cls_head = nn.Linear(d_model, 2)  # Outputs logits for 2 classes: positive / negative
        logging.info(f"Initialized classification head (self.cls_head): Linear(in_features={d_model}, out_features=2)")

        # Regression Head: A linear layer to predict a continuous value (e.g., ROI).
        # Takes the pooled output of the Transformer encoder (mean-pooled) of size d_model.
        # Outputs 1 value for ROI prediction.
        self.reg_head = nn.Linear(d_model, 1)  # Outputs 1 value for ROI
        logging.info(f"Initialized regression head (self.reg_head): Linear(in_features={d_model}, out_features=1)")

        logging.info("TradeTransformer initialization complete.")

    def forward(self, x):
        """Defines the forward pass of the model.

        Args:
            x (torch.Tensor): The input tensor of shape (batch_size, seq_len, d_model).
                              It represents a batch of sequences of trade features.

        Returns:
            tuple: A tuple containing:
                - cls_logits (torch.Tensor): Logits for classification, shape (batch_size, 2).
                - roi_pred (torch.Tensor): Predicted ROI values, shape (batch_size, 1).
        """
        # Log input shape
        # logging.debug(f"Forward pass: Input x shape: {x.shape}") # Potentially too verbose for INFO

        # Add positional encoding to the input tensor.
        # self.pos has shape (1, seq_len, d_model) and is broadcasted across the batch dimension of x.
        # This assumes x already has the correct d_model dimensionality.
        # If x is (batch_size, seq_len, input_feature_dim) and input_feature_dim != d_model,
        # an initial nn.Linear layer would be needed to project input_feature_dim to d_model.
        # Based on info.info, x is likely already embedded to d_model.
        x_with_pos = x + self.pos
        # logging.debug(f"Forward pass: x after adding positional encoding shape: {x_with_pos.shape}")

        # Pass the input through the Transformer encoder.
        # h will have shape (batch_size, seq_len, d_model).
        h = self.encoder(x_with_pos)
        # logging.debug(f"Forward pass: Encoder output h shape: {h.shape}")

        # Pooling: Average the encoder output across the sequence dimension (dim=1).
        # This creates a fixed-size representation for each sequence in the batch.
        # pooled will have shape (batch_size, d_model).
        pooled = h.mean(dim=1)
        # logging.debug(f"Forward pass: Pooled output shape: {pooled.shape}")

        # Pass the pooled representation through the classification and regression heads.
        cls_logits = self.cls_head(pooled)
        roi_pred = self.reg_head(pooled)
        # logging.debug(f"Forward pass: Classification logits shape: {cls_logits.shape}, Regression prediction shape: {roi_pred.shape}")

        return cls_logits, roi_pred

# Example usage (for testing or demonstration)
if __name__ == '__main__':
    logging.info("Running example usage of TradeTransformer...")
    
    # Configuration parameters (matching defaults or from a config file)
    SEQ_LEN = 50
    D_MODEL = 128
    N_LAYERS = 6
    N_HEADS = 8
    DROPOUT = 0.1
    FF_DIM = 512 # Corresponds to dim_feedforward in TransformerEncoderLayer
    BATCH_SIZE = 32

    # Create a dummy input tensor
    # (batch_size, seq_len, d_model)
    dummy_input = torch.randn(BATCH_SIZE, SEQ_LEN, D_MODEL)
    logging.info(f"Created dummy input tensor of shape: {dummy_input.shape}")

    # Instantiate the model
    model = TradeTransformer(seq_len=SEQ_LEN, d_model=D_MODEL, n_layers=N_LAYERS, n_heads=N_HEADS, dropout=DROPOUT, ff_dim=FF_DIM)
    logging.info("TradeTransformer model instantiated.")

    # Set model to evaluation mode (important if dropout or batchnorm were used differently for train/eval)
    model.eval()
    logging.info("Model set to evaluation mode.")

    # Perform a forward pass
    with torch.no_grad(): # Disable gradient calculations for inference
        logging.info("Performing a forward pass with dummy input...")
        cls_output, roi_output = model(dummy_input)
        logging.info("Forward pass complete.")

    # Log output shapes
    logging.info(f"Classification output shape: {cls_output.shape}") # Expected: (BATCH_SIZE, 2)
    logging.info(f"ROI prediction output shape: {roi_output.shape}")   # Expected: (BATCH_SIZE, 1)

    # Log some example output values
    logging.info(f"Example classification logits (first 2 samples):\n{cls_output[:2]}")
    logging.info(f"Example ROI predictions (first 2 samples):\n{roi_output[:2]}")

    logging.info("TradeTransformer example usage finished.") 