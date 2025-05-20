import torch
import torch.optim as optim
import torch.nn.functional as F # Added for F.cross_entropy and F.smooth_l1_loss
import yaml
from torch.utils.data import DataLoader
# Assuming dataset.py and transformer.py are in the same directory or PYTHONPATH is set up
from crypto_pipeline.model.dataset import TradeDataset 
from crypto_pipeline.model.transformer import TradeTransformer
import logging
import os # For creating model save directory

# Configure basic logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# Log script entry
logging.info("Starting model/train.py script")

# --- Configuration Loading ---
CONFIG_FILE_PATH = "config.yaml" # Path relative to this script if it's in model/
# If config.yaml is in crypto_pipeline/ adjust path: "crypto_pipeline/config.yaml"
# Based on info.info, config.yaml is at the root of crypto_pipeline, so crypto_pipeline/config.yaml from model/
ACTUAL_CONFIG_PATH = "crypto_pipeline/config.yaml"

logging.info(f"Loading configuration from {ACTUAL_CONFIG_PATH}")
try:
    with open(ACTUAL_CONFIG_PATH, 'r') as f:
        cfg = yaml.safe_load(f)
    logging.info("Configuration loaded successfully.")
    # Log key training parameters
    logging.info(f"  Sequence Length (seq_len): {cfg.get('seq_len')}")
    logging.info(f"  Embedding Dimension (embedding_dim): {cfg.get('embedding_dim')}") # d_model for transformer
    logging.info(f"  Batch Size (batch_size): {cfg.get('batch_size')}")
    logging.info(f"  Learning Rate (lr): {cfg.get('lr')}")
    # Add other relevant configs like n_layers, n_heads from crypto_pipeline.model.transformer if they are in config
except FileNotFoundError:
    logging.error(f"Configuration file {ACTUAL_CONFIG_PATH} not found. Exiting.")
    exit(1)
except yaml.YAMLError as e:
    logging.error(f"Error parsing YAML configuration file {ACTUAL_CONFIG_PATH}: {e}. Exiting.")
    exit(1)
except AttributeError as e:
    logging.error(f"Error accessing configuration keys. Ensure config structure is correct: {e}. Exiting.")
    exit(1)

# --- Device Configuration (CPU/GPU) ---
# Determine if a GPU is available and set the device accordingly.
# Training on GPU is significantly faster for transformer models.
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
logging.info(f"Using device: {device}")

# --- Dataset and DataLoader ---
# The TradeDataset loads parquet, slices each wallet into rolling windows, 
# and yields (seq, class_label, roi).
FEATURES_PARQUET_PATH = "crypto_pipeline/features/latest.parquet" # Path relative to model/ directory

logging.info(f"Initializing TradeDataset with features from: {FEATURES_PARQUET_PATH}")
logging.info(f"Sequence length for dataset: {cfg['seq_len']}")

# Explicitly define which features from the parquet file should be used for training.
# This should correspond to the columns that are suitable for input to the embedding layer or model directly.
# Example: ['log_qty_z', 'price', 'another_feature_1', ..., 'another_feature_N']
# The total number of these features will be the input dimension to the first layer of your model
# if you don't have a separate embedding layer for each feature.
# For the TradeTransformer, d_model (embedding_dim in config) is the expected feature dimension *after* any initial embedding.
# The dataset should produce sequences where each item in the sequence has `d_model` features.
# This part might need adjustment based on how features are structured in latest.parquet and how they map to d_model.
# For now, we assume `TradeDataset` handles creating sequences of appropriate dimension `d_model`.
# If `latest.parquet` does not have features already at `d_model`, `TradeDataset` or an initial model layer needs to project them.
# For simplicity, let's assume `features_to_use` is None and `TradeDataset` will use all suitable columns
# and the resulting sequence elements are of size `cfg['embedding_dim']`.
# THIS IS A CRITICAL POINT: The output of TradeDataset for `x` must be (batch, seq_len, d_model)

try:
    # It's good practice to list expected features for the model from the parquet file.
    # If your Parquet file has columns ['feat1', 'feat2', ..., 'featN', 'label', 'roi_24h', 'wallet_pk']
    # and your model expects `d_model` features per timestep, then `features_to_use` should list
    # those `d_model` feature columns.
    # For now, passing features_to_use=None and assuming TradeDataset handles it, but this should be explicit.
    dataset = TradeDataset(
        parquet_file_path=FEATURES_PARQUET_PATH, 
        seq_len=cfg['seq_len']
        # features_to_use= [...] # Explicitly list feature columns from parquet to be used
    )
    logging.info(f"TradeDataset initialized. Number of samples: {len(dataset)}")
except Exception as e:
    logging.error(f"Error initializing TradeDataset: {e}. Check file path and dataset implementation. Exiting.")
    exit(1)

if len(dataset) == 0:
    logging.warning("Dataset is empty. Training cannot proceed. Check feature generation and dataset loading. Exiting.")
    exit(1)

logging.info(f"Creating DataLoader with batch_size={cfg['batch_size']}, shuffle=True, num_workers=4")
data_loader = DataLoader(
    dataset, 
    batch_size=cfg['batch_size'], 
    shuffle=True, 
    num_workers=4, # Number of worker processes for data loading
    pin_memory=True if device == 'cuda' else False # Speeds up CPU to GPU data transfer
)
logging.info("DataLoader created.")

# --- Model Initialization ---
# The TradeTransformer model parameters should align with the config.
# seq_len, d_model (embedding_dim), n_layers, n_heads etc.
# The current TradeTransformer takes: seq_len, d_model, n_layers, n_heads, dropout, ff_dim
# We need to ensure these are available in cfg or use defaults.
model_params = {
    'seq_len': cfg['seq_len'],
    'd_model': cfg['embedding_dim'], # from config.yaml
    'n_layers': cfg.get('transformer_n_layers', 6), # Default if not in config
    'n_heads': cfg.get('transformer_n_heads', 8),   # Default if not in config
    'dropout': cfg.get('transformer_dropout', 0.1), # Default if not in config
    'ff_dim': cfg.get('transformer_ff_dim', 512)    # Default if not in config
}
logging.info(f"Initializing TradeTransformer model with parameters: {model_params}")
model = TradeTransformer(**model_params)
model.to(device) # Move model to the configured device (GPU or CPU)
logging.info(f"TradeTransformer model initialized and moved to {device}.")

# --- Optimizer ---
# AdamW is a common optimizer for Transformer models.
# Weight decay is a form of L2 regularization.
logging.info(f"Creating AdamW optimizer with learning_rate={cfg['lr']} and weight_decay=1e-2")
optimizer = optim.AdamW(model.parameters(), lr=cfg['lr'], weight_decay=1e-2)
logging.info("Optimizer created.")

# --- Training Loop ---
NUM_EPOCHS = cfg.get('num_epochs', 10) # Number of epochs to train for, default 10 if not in config
MODEL_SAVE_PATH = "../model/latest.pt" # Path to save the trained model, relative to this script
MODEL_DIR = os.path.dirname(MODEL_SAVE_PATH)
if MODEL_DIR and not os.path.exists(MODEL_DIR):
    logging.info(f"Creating directory for saving model: {MODEL_DIR}")
    os.makedirs(MODEL_DIR, exist_ok=True)

# Loss weighting from info.info (if positive class rate is low)
# pos_w = 0.65
# neg_w = 0.35
# class_weights = torch.tensor([neg_w, pos_w], device=device)
# This requires knowing the class distribution. For now, not applying weights.
# If class weighting is needed, it should be calculated based on the dataset
# and passed to F.cross_entropy(..., weight=class_weights)

logging.info(f"Starting training for {NUM_EPOCHS} epochs...")
for epoch in range(NUM_EPOCHS):
    logging.info(f"--- Epoch {epoch+1}/{NUM_EPOCHS} ---")
    model.train() # Set the model to training mode (enables dropout, etc.)
    total_epoch_loss = 0.0
    num_batches_processed = 0

    for batch_idx, (x, y_cls, y_roi) in enumerate(data_loader):
        # Log batch processing start
        # logging.debug(f"Epoch {epoch+1}, Batch {batch_idx+1}/{len(data_loader)}: Loading data to device...")
        
        # Move data to the device (GPU/CPU)
        x = x.to(device)
        y_cls = y_cls.to(device)
        y_roi = y_roi.to(device)
        # logging.debug(f"Epoch {epoch+1}, Batch {batch_idx+1}: Data moved to {device}.")

        # Forward pass: Get model predictions
        # logging.debug(f"Epoch {epoch+1}, Batch {batch_idx+1}: Performing forward pass...")
        logits, roi_pred = model(x)
        # logging.debug(f"Epoch {epoch+1}, Batch {batch_idx+1}: Forward pass complete.")

        # Calculate losses
        # Classification loss: Cross-entropy for positive/negative prediction
        # Ensure y_cls is of dtype torch.long
        cls_loss = F.cross_entropy(logits, y_cls.long()) # Add .long() just in case
        
        # Regression loss: Smooth L1 loss for ROI prediction
        # Ensure roi_pred is squeezed if it has an extra dimension, e.g. (batch, 1) -> (batch,)
        # y_roi should also be (batch,)
        reg_loss = F.smooth_l1_loss(roi_pred.squeeze(), y_roi)
        
        # Combined loss
        # The factor 0.3 for regression loss is from info.info
        loss = cls_loss + 0.3 * reg_loss
        # logging.debug(f"Epoch {epoch+1}, Batch {batch_idx+1}: cls_loss={cls_loss.item():.4f}, reg_loss={reg_loss.item():.4f}, total_loss={loss.item():.4f}")

        # Backward pass and optimization
        # logging.debug(f"Epoch {epoch+1}, Batch {batch_idx+1}: Performing backward pass and optimizer step...")
        optimizer.zero_grad() # Clear previous gradients
        loss.backward()       # Compute gradients
        optimizer.step()      # Update model parameters
        # logging.debug(f"Epoch {epoch+1}, Batch {batch_idx+1}: Optimizer step complete.")

        total_epoch_loss += loss.item()
        num_batches_processed += 1

        # Optional: Log progress within an epoch
        if (batch_idx + 1) % cfg.get('log_interval_batches', 50) == 0: # Log every 50 batches, or as configured
            avg_batch_loss = loss.item()
            logging.info(f"  Epoch {epoch+1}, Batch {batch_idx+1}/{len(data_loader)}, Avg Batch Loss: {avg_batch_loss:.4f} (CLS: {cls_loss.item():.4f}, REG: {reg_loss.item():.4f})")

    avg_epoch_loss = total_epoch_loss / num_batches_processed if num_batches_processed > 0 else 0
    logging.info(f"Epoch {epoch+1} completed. Average Epoch Loss: {avg_epoch_loss:.4f}")

    # --- Optional: Validation Step ---
    # It's good practice to evaluate the model on a validation set after each epoch.
    # This would involve: model.eval(), loop through validation_loader, torch.no_grad().
    # logging.info(f"Epoch {epoch+1}: Running validation...")
    # model.eval()
    # val_loss = 0
    # with torch.no_grad():
    #     for x_val, y_cls_val, y_roi_val in validation_loader: # Assuming validation_loader exists
    #         x_val, y_cls_val, y_roi_val = x_val.to(device), y_cls_val.to(device), y_roi_val.to(device)
    #         val_logits, val_roi_pred = model(x_val)
    #         val_cls_loss = F.cross_entropy(val_logits, y_cls_val.long())
    #         val_reg_loss = F.smooth_l1_loss(val_roi_pred.squeeze(), y_roi_val)
    #         val_loss += (val_cls_loss + 0.3 * val_reg_loss).item()
    # avg_val_loss = val_loss / len(validation_loader)
    # logging.info(f"Epoch {epoch+1}: Validation Loss: {avg_val_loss:.4f}")
    # --- End Optional Validation Step ---

# --- Save the Trained Model ---
logging.info(f"Training finished. Saving model to {MODEL_SAVE_PATH}")
try:
    torch.save(model.state_dict(), MODEL_SAVE_PATH)
    logging.info(f"Model state_dict saved successfully to {MODEL_SAVE_PATH}")
except Exception as e:
    logging.error(f"Error saving model: {e}")

logging.info("model/train.py script finished.")

# Developer Note from info.info regarding TradeDataset:
# "TradeDataset loads parquet, slices each wallet into rolling windows, and yields (seq, class_label, roi)."
# This script relies on TradeDataset (from crypto_pipeline.model.dataset.py) fulfilling this role. 