from fastapi import FastAPI, HTTPException
import torch
import yaml
import numpy as np # For np.array
import logging
import os

# Assuming transformer.py is in the same directory or PYTHONPATH is set up correctly.
from transformer import TradeTransformer 

# Configure basic logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# Log script entry
logging.info("Starting model/infer_service.py")

# --- Configuration Loading ---
# Based on info.info, config.yaml is at crypto_pipeline/config.yaml
# The inference service is in crypto_pipeline/model/infer_service.py
# So, the relative path to config.yaml is "../config.yaml"
CONFIG_FILE_PATH = "../config.yaml"
MODEL_FILE_PATH = "latest.pt" # Model file is expected to be in the same directory as infer_service.py
                                # or "../model/latest.pt" if train.py saves it there and this script expects it there.
                                # info.info says: torch.save(model.state_dict(), "model/latest.pt") from train.py
                                # and this service loads "latest.pt", implying it's co-located or relative path is adjusted.
                                # Let's assume "latest.pt" means it's in the *same directory* as infer_service.py or a path relative to it.
                                # Given train.py saves to "model/latest.pt", and this is "model/infer_service.py",
                                # "latest.pt" should be correct if CWD or pathing is within /model.

logging.info(f"Loading configuration from {CONFIG_FILE_PATH}")
try:
    with open(CONFIG_FILE_PATH, 'r') as f:
        cfg = yaml.safe_load(f)
    logging.info("Configuration loaded successfully.")
    # Log key parameters relevant to model loading
    logging.info(f"  Sequence Length (seq_len from config): {cfg.get('seq_len')}")
    logging.info(f"  Embedding Dimension (embedding_dim from config): {cfg.get('embedding_dim')}")
except FileNotFoundError:
    logging.error(f"Configuration file {CONFIG_FILE_PATH} not found. Inference service cannot start correctly. Exiting.")
    # In a real service, you might have fallback defaults or raise a more specific startup error.
    exit(1) # Or raise FastAPI StartupError
except yaml.YAMLError as e:
    logging.error(f"Error parsing YAML configuration file {CONFIG_FILE_PATH}: {e}. Exiting.")
    exit(1)
except Exception as e:
    logging.error(f"An unexpected error occurred during configuration loading: {e}. Exiting.")
    exit(1)

# --- Device Configuration ---
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
logging.info(f"Using device: {device} for inference.")

# --- Model Loading ---
# Instantiate the model architecture using parameters from config
# These parameters must match those used during training.
model_params = {
    'seq_len': cfg['seq_len'],
    'd_model': cfg['embedding_dim'],
    'n_layers': cfg.get('transformer_n_layers', 6), # Default if not in config, ensure these match training
    'n_heads': cfg.get('transformer_n_heads', 8),
    'dropout': cfg.get('transformer_dropout', 0.1),
    'ff_dim': cfg.get('transformer_ff_dim', 512)
}
logging.info(f"Initializing TradeTransformer model architecture with parameters: {model_params}")
model = TradeTransformer(**model_params)

logging.info(f"Loading model state_dict from {MODEL_FILE_PATH}")
try:
    # Load the saved model state dictionary
    # Ensure MODEL_FILE_PATH correctly points to where 'latest.pt' is saved by train.py.
    # If train.py saves to 'crypto_pipeline/model/latest.pt', and this script runs from 'crypto_pipeline/model/',
    # then 'latest.pt' is the correct relative path.
    model.load_state_dict(torch.load(MODEL_FILE_PATH, map_location=device)) # map_location ensures model loads to correct device
    logging.info(f"Model state_dict loaded successfully from {MODEL_FILE_PATH}")
except FileNotFoundError:
    logging.error(f"Model file {MODEL_FILE_PATH} not found. Ensure the model is trained and the path is correct. Inference service cannot start. Exiting.")
    # Fallback: exit, or if this were a more robust service, it might serve a default/error response.
    exit(1)
except Exception as e:
    logging.error(f"Error loading model state_dict from {MODEL_FILE_PATH}: {e}. Exiting.")
    exit(1)

# Set the model to evaluation mode
# This is crucial as it disables layers like dropout and batch normalization an_layers behaves differently during evaluation.
model.eval()
model.to(device) # Ensure model is on the correct device after loading state_dict
logging.info(f"Model set to evaluation mode and moved to {device}.")

# --- FastAPI Application ---
logging.info("Initializing FastAPI application.")
app = FastAPI(
    title="Trade Scoring Service",
    description="Provides trade scoring based on a trained Transformer model.",
    version="1.0.0"
)

@app.on_event("startup")
async def startup_event():
    logging.info("FastAPI application startup: Model is loaded and ready for inference.")
    # You can add other startup tasks here, like connecting to a database if needed for other purposes.

@app.on_event("shutdown")
async def shutdown_event():
    logging.info("FastAPI application shutdown.")
    # Clean up resources if any were allocated.

# Define the input data model using Pydantic (FastAPI handles this automatically with type hints)
# The input is a list of lists of floats, representing a sequence.
# Example: [[feature1_t1, feature2_t1, ..., featureD_t1], 
#           [feature1_t2, feature2_t2, ..., featureD_t2], 
#           ..., 
#           [feature1_tS, feature2_tS, ..., featureD_tS]]
# where S is seq_len and D is d_model (embedding_dim).

@app.post("/score")
async def score(window: list[list[float]]):
    """Receives a window of trade features and returns a classification probability and ROI prediction.

    The input `window` should be a list of `seq_len` lists, where each inner list contains `d_model` features.
    Input format: `[[v1_t1...vD_t1], [v1_t2...vD_t2], ..., [v1_tS...vD_tS]]`
    where `S` = `seq_len` and `D` = `d_model`.
    """
    logging.info(f"Received /score request with window of {len(window)} time steps.")

    # --- Input Validation ---
    # Check if the outer list (sequence length) matches expected seq_len
    if len(window) != cfg['seq_len']:
        logging.error(f"Input window sequence length mismatch: expected {cfg['seq_len']}, got {len(window)}")
        raise HTTPException(
            status_code=400, 
            detail=f"Input window must have {cfg['seq_len']} time steps, but got {len(window)}."
        )
    
    # Check if all inner lists (feature dimensions) match expected d_model
    # And ensure all elements are floats/numbers
    for i, time_step_features in enumerate(window):
        if len(time_step_features) != cfg['embedding_dim']:
            logging.error(f"Feature dimension mismatch at time step {i}: expected {cfg['embedding_dim']}, got {len(time_step_features)}")
            raise HTTPException(
                status_code=400, 
                detail=f"Each time step in the window must have {cfg['embedding_dim']} features, but time step {i} had {len(time_step_features)}."
            )
        for val in time_step_features:
            if not isinstance(val, (float, int)):
                 logging.error(f"Invalid feature type at time step {i}: expected float, got {type(val)}")
                 raise HTTPException(
                    status_code=400,
                    detail=f"All features must be numbers (float or int). Found non-numeric value at time step {i}."
                )
    logging.info("Input window validation successful.")

    # --- Preprocessing and Inference ---
    try:
        # Convert the input list of lists to a NumPy array, then to a PyTorch tensor.
        # Add a batch dimension (unsqueeze(0)) as the model expects (batch_size, seq_len, d_model).
        logging.info("Converting input window to tensor.")
        x_input = torch.tensor(np.array(window), dtype=torch.float32).unsqueeze(0)
        x_input = x_input.to(device) # Move tensor to the same device as the model
        logging.info(f"Input tensor created with shape: {x_input.shape}") # Expected: [1, seq_len, d_model]

        # Perform inference within a torch.no_grad() context to disable gradient calculations.
        # This is important for performance and to ensure the model is purely in inference mode.
        logging.info("Performing inference with the model...")
        with torch.no_grad():
            logits, roi_pred = model(x_input)
        logging.info("Inference complete.")

        # --- Postprocessing ---
        # Apply softmax to logits to get probabilities for the classification head.
        # dim=1 because logits are typically (batch_size, num_classes).
        probabilities = torch.softmax(logits, dim=1)
        # Get the probability of the positive class (assuming class 1 is positive).
        # [0,1] accesses the probability of the second class for the first (and only) item in the batch.
        prob_positive = probabilities[0, 1].item() # .item() converts a single-element tensor to a Python number
        
        # Get the ROI prediction.
        # .squeeze() might be needed if roi_pred is e.g. shape [1,1], to make it [1,]. Then .item().
        roi_prediction = roi_pred.squeeze().item()

        logging.info(f"Prediction results: prob_positive={prob_positive:.4f}, roi_pred={roi_prediction:.4f}")

        # Return the results as a JSON response.
        return {"prob_positive": prob_positive, "roi_pred": roi_prediction}

    except HTTPException as http_exc: # Re-raise HTTPExceptions from validation
        raise http_exc
    except Exception as e:
        # Catch any other unexpected errors during processing or inference.
        logging.error(f"An error occurred during scoring: {e}", exc_info=True) # Log traceback
        raise HTTPException(status_code=500, detail=f"Internal server error during scoring: {str(e)}")

# --- Run with Uvicorn (as per info.info) ---
# To run this service, use a command like:
# uvicorn model.infer_service:app --host 0.0.0.0 --port 8000 --reload (for development)
# (Assuming you are in the `crypto_pipeline` directory when running uvicorn)
# Or, more generally: uvicorn crypto_pipeline.model.infer_service:app --host 0.0.0.0 --port 8000

if __name__ == "__main__":
    # This block allows running the FastAPI app directly with Uvicorn for development/testing
    # from within the `model` directory.
    # Note: For production, it's better to use a process manager like Gunicorn with Uvicorn workers.
    import uvicorn
    logging.info("Starting Uvicorn server for infer_service.py from __main__ block...")
    # When running `python model/infer_service.py`, the CWD is `model/`.
    # Uvicorn needs to know where `app` is. `infer_service:app` means `app` in `infer_service.py`.
    # If you run `python crypto_pipeline/model/infer_service.py` from workspace root, then
    # `uvicorn crypto_pipeline.model.infer_service:app` is how you'd typically run it.
    # The command in info.info `uvicorn model.infer_service:app` implies running from `crypto_pipeline` dir.
    uvicorn.run(app, host="0.0.0.0", port=8000, log_level="info")
    # For the `if __name__ == "__main__":` context, if you `python infer_service.py` from within `model` dir:
    # uvicorn.run("infer_service:app", host="0.0.0.0", port=8000, reload=True) # `reload=True` for dev

logging.info("model/infer_service.py script fully processed.") 