import torch
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import numpy as np
import logging

# Configure basic logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# Log script entry or module import
logging.info("Loading model/dataset.py module")

class TradeDataset(Dataset):
    """Custom PyTorch Dataset for loading and processing trade data.

    This dataset is designed to:
    1. Load features from a Parquet file.
    2. Group data by wallet.
    3. For each wallet, create rolling windows of sequences.
    4. Yield tuples of (sequence, classification_label, roi_value).
    """
    def __init__(self, parquet_file_path, seq_len, features_to_use=None, target_roi_col='roi_24h', target_label_col='label', wallet_pk_col='wallet_pk'):
        """Initializes the TradeDataset.

        Args:
            parquet_file_path (str): Path to the Parquet file containing feature data.
            seq_len (int): The length of the sequences to be generated (rolling window size).
            features_to_use (list[str], optional): A list of column names to be used as input features for the model.
                                                 If None, all columns except target and wallet_pk might be considered (needs refinement).
                                                 It's highly recommended to specify this list explicitly.
            target_roi_col (str): The name of the column containing the ROI values.
            target_label_col (str): The name of the column containing the classification labels.
            wallet_pk_col (str): The name of the column identifying unique wallets, used for grouping.
        """
        super().__init__()
        logging.info(f"Initializing TradeDataset with parquet_file='{parquet_file_path}', seq_len={seq_len}")
        self.parquet_file_path = parquet_file_path
        self.seq_len = seq_len
        self.features_to_use = features_to_use
        self.target_roi_col = target_roi_col
        self.target_label_col = target_label_col
        self.wallet_pk_col = wallet_pk_col

        # Placeholder for all processed samples (sequences)
        self.samples = []

        # Load and process data immediately upon initialization
        self._load_and_process_data()

    def _load_and_process_data(self):
        """Loads data from the Parquet file and processes it into sequences.
        This involves loading, grouping by wallet, and creating rolling windows.
        """
        logging.info(f"Loading data from Parquet file: {self.parquet_file_path}")
        try:
            df = pd.read_parquet(self.parquet_file_path)
            logging.info(f"Successfully loaded Parquet. DataFrame shape: {df.shape}")
            if df.empty:
                logging.warning("The loaded DataFrame is empty. The dataset will be empty.")
                return
        except Exception as e:
            logging.error(f"Failed to load or read Parquet file '{self.parquet_file_path}': {e}")
            # Potentially raise the error or handle it to return an empty dataset state
            raise

        # Add default features_to_use if none provided
        if not self.features_to_use:
            self.features_to_use = [c for c in df.columns if c not in ('wallet_pk','label','roi_24h','block_time')]
            logging.info(f"No features_to_use provided. Using default: {self.features_to_use}")

        # --- Data Validation ---
        # Ensure necessary columns exist
        required_columns = [self.wallet_pk_col, self.target_roi_col, self.target_label_col]
        if self.features_to_use:
            required_columns.extend(self.features_to_use)
        else:
            # If features_to_use is None, we might infer them, but it's risky.
            # For now, let's assume all other columns are features, which needs careful consideration.
            logging.warning("'features_to_use' not specified. All columns not used as targets or IDs will be considered features. This is not recommended.")
            # Placeholder: infer features if not provided (example, excluding known non-feature columns)
            # This inference logic needs to be robust or removed in favor of explicit feature list.
            self.features_to_use = [col for col in df.columns if col not in [self.target_roi_col, self.target_label_col, self.wallet_pk_col]]
            if not self.features_to_use:
                logging.error("No features could be inferred. Please specify 'features_to_use'.")
                return
            logging.info(f"Inferred features to use: {self.features_to_use}")

        for col in required_columns:
            if col not in df.columns:
                logging.error(f"Required column '{col}' not found in the DataFrame. Cannot proceed.")
                # Or raise ValueError
                return
        logging.info("All required columns are present in the DataFrame.")

        # --- Processing by Wallet ---
        logging.info(f"Grouping data by '{self.wallet_pk_col}' and creating rolling window sequences.")
        # Group by wallet public key
        grouped_by_wallet = df.groupby(self.wallet_pk_col)
        
        num_wallets_processed = 0
        total_sequences_created = 0

        for wallet_id, wallet_df in grouped_by_wallet:
            num_wallets_processed += 1
            # logging.debug(f"Processing wallet ID: {wallet_id}, number of records: {len(wallet_df)}")
            
            # Ensure data is sorted by time if not already (important for sequences)
            # Assuming a 'block_time' or similar sortable column exists and was used in feature creation
            # If not, this step is crucial. For now, we assume features are already in order for a wallet.
            # wallet_df = wallet_df.sort_values(by='block_time') # Example: if 'block_time' exists

            # Select feature columns and target columns
            feature_data = wallet_df[self.features_to_use].values
            roi_data = wallet_df[self.target_roi_col].values
            label_data = wallet_df[self.target_label_col].values

            # Create rolling windows for this wallet
            # A wallet needs at least seq_len records to form one sequence.
            if len(wallet_df) >= self.seq_len:
                for i in range(len(wallet_df) - self.seq_len + 1):
                    sequence = feature_data[i : i + self.seq_len]
                    
                    # The target (label and ROI) should correspond to the *end* of the sequence or a future point.
                    # Based on typical sequence modeling, the target is often associated with the last element of the input sequence.
                    # Or, it could be the characteristics of the (seq_len+1)-th item if predicting the next step.
                    # For this implementation, we'll take the label and ROI from the *last* record in the current sequence window.
                    # This implies the model predicts based on a sequence of `seq_len` events, for the outcome at the end of these events.
                    target_label_for_sequence = label_data[i + self.seq_len - 1]
                    target_roi_for_sequence = roi_data[i + self.seq_len - 1]

                    # Convert to PyTorch tensors
                    # Ensure feature data is float, label is long (for CrossEntropyLoss), roi is float
                    try:
                        sequence_tensor = torch.tensor(sequence, dtype=torch.float32)
                        label_tensor = torch.tensor(target_label_for_sequence, dtype=torch.long)
                        roi_tensor = torch.tensor(target_roi_for_sequence, dtype=torch.float32)
                        
                        self.samples.append((sequence_tensor, label_tensor, roi_tensor))
                        total_sequences_created +=1
                    except Exception as e:
                        logging.error(f"Error converting data to tensors for wallet {wallet_id}, sequence start index {i}: {e}. Skipping this sequence.")
                        # Consider how to handle such errors: skip, fill with defaults, etc.

            # else:
                # logging.debug(f"Wallet ID: {wallet_id} has insufficient records ({len(wallet_df)}) for seq_len={self.seq_len}. Skipping.")

        logging.info(f"Finished processing data: Processed {num_wallets_processed} wallets, created {total_sequences_created} sequences.")
        if not self.samples:
            logging.warning("No samples were created. The dataset is empty. Check data, seq_len, and processing logic.")

    def __len__(self):
        """Returns the total number of samples (sequences) in the dataset."""
        return len(self.samples)

    def __getitem__(self, idx):
        """Returns the sample (sequence, label, ROI) at the given index.

        Args:
            idx (int): The index of the sample to retrieve.

        Returns:
            tuple: (sequence_tensor, label_tensor, roi_tensor)
        """
        if not 0 <= idx < len(self.samples):
            logging.error(f"Index {idx} out of bounds for dataset of length {len(self.samples)}.")
            raise IndexError(f"Index {idx} out of bounds.")
        return self.samples[idx]

# Example Usage (for testing or demonstration)
if __name__ == '__main__':
    logging.info("Running example usage of TradeDataset...")

    # --- Create a dummy Parquet file for testing ---
    DUMMY_PARQUET_PATH = "dummy_features.parquet"
    NUM_ROWS = 1000
    NUM_WALLETS = 20
    SEQ_LEN_EXAMPLE = 10 # Shorter seq_len for easier dummy data generation
    FEATURE_DIM = 5 # Number of features

    logging.info(f"Creating a dummy Parquet file at: {DUMMY_PARQUET_PATH}")
    # Create sample data
    data = {
        'wallet_pk': [f'wallet_{i % NUM_WALLETS}' for i in range(NUM_ROWS)],
        # Generate some features (e.g., feature_0, feature_1, ...)
        **{f'feature_{j}': np.random.rand(NUM_ROWS) for j in range(FEATURE_DIM)},
        'roi_24h': np.random.randn(NUM_ROWS) * 0.1, # Example ROI data
        'label': np.random.randint(0, 2, size=NUM_ROWS) # Example binary labels (0 or 1)
    }
    dummy_df = pd.DataFrame(data)
    
    # Add a time column for sorting (optional, but good practice for sequential data)
    # dummy_df['block_time'] = pd.to_datetime(np.arange(NUM_ROWS), unit='s', origin='2023-01-01')
    # dummy_df = dummy_df.sort_values(by=['wallet_pk', 'block_time']).reset_index(drop=True)

    try:
        dummy_df.to_parquet(DUMMY_PARQUET_PATH, index=False)
        logging.info(f"Dummy Parquet file created with {len(dummy_df)} rows and {NUM_WALLETS} unique wallets.")
    except Exception as e:
        logging.error(f"Failed to create dummy Parquet file: {e}")
        exit()
    # --- End of dummy Parquet file creation ---

    # Define features to use from the dummy data
    example_features = [f'feature_{j}' for j in range(FEATURE_DIM)]

    # Instantiate the dataset
    logging.info("Instantiating TradeDataset with dummy data...")
    try:
        trade_dataset = TradeDataset(
            parquet_file_path=DUMMY_PARQUET_PATH, 
            seq_len=SEQ_LEN_EXAMPLE, 
            features_to_use=example_features,
            target_roi_col='roi_24h',
            target_label_col='label',
            wallet_pk_col='wallet_pk'
        )
        logging.info(f"TradeDataset instantiated. Number of samples: {len(trade_dataset)}")
    except Exception as e:
        logging.error(f"Error instantiating TradeDataset: {e}")
        exit()

    if len(trade_dataset) == 0:
        logging.warning("Dataset is empty after initialization. Check dummy data generation or dataset logic.")
    else:
        # Get a sample item
        sample_idx = 0
        logging.info(f"Fetching sample item at index {sample_idx}...")
        try:
            sequence, cls_label, roi = trade_dataset[sample_idx]
            logging.info(f"Sample {sample_idx} retrieved successfully.")
            logging.info(f"  Sequence shape: {sequence.shape}") # Expected: (SEQ_LEN_EXAMPLE, FEATURE_DIM)
            logging.info(f"  Class label: {cls_label.item()} (dtype: {cls_label.dtype})")
            logging.info(f"  ROI value: {roi.item()} (dtype: {roi.dtype})")
        except IndexError as e:
            logging.error(f"Error fetching sample item at index {sample_idx}: {e}")
        except Exception as e:
            logging.error(f"An unexpected error occurred while fetching a sample: {e}")

    # --- Test with DataLoader ---
    logging.info("Testing TradeDataset with PyTorch DataLoader...")
    BATCH_SIZE_EXAMPLE = 4
    if len(trade_dataset) > 0:
        try:
            data_loader = DataLoader(trade_dataset, batch_size=BATCH_SIZE_EXAMPLE, shuffle=True, num_workers=0) # num_workers=0 for simplicity in example
            logging.info(f"DataLoader created with batch_size={BATCH_SIZE_EXAMPLE}.")

            # Iterate over a few batches
            num_batches_to_check = min(3, len(data_loader))
            logging.info(f"Iterating over {num_batches_to_check} batches from DataLoader...")
            for i, batch in enumerate(data_loader):
                if i >= num_batches_to_check:
                    break
                
                x_batch, y_cls_batch, y_roi_batch = batch
                logging.info(f"Batch {i+1}:")
                logging.info(f"  x_batch shape: {x_batch.shape}") # Expected: (BATCH_SIZE_EXAMPLE, SEQ_LEN_EXAMPLE, FEATURE_DIM)
                logging.info(f"  y_cls_batch shape: {y_cls_batch.shape}, dtype: {y_cls_batch.dtype}") # Expected: (BATCH_SIZE_EXAMPLE,)
                logging.info(f"  y_roi_batch shape: {y_roi_batch.shape}, dtype: {y_roi_batch.dtype}")   # Expected: (BATCH_SIZE_EXAMPLE,)
            logging.info("DataLoader iteration test complete.")
        except Exception as e:
            logging.error(f"Error during DataLoader test: {e}")
    else:
        logging.warning("Skipping DataLoader test as the dataset is empty.")

    # Clean up dummy file
    try:
        import os
        os.remove(DUMMY_PARQUET_PATH)
        logging.info(f"Cleaned up dummy Parquet file: {DUMMY_PARQUET_PATH}")
    except Exception as e:
        logging.error(f"Error cleaning up dummy Parquet file: {e}")

    logging.info("model/dataset.py example usage finished.") 