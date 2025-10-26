# File: main.py
import torch
from torch.utils.data import TensorDataset, DataLoader
from sklearn.preprocessing import StandardScaler
import numpy as np
import pandas as pd

# --- 1. Import project modules ---
from ml.utils.data_utils import (
    read_data,
    handle_outliers,
    to_train_val,
    generate_time_lags,
    scale_features,
    get_data_by_area,
    remove_identifiers,
    to_torch_dataset
)
from ml.models.lstm import LSTM
from ml.fl.server.server import Server
from ml.fl.client_proxy import SimpleClientProxy
from ml.fl.torch_client import TorchRegressionClient

def main():
    print("Starting FL Simulation using the project's utility pipeline...")

    # --- 2. Define Parameters for the Data Pipeline ---
    # CHANGED: Updated data path to match new folder structure
    DATA_PATH = "dataset/full_dataset.csv" 
    CLIENT_IDENTIFIER = "District"
    TARGET_COLUMNS = ['down', 'up', 'rb_down', 'rb_up', 'rnti_count']
    # TARGET_COLUMNS = ['TB_dl', 'TB_ul', 'RB_dl', 'RB_ul', 'RNTI_c']
    NUM_LAGS = 10

    # --- 3. Run the Data Processing Pipeline ---
    # Step 3.1: Read the data
    full_df = read_data(DATA_PATH)

    # Step 3.2: Handle outliers
    full_df = handle_outliers(full_df, columns=TARGET_COLUMNS, identifier=CLIENT_IDENTIFIER)

    # Step 3.3: Split data into training and validation sets
    train_df, val_df = to_train_val(full_df, train_size=0.8, identifier=CLIENT_IDENTIFIER)

    # Step 3.4: Create lagged features
    X_train_lags = generate_time_lags(train_df, n_lags=NUM_LAGS, identifier=CLIENT_IDENTIFIER)
    y_train_lags = generate_time_lags(train_df, n_lags=NUM_LAGS, identifier=CLIENT_IDENTIFIER, is_y=True)

    X_val_lags = generate_time_lags(val_df, n_lags=NUM_LAGS, identifier=CLIENT_IDENTIFIER)
    y_val_lags = generate_time_lags(val_df, n_lags=NUM_LAGS, identifier=CLIENT_IDENTIFIER, is_y=True)
    
    # Step 3.5: Separate features from targets
    y_train = y_train_lags[TARGET_COLUMNS + [CLIENT_IDENTIFIER]]
    y_val = y_val_lags[TARGET_COLUMNS + [CLIENT_IDENTIFIER]]
    X_train = X_train_lags
    X_val = X_val_lags
    
    # Step 3.6: Scale the features
    X_train, X_val, scalers = scale_features(X_train, scaler="standard", val_data=X_val, per_area=True, identifier=CLIENT_IDENTIFIER)
    
    # Step 3.7: Split dataframes into a dictionary per client
    clients_X_train, clients_X_val, clients_y_train, clients_y_val = get_data_by_area(
        X_train, X_val, y_train, y_val, identifier=CLIENT_IDENTIFIER
    )
    
    print(f"Data processed for clients: {list(clients_X_train.keys())}")

    # --- 4. Define Model and Training Hyperparameters ---
    num_features = len([col for col in X_train.columns if col != CLIENT_IDENTIFIER]) // NUM_LAGS
    
    model = LSTM(
        input_dim=num_features,
        num_outputs=len(TARGET_COLUMNS),
        lstm_hidden_size=128,
        num_lstm_layers=2,
        layer_units=[128, 64]
    )

    local_params = {
        "epochs": 3,
        "optimizer": "adam",
        "lr": 0.001,
        "criterion": "mse",
        "device": "cpu", # Change to "cuda" if you have a GPU
        "early_stopping": False
    }

    # --- 5. Create Clients and Proxies ---
    client_proxies = []
    for cid, client_name in enumerate(clients_X_train.keys()):
        # Step 5.1: Remove identifier columns
        X_train_client, y_train_client = remove_identifiers(clients_X_train[client_name], clients_y_train[client_name])
        X_val_client, y_val_client = remove_identifiers(clients_X_val[client_name], clients_y_val[client_name])

        # Step 5.2: Convert client data to PyTorch DataLoaders
        train_loader = to_torch_dataset(X_train_client.values, y_train_client.values, num_lags=NUM_LAGS, num_features=num_features, indices=list(range(len(TARGET_COLUMNS))))
        val_loader = to_torch_dataset(X_val_client.values, y_val_client.values, num_lags=NUM_LAGS, num_features=num_features, indices=list(range(len(TARGET_COLUMNS))))

        # Step 5.3: Create the client instance
        client = TorchRegressionClient(
            cid=str(cid), net=model, 
            train_loader=train_loader, val_loader=val_loader,
            local_train_params=local_params
        )
        # Step 5.4: Wrap the client in a proxy
        proxy = SimpleClientProxy(cid=str(cid), client=client)
        client_proxies.append(proxy)

    print(f"Created {len(client_proxies)} client proxies.")

    # --- 6. Initialize and Run the Server ---
    server = Server(client_proxies=client_proxies, aggregation="fedavg")

    print("Server initialized. Starting federated training...")
    best_model_weights, history = server.fit(num_rounds=10, fraction=1.0)

    # --- 7. Display Results ---
    print("\nFederated Training Finished!")
    print(f"Best global model found at round: {history.best_epoch}")
    print(f"Best global model test loss: {history.best_loss:.4f}")

if __name__ == "__main__":
    main()


