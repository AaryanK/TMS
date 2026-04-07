import glob
import uproot
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm
import os

# --- Configuration from main.py patterns ---
PATTERNS = [
    "/pnfs/dune/persistent/physicsgroups/dunendsim/abooth/nd-production/MicroProdN4p1/run-tms-reco/MicroProdN4p1_NDComplex_FHC.tmsreco.full/TMSRECO/0002000/0002400/*.root",
    "/pnfs/dune/persistent/physicsgroups/dunendsim/abooth/nd-production/MicroProdN4p1/run-tms-reco/MicroProdN4p1_NDComplex_FHC.tmsreco.full/TMSRECO/0002000/0002500/*.root",
]

# Features to extract from Line_Candidates and Reco_Tree
# Based on full_list.pdf
LINE_BRANCHES = [
    "NLines", "Length", "Slope_UpstreamX", "Slope_UpstreamY", 
    "Intercept_UpstreamX", "Intercept_UpstreamY", "TotalTrackEnergy", "Occupancy"
]
RECO_BRANCHES = ["TrackLength", "TrackEnergy"]
TRUTH_BRANCHES = ["PDG"]

class MuonClassifier(nn.Module):
    def __init__(self, input_dim):
        super(MuonClassifier, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
            nn.Sigmoid()
        )
        
    def forward(self, x):
        return self.net(x)

def process_file(file_path):
    """Extracts features and labels for a single file using lean loading."""
    try:
        with uproot.open(file_path) as f:
            # Check if trees exist
            if "Line_Candidates" not in f or "Reco_Tree" not in f or "Truth_Info" not in f:
                return None, None
                
            line_tree = f["Line_Candidates"]
            reco_tree = f["Reco_Tree"]
            truth_tree = f["Truth_Info"]
            
            # Load only needed branches
            line_data = line_tree.arrays(LINE_BRANCHES, library="np")
            reco_data = reco_tree.arrays(RECO_BRANCHES, library="np")
            truth_data = truth_tree.arrays(TRUTH_BRANCHES, library="np")
            
            features = []
            labels = []
            
            n_events = len(truth_data["PDG"])
            for i in range(n_events):
                # Number of lines in this event
                n_lines = line_data["NLines"][i]
                if n_lines == 0: continue # Skip if no candidates
                
                # We use the primary candidate (index 0) for features
                # Handling vector branches from Line_Candidates
                try:
                    feat = [
                        float(n_lines),
                        float(line_data["Length"][i][0]),
                        float(line_data["Slope_UpstreamX"][i][0]),
                        float(line_data["Slope_UpstreamY"][i][0]),
                        float(line_data["Intercept_UpstreamX"][i][0]),
                        float(line_data["Intercept_UpstreamY"][i][0]),
                        float(line_data["TotalTrackEnergy"][i][0]),
                        float(line_data["Occupancy"][i][0]),
                    ]
                    
                    # Add Reco_Tree features if available for this event
                    if len(reco_data["TrackLength"][i]) > 0:
                        feat.append(float(reco_data["TrackLength"][i][0]))
                        feat.append(float(reco_data["TrackEnergy"][i][0]))
                    else:
                        feat.extend([0.0, 0.0])
                        
                    # Y Data: PDG from Truth_Info
                    # We take the first particle's PDG (usually the primary)
                    pdg = abs(truth_data["PDG"][i][0]) if len(truth_data["PDG"][i]) > 0 else 0
                    label = 1 if pdg == 13 else 0
                    
                    features.append(feat)
                    labels.append(label)
                except (IndexError, ValueError):
                    continue
                    
            return np.array(features), np.array(labels)
    except Exception as e:
        print(f"Error reading {file_path}: {e}")
        return None, None

def train():
    # 1. Gather files
    files = []
    for p in PATTERNS:
        files.extend(glob.glob(p))
    
    if not files:
        print("No ROOT files found matching patterns. Check paths on VPS.")
        return

    print(f"Found {len(files)} files. Starting lean training...")

    # 2. Setup model and training
    input_dim = 10 # 8 from Line_Candidates + 2 from Reco_Tree
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = MuonClassifier(input_dim).to(device)
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.BCELoss()
    scaler = StandardScaler()
    
    # Reserve one file for validation
    val_file = files.pop()
    print(f"Using {val_file} for validation.")
    X_val, y_val = process_file(val_file)
    
    if X_val is not None and len(X_val) > 0:
        scaler.fit(X_val) # Initial fit
        X_val = scaler.transform(X_val)
        X_val_torch = torch.tensor(X_val, dtype=torch.float32).to(device)
        y_val_torch = torch.tensor(y_val, dtype=torch.float32).view(-1, 1).to(device)
    else:
        print("Validation file empty or invalid.")
        X_val = None

    # 3. Training Loop (Lean)
    epochs = 10
    for epoch in range(epochs):
        model.train()
        epoch_loss = 0
        processed_count = 0
        
        # Shuffle files each epoch
        np.random.shuffle(files)
        
        pbar = tqdm(files, desc=f"Epoch {epoch+1}/{epochs}")
        for f in pbar:
            X, y = process_file(f)
            if X is None or len(X) == 0:
                continue
            
            # Normalize
            X = scaler.transform(X)
            
            X_torch = torch.tensor(X, dtype=torch.float32).to(device)
            y_torch = torch.tensor(y, dtype=torch.float32).view(-1, 1).to(device)
            
            optimizer.zero_grad()
            outputs = model(X_torch)
            loss = criterion(outputs, y_torch)
            loss.backward()
            optimizer.step()
            
            epoch_loss += loss.item()
            processed_count += 1
            pbar.set_postfix({"loss": f"{loss.item():.4f}"})
            
        # Evaluation
        if X_val is not None:
            model.eval()
            with torch.no_grad():
                val_outputs = model(X_val_torch)
                val_predicted = (val_outputs > 0.5).float()
                correct = (val_predicted == y_val_torch).sum().item()
                acc = correct / len(y_val_torch)
                print(f"\nEpoch {epoch+1} Summary - Avg Loss: {epoch_loss/max(1, processed_count):.4f}, Val Acc: {acc:.4f}")

    # 4. Save
    torch.save({
        'model_state_dict': model.state_dict(),
        'scaler_mean': scaler.mean_,
        'scaler_scale': scaler.scale_,
    }, "muon_classifier_lean.pth")
    print("\nTraining complete. Model and scaler saved to muon_classifier_lean.pth")

if __name__ == "__main__":
    train()
