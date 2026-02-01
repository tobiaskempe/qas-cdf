"""
Quantum Annealing for Chromatin Domain Sampling
===============================================

This script:
1. Loads learned parameters (h, J, K) representing epigenetic interactions.
2. Constructs an Ising Model Hamiltonian representing the chromatin fiber.
3. Embeds the problem onto a D-Wave Quantum Processor.
4. Samples low-energy configurations (Chromatin states).

Author: Tobias Kempe
Updated: 01.02.2026
"""

import numpy as np
import networkx as nx
import minorminer
#import neal
from dwave.system import DWaveSampler, EmbeddingComposite
from collections import defaultdict
import matplotlib.pyplot as plt

# --- CONFIGURATION ---

# Epigenetic Marks (from Paper Fig. 24)
MARKS = [
    'H3K9me3', 'H3K27me3', 'H4K20me1', 'H3K79me2', 
    'H3K36me3', 'H3K4me1', 'H3K4me2', 'H3K4me3', 
    'H3K9ac', 'H3K27ac', 'DNase', 'H2A.Z'
]

# Physical System Parameters
N_NUCLEOSOMES = 25      # Number of nucleosome sites (N)
L_INTERACTION = 5       # Interaction range (L)
N_MARKS = len(MARKS)    # Number of mark types (M)

def load_parameters(filepath):
    """
    Loads and parses the raw parameter file.
    
    The file is expected to be a (M, 18) array where for each mark m:
    - col 0:      h (local field/bias)
    - col 1..12:  J (interaction with other marks)
    - col 13..17: K (interaction spatial distance 1..5)
    """
    try:
        raw_data = np.load(filepath, allow_pickle=True)
        print(f"Loaded parameters from {filepath} with shape {raw_data.shape}")
    except FileNotFoundError:
        raise FileNotFoundError(f"Parameter file {filepath} not found. Please ensure it is in the same directory.")

    # Splitting the array based on the 1+12+5 structure
    h_raw = raw_data[:, 0]
    J_raw = raw_data[:, 1:13]
    K_raw = raw_data[:, 13:]

    # J is treated as a masked array in the original logic (using only lower triangle)
    # We apply a mask where index >= m to mimic 'np.triu' masking behavior from original code
    mask = np.triu(np.ones((N_MARKS, N_MARKS)), k=0)
    J_masked = np.ma.masked_array(J_raw, mask=mask)

    return {'h': h_raw, 'J': J_masked, 'K': K_raw}

def build_hamiltonian(params):
    """
    Constructs the linear (h) and quadratic (J) biases for the D-Wave sampler.
    Corresponds to the Hamiltonian definition in the paper.
    """
    print("Building Hamiltonian...")
    
    # Scaling factors observed in original code
    h_params = params['h'] / 2
    J_params = params['J'] / 4
    K_params = params['K'] / 4

    # 1. Calculate effective linear bias 'h' per mark
    # The original code adjusts 'h' based on the sum of interactions J
    h_adjusted = h_params.copy()
    for m in range(N_MARKS):
        # Sum of valid (unmasked) interactions involving m
        row_sum = np.sum(np.ma.compressed(params['J'][m, :]))
        col_sum = np.sum(np.ma.compressed(params['J'][:, m]))
        h_adjusted[m] += (row_sum + col_sum) / 4

    # D-Wave expects a dictionary for linear biases: h[qubit_index] -> bias
    h_dict = defaultdict(float) 
    for n in range(N_NUCLEOSOMES):
        for m in range(N_MARKS):
            qubit_idx = n * N_MARKS + m
            h_dict[qubit_idx] = h_adjusted[m]

    # 2. Calculate Quadratic Couplings 'J' (Interactions)
    J_dict = defaultdict(float)

    # A. Intra-nucleosome correlation (same site n, different marks m, k)
    for n in range(N_NUCLEOSOMES):
        for m in range(N_MARKS):
            for k in range(m): # Iterate lower triangle (k < m)
                u = n * N_MARKS + m
                v = n * N_MARKS + k
                # J_params is masked, so we access data directly or ensure we use valid indices
                val = J_params.data[m, k] 
                if val != 0:
                    J_dict[(u, v)] = val

    # B. Inter-nucleosome correlation (sites n and n+l, dependent on mark type)
    for n in range(N_NUCLEOSOMES):
        for m in range(N_MARKS):
            # Interaction range L (e.g., 1 to 5 neighbors)
            for l in range(1, L_INTERACTION + 1):
                u = n * N_MARKS + m
                # Periodic boundary condition or linear? Code used modulo: ((n+l)%N)
                v = ((n + l) % N_NUCLEOSOMES) * N_MARKS + m
                
                weight = K_params[m, l-1]
                
                if u < v:
                    J_dict[(u, v)] += weight
                else:
                    J_dict[(v, u)] += weight

    return h_dict, J_dict

def run_quantum_annealing(h, J, num_reads=100):
    """
    Submits the problem to the D-Wave Quantum Annealer.
    Requires D-Wave Ocean SDK configuration (API token).
    """
    print(f"Submitting to D-Wave... (Reads: {num_reads})")
    
    try:
        # Use EmbeddingComposite to automatically map our logical graph to the QPU topology
        # 'Advantage_system' is the newer Pegasus graph, 'DW_2000Q' is Chimera.
        # We try to use the default solver available to the user's API token.
        sampler = EmbeddingComposite(DWaveSampler()) 
        #sampler = neal.SimulatedAnnealingSampler()
        
        response = sampler.sample_ising(
            h, 
            J, 
            num_reads=num_reads,
            label='Chromatin Sampling'
        )
        
        print("Sampling complete.")
        return response
        
    except ValueError as e:
        print("\nERROR: D-Wave Solver not found or API setup missing.")
        print("Ensure you have set up 'dwave config create' or set the DWAVE_API_TOKEN environment variable.")
        print(f"Details: {e}")
        return None

def plot_chromatin_state(state_matrix, title="Sampled Chromatin State"):
    """
    Plots a binary matrix where:
    - X-axis: Epigenetic Marks
    - Y-axis: Nucleosome Positions
    - Color: Active (1) vs Inactive (0/ -1)
    """
    n_nucleosomes, n_marks = state_matrix.shape
    
    plt.figure(figsize=(10, 8))
    
    # Create Heatmap
    # We map -1 to 0 for better visualization if spins are {-1, 1}
    display_matrix = np.where(state_matrix == -1, 0, state_matrix)
    
    plt.imshow(display_matrix, cmap='Blues', aspect='auto', interpolation='nearest')
    
    # Axis formatting
    plt.xticks(range(len(MARKS)), MARKS, rotation=45, ha='right')
    plt.xlabel("Epigenetic Marks")
    
    plt.yticks(range(0, n_nucleosomes, 5)) # Label every 5th nucleosome
    plt.ylabel("Nucleosome Position (Index)")
    
    plt.title(title)
    plt.colorbar(label="Occupancy (1=Present, 0=Absent)")
    plt.tight_layout()
    plt.show()

def main():
    # 1. Load Data
    param_file = 'model_parameters.npy' 
    
    # Check if file exists, if not, warn user (for this demo, we assume the user provides it)
    try:
        params = load_parameters(param_file)
    except Exception as e:
        print(f"Could not load parameters: {e}")
        return

    # 2. Build Model
    h, J = build_hamiltonian(params)
    print(f"Hamiltonian constructed: {len(h)} linear terms, {len(J)} quadratic terms.")

    # 3. Run Sampling
    response = run_quantum_annealing(h, J, num_reads=100)

    # 4. Process Results (Example)
    if response:
        best_sample = response.first.sample
        energy = response.first.energy
        print(f"Lowest energy found: {energy}")
        # Convert flat qubit list back to (N, M) matrix for visualization
        state_matrix = np.array([best_sample[i] for i in range(N_NUCLEOSOMES * N_MARKS)])
        state_matrix = state_matrix.reshape((N_NUCLEOSOMES, N_MARKS))
        plot_chromatin_state(state_matrix, title="Sampled Chromatin State")
        print("State Matrix shape:", state_matrix.shape)

if __name__ == "__main__":
    main()
