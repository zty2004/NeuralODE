import numpy as np
import matplotlib.pyplot as plt
import os
import argparse
import glob

def load_and_plot(method_name, output_dir="./outputs/points", img_dir="./img"):
    pattern = os.path.join(output_dir, f"{method_name}*.csv")
    csv_files = sorted(glob.glob(pattern))
    
    if not csv_files:
        print(f"No CSV files found for method {method_name}")
        return
    
    plt.figure(figsize=(10, 6), dpi=150)
    
    for csv_file in csv_files:
        label = os.path.basename(csv_file).replace(".csv", "")
        if "_p" in label:
            label = f"{method_name.upper()} (stability)"
        else:
            label = f"{method_name.upper()} (standard)"
        
        data = np.loadtxt(csv_file, delimiter=',', skiprows=1)
        x = data[:, 0]
        y = data[:, 1]
        plt.plot(x, y, label=label)
    
    plt.xlabel('x')
    plt.ylabel('y')
    plt.title(f'Comparison of {method_name.upper()} Methods')
    plt.grid(True)
    plt.legend()
    output_path = os.path.join(img_dir, f"{method_name}_comparison.png")
    plt.savefig(output_path)
    plt.close()
    print(f"Saved comparison plot to {output_path}")

if __name__ == "__main__":
    methods = ['ab', 'am', 'rk4', 'adaptive_rk', 'mlp']
    for method in methods:
        load_and_plot(method)