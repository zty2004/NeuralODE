import pandas as pd

def max_abs_difference(csv1, csv2):
    try:
        df1 = pd.read_csv(csv1)
        df2 = pd.read_csv(csv2)
        col1 = df1.iloc[:, 1]
        col2 = df2.iloc[:, 1]
        if len(col1) != len(col2):
            raise ValueError("Non-consistent column length")
        abs_diff = (col1 - col2).abs()
        max_diff = abs_diff.max()
        return max_diff
        
    except Exception as e:
        print(f"Errors: {e}")
        return None

if __name__ == "__main__":
    methods = ["rk4", "adaptive_rk", "ab", "am", "mlp"]
    for method in methods:
        file1 = f"outputs/points/{method}.csv"
        file2 = f"outputs/points/{method}_p.csv"
        print(file1, file2)
        result = max_abs_difference(file1, file2)
        if result is not None:
            print(f"The error of method {method} is: {result}")