import re
import matplotlib.pyplot as plt
import sys

def extract_methods_and_times(log_file):
    method_pattern = re.compile(r'Running (\w+) with')
    time_pattern = re.compile(r'Execution time: ([\d.]+) seconds')
    
    methods = []
    times = []
    
    with open(log_file, 'r') as f:
        for line in f:
            method_match = method_pattern.search(line)
            if method_match:
                methods.append(method_match.group(1))
            time_match = time_pattern.search(line)
            if time_match:
                times.append(float(time_match.group(1)))
    
    return methods, times

def plot_execution_times(methods, times):
    plt.figure(figsize=(10, 6))
    bars = plt.bar(methods, times, color=['skyblue', 'lightgreen', 'salmon', 'gold', 'violet'])
    
    for bar in bars:
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height,
                 f'{height:.3f}s',
                 ha='center', va='bottom')
    
    plt.xlabel('Methods')
    plt.ylabel('Execution Time (seconds)')
    plt.title('Execution Time Comparison of Different Methods')
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    plt.tight_layout()
    plt.savefig('./img/rate.png')
    plt.close()

def main():
    if len(sys.argv) < 2:
        print("Usage: python3 rate.py <log_file>")
        return
    
    log_file = sys.argv[1]
    methods, times = extract_methods_and_times(log_file)
    
    print("\nResults:")
    for method, time in zip(methods, times):
        print(f"{method}: {time:.6f} seconds")
    
    plot_execution_times(methods, times)

if __name__ == "__main__":
    main()