import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import os
import re

# ================= CONFIGURATION =================
FILE_NAME = "test_3cu4_4du4.csv"  # <--- Update if needed

# ================= HELPER FUNCTIONS =================
def find_col(df, keywords):
    """Finds a column containing ALL keywords (case-insensitive)"""
    for col in df.columns:
        if all(k.lower() in col.lower() for k in keywords):
            return col
    return None

def find_all_cols(df, keywords):
    """Finds ALL columns containing ALL keywords"""
    return [col for col in df.columns if all(k.lower() in col.lower() for k in keywords)]

def plot_container_forensics(df, container_name):
    print(f"--- Generating Forensic Report for {container_name} ---")
    
    # 1. Identify Stress Columns for this Container
    stress_col = find_col(df, [container_name, "stressType"])
    if not stress_col:
        print(f"Skipping {container_name}: No stress data found.")
        return

    # 2. Identify Metric Columns for this Container
    # CPU: Look for name="container_name" AND "cpu"
    # Note: We use flexible matching because headers are complex
    cpu_col = find_col(df, [f'name=""{container_name}""', "cpu_user_seconds"])
    if not cpu_col: cpu_col = find_col(df, [container_name, "cpu"]) # Fallback

    # Memory: Look for name="container_name" AND "memory_usage"
    mem_col = find_col(df, [f'name=""{container_name}""', "memory_usage"])
    if not mem_col: mem_col = find_col(df, [container_name, "memory"]) # Fallback

    # Network: This is tricky. Throughput is usually PER UE (RNTI), not per DU container.
    # However, if this is a DU, its failures affect the TOTAL throughput.
    # We will plot TOTAL Network Throughput as a reference for DUs.
    net_cols = find_all_cols(df, ["dl_brate"])
    
    # 3. Setup Plot (3 Rows: CPU, Mem, Network Context)
    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(16, 12), sharex=True)
    plt.subplots_adjust(hspace=0.3)
    
    # --- ROW 1: CPU Health ---
    if cpu_col:
        ax1.plot(df['Timestamp'], df[cpu_col], color='#1f77b4', linewidth=1.5, label=f'{container_name} CPU')
        ax1.set_ylabel("CPU Usage", fontweight='bold')
        
        # Highlight CPU Stress (Type 1)
        is_cpu_stress = df[stress_col] == 1
        ax1.fill_between(df['Timestamp'], 0, df[cpu_col].max(), where=is_cpu_stress, 
                         color='orange', alpha=0.3, label='CPU Attack Active')
        ax1.legend(loc='upper right')
    else:
        ax1.text(0.5, 0.5, "No CPU Metric Found", ha='center', transform=ax1.transAxes)

    ax1.set_title(f"Forensic Analysis: {container_name}", fontsize=16, fontweight='bold')
    ax1.grid(True, alpha=0.3)

    # --- ROW 2: Memory Health ---
    if mem_col:
        # Convert to GB for readability
        mem_data = df[mem_col] / 1e9
        ax2.plot(df['Timestamp'], mem_data, color='#9467bd', linewidth=1.5, label=f'{container_name} Memory (GB)')
        ax2.set_ylabel("Memory (GB)", fontweight='bold')

        # Highlight Memory Stress (Type 2)
        is_mem_stress = df[stress_col] == 2
        ax2.fill_between(df['Timestamp'], 0, mem_data.max(), where=is_mem_stress, 
                         color='purple', alpha=0.3, label='Memory Attack Active')
        ax2.legend(loc='upper right')
    else:
        ax2.text(0.5, 0.5, "No Memory Metric Found", ha='center', transform=ax2.transAxes)
    ax2.grid(True, alpha=0.3)

    # --- ROW 3: Network Context ---
    # We plot Total Throughput to see if this container's failure impacted the network
    if net_cols:
        total_throughput = df[net_cols].sum(axis=1) / 1e6 # Mbps
        ax3.plot(df['Timestamp'], total_throughput, color='green', linewidth=1, label='Global Network Throughput')
        ax3.set_ylabel("Throughput (Mbps)", fontweight='bold')
        
        # Highlight Network Stress (Type 3) ON THIS CONTAINER
        is_net_stress = df[stress_col] == 3
        ax3.fill_between(df['Timestamp'], 0, total_throughput.max(), where=is_net_stress, 
                         color='red', alpha=0.3, label=f'{container_name} Network Attack')
        ax3.legend(loc='upper right')
    else:
        ax3.text(0.5, 0.5, "No Throughput Data Found", ha='center', transform=ax3.transAxes)
    ax3.grid(True, alpha=0.3)

    # --- Formatting ---
    ax3.xaxis.set_major_formatter(mdates.DateFormatter('%H:%M'))
    fig.autofmt_xdate()
    
    # Save
    safe_name = container_name.replace(":", "_").replace("/", "_")
    filename = f"forensic_{safe_name}.png"
    plt.savefig(filename)
    print(f"✅ Saved: {filename}")
    plt.close()

# ================= MAIN =================
if __name__ == "__main__":
    if not os.path.exists(FILE_NAME):
        print(f"❌ File {FILE_NAME} not found!")
        exit()

    print(f"Loading {FILE_NAME}...")
    try:
        df = pd.read_csv(FILE_NAME)
        df['Timestamp'] = pd.to_datetime(df['Timestamp'])
        
        # 1. Auto-Discover Containers
        # Look for columns ending in "_stressType"
        stress_cols = [c for c in df.columns if "_stressType" in c]
        containers = [c.replace("_stressType", "") for c in stress_cols]
        
        print(f"🔎 Found {len(containers)} Containers with Stress Data: {containers}")
        
        # 2. Generate Report per Container
        for container in containers:
            plot_container_forensics(df, container)
            
    except Exception as e:
        print(f"❌ Error: {e}")