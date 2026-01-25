import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import os

# ================= CONFIGURATION =================
FILE_NAME = "test_3cu4_4du4.csv"  # <--- Update if your filename is different

# ================= PLOTTING FUNCTION =================
def generate_dashboard(df):
    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(16, 15), sharex=True)
    plt.subplots_adjust(hspace=0.3)

    # --- 1. NETWORK THROUGHPUT (The Victim) ---
    # Find bitrate columns
    brate_cols = [c for c in df.columns if "dl_brate" in c]
    if brate_cols:
        df['Total_Throughput'] = df[brate_cols].sum(axis=1) / 1e6 # Convert to Mbps
        ax1.plot(df['Timestamp'], df['Total_Throughput'], color='green', linewidth=1.5, label='Total DL Bitrate (Mbps)')
    
    ax1.set_title("1. Network Health (Throughput)", fontsize=14, fontweight='bold')
    ax1.set_ylabel("Mbps", fontweight='bold')
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc='upper right')

    # Highlight Network Stress Zones (Type 3)
    net_stress_cols = [c for c in df.columns if "stressType" in c]
    is_net_stress = df[net_stress_cols].eq(3).any(axis=1)
    ax1.fill_between(df['Timestamp'], 0, df['Total_Throughput'].max(), where=is_net_stress, color='red', alpha=0.2, label='Network Attack')


    # --- 2. CPU USAGE (CU vs DU Separation) ---
    # Filter columns for CU and DU specifically
    cu_cpu_cols = [c for c in df.columns if "cpu" in c and "srscu" in c]
    du_cpu_cols = [c for c in df.columns if "cpu" in c and "srsdu" in c]

    # Sum them up (in case multiple queries or cores)
    if cu_cpu_cols: df['CU_CPU_Total'] = df[cu_cpu_cols].sum(axis=1)
    if du_cpu_cols: df['DU_CPU_Total'] = df[du_cpu_cols].sum(axis=1)

    # Plot
    if 'CU_CPU_Total' in df: 
        ax2.plot(df['Timestamp'], df['CU_CPU_Total'], label='CU (Central Unit)', color='blue', linewidth=2)
    if 'DU_CPU_Total' in df: 
        ax2.plot(df['Timestamp'], df['DU_CPU_Total'], label='DU (Distributed Unit)', color='orange', linewidth=2)

    ax2.set_title("2. CPU Stress (Who is spiking?)", fontsize=14, fontweight='bold')
    ax2.set_ylabel("Cores / Usage", fontweight='bold')
    ax2.legend(loc='upper right')
    ax2.grid(True, alpha=0.3)

    # Highlight CPU Stress Zones (Type 1)
    is_cpu_stress = df[net_stress_cols].eq(1).any(axis=1)
    ax2.fill_between(df['Timestamp'], 0, ax2.get_ylim()[1], where=is_cpu_stress, color='orange', alpha=0.2, label='CPU Attack')


    # --- 3. MEMORY USAGE (CU vs DU Separation) ---
    cu_mem_cols = [c for c in df.columns if "memory" in c and "srscu" in c]
    du_mem_cols = [c for c in df.columns if "memory" in c and "srsdu" in c]

    # Normalize to GB for readability
    if cu_mem_cols: df['CU_Mem_Total'] = df[cu_mem_cols].sum(axis=1) / 1e9
    if du_mem_cols: df['DU_Mem_Total'] = df[du_mem_cols].sum(axis=1) / 1e9

    if 'CU_Mem_Total' in df:
        ax3.plot(df['Timestamp'], df['CU_Mem_Total'], label='CU Memory', color='blue', linewidth=2)
    if 'DU_Mem_Total' in df:
        ax3.plot(df['Timestamp'], df['DU_Mem_Total'], label='DU Memory', color='orange', linewidth=2)

    ax3.set_title("3. Memory Leak (Who is leaking?)", fontsize=14, fontweight='bold')
    ax3.set_ylabel("GB Usage", fontweight='bold')
    ax3.legend(loc='upper right')
    ax3.grid(True, alpha=0.3)

    # Highlight Memory Stress Zones (Type 2)
    is_mem_stress = df[net_stress_cols].eq(2).any(axis=1)
    ax3.fill_between(df['Timestamp'], 0, ax3.get_ylim()[1], where=is_mem_stress, color='purple', alpha=0.2, label='Memory Attack')

    # --- FORMATTING ---
    ax3.xaxis.set_major_formatter(mdates.DateFormatter('%H:%M:%S'))
    fig.autofmt_xdate()
    
    output_img = "dashboard_container_split.png"
    plt.savefig(output_img)
    print(f"✅ Dashboard generated: {output_img}")
    plt.close()

# ================= MAIN =================
if __name__ == "__main__":
    if not os.path.exists(FILE_NAME):
        print(f"❌ File {FILE_NAME} not found!")
    else:
        print(f"Loading {FILE_NAME}...")
        try:
            df = pd.read_csv(FILE_NAME)
            df['Timestamp'] = pd.to_datetime(df['Timestamp'])
            generate_dashboard(df)
        except Exception as e:
            print(f"Error: {e}")