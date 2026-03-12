import subprocess
import time
import os
import sys

def monitor_and_run(command, mem_limit_gb=40):
    print(f"Running command: {' '.join(command)}")
    print(f"Memory limit: {mem_limit_gb} GB")
    
    process = subprocess.Popen(command)
    pid = process.pid
    
    max_rss_gb = 0
    try:
        while process.poll() is None:
            try:
                # Sum RSS and VSZ of the parent and all child processes
                # macOS ps: rss is in 1024-byte units, vsz is in 1024-byte units
                cmd = f"ps -o rss=,vsz= -p {pid} && pgrep -P {pid} | xargs ps -o rss=,vsz="
                output = subprocess.check_output(f"({cmd}) 2>/dev/null", shell=True).decode()
                
                total_rss_kb = 0
                total_vsz_kb = 0
                for line in output.splitlines():
                    parts = line.split()
                    if len(parts) >= 2:
                        total_rss_kb += int(parts[0])
                        total_vsz_kb += int(parts[1])
                
                total_rss_gb = total_rss_kb / (1024 * 1024)
                total_vsz_gb = total_vsz_kb / (1024 * 1024)
                max_rss_gb = max(max_rss_gb, total_rss_gb)
                
                if total_rss_gb > mem_limit_gb:
                    print(f"\n[CRITICAL] Memory usage ({total_rss_gb:.2f} GB) exceeded limit ({mem_limit_gb} GB). Killing process...")
                    subprocess.call(f"pkill -P {pid}", shell=True)
                    process.terminate()
                    process.wait(timeout=5)
                    return False
                
                print(f"\rRSS: {total_rss_gb:.2f} GB | VSZ: {total_vsz_gb:.2f} GB | MAX: {max_rss_gb:.2f} GB", end="", flush=True)
                
            except Exception:
                pass
            
            time.sleep(1)
            
        print(f"\nCommand finished with exit code {process.returncode}. Peak RSS: {max_rss_gb:.2f} GB")
        return process.returncode == 0
    except KeyboardInterrupt:
        print("\nInterrupted by user. Killing...")
        process.terminate()
        return False

if __name__ == "__main__":
    def parse_args():
        import sys
        mem_limit = 60
        cmd_start = 1
        if "--mem-limit" in sys.argv:
            idx = sys.argv.index("--mem-limit")
            mem_limit = int(sys.argv[idx + 1])
            # remove those two from command
            args_before = sys.argv[1:idx]
            args_after = sys.argv[idx+2:]
            command = args_before + args_after
        else:
            command = sys.argv[1:]
        return command, mem_limit

    command, mem_limit = parse_args()
    if not command:
        print("Usage: python monitor_memory.py [--mem-limit GB] <command...>")
    else:
        monitor_and_run(command, mem_limit_gb=mem_limit)
