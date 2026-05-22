import matplotlib.pyplot as plt
import matplotlib.animation as animation
import subprocess
import argparse
import numpy as np
import re
import os

# log_path = "./logfile.log"  # Replace with the actual log file path

# Setup global plot style
plt.rcParams.update({
	'font.family': 'sans-serif',
	'font.sans-serif': ['DejaVu Sans'],  # or another font listed as available
	'font.size': 12,
	'axes.titlesize': 14,
	'axes.titleweight': 'bold'
})

def get_e2e_delay_averages(log_path):
	try:
		# Check if the log file exists
		if not os.path.isfile(log_path):
			raise FileNotFoundError(f"Log file '{log_path}' not found.")

		# Retrieve the last 6 lines of the log file
		output = subprocess.run(["tail", "-n", "6", log_path], capture_output=True, text=True, check=True)
	except FileNotFoundError as e:
		print(e)
		return []  # Return empty list if the file is not found
	except subprocess.CalledProcessError as e:
		print(f"Failed to load the log file: {e}")
		return []  # Return empty list if there's an issue running the subprocess

	# Split the output into individual lines
	lines = output.stdout.strip().split("\n")

	delay_averages = []
	for line in lines:
		# Search for the e2e_avg_delay value in each line
		delay_match = re.search(r"e2e_avg_delay:(\d+)", line)
		if delay_match:
			delay = int(delay_match.group(1))
			average_delay = delay / 1000  # Convert ns to us
			delay_averages.append(average_delay)

	return delay_averages

def animate(i, log_path):
	delay_averages = get_e2e_delay_averages(log_path)

	if delay_data != []:
		if(delay_averages[-1] > 3 * np.mean(delay_data)):
			return

	if delay_averages:
		x_data.append(i)
		delay_data.append(delay_averages[-1])

		ax.clear()

		ax.plot(x_data, delay_data, color='green', linewidth=2, label='E2E Delay')

		ax.set_title("VBSLite E2E Delay Average Results (300Topics)", fontsize=14,  pad = 10, fontweight='bold')
		ax.set_ylabel("E2E Delay (us)")
		ax.set_xlabel("Time (seconds)")
		ax.set_xlim(0, i + 10)
		ax.set_ylim(-50, max(delay_data, default=0)+ 100)

		ax.spines['top'].set_visible(False)
		ax.spines['right'].set_visible(False)

		ax.annotate('', xy=(1.01, 0), xycoords='axes fraction',
					xytext=(1.0, 0),
					arrowprops=dict(arrowstyle="->", color='black'))
		ax.annotate('', xy=(0, 1.01), xycoords='axes fraction',
					xytext=(0, 1.0),
					arrowprops=dict(arrowstyle="->", color='black'))

		ax.legend(loc='upper right', frameon=True, framealpha=0.95, edgecolor='#333333')


def main():
	global ax, x_data, delay_data

	x_data, delay_data = [], []
	parser = argparse.ArgumentParser(description='Process log file for RAM usage.')
	parser.add_argument('-f', '--file', required=True, help='Path to the log file')

	args = parser.parse_args()

	fig, ax = plt.subplots(figsize=(10, 6))

	plt.tight_layout()
	plt.subplots_adjust(left=0.1, right=0.9, bottom=0.1, top=0.9)  # 调整坐标轴与界面的距离

	# Disable frame caching
	ani = animation.FuncAnimation(fig, animate, fargs=(args.file,), interval=500, cache_frame_data=False)

	plt.show()

if __name__ == "__main__":
	main()