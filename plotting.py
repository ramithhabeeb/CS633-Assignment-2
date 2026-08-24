import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

df = pd.read_csv('results.csv')

plt.figure(figsize=(8, 5))
sns.set_theme(style="whitegrid", font="serif")

# x='P' puts processes on the bottom axis
# y='time' plots the computation time
# hue='N' groups the boxes by grid size automatically
sns.boxplot(data=df, x='P', y='time', hue='N', palette=['#6BAED6', '#FD8D3C'])

plt.title('3D Stencil Computation Time vs Process Count')
plt.xlabel('Number of Processes (P)')
plt.ylabel('Time (seconds)')

plt.legend(title='Grid Size (N)', loc='upper left')
plt.tight_layout()

plt.savefig('boxplot_timings.png', dpi=300, bbox_inches='tight')
print("Saved boxplot_timings.png")