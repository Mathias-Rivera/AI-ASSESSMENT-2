import pandas as pd
import matplotlib.pyplot as plt

# Create a DataFrame with your results
data = {
    'Metric': ['Accuracy', 'Precision', 'Recall', 'F1 Score'],
    'Score': [0.9600, 0.9655, 0.9539, 0.9596]
}

df = pd.DataFrame(data)

# Create a bar plot
df.plot(
    kind='bar',
    x='Metric',
    y='Score',
    legend=False,
    color='skyblue',
    figsize=(6, 4)
)

# Add titles and labels
plt.title('Machine Learning Model 1 Performance Metrics')
plt.ylabel('Score')
plt.ylim(0, 1)  # metrics range from 0 to 1
plt.grid(axis='y', linestyle='--', alpha=0.7)

# Show metric values on top of bars
for index, value in enumerate(df['Score']):
    plt.text(index, value + 0.02, f"{value:.2f}", ha='center')

plt.show()