
import pandas as pd

df = pd.read_csv("data/labels.csv")  # adjust if file is elsewhere
print("Label counts:")
print(df['label'].value_counts())
