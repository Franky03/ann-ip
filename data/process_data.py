import pandas as pd 
import numpy as np

# df = pd.read_csv("Student_Performance.csv")

# df['Extracurricular Activities'] = df['Extracurricular Activities'].map({'Yes': 1, 'No': 0})

# print(df.head())

# df.dropna(inplace=True)

# df = df.reset_index(drop=True)
# df.to_csv("processed_data.csv", index=False)

# print(df)

# exit(0)

df = pd.read_csv('possum.csv')
df = df.drop(columns=['case', 'site'])
df['Pop'] = df['Pop'].map({'Vic': 1, 'other': 0})
df['sex'] = df['sex'].map({'m': 1, 'f': 0})

# transform mm to cm in hdlngth
df['hdlngth'] = df['hdlngth'] / 10
df['skullw'] = df['skullw'] / 10
df['earconch'] = df['earconch'] / 10
df['eye'] = df['eye'] / 10
df['footlgth'] = df['footlgth'] / 10

# reorder columns and put total length in the last column
df = df[['Pop', 'sex', 'age', 'hdlngth', 'skullw', 'taill', 'footlgth', 'earconch', 'eye', 'chest', 'belly', 'totlngth']]
df = df.round(2)
df = df.dropna()
df = df.drop_duplicates()
df = df.reset_index(drop=True)
df.to_csv('processed_data.csv', index=False)
print(df)