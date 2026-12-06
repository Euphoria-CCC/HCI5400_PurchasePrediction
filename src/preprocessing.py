import pandas as pd

# 1. Loading dataset
df = pd.read_csv('online_shoppers_intention.csv')

# 2. Inspect structure and missing values
print(df.info())
print(df.isnull().sum())

# 3. Standardize column headers (lowercase, no spaces)
df.columns = df.columns.str.strip().str.lower().str.replace(' ', '_')

# 4. Handle missing values (drop rows or fill with defaults)
df = df.dropna(subset=['important_column'])
df['numeric_column'] = df['numeric_column'].fillna(df['numeric_column'].median())

# 5. Remove duplicate rows
df = df.drop_duplicates()

# 6. Fix data types (convert string currency/percentages to numbers)
df['price'] = df['price'].replace(r'[\$,]', '', regex=True).astype(float)

# 7. Export the cleaned dataset
df.to_csv('cleaned_data.csv', index=False)
