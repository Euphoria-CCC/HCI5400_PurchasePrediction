# # test
#
# from pathlib import Path
# import pandas as pd
#
#
# def main():
#     # Locate the dataset relative to this script
#     project_dir = Path(__file__).resolve().parent
#     data_path = project_dir / "data" / "online_shoppers_intention.csv"
#
#     # Load the dataset
#     df = pd.read_csv(data_path)
#
#     print("Dataset loaded successfully!")
#     print(f"Number of rows: {df.shape[0]}")
#     print(f"Number of columns: {df.shape[1]}")
#
#     print("\nFirst five rows:")
#     print(df.head())
#
#     print("\nTarget variable distribution:")
#     print(df["Revenue"].value_counts())
#
#
# if __name__ == "__main__":
#     main()

