import pandas as pd
import os

def prepare_fraud_data():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    input_path = os.path.join(script_dir, 'data', 'fraudTrain.csv')
    output_path = os.path.join(script_dir, 'data', 'processed_fraud.csv')

    # Load data
    df = pd.read_csv(input_path, nrows=10000)

    # CREATE THE ID COLUMN: This fixes the 'ID1' string error
    # We use the dataframe index as a unique integer ID
    df['txn_id'] = df.index 

    # Feature Engineering
    df['trans_date_trans_time'] = pd.to_datetime(df['trans_date_trans_time'])
    df['hour'] = df['trans_date_trans_time'].dt.hour
    df['category_idx'] = df['category'].astype('category').cat.codes

    # Balance the dataset (Keep all fraud, sample normal)
    fraud = df[df['is_fraud'] == 1]
    non_fraud = df[df['is_fraud'] == 0].sample(n=min(len(df)-len(fraud), 2000))
    processed_df = pd.concat([fraud, non_fraud]).sample(frac=1).reset_index(drop=True)

    # Save
    processed_df.to_csv(output_path, index=False)
    print(f"Processed file created with {len(processed_df)} rows and 'txn_id' column.")

if __name__ == "__main__":
    prepare_fraud_data()