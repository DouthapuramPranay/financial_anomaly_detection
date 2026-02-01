import pandas as pd
from sklearn.preprocessing import LabelEncoder

def preprocess_data(path):
    df = pd.read_csv(path)

    categorical_cols = [
        'transaction_type',
        'merchant_category',
        'location',
        'device_used',
        'payment_channel',
        'sender_persona'
    ]

    for col in categorical_cols:
        df[col] = LabelEncoder().fit_transform(df[col].astype(str))

    return df
