import pandas as pd
import time
import random

def transaction_stream(csv_file):
    data = pd.read_csv(csv_file)
    for i, row in data.iterrows():
        yield row.to_dict()  # send row as dict
        time.sleep(random.uniform(0.5, 2))  # simulate real-time delay
