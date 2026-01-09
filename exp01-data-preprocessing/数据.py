import pandas as pd
file = r"D:\数据挖掘实验一\test.csv"
df = pd.read_csv(file, nrows=0)   # 只读表头
print(df.columns.tolist())