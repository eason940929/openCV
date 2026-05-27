import pandas as pd

try:
    df = pd.read_csv('SuperMarket Analysis.csv')
except FileNotFoundError:
    df = pd.read_csv('supermarket_sales.csv')

print(f"原始資料總筆數: {len(df)} 筆")
print("\n--- 前五筆資料預覽 ---")
print(df.head())

if 'Total' in df.columns and 'Sales' not in df.columns:
    df = df.rename(columns={'Total': 'Sales'})

filtered_df = df[df['Branch'].str.startswith('A', na=False) & (df['Customer type'] == 'Member')].copy()
print(f"\n篩選後的資料筆數 (Branch 為 A開頭 且 Customer type 為 Member): {len(filtered_df)} 筆")

product_summary = filtered_df.groupby('Product line').agg(
    Sales=('Sales', 'sum'),
    Rating=('Rating', 'mean')
).round(2).reset_index()

city_gender_summary = filtered_df.groupby(['City', 'Gender']).agg(
    平均銷售額=('Sales', 'mean'),
    交易筆數=('Sales', 'count')
).round(2).reset_index()

print("\n--- 依 City 與 Gender 分組計算結果 ---")
print(city_gender_summary.to_string(index=False))

highest_sales_product = product_summary.loc[product_summary['Sales'].idxmax()]
print("\n--- 銷售額最高的產品線分析 ---")
print(f"總銷售額最高的產品線為: {highest_sales_product['Product line']}")
print(f"其總銷售額為: {highest_sales_product['Sales']}")

product_summary.to_csv('0520_pandas_3OK.CSV', index=False, encoding='utf-8-sig')
print("\n[成功] 已將各產品線的彙總結果輸出至 '0520_pandas_3OK.CSV' 檔案。")