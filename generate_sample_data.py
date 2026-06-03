import pandas as pd
import numpy as np
from datetime import datetime, timedelta

def generate_mock_data(filepath="sample_sales_data.csv", start_date="2023-01-01", days=1095):
    """
    Generates a realistic daily sales dataset for testing and demo.
    """
    np.random.seed(42)
    
    # Categories and Regions
    categories = {
        "Electronics": {"price_range": (150, 1200), "weight": 0.3},
        "Apparel": {"price_range": (20, 150), "weight": 0.25},
        "Home Appliances": {"price_range": (80, 600), "weight": 0.25},
        "Books": {"price_range": (10, 80), "weight": 0.2}
    }
    
    regions = ["North", "South", "East", "West"]
    region_weights = [0.35, 0.25, 0.20, 0.20]
    
    start_dt = datetime.strptime(start_date, "%Y-%m-%d")
    
    data = []
    
    # Generate daily records
    for day in range(days):
        current_date = start_dt + timedelta(days=day)
        month = current_date.month
        year = current_date.year
        day_of_week = current_date.weekday() # 0 is Monday, 6 is Sunday
        
        # Determine number of transactions for the day
        # Upward yearly trend + seasonal fluctuations (higher sales in Nov/Dec, lower in Jan)
        base_tx_count = 15 + (year - 2023) * 3  # Growth over years
        
        # Monthly Seasonality multiplier
        # Nov (11) and Dec (12) are peak holiday seasons.
        if month in [11, 12]:
            seasonality = 1.4
        elif month in [6, 7]: # Summer sale
            seasonality = 1.15
        elif month in [1, 2]: # Post-holiday slump
            seasonality = 0.8
        else:
            seasonality = 1.0
            
        # Weekly seasonality (higher sales on weekends)
        weekend_multiplier = 1.25 if day_of_week >= 4 else 0.95
        
        tx_count = int(np.random.poisson(base_tx_count * seasonality * weekend_multiplier))
        
        for _ in range(tx_count):
            category = np.random.choice(list(categories.keys()), p=[cat["weight"] for cat in categories.values()])
            region = np.random.choice(regions, p=region_weights)
            
            price_min, price_max = categories[category]["price_range"]
            unit_price = np.round(np.random.uniform(price_min, price_max), 2)
            
            # Quantity purchased
            if category == "Books":
                quantity = np.random.randint(1, 5)
            elif category == "Apparel":
                quantity = np.random.randint(1, 4)
            else:
                quantity = np.random.randint(1, 3)
                
            sales_amount = np.round(quantity * unit_price, 2)
            
            data.append({
                "Date": current_date.strftime("%Y-%m-%d"),
                "Product_Category": category,
                "Region": region,
                "Quantity": quantity,
                "Unit_Price": unit_price,
                "Sales_Amount": sales_amount
            })
            
    df = pd.DataFrame(data)
    df.to_csv(filepath, index=False)
    print(f"Mock sales dataset containing {len(df)} transactions generated at '{filepath}' successfully.")
    return df

if __name__ == "__main__":
    generate_mock_data()
