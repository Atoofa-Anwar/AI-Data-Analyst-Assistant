import pandas as pd

def highest_revenue(df):
    result = (
        df.groupby("Category")["Revenue"]
        .sum()
        .sort_values(ascending=False)
        .reset_index()
    )
    return result.iloc[0]

def lowest_revenue(df):
    result = (
        df.groupby("Category")["Revenue"]
        .sum()
        .sort_values()
        .reset_index()
    )
    return result.iloc[0]

def average_revenue(df):
    return df["Revenue"].mean()

def highest_inventory(df):
    result = (
        df.groupby("Category")["Inventory Level"]
        .mean()
        .sort_values(ascending=False)
        .reset_index()
    )
    return result.iloc[0]

def average_discount(df):
    return df["Discount"].mean()

def best_region(df):
    result = (
        df.groupby("Region")["Revenue"]
        .sum()
        .sort_values(ascending=False)
        .reset_index()
    )
    return result.iloc[0]
