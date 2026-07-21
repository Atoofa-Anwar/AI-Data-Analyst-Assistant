import streamlit as st
import pandas as pd
import plotly.express as px
import ollama
from analysis import (
    highest_revenue,
    lowest_revenue,
    average_revenue,
    highest_inventory,
    average_discount,
    best_region
)

# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="AI Data Analyst Assistant",
    page_icon="📊",
    layout="wide"
)

# ==========================================
# TITLE
# ==========================================

st.title("📊 AI Data Analyst Assistant")

st.write(
    """
Welcome!

Upload your Retail Inventory CSV file to begin analysis.
"""
)

# ==========================================
# FILE UPLOAD
# ==========================================

uploaded_file = st.file_uploader(
    "📂 Upload CSV File",
    type=["csv"]
)

# ==========================================
# DATASET PREVIEW
# ==========================================
# ==========================================
# DATASET
# ==========================================

if uploaded_file is not None:

    # Read CSV
    df = pd.read_csv(uploaded_file)

    # Remove extra spaces
    df.columns = df.columns.str.strip()

    # Create Revenue Column
    df["Revenue"] = df["Price"] * df["Units Sold"]

    st.success("✅ Dataset Uploaded Successfully!")

    # ==========================================
    # DATASET PREVIEW
    # ==========================================

    st.subheader("📄 Dataset Preview")

    st.dataframe(df.head())

    # ==========================================
    # DATASET INFORMATION
    # ==========================================

    st.subheader("📌 Dataset Information")

    col1, col2 = st.columns(2)

    with col1:
        st.write(f"**Total Rows :** {df.shape[0]}")
        st.write(f"**Total Columns :** {df.shape[1]}")

    with col2:
        st.write(f"**Missing Values :** {df.isnull().sum().sum()}")
        st.write(f"**Duplicate Rows :** {df.duplicated().sum()}")

    # ==========================================
    # COLUMN NAMES
    # ==========================================

    st.subheader("📂 Column Names")

    st.write(df.columns.tolist())

    # ==========================================
    # DATA TYPES
    # ==========================================

    st.subheader("📑 Data Types")

    st.write(df.dtypes)

    # ==========================================
    # STATISTICAL SUMMARY
    # ==========================================

    st.subheader("📋 Statistical Summary")

    st.write(df.describe())
    
    
    
    # ==========================================
# KPI DASHBOARD
# ==========================================

st.subheader("📊 Key Performance Indicators")

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric(
        "📄 Total Rows",
        f"{df.shape[0]:,}"
    )

with col2:
    st.metric(
        "📑 Total Columns",
        df.shape[1]
    )

with col3:
    st.metric(
        "📦 Categories",
        df["Category"].nunique()
    )

with col4:
    st.metric(
        "🌍 Regions",
        df["Region"].nunique()
    )

# ==========================================
# BUSINESS KPIs
# ==========================================

total_revenue = df["Revenue"].sum()
average_revenue = df["Revenue"].mean()
total_units = df["Units Sold"].sum()
average_inventory = df["Inventory Level"].mean()

col5, col6, col7, col8 = st.columns(4)

with col5:
    st.metric(
        "💰 Total Revenue",
        f"₹ {total_revenue:,.2f}"
    )

with col6:
    st.metric(
        "📈 Average Revenue",
        f"₹ {average_revenue:,.2f}"
    )

with col7:
    st.metric(
        "🛒 Total Units Sold",
        f"{total_units:,}"
    )

with col8:
    st.metric(
        "📦 Avg Inventory",
        f"{average_inventory:.2f}"
    )
    
    
    # ==========================================
# CHART 1 : Revenue by Category
# ==========================================

st.subheader("📊 Revenue by Category")

category_revenue = (
    df.groupby("Category")["Revenue"]
    .sum()
    .reset_index()
    .sort_values(by="Revenue", ascending=False)
)

fig1 = px.bar(
    category_revenue,
    x="Category",
    y="Revenue",
    color="Category",
    text_auto=".2s",
    title="Revenue by Category"
)

st.plotly_chart(fig1, use_container_width=True)


# ==========================================
# CHART 2 : Revenue by Region
# ==========================================

st.subheader("🌍 Revenue by Region")

region_revenue = (
    df.groupby("Region")["Revenue"]
    .sum()
    .reset_index()
)

fig2 = px.pie(
    region_revenue,
    names="Region",
    values="Revenue",
    hole=0.45,
    title="Revenue Contribution by Region"
)

st.plotly_chart(fig2, use_container_width=True)


# ==========================================
# CHART 3 : Units Sold by Category
# ==========================================

st.subheader("🛒 Units Sold by Category")

category_units = (
    df.groupby("Category")["Units Sold"]
    .sum()
    .reset_index()
    .sort_values(by="Units Sold", ascending=False)
)

fig3 = px.bar(
    category_units,
    x="Category",
    y="Units Sold",
    color="Category",
    text_auto=True,
    title="Units Sold by Category"
)

st.plotly_chart(fig3, use_container_width=True)


# ==========================================
# CHART 4 : Monthly Revenue Trend
# ==========================================

# Date ko datetime me convert karo
df["Date"] = pd.to_datetime(
    df["Date"],
    format="%d-%m-%Y"
)

# Month column banao
df["Month"] = df["Date"].dt.strftime("%Y-%m")

st.subheader("📈 Monthly Revenue Trend")

monthly_revenue = (
    df.groupby("Month")["Revenue"]
    .sum()
    .reset_index()
)

fig4 = px.line(
    monthly_revenue,
    x="Month",
    y="Revenue",
    markers=True,
    title="Monthly Revenue Trend"
)

st.plotly_chart(fig4, use_container_width=True)

# ==========================================
# AI DATASET CONTEXT
# ==========================================

highest_category = category_revenue.iloc[0]

lowest_category = category_revenue.iloc[-1]

highest_region = (
    region_revenue
    .sort_values(by="Revenue", ascending=False)
    .iloc[0]
)

highest_units = category_units.iloc[0]

dataset_context = f"""

Dataset Summary

Total Rows : {df.shape[0]}

Total Revenue : ₹{df['Revenue'].sum():,.2f}

Average Revenue : ₹{df['Revenue'].mean():,.2f}

Highest Revenue Category :
{highest_category['Category']}

Revenue :
₹{highest_category['Revenue']:,.2f}

Lowest Revenue Category :
{lowest_category['Category']}

Revenue :
₹{lowest_category['Revenue']:,.2f}

Highest Revenue Region :
{highest_region['Region']}

Highest Selling Category :
{highest_units['Category']}

Units Sold :
{highest_units['Units Sold']}

"""
# ==========================================
# AI BUSINESS INSIGHT
# ==========================================

st.subheader("🤖 AI Business Insight")

response = ollama.chat(

    model="llama3",

    messages=[

        {

            "role":"system",

            "content":"""

You are a Senior Business Data Analyst.

Analyze the dataset summary.

Mention:

1. Highest Revenue Category

2. Lowest Revenue Category

3. Highest Revenue Region

4. Highest Selling Category

5. Give one business recommendation.

Keep the answer under 120 words.

"""

        },

        {

            "role":"user",

            "content":dataset_context

        }

    ]

)

st.write(response["message"]["content"])


# ==========================================
# AI CHATBOT
# ==========================================

st.divider()

st.subheader("💬 Ask AI About Your Dataset")

user_question = st.text_input(
    "Ask any business question..."
)

ask = st.button("🚀 Ask AI")


if ask and user_question != "":

    prompt = f"""
You are a Senior Business Data Analyst.

You ONLY answer using the dataset summary below.

Dataset Summary

{dataset_context}

User Question:

{user_question}

Rules:

1. Never make up numbers.
2. If answer is not available in the summary,
   politely say:
   "This requires further data analysis."

3. Answer professionally.

"""

    chat = ollama.chat(

        model="llama3",

        messages=[

            {

                "role":"user",

                "content":prompt

            }

        ]

    )

    st.subheader("🤖 AI Response")

    st.write(chat["message"]["content"])
    
    
    
    
    # =====================================================
# HYBRID INTENT ENGINE
# =====================================================

st.divider()

st.subheader("🧠 Smart Business Assistant")

smart_question = st.text_input(
    "Ask Business Questions (Highest Revenue, Best Region, Average Revenue...)"
)

smart_button = st.button("⚡ Smart AI Analysis")

if smart_button and smart_question != "":

    q = smart_question.lower()

    result = ""

    if "highest revenue" in q:

        data = highest_revenue(df)

        result = f"""
Highest Revenue Category

Category : {data['Category']}

Revenue : ₹{data['Revenue']:,.2f}
"""

    elif "lowest revenue" in q:

        data = lowest_revenue(df)

        result = f"""
Lowest Revenue Category

Category : {data['Category']}

Revenue : ₹{data['Revenue']:,.2f}
"""

    elif "average revenue" in q:

        data = average_revenue(df)

        result = f"""
Average Revenue

₹{data:,.2f}
"""

    elif "highest inventory" in q:

        data = highest_inventory(df)

        result = f"""
Highest Inventory Category

Category : {data['Category']}

Average Inventory : {data['Inventory Level']:.2f}
"""

    elif "average discount" in q:

        data = average_discount(df)

        result = f"""
Average Discount

{data:.2f}
"""

    elif "best region" in q:

        data = best_region(df)

        result = f"""
Best Revenue Region

Region : {data['Region']}

Revenue : ₹{data['Revenue']:,.2f}
"""

    else:

        result = """
Sorry.

Currently I can answer:

• Highest Revenue
• Lowest Revenue
• Average Revenue
• Highest Inventory
• Average Discount
• Best Region
"""

    ai = ollama.chat(

        model="llama3",

        messages=[

            {

                "role":"system",

                "content":"""
You are a Senior Business Analyst.

Explain the given business result professionally.

Maximum 100 words.
"""

            },

            {

                "role":"user",

                "content":result

            }

        ]

    )

    st.subheader("🤖 Smart AI Answer")

    st.write(ai["message"]["content"])