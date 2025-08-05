import streamlit as st
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import os

# Load data
DATA_PATH = os.path.join("..", "data", "loan_data_balanced.csv")
df = pd.read_csv(DATA_PATH)

def show_plot_ui():
    st.title("📊 Explore Loan Data")

    plot_type = st.selectbox("Select plot type", ["Histogram", "Box Plot", "Count Plot", "Scatter"])

    x_col = st.selectbox("X-axis", df.columns)
    y_col = None
    hue_col = st.selectbox("Hue (optional)", [None] + list(df.columns))

    if plot_type in ["Box Plot", "Scatter"]:
        y_col = st.selectbox("Y-axis", df.columns)

    bins = st.slider("Number of bins (for histograms)", 5, 50, 20) if plot_type == "Histogram" else None

    st.subheader("📈 Result")
    fig, ax = plt.subplots()

    try:
        if plot_type == "Histogram":
            sns.histplot(data=df, x=x_col, hue=hue_col, bins=bins, ax=ax)
        elif plot_type == "Box Plot":
            sns.boxplot(data=df, x=x_col, y=y_col, hue=hue_col, ax=ax)
        elif plot_type == "Count Plot":
            sns.countplot(data=df, x=x_col, hue=hue_col, ax=ax)
        elif plot_type == "Scatter":
            sns.scatterplot(data=df, x=x_col, y=y_col, hue=hue_col, ax=ax)

        st.pyplot(fig)

    except Exception as e:
        st.error(f"⚠️ Error generating plot: {e}")
