import streamlit as st
import pandas as pd
import plotly.express as px
from openai import OpenAI
import os
from dotenv import load_dotenv

load_dotenv()
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

# Chat memory
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

st.title("📊 AI Data Analyst")

uploaded_file = st.file_uploader("Upload CSV or Excel file", type=["csv", "xlsx"])


def summarize_dataframe(df):
    summary = {
        "columns": list(df.columns),
        "shape": df.shape,
        "missing_values": df.isnull().sum().to_dict(),
        "dtypes": df.dtypes.astype(str).to_dict(),
        "sample": df.head(5).to_dict()
    }
    return summary


if uploaded_file:

    # Read file
    if uploaded_file.name.endswith(".csv"):
        df = pd.read_csv(uploaded_file)
    else:
        df = pd.read_excel(uploaded_file)

    # Preview
    st.write("### Data Preview")
    st.dataframe(df.head())

    # Stats
    st.write("### 📈 Basic Statistics")
    st.write(df.describe())

    st.write("### 🧾 Column Info")
    st.write(df.dtypes)

    # Charts
    numeric_cols = df.select_dtypes(include=['number']).columns

    if len(numeric_cols) >= 2:
        x_col = st.selectbox("Select X-axis", numeric_cols)
        y_col = st.selectbox("Select Y-axis", numeric_cols)

        fig = px.scatter(df, x=x_col, y=y_col)
        st.plotly_chart(fig)

    # AI Insights
    if st.button("Generate AI Insights"):

        data_summary = summarize_dataframe(df)

        prompt = f"""
You are a senior data analyst.

Dataset summary:
{data_summary}

Provide:
1. Key insights
2. Trends
3. Anomalies
4. Business recommendations
"""

        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": prompt}]
        )

        st.write("### 🧠 AI Insights")
        st.write(response.choices[0].message.content)

    # Chart Suggestions
    if st.button("Suggest Charts"):

        prompt = f"""
Dataset columns: {list(df.columns)}

Suggest 3 best charts for this dataset.
Explain why.
"""

        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": prompt}]
        )

        st.write("### 📊 Suggested Charts")
        st.write(response.choices[0].message.content)

    # KPI Detection
    if st.button("Detect KPIs"):

        prompt = f"""
Dataset columns: {list(df.columns)}

Identify key business KPIs from this dataset.
"""

        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": prompt}]
        )

        st.write("### 📈 KPIs")
        st.write(response.choices[0].message.content)

    # Question answering
    st.write("### 💬 Ask Questions")
    question = st.text_input("Ask a question about your data")

    if question:
        st.session_state.chat_history.append({"role": "user", "content": question})

        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=st.session_state.chat_history,
            max_tokens=200
        )

        answer = response.choices[0].message.content

        st.session_state.chat_history.append(
            {"role": "assistant", "content": answer}
        )

        st.write(answer)