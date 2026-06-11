from pathlib import Path
import pandas as pd
import streamlit as st

DATA_DIR = Path(__file__).parent.parent / "data"


@st.cache_data
def load_macro() -> pd.DataFrame:
    return pd.read_csv(DATA_DIR / "vietnam_macro_2020_2025.csv").dropna(how="all")


@st.cache_data
def load_sectors() -> pd.DataFrame:
    return pd.read_csv(DATA_DIR / "vietnam_sectors_2024.csv").dropna(how="all")


@st.cache_data
def load_regions() -> pd.DataFrame:
    return pd.read_csv(DATA_DIR / "vietnam_regions_2024.csv").dropna(how="all")


@st.cache_data
def load_priorities() -> pd.DataFrame:
    return pd.read_csv(DATA_DIR / "vietnam_priorities.csv").dropna(how="all")
