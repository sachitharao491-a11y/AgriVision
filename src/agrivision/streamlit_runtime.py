"""Streamlit resource cache for reusing one loaded model per app process."""

import streamlit as st

from .inference import load_model


@st.cache_resource(show_spinner="Loading the trained tomato model...")
def get_model():
    """Load and cache the trained model for Streamlit reruns."""
    return load_model()
