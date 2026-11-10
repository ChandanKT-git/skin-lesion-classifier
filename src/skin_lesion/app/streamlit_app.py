"""Streamlit dashboard: Upload, Metrics, Model Card, History (SDD presentation layer)."""

import streamlit as st


def main() -> None:
    st.set_page_config(page_title="Skin Lesion Classifier", layout="wide")
    st.warning(
        "Research Prototype — Not a Certified Diagnostic Device. "
        "For research and clinical triage exploration only. Dermoscopic images only."
    )
    st.title("Skin Lesion Classifier")
    st.info("Dashboard tabs will be wired after the inference and training modules are implemented.")


if __name__ == "__main__":
    main()
