import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from streamlit_drawable_canvas import st_canvas
from streamlit_gsheets import GSheetsConnection

# Ensure the src/ directory is accessible
sys.path.insert(0, str(Path(__file__).parent))

from src.preprocessing import MNISTPreprocessor
from src.validation import ImageValidator, ValidationResult
from src.visualization import render_pipeline_stages
from src.utils import setup_logging

setup_logging()
logger = logging.getLogger(__name__)

st.set_page_config(page_title="MNIST Data Collector", page_icon="✍️", layout="wide")

@st.cache_resource
def get_preprocessor() -> MNISTPreprocessor:
    return MNISTPreprocessor()

@st.cache_resource
def get_validator() -> ImageValidator:
    return ImageValidator()

def _init_session() -> None:
    defaults = {
        "user_name": "",
        "is_collecting": False,
        "current_target_digit": 0,
        "submission_history": [],
        "last_mnist_image": None,
        "last_preprocessed": None,
        "validation_results": None,
        "stroke_key": 0,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

def render_validation_feedback(results: list[ValidationResult]) -> bool:
    # Safely handle empty results
    if results is None:
        return False
        
    errors = [r for r in results if not r.passed and r.severity == "error"]
    warnings = [r for r in results if not r.passed and r.severity == "warning"]
    
    for r in errors:
        st.error(f"⛔ {r.message}")
    for r in warnings:
        st.warning(f"⚠️ {r.message}")
    
    # Returns True if there are zero errors (warnings are allowed)
    return len(errors) == 0

def main() -> None:
    _init_session()
    preprocessor = get_preprocessor()
    validator = get_validator()
    
    # Establish connection to Google Sheets via secrets.toml
    conn = st.connection("gsheets", type=GSheetsConnection)

    # ── State 1: Welcome Screen ───────────────────────────────────────────────
    if not st.session_state.is_collecting:
        st.markdown("# ✍️ Welcome to the MNIST Collector")
        st.write("Help us build a robust dataset. You will be asked to draw digits 0 through 9 sequentially.")
        name_input = st.text_input("Please enter your name to begin:", max_chars=50)
        
        if st.button("Start Drawing", type="primary") and name_input.strip():
            st.session_state.user_name = name_input.strip()
            st.session_state.is_collecting = True
            st.rerun()
        return

    # ── State 2: Completion Screen ────────────────────────────────────────────
    if st.session_state.current_target_digit > 9:
        st.success(f"🎉 Thank you, {st.session_state.user_name}! You have successfully submitted all 10 digits.")
        st.balloons()
        if st.button("Start Over"):
            st.session_state.clear()
            st.rerun()
        return

    # ── State 3: Active Drawing Screen ────────────────────────────────────────
    st.markdown(f"## Task: Draw the digit **{st.session_state.current_target_digit}**")
    st.progress(st.session_state.current_target_digit / 10, text=f"Step {st.session_state.current_target_digit + 1} of 10")
    st.divider()

    # Clean 50/50 split layout
    col_canvas, col_results = st.columns([1, 1], gap="large")

    with col_canvas:
        st.markdown("#### 1. Draw Your Digit")
        canvas_result = st_canvas(
            fill_color="rgba(0,0,0,0)",
            stroke_width=18,
            stroke_color="#FFFFFF",
            background_color="#000000",
            height=280,
            width=280,
            drawing_mode="freedraw",
            key=f"canvas_{st.session_state.stroke_key}",
            display_toolbar=False,
            update_streamlit=True,
        )

        col_c1, col_c2 = st.columns(2)
        with col_c1:
            if st.button("🗑 Clear Canvas", use_container_width=True):
                st.session_state.stroke_key += 1
                st.session_state.last_mnist_image = None
                st.session_state.validation_results = None
                st.session_state.last_preprocessed = None 
                st.rerun()

        with col_c2:
            process_clicked = st.button("⚙ Process", type="primary", use_container_width=True)

        if process_clicked and canvas_result.image_data is not None:
            raw_array = canvas_result.image_data
            result = preprocessor.process(raw_array)
            
            validations = validator.validate(
                raw_canvas=raw_array,
                mnist_image=result.mnist_image,
                canvas_size=280,
                history=st.session_state.submission_history
            )
            
            st.session_state.last_preprocessed = result
            st.session_state.validation_results = validations
            st.session_state.last_mnist_image = result.mnist_image

    with col_results:
        st.markdown("#### 2. Review & Submit")
        
        if st.session_state.last_preprocessed is None:
            st.info("👈 Draw your digit on the left and click **Process** to preview it here.")
        else:
            # Display ONLY the final, polished image
            st.image(
                st.session_state.last_preprocessed.mnist_image, 
                caption="Final Model Output (28x28)", 
                width=150
            )
            
            st.markdown("---")
            
            # Warnings/Errors appear here
            all_ok = render_validation_feedback(st.session_state.validation_results)

            if all_ok and st.session_state.last_mnist_image is not None:
                if st.button(f"💾 Save Digit '{st.session_state.current_target_digit}'", type="primary", use_container_width=True):
                    with st.spinner("Saving to Cloud..."):
                        flattened_pixels = st.session_state.last_mnist_image.flatten().tolist()
                        row_data = [st.session_state.user_name, st.session_state.current_target_digit] + flattened_pixels
                        
                        try:
                            existing_data = conn.read(worksheet="Dataset",ttl=0)
                            
                            # Auto-generate headers if the sheet is empty
                            if len(existing_data.columns) != 786:
                                headers = ["User_Name", "Target_Digit"] + [f"pixel_{i}" for i in range(1, 785)]
                                existing_data = pd.DataFrame(columns=headers)
                            
                            new_row_df = pd.DataFrame([row_data], columns=existing_data.columns)
                            updated_data = pd.concat([existing_data, new_row_df], ignore_index=True)
                            conn.update(worksheet="Dataset", data=updated_data)
                            
                            st.session_state.submission_history.append(st.session_state.last_mnist_image)
                            st.session_state.current_target_digit += 1
                            st.session_state.stroke_key += 1 
                            st.session_state.last_mnist_image = None
                            st.session_state.validation_results = None
                            st.session_state.last_preprocessed = None 
                            st.rerun()
                            
                        except Exception as e:
                            st.error(f"Failed to connect to Google Sheets: {e}")

            st.write("") 
            
            # Hides the messy diagnostic images but keeps them accessible
            with st.expander("🛠️ View Background Processing Steps"):
                st.caption("These are the computer vision steps used to clean your drawing.")
                render_pipeline_stages(st.session_state.last_preprocessed)

if __name__ == "__main__":
    main()