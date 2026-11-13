from src.beam_schematic import create_beam_schematic

import sys
from pathlib import Path

import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.beamml_predict import INPUT_COLUMNS
from src.beamml_hybrid import BeamMLHybrid
from src.beamml_fem_reference import fem_reference

st.set_page_config(
    page_title="BeamML | Structural Prediction",
    page_icon="🏗️",
    layout="wide"
)


@st.cache_resource
def load_model(root):
    return BeamMLHybrid(project_root=root, device="cpu")


st.title("BeamML")
st.subheader("Machine Learning-Based Structural Response Prediction")
st.write(
    "Predict beam deflection, bending moment, shear force, "
    "support reactions and support moments using FEM-trained ML models."
)

st.info(
    "Academic project prototype. Predictions are approximate and "
    "must not be used for real-world structural design or safety decisions."
)

# ------------------------------------------------------------
# MODEL LOADING
# ------------------------------------------------------------

try:
    beamml = load_model(str(PROJECT_ROOT))
    st.success("All five prediction models loaded successfully.")
except Exception as e:
    st.error(f"Could not load BeamML models: {e}")
    st.stop()


# ------------------------------------------------------------
# INPUT FORM
# ------------------------------------------------------------

st.header("1. Beam Configuration")

with st.form("beam_input_form"):

    n_spans = st.selectbox(
        "Number of spans",
        [1, 2, 3, 4],
        index=1
    )

    col1, col2, col3 = st.columns(3)

    with col1:
        E_GPa = st.number_input(
            "Young's modulus E (GPa)",
            min_value=0.1,
            value=30.0,
            step=1.0
        )

    with col2:
        left_label = st.selectbox(
            "Left support",
            ["Pinned / Roller", "Fixed", "Free"]
        )

    with col3:
        right_label = st.selectbox(
            "Right support",
            ["Pinned / Roller", "Fixed", "Free"]
        )

    support_codes = {
        "Pinned / Roller": 0,
        "Fixed": 1,
        "Free": 2
    }

    left_support = support_codes[left_label]
    right_support = support_codes[right_label]

    st.header("2. Span Properties and Loading")

    span_inputs = []

    for i in range(n_spans):

        st.markdown(f"**Span {i + 1}**")

        c1, c2, c3 = st.columns(3)

        with c1:
            L = st.number_input(
                f"Length L{i+1} (m)",
                min_value=0.1,
                value=5.0,
                step=0.5,
                key=f"L{i+1}"
            )

        with c2:
            I = st.number_input(
                f"Moment of inertia I{i+1} (m⁴)",
                min_value=0.000001,
                value=0.001,
                format="%.6f",
                key=f"I{i+1}"
            )

        with c3:
            w = st.number_input(
                f"UDL w{i+1} (kN/m)",
                min_value=0.0,
                value=10.0,
                step=1.0,
                key=f"w{i+1}"
            )

        c4, c5 = st.columns(2)

        with c4:
            P = st.number_input(
                f"Point load P{i+1} (kN)",
                min_value=0.0,
                value=0.0,
                step=1.0,
                key=f"P{i+1}"
            )

        with c5:
            aP = st.number_input(
                f"Point load position aP{i+1} (fraction of span)",
                min_value=0.0,
                max_value=1.0,
                value=0.5,
                step=0.05,
                key=f"aP{i+1}"
            )

        span_inputs.append({
            "L": L,
            "I": I,
            "w": w,
            "P": P,
            "aP": aP
        })

        st.divider()

    submitted = st.form_submit_button(
        "Predict Structural Response",
        type="primary",
        use_container_width=True
    )


# ------------------------------------------------------------
# PREDICTION
# ------------------------------------------------------------

if submitted:
    st.session_state["beamml_prediction_active"] = True

if st.session_state.get("beamml_prediction_active", False):

    if left_support == 2 and right_support == 2:
        st.error("A beam with both end supports free is not supported.")
        st.stop()

    # Initialize all 24 input features
    beam_data = {column: 0.0 for column in INPUT_COLUMNS}

    beam_data["n_spans"] = int(n_spans)
    beam_data["E_GPa"] = float(E_GPa)
    beam_data["left_support"] = int(left_support)
    beam_data["right_support"] = int(right_support)

    for i, values in enumerate(span_inputs, start=1):
        beam_data[f"L{i}"] = values["L"]
        beam_data[f"I{i}"] = values["I"]
        beam_data[f"w{i}"] = values["w"]
        beam_data[f"P{i}"] = values["P"]
        beam_data[f"aP{i}"] = values["aP"]

    beam_df = pd.DataFrame(
        [[beam_data[c] for c in INPUT_COLUMNS]],
        columns=INPUT_COLUMNS
    )

    st.header("3. Prediction Results")

    try:
        with st.spinner("Calculating structural response..."):
            result = beamml.predict(beam_df)

    except Exception as e:
        st.error(f"Prediction failed: {e}")
        st.stop()

    st.success("Prediction completed successfully.")

    # --------------------------------------------------------
    # PREPARE ACTIVE SPAN PROFILES
    # --------------------------------------------------------

    lengths = [values["L"] for values in span_inputs]
    x_global = []
    profiles = {
        "Deflection": [],
        "Bending Moment": [],
        "Shear Force": []
    }

    offset = 0.0

    for i, L in enumerate(lengths):

        x_local = np.linspace(0, L, 51)
        x_global.append(x_local + offset)

        profiles["Deflection"].append(
            result["deflection_mm"][i]
        )

        profiles["Bending Moment"].append(
            result["bending_moment_kNm"][i]
        )

        profiles["Shear Force"].append(
            result["shear_force_kN"][i]
        )

        offset += L

    x = np.concatenate(x_global)

    # --------------------------------------------------------
    # SUMMARY METRICS
    # --------------------------------------------------------

    deflection = np.concatenate(profiles["Deflection"])
    moment = np.concatenate(profiles["Bending Moment"])
    shear = np.concatenate(profiles["Shear Force"])

    c1, c2, c3 = st.columns(3)

    with c1:
        st.metric(
            "Maximum absolute deflection",
            f"{np.max(np.abs(deflection)):.3f} mm"
        )

    with c2:
        st.metric(
            "Maximum absolute bending moment",
            f"{np.max(np.abs(moment)):.3f} kN·m"
        )

    with c3:
        st.metric(
            "Maximum absolute shear force",
            f"{np.max(np.abs(shear)):.3f} kN"
        )

    # --------------------------------------------------------
    # RESPONSE PLOTS
    # --------------------------------------------------------

    def plot_response(x, y, title, ylabel):
        fig, ax = plt.subplots(figsize=(11, 4))

        ax.plot(x, y, linewidth=2)
        ax.axhline(0, linewidth=0.8)
        ax.set_title(title)
        ax.set_xlabel("Distance along beam (m)")
        ax.set_ylabel(ylabel)
        ax.grid(True, alpha=0.3)

        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    st.subheader("Beam Configuration")
    st.plotly_chart(
        create_beam_schematic(beam_df.iloc[0]),
        use_container_width=True
    )

    st.subheader("Structural Response Diagrams")

    tab1, tab2, tab3 = st.tabs([
        "Deflection",
        "Bending Moment",
        "Shear Force"
    ])

    with tab1:
        plot_response(
            x,
            deflection,
            "Predicted Deflection Profile",
            "Deflection (mm)"
        )

    with tab2:
        plot_response(
            x,
            moment,
            "Predicted Bending Moment Diagram",
            "Bending Moment (kN·m)"
        )

    with tab3:
        plot_response(
            x,
            shear,
            "Predicted Shear Force Diagram",
            "Shear Force (kN)"
        )

    # --------------------------------------------------------
    # SUPPORT RESULTS
    # --------------------------------------------------------


    # --------------------------------------------------------
    # HYBRID ML VS FEM COMPARISON
    # --------------------------------------------------------

    st.subheader("Hybrid ML vs FEM Comparison")

    compare_fem = st.checkbox(
        "Compare predictions with FEM reference",
        value=False
    )

    if compare_fem:

        try:
            with st.spinner("Running FEM reference analysis..."):
                fem_result = fem_reference(beam_df.iloc[0])

            comparison_items = [
                (
                    "Deflection",
                    "deflection_mm",
                    "Deflection (mm)"
                ),
                (
                    "Bending Moment",
                    "bending_moment_kNm",
                    "Bending Moment (kN·m)"
                ),
                (
                    "Shear Force",
                    "shear_force_kN",
                    "Shear Force (kN)"
                )
            ]

            comparison_tabs = st.tabs([
                item[0] for item in comparison_items
            ])

            for tab, (title, key, ylabel) in zip(
                comparison_tabs,
                comparison_items
            ):

                with tab:

                    ml_values = np.concatenate([
                        np.asarray(result[key][i], dtype=float)
                        for i in range(n_spans)
                    ])

                    fem_values = np.concatenate([
                        np.asarray(fem_result[key][i], dtype=float)
                        for i in range(n_spans)
                    ])

                    error = ml_values - fem_values

                    mae = float(np.mean(np.abs(error)))
                    rmse = float(
                        np.sqrt(np.mean(error ** 2))
                    )

                    fig, ax = plt.subplots(figsize=(11, 4))

                    ax.plot(
                        x,
                        ml_values,
                        label="Hybrid ML",
                        linewidth=2
                    )

                    ax.plot(
                        x,
                        fem_values,
                        label="FEM Reference",
                        linewidth=2,
                        linestyle="--"
                    )

                    ax.axhline(0, color="gray", linewidth=0.8)

                    ax.set_title(
                        f"{title}: Hybrid ML vs FEM"
                    )

                    ax.set_xlabel("Distance along beam (m)")
                    ax.set_ylabel(ylabel)
                    ax.grid(True, alpha=0.3)
                    ax.legend()

                    fig.tight_layout()

                    st.pyplot(fig)
                    plt.close(fig)

                    metric1, metric2 = st.columns(2)

                    with metric1:
                        st.metric("MAE", f"{mae:.4f}")

                    with metric2:
                        st.metric("RMSE", f"{rmse:.4f}")

            st.markdown("#### Support Reaction Comparison")

            ml_reactions = np.asarray(
                result["reactions_kN"],
                dtype=float
            )[:n_spans + 1]

            fem_reactions = np.asarray(
                fem_result["reactions_kN"],
                dtype=float
            )[:n_spans + 1]

            reaction_table = pd.DataFrame({
                "Support": [
                    f"R{i+1}" for i in range(n_spans + 1)
                ],
                "Hybrid ML (kN)": ml_reactions,
                "FEM (kN)": fem_reactions,
                "Absolute Error (kN)": np.abs(
                    ml_reactions - fem_reactions
                )
            })

            st.dataframe(
                reaction_table,
                use_container_width=True,
                hide_index=True
            )

            st.metric(
                "Reaction MAE",
                f"{np.mean(np.abs(ml_reactions - fem_reactions)):.4f} kN"
            )

            st.caption(
                "FEM profiles are interpolated to 51 points per span. "
                "Results are intended for educational comparison, "
                "not safety-critical structural design."
            )

        except Exception as e:
            st.error(f"FEM comparison failed: {e}")


    st.subheader("Support Reactions")

    support_positions = np.concatenate(
        ([0.0], np.cumsum(lengths))
    )

    reaction_table = pd.DataFrame({
        "Support": [
            f"Support {i+1}" for i in range(n_spans + 1)
        ],
        "Position (m)": support_positions,
        "Reaction (kN)": result["reactions_kN"][:n_spans+1],
        "Raw Reaction (kN)": result["raw_reactions_kN"][:n_spans+1],
        "Support Moment (kN·m)": result["support_moments_kNm"][:n_spans+1]
    })

    st.dataframe(
        reaction_table.round(4),
        use_container_width=True,
        hide_index=True
    )

    st.subheader("Equilibrium Verification")

    eq = result["equilibrium"]

    e1, e2, e3 = st.columns(3)

    e1.metric(
        "Force residual",
        f"{eq['force_residual_kN']:.6f} kN"
    )

    e2.metric(
        "Moment residual",
        f"{eq['moment_residual_kNm']:.6f} kN·m"
    )

    e3.metric(
        "Maximum reaction adjustment",
        f"{eq['max_reaction_change_kN']:.4f} kN"
    )

    st.write(
        "Equilibrium correction applied:",
        "Yes" if eq["correction_applied"] else "No"
    )

    # --------------------------------------------------------
    # DOWNLOAD INPUT AND OUTPUT
    # --------------------------------------------------------

    st.subheader("Export Results")

    output_data = {
        "distance_m": x,
        "deflection_mm": deflection,
        "bending_moment_kNm": moment,
        "shear_force_kN": shear
    }

    profile_df = pd.DataFrame(output_data)

    st.download_button(
        "Download predicted profiles (CSV)",
        data=profile_df.to_csv(index=False),
        file_name="beamml_predictions.csv",
        mime="text/csv"
    )

    st.caption(
        "BeamML is an academic FEM–ML surrogate prototype. "
        "Predictions are approximations of FEM-generated data."
    )

else:
    st.info(
        "Enter the beam configuration above and click "
        "'Predict Structural Response' to begin."
    )
