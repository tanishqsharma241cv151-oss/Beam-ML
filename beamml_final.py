
import sys
import time
import base64
from io import BytesIO
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src.beamml_predict import BeamML
from src.beamml_fem_reference import fem_reference
from src.beamml_design import design_three_span_beam
from src.beamml_materials import optimize_materials
from src.beamml_envelopes import calculate_action_envelopes, plot_action_envelopes

# =====================================================
# 1. APPLICATION SETUP
# =====================================================

st.set_page_config(
    page_title="BeamML | Structural Intelligence",
    page_icon="🏗️",
    layout="wide"
)

st.title("🏗️ BeamML")
st.subheader("Intelligent Structural Design & Optimization")

st.caption(
    "Finite Element Analysis • Machine Learning • "
    "RCC Design • Material Optimization"
)

st.warning(
    "Academic engineering prototype. RCC outputs are "
    "preliminary and not approved for construction. "
    "Complete code verification and detailing are required."
)

@st.cache_resource(show_spinner=False)
def load_ml_model():
    return BeamML(project_root=ROOT)

# =====================================================
# 2. BEAM INPUT GENERATOR
# =====================================================

def prepare_beam(inputs, width, depth):

    b = width / 1000.0
    D = depth / 1000.0

    I = b * D**3 / 12.0
    self_weight = b * D * 25.0

    beam = {
        "n_spans": 3,
        "E_GPa": 30.0,
        "left_support": 1,
        "right_support": 0
    }

    for i in range(1, 5):

        if i <= 3:

            j = i - 1

            DL = float(inputs["dead_udl"][j])

            if not inputs["dead_includes_self_weight"]:
                DL += self_weight

            beam[f"L{i}"] = float(inputs["lengths"][j])
            beam[f"I{i}"] = I

            # One unfactored service-load case
            # with all live loads applied
            beam[f"w{i}"] = (
                DL + float(inputs["live_udl"][j])
            )

            beam[f"P{i}"] = float(
                inputs["live_point"][j]
            )

            beam[f"aP{i}"] = 0.5

        else:

            beam[f"L{i}"] = 0.0
            beam[f"I{i}"] = 0.0
            beam[f"w{i}"] = 0.0
            beam[f"P{i}"] = 0.0
            beam[f"aP{i}"] = 0.0

    return pd.Series(beam)

# =====================================================
# 3. ML ERROR CALCULATIONS
# =====================================================

def calculate_ml_errors(fem, ml):

    rows = []

    outputs = [
        ("deflection_mm", "Deflection", "mm"),
        (
            "bending_moment_kNm",
            "Bending moment",
            "kN.m"
        ),
        ("shear_force_kN", "Shear force", "kN")
    ]

    for key, name, unit in outputs:

        truth = np.asarray(
            fem[key], dtype=float
        )[:3]

        predicted = np.asarray(
            ml[key], dtype=float
        )[:3]

        if truth.shape != predicted.shape:
            raise ValueError(
                f"ML/FEM output mismatch: {key}"
            )

        error = predicted - truth

        rows.append({
            "Response": name,
            "MAE": float(np.mean(np.abs(error))),
            "RMSE": float(
                np.sqrt(np.mean(error**2))
            ),
            "Maximum_error": float(
                np.max(np.abs(error))
            ),
            "Unit": unit
        })

    return pd.DataFrame(rows)

# =====================================================
# 4. COMPARISON GRAPHS
# =====================================================

def plot_structural_responses(fem, ml, lengths):

    fig, axes = plt.subplots(
        3, 1,
        figsize=(12, 10)
    )

    outputs = [
        ("deflection_mm", "Deflection (mm)"),
        (
            "bending_moment_kNm",
            "Bending moment (kN.m)"
        ),
        ("shear_force_kN", "Shear force (kN)")
    ]

    for ax, (key, label) in zip(axes, outputs):

        fem_values = np.asarray(
            fem[key], dtype=float
        )[:3]

        ml_values = np.asarray(
            ml[key], dtype=float
        )[:3]

        offset = 0.0

        for j in range(3):

            L = float(lengths[j])

            x = np.linspace(
                offset,
                offset + L,
                fem_values.shape[1]
            )

            ax.plot(
                x,
                fem_values[j],
                linewidth=2,
                label="FEM" if j == 0 else None
            )

            ax.plot(
                x,
                ml_values[j],
                linestyle="--",
                linewidth=1.8,
                label="ML" if j == 0 else None
            )

            offset += L

            if j < 2:
                ax.axvline(
                    offset,
                    linestyle=":",
                    alpha=0.5
                )

        ax.set_ylabel(label)
        ax.grid(alpha=0.2)
        ax.legend()

    axes[-1].set_xlabel(
        "Distance along beam (m)"
    )

    fig.suptitle(
        "FEM vs Machine Learning Predictions",
        fontsize=15
    )

    fig.tight_layout()
    return fig

def encode_figure(fig):

    buffer = BytesIO()

    fig.savefig(
        buffer,
        format="png",
        dpi=150,
        bbox_inches="tight"
    )

    return base64.b64encode(
        buffer.getvalue()
    ).decode("ascii")

# =====================================================
# 5. INPUT SIDEBAR
# =====================================================

with st.sidebar.form("beam_inputs"):

    st.header("Beam Configuration")

    st.caption(
        "Three continuous spans, fixed left end, "
        "two interior vertical supports, roller right end."
    )

    lengths = []
    dead_loads = []
    live_loads = []
    point_loads = []

    for i in range(1, 4):

        st.markdown(f"### Span {i}")

        lengths.append(
            st.number_input(
                f"Length {i} (m)",
                min_value=2.0,
                max_value=10.0,
                value=5.0,
                step=0.5,
                key=f"L{i}"
            )
        )

        dead_loads.append(
            st.number_input(
                f"Dead UDL {i} (kN/m)",
                min_value=0.0,
                value=8.0,
                step=1.0,
                key=f"DL{i}"
            )
        )

        live_loads.append(
            st.number_input(
                f"Live UDL {i} (kN/m)",
                min_value=0.0,
                value=12.0,
                step=1.0,
                key=f"LL{i}"
            )
        )

        point_loads.append(
            st.number_input(
                f"Midspan live point load {i} (kN)",
                min_value=0.0,
                value=60.0 if i == 2 else 0.0,
                step=5.0,
                key=f"P{i}"
            )
        )

        st.divider()

    include_sw = st.checkbox(
        "Dead UDL includes beam self-weight",
        value=False
    )

    st.header("Optimization")

    objective = st.selectbox(
        "Optimization objective",
        [
            "Minimum cost",
            "Minimum concrete",
            "Minimum carbon"
        ]
    )

    margin = st.slider(
        "Extra capacity review margin (%)",
        0, 20, 5
    ) / 100

    st.header("Material Rates")

    concrete_rate = st.number_input(
        "Concrete cost (INR/m3)",
        min_value=0.0,
        value=7500.0,
        step=100.0
    )

    steel_rate = st.number_input(
        "Steel cost (INR/kg)",
        min_value=0.0,
        value=75.0,
        step=5.0
    )

    concrete_carbon = st.number_input(
        "Concrete carbon (kg CO2e/m3)",
        min_value=0.0,
        value=300.0,
        step=10.0
    )

    steel_carbon = st.number_input(
        "Steel carbon (kg CO2e/kg)",
        min_value=0.0,
        value=1.8,
        step=0.1
    )

    compare_ml = st.checkbox(
        "Compare ML predictions with FEM",
        value=True
    )

    submitted = st.form_submit_button(
        "Analyze and Optimize Beam",
        type="primary",
        use_container_width=True
    )

# =====================================================
# 6. RUN THE INTEGRATED PIPELINE
# =====================================================

if submitted:

    st.session_state.pop("final_results", None)

    inputs = {
        "lengths": lengths,
        "dead_udl": dead_loads,
        "live_udl": live_loads,
        "live_point": point_loads,
        "dead_includes_self_weight": include_sw,
        "review_margin": margin,
        "concrete_rate": concrete_rate,
        "steel_rate": steel_rate,
        "concrete_carbon": concrete_carbon,
        "steel_carbon": steel_carbon
    }

    try:

        with st.spinner("Optimizing RCC beam designs..."):

            all_df, feasible, winners = (
                optimize_materials(**inputs)
            )

            if feasible.empty:
                raise ValueError(
                    "No candidate passed the "
                    "implemented preliminary checks."
                )

            selected = winners[
                winners["Objective"] == objective
            ].iloc[0]

            width = float(selected["Width_mm"])
            depth = float(selected["Depth_mm"])

            design = design_three_span_beam(
                lengths=lengths,
                dead_udl=dead_loads,
                live_udl=live_loads,
                live_point=point_loads,
                b=width,
                D=depth,
                dead_includes_self_weight=include_sw,
                review_margin=margin
            )

        beam = prepare_beam(
            inputs, width, depth
        )

        with st.spinner("Calculating FEM response..."):

            start = time.perf_counter()

            fem = fem_reference(beam)

            fem_time = time.perf_counter() - start

        ml = None
        ml_error = None
        ml_time = None
        errors = None

        if compare_ml:

            try:

                with st.spinner(
                    "Running ML predictions..."
                ):

                    model = load_ml_model()

                    start = time.perf_counter()

                    ml = model.predict(beam)

                    ml_time = (
                        time.perf_counter() - start
                    )

                    errors = calculate_ml_errors(
                        fem, ml
                    )

            except Exception as error:

                ml_error = (
                    f"{type(error).__name__}: {error}"
                )

        st.session_state["final_results"] = {
            "inputs": inputs,
            "objective": objective,
            "all": all_df,
            "feasible": feasible,
            "winners": winners,
            "selected": selected,
            "design": design,
            "fem": fem,
            "fem_time": fem_time,
            "ml": ml,
            "ml_time": ml_time,
            "ml_error": ml_error,
            "errors": errors
        }

    except Exception as error:

        st.error(
            f"Analysis failed: "
            f"{type(error).__name__}: {error}"
        )

# =====================================================
# 7. RESULTS DASHBOARD
# =====================================================

if "final_results" not in st.session_state:

    st.info(
        "Enter the beam loads in the sidebar, "
        "then click Analyze and Optimize Beam."
    )

else:

    data = st.session_state["final_results"]

    selected = data["selected"]
    design = data["design"]
    feasible = data["feasible"]
    inputs = data["inputs"]
    fem = data["fem"]
    ml = data["ml"]

    st.header("1. Optimized RCC Beam")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Selected beam section",
        f"{selected['Width_mm']:.0f} × "
        f"{selected['Depth_mm']:.0f} mm"
    )

    c2.metric(
        "Concrete volume",
        f"{selected['Concrete_m3']:.3f} m³"
    )

    c3.metric(
        "Estimated steel",
        f"{selected['Total_steel_kg']:.2f} kg"
    )

    c4.metric(
        "Estimated material cost",
        f"₹{selected['Material_cost_INR']:,.0f}"
    )

    st.metric(
        "Estimated embodied carbon",
        f"{selected['Total_CO2e_kg']:.2f} kg CO₂e"
    )

    st.caption(
        f"Selected objective: {data['objective']}. "
        "This is a preliminary design based on "
        "the implemented checks."
    )

    st.divider()

    # -------------------------------------------
    # 8. DESIGN ALTERNATIVES
    # -------------------------------------------


    # ============================================
    # ENGINEERING DECISION SUMMARY
    # ============================================

    st.subheader("Engineering Decision Summary")

    baseline = feasible[
        (feasible["Width_mm"] == 300)
        & (feasible["Depth_mm"] == 450)
    ]

    if not baseline.empty:

        original = baseline.iloc[0]

        comparisons = [
            ("Concrete saving", "Concrete_m3"),
            ("Steel saving", "Total_steel_kg"),
            ("Cost saving", "Material_cost_INR"),
            ("Carbon reduction", "Total_CO2e_kg")
        ]

        columns = st.columns(4)

        for column, (label, field) in zip(
            columns, comparisons
        ):

            before = float(original[field])
            after = float(selected[field])

            saving = (
                100 * (before - after) / before
                if before > 0 else float("nan")
            )

            column.metric(
                label,
                f"{saving:+.2f}%"
                if np.isfinite(saving) else "N/A"
            )

        st.caption(
            "Comparison against the 300 x 450 mm "
            "reference section using the current "
            "material rates and quantity assumptions."
        )

    else:

        st.info(
            "The 300 x 450 mm reference section "
            "did not pass the implemented checks, "
            "so a baseline comparison is unavailable."
        )

    # Identify the governing implemented
    # longitudinal flexural section check.

    flexure = design["reinforcement"].copy()

    flexure["Utilization"] = np.where(
        flexure["Capacity_kNm"] > 0,
        flexure["Mu_kNm"]
        / flexure["Capacity_kNm"],
        np.nan
    )

    flexure = flexure[
        np.isfinite(flexure["Utilization"])
    ]

    if not flexure.empty:

        governing = flexure.loc[
            flexure["Utilization"].idxmax()
        ]

        st.markdown("**Governing flexural check**")

        a, b, c = st.columns(3)

        a.metric(
            "Critical location",
            f"Span {int(governing['Span'])} "
            f"— {governing['Face']}"
        )

        b.metric(
            "Moment demand",
            f"{governing['Mu_kNm']:.2f} kN·m"
        )

        c.metric(
            "Capacity utilization",
            f"{100 * governing['Utilization']:.1f}%"
        )

        st.caption(
            "Utilization = design moment / calculated "
            "flexural resistance. This covers the "
            "implemented section-level flexural check "
            "only; it does not establish overall "
            "structural safety or code compliance."
        )

    st.info(
        "Design selection: "
        + str(data["objective"])
        + ". The optimizer compares candidate sections "
        "using preliminary FEM-based design checks "
        "and estimated material quantities. "
        "Missing engineering checks must still "
        "be completed before construction use."
    )

    st.divider()

    st.header("2. Multi-Objective Optimization")

    st.write(
        f"Evaluated {len(data['all'])} candidate sections. "
        f"{len(feasible)} passed preliminary checks."
    )

    st.dataframe(
        data["winners"].round(2),
        hide_index=True,
        use_container_width=True
    )

    pareto = feasible[
        feasible["Pareto_optimal"]
    ]

    fig_cost, ax_cost = plt.subplots(
        figsize=(9, 5)
    )

    ax_cost.scatter(
        feasible["Material_cost_INR"],
        feasible["Total_CO2e_kg"],
        alpha=0.6,
        label="Preliminarily feasible designs"
    )

    ax_cost.scatter(
        pareto["Material_cost_INR"],
        pareto["Total_CO2e_kg"],
        marker="D",
        s=100,
        label="Pareto candidates"
    )

    for _, row in pareto.iterrows():

        ax_cost.annotate(
            row["Section"],
            (
                row["Material_cost_INR"],
                row["Total_CO2e_kg"]
            ),
            xytext=(6, 6),
            textcoords="offset points"
        )

    ax_cost.set_xlabel(
        "Estimated material cost (INR)"
    )

    ax_cost.set_ylabel(
        "Estimated embodied carbon (kg CO2e)"
    )

    ax_cost.set_title(
        "Material Cost vs Embodied Carbon"
    )

    ax_cost.grid(alpha=0.2)
    ax_cost.legend()

    st.pyplot(fig_cost)

    st.caption(
        "Estimated steel quantities exclude verified "
        "anchorage, laps and bar cutting schedules. "
        "Cost and carbon factors are illustrative."
    )

    st.divider()

    # -------------------------------------------
    # 9. FEM ANALYSIS
    # -------------------------------------------

    st.header("3. FEM Structural Analysis")

    st.metric(
        "FEM calculation time",
        f"{data['fem_time']:.4f} seconds"
    )

    st.subheader("Factored Design Action Envelope")

    st.dataframe(
        design["envelope"].round(3),
        hide_index=True,
        use_container_width=True
    )

    st.caption(
        "Design envelopes use 1.5(DL + LL) with "
        "the implemented live-load patterns."
    )


    # BEAMML_FACTORED_ENVELOPES_V2
    fig_design = None
    action_envelopes = None

    with st.expander(
        "Detailed Structural Analysis — BM & SF Envelopes"
    ):

        st.caption(
            "Eight factored live-load patterns. "
            "These diagrams support preliminary "
            "RCC design and are not ML predictions."
        )

        try:

            action_envelopes = calculate_action_envelopes(
                lengths=inputs["lengths"],
                dead_udl=inputs["dead_udl"],
                live_udl=inputs["live_udl"],
                live_point=inputs["live_point"],
                width_mm=float(selected["Width_mm"]),
                depth_mm=float(selected["Depth_mm"]),
                dead_includes_self_weight=(
                    inputs["dead_includes_self_weight"]
                )
            )

            st.dataframe(
                action_envelopes["summary"].round(3),
                hide_index=True,
                use_container_width=True
            )

            fig_design = plot_action_envelopes(
                action_envelopes
            )

            st.pyplot(fig_design)

        except Exception as exc:

            st.error(
                "Unable to generate design diagrams: "
                f"{type(exc).__name__}: {exc}"
            )

    st.divider()

    # -------------------------------------------
    # 10. ML VS FEM
    # -------------------------------------------

    st.header("4. Machine Learning vs FEM")

    fig_profiles = None
    reaction_df = None

    if ml is None:

        if data["ml_error"]:
            st.warning(
                "ML comparison unavailable: "
                + data["ml_error"]
            )
        else:
            st.info(
                "ML comparison was not selected."
            )

    else:

        st.metric(
            "ML prediction time",
            f"{data['ml_time']:.3f} seconds"
        )

        st.subheader("Prediction Error Metrics")

        st.dataframe(
            data["errors"].round(4),
            hide_index=True,
            use_container_width=True
        )

        fig_profiles = plot_structural_responses(
            fem,
            ml,
            inputs["lengths"]
        )

        st.pyplot(fig_profiles)

        st.subheader("Support Reaction Comparison")

        fem_R = np.asarray(
            fem["reactions_kN"], dtype=float
        )[:4]

        ml_R = np.asarray(
            ml["reactions_kN"], dtype=float
        )[:4]

        reaction_df = pd.DataFrame({
            "Support": ["A", "B", "C", "D"],
            "FEM_kN": fem_R,
            "ML_kN": ml_R,
            "Absolute_error_kN": np.abs(
                ml_R - fem_R
            )
        })

        st.dataframe(
            reaction_df.round(3),
            hide_index=True,
            use_container_width=True
        )


        # ML PHYSICS CONSISTENCY CHECK

        st.subheader("ML Physics Consistency")

        st.caption(
            "At the modeled vertical supports, "
            "the beam must have zero vertical "
            "displacement. Raw ML predictions "
            "may not satisfy these conditions."
        )

        predicted_deflection = np.asarray(
            ml["deflection_mm"], dtype=float
        )[:3]

        predicted_moment = np.asarray(
            ml["bending_moment_kNm"], dtype=float
        )[:3]

        support_values = [
            ("A - fixed end", predicted_deflection[0, 0]),
            ("B - left side", predicted_deflection[0, -1]),
            ("B - right side", predicted_deflection[1, 0]),
            ("C - left side", predicted_deflection[1, -1]),
            ("C - right side", predicted_deflection[2, 0]),
            ("D - roller end", predicted_deflection[2, -1])
        ]

        support_check = pd.DataFrame(
            [
                {
                    "Location": name,
                    "Required_deflection_mm": 0.0,
                    "ML_deflection_mm": float(value),
                    "Absolute_violation_mm": abs(float(value))
                }
                for name, value in support_values
            ]
        )

        st.dataframe(
            support_check.round(4),
            hide_index=True,
            use_container_width=True
        )

        max_violation = float(
            support_check["Absolute_violation_mm"].max()
        )

        st.metric(
            "Maximum vertical support-condition violation",
            f"{max_violation:.4f} mm"
        )

        moment_jumps = pd.DataFrame({
            "Interior_support": ["B", "C"],
            "ML_moment_jump_kNm": [
                abs(
                    predicted_moment[0, -1]
                    - predicted_moment[1, 0]
                ),
                abs(
                    predicted_moment[1, -1]
                    - predicted_moment[2, 0]
                )
            ]
        })

        st.markdown("**Interior-support moment continuity**")

        st.dataframe(
            moment_jumps.round(4),
            hide_index=True,
            use_container_width=True
        )

        if max_violation > 0.05:
            st.warning(
                "ML predictions violate the modeled "
                "support-displacement conditions beyond "
                "the illustrative 0.05 mm diagnostic "
                "threshold. FEM remains the design reference."
            )
        else:
            st.info(
                "Support displacement predictions are "
                "within the illustrative 0.05 mm "
                "diagnostic threshold."
            )

        st.caption(
            "These are physical-consistency diagnostics, "
            "not design-code compliance tests. "
            "No artificial corrections have been "
            "applied to the ML response."
        )

        st.caption(
            "FEM and ML use the same single unfactored "
            "service-load case. These errors describe "
            "this case only, not overall ML accuracy."
        )

    st.divider()

    # -------------------------------------------
    # 11. RCC REINFORCEMENT
    # -------------------------------------------

    st.header("5. Preliminary RCC Design")

    st.subheader("Top and Bottom Reinforcement")

    st.dataframe(
        design["reinforcement"].round(2),
        hide_index=True,
        use_container_width=True
    )

    st.subheader("Stirrup Design")

    st.dataframe(
        design["shear"].round(2),
        hide_index=True,
        use_container_width=True
    )

    st.divider()

    # -------------------------------------------
    # 12. REPORT GENERATION
    # -------------------------------------------

    st.header("6. Engineering Report")

    def as_html(df):
        return df.round(3).to_html(
            index=False,
            border=0,
            escape=True
        )

    cost_image = encode_figure(fig_cost)

    if fig_design is not None:

        design_image = encode_figure(fig_design)

        design_summary_html = as_html(
            action_envelopes["summary"]
        )

        design_diagram_html = (
            '<img style="width:100%" '
            'src="data:image/png;base64,'
            + design_image + '">'
        )

    else:

        design_summary_html = ""
        design_diagram_html = (
            "<p>Factored diagrams unavailable.</p>"
        )


    ml_section = (
        "<p>ML comparison not available.</p>"
    )

    if ml is not None:

        profile_image = encode_figure(
            fig_profiles
        )

        ml_section = (
            as_html(data["errors"])
            + '<img width="100%" src="data:image/png;base64,'
            + profile_image
            + '">'
            + "<h3>Support Reactions</h3>"
            + as_html(reaction_df)
        )


    # BEAMML_PHYSICS_REPORT_V1
    physics_report_html = (
        "<p>ML physics diagnostics unavailable.</p>"
    )

    if ml is not None:

        try:
            defl = np.asarray(
                ml["deflection_mm"], dtype=float
            )[:3]

            moments = np.asarray(
                ml["bending_moment_kNm"], dtype=float
            )[:3]

            support_positions = [
                ("A", defl[0, 0]),
                ("B (span 1)", defl[0, -1]),
                ("B (span 2)", defl[1, 0]),
                ("C (span 2)", defl[1, -1]),
                ("C (span 3)", defl[2, 0]),
                ("D", defl[2, -1])
            ]

            support_physics = pd.DataFrame([
                {
                    "Location": name,
                    "Predicted_deflection_mm": float(value),
                    "Absolute_violation_mm": abs(float(value))
                }
                for name, value in support_positions
            ])

            continuity_physics = pd.DataFrame([
                {
                    "Support": "B",
                    "Moment_jump_kNm": abs(
                        moments[0, -1] - moments[1, 0]
                    )
                },
                {
                    "Support": "C",
                    "Moment_jump_kNm": abs(
                        moments[1, -1] - moments[2, 0]
                    )
                }
            ])

            physics_report_html = (
                "<p>ML predictions are compared with "
                "the modeled zero vertical displacement "
                "at supports and moment continuity "
                "at interior supports. These are "
                "diagnostics, not code-compliance checks."
                "</p>"
                "<h4>Vertical Support Conditions</h4>"
                + as_html(support_physics)
                + "<h4>Interior Support Moment Continuity</h4>"
                + as_html(continuity_physics)
            )

        except Exception:
            physics_report_html = (
                "<p>Physics diagnostics could not "
                "be generated for this prediction.</p>"
            )

    report = f"""
    <!DOCTYPE html>
    <html>
    <head>
    <meta charset="utf-8">

    <title>BeamML Engineering Report</title>

    <style>
    body {{
        font-family: Arial, sans-serif;
        max-width: 1000px;
        margin: 35px auto;
        line-height: 1.5;
        color: #26364a;
    }}

    h1, h2 {{
        color: #17365d;
    }}

    table {{
        border-collapse: collapse;
        width: 100%;
        font-size: 13px;
        margin-bottom: 25px;
    }}

    th, td {{
        border: 1px solid #cbd5e1;
        padding: 8px;
        text-align: left;
    }}

    th {{
        background: #e8eff7;
    }}

    img {{
        max-width: 100%;
    }}

    .warning {{
        background: #fff1d9;
        padding: 15px;
        border-left: 4px solid #bf862c;
    }}
    </style>

    </head>
    <body>

    <h1>BeamML — Integrated Structural Report</h1>

    <p>Generated: {datetime.now():%d %B %Y}</p>

    <div class="warning">
    <strong>Academic preliminary engineering report.</strong>
    Not verified or approved for construction.
    </div>

    <h2>1. Optimized Beam</h2>

    <p>
    Optimization objective: {data["objective"]}<br>
    Section:
    {selected["Width_mm"]:.0f} ×
    {selected["Depth_mm"]:.0f} mm<br>
    Concrete:
    {selected["Concrete_m3"]:.3f} m3<br>
    Estimated steel:
    {selected["Total_steel_kg"]:.2f} kg<br>
    Estimated material cost:
    INR {selected["Material_cost_INR"]:,.2f}<br>
    Estimated carbon:
    {selected["Total_CO2e_kg"]:.2f} kg CO2e
    </p>

    <h2>2. Optimization Alternatives</h2>

    {as_html(data["winners"])}

    <img src="data:image/png;base64,{cost_image}">

    <h2>3. FEM Design Action Envelope</h2>

    {as_html(design["envelope"])}


    <h2>3A. Factored Structural Action Envelopes</h2>

    <p>
    Governing bending moment and shear force
    values from eight factored load patterns.
    </p>

    {design_summary_html}
    {design_diagram_html}

    <h2>4. ML versus FEM</h2>

    {ml_section}

    <h3>ML Physics-Consistency Diagnostics</h3>

    {physics_report_html}


    <h2>5. Longitudinal Reinforcement</h2>

    {as_html(design["reinforcement"])}

    <h2>6. Shear Reinforcement</h2>

    {as_html(design["shear"])}

    <h2>7. Design Assumptions</h2>

    <p>
    Span lengths: {inputs["lengths"]} m<br>
    Dead UDL: {inputs["dead_udl"]} kN/m<br>
    Live UDL: {inputs["live_udl"]} kN/m<br>
    Live point loads: {inputs["live_point"]} kN<br>
    Point loads applied at span midpoints.<br>
    Dead load includes self-weight:
    {inputs["dead_includes_self_weight"]}<br>
    Materials: M25, Fe415.<br>
    Additional capacity review margin:
    {inputs["review_margin"]*100:.1f}%<br>
    Concrete rate: INR {inputs["concrete_rate"]}/m3<br>
    Steel rate: INR {inputs["steel_rate"]}/kg<br>
    Concrete carbon factor:
    {inputs["concrete_carbon"]} kg CO2e/m3<br>
    Steel carbon factor:
    {inputs["steel_carbon"]} kg CO2e/kg
    </p>

    <h2>8. Limitations</h2>

    <p>
    The structural design uses selected preliminary
    RCC checks. Critical-section shear, full load
    combinations, anchorage, reinforcement cutoff
    detailing, long-term serviceability and other
    applicable checks are not fully verified.
    </p>

    <p>
    Material quantities are comparative estimates,
    not a verified bar bending schedule.
    Material rates and emission factors are illustrative.
    FEM is the reference for RCC design actions;
    ML is evaluated as a separate predictor.
    </p>

    </body>
    </html>
    """

    st.download_button(
        "Download Integrated Engineering Report",
        data=report,
        file_name="BeamML_Engineering_Report.html",
        mime="text/html",
        use_container_width=True
    )

    st.download_button(
        "Download Optimization Data (CSV)",
        data=feasible.to_csv(index=False),
        file_name="BeamML_Optimization.csv",
        mime="text/csv",
        use_container_width=True
    )

    st.divider()

    st.header("Engineering Limitations")

    st.warning(
        "The optimizer checks only selected design "
        "requirements. Do not use these preliminary "
        "reinforcement quantities or dimensions "
        "as construction specifications."
    )

    with st.expander("Additional outstanding checks"):

        for warning in design["warnings"]:
            st.write("- " + str(warning))

    if fig_profiles is not None:
        plt.close(fig_profiles)

    if fig_design is not None:
        plt.close(fig_design)

    plt.close(fig_cost)
