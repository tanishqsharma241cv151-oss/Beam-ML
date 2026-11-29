# BeamML — Hybrid ML for Structural Beam Analysis

BeamML is a Python-based civil engineering mini-project combining
machine learning and the Finite Element Method (FEM) to predict
structural responses of continuous beams.

## Features

- Continuous beams with 1–4 spans
- Fixed, roller, and free end supports
- Uniformly distributed and concentrated point loads
- Deflection, bending moment, and shear force diagrams
- Vertical support reactions and fixed-end moments
- Physics-based corrections for equilibrium and continuity
- Interactive Streamlit interface
- Hybrid ML vs FEM comparison

## Technologies

Python, NumPy, Pandas, SciPy, Scikit-learn, XGBoost,
PyTorch, Matplotlib, Plotly, Streamlit, and FEM.

## Dataset

20,000 FEM-generated beam configurations:

| Split | Samples |
|---|---:|
| Training | 14,000 |
| Validation | 3,000 |
| Testing | 3,000 |

Each structural response profile uses 51 points per span.

## Model Architecture

BeamML combines XGBoost models with a PyTorch multi-task
neural network.

Physics-based postprocessing improves support boundary
conditions, moment continuity, shear-reaction consistency,
and global equilibrium.

## Held-Out Test Performance

Evaluated on 3,000 test beam configurations.

| Output | MAE |
|---|---:|
| Deflection | 0.526 mm |
| Bending moment | 8.217 kN·m |
| Shear force | 5.480 kN |
| Vertical reactions | 4.771 kN |
| Fixed-end moments | 7.100 kN·m |

These are aggregate results. Individual predictions may have
substantially larger errors.

## Installation

Clone the repository:

    git clone https://github.com/tanishqsharma241cv151-oss/Beam-ML.git
    cd Beam-ML

Install Git LFS and retrieve the trained models:

    git lfs install
    git lfs pull

Create a virtual environment:

    python -m venv .venv

Activate on Windows:

    .venv\Scripts\activate

Install dependencies:

    python -m pip install -r requirements.txt

Run the application:

    python -m streamlit run app.py


<!-- BEAMML_FINAL_APP_V1 -->

## Integrated BeamML Application

BeamML provides a unified Streamlit dashboard for
structural beam analysis, machine learning validation,
preliminary RCC design, and multi-objective optimization.

### Main Application

The primary entry point is `beamml_final.py`.

The application connects four computational components:

1. **Finite Element Analysis:** Calculates structural
   responses using a physics-based beam solver.
2. **Machine Learning:** Predicts deflection, bending
   moment, shear force, and support reactions.
3. **Preliminary RCC Design:** Estimates beam dimensions,
   flexural reinforcement, and stirrup requirements.
4. **Multi-Objective Optimization:** Compares candidate
   sections using concrete quantity, estimated steel
   quantity, material cost, and embodied carbon.

The optional Digital Twin prototype is an experimental extension and is not included in the main dashboard release. It is not required to run the integrated application.

### Running the Dashboard

Create and activate a Python virtual environment,
then install the project dependencies:

```bash
python -m pip install -r requirements.txt
```

Ensure the required trained model files are available.
Some existing model files are managed using Git LFS:

```bash
git lfs install
git lfs pull
```

Launch the application:

```bash
python -m streamlit run beamml_final.py
```

Open the local URL displayed by Streamlit.

### Supported RCC Design Configuration

The current RCC optimization engine uses:

- Three continuous beam spans
- Fixed left end and roller right end
- Two interior vertical supports
- M25 concrete and Fe415 reinforcement
- Dead UDL, live UDL, and midspan live point loads
- Eight live-load patterns
- A simplified factored gravity-load combination
- Candidate-based rectangular section optimization

The general ML analysis module supports additional
beam configurations, including one to four spans.

### Design Outputs

The integrated dashboard provides:

- Selected preliminary RCC beam dimensions
- Factored bending moment and shear force envelopes
- Required and provided reinforcement estimates
- Preliminary stirrup sizing and spacing
- FEM-versus-ML structural response comparisons
- Prediction error metrics
- Structural physics-consistency diagnostics
- Concrete and approximate reinforcement quantities
- Estimated material costs and embodied carbon
- Cost-carbon design alternatives
- Downloadable HTML reports and CSV results

### Example Optimization Results

For the example three-span beam with 5 m spans,
the implemented candidate search produced:

| Objective | Selected Section |
|---|---|
| Minimum concrete volume | 250 x 500 mm |
| Minimum estimated material cost | 230 x 550 mm |
| Minimum estimated embodied carbon | 230 x 550 mm |

The minimum-cost candidate produced approximately
14.01% lower estimated material cost and 12.35%
lower estimated embodied carbon relative to the
300 x 450 mm reference section.

These figures are based on illustrative unit rates
and approximate reinforcement quantities. They
are not verified construction cost estimates.

### Automated Validation

Run the existing consistency tests:

```bash
python tests/smoke_test.py
```

The smoke tests check:

- Vertical force equilibrium
- Bending moment continuity
- Preliminary RCC design calculation execution
- Candidate optimization consistency
- Expected optimization selections
- Material cost and carbon arithmetic

These are software consistency tests, not complete
validation against structural design standards.

### Engineering and Research Limitations

- RCC design checks are preliminary and incomplete.
- Anchorage, lap lengths, reinforcement cutoffs,
  complete load combinations, critical-section shear,
  and long-term serviceability require further checks.
- Steel quantities are comparative approximations,
  not finalized bar bending schedules.
- Material prices and emission factors are illustrative.
- ML predictions may violate structural constraints
  and can differ significantly from FEM.
- The trained ML models are not guaranteed to be
  faster than FEM for individual beam analyses.
- The digital twin has been evaluated using
  synthetic measurements, not real monitoring data.
- The software is not approved for construction
  or structural safety certification.

BeamML is an academic engineering research and
demonstration project.


## Project Structure

- app.py — Streamlit application
- fem2d.py — FEM solver
- generate_dataset.py — Synthetic dataset generation
- src/beamml_predict.py — XGBoost prediction pipeline
- src/beamml_hybrid.py — Hybrid ML prediction pipeline
- src/beamml_fem_reference.py — FEM reference comparison
- src/beam_schematic.py — Interactive beam schematic
- models/ — Trained models and configuration
- notebooks/ — Development and evaluation notebooks

## Limitations

BeamML is an educational proof-of-concept.

The model is trained on synthetic FEM-generated data and
may have significant errors for individual configurations.
Global equilibrium corrections do not guarantee complete
local structural compatibility.

It is not intended for safety-critical structural design,
construction decisions, or code-compliance verification.

## Future Improvements

- Expanded training datasets
- Improved physics-informed constraints
- Better prediction smoothness and continuity
- More loading and support configurations
- Independent engineering validation

## Status

BeamML v1.0 — College mini-project.

## License

No license has been specified.
