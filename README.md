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
