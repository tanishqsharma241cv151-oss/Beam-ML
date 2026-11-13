from pathlib import Path
import numpy as np
import pandas as pd
import joblib


PROFILE_POINTS = 51
MAX_SPANS = 4

INPUT_COLUMNS = (
    ["n_spans", "E_GPa", "left_support", "right_support"]
    + [
        f"{prefix}{i}"
        for prefix in ("L", "I", "w", "P", "aP")
        for i in range(1, 5)
    ]
)


def add_physics_features(X):
    X = X.copy()

    for i in range(1, 5):
        L = X[f"L{i}"].to_numpy(dtype=float)
        I = X[f"I{i}"].to_numpy(dtype=float)
        w = X[f"w{i}"].to_numpy(dtype=float)
        P = X[f"P{i}"].to_numpy(dtype=float)

        valid = (L > 0) & (I > 0)
        denominator = X["E_GPa"].to_numpy(dtype=float) * 1e6 * I

        udl_scale = np.zeros(len(X))
        point_scale = np.zeros(len(X))

        udl_scale[valid] = (
            1000 * w[valid] * L[valid] ** 4 / denominator[valid]
        )

        point_scale[valid] = (
            1000 * P[valid] * L[valid] ** 3 / denominator[valid]
        )

        X[f"udl_scale_{i}"] = udl_scale
        X[f"point_scale_{i}"] = point_scale
        X[f"combined_scale_{i}"] = udl_scale + point_scale

    return X


def calculate_slope(deflection_profile, beam_row):
    deflection = np.asarray(deflection_profile).reshape(
        MAX_SPANS, PROFILE_POINTS
    )

    slope = np.zeros_like(deflection, dtype=float)
    n_spans = int(beam_row["n_spans"])

    for i in range(n_spans):
        L = float(beam_row[f"L{i+1}"])
        x = np.linspace(0, L, PROFILE_POINTS)
        v_metres = deflection[i] / 1000.0
        slope[i] = np.gradient(v_metres, x)

    return slope


class BeamML:
    def __init__(self, project_root=None):
        self.root = (
            Path(project_root).resolve()
            if project_root is not None
            else Path(__file__).resolve().parent.parent
        )

        self.models = {
            "deflection": joblib.load(
                self.root / "models" / "profile_xgboost.pkl"
            ),
            "bending_moment": joblib.load(
                self.root / "notebooks" / "models" / "bm_xgboost_model.joblib"
            ),
            "shear": joblib.load(
                self.root / "models" / "shear_xgboost_model.joblib"
            ),
            "reactions": joblib.load(
                self.root / "notebooks" / "models" / "reaction_xgboost_baseline.joblib"
            ),
            "support_moments": joblib.load(
                self.root / "models" / "support_moment_xgboost_model.joblib"
            ),
        }

        self.feature_columns = joblib.load(
            self.root / "notebooks" / "models" / "bm_feature_columns.joblib"
        )

        for name, model in self.models.items():
            if getattr(model, "n_features_in_", None) != len(self.feature_columns):
                raise ValueError(
                    f"{name} model feature count does not match saved feature schema."
                )

    def predict(self, beam_input):
        if isinstance(beam_input, pd.Series):
            beam_input = beam_input.to_frame().T

        if not isinstance(beam_input, pd.DataFrame):
            raise TypeError("Input must be a pandas DataFrame or Series.")

        if len(beam_input) != 1:
            raise ValueError("Provide exactly one beam configuration.")

        missing = set(INPUT_COLUMNS) - set(beam_input.columns)
        if missing:
            raise ValueError(f"Missing input columns: {sorted(missing)}")

        base_input = beam_input[INPUT_COLUMNS].copy()
        row = base_input.iloc[0]

        n = int(row["n_spans"])
        if n < 1 or n > MAX_SPANS:
            raise ValueError("n_spans must be between 1 and 4.")

        engineered_input = add_physics_features(base_input)
        engineered_input = engineered_input[self.feature_columns]

        deflection_mm = self.models["deflection"].predict(
            engineered_input
        )[0].reshape(MAX_SPANS, PROFILE_POINTS)

        bending_moment = self.models["bending_moment"].predict(
            engineered_input
        )[0].reshape(MAX_SPANS, PROFILE_POINTS)

        shear_force = self.models["shear"].predict(
            engineered_input
        )[0].reshape(MAX_SPANS, PROFILE_POINTS)

        raw_reactions = self.models["reactions"].predict(
            engineered_input
        )[0].copy()

        support_moments = self.models["support_moments"].predict(
            engineered_input
        )[0].copy()

        # Apply support constraints
        if int(row["left_support"]) != 1:
            support_moments[0] = 0.0

        if int(row["right_support"]) != 1:
            support_moments[n] = 0.0

        for j in range(1, n):
            support_moments[j] = 0.0

        support_moments[n + 1:] = 0.0

        if int(row["left_support"]) == 2:
            raw_reactions[0] = 0.0

        if int(row["right_support"]) == 2:
            raw_reactions[n] = 0.0

        raw_reactions[n + 1:] = 0.0

        # Calculate applied force and moment
        lengths = np.array(
            [float(row[f"L{j+1}"]) for j in range(n)]
        )

        nodes = np.concatenate(([0.0], np.cumsum(lengths)))

        total_load = 0.0
        applied_moment = 0.0

        for j in range(n):
            L = lengths[j]
            x_start = nodes[j]

            w = float(row[f"w{j+1}"])
            P = float(row[f"P{j+1}"])
            aP = float(row[f"aP{j+1}"])

            total_load += w * L + P
            applied_moment += w * L * (x_start + L / 2)
            applied_moment += P * (x_start + aP * L)

        # Equilibrium correction
        corrected_reactions = raw_reactions.copy()

        active = np.arange(n + 1)

        if int(row["left_support"]) == 2:
            active = active[1:]

        if int(row["right_support"]) == 2:
            active = active[:-1]

        x_active = nodes[active]
        r_active = raw_reactions[active]

        target_moment = (
            applied_moment - np.sum(support_moments[:n+1])
        )

        A = np.vstack([
            np.ones(len(active)),
            x_active
        ])

        target = np.array([total_load, target_moment])

        correction_applied = False

        if len(active) >= 2 and np.linalg.matrix_rank(A) == 2:
            delta = A.T @ np.linalg.solve(
                A @ A.T,
                target - A @ r_active
            )

            corrected_reactions[active] = r_active + delta
            correction_applied = True

        # Equilibrium residuals
        final_active = corrected_reactions[active]

        force_residual = np.sum(final_active) - total_load
        moment_residual = np.dot(final_active, x_active) - target_moment

        slope_rad = calculate_slope(
            deflection_mm.reshape(-1), row
        )

        return {
            "deflection_mm": deflection_mm,
            "slope_rad": slope_rad,
            "bending_moment_kNm": bending_moment,
            "shear_force_kN": shear_force,
            "raw_reactions_kN": raw_reactions,
            "reactions_kN": corrected_reactions,
            "support_moments_kNm": support_moments,
            "equilibrium": {
                "correction_applied": correction_applied,
                "force_residual_kN": force_residual,
                "moment_residual_kNm": moment_residual,
                "max_reaction_change_kN": np.max(
                    np.abs(corrected_reactions - raw_reactions)
                ),
            },
        }
