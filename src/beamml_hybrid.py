
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

try:
    from .beamml_predict import (
        BeamML,
        INPUT_COLUMNS,
        MAX_SPANS,
        PROFILE_POINTS,
        add_physics_features,
        calculate_slope,
    )
except ImportError:
    from beamml_predict import (
    BeamML,
    INPUT_COLUMNS,
    MAX_SPANS,
    PROFILE_POINTS,
    add_physics_features,
    calculate_slope,
)



def correct_hybrid_shear(shear, reactions, n_spans):
    V = np.asarray(shear, dtype=float).copy()
    R = np.asarray(reactions, dtype=float)

    implied = np.zeros(n_spans + 1)
    implied[0] = V[0, 0]

    for i in range(1, n_spans):
        implied[i] = V[i, 0] - V[i - 1, -1]

    implied[n_spans] = -V[n_spans - 1, -1]

    delta = R[:n_spans + 1] - implied

    B = np.zeros((n_spans + 1, 2 * n_spans))
    B[0, 0] = 1.0

    for i in range(1, n_spans):
        B[i, 2 * i] = 1.0
        B[i, 2 * i - 1] = -1.0

    B[n_spans, -1] = -1.0

    endpoint_corrections = np.linalg.lstsq(
        B, delta, rcond=None
    )[0]

    for i in range(n_spans):
        start_delta = endpoint_corrections[2 * i]
        end_delta = endpoint_corrections[2 * i + 1]

        V[i] += np.linspace(
            start_delta, end_delta, V.shape[1]
        )

    return V



def correct_deflection_supports(
    profile, n_spans, left_support, right_support
):
    V = np.asarray(profile, dtype=float).copy().reshape(4, 51)
    t = np.linspace(0.0, 1.0, 51)

    for i in range(n_spans):
        left_free = (i == 0 and left_support == 2)
        right_free = (
            i == n_spans - 1 and right_support == 2
        )

        e_left = 0.0 if left_free else V[i, 0]
        e_right = 0.0 if right_free else V[i, -1]

        V[i] -= (1 - t) * e_left + t * e_right

    return V


class BeamMLMultiTask(nn.Module):
    def __init__(self, input_dim=36):
        super().__init__()

        self.backbone = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Linear(256, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Linear(256, 128),
            nn.GELU(),
        )

        self.heads = nn.ModuleDict({
            "deflection": nn.Linear(128, 204),
            "bending_moment": nn.Linear(128, 204),
            "shear": nn.Linear(128, 204),
            "reactions": nn.Linear(128, 5),
            "support_moments": nn.Linear(128, 5),
        })

    def forward(self, x):
        features = self.backbone(x)
        return {
            name: head(features)
            for name, head in self.heads.items()
        }


class BeamMLHybrid:
    def __init__(self, project_root=None, device="cpu"):

        self.root = (
            Path(project_root).resolve()
            if project_root is not None
            else Path(__file__).resolve().parent.parent
        )

        self.device = torch.device(device)

        # Load existing XGBoost prediction engine
        self.xgb = BeamML(project_root=self.root)

        # Avoid excessive Joblib multiprocessing
        for model in self.xgb.models.values():
            if hasattr(model, "n_jobs"):
                model.n_jobs = 1

        # Load trained neural network
        checkpoint_path = (
            self.root / "models" / "beamml_multitask_best.pth"
        )

        checkpoint = torch.load(
            checkpoint_path,
            map_location=self.device,
            weights_only=False,
        )

        self.feature_columns = checkpoint["feature_columns"]
        self.target_scales = checkpoint["target_scales"]

        self.scaler_mean = np.asarray(
            checkpoint["input_scaler_mean"], dtype=np.float32
        )

        self.scaler_scale = np.asarray(
            checkpoint["input_scaler_scale"], dtype=np.float32
        )

        self.nn = BeamMLMultiTask(
            input_dim=checkpoint["input_dim"]
        ).to(self.device)

        self.nn.load_state_dict(
            checkpoint["model_state_dict"]
        )

        self.nn.eval()

    def predict(self, beam_input):

        if isinstance(beam_input, pd.Series):
            beam_input = beam_input.to_frame().T

        if not isinstance(beam_input, pd.DataFrame):
            raise TypeError("Input must be a pandas DataFrame or Series.")

        if len(beam_input) != 1:
            raise ValueError("Provide exactly one beam configuration.")

        missing = set(INPUT_COLUMNS) - set(beam_input.columns)

        if missing:
            raise ValueError(f"Missing columns: {sorted(missing)}")

        base = beam_input[INPUT_COLUMNS].copy()
        row = base.iloc[0]

        n = int(row["n_spans"])

        if not 1 <= n <= MAX_SPANS:
            raise ValueError("n_spans must be between 1 and 4.")

        # XGBoost predictions
        xgb_result = self.xgb.predict(base)

        deflection = xgb_result["deflection_mm"].copy()

        deflection = correct_deflection_supports(
            deflection,
            n,
            int(row["left_support"]),
            int(row["right_support"])
        )
        shear = xgb_result["shear_force_kN"].copy()

        # Neural network preprocessing
        features = add_physics_features(base)
        features = features[self.feature_columns]

        X = features.to_numpy(dtype=np.float32)

        X = (X - self.scaler_mean) / self.scaler_scale

        tensor = torch.from_numpy(X).to(self.device)

        with torch.inference_mode():
            nn_outputs = self.nn(tensor)

        predictions = {
            name: output.cpu().numpy()[0]
            * self.target_scales[name]
            for name, output in nn_outputs.items()
        }

        # Bending moment profile
        bending_moment = predictions[
            "bending_moment"
        ].reshape(MAX_SPANS, PROFILE_POINTS).copy()

        # Enforce internal support continuity
        for s in range(1, n):
            avg = 0.5 * (
                bending_moment[s - 1, -1]
                + bending_moment[s, 0]
            )

            bending_moment[s - 1, -1] = avg
            bending_moment[s, 0] = avg

        # Reaction and external moment predictions
        reactions = predictions["reactions"].astype(float).copy()
        moments = predictions["support_moments"].astype(float).copy()

        left = int(row["left_support"])
        right = int(row["right_support"])

        active = np.arange(n + 1)

        if left == 2:
            reactions[0] = 0.0
            active = active[1:]

        if right == 2:
            reactions[n] = 0.0
            active = active[:-1]

        reactions[n + 1:] = 0.0

        # Only fixed ends can have external reaction moments
        external_moments = np.zeros(5, dtype=float)

        if left == 1:
            external_moments[0] = moments[0]

        if right == 1:
            external_moments[n] = moments[n]

        lengths = np.array([
            float(row[f"L{i+1}"])
            for i in range(n)
        ])

        positions = np.concatenate((
            [0.0], np.cumsum(lengths)
        ))

        total_force = 0.0
        total_moment = 0.0

        for i in range(n):

            L = lengths[i]
            x0 = positions[i]

            w = float(row[f"w{i+1}"])
            P = float(row[f"P{i+1}"])
            a = float(row[f"aP{i+1}"])

            total_force += w * L + P

            total_moment += w * L * (x0 + L / 2)
            total_moment += P * (x0 + a * L)

        # Joint equilibrium correction
        variables = []
        columns = []

        for k in active:
            variables.append(("R", k))
            columns.append([1.0, positions[k]])

        if left == 1:
            variables.append(("M", 0))
            columns.append([0.0, 1.0])

        if right == 1:
            variables.append(("M", n))
            columns.append([0.0, 1.0])

        A = np.array(columns, dtype=float).T

        current = np.array([
            reactions.sum(),
            np.dot(reactions[:n+1], positions)
            + external_moments.sum(),
        ])

        target = np.array([
            total_force,
            total_moment,
        ])

        b = target - current

        scales = np.array([
            self.target_scales["reactions"]
            if kind == "R"
            else self.target_scales["support_moments"]
            for kind, _ in variables
        ])

        AS = A * scales[None, :]

        if np.linalg.matrix_rank(AS) == 2:

            correction_scaled = np.linalg.lstsq(
                AS, b, rcond=None
            )[0]

            correction = correction_scaled * scales

            for (kind, k), delta in zip(
                variables, correction
            ):
                if kind == "R":
                    reactions[k] += delta
                else:
                    external_moments[k] += delta

        force_residual = (
            reactions.sum() - total_force
        )

        moment_residual = (
            np.dot(reactions[:n+1], positions)
            + external_moments.sum()
            - total_moment
        )

        # Enforce shear-reaction consistency
        shear = correct_hybrid_shear(
            shear, reactions, n
        )

        slope = calculate_slope(
            deflection.reshape(-1), row
        )

        return {
            "deflection_mm": deflection,
            "slope_rad": slope,
            "bending_moment_kNm": bending_moment,
            "shear_force_kN": shear,
            "raw_reactions_kN": predictions["reactions"],
            "reactions_kN": reactions,
            "support_moments_kNm": external_moments,
            "equilibrium": {
                "correction_applied": True,
                "force_residual_kN": float(force_residual),
                "moment_residual_kNm": float(moment_residual),
                "max_reaction_change_kN": float(
                    np.max(
                        np.abs(
                            reactions - predictions["reactions"]
                        )
                    )
                ),
            },
        }
