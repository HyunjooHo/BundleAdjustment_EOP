"""
EOP refinement using collinearity equations and iterative least squares.

Author: Hyunjoo Ho
"""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import fsolve


class BundleAdjustmentEOP:
    """Refine exterior orientation parameters for multiple images."""

    def __init__(self):
        # Image size in pixels
        self.img_w = 7952
        self.img_h = 5304

        # Pixel size in meters
        self.one_px = 4.4e-6

        # Fixed interior orientation parameters [xp, yp, c] in meters
        self.init_iop = np.array(
            [-0.094217e-3, -0.033517e-3, 32.784e-3],
            dtype=float,
        )

        # Expected input columns
        self.required_columns = ["GCP", "X(m)", "Y(m)", "Z(m)", "Image", "x(px)", "y(px)"]

    def load_inputs(self, csv_path: str | Path) -> pd.DataFrame:
        """Load input observations from CSV and convert pixel coordinates to image coordinates."""
        df = pd.read_csv(csv_path).copy()

        missing = [col for col in self.required_columns if col not in df.columns]
        if missing:
            raise ValueError(f"Missing required columns: {missing}")

        # Remove incomplete rows
        df = df.dropna(subset=self.required_columns).copy()

        # Convert numeric columns explicitly
        numeric_cols = ["X(m)", "Y(m)", "Z(m)", "x(px)", "y(px)"]
        for col in numeric_cols:
            df[col] = pd.to_numeric(df[col], errors="coerce")

        df = df.dropna(subset=numeric_cols + ["Image", "GCP"]).copy()

        # Convert pixel coordinates to centered metric image coordinates
        df["x_m"] = (df["x(px)"] - self.img_w / 2.0) * self.one_px
        df["y_m"] = (self.img_h / 2.0 - df["y(px)"]) * self.one_px

        return df.reset_index(drop=True)

    def prepare_groups(self, df: pd.DataFrame):
        """Group observations by image identifier."""
        images = pd.unique(df["Image"])
        gcps = pd.unique(df["GCP"])

        image_groups = {
            img_id: df[df["Image"] == img_id].reset_index(drop=True)
            for img_id in images
        }

        return images, gcps, image_groups

    def solve_height(self, XA, YA, ZA, xa, ya, XB, YB, ZB, xb, yb, c):
        """Solve the initialization equation for camera height."""
        def height_eq(H):
            ground_sq = (XB - XA) ** 2 + (YB - YA) ** 2
            image_sq = (
                (xb / c * (H - ZB) - xa / c * (H - ZA)) ** 2
                + (yb / c * (H - ZB) - ya / c * (H - ZA)) ** 2
            )
            return image_sq - ground_sq

        guesses = [100.0, 200.0, 500.0, 1000.0, ZA + 100.0, ZB + 100.0]
        roots = []

        for guess in guesses:
            try:
                root = float(fsolve(height_eq, guess)[0])
                if np.isfinite(root):
                    roots.append(root)
            except Exception:
                continue

        if not roots:
            raise RuntimeError("Failed to solve initial height.")

        # Use the largest valid root as a practical replacement
        # for the symbolic root selection in the original workflow
        roots = np.unique(np.round(np.array(roots), decimals=8))
        return float(np.max(roots))

    def estimate_initial_eops(self, images, image_groups):
        """Estimate initial EOPs for each image."""
        _, _, c = self.init_iop
        init_eop = []

        for img_id in images:
            img_df = image_groups[img_id]
            n_obs = len(img_df)

            if n_obs < 2:
                raise ValueError(
                    f"Image {img_id} has only {n_obs} observation(s). "
                    "At least 2 observations are required."
                )

            A1_rows = []
            Y1_rows = []
            H1 = None

            for i in range(n_obs):
                ptA = img_df.iloc[i]
                ptB = img_df.iloc[i + 1] if i < n_obs - 1 else img_df.iloc[i - 1]

                XA = float(ptA["X(m)"])
                YA = float(ptA["Y(m)"])
                ZA = float(ptA["Z(m)"])
                xa = float(ptA["x_m"])
                ya = float(ptA["y_m"])

                XB = float(ptB["X(m)"])
                YB = float(ptB["Y(m)"])
                ZB = float(ptB["Z(m)"])
                xb = float(ptB["x_m"])
                yb = float(ptB["y_m"])

                H1 = self.solve_height(XA, YA, ZA, xa, ya, XB, YB, ZB, xb, yb, c)

                x_arb = xa * (H1 - ZA) / c
                y_arb = ya * (H1 - ZA) / c

                A1_rows.append([x_arb, -y_arb, 1.0, 0.0])
                A1_rows.append([y_arb,  x_arb, 0.0, 1.0])

                Y1_rows.append(XA)
                Y1_rows.append(YA)

            A1 = np.array(A1_rows, dtype=float)
            Y1 = np.array(Y1_rows, dtype=float)

            dX1, *_ = np.linalg.lstsq(A1, Y1, rcond=None)

            init_kap = np.arctan2(dX1[1], dX1[0])
            init_eop.append([dX1[2], dX1[3], H1, 0.0, 0.0, init_kap])

        return np.array(init_eop, dtype=float)

    def project_point(self, eop, X, Y, Z):
        """Project a 3D point to image coordinates using collinearity equations."""
        Xo, Yo, Zo, omg, phi, kap = eop
        xp, yp, c = self.init_iop

        r11 = np.cos(phi) * np.cos(kap)
        r12 = -np.cos(phi) * np.sin(kap)
        r13 = np.sin(phi)

        r21 = np.cos(omg) * np.sin(kap) + np.sin(omg) * np.sin(phi) * np.cos(kap)
        r22 = np.cos(omg) * np.cos(kap) - np.sin(omg) * np.sin(phi) * np.sin(kap)
        r23 = -np.sin(omg) * np.cos(phi)

        r31 = np.sin(omg) * np.sin(kap) - np.cos(omg) * np.sin(phi) * np.cos(kap)
        r32 = np.sin(omg) * np.cos(kap) + np.cos(omg) * np.sin(phi) * np.sin(kap)
        r33 = np.cos(omg) * np.cos(phi)

        dX = X - Xo
        dY = Y - Yo
        dZ = Z - Zo

        Nx = r11 * dX + r21 * dY + r31 * dZ
        Ny = r12 * dX + r22 * dY + r32 * dZ
        De = r13 * dX + r23 * dY + r33 * dZ

        x = xp - c * Nx / De
        y = yp - c * Ny / De

        return np.array([x, y], dtype=float)

    def numerical_jacobian(self, eop, X, Y, Z):
        """Compute the numerical Jacobian with respect to EOP parameters."""
        f0 = self.project_point(eop, X, Y, Z)
        jac = np.zeros((2, 6), dtype=float)

        # Use separate step sizes for position and rotation parameters
        steps = np.array([1e-4, 1e-4, 1e-4, 1e-8, 1e-8, 1e-8], dtype=float)

        for i in range(6):
            trial = eop.copy()
            trial[i] += steps[i]
            f1 = self.project_point(trial, X, Y, Z)
            jac[:, i] = (f1 - f0) / steps[i]

        return jac, f0

    def run_least_squares(self, images, image_groups, init_eop, max_iter=100):
        """Run iterative EOP-only least-squares refinement."""
        it_eop = init_eop.copy()
        n_images = len(images)
        lim = 1e-6 * np.ones(n_images * 6, dtype=float)

        iteration_count = 1

        while True:
            A2_rows = []
            Y2_rows = []

            for j, img_id in enumerate(images):
                img_df = image_groups[img_id]
                current_eop = it_eop[j]

                for _, row in img_df.iterrows():
                    X = float(row["X(m)"])
                    Y = float(row["Y(m)"])
                    Z = float(row["Z(m)"])

                    obs_x = float(row["x_m"])
                    obs_y = float(row["y_m"])

                    jac_local, proj = self.numerical_jacobian(current_eop, X, Y, Z)

                    block_row = np.zeros((2, n_images * 6), dtype=float)
                    col1 = 6 * j
                    col2 = 6 * (j + 1)
                    block_row[:, col1:col2] = jac_local

                    A2_rows.append(block_row[0])
                    A2_rows.append(block_row[1])

                    Y2_rows.append(obs_x - proj[0])
                    Y2_rows.append(obs_y - proj[1])

            A2 = np.array(A2_rows, dtype=float)
            Y2 = np.array(Y2_rows, dtype=float)

            dX2, *_ = np.linalg.lstsq(A2, Y2, rcond=None)

            if np.all(np.abs(dX2) < lim):
                break

            it_eop = it_eop + dX2.reshape(n_images, 6)
            iteration_count += 1

            if iteration_count > max_iter:
                print("Warning: maximum iteration count reached before convergence.")
                break

        return it_eop, iteration_count

    def compute_residuals(self, images, image_groups, final_eop):
        """Compute residuals for all image observations."""
        residual_rows = []

        for j, img_id in enumerate(images):
            img_df = image_groups[img_id]
            current_eop = final_eop[j]

            for idx, row in img_df.iterrows():
                X = float(row["X(m)"])
                Y = float(row["Y(m)"])
                Z = float(row["Z(m)"])

                obs_x = float(row["x_m"])
                obs_y = float(row["y_m"])

                pred = self.project_point(current_eop, X, Y, Z)
                vx = obs_x - pred[0]
                vy = obs_y - pred[1]
                mag = np.sqrt(vx**2 + vy**2)

                residual_rows.append(
                    {
                        "image": img_id,
                        "point_index": idx,
                        "vx_m": vx,
                        "vy_m": vy,
                        "v_magnitude_m": mag,
                        "vx_px": vx / self.one_px,
                        "vy_px": vy / self.one_px,
                        "v_magnitude_px": mag / self.one_px,
                    }
                )

        return pd.DataFrame(residual_rows)

    @staticmethod
    def to_degree_table(images, eops):
        """Convert EOP angles from radians to degrees."""
        return pd.DataFrame(
            {
                "image": images,
                "Xo": eops[:, 0],
                "Yo": eops[:, 1],
                "Zo": eops[:, 2],
                "omega_deg": np.rad2deg(eops[:, 3]),
                "phi_deg": np.rad2deg(eops[:, 4]),
                "kappa_deg": np.rad2deg(eops[:, 5]),
            }
        )


def main():
    """Run the complete EOP estimation workflow."""
    csv_path = Path("data") / "bundle_inputs_demo.csv"
    output_dir = Path("results")
    output_dir.mkdir(exist_ok=True)

    engine = BundleAdjustmentEOP()

    df = engine.load_inputs(csv_path)
    images, gcps, image_groups = engine.prepare_groups(df)

    init_eop = engine.estimate_initial_eops(images, image_groups)
    init_eop_table = engine.to_degree_table(images, init_eop)

    final_eop, iteration_num = engine.run_least_squares(images, image_groups, init_eop)
    final_eop_table = engine.to_degree_table(images, final_eop)

    residual_df = engine.compute_residuals(images, image_groups, final_eop)
    residual_summary = (
        residual_df.groupby("image")["v_magnitude_px"]
        .agg(["mean", "max", "count"])
        .reset_index()
    )
    overall_rms_px = float(np.sqrt(np.mean(residual_df["v_magnitude_px"] ** 2)))

    init_eop_table.to_csv(output_dir / "initial_eops.csv", index=False)
    final_eop_table.to_csv(output_dir / "final_eops.csv", index=False)
    residual_df.to_csv(output_dir / "residuals.csv", index=False)
    residual_summary.to_csv(output_dir / "residual_summary.csv", index=False)

    print("Initial EOPs:")
    print(init_eop_table.to_string(index=False))

    print("\nIteration count:")
    print(iteration_num)

    print("\nFinal EOPs:")
    print(final_eop_table.to_string(index=False))

    print("\nResidual summary (pixels):")
    print(residual_summary.to_string(index=False))

    print("\nOverall RMS (px):")
    print(f"{overall_rms_px:.6f}")


if __name__ == "__main__":
    main()