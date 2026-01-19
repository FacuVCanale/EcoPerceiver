from pathlib import Path
from typing import Dict, List, Tuple
import io

import numpy as np
import pandas as pd
import streamlit as st
import torch
from torch.utils.data import DataLoader

from ecoperceiver.components import EcoPerceiverConfig
from ecoperceiver.constants import EC_TARGETS
from ecoperceiver.dataset import EcoPerceiverDataset, EcoPerceiverLoaderConfig
from ecoperceiver.metrics import collect_dataset_metrics, validate_modality_availability
from ecoperceiver.model import EcoPerceiver


def _to_list(x) -> List[str]:
    return list(x) if isinstance(x, (list, tuple)) else [x]


def _r2_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    if y_true.size == 0:
        return float("nan")
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    return float(1.0 - ss_res / ss_tot) if ss_tot > 0 else float("nan")


def _compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    if y_true.size == 0:
        return {"mae": float("nan"), "mse": float("nan"), "r2": float("nan")}
    mae = float(np.mean(np.abs(y_true - y_pred)))
    mse = float(np.mean((y_true - y_pred) ** 2))
    r2 = _r2_score(y_true, y_pred)
    return {"mae": mae, "mse": mse, "r2": r2}


def render_metrics(metrics: Dict[str, object]) -> None:
    st.subheader("Dataset Summary")
    st.write(
        {
            "rows": metrics["num_rows"],
            "sites": metrics["num_sites"],
            "tables": metrics["tables"],
            "time_range": metrics["time_range"],
            "modis_coverage": metrics["modis_coverage"],
            "phenocam_coverage": metrics["phenocam_coverage"],
        }
    )

    st.subheader("Rows per Site")
    st.dataframe(metrics["rows_per_site"])
    if not metrics["rows_per_site"].empty:
        st.bar_chart(metrics["rows_per_site"].set_index("site")["rows"])

    st.subheader("Missingness")
    st.write("Predictors")
    st.dataframe(metrics["predictor_missing_ratio"].rename("missing_ratio"))
    st.write("Targets")
    st.dataframe(metrics["target_missing_ratio"].rename("missing_ratio"))

    st.subheader("Target Statistics")
    st.dataframe(metrics["target_stats"])


def run_inference(
    data_dir: Path,
    targets: Tuple[str, ...],
    context_length: int,
    batch_size: int,
    use_modis: bool,
    use_phenocam: bool,
    device: str,
    checkpoint_path: str,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    dataset_config = EcoPerceiverLoaderConfig(
        targets=targets,
        context_length=context_length,
        use_modis=use_modis,
        use_phenocam=use_phenocam,
    )
    dataset = EcoPerceiverDataset(data_dir, dataset_config)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=False,
        collate_fn=dataset.collate_fn,
    )

    model_config = EcoPerceiverConfig(
        context_length=context_length,
        targets=targets,
    )
    model = EcoPerceiver(model_config).to(device)
    model.eval()

    if checkpoint_path:
        ckpt = torch.load(checkpoint_path, map_location="cpu")
        if isinstance(ckpt, dict) and "model" in ckpt:
            model.load_state_dict(ckpt["model"], strict=False)
        else:
            model.load_state_dict(ckpt, strict=False)

    preds_list = []
    targets_list = []

    progress = st.progress(0.0)
    status = st.empty()
    total_batches = max(len(loader), 1)

    with torch.no_grad():
        for idx, batch in enumerate(loader, start=1):
            status.write(f"Batch {idx}/{total_batches}")
            out = model(batch)
            preds = out.predictions.detach().cpu().numpy()
            preds_list.append(preds)
            if out.ground_truth is not None:
                targets_list.append(out.ground_truth.detach().cpu().numpy())
            progress.progress(min(idx / total_batches, 1.0))

    pred_arr = np.concatenate(preds_list, axis=0) if preds_list else np.empty((0, len(targets)))
    targ_arr = np.concatenate(targets_list, axis=0) if targets_list else np.empty((0, len(targets)))

    preds_df = pd.DataFrame(pred_arr, columns=targets)
    targs_df = pd.DataFrame(targ_arr, columns=targets) if targ_arr.size > 0 else pd.DataFrame(columns=targets)
    return preds_df, targs_df


def render_inference_results(preds: pd.DataFrame, targs: pd.DataFrame) -> pd.DataFrame:
    st.subheader("Inference Results")
    st.write(f"Predictions: {preds.shape[0]} rows")
    if not preds.empty:
        st.dataframe(preds.head(10))

    if targs.empty:
        st.info("No ground truth targets available in the dataset.")
        st.subheader("Exports")
        preds_csv = preds.to_csv(index=False).encode("utf-8")
        st.download_button("Download predictions CSV", preds_csv, file_name="predictions.csv")
        return pd.DataFrame()

    st.subheader("Metrics by Target")
    rows = []
    for col in preds.columns:
        y_true = targs[col].dropna().to_numpy()
        y_pred = preds.loc[targs[col].notna(), col].to_numpy()
        metrics = _compute_metrics(y_true, y_pred)
        rows.append({"target": col, **metrics})
    metrics_df = pd.DataFrame(rows)
    st.dataframe(metrics_df)

    st.subheader("Target Distributions")
    for col in preds.columns:
        st.write(f"{col}")
        st.line_chart(pd.DataFrame({"pred": preds[col], "true": targs.get(col)}).dropna())

    st.subheader("Pred vs True Scatter")
    for col in preds.columns:
        if col not in targs:
            continue
        df = pd.DataFrame({"pred": preds[col], "true": targs[col]}).dropna()
        if not df.empty:
            st.scatter_chart(df, x="true", y="pred")

    st.subheader("Exports")
    preds_csv = preds.to_csv(index=False).encode("utf-8")
    targs_csv = targs.to_csv(index=False).encode("utf-8")
    metrics_csv = metrics_df.to_csv(index=False).encode("utf-8")
    st.download_button("Download predictions CSV", preds_csv, file_name="predictions.csv")
    st.download_button("Download targets CSV", targs_csv, file_name="targets.csv")
    st.download_button("Download metrics CSV", metrics_csv, file_name="metrics.csv")

    export_plots = st.checkbox("Generate PNG plots for download (requires matplotlib)")
    if export_plots:
        try:
            import matplotlib.pyplot as plt
        except Exception as exc:
            st.warning(f"matplotlib not available: {exc}")
            return

        for col in preds.columns:
            df = pd.DataFrame({"pred": preds[col], "true": targs[col]}).dropna()
            if df.empty:
                continue

            fig, ax = plt.subplots(figsize=(6, 3))
            ax.plot(df["true"].to_numpy(), label="true", linewidth=1)
            ax.plot(df["pred"].to_numpy(), label="pred", linewidth=1)
            ax.set_title(f"{col} - Series")
            ax.legend()
            buf = io.BytesIO()
            fig.savefig(buf, format="png", bbox_inches="tight")
            plt.close(fig)
            st.download_button(
                f"Download {col} series PNG",
                buf.getvalue(),
                file_name=f"{col}_series.png",
                mime="image/png",
            )

            fig, ax = plt.subplots(figsize=(4, 4))
            ax.scatter(df["true"], df["pred"], s=8, alpha=0.6)
            ax.set_xlabel("true")
            ax.set_ylabel("pred")
            ax.set_title(f"{col} - Scatter")
            buf = io.BytesIO()
            fig.savefig(buf, format="png", bbox_inches="tight")
            plt.close(fig)
            st.download_button(
                f"Download {col} scatter PNG",
                buf.getvalue(),
                file_name=f"{col}_scatter.png",
                mime="image/png",
            )

    return metrics_df


def save_exports_to_folder(
    export_dir: Path,
    preds: pd.DataFrame,
    targs: pd.DataFrame,
    metrics_df: pd.DataFrame,
    export_plots: bool,
) -> List[Path]:
    export_dir.mkdir(parents=True, exist_ok=True)
    written: List[Path] = []

    preds_path = export_dir / "predictions.csv"
    preds.to_csv(preds_path, index=False)
    written.append(preds_path)

    if not targs.empty:
        targs_path = export_dir / "targets.csv"
        targs.to_csv(targs_path, index=False)
        written.append(targs_path)

    if not metrics_df.empty:
        metrics_path = export_dir / "metrics.csv"
        metrics_df.to_csv(metrics_path, index=False)
        written.append(metrics_path)

    if export_plots and not targs.empty:
        try:
            import matplotlib.pyplot as plt
        except Exception:
            return written

        for col in preds.columns:
            df = pd.DataFrame({"pred": preds[col], "true": targs[col]}).dropna()
            if df.empty:
                continue
            fig, ax = plt.subplots(figsize=(6, 3))
            ax.plot(df["true"].to_numpy(), label="true", linewidth=1)
            ax.plot(df["pred"].to_numpy(), label="pred", linewidth=1)
            ax.set_title(f"{col} - Series")
            ax.legend()
            series_path = export_dir / f"{col}_series.png"
            fig.savefig(series_path, format="png", bbox_inches="tight")
            plt.close(fig)
            written.append(series_path)

            fig, ax = plt.subplots(figsize=(4, 4))
            ax.scatter(df["true"], df["pred"], s=8, alpha=0.6)
            ax.set_xlabel("true")
            ax.set_ylabel("pred")
            ax.set_title(f"{col} - Scatter")
            scatter_path = export_dir / f"{col}_scatter.png"
            fig.savefig(scatter_path, format="png", bbox_inches="tight")
            plt.close(fig)
            written.append(scatter_path)

    return written


def main() -> None:
    st.set_page_config(page_title="EcoPerceiver Dataset Explorer", layout="wide")
    st.title("EcoPerceiver Dataset Explorer")

    with st.sidebar:
        st.header("Dataset")
        data_dir = st.text_input("Data directory", value="data/fake_carbonsense")
        sample_limit = st.number_input("Sample limit (metrics)", min_value=0, value=0, step=1000)
        st.header("Inference")
        targets = st.multiselect("Targets", options=_to_list(EC_TARGETS), default=["NEE"])
        context_length = st.number_input("Context length", min_value=2, max_value=128, value=32, step=1)
        batch_size = st.number_input("Batch size", min_value=1, max_value=1024, value=32, step=1)
        use_modis = st.checkbox("Use MODIS", value=False)
        use_phenocam = st.checkbox("Use Phenocam", value=False)
        device = st.selectbox("Device", options=["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"])
        checkpoint_path = st.text_input("Checkpoint path (optional)", value="")
        st.header("Exports")
        export_dir = st.text_input("Export folder", value="exports")
        export_pngs = st.checkbox("Save PNG plots to folder", value=False)

    data_path = Path(data_dir)

    if st.button("Compute Dataset Metrics"):
        metrics = collect_dataset_metrics(
            data_path,
            sample_limit=sample_limit if sample_limit > 0 else None,
        )
        render_metrics(metrics)

    st.divider()
    st.header("Run Inference")
    if st.button("Run Inference"):
        if not targets:
            st.error("Select at least one target.")
            return
        use_modis, use_phenocam, warnings = validate_modality_availability(
            data_path, use_modis, use_phenocam
        )
        for key, msg in warnings.items():
            st.warning(msg)

        preds, targs = run_inference(
            data_dir=data_path,
            targets=tuple(targets),
            context_length=int(context_length),
            batch_size=int(batch_size),
            use_modis=use_modis,
            use_phenocam=use_phenocam,
            device=device,
            checkpoint_path=checkpoint_path.strip(),
        )
        metrics_df = render_inference_results(preds, targs)
        st.session_state["last_preds"] = preds
        st.session_state["last_targs"] = targs
        st.session_state["last_metrics"] = metrics_df

    if "last_preds" in st.session_state and st.session_state["last_preds"] is not None:
        st.divider()
        st.header("Save Exports to Folder")
        if st.button("Save exports"):
            written = save_exports_to_folder(
                export_dir=Path(export_dir),
                preds=st.session_state["last_preds"],
                targs=st.session_state.get("last_targs", pd.DataFrame()),
                metrics_df=st.session_state.get("last_metrics", pd.DataFrame()),
                export_plots=export_pngs,
            )
            if written:
                st.success(f"Saved {len(written)} files to {export_dir}")
            else:
                st.warning("No files were written.")


if __name__ == "__main__":
    main()
