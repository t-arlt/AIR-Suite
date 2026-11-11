"""Process-level orchestration, retry handling and CSV persistence."""

from __future__ import annotations

import csv
import multiprocessing as mp
import os
import queue
import tempfile
import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence

from air_inference.batch_probe import determine_batch_per_gpu
from air_inference.files import (
    default_output_root,
<<<<<<< HEAD
    discover_tiffs,
=======
    count_tiffs,
>>>>>>> d1f95e9 (Update AIR Suite to v2.0.1)
    ensure_safe_output_root,
    output_paths_for_image,
)
from air_inference.model_registry import ModelRecord
from air_inference.processing.preview import (
    save_model_ranking_graph,
    save_summary_graphs,
)
from air_inference.worker import inference_worker_entry
from air_core.run_manifest import (
    build_run_manifest,
    new_run_id,
    update_manifest,
    write_json_atomic,
)

LogCallback = Callable[[str], None]
MessageCallback = Callable[[str, Any], None]

CSV_FIELDS = [
    "timestamp",
    "run_id",
    "suite_version",
    "provenance_schema_version",
    "input_path",
    "relative_path",
    "input_hash",
    "output_path",
    "output_hash",
    "confidence_path",
    "preview_path",
    "status",
    "task",
    "model_id",
    "network",
    "network_display_name",
    "network_hash",
    "network_architecture_signature",
    "network_compatibility",
    "checkpoint",
    "checkpoint_hash",
    "epoch",
    "selection_profile",
    "selection_score",
    "model_validation_loss",
    "model_psnr",
    "model_ssim",
    "model_mae",
    "model_edge_error",
    "model_gradient_error",
    "model_mask_dice",
    "loss_hash",
    "generator_name",
    "generator_hash",
    "dataset_manifest_hash",
    "runtime_python",
    "runtime_torch",
    "runtime_cuda",
    "input_dtype",
    "input_shape",
    "normalization",
    "normalization_source",
    "normalization_low",
    "normalization_high",
    "input_min",
    "input_max",
    "input_mean",
    "input_std",
    "output_min",
    "output_max",
    "output_mean",
    "output_std",
    "correction_mae_normalized",
    "correction_rmse_normalized",
    "mean_shift_normalized",
    "std_ratio",
    "edge_retention_ratio",
    "confidence_mean",
    "confidence_p05",
    "uncertainty_mean",
    "uncertainty_p95",
    "reference_path",
    "reference_mae",
    "reference_psnr",
    "reference_ssim",
    "tile_size",
    "overlap",
    "batch_per_gpu",
    "gpu_ids",
    "processing_seconds",
]


@dataclass
class InferenceRunResult:
    """Summary returned by one complete batch-processing run."""

    output_root: str
    csv_path: str
    summary_png: str
    ranking_png: str
    run_manifest_path: str
    run_id: str
    processed: int
    skipped: int
    failed: int
<<<<<<< HEAD
    rows: List[Dict[str, Any]]
=======
    rows: List[Dict[str, Any]]  # Preview only; batch data remains on disk.
>>>>>>> d1f95e9 (Update AIR Suite to v2.0.1)


class InferenceController:
    """Run disposable workers and keep the caller free of CUDA contexts."""

    def __init__(
        self,
        configuration: Dict[str, Any],
        log: LogCallback = print,
        message_callback: Optional[MessageCallback] = None,
    ) -> None:
        self.configuration = configuration
        self.log = log
        self.message_callback = message_callback
        self.context = mp.get_context("spawn")
        self.stop_event: Optional[Any] = None
        self.active_process: Optional[Any] = None

    def stop(self) -> None:
        """Request controlled processing stop."""
        if self.stop_event is not None:
            self.stop_event.set()

    def _emit(self, message_type: str, payload: Any) -> None:
        if self.message_callback is not None:
            self.message_callback(message_type, payload)

    @staticmethod
    def _append_csv(
        path: str,
        row: Dict[str, Any],
    ) -> None:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        exists = os.path.isfile(path) and os.path.getsize(path) > 0
        with open(path, "a", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=CSV_FIELDS,
                extrasaction="ignore",
            )
            if not exists:
                writer.writeheader()
            writer.writerow({key: row.get(key, "") for key in CSV_FIELDS})

    def _run_worker(
        self,
        payload: Dict[str, Any],
<<<<<<< HEAD
=======
        on_result: Optional[Callable[[Dict[str, Any]], None]] = None,
>>>>>>> d1f95e9 (Update AIR Suite to v2.0.1)
    ) -> Dict[str, Any]:
        message_queue = self.context.Queue()
        self.stop_event = self.context.Event()
        process = self.context.Process(
            target=inference_worker_entry,
            args=(payload, self.stop_event, message_queue),
            name="air-inference-worker",
        )
        self.active_process = process
        process.start()
        outcome: Dict[str, Any] = {"reason": "error", "rows": []}
        rows: List[Dict[str, Any]] = []
        try:
            idle_after_exit = 0
            while process.is_alive() or idle_after_exit < 5:
                try:
                    message_type, message_payload = message_queue.get(
                        timeout=0.15
                    )
                    idle_after_exit = 0
                except queue.Empty:
                    if not process.is_alive():
                        idle_after_exit += 1
                    continue
                if message_type == "result":
                    row = dict(message_payload)
<<<<<<< HEAD
                    rows.append(row)
                    outcome["rows"] = rows
=======
                    if on_result is None:
                        rows.append(row)
                    else:
                        on_result(row)
>>>>>>> d1f95e9 (Update AIR Suite to v2.0.1)
                elif message_type == "failed":
                    outcome.update(dict(message_payload))
                elif message_type == "finished":
                    outcome.update(dict(message_payload))
                self._emit(message_type, message_payload)
            process.join(timeout=10.0)
            if process.is_alive():
                process.terminate()
                process.join(timeout=5.0)
            if process.exitcode not in (0, None) and outcome.get("reason") == "error":
                outcome["error"] = (
                    f"Inference worker exited with code {process.exitcode}."
                )
        finally:
            self.active_process = None
            self.stop_event = None
            try:
                message_queue.close()
                message_queue.join_thread()
            except Exception:
                pass
        outcome["rows"] = rows
        return outcome

    def run_preview(
        self,
        model: ModelRecord,
        input_path: str,
        input_root: str,
        gpu_ids: Sequence[int],
        cache_directory: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Generate a single-image preview in an isolated worker."""
        cache_root = cache_directory or self.configuration["preview"].get(
            "cache_directory"
        )
        if not cache_root:
            cache_root = os.path.join(
                tempfile.gettempdir(),
                "air_inference_preview",
            )
        os.makedirs(cache_root, exist_ok=True)
        paths = output_paths_for_image(
            input_path,
            input_root,
            cache_root,
        )
        payload = {
            "configuration": self.configuration,
            "model_record": {
                **model.to_dict(),
                "run_id": "preview",
            },
            "files": [input_path],
            "input_root": input_root,
            "output_root": cache_root,
            "gpu_ids": list(gpu_ids),
            "batch_per_gpu": 1,
            "preview_only": True,
        }
        outcome = self._run_worker(payload)
        rows = outcome.get("rows", [])
        if outcome.get("reason") not in {"complete", "stopped"} or not rows:
            raise RuntimeError(outcome.get("error", "Preview failed."))
        row = dict(rows[-1])
        row["preview_path"] = paths["preview"]
        return row

    def process_folder(
        self,
        model: ModelRecord,
        input_root: str,
        output_root: Optional[str],
        gpu_ids: Sequence[int],
        all_models: Optional[Sequence[ModelRecord]] = None,
    ) -> InferenceRunResult:
        """Restore all TIFFs recursively with safe CUDA-level retries."""
        input_abs = os.path.abspath(input_root)
        if not os.path.isdir(input_abs):
            raise FileNotFoundError(f"Input folder does not exist: {input_abs}")
        selected_output = output_root or default_output_root(
            input_abs,
            model.task,
            self.configuration,
        )
        output_abs = ensure_safe_output_root(input_abs, selected_output)
<<<<<<< HEAD
        files = discover_tiffs(
            input_abs,
            recursive=bool(self.configuration["application"].get("recursive", True)),
            excluded_roots=[output_abs],
        )
        if not files:
=======
        recursive = bool(
            self.configuration["application"].get("recursive", True)
        )
        file_count = count_tiffs(
            input_abs, recursive=recursive, excluded_roots=[output_abs]
        )
        if file_count == 0:
>>>>>>> d1f95e9 (Update AIR Suite to v2.0.1)
            raise RuntimeError("No TIFF files were found in the input folder.")
        run_id = new_run_id()
        selection_profile = str(
            model.selection_profile
            or self.configuration.get("model_selection", {}).get(
                "selection_profile",
                "general",
            )
        )
        manifest_filename = str(
            self.configuration.get("provenance", {}).get(
                "manifest_filename",
                "run_manifest.json",
            )
        )
        manifest_path = os.path.join(output_abs, manifest_filename)
        manifest_enabled = bool(
            self.configuration.get("provenance", {}).get(
                "create_run_manifest",
                True,
            )
        )
        manifest = build_run_manifest(
            run_id=run_id,
            input_root=input_abs,
            output_root=output_abs,
            model_record=model.to_dict(),
            configuration=self.configuration,
            gpu_ids=list(gpu_ids),
<<<<<<< HEAD
            file_count=len(files),
=======
            file_count=file_count,
>>>>>>> d1f95e9 (Update AIR Suite to v2.0.1)
            selection_profile=selection_profile,
        )
        if manifest_enabled:
            write_json_atomic(manifest_path, manifest)
        requested_tile = int(
            self.configuration["inference"].get("tile_size", 512)
        )
        required_multiple = max(
            int(model.input_multiple),
            int(
                self.configuration["inference"].get(
                    "minimum_tile_multiple",
                    32,
                )
            ),
        )
        tile_size = (
            (max(required_multiple, requested_tile) + required_multiple - 1)
            // required_multiple
            * required_multiple
        )
        batch_per_gpu = determine_batch_per_gpu(
            model.to_dict(),
            gpu_ids,
            tile_size,
            self.configuration,
            self.log,
        ) if gpu_ids else max(
            1,
            int(self.configuration["hardware"].get("cpu_batch_size", 1)),
        )
        csv_path = os.path.join(
            output_abs,
            str(
                self.configuration["output"].get(
                    "csv_filename",
                    "inference_log.csv",
                )
            ),
        )
        manifest["resolved_execution"] = {
            "tile_size": tile_size,
            "overlap": int(
                self.configuration["inference"].get("overlap", 96)
            ),
            "batch_per_gpu_initial": batch_per_gpu,
            "batch_per_gpu_final": batch_per_gpu,
            "retry_count": 0,
            "gpu_ids": list(gpu_ids),
            "model_compatibility": model.compatibility_status,
            "normalization_policy": dict(model.normalization_policy),
        }
        manifest["outputs"] = {
            "csv": csv_path,
            "summary_png": str(
                self.configuration["output"].get(
                    "summary_png_filename",
                    "inference_summary.png",
                )
            ),
            "ranking_png": str(
                self.configuration["output"].get(
                    "ranking_png_filename",
                    "model_ranking.png",
                )
            ),
        }
        if manifest_enabled:
            write_json_atomic(manifest_path, manifest)
<<<<<<< HEAD
        rows: List[Dict[str, Any]] = []
        logged_inputs = set()
        retries = 0
=======
        processed_count = 0
        skipped_count = 0
        retries = 0

        def record_result(row: Dict[str, Any]) -> None:
            nonlocal processed_count, skipped_count
            status = str(row.get("status", ""))
            # A restarted worker re-encounters previously completed files.
            # Do not duplicate those rows in the run log.
            if retries > 0 and status == "skipped_existing":
                return
            row.setdefault("run_id", run_id)
            if status == "processed":
                processed_count += 1
            elif status.startswith("skipped"):
                skipped_count += 1
            self._append_csv(csv_path, row)
>>>>>>> d1f95e9 (Update AIR Suite to v2.0.1)
        maximum_retries = max(
            0,
            int(self.configuration["application"].get("maximum_retries", 3)),
        )
        failure_count = 0
        while True:
            payload = {
                "configuration": self.configuration,
                "model_record": {
                    **model.to_dict(),
                    "run_id": run_id,
                },
<<<<<<< HEAD
                "files": files,
=======
                "file_count": file_count,
                "recursive": recursive,
>>>>>>> d1f95e9 (Update AIR Suite to v2.0.1)
                "input_root": input_abs,
                "output_root": output_abs,
                "gpu_ids": list(gpu_ids),
                "batch_per_gpu": batch_per_gpu,
                "preview_only": False,
            }
<<<<<<< HEAD
            outcome = self._run_worker(payload)
            for row in outcome.get("rows", []):
                row.setdefault("run_id", run_id)
                input_path = str(row.get("input_path", ""))
                if (
                    input_path in logged_inputs
                    and row.get("status") == "skipped_existing"
                ):
                    continue
                if row.get("status") == "processed":
                    logged_inputs.add(input_path)
                rows.append(row)
                self._append_csv(csv_path, row)
=======
            outcome = self._run_worker(payload, on_result=record_result)
>>>>>>> d1f95e9 (Update AIR Suite to v2.0.1)
            reason = str(outcome.get("reason", "error"))
            if reason in {"complete", "stopped"}:
                break
            retry_oom = bool(
                self.configuration["hardware"]["auto_batch"].get(
                    "retry_oom", True
                )
            )
            retry_cuda = bool(
                self.configuration["hardware"]["auto_batch"].get(
                    "retry_cuda_error", True
                )
            )
            allowed = (reason == "oom" and retry_oom) or (
                reason == "cuda_error" and retry_cuda
            )
            if not gpu_ids or not allowed or retries >= maximum_retries:
                failure_count += 1
                if manifest_enabled:
                    update_manifest(
                        manifest_path,
                        manifest,
                        status="failed",
<<<<<<< HEAD
                        processed=sum(
                            row.get("status") == "processed"
                            for row in rows
                        ),
                        skipped=sum(
                            str(row.get("status", "")).startswith(
                                "skipped"
                            )
                            for row in rows
                        ),
=======
                        processed=processed_count,
                        skipped=skipped_count,
>>>>>>> d1f95e9 (Update AIR Suite to v2.0.1)
                        failed=failure_count,
                    )
                raise RuntimeError(
                    outcome.get("error", "Inference worker failed.")
                )
            retries += 1
            new_batch = max(1, batch_per_gpu // 2)
            self.log(
                f"Restarting a fresh CUDA worker after {reason}; "
                f"batch per GPU {batch_per_gpu} -> {new_batch}."
            )
            batch_per_gpu = new_batch
            manifest["resolved_execution"]["batch_per_gpu_final"] = (
                batch_per_gpu
            )
            manifest["resolved_execution"]["retry_count"] = retries
            if manifest_enabled:
                write_json_atomic(manifest_path, manifest)
            time.sleep(0.5)
        manifest["resolved_execution"]["batch_per_gpu_final"] = batch_per_gpu
        manifest["resolved_execution"]["retry_count"] = retries
<<<<<<< HEAD
        processed_count = sum(
            row.get("status") == "processed" for row in rows
        )
        skipped_count = sum(
            str(row.get("status", "")).startswith("skipped")
            for row in rows
        )
=======
>>>>>>> d1f95e9 (Update AIR Suite to v2.0.1)
        if manifest_enabled:
            update_manifest(
                manifest_path,
                manifest,
                status="stopped" if reason == "stopped" else "complete",
                processed=processed_count,
                skipped=skipped_count,
                failed=failure_count,
            )
        summary_png = os.path.join(
            output_abs,
            str(
                self.configuration["output"].get(
                    "summary_png_filename",
                    "inference_summary.png",
                )
            ),
        )
        ranking_png = os.path.join(
            output_abs,
            str(
                self.configuration["output"].get(
                    "ranking_png_filename",
                    "model_ranking.png",
                )
            ),
        )
        if bool(self.configuration["application"].get("create_summary_graphs", True)):
<<<<<<< HEAD
            save_summary_graphs(rows, summary_png)
=======
            save_summary_graphs(csv_path, summary_png)
>>>>>>> d1f95e9 (Update AIR Suite to v2.0.1)
            save_model_ranking_graph(
                [item.to_dict() for item in (all_models or [model])],
                ranking_png,
                model.task,
            )
        processed = processed_count
        skipped = skipped_count
        return InferenceRunResult(
            output_root=output_abs,
            csv_path=csv_path,
            summary_png=summary_png,
            ranking_png=ranking_png,
            run_manifest_path=(manifest_path if manifest_enabled else ""),
            run_id=run_id,
            processed=processed,
            skipped=skipped,
            failed=failure_count,
<<<<<<< HEAD
            rows=rows,
=======
            rows=[],
>>>>>>> d1f95e9 (Update AIR Suite to v2.0.1)
        )
