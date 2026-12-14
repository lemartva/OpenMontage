"""Local FLUX.2 Klein 4B (4-bit) image generation and editing via mflux (Apple Silicon)."""

from __future__ import annotations

import subprocess
import time
from pathlib import Path
from typing import Any

from tools import local_mlx
from tools.base_tool import (
    BaseTool, Determinism, ExecutionMode, ResourceProfile, RetryPolicy,
    ToolResult, ToolRuntime, ToolStability, ToolStatus, ToolTier,
)


class LocalFluxImage(BaseTool):
    name = "local_flux_image"
    version = "0.1.0"
    tier = ToolTier.GENERATE
    capability = "image_generation"
    provider = "local_flux"
    stability = ToolStability.EXPERIMENTAL
    execution_mode = ExecutionMode.SYNC
    determinism = Determinism.SEEDED
    runtime = ToolRuntime.LOCAL_GPU

    install_instructions = (
        "Install mflux (`uv tool install mflux`). Optionally set MLX_FLUX_MODEL to a local "
        "flux2-klein-4b-mflux-q4 folder in .env; otherwise it downloads from Hugging Face."
    )
    fallback_tools = ["local_diffusion", "flux_image"]
    agent_skills = ["flux-best-practices"]

    capabilities = ["generate_image", "text_to_image", "image_edit"]
    supports = {"seed": True, "offline": True, "custom_size": True, "reference_image": True, "negative_prompt": False}
    best_for = ["free offline stills on Apple Silicon", "image edits from a reference image"]
    not_good_for = ["non-Apple hardware", "readable long text in images"]

    input_schema = {
        "type": "object",
        "required": ["prompt"],
        "properties": {
            "prompt": {"type": "string"},
            "width": {"type": "integer", "default": 1024},
            "height": {"type": "integer", "default": 1024},
            "steps": {"type": "integer", "default": 4},
            "seed": {"type": "integer"},
            "reference_image_path": {"type": "string", "description": "Edit this image per the prompt"},
            "image_path": {"type": "string", "description": "Alias of reference_image_path, so image_selector can route edits here"},
            "image_paths": {"type": "array", "items": {"type": "string"}, "description": "Several reference images for one edit, e.g. narrator plus stall"},
            "output_path": {"type": "string"},
        },
    }
    resource_profile = ResourceProfile(cpu_cores=2, ram_mb=12000, vram_mb=0, disk_mb=5000, network_required=False)
    retry_policy = RetryPolicy(max_retries=0)
    idempotency_key_fields = ["prompt", "width", "height", "seed", "reference_image_path"]
    side_effects = ["writes image file to output_path"]
    user_visible_verification = ["Inspect the image for artifacts and prompt match"]

    def get_status(self) -> ToolStatus:
        return ToolStatus.AVAILABLE if local_mlx.flux_bin() else ToolStatus.UNAVAILABLE

    def estimate_cost(self, inputs: dict[str, Any]) -> float:
        return 0.0

    def estimate_runtime(self, inputs: dict[str, Any]) -> float:
        return 60.0

    def execute(self, inputs: dict[str, Any]) -> ToolResult:
        if self.get_status() != ToolStatus.AVAILABLE:
            return ToolResult(success=False, error="mflux not found. " + self.install_instructions)
        refs: list[str] = []
        for key in ("reference_image_path", "image_path"):
            if inputs.get(key) and inputs[key] not in refs:
                refs.append(inputs[key])
        for p in inputs.get("image_paths") or []:
            if p and p not in refs:
                refs.append(p)
        ref = refs or None
        binary = local_mlx.flux_edit_bin() if ref else local_mlx.flux_bin()
        if not binary:
            return ToolResult(success=False, error="mflux-generate-flux2-edit not found (set MLX_FLUX_EDIT_BIN).")
        out = Path(inputs.get("output_path", "generated_image.png"))
        out.parent.mkdir(parents=True, exist_ok=True)
        cmd = [
            binary, "--model", local_mlx.flux_model(), "--base-model", "flux2-klein-4b",
            "--prompt", inputs["prompt"], "--width", str(inputs.get("width", 1024)),
            "--height", str(inputs.get("height", 1024)), "--steps", str(inputs.get("steps", 4)),
            "--output", str(out),
        ]
        if inputs.get("seed") is not None:
            cmd += ["--seed", str(inputs["seed"])]
        if ref:
            cmd += ["--image-paths", *[str(p) for p in ref]]
        start = time.time()
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=1800)
        except Exception as exc:
            return ToolResult(success=False, error=f"Local Flux failed: {exc}")
        if proc.returncode != 0 or not out.exists():
            return ToolResult(success=False, error=f"mflux exit {proc.returncode}: {proc.stderr[-800:]}")
        return ToolResult(
            success=True,
            data={"provider": self.provider, "model": "flux2-klein-4b-q4", "output": str(out)},
            artifacts=[str(out)], cost_usd=0.0, duration_seconds=round(time.time() - start, 2),
            seed=inputs.get("seed"), model="flux2-klein-4b-q4",
        )
