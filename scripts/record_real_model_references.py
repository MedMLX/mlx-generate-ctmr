"""Record MAISI model boundaries on contrast CT and annotation crops."""

from __future__ import annotations

import importlib
import json
import os
import sys
from collections.abc import Callable, Mapping
from contextlib import AbstractContextManager
from pathlib import Path
from typing import Protocol, cast

import numpy as np
import torch
from medmlx_core.volumes import read_volume
from monai import __version__ as monai_version
from monai.apps.generation.maisi.networks.autoencoderkl_maisi import AutoencoderKlMaisi
from monai.apps.generation.maisi.networks.controlnet_maisi import ControlNetMaisi
from monai.apps.generation.maisi.networks.diffusion_model_unet_maisi import (
    DiffusionModelUNetMaisi,
)
from monai.networks.schedulers.rectified_flow import RFlowScheduler

from mlx_generate_ctmr._arrays import HostArray, IntArray

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "tests/fixtures/darwin-arm64"


class FixtureArchive(Protocol):
    files: list[str]

    def __getitem__(self, key: str) -> HostArray: ...


class FixtureParamsModule(Protocol):
    def load_fixture(self, path: Path) -> AbstractContextManager[FixtureArchive]: ...


class RealMaskModule(Protocol):
    def real_liver_mask(self) -> IntArray: ...


class RFlowProtocol(Protocol):
    timesteps: torch.Tensor

    def set_timesteps(
        self, num_inference_steps: int, device: str, input_img_size_numel: int
    ) -> None: ...
    def step(
        self,
        model_output: torch.Tensor,
        timestep: int | float,
        sample: torch.Tensor,
        next_timestep: float | None,
    ) -> tuple[torch.Tensor, torch.Tensor]: ...


def _step_list(timesteps: torch.Tensor) -> list[float]:
    """Keep the schedule's fractional steps, which the source passes to its networks."""
    return [float(value) for value in timesteps.numpy().reshape(-1)]


def packed(label: HostArray) -> torch.Tensor:
    """Pack MAISI integer labels into eight source-format binary channels."""
    from_numpy = cast("Callable[[HostArray], torch.Tensor]", vars(torch)["from_numpy"])
    ids = from_numpy(label.astype(np.int64))
    bits = 2 ** torch.arange(8, dtype=ids.dtype)
    return ids.unsqueeze(-1).bitwise_and(bits).ne(0).squeeze(1).permute(0, 4, 1, 2, 3).float()


def construct[T: torch.nn.Module](
    cls: Callable[..., T],
    settings: Mapping[str, object],
    arrays: Mapping[str, HostArray],
    prefix: str = "",
) -> T:
    """Restore the saved seeded Torch graph without storing weights."""
    from_numpy = cast("Callable[[HostArray], torch.Tensor]", vars(torch)["from_numpy"])
    model = cls(**settings).eval()
    start = f"weight.{prefix}"
    state = {
        key.removeprefix(start): from_numpy(value)
        for key, value in arrays.items()
        if key.startswith(start)
    }
    model.load_state_dict(state, strict=True)
    return model


def main() -> None:
    """Run the source encoder, conditioning and generation graphs with real inputs."""
    if monai_version != "1.6.0" or not torch.__version__.startswith("2.14."):
        raise ValueError("MONAI 1.6.0 and Torch 2.14 are required")
    raw_ct = os.environ.get("MEDMLX_TEST_CT", "")
    ct_path = Path(raw_ct) if raw_ct else None
    if ct_path is None or not ct_path.is_file():
        raise ValueError("Set MEDMLX_TEST_CT to a local test CT volume")
    sys.path.insert(0, str(ROOT / "tests"))
    sys.path.insert(0, str(ROOT / "src"))
    fixture_params = cast(FixtureParamsModule, importlib.import_module("fixture_parameters"))
    real_mask = cast(RealMaskModule, importlib.import_module("real_mask"))
    from_numpy = cast("Callable[[HostArray], torch.Tensor]", vars(torch)["from_numpy"])
    savez = cast("Callable[..., None]", np.savez_compressed)
    ct = np.asarray(
        read_volume(ct_path, role="ct", dtype=None).data,
        dtype=np.float32,
    )[100:108, 210:218, 55:63]
    labels = real_mask.real_liver_mask()[None, None]
    out = ROOT / "work/real-reference"
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    for name in ("vae", "mask_encode", "controlnet", "from_mask"):
        with fixture_params.load_fixture(FIXTURES / f"{name}.npz") as source:
            arrays: dict[str, HostArray] = {key: source[key] for key in source.files}
        meta = cast(dict[str, object], json.loads(str(arrays["metadata"])))
        settings = cast(dict[str, object], meta["constructor"])
        with torch.inference_mode():
            if name == "vae":
                model = construct(AutoencoderKlMaisi, settings, arrays)
                image = np.clip(ct / np.float32(1000), -1, 1)[None, None]
                mu, sigma = model.encode(from_numpy(image.copy()))
                arrays.update(
                    {"input.image": image, "output.mu": mu.numpy(), "output.sigma": sigma.numpy()}
                )
            elif name == "mask_encode":
                model = construct(AutoencoderKlMaisi, settings, arrays)
                image = packed(labels[:, :, :8, :8, :8])
                mu, sigma = model.encode(image)
                arrays.update(
                    {
                        "input.packed": image.numpy(),
                        "output.mu": mu.numpy(),
                        "output.sigma": sigma.numpy(),
                    }
                )
            elif name == "controlnet":
                model = construct(ControlNetMaisi, settings, arrays)
                image = packed(labels)
                down, mid = cast(
                    tuple[list[torch.Tensor], torch.Tensor],
                    model(
                        from_numpy(arrays["input.x"]),
                        from_numpy(arrays["input.timesteps"]),
                        image,
                        conditioning_scale=0.75,
                        class_labels=from_numpy(arrays["input.class_labels"]).long(),
                    ),
                )
                full_down, full_mid = cast(
                    tuple[list[torch.Tensor], torch.Tensor],
                    model(
                        from_numpy(arrays["input.x"]),
                        from_numpy(arrays["input.timesteps"]),
                        image,
                        conditioning_scale=1.0,
                        class_labels=from_numpy(arrays["input.class_labels"]).long(),
                    ),
                )
                boundary: dict[str, HostArray] = {
                    "x": arrays["input.x"],
                    "timesteps": arrays["input.timesteps"],
                    "class_labels": arrays["input.class_labels"],
                    "controlnet_cond": image.numpy(),
                    "mid": full_mid.numpy(),
                }
                boundary.update(
                    {f"down_{index}": tensor.numpy() for index, tensor in enumerate(full_down)}
                )
                savez(out / "maisi_controlnet.npz", allow_pickle=False, **boundary)
                arrays.update({"input.cond": image.numpy(), "output.mid": mid.numpy()})
                arrays.update(
                    {f"output.down_{index}": tensor.numpy() for index, tensor in enumerate(down)}
                )
            else:
                control = construct(
                    ControlNetMaisi,
                    cast(Mapping[str, object], settings["controlnet"]),
                    arrays,
                    "controlnet.",
                )
                unet = construct(
                    DiffusionModelUNetMaisi,
                    cast(Mapping[str, object], settings["unet"]),
                    arrays,
                    "unet.",
                )
                vae = construct(
                    AutoencoderKlMaisi,
                    cast(Mapping[str, object], settings["vae"]),
                    arrays,
                    "vae.",
                )
                scheduler = cast(
                    RFlowProtocol,
                    RFlowScheduler(
                        num_train_timesteps=1000,
                        use_discrete_timesteps=False,
                        use_timestep_transform=True,
                        spatial_dim=3,
                        base_img_size_numel=32768,
                    ),
                )
                scheduler.set_timesteps(
                    num_inference_steps=2, device="cpu", input_img_size_numel=64
                )
                times = _step_list(scheduler.timesteps)
                latent = from_numpy(arrays["input.x"].copy())
                condition = packed(labels)
                cls = from_numpy(arrays["input.class_labels"]).long()
                spacing = from_numpy(arrays["input.spacing"])
                for index, timestep in enumerate(times):
                    next_t = times[index + 1] if index + 1 < len(times) else 0.0
                    t = torch.tensor([timestep], dtype=torch.float32)
                    down, mid = cast(
                        tuple[list[torch.Tensor], torch.Tensor],
                        control(latent, t, condition, class_labels=cls),
                    )
                    velocity = cast(
                        torch.Tensor,
                        unet(
                            latent,
                            t,
                            class_labels=cls,
                            spacing_tensor=spacing,
                            down_block_additional_residuals=down,
                            mid_block_additional_residual=mid,
                        ),
                    )
                    latent, _ = scheduler.step(velocity, timestep, latent, next_t)
                decoded = vae.decode(latent / 1.25)
                hu = torch.clamp(decoded, 0, 1) * 2000 - 1000
                hu = torch.where(from_numpy(labels) == 0, torch.tensor(-1000.0), hu)
                arrays.update(
                    {
                        "input.label": labels,
                        "output.latent": latent.numpy(),
                        "output.decoded": decoded.numpy(),
                        "output.hu": hu.numpy(),
                    }
                )
        meta["image_source"] = "HCC-TACE-Seg contrast CT and annotations"
        arrays["metadata"] = np.asarray(json.dumps(meta))
        savez(
            out / f"{name}.npz",
            allow_pickle=False,
            **{key: value for key, value in arrays.items() if not key.startswith("weight.")},
        )


if __name__ == "__main__":
    main()
