import sys
import time
from pathlib import Path
from typing import Callable, Dict, Optional

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# Ensure repo root is importable when running directly
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from detectors.cascade_router import CascadingRouter
from restorers.tiling import process_tiled

CKPT_DIR = Path(__file__).resolve().parent / "checkpoints"
DEFAULT_ZERO_DCE_PP_CKPT = CKPT_DIR / "zero_dce_pp_Epoch99.pth"
DEFAULT_NAFNET_SIDD_CKPT = CKPT_DIR / "NAFNet-SIDD-width32.pth"
DEFAULT_NAFNET_GOPRO_CKPT = CKPT_DIR / "NAFNet-GoPro-width32.pth"
DEFAULT_RESTORMER_DEFOCUS_CKPT = CKPT_DIR / "single_image_defocus_deblurring.pth"


# --- Color Post-Processing ---

def boost_color_vibrance(
    img_bgr: np.ndarray,
    sat_scale: float = 1.30,
    contrast_alpha: float = 1.06,
    contrast_beta: int = -5,
) -> np.ndarray:
    """
    Restores color richness after low-light brightening without blowing out
    already-vivid pixels (smart vibrance: lifts duller colors more).
    """
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV).astype(np.float32)
    h, s, v = cv2.split(hsv)

    s_norm = s / 255.0
    s_boosted = s * (1.0 + (sat_scale - 1.0) * (1.0 - s_norm))
    s = np.clip(s_boosted, 0, 255)

    out_bgr = cv2.cvtColor(cv2.merge((h, s, v)).astype(np.uint8), cv2.COLOR_HSV2BGR)

    if contrast_alpha != 1.0 or contrast_beta != 0:
        out_bgr = np.rint(
            np.clip(out_bgr.astype(np.float32) * contrast_alpha + contrast_beta, 0, 255)
        ).astype(np.uint8)

    return out_bgr


# --- Zero-DCE++ Architecture (Dark Enhancement) ---

class CSDN_Tem(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.depth_conv = nn.Conv2d(
            in_channels=in_ch, out_channels=in_ch, kernel_size=3, stride=1, padding=1, groups=in_ch
        )
        self.point_conv = nn.Conv2d(
            in_channels=in_ch, out_channels=out_ch, kernel_size=1, stride=1, padding=0, groups=1
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.point_conv(self.depth_conv(x))


class enhance_net_nopool(nn.Module):
    def __init__(self, scale_factor: int = 1):
        super().__init__()
        self.relu = nn.ReLU(inplace=True)
        self.scale_factor = scale_factor
        self.upsample = nn.UpsamplingBilinear2d(scale_factor=self.scale_factor)
        number_f = 32

        self.e_conv1 = CSDN_Tem(3, number_f)
        self.e_conv2 = CSDN_Tem(number_f, number_f)
        self.e_conv3 = CSDN_Tem(number_f, number_f)
        self.e_conv4 = CSDN_Tem(number_f, number_f)
        self.e_conv5 = CSDN_Tem(number_f * 2, number_f)
        self.e_conv6 = CSDN_Tem(number_f * 2, number_f)
        self.e_conv7 = CSDN_Tem(number_f * 2, 3)

    def enhance(self, x: torch.Tensor, x_r: torch.Tensor) -> torch.Tensor:
        for _ in range(8):
            x = x + x_r * (torch.pow(x, 2) - x)
        return x

    def forward(self, x: torch.Tensor):
        if self.scale_factor == 1:
            x_down = x
        else:
            x_down = F.interpolate(
                x, scale_factor=1 / self.scale_factor, mode="bilinear", align_corners=False
            )

        x1 = self.relu(self.e_conv1(x_down))
        x2 = self.relu(self.e_conv2(x1))
        x3 = self.relu(self.e_conv3(x2))
        x4 = self.relu(self.e_conv4(x3))
        x5 = self.relu(self.e_conv5(torch.cat([x3, x4], 1)))
        x6 = self.relu(self.e_conv6(torch.cat([x2, x5], 1)))
        x_r = torch.tanh(self.e_conv7(torch.cat([x1, x6], 1)))

        if self.scale_factor == 1:
            enhance_image = self.enhance(x, x_r)
        else:
            x_r = self.upsample(x_r)
            if x_r.shape[-2:] != x.shape[-2:]:
                x_r = F.interpolate(x_r, size=x.shape[-2:], mode="bilinear", align_corners=False)
            enhance_image = self.enhance(x, x_r)
        return enhance_image, x_r


class ZeroDCEPPHandler:
    """Wrapper around pretrained Zero-DCE++ with vibrance recovery for BGR uint8 images."""

    def __init__(
        self,
        ckpt_path: Path = DEFAULT_ZERO_DCE_PP_CKPT,
        scale_factor: int = 12,
        sat_scale: float = 1.30,
        contrast_alpha: float = 1.06,
        device: Optional[str] = None,
    ):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.sat_scale = sat_scale
        self.contrast_alpha = contrast_alpha

        self.model = enhance_net_nopool(scale_factor=scale_factor).to(self.device)
        state = torch.load(str(ckpt_path), map_location=self.device, weights_only=False)
        self.model.load_state_dict(state)
        self.model.eval()

    def __call__(self, img_bgr: np.ndarray) -> np.ndarray:
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        tensor = torch.from_numpy(img_rgb).permute(2, 0, 1).unsqueeze(0).to(self.device)

        with torch.no_grad():
            enhanced, _ = self.model(tensor)

        out_rgb = enhanced.squeeze(0).permute(1, 2, 0).clamp(0, 1).cpu().numpy()
        out_bgr = cv2.cvtColor((out_rgb * 255.0).astype(np.uint8), cv2.COLOR_RGB2BGR)
        return boost_color_vibrance(
            out_bgr, sat_scale=self.sat_scale, contrast_alpha=self.contrast_alpha
        )


# --- NAFNet Architecture (Pure PyTorch for SIDD Denoising & GoPro Deblurring) ---

class LayerNorm2d(nn.Module):
    def __init__(self, channels: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(channels))
        self.bias = nn.Parameter(torch.zeros(channels))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mu = x.mean(1, keepdim=True)
        var = (x - mu).pow(2).mean(1, keepdim=True)
        y = (x - mu) / torch.sqrt(var + self.eps)
        return y * self.weight.view(1, -1, 1, 1) + self.bias.view(1, -1, 1, 1)


class SimpleGate(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1, x2 = x.chunk(2, dim=1)
        return x1 * x2


class NAFBlock(nn.Module):
    def __init__(self, c: int, dw_expand: int = 2, ffn_expand: int = 2, drop_out_rate: float = 0.0):
        super().__init__()
        dw_channel = c * dw_expand
        self.conv1 = nn.Conv2d(c, dw_channel, kernel_size=1, padding=0, stride=1, groups=1, bias=True)
        self.conv2 = nn.Conv2d(dw_channel, dw_channel, kernel_size=3, padding=1, stride=1, groups=dw_channel, bias=True)
        self.conv3 = nn.Conv2d(dw_channel // 2, c, kernel_size=1, padding=0, stride=1, groups=1, bias=True)

        self.sca = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(dw_channel // 2, dw_channel // 2, kernel_size=1, padding=0, stride=1, groups=1, bias=True),
        )
        self.sg = SimpleGate()

        ffn_channel = ffn_expand * c
        self.conv4 = nn.Conv2d(c, ffn_channel, kernel_size=1, padding=0, stride=1, groups=1, bias=True)
        self.conv5 = nn.Conv2d(ffn_channel // 2, c, kernel_size=1, padding=0, stride=1, groups=1, bias=True)

        self.norm1 = LayerNorm2d(c)
        self.norm2 = LayerNorm2d(c)
        self.dropout1 = nn.Dropout(drop_out_rate) if drop_out_rate > 0.0 else nn.Identity()
        self.dropout2 = nn.Dropout(drop_out_rate) if drop_out_rate > 0.0 else nn.Identity()

        self.beta = nn.Parameter(torch.zeros((1, c, 1, 1)), requires_grad=True)
        self.gamma = nn.Parameter(torch.zeros((1, c, 1, 1)), requires_grad=True)

    def forward(self, inp: torch.Tensor) -> torch.Tensor:
        x = self.norm1(inp)
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.sg(x)
        x = x * self.sca(x)
        x = self.conv3(x)
        x = self.dropout1(x)
        y = inp + x * self.beta

        x = self.conv4(self.norm2(y))
        x = self.sg(x)
        x = self.conv5(x)
        x = self.dropout2(x)
        return y + x * self.gamma


class NAFNet(nn.Module):
    def __init__(
        self,
        img_channel: int = 3,
        width: int = 32,
        middle_blk_num: int = 12,
        enc_blk_nums=(2, 2, 4, 8),
        dec_blk_nums=(2, 2, 2, 2),
    ):
        super().__init__()
        self.intro = nn.Conv2d(img_channel, width, kernel_size=3, padding=1, stride=1, groups=1, bias=True)
        self.ending = nn.Conv2d(width, img_channel, kernel_size=3, padding=1, stride=1, groups=1, bias=True)

        self.encoders = nn.ModuleList()
        self.decoders = nn.ModuleList()
        self.middle_blks = nn.ModuleList()
        self.ups = nn.ModuleList()
        self.downs = nn.ModuleList()

        chan = width
        for num in enc_blk_nums:
            self.encoders.append(nn.Sequential(*[NAFBlock(chan) for _ in range(num)]))
            self.downs.append(nn.Conv2d(chan, 2 * chan, 2, 2))
            chan = chan * 2

        self.middle_blks = nn.Sequential(*[NAFBlock(chan) for _ in range(middle_blk_num)])

        for num in dec_blk_nums:
            self.ups.append(nn.Sequential(nn.Conv2d(chan, chan * 2, 1, bias=False), nn.PixelShuffle(2)))
            chan = chan // 2
            self.decoders.append(nn.Sequential(*[NAFBlock(chan) for _ in range(num)]))

        self.padder_size = 2 ** len(self.encoders)

    def forward(self, inp: torch.Tensor) -> torch.Tensor:
        _, _, h, w = inp.shape
        pad_h = (self.padder_size - h % self.padder_size) % self.padder_size
        pad_w = (self.padder_size - w % self.padder_size) % self.padder_size
        inp_pad = F.pad(inp, (0, pad_w, 0, pad_h), mode="reflect")

        x = self.intro(inp_pad)
        encs = []
        for encoder, down in zip(self.encoders, self.downs):
            x = encoder(x)
            encs.append(x)
            x = down(x)

        x = self.middle_blks(x)

        for decoder, up, enc_skip in zip(self.decoders, self.ups, encs[::-1]):
            x = up(x)
            x = x + enc_skip
            x = decoder(x)

        x = self.ending(x) + inp_pad
        return x[:, :, :h, :w]


class NAFNetHandler:
    """Reusable wrapper around pretrained NAFNet checkpoints (SIDD, GoPro, etc.)."""

    def __init__(
        self,
        ckpt_path: Path,
        width: int = 32,
        middle_blk_num: int = 12,
        enc_blk_nums=(2, 2, 4, 8),
        dec_blk_nums=(2, 2, 2, 2),
        device: Optional[str] = None,
    ):
        ckpt_path = Path(ckpt_path)
        size_mb = ckpt_path.stat().st_size / (1024 * 1024)
        if size_mb < 10.0:
            raise ValueError(
                f"{ckpt_path.name} is only {size_mb:.2f} MB — looks like a broken download/HTML page, "
                "not a valid NAFNet checkpoint."
            )

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = NAFNet(
            img_channel=3,
            width=width,
            middle_blk_num=middle_blk_num,
            enc_blk_nums=enc_blk_nums,
            dec_blk_nums=dec_blk_nums,
        ).to(self.device)

        state = torch.load(str(ckpt_path), map_location=self.device, weights_only=False)
        if isinstance(state, dict) and "params" in state:
            state = state["params"]
        self.model.load_state_dict(state)
        self.model.eval()

    def __call__(self, img_bgr: np.ndarray) -> np.ndarray:
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        tensor = torch.from_numpy(img_rgb).permute(2, 0, 1).unsqueeze(0).to(self.device)

        with torch.no_grad():
            restored = self.model(tensor)

        out_rgb = restored.squeeze(0).permute(1, 2, 0).clamp(0, 1).cpu().numpy()
        return cv2.cvtColor((out_rgb * 255.0).astype(np.uint8), cv2.COLOR_RGB2BGR)


def make_nafnet_sidd_handler(ckpt_path: Path = DEFAULT_NAFNET_SIDD_CKPT) -> NAFNetHandler:
    return NAFNetHandler(
        ckpt_path=ckpt_path,
        width=32,
        middle_blk_num=12,
        enc_blk_nums=[2, 2, 4, 8],
        dec_blk_nums=[2, 2, 2, 2],
    )


def make_nafnet_gopro_handler(ckpt_path: Path = DEFAULT_NAFNET_GOPRO_CKPT) -> NAFNetHandler:
    return NAFNetHandler(
        ckpt_path=ckpt_path,
        width=32,
        middle_blk_num=1,
        enc_blk_nums=[1, 1, 1, 28],
        dec_blk_nums=[1, 1, 1, 1],
    )


# --- Restormer Defocus Deblurring Handler (DPDD) ---

class RestormerDefocusHandler:
    """Wrapper around pretrained Restormer (Single-Image Defocus Deblurring, DPDD)."""

    def __init__(
        self,
        ckpt_path: Path = DEFAULT_RESTORMER_DEFOCUS_CKPT,
        device: Optional[str] = None,
    ):
        ckpt_path = Path(ckpt_path)
        size_mb = ckpt_path.stat().st_size / (1024 * 1024)
        if size_mb < 10.0:
            raise ValueError(
                f"{ckpt_path.name} is only {size_mb:.2f} MB — looks like a broken download."
            )

        from restorers.restormer_arch import Restormer

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = Restormer(
            inp_channels=3,
            out_channels=3,
            dim=48,
            num_blocks=[4, 6, 6, 8],
            num_refinement_blocks=4,
            heads=[1, 2, 4, 8],
            ffn_expansion_factor=2.66,
            bias=False,
            LayerNorm_type="WithBias",
            dual_pixel_task=False,
        ).to(self.device)

        state = torch.load(str(ckpt_path), map_location=self.device, weights_only=False)
        if isinstance(state, dict) and "params" in state:
            state = state["params"]
        self.model.load_state_dict(state, strict=True)
        self.model.eval()
        self.factor = 8  # Restormer requires H, W divisible by 8

    def __call__(self, img_bgr: np.ndarray) -> np.ndarray:
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        tensor = torch.from_numpy(img_rgb).permute(2, 0, 1).unsqueeze(0).to(self.device)

        _, _, h, w = tensor.shape
        pad_h = (self.factor - h % self.factor) % self.factor
        pad_w = (self.factor - w % self.factor) % self.factor
        if pad_h or pad_w:
            tensor = F.pad(tensor, (0, pad_w, 0, pad_h), mode="reflect")

        with torch.no_grad():
            restored = self.model(tensor)

        restored = restored[:, :, :h, :w]
        out_rgb = restored.squeeze(0).permute(1, 2, 0).clamp(0, 1).cpu().numpy()
        return cv2.cvtColor((out_rgb * 255.0).astype(np.uint8), cv2.COLOR_RGB2BGR)


# --- Fast Classical Baselines ---

def restore_clean(img_bgr: np.ndarray) -> np.ndarray:
    """Pass-through: do not degrade already-clean images."""
    return img_bgr.copy()


def restore_dark_baseline(img_bgr: np.ndarray) -> np.ndarray:
    """Fallback: adaptive gamma + CLAHE on luminance channel + vibrance recovery."""
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)

    mean_l = float(l_ch.mean())
    gamma = float(np.clip(np.log(0.45) / np.log(max(mean_l / 255.0, 1e-3)), 0.35, 0.85))
    lut = np.array([((i / 255.0) ** gamma) * 255.0 for i in range(256)], dtype=np.uint8)
    l_gamma = cv2.LUT(l_ch, lut)

    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l_out = clahe.apply(l_gamma)

    merged = cv2.merge((l_out, a_ch, b_ch))
    bright = cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)
    return boost_color_vibrance(bright, sat_scale=1.30, contrast_alpha=1.06)


def restore_noisy_baseline(img_bgr: np.ndarray) -> np.ndarray:
    """Fallback: edge-preserving Non-Local Means denoising."""
    return cv2.fastNlMeansDenoisingColored(
        img_bgr, None, h=7, hColor=7, templateWindowSize=7, searchWindowSize=21
    )


def restore_blurry_baseline(img_bgr: np.ndarray) -> np.ndarray:
    """Fallback: unsharp masking baseline for mild deblurring."""
    blurred = cv2.GaussianBlur(img_bgr, (0, 0), sigmaX=1.8)
    sharpened = cv2.addWeighted(img_bgr, 1.6, blurred, -0.6, 0)
    return np.clip(sharpened, 0, 255).astype(np.uint8)


class RestoreLabPipeline:
    """
    End-to-end RestoreLab pipeline:
    1. Detect dominant degradation using CascadingRouter.
    2. Route to the matching restoration handler:
       - Clean  -> pass-through
       - Dark   -> Zero-DCE++ + vibrance boost
       - Noisy  -> NAFNet-SIDD-width32
       - Blurry -> Restormer Defocus (DPDD) -> fallback NAFNet-GoPro -> fallback OpenCV
    3. Apply tiled inference for high-resolution images.
    """

    def __init__(
        self,
        router: Optional[CascadingRouter] = None,
        handlers: Optional[Dict[str, Callable[[np.ndarray], np.ndarray]]] = None,
        tile_size: int = 512,
        overlap: int = 64,
        zero_dce_pp_ckpt: Path = DEFAULT_ZERO_DCE_PP_CKPT,
        nafnet_sidd_ckpt: Path = DEFAULT_NAFNET_SIDD_CKPT,
        nafnet_gopro_ckpt: Path = DEFAULT_NAFNET_GOPRO_CKPT,
        restormer_defocus_ckpt: Path = DEFAULT_RESTORMER_DEFOCUS_CKPT,
    ):
        self.router = router or CascadingRouter()
        self.tile_size = tile_size
        self.overlap = overlap

        if handlers is not None:
            self.handlers = handlers
        else:
            # Dark handler
            if Path(zero_dce_pp_ckpt).exists():
                print(f"[RestoreLab] Loaded Zero-DCE++ for Dark from {zero_dce_pp_ckpt.name}")
                dark_handler = ZeroDCEPPHandler(ckpt_path=zero_dce_pp_ckpt)
            else:
                print("[RestoreLab] Zero-DCE++ checkpoint not found; using OpenCV Dark baseline.")
                dark_handler = restore_dark_baseline

            # Noisy handler
            if Path(nafnet_sidd_ckpt).exists():
                print(f"[RestoreLab] Loaded NAFNet-SIDD for Noisy from {nafnet_sidd_ckpt.name}")
                noisy_handler = make_nafnet_sidd_handler(ckpt_path=nafnet_sidd_ckpt)
            else:
                print("[RestoreLab] NAFNet-SIDD checkpoint not found; using OpenCV Noisy baseline.")
                noisy_handler = restore_noisy_baseline

            # Blurry handler: prefer Restormer Defocus (DPDD), then NAFNet-GoPro, then OpenCV
            if Path(restormer_defocus_ckpt).exists():
                print(f"[RestoreLab] Loaded Restormer Defocus for Blurry from {restormer_defocus_ckpt.name}")
                blurry_handler = RestormerDefocusHandler(ckpt_path=restormer_defocus_ckpt)
            elif Path(nafnet_gopro_ckpt).exists():
                print(f"[RestoreLab] Loaded NAFNet-GoPro for Blurry from {nafnet_gopro_ckpt.name}")
                blurry_handler = make_nafnet_gopro_handler(ckpt_path=nafnet_gopro_ckpt)
            else:
                print("[RestoreLab] No Blurry checkpoint found; using OpenCV Blurry baseline.")
                blurry_handler = restore_blurry_baseline

            self.handlers = {
                "Clean": restore_clean,
                "Dark": dark_handler,
                "Noisy": noisy_handler,
                "Blurry": blurry_handler,
            }

    def run(self, img_input, use_tiling: bool = True) -> Dict:
        if isinstance(img_input, (str, Path)):
            img_bgr = cv2.imread(str(img_input))
            if img_bgr is None:
                raise FileNotFoundError(f"Could not read image: {img_input}")
        else:
            img_bgr = img_input

        # 1. Detect & Route
        t0 = time.perf_counter()
        det = self.router.predict(img_bgr)
        t_detect_ms = (time.perf_counter() - t0) * 1000.0

        label = det["final_label"]
        handler = self.handlers.get(label, restore_clean)

        # 2. Restore
        t1 = time.perf_counter()
        if label in ("Clean", "Dark") or not use_tiling:
            restored = handler(img_bgr)
        else:
            restored = process_tiled(
                img_bgr, handler, tile_size=self.tile_size, overlap=self.overlap
            )
        t_restore_ms = (time.perf_counter() - t1) * 1000.0

        return {
            "image": restored,
            "label": label,
            "confidence": det["confidence"],
            "route": det["route"],
            "routed_to_dino": det["routed_to_dino"],
            "detect_ms": t_detect_ms,
            "restore_ms": t_restore_ms,
            "total_ms": t_detect_ms + t_restore_ms,
        }


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python restorers/runners.py <image_path> [output_path]")
        sys.exit(0)

    in_path = Path(sys.argv[1])
    out_path = Path(sys.argv[2]) if len(sys.argv) >= 3 else in_path.with_stem(in_path.stem + "_restored")

    pipe = RestoreLabPipeline()
    res = pipe.run(in_path)
    cv2.imwrite(str(out_path), res["image"])

    print(f"Input      : {in_path.name}")
    print(f"Detected   : {res['label']} (conf={res['confidence']:.3f}, route={res['route']})")
    print(f"Latency    : detect={res['detect_ms']:.1f}ms | restore={res['restore_ms']:.1f}ms | total={res['total_ms']:.1f}ms")
    print(f"Saved to   : {out_path}")