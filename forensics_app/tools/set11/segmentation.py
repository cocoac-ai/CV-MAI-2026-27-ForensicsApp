"""Set 11.1 - Load a trained U-Net and segment an image.

The models are trained in the Set 11 notebooks (in Colab or locally) and saved in
models/set11/colab/ or models/set11/local/: a .pt file (the weights) and a .json file
(its passport).
1. Choose a model: binary (food / not food, the teacher's notebook) or multi-class (43 classes,
   like the slide), trained in Colab or locally. Only the models whose files exist are listed.
2. Build the U-Net (unet.py) and load the weights.
3. Prepare the image like in training: RGB, 128x208, values 0-1.
4. Run the network: a score for every pixel -> the class of every pixel -> the mask, made as big
   as the image again (NEAREST, so no new class numbers are invented).
5. Show it like the slide: original image, segmentation mask, overlay. For the TrayDataset
   images (XTest / XTrain) the true mask (yTest / yTrain) is shown too, with the Dice score.
"""

from __future__ import annotations

import json
import tkinter as tk
from pathlib import Path
from tkinter import ttk

import numpy as np
from matplotlib.figure import Figure
from PIL import Image

from forensics_app.core import ImageDocument

from ..base import ForensicsTool, ToolResult
from ..common import MODELS_FOLDER
from ..set7.common import figure_image

# Name shown in the dialog -> file name (without .pt / .json)
NETWORKS = {
    "Multi-class (43 classes)": "set11_unet_multiclass",
    "Binary (food / not food)": "set11_unet_binary",
}
# Where the model was trained -> its folder
TRAINED_IN = {
    "Colab": MODELS_FOLDER / "set11" / "colab",
    "local": MODELS_FOLDER / "set11" / "local",
}
NO_MODEL_MESSAGE = "No Set 11 model found in models/set11/colab or models/set11/local."


# Every model that has both files, e.g. "Binary (food / not food) (Colab)" -> .../set11_unet_binary
def available_models() -> dict[str, Path]:
    models = {}
    for network, file in NETWORKS.items():
        for where, folder in TRAINED_IN.items():
            base = folder / file
            if base.with_suffix(".pt").is_file() and base.with_suffix(".json").is_file():
                models[f"{network} ({where})"] = base
    return models


# Build the network of the passport and put the saved weights in it
def load_unet(base: Path):
    import torch

    from .unet import UNet

    passport = json.loads(base.with_suffix(".json").read_text())
    model = UNet(out_ch=passport["out_channels"], base=passport["base_channels"])
    model.load_state_dict(torch.load(base.with_suffix(".pt"), map_location="cpu"))
    return model.eval(), passport  # eval(): BatchNorm uses the values learned in training


# Set11.1: Core function.
# Returns the class number of every pixel, with the size of the image.
def segment(model, passport: dict, image: Image.Image) -> np.ndarray:
    import torch

    height, width = passport["preprocessing"]["input_size"]
    small = image.convert("RGB").resize((width, height), Image.BILINEAR)
    x = torch.from_numpy(np.asarray(small, dtype=np.float32) / 255)  # (H, W, 3) in [0, 1]
    x = x.permute(2, 0, 1)[None]  # -> (1, 3, H, W): channels first and a batch of one

    with torch.no_grad():  # only inference, no training
        scores = model(x)[0]  # (out_channels, H, W)
    if passport["out_channels"] == 1:
        # Binary: sigmoid -> probability of food; above the threshold = food (1)
        mask = torch.sigmoid(scores[0]) > passport["threshold"]
    else:
        # Multi-class: the class with the highest score
        mask = scores.argmax(dim=0)
    mask = mask.numpy().astype(np.uint8)
    # Back to the size of the image. NEAREST: bilinear would mix two class numbers.
    return np.asarray(Image.fromarray(mask).resize(image.size, Image.NEAREST))


# The true mask of a TrayDataset image: XTest/1005a.jpg -> yTest/1005a.png (None if there is none)
def find_true_mask(path: Path | None, passport: dict) -> np.ndarray | None:
    if path is None or not path.parent.name.startswith("X"):
        return None
    mask_path = path.parent.parent / ("y" + path.parent.name[1:]) / (path.stem + ".png")
    if not mask_path.is_file():
        return None
    mask = np.asarray(Image.open(mask_path))
    if mask.ndim == 3:  # saved as RGB with 3 equal channels
        mask = mask[..., 0]
    if passport["out_channels"] == 1:
        mask = mask >= passport["food_from_class"]  # food classes -> 1, the rest -> 0
    return mask.astype(np.uint8)


# Dice = 2 |P and G| / (|P| + |G|) for each class in the true mask, then the mean.
# Binary: only the food class (like the notebook).
def dice_score(pred: np.ndarray, true: np.ndarray, binary: bool) -> float:
    classes = [1] if binary else np.unique(true)
    dices = []
    for c in classes:
        p, g = pred == c, true == c
        dices.append(2 * (p & g).sum() / max(p.sum() + g.sum(), 1))
    return float(np.mean(dices))


class SegmentationTool(ForensicsTool):
    tool_id = "unet_segmentation"
    title = "Segment image (U-Net)"
    category = "Set 11 · Segmentation"
    description = (
        "Load a U-Net trained in the Set 11 notebook (binary food / not food, or 43 classes) "
        "and segment the current image. Try images/set11-images/TrayDataset/XTest."
    )
    requires_image = True

    def run(self, parent: tk.Misc, document: ImageDocument) -> ToolResult | None:
        assert document.current is not None  # guarded by the main window

        # Step 1: choose the model
        models = available_models()
        if not models:
            return ToolResult(message=NO_MODEL_MESSAGE)
        name = self._ask_model(parent, list(models))
        if name is None:
            return None  # the user pressed Cancel

        # Steps 2 to 4: load the model and segment the image
        base = models[name]
        model, passport = load_unet(base)
        pred = segment(model, passport, document.current)
        class_names = passport["class_names"]
        binary = passport["out_channels"] == 1

        # Step 5: show the result
        true = find_true_mask(document.path, passport)
        figure = self._draw(document.current, pred, true, len(class_names) - 1)

        details = {
            "Operation": "U-Net segmentation",
            "Image": document.path.name if document.path else "working image",
            "Model": name,
            "Model file": f"{base.parent.name}/{base.name}.pt",
        }
        message = f"{name}: segmented."
        if true is not None:
            dice = dice_score(pred, true, binary)
            details["Dice (this image)"] = f"{dice:.3f}" + ("" if binary else " (mean of classes)")
            message = f"{name}: Dice {dice:.3f}."
        # What was found, biggest first, as % of the image
        numbers, counts = np.unique(pred, return_counts=True)
        for i in np.argsort(-counts):
            details[f"Found: {class_names[numbers[i]]}"] = f"{counts[i] / pred.size:.1%}"
        if true is not None and not binary:
            missed = sorted(set(np.unique(true)) - set(numbers))
            details["Missed classes"] = ", ".join(class_names[c] for c in missed) or "none"
        details.update(
            {
                "Task": passport["task"],
                "Architecture": passport["architecture"],
                "Input size": "x".join(map(str, passport["preprocessing"]["input_size"])),
                "Loss": passport["loss"],
                "Epochs": f"{passport['epochs']} (best: {passport['best_epoch']})",
                "Train / val / test images": (
                    f"{passport['train_images']} / {passport['validation_images']} / "
                    f"{passport['test_images']}"
                ),
            }
        )
        if binary:
            details["Validation Dice"] = f"{passport['validation_dice']:.3f}"
            details["Test Dice"] = f"{passport['test_dice']:.3f}"
        else:
            details["Validation mean Dice"] = f"{passport['validation_mean_dice']:.3f}"
            details["Test mean Dice"] = f"{passport['test_mean_dice']:.3f}"

        return ToolResult(message=message, details=details, preview=figure_image(figure))

    # Like the slide: original image, (true mask), segmentation mask, overlay, in a 2x2 grid.
    # The color is the class number (viridis: 0 = dark purple ... last class = yellow).
    def _draw(
        self, image: Image.Image, pred: np.ndarray, true: np.ndarray | None, top: int
    ) -> Figure:
        panels = [("Original Image", None)]
        if true is not None:
            panels.append(("Ground truth", true))
        panels += [("Segmentation Mask", pred), ("Overlayed Mask", pred)]

        # 2 columns (2x2 grid), so each picture is bigger than in one long row
        rows = (len(panels) + 1) // 2
        figure = Figure(figsize=(9, 3.4 * rows), dpi=100, layout="tight")
        for i, (title, mask) in enumerate(panels, start=1):
            axes = figure.add_subplot(rows, 2, i)
            if mask is None or title == "Overlayed Mask":
                axes.imshow(image.convert("RGB"))
            if mask is not None:
                alpha = 0.5 if title == "Overlayed Mask" else 1.0
                axes.imshow(
                    mask, cmap="viridis", vmin=0, vmax=top, alpha=alpha, interpolation="nearest"
                )
            axes.set_title(title)
        return figure

    def _ask_model(self, parent: tk.Misc, names: list[str]) -> str | None:
        """Small dialog asking which model to use."""
        window = tk.Toplevel(parent)
        window.title(self.title)
        window.transient(parent)
        window.resizable(False, False)

        frame = ttk.Frame(window, padding=12)
        frame.pack(fill="both", expand=True)

        ttk.Label(frame, text="Model:").grid(row=0, column=0, sticky="w")
        choice = ttk.Combobox(frame, values=names, state="readonly", width=36)
        choice.grid(row=0, column=1, padx=6)
        choice.set(names[0])

        result = None

        def apply() -> None:
            nonlocal result
            result = choice.get()
            window.destroy()

        buttons = ttk.Frame(frame)
        buttons.grid(row=1, column=0, columnspan=2, pady=(12, 0))
        ttk.Button(buttons, text="Segment", command=apply).pack(side="left", padx=4)
        ttk.Button(buttons, text="Cancel", command=window.destroy).pack(side="left", padx=4)

        window.bind("<Return>", lambda _event: apply())
        window.bind("<Escape>", lambda _event: window.destroy())
        window.grab_set()
        window.wait_window()
        return result
