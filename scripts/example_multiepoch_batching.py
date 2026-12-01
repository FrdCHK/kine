"""Fit the bundled M87 epochs with optional epoch and measurement batching.

Run from the repo root in the Kine environment:
    python scripts/example_multiepoch_batching.py -yml parameters/params_multiepoch_batching.yml
    python scripts/example_multiepoch_batching.py --check

Without -yml the example uses the bundled parameters/params_multiepoch_batching.yml.
In that file, data_prod selects which measurements to fit. batch_size controls
how many rows to draw per epoch and data product. epoch_batch_size controls
how many frames to evaluate at once. Each optimizer step draws rows, evaluates
every epoch in chunks at the same parameters, then applies their gradients once.

Pre-training first fits a blurred disk to each epoch's light-curve flux, using
the original multi-epoch example's image target and initialization loss.
The check compares joint and chunked execution with identical rows and
parameters. The fit reports sampled training loss and evaluates all valid
measurements at the end, then saves one Stokes I PNG per epoch to output_dir.
"""

import argparse
from math import isqrt
from numbers import Integral
from pathlib import Path
from typing import NamedTuple

import ehtim as eh
import jax
import jax.numpy as jnp
import numpy as np
import optax
import yaml
from tqdm import tqdm

from kine import utils as ut
from kine.field import Video
from kine.model import NeuralField
from kine.obsdata import Obsdata
from kine.trainer import Trainer


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_YAML = REPO_ROOT / "parameters" / "params_multiepoch_batching.yml"
DEFAULT_OUTPUT_DIR = "output/multiepoch_batching"

# For each product, give the number of baselines per row and the Kine loss
# that compares the predicted product to its observed value.
PRODUCT_LOSSES = {
    "visI": (1, Trainer._loss_vis_3d_nfft),
    "cphaseI": (3, Trainer._loss_cphase_3d_nfft),
    "logcampI": (4, Trainer._loss_logcamp_3d_nfft),
}


class Product(NamedTuple):
    """Unpadded measurements for one data product in one epoch."""

    uv: np.ndarray  # (measurements, baseline legs, 2), radians per pixel
    pulse: np.ndarray  # Complex pixel response and centering factor per baseline.
    target: np.ndarray  # One observed value per measurement row.
    sigma: np.ndarray  # One uncertainty per measurement row.


def load_epochs(npix, fov_uas, syserr, init_params=None, *, data_prod=tuple(PRODUCT_LOSSES)):
    """Keep each product's observed value and Fourier coordinates in row order."""
    data_dir = REPO_ROOT / "data"
    paths = sorted(data_dir.glob("eht_m87_2017-*.uvfits"))
    if not paths:
        raise FileNotFoundError(f"No bundled M87 UVFITS files in {data_dir}")
    fits_paths = [str(path) for path in paths]
    # Use the FITS observation metadata for both time coordinates and labels.
    times = ut.get_times_multiepoch(fits_paths)
    dates = ut.get_times_multiepoch(fits_paths, labels=True)
    fov = fov_uas * eh.RADPERUAS
    epochs, light_curve = [], []
    for path in paths:
        with ut.no_print():
            obs = Obsdata.load_uvfits(str(path)).add_fractional_noise(syserr)
            # The empty image supplies the pixel size and pulse used by the transform.
            image = eh.image.make_square(obs, npix, fov)

            # Keep each observed product and its baseline coordinates in the same row.
            measurements = {}
            if "visI" in data_prod:
                vis = obs.unpack(["u", "v", "vis", "sigma"])
                measurements["visI"] = (vis, ("",), "vis", "sigma")
            if "cphaseI" in data_prod:
                # Closure phase stays in degrees until the Kine loss uses it.
                triangles = obs.c_phases(count="min", ang_unit="deg")
                measurements["cphaseI"] = (triangles, ("1", "2", "3"), "cphase", "sigmacp")
            if "logcampI" in data_prod:
                quads = obs.c_amplitudes(count="min", ctype="logcamp", debias=False)
                measurements["logcampI"] = (quads, ("1", "2", "3", "4"), "camp", "sigmaca")

            # Use Kine's shortest-baseline flux estimate to constrain this frame's flux.
            light_curve.append(obs.get_zbl())

        epoch = {}
        for kind, (table, legs, value, uncertainty) in measurements.items():
            uv = np.stack(
                [np.column_stack((table[f"u{k}"], table[f"v{k}"])) for k in legs],
                axis=1,
            )
            target, sigma = table[value], table[uncertainty]
            valid = (
                np.isfinite(target) & np.isfinite(sigma) & (sigma > 0)
                & np.isfinite(uv).all(axis=(1, 2))
            )
            # Convert baseline coordinates in wavelengths to radians per pixel.
            uv = (uv[valid] * (2 * np.pi * image.psize)).astype(np.float32)
            pulse = obs.get_pulsefac(
                {"u": uv[..., 0].ravel(), "v": uv[..., 1].ravel()}, image.pulse
            ).reshape(uv.shape[:2]).astype(np.complex64)
            target_dtype = np.complex64 if kind == "visI" else np.float32
            epoch[kind] = Product(
                uv, pulse, target[valid].astype(target_dtype), sigma[valid].astype(np.float32)
            )
        epochs.append(epoch)
    # Keep one time-dependent pixel grid per epoch, in the same order as the data.
    grid = ut.get_grid(npix, npix, len(times), times=times)
    light_curve = np.asarray(light_curve, dtype=np.float32)
    init_arr = None
    if init_params is not None:
        # As in the original example, scale the same blurred disk to each
        # epoch's flux and keep those pixel values as the pre-training target.
        init_video = Video(times, npix, fov, image.ra, image.dec, niter=0, dates=dates)
        init_video.add_tophat(jnp.asarray(light_curve), init_params)
        init_arr = init_video.iarr
    return epochs, grid, light_curve, dates, init_arr


def initialization_loss(params, apply_fn, grid, init_arr, total_epochs):
    """Return one chunk's contribution to the mean squared pixel error."""
    # Kine's initialization loss accepts a BatchNorm collection. The example's
    # model has BatchNorm disabled, so pass an empty collection.
    loss, _ = Trainer._loss_fn_init(params, {}, apply_fn, grid=grid, init_arr=init_arr)
    # Every frame has the same number of pixels. Weight local means by the
    # frame count so a shorter final chunk keeps its proper contribution.
    return loss * (len(grid) / total_epochs)


differentiate_init_chunk = jax.jit(
    jax.value_and_grad(initialization_loss), static_argnames=("apply_fn",)
)


def initialization_gradients(state, grid, init_arr, epoch_batch_size):
    """Evaluate every target frame at the current parameters and sum gradients."""
    total_epochs = len(grid)
    size = total_epochs if epoch_batch_size is None else epoch_batch_size
    loss, accumulated = 0.0, None
    for start in range(0, total_epochs, size):
        chunk = slice(start, start + size)
        partial_loss, partial_grads = differentiate_init_chunk(
            state.params, state.apply_fn, grid[chunk], init_arr[chunk], total_epochs
        )
        accumulated = (
            partial_grads if accumulated is None
            else jax.tree.map(jnp.add, accumulated, partial_grads)
        )
        jax.block_until_ready(accumulated)
        loss += float(partial_loss)
    return loss, accumulated


def draw_rows(epochs, rng, batch_size):
    """Draw row indices with replacement for each epoch and product.

    A closure row carries all three or four baselines. Drawing one row index
    keeps those baselines together with the observed value and uncertainty.
    A size of None selects every valid row exactly once.
    """
    draws = []
    for epoch in epochs:
        rows = {}
        for kind, product in epoch.items():
            count = len(product.target)
            size = batch_size[kind] if isinstance(batch_size, dict) else batch_size
            if size is None or count == 0:
                rows[kind] = np.arange(count)
            else:
                rows[kind] = rng.integers(count, size=size)
        draws.append(rows)
    return draws


def pack_chunk(epochs, draws, totals):
    """Gather the chosen rows and pad each product to one width for this chunk.

    The weighted mask assigns an epoch with N available rows and M draws a
    weight of N/M per draw. Thus the epoch keeps its original weight in that
    product's loss, even when epochs of different sizes use the same draw count.
    """
    uv_parts, pulse_parts, products = [], [], {}
    for kind, (legs, _) in PRODUCT_LOSSES.items():
        if kind not in epochs[0]:
            continue
        width = max(1, max(len(rows[kind]) for rows in draws))
        template = epochs[0][kind]
        shape = (len(epochs), width)
        # Padded rows have finite dummy inputs and zero weight, so they can
        # be passed through the transform without contributing to the loss.
        uv = np.zeros((*shape, legs, 2), dtype=np.float32)
        pulse = np.ones((*shape, legs), dtype=np.complex64)
        target = np.zeros(shape, dtype=template.target.dtype)
        sigma = np.ones(shape, dtype=np.float32)
        mask = np.zeros(shape, dtype=np.float32)
        for i, (epoch, rows) in enumerate(zip(epochs, draws, strict=True)):
            indices = rows[kind]
            if len(indices):
                product = epoch[kind]
                valid = slice(0, len(indices))
                uv[i, valid] = product.uv[indices]
                pulse[i, valid] = product.pulse[indices]
                target[i, valid] = product.target[indices]
                sigma[i, valid] = product.sigma[indices]
                mask[i, valid] = len(product.target) / len(indices)
        # Flatten the row and baseline axes for one Fourier call per epoch.
        # The target shapes retain the widths needed to unpack the predictions.
        uv_parts.append(uv.reshape(len(epochs), width * legs, 2))
        pulse_parts.append(pulse.reshape(len(epochs), width * legs))
        products[kind] = {
            "target": target,
            "sigma": sigma,
            "padmask": mask,
            # The Kine loss divides by this chunk's mask sum. Multiplying by
            # this fraction replaces that divisor with the product's full count.
            "weight": np.float32(mask.sum() / max(totals[kind], 1)),
        }
    return np.concatenate(uv_parts, axis=1), np.concatenate(pulse_parts, axis=1), products


def forward_fourier(frames, uv, pulse, backend):
    """Predict one complex visibility per baseline leg in each epoch."""
    npix = isqrt(frames.shape[1])
    images = frames.reshape(-1, npix, npix).astype(jnp.complex64)
    if backend == "nufft":
        from jax_finufft import nufft2

        def transform(image, points):
            # The image axes are (y, x), so NUFFT takes v before u.
            return nufft2(image, points[:, 1], points[:, 0], eps=1e-6)

        # Map each epoch's image to the Fourier coordinates for that same epoch.
        predicted = jax.vmap(transform)(images, uv)
    else:
        modes = jnp.arange(npix) - npix // 2

        # Recompute phase factors during differentiation to limit cached memory.
        @jax.checkpoint
        def direct_row(points):
            u, v = points[:, 0], points[:, 1]
            phase = u[:, None, None] * modes[None, :] + v[:, None, None] * modes[:, None]
            return (jnp.exp(-1j * phase) * images).sum(axis=(1, 2))

        # Evaluate the dense transform in blocks of Fourier points. This block
        # size bounds the temporary matrix used to transform the sampled rows.
        predicted = jax.lax.map(direct_row, uv.swapaxes(0, 1), batch_size=128).T
    return predicted * pulse


def chunk_objective(params, apply_fn, grid, light_curve, uv, pulse, products, backend):
    """Evaluate one chunk's contribution to the loss for the whole step."""
    # With BatchNorm disabled, changing the set of frames in this call leaves
    # each frame's prediction unchanged at fixed parameters.
    frames = apply_fn({"params": params}, grid, train=False)[..., 0]
    predicted = forward_fourier(frames, uv, pulse, backend)
    # The light-curve penalty is already summed over frames. Add it directly.
    terms = {"lcurve": Trainer._loss_lcurve(light_curve, frames)}
    offset = 0
    for kind, (legs, loss_fn) in PRODUCT_LOSSES.items():
        if kind not in products:
            continue
        data = products[kind]
        width = data["target"].shape[1]
        end = offset + width * legs
        # Undo pack_chunk's flattening and recover the legs of each product row.
        vis = predicted[:, offset:end].reshape(len(grid), width, legs)
        offset = end
        if kind == "visI":
            model_product = vis[..., 0]
        elif kind == "cphaseI":
            # The phase of the product of the three oriented visibilities.
            model_product = jnp.angle(jnp.prod(vis, axis=-1))
        else:
            # Log of the ratio of the first amplitude pair to the second pair.
            log_amp = jnp.log(jnp.abs(vis) + 1e-12)
            model_product = log_amp[..., :2].sum(axis=-1) - log_amp[..., 2:].sum(axis=-1)
        weight = data["weight"]
        # A missing product contributes zero. Skip the Kine loss in that case
        # because dividing by the chunk's empty mask would give an invalid result.
        terms[kind] = jax.lax.cond(
            weight > 0,
            lambda: weight * loss_fn(model_product, dict(data)),
            lambda: jnp.zeros((), dtype=frames.dtype),
        )
    return sum(terms.values()), terms


# Compile the same objective for forward-only evaluation and for gradients.
# has_aux=True returns the per-product losses alongside the total.
evaluate_chunk = jax.jit(chunk_objective, static_argnames=("apply_fn", "backend"))
differentiate_chunk = jax.jit(
    jax.value_and_grad(chunk_objective, has_aux=True), static_argnames=("apply_fn", "backend")
)


def evaluate_batches(
    state, epochs, grid, light_curve, draws, epoch_batch_size, backend, *, gradients
):
    """Sum per-product contributions and, optionally, gradients at fixed parameters."""
    size = len(epochs) if epoch_batch_size is None else epoch_batch_size
    # Use one denominator per product for the whole step, including the final
    # chunk when it contains fewer epochs.
    totals = {kind: sum(len(epoch[kind].target) for epoch in epochs) for kind in epochs[0]}
    terms = dict.fromkeys((*totals, "lcurve"), 0.0)
    accumulated = None
    for start in range(0, len(epochs), size):
        # Slice observations, draws, the image grid, and the light curve together.
        chunk = slice(start, start + size)
        uv, pulse, products = pack_chunk(epochs[chunk], draws[chunk], totals)
        args = (
            state.params, state.apply_fn, grid[chunk], light_curve[chunk], uv, pulse,
            products, backend,
        )
        if gradients:
            (_, partial_terms), partial_grads = differentiate_chunk(*args)
            # Each contribution is already normalized for the whole step.
            # Their sum is the gradient of the step's loss.
            accumulated = (
                partial_grads if accumulated is None
                else jax.tree.map(jnp.add, accumulated, partial_grads)
            )
            # Finish each chunk before materializing its successor.
            jax.block_until_ready(accumulated)
        else:
            _, partial_terms = evaluate_chunk(*args)
        for kind, value in partial_terms.items():
            terms[kind] += float(value)
    return terms, accumulated


def gradient_difference(joint_grads, chunked_grads):
    """Check that the two execution paths produce numerically equivalent gradients."""
    expected = np.concatenate([np.asarray(x).ravel() for x in jax.tree.leaves(joint_grads)])
    actual = np.concatenate([np.asarray(x).ravel() for x in jax.tree.leaves(chunked_grads)])
    relative_error = np.linalg.norm(actual - expected) / max(np.linalg.norm(expected), 1e-12)
    if not relative_error < 1e-4:
        raise AssertionError(f"Relative gradient difference {relative_error:.3e}")
    return relative_error


def check_batching(state, epochs, grid, light_curve, init_arr, h):
    """Compare losses and gradients before any optimizer update."""
    rng = np.random.default_rng(h.seed)
    # Exercise both execution paths and both sampling modes, even if the YAML
    # disables batching for the fit.
    max_chunk = max(1, len(epochs) - 1)
    chunk_size = min(h.epoch_batch_size or max_chunk, max_chunk)
    batch_size = h.batch_size
    if batch_size is None or (
        isinstance(batch_size, dict) and all(size is None for size in batch_size.values())
    ):
        batch_size = 128
    print(f"Comparing joint execution with chunks of {chunk_size} epochs")
    if init_arr is not None:
        joint, joint_grads = initialization_gradients(state, grid, init_arr, None)
        chunked, chunked_grads = initialization_gradients(state, grid, init_arr, chunk_size)
        np.testing.assert_allclose(chunked, joint, rtol=2e-5, atol=1e-8)
        relative_error = gradient_difference(joint_grads, chunked_grads)
        print(f"pre-training loss={joint:.6g}  relative gradient difference={relative_error:.3e}")
    for measurement_batch_size in (None, batch_size):
        # Reuse the same draws so any difference comes from epoch chunking.
        draws = draw_rows(epochs, rng, measurement_batch_size)
        joint, joint_grads = evaluate_batches(
            state, epochs, grid, light_curve, draws, None, h.backend, gradients=True
        )
        chunked, chunked_grads = evaluate_batches(
            state, epochs, grid, light_curve, draws, chunk_size, h.backend, gradients=True
        )
        np.testing.assert_allclose(
            list(chunked.values()), list(joint.values()), rtol=2e-5, atol=1e-6
        )
        relative_error = gradient_difference(joint_grads, chunked_grads)
        print(f"batch_size={measurement_batch_size}  loss={sum(joint.values()):.6g}  "
              f"relative gradient difference={relative_error:.3e}")


def save_epoch_images(state, grid, dates, fov_uas, output_dir):
    """Save each fitted epoch as a date-labeled PNG with a shared intensity scale."""
    from matplotlib.colors import LogNorm
    from matplotlib.figure import Figure

    # Sample one frame at a time to keep model activations bounded during export.
    npix = isqrt(grid.shape[1])
    frames = np.stack([
        np.asarray(state.apply_fn({"params": state.params}, coords, train=False)[..., 0])
        .reshape(npix, npix)
        for coords in grid
    ])
    peak = float(frames.max())
    if not np.isfinite(frames).all() or peak <= 0:
        raise ValueError("Image export requires finite frames with positive brightness")
    norm = LogNorm(vmin=peak / 5e3, vmax=peak, clip=True)
    half_fov = fov_uas / 2
    extent = (half_fov, -half_fov, -half_fov, half_fov)

    output_dir.mkdir(parents=True, exist_ok=True)
    for frame, date in zip(frames, dates, strict=True):
        fig = Figure(figsize=(5.5, 4.7), layout="constrained")
        ax = fig.subplots()
        image = ax.imshow(frame, extent=extent, origin="upper", norm=norm, cmap="inferno")
        ax.set(
            xlabel=r"Relative RA ($\mu$as)",
            ylabel=r"Relative Dec ($\mu$as)",
            title=f"M87 {date}  |  Total flux {frame.sum():.3f} Jy",
        )
        fig.colorbar(image, ax=ax, label="Stokes I (Jy/pixel)")
        fig.savefig(output_dir / f"m87_{date}.png", dpi=160)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("-yml", type=Path, default=DEFAULT_YAML, help="hyperparameter YAML file")
    parser.add_argument("--check", action="store_true", help="compare gradients without fitting")
    args = parser.parse_args()
    try:
        with args.yml.open(encoding="utf-8") as file:
            config = yaml.safe_load(file)
    except (OSError, yaml.YAMLError) as exc:
        parser.error(f"Could not read {args.yml}: {exc}")
    if not isinstance(config, dict):
        parser.error("The YAML file must contain a parameter mapping")
    h = ut.HyperParams({
        "data_prod": list(PRODUCT_LOSSES),
        "epoch_batch_size": None,
        "batch_size": None,
        "initniter": 0,
        "init_learning_rate": 0.01,
        "init_params": None,
        "output_dir": DEFAULT_OUTPUT_DIR,
        **config,
    })
    epoch_batch_size, batch_size = h.epoch_batch_size, h.batch_size
    if (
        not isinstance(h.data_prod, list)
        or not h.data_prod
        or any(not isinstance(kind, str) or kind not in PRODUCT_LOSSES for kind in h.data_prod)
        or len(set(h.data_prod)) != len(h.data_prod)
    ):
        parser.error("data_prod must list one or more distinct products: visI, cphaseI, logcampI")
    if isinstance(batch_size, dict) and batch_size.keys() != set(h.data_prod):
        parser.error("batch_size must specify exactly the products listed in data_prod")
    sizes = batch_size.values() if isinstance(batch_size, dict) else (batch_size,)
    if any(
        size is not None
        and (isinstance(size, bool) or not isinstance(size, Integral) or size < 1)
        for size in (epoch_batch_size, *sizes)
    ):
        parser.error("Batch sizes must be positive integers or null")
    if h.backend not in ("nufft", "direct"):
        parser.error('backend must be "nufft" or "direct"')
    if isinstance(h.initniter, bool) or not isinstance(h.initniter, Integral) or h.initniter < 0:
        parser.error("initniter must be a nonnegative integer")
    if h.initniter and (
        not isinstance(h.init_params, dict)
        or not {"fwhm", "blur", "posx", "posy"} <= h.init_params.keys()
    ):
        parser.error("init_params must specify fwhm, blur, posx, and posy for pre-training")
    if h.initniter and (
        not isinstance(h.init_learning_rate, (int, float))
        or not np.isfinite(h.init_learning_rate)
        or h.init_learning_rate <= 0
    ):
        parser.error("init_learning_rate must be a positive number")

    epochs, grid, light_curve, dates, init_arr = load_epochs(
        h.npix, h.fov_uas, h.syserr, h.init_params if h.initniter else None, data_prod=h.data_prod
    )
    print(f"{len(epochs)} epochs, {h.backend}, epoch_batch_size={epoch_batch_size}, "
          f"batch_size={batch_size}")
    print({kind: [len(epoch[kind].target) for epoch in epochs] for kind in h.data_prod})
    model = NeuralField(
        posenc_deg=tuple(h.nposenc), depth=h.depth, width=h.width,
        outshift=h.outshift, do_bnorm=False,
    )
    # Flax can infer the input feature dimension from one coordinate. The
    # initialized weights are then shared across all pixels and epochs.
    params = model.init(jax.random.PRNGKey(h.seed), grid[0, :1], train=False)["params"]
    learning_rate = h.learning_rate
    if h.initniter:
        learning_rate = optax.piecewise_constant_schedule(
            init_value=h.init_learning_rate,
            boundaries_and_scales={h.initniter: h.learning_rate / h.init_learning_rate},
        )
    state = Trainer.create(apply_fn=model.apply, params=params, tx=optax.adamax(learning_rate))
    if args.check:
        check_batching(state, epochs, grid, light_curve, init_arr, h)
        return

    output_dir = (REPO_ROOT / Path(h.output_dir).expanduser()).resolve()
    if h.initniter:
        print(f"Pre-training on blurred disks for {h.initniter} updates", flush=True)
        for _ in (pbar := tqdm(range(h.initniter), desc="Loss")):
            loss, grads = initialization_gradients(state, grid, init_arr, epoch_batch_size)
            state = state.apply_gradients(grads=grads)
            pbar.set_description(f"Loss {loss:.1e}", refresh=False)

    # Keep the Adamax moments from pre-training. Its schedule now uses the
    # fitting learning rate, as the original example switches at this boundary.
    print("Training", flush=True)
    rng = np.random.default_rng(h.seed)
    for _ in (pbar := tqdm(range(h.niter), desc="Loss")):
        # Sample once for this optimizer step. Every chunk uses the same
        # starting parameters, and Adamax advances once after accumulation.
        draws = draw_rows(epochs, rng, batch_size)
        terms, grads = evaluate_batches(
            state, epochs, grid, light_curve, draws, epoch_batch_size, h.backend, gradients=True
        )
        state = state.apply_gradients(grads=grads)
        pbar.set_description(f"Loss {sum(terms.values()):.1e}", refresh=False)

    # Score the fitted model on all valid rows, using epoch chunks if configured.
    draws = draw_rows(epochs, rng, batch_size=None)
    terms, _ = evaluate_batches(
        state, epochs, grid, light_curve, draws, epoch_batch_size, h.backend, gradients=False
    )
    print(f"Full-data loss after {int(state.step) - h.initniter} fitting updates  "
          f"{sum(terms.values()):.6g}")
    print({kind: round(value, 6) for kind, value in terms.items()})
    save_epoch_images(state, grid, dates, h.fov_uas, output_dir)
    print(f"Saved {len(dates)} Stokes I images to {output_dir}")


if __name__ == "__main__":
    main()
