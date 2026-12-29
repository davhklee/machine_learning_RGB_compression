import time
import numpy as np
import matplotlib.pyplot as plt


def compress(filename, nclusters, metric="l2", max_iters=100, tol=1e-4, seed=None):
    """Compress an image using vectorized color clustering.

    Args:
        filename: Path to the input image file.
        nclusters: Number of color clusters (K).
        metric: Distance metric to use: "l2" (Euclidean / K-means) or "l1" (Manhattan / K-medians).
        max_iters: Maximum number of clustering iterations.
        tol: Convergence threshold for centroid shift.
        seed: Optional random seed for reproducibility.
    """
    metric = metric.lower()
    if metric not in ("l2", "l1"):
        raise ValueError(f"Unsupported metric '{metric}'. Choose 'l2' or 'l1'.")

    img = plt.imread(filename)

    # Drop alpha channel if present
    if img.ndim == 3 and img.shape[2] > 3:
        img = img[:, :, :3]

    # Normalize pixel values to float64 in [0.0, 1.0] regardless of PNG/JPG input
    if np.issubdtype(img.dtype, np.integer):
        pixels_img = img.astype(np.float64) / 255.0
    else:
        pixels_img = img.astype(np.float64)
        if pixels_img.max() > 1.0:
            pixels_img = pixels_img / 255.0

    h, w, c = pixels_img.shape
    pixels = pixels_img.reshape(-1, c)

    rng = np.random.default_rng(seed)
    n_samples = pixels.shape[0]
    k = min(nclusters, n_samples)

    # Initialize cluster centers from distinct random pixels in the image
    init_indices = rng.choice(n_samples, size=k, replace=False)
    centers = pixels[init_indices].copy()

    starttime = time.time()
    iters = 0

    for iters in range(1, max_iters + 1):
        if metric == "l2":
            # Squared Euclidean distance: ||x - y||^2 = ||x||^2 + ||y||^2 - 2(x . y)
            dist = (
                np.sum(pixels ** 2, axis=1, keepdims=True)
                + np.sum(centers ** 2, axis=1)
                - 2.0 * (pixels @ centers.T)
            )
            assign = np.argmin(dist, axis=1)

            # Update centers using the arithmetic mean (minimizes L2 distance)
            new_centers = np.zeros_like(centers)
            counts = np.bincount(assign, minlength=k)
            np.add.at(new_centers, assign, pixels)

            non_empty = counts > 0
            new_centers[non_empty] /= counts[non_empty, None]

            empty_indices = np.where(~non_empty)[0]
            if empty_indices.size > 0:
                new_centers[empty_indices] = pixels[
                    rng.choice(n_samples, size=empty_indices.size, replace=True)
                ]
        else:
            # Manhattan (L1) distance computed in chunks to keep memory usage low
            assign = np.empty(n_samples, dtype=np.int64)
            chunk_size = 50000
            for start in range(0, n_samples, chunk_size):
                end = min(start + chunk_size, n_samples)
                l1_dist = np.sum(np.abs(pixels[start:end, None, :] - centers[None, :, :]), axis=2)
                assign[start:end] = np.argmin(l1_dist, axis=1)

            # Update centers using the coordinate-wise median (minimizes L1 distance / K-medians)
            new_centers = np.zeros_like(centers)
            order = np.argsort(assign)
            sorted_assign = assign[order]
            sorted_pixels = pixels[order]

            counts = np.bincount(sorted_assign, minlength=k)
            splits = np.cumsum(counts)[:-1]
            groups = np.split(sorted_pixels, splits)

            for i, grp in enumerate(groups):
                if grp.shape[0] > 0:
                    new_centers[i] = np.median(grp, axis=0)
                else:
                    new_centers[i] = pixels[rng.integers(0, n_samples)]

        shift = np.linalg.norm(new_centers - centers)
        centers = new_centers
        if shift <= tol:
            break

    endtime = time.time()

    # Reconstruct compressed image in uint8 [0, 255]
    compressed_pixels = centers[assign].reshape(h, w, c)
    compressed_img = np.clip(np.round(compressed_pixels * 255.0), 0, 255).astype(np.uint8)

    print(f"metric: {metric.upper()}")
    print(f"clusters: {k}")
    print(f"time taken: {endtime - starttime:.4f} seconds")
    print(f"total iterations: {iters}")
    print("done")

    return compressed_img


if __name__ == "__main__":
    img2_l2 = compress("colorful.png",  2, metric="l2")
    img2_l1 = compress("colorful.png",  2, metric="l1")
    img4_l2 = compress("colorful.png",  4, metric="l2")
    img4_l1 = compress("colorful.png",  4, metric="l1")
    img8_l2 = compress("colorful.png",  8, metric="l2")
    img8_l1 = compress("colorful.png",  8, metric="l1")
    img16_l2 = compress("colorful.png", 16, metric="l2")
    img16_l1 = compress("colorful.png", 16, metric="l1")

    fig, axes = plt.subplots(4, 2, figsize=(10, 5))

    axes[0,0].imshow(img2_l2)
    axes[0,0].set_title("L2 (Euclidean / N = 2)")
    axes[0,0].axis("off")
    axes[0,1].imshow(img2_l1)
    axes[0,1].set_title("L1 (Manhattan / N = 2)")
    axes[0,1].axis("off")

    axes[1,0].imshow(img4_l2)
    axes[1,0].set_title("L2 (Euclidean / N = 4)")
    axes[1,0].axis("off")
    axes[1,1].imshow(img4_l1)
    axes[1,1].set_title("L1 (Manhattan / N = 4)")
    axes[1,1].axis("off")

    axes[2,0].imshow(img8_l2)
    axes[2,0].set_title("L2 (Euclidean / N = 8)")
    axes[2,0].axis("off")
    axes[2,1].imshow(img8_l1)
    axes[2,1].set_title("L1 (Manhattan / N = 8)")
    axes[2,1].axis("off")

    axes[3,0].imshow(img16_l2)
    axes[3,0].set_title("L2 (Euclidean / N = 16)")
    axes[3,0].axis("off")
    axes[3,1].imshow(img16_l1)
    axes[3,1].set_title("L1 (Manhattan / N = 16)")
    axes[3,1].axis("off")

    plt.tight_layout()
    plt.show()
