"""
Download the TinyShakespeare corpus (~1.1 MB) into data/.

It is small enough to train on a laptop in minutes, which is all we need to check
that a scaled-down GPT actually learns. Run once:

    uv run python download_data.py
    uv run python download_data.py --dataset icl     # synthetic few-shot tasks, generated locally
"""
import argparse
import os
import urllib.request

DATASETS = {
    # All of Shakespeare's plays concatenated, from Karpathy's char-rnn repo.
    "tinyshakespeare": "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt",
}


def make_icl_data(out_dir="data", n_episodes=20_000, seed=0):
    """Generate the synthetic few-shot task corpus locally (no download)."""
    from common.icl_tasks import make_corpus
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "icl_tasks.txt")
    with open(path, "w", encoding="utf-8") as f:
        f.write(make_corpus(n_episodes=n_episodes, seed=seed))
    print(f"Wrote {os.path.getsize(path) / 1e6:.2f} MB of synthetic in-context tasks to {path}")
    return path


def download(name, out_dir="data"):
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"{name}.txt")
    if os.path.exists(path):
        print(f"{path} already exists, skipping download")
        return path
    url = DATASETS[name]
    print(f"Downloading {name} from {url} ...")
    urllib.request.urlretrieve(url, path)
    print(f"Saved {os.path.getsize(path) / 1e6:.2f} MB to {path}")
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="tinyshakespeare", choices=list(DATASETS) + ["icl"],
                        help="icl = generate the synthetic few-shot task data instead")
    parser.add_argument("--out-dir", default="data")
    args = parser.parse_args()
    if args.dataset == "icl":
        make_icl_data(args.out_dir)
    else:
        download(args.dataset, args.out_dir)
