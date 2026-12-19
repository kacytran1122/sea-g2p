# Vietnamese math benchmarks

The raw timings and original benchmark scripts accompany [sea-g2p #32](https://github.com/pnnbao97/sea-g2p/pull/32). The library code is from 86b7747. The Linux wheel at 8919f51 has identical reader code.

## M5 Pro

Run these commands from the cpu directory to reproduce the table from the saved measurements, or rerun the five alternating rounds.

```sh
python3 summary.py
git clone https://github.com/kacytran1122/sea-g2p.git reader
git -C reader checkout 86b7747
uv venv --python 3.12 base
uv pip install --python base/bin/python sea-g2p==0.11.0
(cd reader && uv sync --python 3.12)
curl -fL https://raw.githubusercontent.com/pnnbao97/VieNeu-TTS/1cf965ebc3e8f78100ecbb86d442f6c9b51b497d/src/vieneu_utils/math_text.py -o old.py
bash repeat.sh
```

The timer covers each reader call, including the Python binding overhead. The five simple and three nested examples are repeated. Each document contains 64 marked expressions. Only the ordinary text case uses the full normalizer. RSS is measured in bytes on macOS. Save the JSON files elsewhere before rerunning if you want to keep the original timings.

## RTX A6000

Run `python3 report.py` in gpu with NumPy to read the saved timings. Each row in the JSON files records elapsed seconds, audio duration and time to first chunk (streaming only). Text inputs precede formula inputs in the files. The benchmark alternates execution order and compares the complete output arrays with a fixed seed. It checks 22 distinct formulas repeatedly. The final 1,000 calls repeat 12x without a paired comparison.

For a new run, use a CUDA environment with PyTorch, VieNeu v3 Turbo dependencies and the PR build of sea-g2p installed. The companion patch contains the Turbo integration used in this run. From gpu on a Linux host with one available A6000, set CUDA_VISIBLE_DEVICES to its physical index. The example uses device 1.

```sh
git clone https://github.com/pnnbao97/VieNeu-TTS.git
git -C VieNeu-TTS checkout e5013a1cadc2c754e292edc89bc7da0abfb42c96
git -C VieNeu-TTS apply ../turbo.patch
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2
timeout -k 15s 90m nice -n 10 python3 -u gpu.py > bench.log 2>&1
python3 report.py
```

The GPU run used Python 3.14.4, float32, a batch size of two and the Turbo revision pinned in gpu.py. Model loading and downloads are outside the timed calls. RTF is total inference time divided by total audio duration.
