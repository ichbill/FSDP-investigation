# ------------------------------------------------------------
#  indexed_bin_loader.py
# ------------------------------------------------------------
import struct, numpy as np, torch, random
from torch.utils.data import IterableDataset, DataLoader

def _read_exact(f, n):
    buf = f.read(n)
    if len(buf) != n:
        raise IOError("truncated file")
    return buf

class IndexedDataset:
    def __init__(self, prefix):
        idx_path = prefix + ".idx"
        bin_path = prefix + ".bin"

        with open(idx_path, "rb") as f:
            magic   = struct.unpack("<I", _read_exact(f, 4))[0]

            if magic == 0x67676D6C:          # "ggml"
                self._parse_ggml(f)
            elif magic == 0x44494D4D:        # "MMID"
                self._parse_mmid(f)
            else:
                raise ValueError(f"Unknown .idx magic {hex(magic)}")

        self.bin = open(bin_path, "rb")

    # ---------- GGML ("ggml") -------------------------------------------------
    def _parse_ggml(self, f):
        version, dtype_code, element_size = struct.unpack("<III", _read_exact(f, 12))
        assert version == 1
        assert element_size in (1, 2, 4)
        n_docs, = struct.unpack("<Q", _read_exact(f, 8))

        self.element_size = element_size
        self.dtype = {1: np.uint8, 2: np.uint16, 4: np.uint32}[element_size]

        # ggml stores explicit lengths
        self.offsets = np.fromfile(f, dtype=np.int64, count=n_docs)
        self.lengths = np.fromfile(f, dtype=np.int32, count=n_docs)

    # ---------- Fairseq / MMID ("MMID"/"IDX") ---------------------------------
    def _parse_mmid(self, f):
        version = _read_exact(f, 4)          # 'IDX'
        assert version in (b"IDX\x00", b"IDX")  # tolerate missing NUL

        element_size, n_docs, _ = struct.unpack("<QQQ", _read_exact(f, 24))
        assert element_size in (1, 2, 4)

        # offset table length = n_docs + 1
        offsets = np.fromfile(f, dtype=np.int64, count=n_docs + 1)
        self.lengths = np.diff(offsets)
        self.offsets = offsets[:-1]          # keep same length as lengths

        self.element_size = element_size
        self.dtype = {1: np.uint8, 2: np.uint16, 4: np.uint32}[element_size]

    # ---------- Common __len__ / __getitem__ ----------------------------------
    def __len__(self):  return len(self.offsets)

    def __getitem__(self, idx):
        start_byte = int(self.offsets[idx]) * self.element_size
        n_tok      = int(self.lengths[idx])

        self.bin.seek(start_byte)
        buf = self.bin.read(n_tok * self.element_size)
        return np.frombuffer(buf, dtype=self.dtype)
# ------------------------------------------------------------


class WeightedPreTokenizedDataset(IterableDataset):
    def __init__(self, mix_txt, seq_len, infinite=True):
        self.seq_len, self.infinite = seq_len, infinite
        self.datasets, self.weights = [], []

        with open(mix_txt) as f:
            for ln in f:
                w, path, *_ = ln.strip().split()
                self.datasets.append(IndexedDataset(path))
                self.weights .append(float(w))

        tot = sum(self.weights)
        self.weights = [w / tot for w in self.weights]
        self.buffers = [[] for _ in self.datasets]
        self.ptrs    = [0  for _ in self.datasets]

    def _pick_ds(self):
        return random.choices(range(len(self.datasets)), weights=self.weights)[0]

    def __iter__(self):
        while True:
            d = self._pick_ds()
            ds, buf, ptr = self.datasets[d], self.buffers[d], self.ptrs[d]

            while len(buf) < self.seq_len + 1:
                if ptr >= len(ds):
                    if not self.infinite: break
                    ptr = 0
                buf.extend(ds[ptr].tolist());  ptr += 1
            self.ptrs[d] = ptr

            if len(buf) < self.seq_len + 1:
                if not self.infinite: break
                continue

            chunk, self.buffers[d] = buf[:self.seq_len+1], buf[self.seq_len+1:]
            x = torch.tensor(chunk[:-1], dtype=torch.long)
            y = torch.tensor(chunk[1: ], dtype=torch.long)
            yield {"input_ids": x, "labels": y}


def get_c4_dataset(mix_txt="/home/zhenghao_zhao/baselines/Megatron-DeepSpeed/ALCF/data-lists/aurora/c4.txt", seq_len=4096, batch=4, workers=2):
    ds = WeightedPreTokenizedDataset(mix_txt, seq_len, infinite=True)

    def _worker_init(wid):
        random.seed((torch.initial_seed() + wid) & 0xFFFFFFFF)

    return DataLoader(ds, batch_size=batch, num_workers=workers,
                      pin_memory=True, worker_init_fn=_worker_init)


# Quick smoke‑test ------------------------------------------------------------
if __name__ == "__main__":
    loader = build_loader("mix.txt", seq_len=2048, batch=2, workers=0)
    sample = next(iter(loader))
    print(sample["input_ids"].shape, sample["labels"].shape)
