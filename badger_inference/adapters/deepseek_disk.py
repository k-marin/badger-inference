"""Private bounded V4.1 system-state checkpoints. No response or raw token IDs."""
import hashlib
import os
from pathlib import Path
import tempfile


def fingerprint(root, mx):
    from omlx.patches.deepseek_v41 import cache
    digest = hashlib.sha256(b'badger-v41-system-v1')
    for path in [root, Path(cache.__file__).parent, Path(__file__).parent]:
        digest.update(str(path.resolve()).encode())
        for file in sorted(path.iterdir()):
            if file.suffix == '.py':
                digest.update(file.name.encode())
                digest.update(file.read_bytes())
            elif file.suffix in ('.json', '.safetensors', '.jinja'):
                stat = file.stat()
                digest.update(repr((file.name, stat.st_size, stat.st_mtime_ns, stat.st_ino)).encode())
    digest.update((Path(__file__).parents[1] / 'server.py').read_bytes())
    digest.update(repr((mx.__version__, os.getenv('BADGER_DEEPSEEK_CED','1'))).encode())
    return digest.hexdigest()


def key(ids):
    return hashlib.sha256(str(list(ids)).encode()).hexdigest()


class Disk:
    """Two atomic files per model. Verify bytes before decoding any tensors."""
    def __init__(self, directory, signature, log):
        self.path = Path(directory)
        self.path.mkdir(parents=True, mode=0o700, exist_ok=True)
        if (self.path.is_symlink() or self.path.stat().st_uid != os.getuid()
                or self.path.stat().st_mode & 0o077):
            raise OSError("Expected private cache directory")
        self.signature, self.log = signature, log
        for p in self.files():
            if not p.name.startswith(signature + '-'):
                p.unlink(missing_ok=True)

    def files(self):
        owned = (p for p in self.path.glob('*-*.safetensors')
                 if len(p.stem.split('-')) == 4 and len(p.stem.split('-')[2]) == 64)
        return sorted(owned, key=lambda p: p.stat().st_mtime_ns,
                      reverse=True)

    def write(self, mx, ids, snapshot):
        tensors = {f'{i}_{j}': v for i, layer in enumerate(snapshot)
                   for j, v in enumerate(layer.state[0]) if v is not None}
        if not tensors or sum(v.nbytes for v in tensors.values()) > 256*2**20:
            return
        with tempfile.NamedTemporaryFile(dir=self.path, suffix='.safetensors', delete=False) as f:
            tmp = Path(f.name)
        try:
            mx.save_safetensors(str(tmp), tensors)
            tmp.chmod(0o600)
            sha = hashlib.sha256(tmp.read_bytes()).hexdigest()
            name = f'{self.signature}-{len(ids)}-{key(ids)}-{sha}.safetensors'
            tmp.replace(self.path / name)
            for p in self.files()[2:]:
                p.unlink(missing_ok=True)
        finally:
            tmp.unlink(missing_ok=True)

    def restore(self, mx, ids, minimum, make_cache):
        matches = []
        for path in self.files():
            parts = path.stem.split('-')
            if len(parts) != 4 or not parts[1].isdigit() or parts[0] != self.signature:
                continue
            n = int(parts[1])
            if minimum < n < len(ids) and key(ids[:n]) == parts[2]:
                matches.append((n, path, parts[3]))
        for n, path, sha in sorted(matches, reverse=True):
            try:
                if path.is_symlink() or not 0 < path.stat().st_size < 257*2**20:
                    raise ValueError("invalid size")
                if hashlib.sha256(path.read_bytes()).hexdigest() != sha:
                    raise ValueError("checksum mismatch")
                tensors = mx.load(str(path))
                layers = make_cache()
                for i, layer in enumerate(layers):
                    values = [tensors.pop(f'{i}_{j}', None) for j in range(7)]
                    if values[0] is None:
                        raise ValueError("missing layer")
                    layer.state = (values, None, None)
                if tensors:
                    raise ValueError("unexpected tensors")
                mx.eval(*[v for layer in layers for v in layer.state[0] if v is not None])
                return n, layers
            except (OSError, ValueError, RuntimeError) as exc:
                self.log("V4.1 invalid checkpoint", str(exc))
                path.unlink(missing_ok=True)
        return None
