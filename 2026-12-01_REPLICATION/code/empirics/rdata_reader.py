"""Minimal reader for R .rda/.rds files (XDR serialization, version 2 or 3): enough for data frames whose
columns are numeric, integer, logical, character or factor. Pure Python (lzma/gzip/bz2 + struct)."""
import lzma, gzip, bz2, struct

NA_INT = -2147483648

class _Reader:
    def __init__(self, b): self.b = b; self.p = 0; self.refs = []
    def int(self):
        v = struct.unpack('>i', self.b[self.p:self.p+4])[0]; self.p += 4; return v
    def doubles(self, n):
        v = struct.unpack('>%dd' % n, self.b[self.p:self.p+8*n]); self.p += 8*n; return list(v)
    def ints(self, n):
        v = struct.unpack('>%di' % n, self.b[self.p:self.p+4*n]); self.p += 4*n; return list(v)
    def string(self, n):
        s = self.b[self.p:self.p+n]; self.p += n; return s.decode('utf-8', errors='replace')
    def item(self):
        flags = self.int(); t = flags & 0xFF
        has_attr = bool(flags & (1 << 9)); has_tag = bool(flags & (1 << 10))
        if t == 254: return None                     # NILVALUE
        if t in (242, 251, 253, 252): return None    # empty env, missing arg, global env, base env
        if t == 255:                                 # REFSXP
            idx = flags >> 8
            if idx == 0: idx = self.int()
            return self.refs[idx - 1]
        if t == 1:                                   # SYMSXP
            name = self.item(); self.refs.append(('sym', name)); return ('sym', name)
        if t == 9:                                   # CHARSXP
            n = self.int(); return None if n == -1 else self.string(n)
        if t in (2, 6, 17, 5):                       # LISTSXP (pairlist) etc.
            out = []
            while True:
                attr = self.item() if has_attr else None
                tag = self.item() if has_tag else None
                val = self.item()
                out.append((tag[1] if isinstance(tag, tuple) else tag, val))
                flags = self.int(); t = flags & 0xFF
                if t == 254: break
                if t not in (2, 6, 17, 5): raise ValueError('pairlist continuation type %d' % t)
                has_attr = bool(flags & (1 << 9)); has_tag = bool(flags & (1 << 10))
            return ('pairlist', out)
        if t in (10, 13, 14, 16, 19, 20, 24):
            n = self.int()
            if t == 14: val = self.doubles(n)
            elif t in (10, 13): val = self.ints(n)
            elif t == 16: val = [self.item() for _ in range(n)]
            elif t in (19, 20): val = [self.item() for _ in range(n)]
            else: val = self.string(n)
            attrs = self.item() if has_attr else None
            return ('vec', t, val, dict(attrs[1]) if attrs else {})
        raise ValueError('unsupported SEXP type %d at %d' % (t, self.p))

def _open(path):
    raw = open(path, 'rb').read()
    for f in (lzma.decompress, gzip.decompress, bz2.decompress):
        try: return f(raw)
        except Exception: pass
    return raw

def read_rda(path):
    """Returns {name: object}; data frames come back as dict column -> list (factors as strings)."""
    b = _open(path)
    if b[:5] == b'RDX3\n' or b[:5] == b'RDX2\n': b = b[5:]
    assert b[:2] == b'X\n', 'only XDR format supported'
    r = _Reader(b[2:])
    version = r.int(); r.int(); r.int()
    if version == 3: n = r.int(); r.string(n)       # native encoding
    top = r.item()
    return {name: _convert(v) for name, v in top[1]}

def _convert(obj):
    if not (isinstance(obj, tuple) and obj[0] == 'vec'): return obj
    _, t, val, attrs = obj
    cls = attrs.get('class'); cls = cls[2] if cls else []
    if t == 19:
        names = attrs['names'][2]
        cols = {}
        for nm, col in zip(names, val):
            cols[nm] = _column(col)
        return cols
    return _column(obj)

def _column(col):
    _, t, val, attrs = col
    cls = attrs.get('class'); cls = cls[2] if cls else []
    if 'factor' in cls:
        levels = attrs['levels'][2]
        return [None if v == NA_INT else levels[v - 1] for v in val]
    if t == 14: return [None if (x != x) else x for x in val]
    if t in (10, 13): return [None if v == NA_INT else v for v in val]
    if t == 16: return val
    return val
