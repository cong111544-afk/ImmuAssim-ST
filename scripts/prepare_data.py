"""Download and prepare GSE233814 and GSE295060 inputs for ImmuAssim-ST (as executed on 2026-12-02).

GSE233814: only the matrix/feature/barcode/alignment-JSON members of GSE233814_RAW.tar are fetched
with HTTP byte ranges (the TIFF images are skipped). The archive has no tissue_positions file, so
array coordinates come from the Visium v1 barcode-array table (`visium_row_col`, SpatialFeatureExperiment)
and are checked against the tissue-flagged oligos of each Loupe alignment JSON (100% match required).
GSE295060: filtered_feature_bc_matrix.h5 and tissue_positions_list.csv per sample.

Usage: python prepare_data.py OUT_DIR
Requires: numpy pandas scipy h5py rdata
"""
import sys, os, io, gzip, json, tarfile, urllib.request, shutil
import numpy as np, pandas as pd, scipy.io, scipy.sparse as sp

OUT = sys.argv[1] if len(sys.argv) > 1 else 'data'
RAW = os.path.join(OUT, '_raw'); os.makedirs(RAW, exist_ok=True)
TAR = 'https://ftp.ncbi.nlm.nih.gov/geo/series/GSE233nnn/GSE233814/suppl/GSE233814_RAW.tar'
VRC = 'https://raw.githubusercontent.com/pachterlab/SpatialFeatureExperiment/devel/data/visium_row_col.rda'

def rng(url, a, b):
    r = urllib.request.urlopen(urllib.request.Request(url, headers={'Range': f'bytes={a}-{b}'}), timeout=120)
    assert r.status == 206; return r.read()

def fetch_gse233814():
    off = 0
    while True:
        h = rng(TAR, off, off + 511)
        if h == b'\0' * 512: break
        ti = tarfile.TarInfo.frombuf(h, 'utf-8', 'surrogateescape')
        if not ti.name.endswith('.tif.gz'):
            b = rng(TAR, off + 512, off + 512 + ti.size - 1); assert len(b) == ti.size
            open(os.path.join(RAW, ti.name), 'wb').write(b)
        off += 512 + ((ti.size + 511) // 512) * 512
    import rdata
    open(os.path.join(RAW, 'visium_row_col.rda'), 'wb').write(urllib.request.urlopen(VRC, timeout=60).read())
    vrc = list(rdata.read_rda(os.path.join(RAW, 'visium_row_col.rda')).values())[0].set_index('barcode')
    for gsm in ['GSM7437221', 'GSM7437222', 'GSM7437223', 'GSM7437224', 'GSM7437225']:
        o = os.path.join(OUT, gsm); os.makedirs(o, exist_ok=True)
        files = os.listdir(RAW)
        for k in ['matrix.mtx.gz', 'features.tsv.gz', 'barcodes.tsv.gz']:
            shutil.copy(os.path.join(RAW, [f for f in files if f.startswith(gsm) and f.endswith('_' + k)][0]), os.path.join(o, k))
        js = json.load(gzip.open(os.path.join(RAW, [f for f in files if f.startswith(gsm) and f.endswith('.json.gz')][0])))
        ol = pd.DataFrame(js['oligo']); ol = ol[ol.tissue == True].set_index(['row', 'col'])
        bc = pd.read_csv(os.path.join(o, 'barcodes.tsv.gz'), header=None)[0]
        v = vrc.loc[bc.str.replace('-1', '', regex=False)]
        ar = (v.row - 1).to_numpy(); ac = (v.col - 1).to_numpy()
        assert set(zip(ar, ac)) <= set(ol.index), 'barcode positions not all tissue-flagged'
        pix = ol.loc[list(zip(ar, ac)), ['imageY', 'imageX']].to_numpy()
        pd.DataFrame(dict(barcode=bc, in_tissue=1, array_row=ar, array_col=ac,
                          pxl_row_in_fullres=pix[:, 0], pxl_col_in_fullres=pix[:, 1])).to_csv(os.path.join(o, 'tissue_positions.csv'), index=False)
        print(gsm, js['serialNumber'], js['area'], len(bc), 'spots')

def fetch_gse295060():
    import h5py
    for gsm, lab in [('GSM8941355', 'KO'), ('GSM8941356', 'WT')]:
        o = os.path.join(OUT, 'EXT_' + lab); os.makedirs(o, exist_ok=True)
        base = f'https://ftp.ncbi.nlm.nih.gov/geo/samples/GSM8941nnn/{gsm}/suppl/{gsm}_{lab}_'
        h5 = os.path.join(RAW, f'{gsm}.h5'); open(h5, 'wb').write(urllib.request.urlopen(base + 'filtered_feature_bc_matrix.h5', timeout=300).read())
        tp = pd.read_csv(io.BytesIO(urllib.request.urlopen(base + 'tissue_positions_list.csv.gz', timeout=60).read()), compression='gzip', header=None)
        tp.columns = ['barcode', 'in_tissue', 'array_row', 'array_col', 'pxl_row', 'pxl_col']; tp.to_csv(os.path.join(o, 'tissue_positions.csv'), index=False)
        with h5py.File(h5, 'r') as h:
            g = h['matrix']; X = sp.csc_matrix((g['data'][:], g['indices'][:], g['indptr'][:]), shape=tuple(g['shape'][:]))
            bc = [b.decode() for b in g['barcodes'][:]]; ids = [b.decode() for b in g['features']['id'][:]]; nm = [b.decode() for b in g['features']['name'][:]]
        buf = io.BytesIO(); scipy.io.mmwrite(buf, X.tocoo())
        with gzip.open(os.path.join(o, 'matrix.mtx.gz'), 'wb') as f: f.write(buf.getvalue())
        pd.DataFrame({0: ids, 1: nm, 2: 'Gene Expression'}).to_csv(os.path.join(o, 'features.tsv.gz'), sep='\t', header=False, index=False)
        pd.Series(bc).to_csv(os.path.join(o, 'barcodes.tsv.gz'), header=False, index=False)
        print(gsm, lab, len(bc), 'spots')

if __name__ == '__main__':
    fetch_gse233814(); fetch_gse295060()
    import hashlib
    from pathlib import Path
    root=Path(OUT)
    files=sorted(f for f in root.rglob('*') if f.is_file() and f.name!='INPUT_SHA256SUMS.txt')
    with (root/'INPUT_SHA256SUMS.txt').open('w',encoding='utf-8') as manifest:
        for f in files:
            h=hashlib.sha256()
            with f.open('rb') as inp:
                for chunk in iter(lambda:inp.read(1024*1024),b''):h.update(chunk)
            manifest.write(f'{h.hexdigest()}  {f.relative_to(root).as_posix()}\n')
