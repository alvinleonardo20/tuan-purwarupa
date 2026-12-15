# Uji beban komputasi TUAN-Dengar (1 inti CPU, Python/numpy, tanpa GPU)
import time, json, numpy as np, importlib.util, sys
spec=importlib.util.spec_from_file_location('ua','uji_audio.py')
src=open('uji_audio.py').read(); src=src[:src.index('rng=np.random.default_rng')]   # ambil fungsi dan indeks saja
t0=time.perf_counter(); ns={}; exec(src,ns); t_idx=time.perf_counter()-t0
IDX=ns['IDX']; KAT=ns['KAT']; load=ns['load']; peaks=ns['peaks']; hashes=ns['hashes']; match=ns['match']; SR=ns['SR']
dur=sum(len(load(f))/SR for f in KAT.values())
n_hash=sum(len(v) for v in IDX.values())
rng=np.random.default_rng(7); x=load(list(KAT.values())[4]); T=[]
for i in range(200):
    st=int(rng.integers(0,len(x)-SR*6)); q=x[st:st+SR*6]
    a=time.perf_counter(); match(q); T.append(time.perf_counter()-a)
out=dict(durasi_katalog_menit=round(dur/60,2),hash_katalog=n_hash,hash_per_menit=round(n_hash/(dur/60)),ms_per_kueri_median=round(1000*float(np.median(T)),1),ms_per_kueri_p95=round(1000*float(np.percentile(T,95)),1),detik_indeks_termasuk_dekode=round(t_idx,1))
json.dump(out,open('hasil_beban.json','w'),indent=1); print(out)
