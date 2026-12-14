# Uji primer TUAN-Dengar pada rekaman musik nyata berlisensi terbuka (librosa/data)
import numpy as np, subprocess, json, os, io, math, random
from collections import defaultdict
SR=8000;N=512;HOP=256
A='/home/claude/librosa/data/audio/'
KAT={ # dalam katalog
 'Sweet Waltz (Setuniman)':'147793__setuniman__sweet-waltz-0i-22mi.ogg',
 'Pistachio Ice Cream Ragtime (Lena Orsa)':'442789__lena-orsa__happy-music-pistachio-ice-cream-ragtime.ogg',
 'Hungarian Dance No. 5 (US Army Strings)':'Hungarian_Dance_number_5_-_Allegro_in_F_sharp_minor_(string_orchestra).ogg',
 "Let's Go Fishin' (Karissa Hobbs)":'Karissa_Hobbs_-_Lets_Go_Fishin.ogg',
 'Dance of the Sugar Plum Fairy (Kevin MacLeod)':'Kevin_MacLeod_-_P_I_Tchaikovsky_Dance_of_the_Sugar_Plum_Fairy.ogg',
 'Vibe Ace (Kevin MacLeod)':'Kevin_MacLeod_-_Vibe_Ace.ogg',
 'Choice (Admiral Bob)':'admiralbob77_-_Choice_-_Drum-bass.ogg',
 'Jesu geh voran, versi MIDI (Drese)':'drese-midi.ogg'}
NEG={ # di luar katalog, kontrol negatif
 'Jesu geh voran, rekaman ulang trompet (cover)':'drese-tempo.ogg',
 'Nyanyian paus bungkuk':'glacier-bay-humpback.ogg','Suara anjing':'pibble.ogg','Snare drum dipercepat':'snare-accelerate.ogg',
 'Ucapan LibriSpeech 1':'198-209-0000.ogg','Ucapan LibriSpeech 2':'3436-172162-0000.ogg','Ucapan LibriSpeech 3':'5703-47212-0000.ogg'}
def load(f,codec=None):
    cmd=['ffmpeg','-v','error','-i',A+f]
    if codec: # simulasi distribusi digital: kodek lossy lalu decode
        mp=subprocess.run(cmd+['-ac','1','-ar','44100','-b:a',codec,'-f','mp3','-'],capture_output=True).stdout
        cmd=['ffmpeg','-v','error','-i','-']
        return np.frombuffer(subprocess.run(cmd+['-ac','1','-ar',str(SR),'-f','f32le','-'],input=mp,capture_output=True).stdout,dtype=np.float32).copy()
    return np.frombuffer(subprocess.run(cmd+['-ac','1','-ar',str(SR),'-f','f32le','-'],capture_output=True).stdout,dtype=np.float32).copy()
WIN=0.5-0.5*np.cos(2*np.pi*np.arange(N)/(N-1))
BANDS=[(10,30),(30,60),(60,100),(100,160),(160,255)]
def peaks(x):
    nf=(len(x)-N)//HOP+1
    if nf<2: return []
    fr=np.lib.stride_tricks.as_strided(x,(nf,N),(x.strides[0]*HOP,x.strides[0]))*WIN
    S=np.log(1e-6+np.abs(np.fft.rfft(fr,axis=1))[:,:N//2]**2)
    P=[]
    for a,b in BANDS:
        k=np.argmax(S[:,a:b],axis=1)+a; v=S[np.arange(nf),k]
        P+= [(t,int(k[t]),float(v[t])) for t in range(nf)]
    mean=np.mean([p[2] for p in P]); P=[p for p in P if p[2]>mean]
    P.sort(key=lambda p:(p[0],p[1])); return P
def hashes(P):
    H=[]
    for i in range(len(P)):
        c=0
        for j in range(i+1,len(P)):
            if c>=5: break
            dt=P[j][0]-P[i][0]
            if dt<1: continue
            if dt>24: break
            H.append(((P[i][1],P[j][1],dt),P[i][0])); c+=1
    return H
IDX=defaultdict(list); names=list(KAT)
for i,n in enumerate(names):
    for h,t in hashes(peaks(load(KAT[n]))): IDX[h].append((i,t))
def match(q):
    H=hashes(peaks(q)); votes=defaultdict(int)
    for h,t in H:
        for i,t2 in IDX.get(h,()): votes[(i,t2-t)]+=1
    best=np.zeros(len(names))
    for (i,o),v in votes.items(): best[i]=max(best[i],v)
    sc=best/max(1,len(H)); o=np.argsort(-sc); return int(o[0]),float(sc[o[0]]),float(sc[o[1]])
rng=np.random.default_rng(2026)
def addnoise(q,snr):
    if snr is None: return q
    p=np.mean(q**2)+1e-12; return q+rng.normal(0,math.sqrt(p/10**(snr/10)),len(q)).astype(np.float32)
CACHE={}
def src(f,codec):
    k=(f,codec)
    if k not in CACHE: CACHE[k]=load(f,codec)
    return CACHE[k]
KOND=[('Bersih, 6 detik',6,None,None),('MP3 64 kbps, 6 detik',6,None,'64k'),('MP3 64 kbps + derau 10 dB, 6 detik',6,10,'64k'),
      ('MP3 64 kbps + derau 5 dB, 6 detik',6,5,'64k'),('MP3 64 kbps + derau 0 dB, 6 detik',6,0,'64k'),
      ('MP3 64 kbps + derau 5 dB, 3 detik',3,5,'64k'),('MP3 64 kbps + derau 5 dB, 10 detik',10,5,'64k')]
REP=10; rows=[]
for nm,L,snr,cod in KOND:
    for i,n in enumerate(names):
        x=src(KAT[n],cod)
        for r in range(REP):
            st=int(rng.integers(0,len(x)-SR*L)); q=addnoise(x[st:st+SR*L],snr)
            top,s1,s2=match(q); rows.append(dict(kond=nm,jenis='positif',sumber=n,benar=int(top==i),skor=s1,skor2=s2))
    for n,f in NEG.items():
        x=src(f,cod); L2=min(L,len(x)/SR-0.2)
        for r in range(REP):
            st=int(rng.integers(0,max(1,len(x)-int(SR*L2)))); q=addnoise(x[st:st+int(SR*L2)],snr)
            top,s1,s2=match(q); rows.append(dict(kond=nm,jenis='negatif',sumber=n,benar=0,skor=s1,skor2=s2))
    print(nm,'selesai',flush=True)
json.dump(dict(katalog=names,negatif=list(NEG),rows=rows,rep=REP,seed=2026),open('hasil_uji_audio.json','w'),ensure_ascii=False)
