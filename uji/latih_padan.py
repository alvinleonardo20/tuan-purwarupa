import numpy as np, json, re, random
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
rng=np.random.default_rng(2026); random.seed(2026)
U=json.load(open('hasil_uji_audio.json'))['rows']
POS=np.array([r['skor'] for r in U if r['jenis']=='positif' and r['benar']])
NEGA=np.array([r['skor2'] for r in U if r['jenis']=='positif']+[r['skor'] for r in U if r['jenis']=='negatif'])
# --- kemiripan teks, identik dengan purwarupa
def clean_title(a): a=a.lower(); a=re.sub(r'\(.*?\)|-.*$|remix|live|cover|version|koplo','',a); return re.sub(r'[^a-z0-9 ]','',a).strip()
def jw(a,b,raw=False):
    if not raw: a=clean_title(a); b=re.sub(r'[^a-z0-9 ]','',b.lower()).strip()
    if not a or not b: return 0.0
    if a==b: return 1.0
    md=max(len(a),len(b))//2-1; am=[0]*len(a); bm=[0]*len(b); m=0
    for i,ch in enumerate(a):
        for j in range(max(0,i-md),min(len(b),i+md+1)):
            if not bm[j] and ch==b[j]: am[i]=bm[j]=1; m+=1; break
    if not m: return 0.0
    t=0;k=0
    for i in range(len(a)):
        if am[i]:
            while not bm[k]: k+=1
            if a[i]!=b[k]: t+=1
            k+=1
    j=(m/len(a)+m/len(b)+(m-t/2)/m)/3; p=0
    while p<4 and p<len(a) and p<len(b) and a[p]==b[p]: p+=1
    return j+p*0.1*(1-j)
def name_sim(a,b):
    a=re.sub(r'[^a-z ]','',a.lower()); b=b.lower()
    ta=a.split(); tb=b.split()
    if not ta: return 0.0
    s=0
    for x in ta: s+=max((0.8 if y.startswith(x[0]) else 0) if len(x)<=2 else jw(x,y,True) for y in tb)
    return s/len(ta)
# --- katalog metadata: pola judul lagu daerah dan pop Indonesia (fiktif)
W1=['Kembang','Lintang','Udan','Tresno','Gending','Sekar','Sore','Rembulan','Watu','Kali','Angin','Seroja','Lir','Asmara','Pucuk','Layang','Sapu','Sumilir','Kidung','Getuk','Gunung','Segara','Mbok','Nyanyian','Rindu','Senja','Pelangi','Ombak','Cahaya','Langit']
W2=['Wangi','Ndalu','Ing Pasar','Ning Kali','Rina','Pinggir Desa','Alun-Alun','Kedhaton','Gunung','Biru','Sore','Tresno','Ati','Kangen','Abang','Putih','Wengi','Esuk','Sepi','Rame','di Pantai','Malam','Desa','Kota']
FN=['Sri','Bagus','Joko','Ayu','Hendro','Rahayu','Dimas','Lina','Teguh','Wening','Agus','Dewi','Bambang','Sari','Eko','Wahyu','Nur','Budi','Tri','Endang']
LN=['Lestari','Prasetyo','Waskito','Pramesti','Saputro','Ningsih','Kurniawan','Puspitasari','Santoso','Ayuningtyas','Wibowo','Rahmawati','Susanto','Handayani','Setiawan','Utami','Purnomo','Wulandari']
cat=set()
while len(cat)<400: cat.add((random.choice(W1)+' '+random.choice(W2),random.choice(FN)+' '+random.choice(LN)))
cat=list(cat)
def typo(s):
    if len(s)<4 or random.random()<0.5: return s
    i=random.randrange(1,len(s)-1); op=random.random()
    return s[:i]+s[i+1:] if op<0.33 else (s[:i]+s[i]+s[i:] if op<0.66 else s[:i]+s[i+1]+s[i]+s[i+2:])
SUF=['',' (Live)',' - Remix',' Koplo Version',' (Versi Akustik)','','']
def log_title(t): x=typo(t)+random.choice(SUF); return x.lower() if random.random()<0.3 else x
def log_artist(a):
    f,l=a.split(); r=random.random()
    return '-' if r<0.15 else (f[0]+'. '+l if r<0.35 else (l if r<0.5 else (f+' '+l[0] if r<0.6 else typo(a).lower())))
X=[];y=[]
for _ in range(1500):
    t,a=random.choice(cat); lt,la=log_title(t),log_artist(a)
    X.append([rng.choice(POS),jw(lt,t),name_sim(la,a)]); y.append(1)
    # kandidat salah: dua calon terdekat secara judul + satu acak
    others=sorted((c for c in random.sample(cat,60) if c!=(t,a)),key=lambda c:-jw(lt,c[0]))[:2]+[random.choice(cat)]
    for c in others: X.append([rng.choice(NEGA),jw(lt,c[0]),name_sim(la,c[1])]); y.append(0)
X=np.array(X);y=np.array(y)
def wil(k,n,z=1.96):
    if n==0: return (0,0)
    p=k/n;den=1+z*z/n;c=(p+z*z/(2*n))/den;h=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/den;return (round(c-h,3),round(c+h,3))
TH=np.round(np.arange(0.5,0.991,0.05),2)
skf=StratifiedKFold(5,shuffle=True,random_state=2026); agg={t:[0,0,0] for t in TH}  # tp,fp,fn
for tr,te in skf.split(X,y):
    m=LogisticRegression().fit(X[tr],y[tr]); p=m.predict_proba(X[te])[:,1]
    for t in TH:
        pr=p>=t; agg[t][0]+=int((pr&(y[te]==1)).sum()); agg[t][1]+=int((pr&(y[te]==0)).sum()); agg[t][2]+=int((~pr&(y[te]==1)).sum())
tab=[]
for t in TH:
    tp,fp,fn=agg[t]; tab.append(dict(ambang=float(t),presisi=round(tp/(tp+fp),4),presisi_ci=wil(tp,tp+fp),recall=round(tp/(tp+fn),4),recall_ci=wil(tp,tp+fn),fp=fp,tp=tp,fn=fn))
best=[r for r in tab if r['presisi']>=0.99][0]
m=LogisticRegression().fit(X,y)
# ablasi: tanpa audio, hanya metadata (cara pencocokan teks saat ini)
abl=[]
for nm,cols in [('Metadata saja (judul dan artis)',[1,2]),('Audio saja',[0]),('Audio dan metadata (TUAN-Padan)',[0,1,2])]:
    tp=fp=fn=0
    for tr,te in skf.split(X,y):
        mm=LogisticRegression().fit(X[tr][:,cols],y[tr]); pr=mm.predict_proba(X[te][:,cols])[:,1]>=best['ambang']
        tp+=int((pr&(y[te]==1)).sum()); fp+=int((pr&(y[te]==0)).sum()); fn+=int((~pr&(y[te]==1)).sum())
    abl.append(dict(model=nm,presisi=round(tp/max(1,tp+fp),4),recall=round(tp/(tp+fn),4),fp=fp))
out=dict(w=m.coef_[0].round(4).tolist(),b=round(float(m.intercept_[0]),4),ambang=best['ambang'],presisi=best['presisi'],recall=best['recall'],
 presisi_ci=best['presisi_ci'],recall_ci=best['recall_ci'],tabel=tab,ablasi=abl,n_pasangan=int(len(y)),n_pos=int(y.sum()),n_neg=int((1-y).sum()),
 n_katalog_meta=len(cat),n_audio_pos=int(len(POS)),n_audio_neg=int(len(NEGA)),cv='5-fold stratified, seed 2026')
json.dump(out,open('model_padan.json','w'),indent=1,ensure_ascii=False)
print(json.dumps({k:out[k] for k in ['w','b','ambang','presisi','presisi_ci','recall','recall_ci','ablasi','n_pasangan']},ensure_ascii=False,indent=0))
for r in tab: print(r['ambang'],r['presisi'],r['recall'],r['fp'])
