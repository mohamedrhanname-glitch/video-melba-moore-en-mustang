import numpy as np, wave, sys
SR=48000; T=15.08; N=int(SR*T); rng=np.random.default_rng(7)
B=60/96; S=B/4; T0=0.5-4*B   # downbeats at .5, 3, 5.5, 8, 10.5, 13
f=lambda m:440*2**((m-69)/12)
def lp(x,fc):            # FFT low-pass, 4th-order-like slope
    n=len(x)*2; X=np.fft.rfft(x,n); w=np.fft.rfftfreq(n,1/SR)
    return np.fft.irfft(X/np.sqrt(1+(w/fc)**6),n)[:len(x)]
def hp(x,fc): return x-lp(x,fc)
bus={k:np.zeros((N,2)) for k in('drum','bass','keys','pad','gtr')}
def put(b,t,x,g=1,pan=0):
    i=int(round(t*SR))
    if i<0: x=x[-i:]; i=0
    x=x[:max(0,N-i)]
    a=(pan+1)*np.pi/4
    bus[b][i:i+len(x),0]+=x*g*np.cos(a)*1.414; bus[b][i:i+len(x),1]+=x*g*np.sin(a)*1.414
def env(n,a,r):
    e=np.ones(n); A=max(1,int(a*SR)); Q=min(n,int(r*SR)); e[:A]=np.linspace(0,1,A); e[-Q:]*=np.linspace(1,0,Q)**1.5; return e
def saw(fr,t):
    return sum(np.sin(2*np.pi*fr*k*t)/k for k in range(1,min(24,int(9000/fr))+1))*.6
def kick():
    t=np.arange(int(.32*SR))/SR; ph=2*np.pi*(48*t+ 90*.03*(1-np.exp(-t/.03)))
    return np.sin(ph)*np.exp(-t/.11)+.15*np.exp(-t/.003)*rng.normal(size=len(t))
def clap():
    n=int(.28*SR); t=np.arange(n)/SR; x=rng.normal(size=n); e=np.exp(-t/.07)*.6
    for d in(0,.011,.022): e+=np.where(t>=d,np.exp(-(t-d)/.004),0)
    return hp(lp(x*e,6500),900)+.5*np.sin(2*np.pi*185*t)*np.exp(-t/.05)
def hat(d):
    t=np.arange(int(d*5*SR))/SR; return hp(rng.normal(size=len(t)),7000)*np.exp(-t/d)
def bass(m,d):
    t=np.arange(int(d*SR))/SR; x=saw(f(m),t); b=lp(x,330); o=lp(x,1300)
    k=np.exp(-t/.09); return np.tanh(1.3*(b*(1-k)+o*k+.5*np.sin(2*np.pi*f(m)*t)))*env(len(t),.004,.05)
def ep(m,d):
    t=np.arange(int(d*SR))/SR; w=2*np.pi*f(m)*t
    return np.sin(w+1.1*np.exp(-t/.5)*np.sin(w)+.25*np.exp(-t/.06)*np.sin(14*w))*np.exp(-t/1.6)*env(len(t),.003,.15)
def pad(m,d):
    t=np.arange(int(d*SR))/SR
    return tuple(lp(saw(f(m)*c,t)+saw(f(m)/c,t),1100)*env(len(t),.35,.5) for c in(1.003,1.0055))
def gtr(m):
    n=int(.13*SR); p=int(SR/f(m)); buf=rng.uniform(-1,1,p); o=np.empty(n)
    for i in range(n): o[i]=buf[i%p]; buf[i%p]=.49*(buf[i%p]+buf[(i+1)%p])
    return hp(o,350)*env(n,.001,.04)
# ---- G-funk: gliding synth bass, high portamento sine lead, lazy drums, G minor ----
def glide(notes,dur,gt):            # frequency curve through (start, midi) points
    n=int(dur*SR); t=np.arange(n)/SR; p=np.full(n,float(notes[0][1]))
    for (a,m),(a0,m0) in zip(notes[1:],notes): p=np.where(t>=a,m+(m0-m)*np.exp(-(t-a)/gt),p)
    return t,p
def lead(notes,dur):
    t,p=glide(notes,dur,.045); p=p+.18*np.sin(2*np.pi*5.6*t)*np.clip((t-.25)/.4,0,1)
    ph=2*np.pi*np.cumsum(f(p))/SR
    return (np.sin(ph)+.22*np.sin(2*ph)+.10*np.sin(3*ph))*env(len(t),.02,.12)
def moog(notes,dur):
    t,p=glide(notes,dur,.03); ph=2*np.pi*np.cumsum(f(p))/SR
    x=sum(np.sin(k*ph)/k for k in range(1,16))*.6; a=np.exp(-t/.16)
    return np.tanh(1.7*(lp(x,260)*(1-a)+lp(x,950)*a+.55*np.sin(ph)))*env(len(t),.005,.05)
K,C=kick(),clap()
ch=[(31,[58,62,65,69]),(31,[58,62,65,69]),(36,[58,62,64,67]),(31,[58,62,65,69]),(27,[58,62,65,67]),(38,[57,60,65,66]),(31,[58,62,65,69])]
LAZY=.014
for b,(r,v) in enumerate(ch):
    r+=12
    t0=T0+b*4*B; at=lambda s:t0+s*S+(.2*S if s%2 else 0)
    if b==6:
        put('drum',t0,K,1); put('drum',t0,C,.35); put('bass',t0,moog([(0,r+7),(.02,r)],1.8),.85)
        for i,m in enumerate(v): put('keys',t0+i*.02,ep(m,2),.2,(-.4,.4,-.2,.2)[i])
    else:
        for s,g in[(0,1),(3,.6),(8,.95),(11,.7)]: put('drum',at(s),K,g)
        for s in(4,12): put('drum',at(s)+LAZY,C,.62)
        for s in range(0,16,2): put('drum',at(s)+LAZY/2,hat(.028 if s!=14 else .12),.15 if s%4==0 else .1,.25)
        for s in(7,15): put('drum',at(s),hat(.02),.06,.25)
        put('bass',at(0),moog([(0,r)],2.7*S),.85); put('bass',at(3),moog([(0,r),(S,r+12)],2.2*S),.7)
        put('bass',at(6),moog([(0,r+10)],1.3*S),.65); put('bass',at(8),moog([(0,r)],2.6*S),.85)
        put('bass',at(11),moog([(0,r+5),(S,r+7)],2.4*S),.7); put('bass',at(14),moog([(0,r+10),(S*.9,r+12)],1.8*S),.65)
        for i,m in enumerate(v): put('keys',at(2)+i*.007,ep(m,5*S),.15,(-.4,.4,-.2,.2)[i]); put('keys',at(10)+i*.007,ep(m,4*S),.13,(-.4,.4,-.2,.2)[i])
        for s,i in[(5,2),(6,3),(13,1),(15,2)]: put('gtr',at(s),gtr(v[i]),.17,-.55)
    for m in v:
        for c,x in enumerate(pad(m,2.0 if b==6 else 4*B+.35)):
            i=int(round(t0*SR)); y=x[max(0,-i):]; j=max(0,i); y=y[:N-j]; bus['pad'][j:j+len(y),c]+=y*.028
s_=lambda x:x*S
ld=np.zeros(N)
def L(t,notes,d,g=.2):
    x=lead([(s_(a),m) for a,m in notes],s_(d)); i=int(t*SR); x=x[:N-i]; ld[i:i+len(x)]+=x*g
L(3.0+s_(2),[(0,81),(2,86),(5,84),(7,82)],12)            # face on screen
L(5.5+s_(4),[(0,79),(1,82),(4,81),(6,76)],10)
L(8.0,[(0,86),(3,89),(5,86),(8,84),(11,81)],14,.22)      # profile
L(10.5+s_(2),[(0,82),(3,81),(6,78),(9,79)],8)
L(13.0,[(0,81),(2,86)],10,.2)
e=int(3*S*SR); echo=np.zeros(N); echo[e:]+=.28*ld[:-e]; echo[2*e:]+=.11*ld[:-2*e]
tt=np.arange(N)/SR; duck=np.ones(N)
for b in range(7):
    for s in(0,8):
        k=T0+(b*16+s)*S; duck=np.minimum(duck,np.where(tt>=k,1-.3*np.exp(-(tt-k)/.09),1))
mix=bus['drum']*.7+(bus['bass']*.27+bus['pad']+bus['keys']*.95)*duck[:,None]+bus['gtr']*1.2
mix+=(ld*1.35)[:,None]+np.stack([echo*.5,echo*1.1],1)
n=int(.9*SR); ir=np.stack([lp(rng.normal(size=n),4500)*np.exp(-np.arange(n)/SR/.24) for _ in(0,1)],1); ir/=np.sqrt((ir**2).sum(0))
snd=bus['drum']*.12+bus['keys']*.35+bus['gtr']*.4+ld[:,None]*.35; M=2**int(np.ceil(np.log2(N+n)))
mix+=.28*np.fft.irfft(np.fft.rfft(snd,M,axis=0)*np.fft.rfft(ir,M,axis=0),M,axis=0)[:N]
rad=np.tanh(2*hp(lp(mix.mean(1),2200),380))[:,None]*.35
x=np.clip((tt-1.5)/1.3,0,1); x=(x*x*(3-2*x))[:,None]; mix=rad*np.cos(x*np.pi/2)+mix*np.sin(x*np.pi/2)
eng=lp(rng.normal(size=N),130)*(1+.4*np.sin(2*np.pi*27*tt)); wind=lp(hp(rng.normal(size=N),200),900)
mix=mix/np.abs(mix).max()*1.25+(eng/eng.std()*.012+wind/wind.std()*.006)[:,None]
mix=np.tanh(mix)*np.clip((T-.03-tt)/.9,0,1)[:,None]*np.clip(tt/.05,0,1)[:,None]; mix*=.86/np.abs(mix).max()
w=wave.open(sys.argv[1],'wb'); w.setnchannels(2); w.setsampwidth(2); w.setframerate(SR); w.writeframes((mix*32767).astype('<i2').tobytes()); w.close()
db=lambda a:round(20*np.log10(np.std(a[3*SR:13*SR])+1e-9),1); print({k:db(v) for k,v in bus.items()},'lead',db(ld))
