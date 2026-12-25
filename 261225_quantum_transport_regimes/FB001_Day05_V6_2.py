"""FB-001 Day05 V6.2: coherent planar superlattice, full 3D spectral wavepacket."""
import os
os.environ['OPENBLAS_NUM_THREADS']='2'
os.environ['OMP_NUM_THREADS']='2'
import numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path
from scipy.optimize import brentq
from scipy.sparse import diags,eye
from scipy.sparse.linalg import splu
from scipy.special import jv
import json,subprocess,base64,html
O=Path('results');O.mkdir(exist_ok=True)
A=.0380998212; hb=.6582119569;m=.067;mb=.15;V=1.355;b=2.3;w=5.;a=b+w
Ns=[1,10,20,50,100]; movieN=[1,10,20]; cases={'Allowed':1.80133125,'Stop band':1.9,'Sub-barrier':1.0913632235830497}
L=320.; sigperp=10.; sigx=70.;x0=-350.;ky=np.arange(-12,13)*2*np.pi/L
weights=np.outer(np.exp(-sigperp**2*ky**2),np.exp(-sigperp**2*ky**2)).ravel();weights/=np.linalg.norm(weights)
lams=(ky[:,None]**2+ky[None,:]**2).ravel();vals,inv=np.unique(np.round(lams,13),return_inverse=True);Wg=np.bincount(inv,weights=weights**2)
plt.rcParams.update({'font.size':10,'xtick.direction':'in','ytick.direction':'in','svg.fonttype':'none','axes.spines.top':True,'axes.spines.right':True})
def configure_ffmpeg():
    """Resolve and test one encoder for both MP4 and GIF, before simulation."""
    import shutil
    candidates = [os.environ.get('IMAGEIO_FFMPEG_EXE'), shutil.which('ffmpeg')]
    try:
        import imageio_ffmpeg
        candidates.append(imageio_ffmpeg.get_ffmpeg_exe())
    except (ImportError, RuntimeError):
        pass
    for candidate in filter(None, candidates):
        try:
            exe = shutil.which(candidate) or str(Path(candidate).resolve())
            result = subprocess.run([exe, '-hide_banner', '-encoders'], capture_output=True, text=True, timeout=20, check=True)
            if 'libx264' not in result.stdout or ' gif ' not in result.stdout:
                continue
            matplotlib.rcParams['animation.ffmpeg_path'] = exe
            os.environ['IMAGEIO_FFMPEG_EXE'] = exe
            print('FFmpeg ready:', exe, flush=True)
            return exe
        except (OSError, subprocess.SubprocessError):
            continue
    raise RuntimeError('FFmpeg with libx264 and GIF support unavailable. Run %pip install -U imageio-ffmpeg in this notebook, then retry.')

def save(fig,name):
    fig.tight_layout();fig.savefig(O/(name+'.png'),dpi=400);fig.savefig(O/(name+'.svg'));plt.close(fig)
def interface(y,z):
    return (y-z)/(y+z),2*z/(y+z),2*y/(y+z),(z-y)/(y+z)
def cascade(S,Q):
    r,u,t,s=S;R,U,T,Sr=Q;d=1-s*R
    return r+u*R*t/d,u*U/d,T*t/d,Sr+T*s*U/d
def prop(k,L):
    p=np.exp(1j*k*L);return 0,p,p,0
def block(k,q):
    y=k/m;z=q/mb
    return cascade(cascade(interface(y,z),prop(q,b)),interface(z,y))
def kq(E,l=0):
    return np.sqrt(E*m/A+0j),np.sqrt((E+A*l/m-V-A*l/mb)*mb/A+1e-24j)
def characteristic(E,l=0):
    k,q=kq(E,l);r=(k/m)/(q/mb)
    return (np.cos(q*b)*np.cos(k*w)-.5*(r+1/r)*np.sin(q*b)*np.sin(k*w)).real,abs(.5*(r-1/r)*np.sin(q*b))**2
def scattering(E,l=0,ns=Ns):
    k,q=kq(E,l);B=block(k,q);S=B;ans={}
    for n in range(1,max(ns)+1):
        if n in ns:ans[n]=(abs(S[2])**2,abs(S[0])**2)
        S=cascade(cascade(S,prop(k,w)),B)
    return ans
def analytic(E,l=0,ns=Ns):
    C,D=characteristic(E,l)
    c=np.abs(np.asarray(C,dtype=float)); D=np.asarray(D,dtype=float)
    allowed=c<=1; theta=np.arccos(np.minimum(c,1)); eta=np.arccosh(np.maximum(c,1))
    # log(sinh(x)) without overflow, including the band-edge limit.
    def log_sinh(x):
        with np.errstate(divide='ignore'):
            return x+np.log(-np.expm1(-2*x))-np.log(2.)
    out={}
    with np.errstate(divide='ignore',invalid='ignore',under='ignore'):
        logD=np.log(D)
        for n in ns:
            ua=n*np.sinc(n*theta/np.pi)/np.sinc(theta/np.pi)
            safe_eta=np.where(eta>0,eta,1.)
            lu_stop=log_sinh(n*safe_eta)-log_sinh(safe_eta)
            lu=np.where(allowed,np.log(np.abs(ua)),lu_stop)
            logterm=np.where(D==0,-np.inf,logD+2*lu)
            out[n]=np.exp(-np.logaddexp(0.,logterm))
    return out
def roots_and_grid():
    bands=[(.116,.120),(.475,.490),(1.06,1.125),(1.59,1.88)]
    points=[np.linspace(.005,2,24001)];records=[];zoom=[]
    for lo,hi in bands:
        for n in Ns[1:]:
            for j in range(1,n):
                target=np.cos(j*np.pi/n)
                f=lambda e:float(characteristic(e)[0]-target)
                e=brentq(f,lo,hi,xtol=1e-15)
                c,d=characteristic(e);der=(characteristic(e+1e-8)[0]-characteristic(e-1e-8)[0])/2e-8
                width=2*(1-target**2)/(n*abs(der)*np.sqrt(d))
                # sample densely on each local FWHM scale; independent root is retained exactly
                xx=e+np.linspace(-5,5,101)*width
                points.append(xx[(xx>=lo)&(xx<=hi)])
                records.append((lo,n,j,e,width))
                if n==100 and j==50:zoom.append((e,width))
    grid=np.unique(np.concatenate(points));T=scattering(grid);Q=analytic(grid)
    err={str(n):float(np.max(abs(T[n][0]-Q[n]))) for n in Ns}
    flux={str(n):float(np.max(abs(sum(T[n])-1))) for n in Ns}
    np.savez_compressed(O/'adaptive_spectra.npz',E=grid,T=np.array([T[n][0] for n in Ns]),bloch=characteristic(grid)[0],resonances=np.array(records))
    fig,axs=plt.subplots(2,2,figsize=(8,5.8));colors=['#3d4147','#4682b4','#16876b','#be8152','#ad3f48']
    for ax,(lo,hi) in zip(axs.ravel(),bands):
        ix=(grid>=lo)&(grid<=hi)
        # Lines in physical energy order; adaptive point density resolves peaks.
        for n,col in zip(Ns,colors):ax.plot(grid[ix],T[n][0][ix],lw=.65,color=col,label=f'N={n}')
        ax.set(xlim=(lo,hi),ylim=(0,1.03),xlabel='Energy (eV)',ylabel='Transmission')
    axs[0,0].legend(ncol=2,fontsize=7);save(fig,'V6_adaptive_transmission')
    fig,axs=plt.subplots(2,2,figsize=(8,5.6))
    for ax,(e,wd) in zip(axs.ravel(),zoom):
        z=np.linspace(-5,5,1001)*wd;v=analytic(e+z,ns=[100])[100]
        ax.plot(z*1e6,v,color='#28578a');ax.axhline(.5,color='gray',ls=':',lw=.7)
        ax.set(xlabel=r'$E-E_r$ ($\mu$eV)',ylabel='Transmission',title=f'{e:.9f} eV',ylim=(0,1.04))
    save(fig,'V6_resonance_zoom')
    peakerr=max(abs(float(analytic(np.array([r[3]]),ns=[r[1]])[r[1]][0])-1) for r in records)
    return {'grid_points':len(grid),'root_count':len(records),'analytic_max_abs':err,'flux_max_abs':flux,'analytic_resonant_peak_error':peakerr,'widths_eV':[float(v[1]) for v in zoom]}
def quadrature(ec,nk):
    k0=np.sqrt(ec*m/A);sigk=1/(2*sigx)
    k=np.linspace(k0-8*sigk,k0+8*sigk,nk);dk=k[1]-k[0];pk=np.exp(-.5*((k-k0)/sigk)**2);pk/=pk.sum()*dk
    return k,pk,dk
def packet_T(ec,nk):
    k,pk,dk=quadrature(ec,nk);out=np.zeros((len(Ns),2))
    for l,g in zip(vals,Wg):
        for j,n in enumerate(Ns):
            kk,pp,dd=adaptive_k(ec,n,l,nk)
            ss=scattering(A*kk*kk/m,l,ns=[n])[n]
            out[j]+=g*np.array([np.dot(pp*dd,ss[0]),np.dot(pp*dd,ss[1])])
    return out
def states(n,k,l,x):
    q=kq(A*k*k/m,l)[1];B=block(k,q);r,t=B[0],B[2];p=np.exp(1j*k*w)
    R=np.zeros((n+1,len(k)),complex)
    for i in range(n-1,-1,-1):R[i]=r+t*t*p*p*R[i+1]/(1-r*p*p*R[i+1])
    u=np.empty((len(x),len(k)),complex);left=x<0
    u[left]=np.exp(1j*x[left,None]*k)+R[0]*np.exp(-1j*x[left,None]*k)
    inc=np.ones(len(k),complex)
    for i in range(n):
        lo=i*a;hi=lo+b;f=(x>=lo)&(x<hi);out=t*inc/(1-r*p*p*R[i+1]);back=p*p*R[i+1]*out
        d=x[f,None]-hi;u[f]=(out+back)*np.cos(q*d)+1j*k/m*mb*(out-back)*np.sin(q*d)/q
        if i<n-1:
            f=(x>=hi)&(x<(i+1)*a);d=x[f,None]-hi;u[f]=out*np.exp(1j*k*d)+back*np.exp(-1j*k*d);inc=p*out
        else:
            f=x>=hi;u[f]=out*np.exp(1j*k*(x[f,None]-hi))
    return u
def fields(n,ec,nk,x,t):
    k,pk,dk=quadrature(ec,nk);amp=np.sqrt(pk)*np.exp(-1j*k*x0)*dk/np.sqrt(2*np.pi)
    ff=np.empty((len(t),len(x),len(vals)),np.complex128)
    for j,l in enumerate(vals):
        ph=np.exp(-1j*(A*k*k/m+A*l/m)*t[:,None]/hb)*amp
        # memory bounded x blocks; exact scattering eigenfunctions
        for lo in range(0,len(x),600):ff[:,lo:lo+600,j]=ph@states(n,k,l,x[lo:lo+600]).T
    return ff
def make_data():
    validation={'stationary':roots_and_grid(),'packet':{},'dynamics':{}}
    results={}
    for case,ec in cases.items():
        tr0=packet_T(ec,16001);tr1=packet_T(ec,32001)
        validation['packet'][case]={'E_eV':ec,'N':Ns,'T':tr1[:,0].tolist(),'R':tr1[:,1].tolist(),'refinement_max_abs':float(np.max(abs(tr0-tr1))),'flux_max_abs':float(np.max(abs(tr1.sum(1)-1)))}
        results[case]=tr1[:,0]
        print(case,'T',tr1[:,0],flush=True)
        for n in movieN:
            hi=(n-1)*a+b;vel=2*A*np.sqrt(ec*m/A)/(m*hb)
            x=np.arange(-3200,4*hi+3204,.5);t=np.linspace(0,(350+hi+350)/vel,25)
            nk=1601 if case=='Sub-barrier' else 801
            F=fields(n,ec,nk,x,t)
            # independent momentum refinement on sparse physical samples
            sample=fields(n,ec,2*nk-1,x[::32],t[::6])
            field_err=float(np.max(abs(sample-F[::6,::32]))/np.max(abs(sample)))
            rho=abs(F)**2@Wg;dx=x[1]-x[0]
            region=np.stack([rho[:,x<0].sum(1)*dx,rho[:,(x>=0)&(x<hi)].sum(1)*dx,rho[:,x>=hi].sum(1)*dx],axis=1)
            mass=region.sum(1)
            validation['dynamics'][f'{case}_{n}']={'nk':nk,'field_sample_relative_max':field_err,'initial_mass':float(mass[0]),'min_visible_mass':float(mass.min()),'max_visible_mass':float(mass.max()),'max_right_region':float(region[:,2].max()),'end_inside':float(region[-1,1]),'end_right':float(region[-1,2]),'end_time_fs':float(t[-1])}
            np.savez_compressed(O/f'{case.replace(" ","_")}_N{n}.npz',x=x,t=t,F=F.astype('complex64'),region=region,ky=ky,weights=weights,inv=inv)
            print('Dynamics',case,n,validation['dynamics'][f'{case}_{n}'],flush=True)
        (O/'validation.json').write_text(json.dumps(validation,indent=2))
    fig,ax=plt.subplots(figsize=(6,3.8))
    for case,T in results.items():ax.plot(Ns,T,'-o',label=case)
    ax.set(xlabel='Number of barriers',ylabel='Asymptotic packet transmission',ylim=(0,1.03));ax.legend();save(fig,'V6_packet_transmission')
    fig,axs=plt.subplots(3,3,figsize=(10,7))
    for i,case in enumerate(cases):
        for j,n in enumerate(movieN):
            d=np.load(O/f'{case.replace(" ","_")}_N{n}.npz');ax=axs[i,j]
            for h,label in enumerate(['Left','Stack','Right']):ax.plot(d['t'],d['region'][:,h],label=label,lw=1)
            ax.set(xlabel='Time (fs)',ylabel='Probability',ylim=(0,1.02),title=f'{case}, N={n}')
    axs[0,0].legend(fontsize=7);save(fig,'V6_regional_probability')
    return validation
def crosscheck(ec,dt,variable=True,dx=.1,tf=18.):
    """Independent FD CN vs Strang split with identical discrete Hamiltonian.
    Variable mass: Chebyshev kinetic exponential. Constant mass: FFT kinetic exponential.
    Short interaction test, not a full-packet/open-continuum test."""
    from scipy.sparse import lil_matrix
    from scipy.fft import fft,ifft,fftfreq
    # periodic domain: negligible boundary probability for this 18 fs test
    x=np.arange(-100,100,dx);f=(x>=0)&(x<b);mm=np.where(f,mb,m) if variable else np.full(len(x),m)
    c=2*A/(mm+np.roll(mm,-1))/dx**2;d=c+np.roll(c,1)
    K=diags([-c[:-1],d,-c[:-1]],[-1,0,1],format='lil');K[0,-1]=K[-1,0]=-c[-1];K=K.tocsc();I=eye(len(x),format='csc')
    l=vals if variable else np.array([0.])
    P=V*f[:,None]+A*l[None,:]/mm[:,None]
    H=[K+diags(P[:,j],format='csc') for j in range(len(l))]
    lu=[splu(I+1j*dt/(2*hb)*h) for h in H];rhs=[I-1j*dt/(2*hb)*h for h in H]
    p=np.exp(-(x+12)**2/(4*3**2)+1j*np.sqrt(ec*m/A)*x);p/=np.linalg.norm(p);U=np.tile(p[:,None],(1,len(l)));S=U.copy()
    phase=np.exp(-1j*dt*P/(2*hb))
    if variable:
        scale=max(d);Q=K/scale-I;z=scale*dt/hb
        order=next(j for j in range(max(5,int(z)+1),100) if abs(jv(j,z))<1e-15 and abs(jv(j+1,z))<1e-15)
        coeff=np.array([jv(0,z)]+[2*(-1j)**j*jv(j,z) for j in range(1,order+1)])
        def split(p):
            p0=p;p1=Q@p;out=coeff[0]*p0+coeff[1]*p1
            for j in range(2,len(coeff)):
                p2=2*(Q@p1)-p0;out+=coeff[j]*p2;p0,p1=p1,p2
            return out*np.exp(-1j*z)
    else:
        eig=2*A/m/dx**2*(1-np.cos(2*np.pi*fftfreq(len(x))))
        kp=np.exp(-1j*dt*eig[:,None]/hb)
        def split(p):return ifft(kp*fft(p,axis=0),axis=0)
    err=reg=norm=0.
    for i in range(round(tf/dt)):
        for j in range(len(l)):U[:,j]=lu[j].solve(rhs[j]@U[:,j])
        S=phase*split(phase*S)
        if i%max(1,round(.5/dt))==0 or i==round(tf/dt)-1:
            p=abs(U)**2;q=abs(S)**2
            err=max(err,float(np.max(np.sum(abs(p-q),axis=0))))
            norm=max(norm,float(np.max(abs(p.sum(0)-1))),float(np.max(abs(q.sum(0)-1))))
            for sel in [x<0,(x>=0)&(x<b),x>=b]:reg=max(reg,float(np.max(abs(p[sel].sum(0)-q[sel].sum(0)))))
    return {'dt_fs':dt,'dx_nm':dx,'trajectory_time_fs':tf,'density_L1_max':err,'regional_abs_max':reg,'norm_error':norm,'pass':bool(err<.001 and reg<.0002)}
def run_checks():
    checks={}
    for case,ec in cases.items():
        checks[case]={}
        for variable in [False,True]:
            label='variable_mass_CN_Chebyshev' if variable else 'constant_mass_CN_FFT_SSF'
            checks[case][label]=[crosscheck(ec,dt,variable) for dt in [.02,.01,.005,.0025]]
            print(case,label,checks[case][label][-1],flush=True)
        (O/'crosschecks.json').write_text(json.dumps(checks,indent=2))
    return checks
def render():
    ffmpeg_exe = configure_ffmpeg()
    from matplotlib.animation import FFMpegWriter
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    import vtk
    from vtk.util.numpy_support import numpy_to_vtk,vtk_to_numpy
    data={}
    for case in cases:
        for n in movieN:
            d=dict(np.load(O/f'{case.replace(" ","_")}_N{n}.npz'));data[case,n]=d
    validation=json.loads((O/'validation.json').read_text())
    yg=np.linspace(-L/2,L/2,129);U=np.exp(1j*yg[:,None]*ky[None,:])/np.sqrt(L)
    levels=[.008,.12]
    # reference density computed from the actual initial 3D packet
    def volume(d,i,cutoff=1e-12):
        mask=(d['x']>=-800)&(d['x']<=950);x=d['x'][mask];coeff=d['F'][i][mask][:,inv]*weights
        coeff=coeff.reshape(len(x),len(ky),len(ky));bound=len(weights)*np.sum(abs(coeff)**2,axis=(1,2))/L**2
        ind=np.flatnonzero(bound>cutoff)
        lo=max(0,int(ind[0])-2) if len(ind) else 0;hi=min(len(x),int(ind[-1])+3) if len(ind) else 2
        rho=abs(np.einsum('xij,yi,zj->xyz',coeff[lo:hi],U,U,optimize=True))**2
        return rho.astype('float32'),x[lo:hi]
    peak=max(float(volume(d,0)[0].max()) for d in data.values())
    def mesh(rho,x,level):
        im=vtk.vtkImageData();im.SetDimensions(*rho.shape);im.SetOrigin(float(x[0]),float(yg[0]),float(yg[0]));im.SetSpacing(.5,float(yg[1]-yg[0]),float(yg[1]-yg[0]))
        im.GetPointData().SetScalars(numpy_to_vtk(rho.ravel(order='F'),deep=True))
        c=vtk.vtkFlyingEdges3D();c.SetInputData(im);c.SetValue(0,float(peak*level));c.ComputeNormalsOff();c.Update();poly=c.GetOutput()
        if not poly.GetNumberOfPolys():return np.empty((0,3,3))
        if poly.GetNumberOfPolys()>2500:
            dec=vtk.vtkQuadricDecimation();dec.SetInputData(poly);dec.SetTargetReduction(1-2500/poly.GetNumberOfPolys());dec.Update();poly=dec.GetOutput()
        return vtk_to_numpy(poly.GetPoints().GetData())[vtk_to_numpy(poly.GetPolys().GetConnectivityArray()).reshape(-1,3)]
    fig=plt.figure(figsize=(6,7.5));gs=fig.add_gridspec(2,1,height_ratios=[1.2,1]);p=fig.add_subplot(gs[0],projection='3d');q=fig.add_subplot(gs[1])
    fig.subplots_adjust(left=.15,right=.93,top=.94,bottom=.08,hspace=.20)
    def draw(case,n,i):
        d=data[case,n];rho,x=volume(d,i,peak*levels[0]*.99);p.clear();q.clear()
        for lev,col,alpha in zip(levels,([.20,.62,.85],[.10,.29,.62]),(.28,.9)):
            tri=mesh(rho,x,lev)
            if not len(tri):continue
            scaled=tri*np.array([3.4/1750,1/160,1/160]);normal=np.cross(scaled[:,1]-scaled[:,0],scaled[:,2]-scaled[:,0]);normal/=np.maximum(np.linalg.norm(normal,axis=1,keepdims=True),1e-15)
            inten=.55+.45*abs(normal@np.array([-.3,-.5,.81]))
            face=np.column_stack((np.asarray(col)[None,:]*inten[:,None],np.full(len(tri),alpha)))
            p.add_collection3d(Poly3DCollection(tri,facecolors=face,edgecolors='none',antialiased=False))
        for j in range(n):
            xx=j*a;p.plot([xx,xx],[-80,80],[-80,-80],color='#909090',lw=.9)
        p.set(xlim=(-800,950),ylim=(-80,80),zlim=(-80,80),xlabel='x (nm)',ylabel='y (nm)',zlabel='z (nm)',title=f'{case}  |  E = {cases[case]:.3f} eV\nN = {n}  |  t = {d["t"][i]:.0f} fs')
        p.set_box_aspect((3.4,1,1));p.view_init(23,-69);p.set_yticks([-80,0,80]);p.set_zticks([-80,0,80]);p.tick_params(labelsize=8,pad=0)
        p.text2D(.02,.01,r'Camera crop; fixed isosurfaces: $\rho/\rho_0$ = 0.008, 0.12',fontsize=8,transform=p.transAxes)
        for j,(label,col) in enumerate(zip(['Left (incident + reflected)','Inside stack','Right (transmitted region)'],['#ad3f48','#16876b','#28578a'])):
            mask=d['flux_t']<=d['t'][i];q.plot(d['flux_t'][mask],d['global_region'][mask,j],color=col,lw=1.4,label=label)
        q.axvline(d['t'][i],color='gray',lw=.7,ls=':');q.set(xlabel='Time (fs)',ylabel='Global regional probability',xlim=(0,d['t'][-1]),ylim=(0,1.025));q.legend(fontsize=7,loc='upper right')
        asym=validation['packet'][case]['T'][Ns.index(n)];q.text(.02,.06,f'Asymptotic packet T = {asym*100:.2f}%',transform=q.transAxes,fontsize=9,color='#28578a')
    draw('Stop band',20,18);fig.savefig(O/'V6_3D_preview.png',dpi=400)
    writer=FFMpegWriter(fps=6,bitrate=1800,codec='libx264',extra_args=['-pix_fmt','yuv420p'])
    with writer.saving(fig,str(O/'Day05_V6_2.mp4'),dpi=180):
        for case in cases:
            for n in movieN:
                for i in range(0,len(data[case,n]['t']),2):
                    draw(case,n,i);writer.grab_frame()
                print('Rendered',case,n,flush=True)
        p.clear();p.set_axis_off();p.text2D(.13,.57,'One structure. Three regimes.',fontsize=15,transform=p.transAxes)
        q.clear()
        for case in cases:q.plot(Ns,validation['packet'][case]['T'],'-o',label=case)
        q.set(xlabel='Number of barriers',ylabel='Asymptotic packet transmission',ylim=(0,1.03));q.legend()
        for i in range(21):writer.grab_frame()
    plt.close(fig)
    subprocess.run([ffmpeg_exe,'-y','-loglevel','error','-i',str(O/'Day05_V6_2.mp4'),'-vf','fps=8,scale=480:-1',str(O/'Day05_V6_2.gif')],check=True)
    (O/'render_validation.json').write_text(json.dumps({'method':'full xyz density, fixed two VTK isosurfaces','reference_initial_peak_nm^-3':peak,'levels':levels,'grid_nm':[.5,2.5,2.5],'computed_physical_frames':sum(len(d['t']) for d in data.values()),'rendered_physical_frames':sum(len(d['t'][::2]) for d in data.values()),'movie_N':movieN,'spectrum_N':Ns,'transverse_modes':len(weights)},indent=2))
def adaptive_k(ec,n,l,nk):
    k,pk,dk=quadrature(ec,nk)
    if ec>=V or n==1:return k,pk, np.full(len(k),dk)
    emin,emax=A*k[[0,-1]]**2/m
    # Find every Chebyshev zero in the packet window using bracket scanning.
    eprobe=np.linspace(emin,emax,601);C=characteristic(eprobe,l)[0];extras=[k]
    for j in range(1,n):
        target=np.cos(j*np.pi/n);cross=np.flatnonzero((C[:-1]-target)*(C[1:]-target)<0)
        for ii in cross:
            er=brentq(lambda e:float(characteristic(e,l)[0]-target),eprobe[ii],eprobe[ii+1],xtol=1e-15)
            _,D=characteristic(er,l);der=(characteristic(er+1e-8,l)[0]-characteristic(er-1e-8,l)[0])/2e-8
            width=2*(1-target**2)/(n*abs(der)*np.sqrt(D))
            # Densely sample resonance core and wings, while retaining the baseline k grid.
            offsets=np.geomspace(.025,25,100 if nk<=1601 else 200)
            extra=er+width*np.r_[-offsets[::-1],0,offsets]
            extra=extra[(extra>emin)&(extra<emax)];extras.append(np.sqrt(extra*m/A))
    k=np.unique(np.concatenate(extras));step=np.diff(k);dk=np.r_[step[0]/2,(step[1:]+step[:-1])/2,step[-1]/2]
    pk=np.exp(-.5*((k-np.sqrt(ec*m/A))/(1/(2*sigx)))**2);pk/=pk@dk
    return k,pk,dk
def refined_fields(n,ec,nk,x,t):
    ff=np.empty((len(t),len(x),len(vals)),complex)
    for j,l in enumerate(vals):
        k,pk,dk=adaptive_k(ec,n,l,nk);amp=np.sqrt(pk)*np.exp(-1j*k*x0)*dk/np.sqrt(2*np.pi)
        ph=np.exp(-1j*(A*k*k/m+A*l/m)*t[:,None]/hb)*amp
        for lo in range(0,len(x),400):ff[:,lo:lo+400,j]=ph@states(n,k,l,x[lo:lo+400]).T
    return ff
def current_history(n,ec,nk,tmax):
    from scipy.integrate import cumulative_trapezoid
    tt=np.linspace(0,tmax,int(np.ceil(tmax))+1);J=np.zeros((len(tt),2))
    for l,g in zip(vals,Wg):
        k,pk,dk=adaptive_k(ec,n,l,nk);B=block(k,kq(A*k*k/m,l)[1]);S=B
        for j in range(1,n):S=cascade(cascade(S,prop(k,w)),B)
        r,_,tr,_=S;am=np.sqrt(pk)*np.exp(-1j*k*x0)*dk/np.sqrt(2*np.pi)
        mat=np.column_stack((1+r,1j*k*(1-r),tr,1j*k*tr))*am[:,None]
        energy=(A*k*k/m+A*l/m)/hb
        for i in range(0,len(tt),128):
            z=np.exp(-1j*tt[i:i+128,None]*energy)@mat
            J[i:i+128]+=g*(2*A/(m*hb))*np.column_stack((np.imag(z[:,0].conj()*z[:,1]),np.imag(z[:,2].conj()*z[:,3])))
    integr=cumulative_trapezoid(J,tt,axis=0,initial=0)
    reg=np.column_stack((1-integr[:,0],integr[:,0]-integr[:,1],integr[:,1]))
    return tt,J,reg
def refine_and_flux():
    val=json.loads((O/'validation.json').read_text())
    for case,ec in cases.items():
        for n in movieN:
            path=O/f'{case.replace(" ","_")}_N{n}.npz';d=dict(np.load(path));x=d['x'];t=d['t'];nk=1601 if case=='Sub-barrier' else 801
            if case=='Sub-barrier' and n>1:
                t=np.r_[np.linspace(0,t[-1],13),np.linspace(t[-1],6000,25)[1:]]
                F=refined_fields(n,ec,nk,x,t)
                sample=refined_fields(n,ec,2*nk-1,x[::32],t[::6])
                err=float(np.max(abs(sample-F[::6,::32]))/np.max(abs(sample)))
                # If needed, use the finer field and compare again.
                if err>.002:
                    nk=3201;F=refined_fields(n,ec,nk,x,t)
                    sample=refined_fields(n,ec,6401,x[::32],t[::6])
                    err=float(np.max(abs(sample-F[::6,::32]))/np.max(abs(sample)))
                rho=abs(F)**2@Wg;hi=(n-1)*a+b;dx=x[1]-x[0]
                region=np.stack([rho[:,x<0].sum(1)*dx,rho[:,(x>=0)&(x<hi)].sum(1)*dx,rho[:,x>=hi].sum(1)*dx],axis=1)
                d.update(t=t,F=F.astype('complex64'),region=region)
                val['dynamics'][f'{case}_{n}'].update(nk=nk,adaptive_k=True,field_sample_relative_max=err,initial_mass=float(region[0].sum()),min_visible_mass=float(region.sum(1).min()),max_visible_mass=float(region.sum(1).max()),max_right_region=float(region[:,2].max()),end_inside=float(region[-1,1]),end_right=float(region[-1,2]),end_time_fs=float(t[-1]))
            tt,J,reg=current_history(n,ec,nk,float(t[-1]))
            # Independent time-integrated net flux, not the finite visualization window.
            d.update(flux_t=tt,currents=J,global_region=reg)
            sample_reg=np.column_stack([np.interp(t,tt,reg[:,j]) for j in range(3)])
            vr=d['region'];inside_err=float(np.max(abs(sample_reg[:,1]-vr[:,1])))
            val['dynamics'][f'{case}_{n}'].update(global_end_regions=reg[-1].tolist(),flux_inside_vs_density_max_abs=inside_err,field_target_pass=bool(val['dynamics'][f'{case}_{n}']['field_sample_relative_max']<.002),partial_dwell_fs=float(np.trapezoid(reg[:,1],tt)))
            np.savez_compressed(path,**d)
            (O/'validation.json').write_text(json.dumps(val,indent=2))
            print('Refined',case,n,val['dynamics'][f'{case}_{n}'],flush=True)
    fig,axs=plt.subplots(3,3,figsize=(10,7))
    for i,case in enumerate(cases):
        for j,n in enumerate(movieN):
            d=np.load(O/f'{case.replace(" ","_")}_N{n}.npz');ax=axs[i,j]
            for h,label in enumerate(['Left','Stack','Right']):ax.plot(d['flux_t'],d['global_region'][:,h],label=label,lw=1)
            ax.set(xlabel='Time (fs)',ylabel='Global probability',ylim=(0,1.02),title=f'{case}, N={n}')
    axs[0,0].legend(fontsize=7);save(fig,'V6_regional_probability')
def verify_regional_flux():
    val=json.loads((O/'validation.json').read_text())
    for case,ec in cases.items():
        for n in movieN:
            d=np.load(O/f'{case.replace(" ","_")}_N{n}.npz');hi=(n-1)*a+b;t=d['t'][::4];nk=val['dynamics'][f'{case}_{n}']['nk'];x=np.unique(np.r_[np.linspace(0,hi,int(round(hi/.1))+1),np.arange(n)*a,np.arange(n)*a+b])
            F=refined_fields(n,ec,nk,x,t);P=np.trapezoid(abs(F)**2@Wg,x,axis=1);Q=np.interp(t,d['flux_t'],d['global_region'][:,1]);err=float(np.max(abs(P-Q)))
            val['dynamics'][f'{case}_{n}'].update(fine_inside_flux_max_abs=err,spatial_flux_target_pass=bool(err<.001),fine_inside_dx_nm=.1)
            (O/'validation.json').write_text(json.dumps(val,indent=2))
            print('Fine density vs flux',case,n,err,flush=True)
    return val
NOTES="""V6.2: expanded spectral sampling and camera crop. Reported checks are limited to the tests documented below. Fixed 6 ps cap, not an adaptive stopping rule. The longitudinal spectral solution is open-domain; expanded x is a sampling window, not a numerical boundary.
FB-001 Day 05 V6.2 — One superlattice, three energy regimes
Model: coherent planar GaAs/AlAs-like effective-mass Hamiltonian (inherited parameters, not experimentally verified): 1.355 eV barriers 2.3 nm wide, 5 nm wells, m/m0=0.067/0.15. BDD interface matching; outgoing continuum states. Common Gaussian packet sigma_x=70 nm, center -350 nm; 625 Fourier components of a transverse periodic Gaussian (L=320 nm, nominal sigma_y,z=10 nm). Exact transverse separability for V(x), m(x), no extrusion or amplitude-as-position. This is not a finite disk, arbitrary lateral geometry, or isolated unbounded transverse packet. Periodic transverse wrap-around can affect long-time 3D density; global probabilities are integrated across the periodic cell. The axis aspect ratio is not equal.
The three longitudinal energies are fixed before comparison: 1.80133125 eV (allowed), 1.9 eV (stop band for the central momentum; tails can transmit), 1.09136322358 eV (sub-barrier central resonance for even stacks at normal incidence). The last is not a resonance for every transverse mode or all energies of the Gaussian. Above-barrier transmission is not sub-barrier tunneling. Results are for this ideal coherent periodic model, not real-device transmission, and not verified reproduction of Inaba 1991 or Day 4. 
Stationary: N=1,10,20,50,100; stable scattering composition versus independent Chebyshev identity. Four bands are adaptively sampled at analytic resonance roots, locally scaled by estimated linewidths (not exact fitted FWHM). The plot is not a proof that every peak in all possible energies/lateral channels is resolved. Packet T/R uses 16,001 and 32,001 longitudinal momentum nodes for convergence.
Time propagation: N=1,10,20 for each energy, frame counts vary with the time grid; the reference run reports 249 computed and 129 rendered physical frames in total. The sub-barrier N=10/20 clips use extended time to 6000 fs and adaptive momentum grids. Late frames have a larger time step, actual physical time is labeled. Global regional probabilities are inferred from integrated interface current; Left includes incident and reflected probability; Right is accumulated probability beyond the stack, not necessarily visible in the finite 3D window. The initial packet fraction across interfaces is negligible, so initial region probabilities are set to (1,0,0) for current integration. Fine-grid density inside the stack is independently integrated to check flux. Dwell values in validation.json are partial time integrals, not complete asymptotic dwell times. The 3D render uses two fixed isodensity surfaces relative to the common initial density peak, not probability boundaries. Very weak outgoing waves can fall below the outer isosurface; the regional graph is authoritative.
Solver checks: periodic identical discrete operator, separate 18 fs single-barrier short packet (narrower than video packet) at the three energies. CN vs FFT-Strang SSFM for constant mass; CN vs Chebyshev kinetic-exponential Strang split for variable mass. Tolerances L1<0.001 and region abs<0.0002; dt series 0.02,0.01,0.005,0.0025 fs, dx=0.1 nm. NOT full 6 ps CN verification or a 3D nonseparable benchmark. 3D time field sparse momentum convergence target 0.002 (relative max), independent fine inside density/current absolute target 0.001. No claim of long-time 1000 ps convergence, all six original Day4 problems resolved, or measured material accuracy. 
Software: NumPy >=2, SciPy, Matplotlib, VTK >=9, ffmpeg executable. Reference results were supplied as a completed V6.2 HTML report; independent full rerun was not performed during release packaging. Results in results/; plots PNG 400 dpi and SVG."""
def make_report():
    raw={p.stem:json.loads(p.read_text()) for p in O.glob('*.json')}
    val=raw['validation'];checks=raw['crosschecks']
    def enc(p):return base64.b64encode(p.read_bytes()).decode()
    def table(headers,rows):
        return '<table><thead><tr>'+''.join(f'<th>{x}</th>' for x in headers)+'</tr></thead><tbody>'+''.join('<tr>'+''.join(f'<td>{x}</td>' for x in r)+'</tr>' for r in rows)+'</tbody></table>'
    body='<h1>FB-001 Day 05 V6.2</h1><p>One superlattice, three energy regimes</p><h2>Integrated actual simulation</h2><video controls preload="metadata" src="data:video/mp4;base64,'+enc(O/'Day05_V6_2.mp4')+'"></video>'
    body+='<h2>Asymptotic packet transmission (%)</h2>'+table(['N',*cases],[[n,*[f'{100*val["packet"][c]["T"][j]:.4f}' for c in cases]] for j,n in enumerate(Ns)])
    body+='<h2>Validation</h2>'+table(['Energy regime','Method','Density L1','Regional abs','Pass'],[[c,k,f'{v[-1]["density_L1_max"]:.3g}',f'{v[-1]["regional_abs_max"]:.3g}',str(v[-1]["pass"])] for c,co in checks.items() for k,v in co.items()])
    body+=table(['Dynamics','Field refined relative max','Fine density/flux absolute','End inside probability','Pass'],[[k,f'{v["field_sample_relative_max"]:.3g}',f'{v["fine_inside_flux_max_abs"]:.3g}',f'{v["global_end_regions"][1]:.5f}',str(v["field_target_pass"] and v["spatial_flux_target_pass"])] for k,v in val['dynamics'].items()])
    for p in sorted(O.glob('*.png')):body+=f'<h2>{html.escape(p.stem)}</h2><img src="data:image/png;base64,{enc(p)}">'
    body+='<h2>Model, scope and limitations</h2><pre>'+html.escape(NOTES)+'</pre><h2>Raw validation</h2><pre>'+html.escape(json.dumps(raw,indent=2))+'</pre>'
    Path('FB001_Day05_V6_2_report.html').write_text('<!doctype html><meta charset=utf-8><style>body{font:15px Arial;color:#20242a;max-width:1050px;margin:32px auto;padding:20px}h2{margin-top:40px;border-bottom:1px solid #ddd;padding-bottom:8px}img,video{max-width:100%}video{max-height:85vh}table{border-collapse:collapse;display:block;overflow:auto}th,td{padding:9px;border-bottom:1px solid #ddd;text-align:right}th{background:#edf2f6}pre{white-space:pre-wrap;background:#f5f6f8;padding:15px;overflow-wrap:anywhere}</style>'+body, encoding='utf-8')
def main():
    configure_ffmpeg();make_data();run_checks();refine_and_flux();verify_regional_flux();render();make_report()

if __name__ == "__main__": main()
