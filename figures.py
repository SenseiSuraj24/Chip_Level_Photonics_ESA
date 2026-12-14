"""Publication figures. File numbering follows the manuscript's include names:

    pub/fig1 -> paper Fig. 1    pub/fig2 -> paper Fig. 2    pub/fig3 -> paper Fig. 5
    pub/fig4 -> paper Fig. 6    pub/fig5 -> paper Fig. 3    pub/fig6 -> paper Fig. 4

Plotting code is AI-assisted, as disclosed in the paper. Needs the results of the earlier stages.
"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle, Circle, FancyArrowPatch

from gmi import FIGURES, grover, load_json, power_and_slope, s_eff
from mmi import L_FOLD, MMI, MMI_PHASE, WACC_FOLD, folded_design_coin, nominal_U4

BL,VR,GR,OR,GY='#0072B2','#D55E00','#009E73','#E69F00','#555555'
MAIN_STYLE={'font.family':'serif','font.serif':['STIX Two Text','STIXGeneral','DejaVu Serif'],'mathtext.fontset':'stix',
 'font.size':9,'axes.labelsize':9.5,'axes.titlesize':9.5,'xtick.labelsize':8.5,'ytick.labelsize':8.5,'legend.fontsize':8.2,
 'axes.linewidth':.6,'xtick.direction':'in','ytick.direction':'in','xtick.top':True,'ytick.right':True,'xtick.major.width':.6,'ytick.major.width':.6,
 'xtick.minor.width':.4,'ytick.minor.width':.4,'lines.linewidth':1.2,'axes.grid':True,'grid.color':'#cccccc','grid.linewidth':.4,'grid.alpha':.8,
 'legend.frameon':False,'savefig.dpi':300,'pdf.fonttype':42}
MATRIX_STYLE={'font.family':'serif','font.serif':['STIX Two Text','STIXGeneral','DejaVu Serif'],'mathtext.fontset':'stix','font.size':9,
 'axes.labelsize':9.5,'axes.titlesize':9,'xtick.labelsize':8.5,'ytick.labelsize':8.5,'axes.linewidth':.6,'savefig.dpi':300,'pdf.fonttype':42,'legend.frameon':False}


def _save(fig,name):
    FIGURES.mkdir(exist_ok=True)
    fig.savefig(FIGURES/(name+'.pdf')); fig.savefig(FIGURES/(name+'.png'),dpi=110); plt.close(fig)


def _lossless_fisher(p1,p2):
    P,dP=power_and_slope(grover(),p1,p2,rho=1.0)
    return (dP**2/P).sum()


# helpers for schematics
def lab(ax,t): ax.text(-0.02,1.04,t,transform=ax.transAxes,fontsize=9.5,fontweight='bold',ha='right',va='bottom')
def below(ax,ncol,y=-0.30,**k): return ax.legend(loc='upper center',bbox_to_anchor=(.5,y),ncol=ncol,columnspacing=1.1,handlelength=2.0,**k)
# helpers for schematics
def box(ax,x,y,w,h,txt='',fc='#e8eef5',ec='k',fs=7.5,lw=.8,**k):
    ax.add_patch(Rectangle((x,y),w,h,fc=fc,ec=ec,lw=lw,zorder=2,**k))
    if txt: ax.text(x+w/2,y+h/2,txt,ha='center',va='center',fontsize=fs,zorder=3)
def port(ax,x,y,n,left=True):
    ax.add_patch(Circle((x,y),.27,fc='white',ec='k',lw=.7,zorder=4)); ax.text(x,y-.02,n,ha='center',va='center',fontsize=6.5,zorder=5)
def dbl(ax,x0,x1,y,txt,dy=.42):
    ax.add_patch(FancyArrowPatch((x0,y),(x1,y),arrowstyle='<->',mutation_scale=7,lw=.7,color='k',zorder=3)); ax.text((x0+x1)/2,y+dy,txt,ha='center',va='bottom',fontsize=8)


def show(ax,Mx,t,vmin,vmax,fmt,cmap,xl=True,lab=None):
    im=ax.imshow(Mx,cmap=cmap,vmin=vmin,vmax=vmax); ax.set_title(t,fontsize=8.8,pad=4)
    ax.set_xticks(range(4)); ax.set_yticks(range(4)); ax.set_xticklabels(range(1,5)); ax.set_yticklabels(range(1,5))
    ax.set_xlabel('port'); 
    for i in range(4):
        for j in range(4):
            v=(Mx[i,j]-vmin)/(vmax-vmin); ax.text(j,i,(fmt%Mx[i,j]).replace('-0.00','0.00').replace('+0.00','0.00').replace('-0.0','0.0').replace('+0.0','0.0') if abs(Mx[i,j])<5e-3 or (fmt=='%+.1f' and abs(Mx[i,j])<.05) else fmt%Mx[i,j],ha='center',va='center',fontsize=7.6,color='white' if (v>.62 or v<.12 and cmap=='RdBu_r') else 'black')
    return im


def main_figures():
    """pub/fig1 - pub/fig4."""
    with plt.rc_context(MAIN_STYLE):
        tr=load_json('theta_reopt.json'); be=load_json('breakeven.json'); m4=load_json('mmi4_results.json')
        mp=load_json('pair_results.json'); ce=load_json('coin_loss_equivalence.json')
        # ============ pub/fig1 = paper Fig. 1
        fig=plt.figure(figsize=(7.0,2.9))
        gs=fig.add_gridspec(1,3,width_ratios=[1.3,1,1],wspace=.42,left=.012,right=.965,bottom=.38,top=.93)
        ax=fig.add_subplot(gs[0]); ax.set_xlim(0,10); ax.set_ylim(0,11.2); ax.set_aspect('equal'); ax.axis('off'); ax.grid(False)
        ax.text(-.1,11.2,'(a)',fontsize=9.5,fontweight='bold',va='top')
        ax.text(5.5,10.9,'Michelson interferometer',fontsize=7.4,ha='center',style='italic',va='center')
        # BS
        ax.add_patch(Rectangle((1.9,6.2),1.3,1.3,fc='#e8eef5',ec='k',lw=.8,zorder=2)); ax.plot([1.9,3.2],[6.2,7.5],'k',lw=.8,zorder=3)
        ax.text(2.55,6.0,'BS',ha='center',fontsize=7.0,va='top')
        ax.plot([.6,1.9],[6.85,6.85],'k',lw=.9); ax.text(.15,7.15,'in / out',fontsize=6.4,ha='left',va='bottom')
        ax.plot([3.2,7.1],[6.85,6.85],'k',lw=.9); ax.add_patch(Rectangle((7.1,6.25),.28,1.2,fc='#555',ec='k',lw=.6,zorder=2)); ax.text(7.6,6.85,'M$_1$',fontsize=7,va='center')
        ax.plot([2.55,2.55],[7.5,8.9],'k',lw=.9); ax.add_patch(Rectangle((1.95,8.9),1.2,.26,fc='#555',ec='k',lw=.6,zorder=2)); ax.text(3.4,9.5,'M$_2$',fontsize=7,va='center')
        dbl(ax,3.3,7.0,6.85,'$\\phi$',dy=.12)

        ax.plot([0.2,9.8],[4.95,4.95],color='#bbbbbb',lw=.5)
        ax.text(5.0,4.45,'Grover–Michelson interferometer',fontsize=7.4,ha='center',style='italic',va='center')
        box(ax,2.4,.55,2.1,3.2,'Grover\ncoin $\\mathbf{G}$','#e8eef5',fs=7.8)
        for y,n in [(2.95,'1'),(1.35,'2')]: ax.plot([.9,2.4],[y,y],'k',lw=.9); port(ax,.9,y,n)
        for y,n,ph,m in [(2.95,'3','$\\phi_1$','M$_3$'),(1.35,'4','$\\phi_2$','M$_4$')]:
            ax.plot([4.5,7.1],[y,y],'k',lw=.9,zorder=1); ax.add_patch(Rectangle((7.1,y-.6),.28,1.2,fc='#555',ec='k',lw=.6,zorder=2)); ax.text(7.6,y,m,fontsize=7,va='center')
            port(ax,5.0,y,n); dbl(ax,5.7,7.0,y,ph,dy=.15)
        # (b)
        ph=np.linspace(0,2*np.pi,1201)
        ax=fig.add_subplot(gs[1]); lab(ax,'(b)')
        cols=[BL,VR,GR,OR]; fs=[1,.75,.5,.25]
        for c,f in zip(cols,fs): ax.plot(ph/np.pi,[abs(s_eff(grover(),p,f*np.pi,rho=1.0)[0])**2 for p in ph],color=c,label='GMI, $\\phi_2=%g\\pi$'%f)
        ax.plot(ph/np.pi,(1+np.cos(ph))/2,color=GY,ls='--',lw=1.1,label='Michelson')
        ax.set_xlim(0,2); ax.set_ylim(0,1.02); ax.set_xticks([0,.5,1,1.5,2]); ax.set_xlabel('arm phase $\\phi_1/\\pi$'); ax.set_ylabel('reflectance $R$'); below(ax,2,-.26)
        # (c)
        ax=fig.add_subplot(gs[2]); lab(ax,'(c)'); phs=np.linspace(1e-3,2*np.pi-1e-3,3001)
        for c,p2 in zip(cols,[0.3,0.7,1.2,1.8]):
            v=np.exp(1j*p2); a=-v/(1-2*v); r=abs(a); kern=((1-r**2)/np.abs(np.exp(1j*phs)-a)**2)**2
            Fn=np.array([_lossless_fisher(p,p2) for p in phs[::110]])
            ax.semilogy(phs/np.pi,kern,color=c,label='$\\phi_2=%.1f$ rad'%p2); ax.semilogy(phs[::110]/np.pi,Fn,'o',color=c,mfc='white',ms=2.6,mew=.7,ls='none')
        ax.semilogy([0,2],[1,1],color=GY,ls='--',lw=1.1,label='Michelson'); ax.plot([],[],'o',color='k',mfc='white',ms=2.8,mew=.7,label='matrix model',ls='none')
        ax.set_xlim(0,2); ax.set_ylim(1e-3,2e3); ax.set_xticks([0,.5,1,1.5,2]); ax.set_yticks([1e-3,1e-1,1e1,1e3]); ax.set_xlabel('arm phase $\\phi_1/\\pi$'); ax.set_ylabel('Fisher information $F$'); below(ax,2,-.27)
        _save(fig,'fig1')
        # ============ pub/fig2 = paper Fig. 2
        fig=plt.figure(figsize=(7.0,2.4)); gs=fig.add_gridspec(1,3,width_ratios=[.8,1.15,1.1],wspace=.38,left=.07,right=.992,bottom=.33,top=.9)
        ax=fig.add_subplot(gs[0]); lab(ax,'(a)'); t=np.linspace(0,2*np.pi,300); ax.plot(np.cos(t),np.sin(t),color='#999999',lw=.6)
        ax.plot([0,0],[1,-1],'o',ms=6,color='white',mec=VR,mew=1.3,label='MMI only: $\\pm i$',ls='none',zorder=3)
        ax.plot([1,-1],[0,0],'s',ms=7.5,color=BL,label='$\\mathbf{G}$ and MMI: $\\pm1$',ls='none',zorder=4)
        ax.axhline(0,color='k',lw=.4); ax.axvline(0,color='k',lw=.4)
        ax.set_aspect('equal'); ax.set_xlim(-1.35,1.35); ax.set_ylim(-1.35,1.35); ax.set_xlabel('Re $\\chi$'); ax.set_ylabel('Im $\\chi$'); ax.set_xticks([-1,0,1]); ax.set_yticks([-1,0,1]); ax.grid(False)
        below(ax,1,-.33)
        ax=fig.add_subplot(gs[1]); lab(ax,'(b)')
        names=['A\nsingle-pass\nMMI','B\nfolded,\nmirror phases','C\nfolded,\n3 phases','C\nEME\nmodel']; v=[0.853553,0.25,1.0,0.9996]; cc=[GY,GY,BL,VR]
        ax.bar(range(4),v,color=cc,width=.62,edgecolor='k',lw=.5,zorder=3)
        for i,x in enumerate(v): ax.text(i,x+.025,'%.4f'%x,ha='center',fontsize=7,zorder=4)
        ax.set_xticks(range(4)); ax.set_xticklabels(names,fontsize=6.8); ax.set_ylabel('coin fidelity $F_c$'); ax.set_ylim(0,1.15); ax.set_yticks([0,.25,.5,.75,1]); ax.grid(axis='x',visible=False); ax.tick_params(axis='x',length=0)
        ax=fig.add_subplot(gs[2]); lab(ax,'(c)'); ax.set_xlim(0,10); ax.set_ylim(0,8.9); ax.axis('off'); ax.grid(False)
        box(ax,3.6,1.5,1.9,5.6,'$4\\times4$\nMMI','#e8eef5',fs=7.8)
        ys=[6.3,4.9,3.5,2.1]
        for k,y in enumerate(ys):
            ax.plot([1.0,3.6],[y,y],'k',lw=.9); ax.plot([5.5,7.3],[y,y],'k',lw=.9); port(ax,.55,y,str(k+1))
            ax.plot([1.0,3.6],[y,y],'k',lw=.9)
        for k,nm in zip((1,2),['$a_2$','$a_3$']):
            y=ys[k]; box(ax,1.6,y-.38,.9,.76,'', 'white',lw=.8); ax.text(2.05,y,nm,ha='center',va='center',fontsize=7,zorder=5)
        box(ax,7.3,1.5,.5,5.6,'','#777777',hatch='////'); ax.text(8.0,4.3,'mirror\nbank $R$',fontsize=7,va='center')
        ax.annotate('',(3.0,7.6),(1.0,7.6),arrowprops=dict(arrowstyle='->',lw=.8)); ax.text(2.0,8.1,'forward',fontsize=6.8,ha='center')
        ax.annotate('',(6.4,.95),(8.4,.95),arrowprops=dict(arrowstyle='->',lw=.8)); ax.text(7.4,.35,'return',fontsize=6.8,ha='center')
        ax.text(3.3,.35,'$a_2=5\\pi/4,\\ a_3=\\pi/4,\\ b_1=\\pi$',fontsize=7,ha='center',va='center')
        ax.text(8.0,6.3,'$b_1$',fontsize=7,va='center')
        _save(fig,'fig2')
        # ============ pub/fig3 = paper Fig. 5: fidelity and retained information
        T=m4['tol']; P=mp['tol']; TL=load_json('checks_tol_loss.json')
        fig,axs=plt.subplots(2,3,figsize=(7.0,3.7),sharex='col',gridspec_kw=dict(wspace=.34,hspace=.14,left=.08,right=.992,bottom=.2,top=.94))
        specs=[('lam',[1.48,1.5,1.52,1.55,1.58,1.6,1.62],'wavelength (µm)'),('dW',[-.3,-.2,-.1,0,.1,.2,.3],'width error $\\Delta W$ (µm)'),('dL',[-10,-5,-2,0,2,5,10],'length error $\\Delta L$ (µm)')]
        def g(D,pre,v):
            return D[pre+'%g'%v]
        for col,((pre,vals,xl),t) in enumerate(zip(specs,'abc')):
            ax=axs[0,col]; lab(ax,'(%s)'%t)
            ax.axhspan(.88,.99,color='#f2d9d0',alpha=.5,lw=0,zorder=0); ax.axhline(.99,color=GY,ls=':',lw=1)
            ax.plot(vals,[g(T,pre,v)[0] for v in vals],'-o',color=BL,ms=3.4,label='folded $4\\times4$ MMI',zorder=3)
            ax.plot(vals,[g(P,pre,v)[0] for v in vals],'--s',color=VR,mfc='white',ms=3.6,label='two $2\\times2$ MMIs',zorder=3)
            ax.set_ylim(.88,1.004)
            ax=axs[1,col]; lab(ax,'(%s)'%'def'[col]); r=[100*TL[pre+'%g'%v]['ret'] for v in vals]
            ax.semilogy(vals,r,'-o',color=GR,ms=3.4,label='retained $F_{\\rm safe}$ (folded)'); ax.axhline(100*TL[{'lam':'lam1.55','dW':'dW0','dL':'dL0'}[pre]]['ret']/2,color=GY,ls=':',lw=1,label='half of nominal'); ax.set_ylim(.08,30)
            ax.set_xlabel(xl); ax.set_yticks([.1,1,10]); ax.set_yticklabels(['0.1','1','10'])
        axs[0,0].set_ylabel('coin fidelity $F_c$'); axs[1,0].set_ylabel('retained $F_{\\rm safe}$ (% of ideal)')
        axs[0,0].set_xticks([1.5,1.55,1.6]); axs[0,0].set_xlim(1.47,1.63)
        for ax in (axs[0,1],axs[0,2]): ax.set_yticklabels([])
        h,l=axs[0,0].get_legend_handles_labels(); h.append(plt.Line2D([],[],color=GY,ls=':',lw=1)); l.append('$F_c=0.99$ / half of nominal')
        h.append(plt.Line2D([],[],color=GR,marker='o',ms=3.4)); l.append('retained $F_{\\rm safe}$ (folded)')
        fig.legend(h,l,loc='lower center',bbox_to_anchor=(.5,-.005),ncol=4,columnspacing=1.1,handlelength=2.0,fontsize=7.8)
        _save(fig,'fig3')
        # ============ pub/fig4 = paper Fig. 6: loss budget and bridge phase
        fig=plt.figure(figsize=(7.0,2.35)); gs=fig.add_gridspec(1,2,width_ratios=[1.1,1],wspace=.3,left=.085,right=.992,bottom=.36,top=.92)
        ax=fig.add_subplot(gs[0]); lab(ax,'(a)')
        for (rho,d),c,mk in zip(ce['retained'].items(),[BL,GR,OR],['o','s','^']):
            ax.semilogy(d['L'],[100*r for r in d['retained']],'-',marker=mk,color=c,ms=3.3,label='$\\rho=%s$'%rho)
        for (rho,d),c in zip(ce['retained'].items(),[BL,GR,OR]):
            Lg,Rg=np.array(d['L']),np.array(d['retained']); k=np.where(Rg<.5)[0][0]; L50=np.interp(.5,[Rg[k],Rg[k-1]],[Lg[k],Lg[k-1]]); ax.plot([L50],[50],'D',color=c,ms=4.2,mec='k',mew=.6,zorder=6)
        ax.semilogy([0.32],[7.7],'*',color=VR,ms=9,ls='none',label='folded coin (EME)',zorder=5); ax.axhline(50,color=GY,ls=':',lw=1)
        ax.text(.49,55,'50 %',fontsize=6.8,ha='right',color=GY)
        ax.set_xlabel('uniform coin loss (dB)'); ax.set_ylabel('retained $F_{\\rm safe}$ (% of ideal)'); ax.set_xlim(0,.5); ax.set_ylim(1,130); ax.set_yticks([1,10,100]); ax.set_yticklabels(['1','10','100']); below(ax,2,-.3)
        ax=fig.add_subplot(gs[1]); lab(ax,'(b)'); th=np.array(sorted(float(k) for k in be['theta_scan_at_Lstar']))
        ax.plot(th,[be['theta_scan_at_Lstar']['%.3f'%t] for t in th],'-o',color=BL,ms=3.3,label='uniform-loss model (0.386 dB)')
        tt=sorted(tr,key=float); ax.plot([float(k) for k in tt],[tr[k]['Fsafe'] for k in tt],'s',color=VR,ms=4.2,ls='none',label='two-MMI coin (EME)')
        ax.set_xlabel('bridge phase $\\theta$ (rad)'); ax.set_ylabel('$F_{\\rm safe}$'); ax.set_ylim(25,50); ax.set_xlim(-.05,1.65); below(ax,1,-.3)
        _save(fig,'fig4')


def matrix_figures():
    """pub/fig5 and pub/fig6."""
    with plt.rc_context(MATRIX_STYLE):
        # ---- pub/fig5 = paper Fig. 3: complex matrices
        U=nominal_U4(); S=folded_design_coin(U=U)
        G=grover(); psi=np.angle(np.trace(G.conj().T@S)); Sa=S*np.exp(-1j*psi)
        E=np.abs(Sa-G)
        ph0=MMI_PHASE
        Uph=(np.angle(U)-np.angle(U[0,0]))/np.pi
        Uph=(Uph+1)%2-1
        fig,axs=plt.subplots(2,3,figsize=(7.0,3.8),gridspec_kw=dict(wspace=.38,hspace=.75,left=.07,right=.985,bottom=.1,top=.91))
        for ax,t in zip(axs.ravel(),'abcdef'): ax.text(-.2,1.17,'(%s)'%t,transform=ax.transAxes,fontsize=10,fontweight='bold')
        show(axs[0,0],G.real,'target $\\mathbf{G}$',-.5,.5,'%+.2f','RdBu_r'); axs[0,0].set_ylabel('input port')
        show(axs[0,1],ph0,'ideal MMI, arg $U/\\pi$',-1,1,'%+.2f','RdBu_r')
        show(axs[0,2],Uph,'EME MMI, arg $U/\\pi$',-1,1,'%+.2f','RdBu_r')
        show(axs[1,0],np.abs(Sa),'physical coin, $|S|$',0,.5,'%.3f','Blues'); axs[1,0].set_ylabel('input port')
        PE=np.degrees(np.angle(Sa/G)); print('phase err deg max',abs(PE).max()); show(axs[1,1],PE+0.0,'phase error (degrees)',-.3,.3,'%+.2f','RdBu_r')
        show(axs[1,2],E,'error $|S-\\mathbf{G}|$',0,.05,'%.3f','Oranges')
        _save(fig,'fig5')
        print('max err',E.max(),'mean |S|',np.abs(Sa).mean(),'max |angle|/pi dev from 0/1',)
        # ---- pub/fig6 = paper Fig. 4: field propagation
        mm=MMI(w_acc=WACC_FOLD); x=mm.x; sel=np.abs(x)<=12
        zs=np.linspace(0,L_FOLD,600)
        ph=np.exp(1j*np.outer(zs,mm.beta-mm.beta[0]))
        fld=(ph*mm.c[0][None,:])@mm.phi[sel].T     # z x x
        I=np.abs(fld)**2
        xs=x[sel]
        fig=plt.figure(figsize=(7.0,2.0)); gs=fig.add_gridspec(1,1,left=.07,right=.985,bottom=.22,top=.92)
        ax=fig.add_subplot(gs[0]); im=ax.imshow(I.T,extent=[0,238,xs[0],xs[-1]],origin='lower',aspect='auto',cmap='inferno',vmax=np.percentile(I,99.5))
        ax.axhline(7,color='white',lw=.6,ls='--'); ax.axhline(-7,color='white',lw=.6,ls='--')
        ax.set_xlabel('propagation distance $z$ (µm)'); ax.set_ylabel('$x$ (µm)'); 
        cb=fig.colorbar(im,ax=ax,pad=.015,fraction=.035); cb.set_label('$|E|^2$ (a.u.)'); cb.ax.tick_params(labelsize=7.5)
        P=np.abs(U[:,0])**2
        _save(fig,'fig6')
        print('powers',P, 'sum',P.sum())


def run():
    main_figures()
    matrix_figures()
    print('figures written to',FIGURES)


if __name__=="__main__":
    run()
