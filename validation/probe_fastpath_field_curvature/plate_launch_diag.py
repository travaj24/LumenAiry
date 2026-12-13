"""Launch diagnostics (_remap_launch_out) of the plate call on the exact gap field; saves the exact gap/slab fields to <scratch> for reuse."""
import sys, warnings
import numpy as np
sys.path.insert(0, '.')
import lumenairy as la
LAM=1.31e-6; DXC=1.442706830990462e-06; CAR=-0.0056530386987987576
def gauss(N, dx, w):
    x=(np.arange(N)-N//2)*dx
    return np.exp(-(x[None,:]**2+x[:,None]**2)/w**2).astype(complex)
nb=float(la.get_glass_index('N-BK7',LAM)); R=2*(nb-1)*8e-3
lens=la.make_singlet(R,-R,2e-3,'N-BK7',aperture=4e-3)
plate=la.make_singlet(np.inf,np.inf,3.2e-3,'N-BK7',aperture=4e-3)
Nr,dr=2048,4e-3/2048
with warnings.catch_warnings():
    warnings.simplefilter('ignore')
    El=np.asarray(la.apply_real_lens(gauss(Nr,dr,0.8e-3),prescription=lens,wavelength=LAM,dx=dr,surface_model='tangent_facet',on_screen_obliquity='silent'))
    Eg=np.asarray(la.angular_spectrum_propagate(El,2e-3,LAM,dr))
    Es=np.asarray(la.angular_spectrum_propagate(Eg,3.2e-3,LAM/nb,dr))
ri=np.asarray(la.angular_spectrum_propagate_mft(Eg,0.0,LAM,dr,DXC,2048,bandlimit=False))
ro=np.asarray(la.angular_spectrum_propagate_mft(Es,0.0,LAM,dr,DXC,2048,bandlimit=False))
np.save('<scratch>/plate_ref_in.npy', ri); np.save('<scratch>/plate_ref_out.npy', ro)
import lumenairy.elements._lens_traced as LT
for name, kw in [('c6 default', {}), ]:
    d={}
    with warnings.catch_warnings(record=True) as wl:
        warnings.simplefilter('always')
        Eo=np.asarray(la.apply_real_lens_traced(ri,prescription=plate,wavelength=LAM,dx=DXC,carrier=CAR,ray_subsample=4,n_workers=1,amplitude_model='ray_density',preserve_input_phase='remap',fit_radius_beam_factor=2.0,remap_sampling='full',inverse_map=False,_remap_launch_out=d))
    c=np.vdot(Eo,ro)/np.vdot(Eo,Eo); print(name, 'err', np.linalg.norm(c*Eo-ro)/np.linalg.norm(ro))
    for k,v in d.items():
        s=repr(v); print('  ',k,':',s[:200])
    for w in wl:
        s=str(w.message)
        if 'exceed the simulation grid' not in s: print('  W:', s[:250])
