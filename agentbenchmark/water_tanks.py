"""Conservative 1-D shallow-water flow in two rectangular tanks (SI units)."""
import math
import numpy as np


class WaterTanks:
    def __init__(self,p):
        self.p=p
        self.n=10
        self.dx=p['tank_width_m']/self.n
        self.area=self.dx*p['tank_depth_m']
        self.h=np.full((2,self.n),p['initial_level_m'],dtype=float)
        self.q=np.zeros_like(self.h)  # depth times horizontal velocity, m2/s
        self.feed=np.zeros(2)
        self.drained=np.zeros(2)
        self.spilled=np.zeros(2)
        self.in_rate=np.full(2,p['supply_m3_s']/2)
        self.out_rate=self.in_rate.copy()

    @property
    def levels(self):
        return self.h.mean(axis=1)

    def step(self,t,dt,lever):
        p=self.p
        right=.5+.5*np.clip(lever/p['full_split_angle_rad'],-1.,1.)
        self.in_rate=p['supply_m3_s']*np.array([1-right,right])
        # Opposing valves alternate the outlet area. Orifice flow follows sqrt(head).
        phase=math.pi*t/p['drain_half_period_s']+p['drain_phase_rad']
        bias=.39*math.tanh(5.*math.cos(phase))
        conductance=p['supply_m3_s']*np.array([.5+bias,.5-bias])/math.sqrt(p['initial_level_m'])
        nsub=max(1,math.ceil(dt/.002))
        step=dt/nsub
        for _ in range(nsub):
            h=self.h
            # Reflecting ends, dissipative Rusanov flux, and bottom/side drag.
            q=self.q
            left=h[:,:-1];right_h=h[:,1:]
            vel=np.divide(q,h,out=np.zeros_like(q),where=h>1e-7)
            wave=np.abs(vel)+np.sqrt(9.81*h)
            speed=np.maximum(wave[:,:-1],wave[:,1:])
            mass_flux=np.zeros((2,self.n+1))
            mass_flux[:,1:-1]=.5*(q[:,:-1]+q[:,1:]-speed*(right_h-left))
            pressure=q*vel+4.905*h*h
            momentum_flux=np.empty_like(mass_flux)
            momentum_flux[:,1:-1]=.5*(pressure[:,:-1]+pressure[:,1:]-speed*(q[:,1:]-q[:,:-1]))
            momentum_flux[:,0]=pressure[:,0]-wave[:,0]*q[:,0]
            momentum_flux[:,-1]=pressure[:,-1]+wave[:,-1]*q[:,-1]
            h-=step/self.dx*np.diff(mass_flux,axis=1)
            q-=step/self.dx*np.diff(momentum_flux,axis=1)
            q*=math.exp(-3.*step)
            inlet=(6,3)
            h[[0,1],inlet]+=step*self.in_rate/self.area
            self.out_rate=np.minimum(conductance*np.sqrt(np.maximum(h[:,1],0.)),h[:,1]*self.area/step)
            h[:,1]-=step*self.out_rate/self.area
            self.feed+=step*self.in_rate
            self.drained+=step*self.out_rate
            excess=np.maximum(h-p['tank_height_m'],0.)
            self.spilled+=self.area*excess.sum(axis=1)
            h-=excess
            if h.min()<-1.e-9 or not np.isfinite(h).all():
                raise ValueError('Invalid shallow-water state')
            np.maximum(h,0.,out=h)
