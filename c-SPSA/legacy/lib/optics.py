"""位相制約(STE)と光学系（シミュレーション / MATLAB実機連携）。"""
import math
import os
import time

import numpy as np
import torch


def phase_constraint_ste(w, two_pi=2*math.pi):
    bins  = torch.linspace(0, two_pi, 257, device=w.device)
    w_mod = torch.fmod(w, two_pi)
    idx   = torch.clamp(torch.searchsorted(bins, w_mod), 0, bins.numel()-1) - 1
    return w + (bins[idx] - w).detach()


class OpticalSystem:
    def __init__(self, slm_size, ccd_size, tm_path, device, use_matlab=False):
        self.slm_size = slm_size; self.ccd_size = ccd_size
        self.tm_path  = tm_path;  self.device = device; self.use_matlab = use_matlab
        self.call_count = 0;      self.eng = None

        rp = os.path.join(tm_path, f"real_TM_Nslm{slm_size}_Nccd{ccd_size}.npy")
        ip = os.path.join(tm_path, f"imag_TM_Nslm{slm_size}_Nccd{ccd_size}.npy")
        if os.path.exists(rp) and os.path.exists(ip):
            TM_np   = np.load(rp) + 1j*np.load(ip)
            self.TM = torch.from_numpy(TM_np).to(torch.complex64).to(device)
            print(f"TM loaded: {self.TM.shape}")
        else:
            N = slm_size**2
            self.TM = (torch.randn(N,N,device=device)
                       + 1j*torch.randn(N,N,device=device)) / N**0.5
            print("TM: random（ファイル未検出）")

        if use_matlab:
            import matlab.engine
            print("MATLAB Engine 起動中...")
            self.eng = matlab.engine.start_matlab()
            self.eng.matlab_init(nargout=0)
            print("MATLAB Engine ready")

    def _normalize(self, I):
        for i in range(I.shape[0]):
            lo, hi = I[i].min(), I[i].max()
            I[i] = 10.0*(I[i]-lo)/(hi-lo+1e-8) if hi>lo else torch.zeros_like(I[i])
        return I

    def propagate_sim(self, phi_slm):
        B = phi_slm.shape[0]; N = self.slm_size**2
        E = torch.exp(1j*phi_slm).reshape(B, N)
        O = (E @ self.TM.T).reshape(B, self.ccd_size, self.ccd_size)
        I = self._normalize(O.abs()**2)
        self.call_count += B; return I

    def propagate_real(self, phi_slm):
        import matlab
        B    = phi_slm.shape[0]
        X_np = torch.exp(1j*phi_slm).detach().cpu().numpy()
        batch = np.transpose(X_np, (1,2,0))
        self.eng.slm_camera_sync_realimag_phase4(
            matlab.double(np.real(batch).astype(np.float64).tolist()),
            matlab.double(np.imag(batch).astype(np.float64).tolist()), nargout=0)
        intensity_path = os.path.join(self.tm_path, "intensity.npy")
        time.sleep(0.05)
        t0 = time.time(); timeout = max(60, B*0.5)
        while not os.path.exists(intensity_path):
            time.sleep(0.01)
            if time.time()-t0 > timeout:
                raise TimeoutError(f"MATLAB timeout ({timeout:.0f}s)")
        out = np.load(intensity_path).astype(np.float32)
        if out.ndim==2: out = out[:,:,np.newaxis]
        I = self._normalize(torch.from_numpy(np.transpose(out,(2,0,1))).to(self.device))
        self.call_count += B; return I

    def get_intensity(self, phi_slm):
        return self.propagate_real(phi_slm) if self.use_matlab else self.propagate_sim(phi_slm)

    def cleanup(self):
        if self.eng is not None:
            self.eng.quit(); print("MATLAB Engine 終了")
