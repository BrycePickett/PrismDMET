'''Block2 DMRG as a PySCF fcisolver, for use as the CAS solver inside CASSCF.

Distinct from block2.py, which runs DMRG on the whole embedded impurity (no CAS). This one acts
only on the active space handed over by mcscf, so impurity size and active-space size stay
independent axes.

Exposes the fcisolver interface mcscf requires (kernel/make_rdm1/make_rdm12/spin_square). kernel
returns the MPS in place of a CI vector, so make_rdm* must be called on this object rather than on
a pyscf FCI solver.
'''

import os

import numpy as np


class DMRGCASSolver:
    '''Block2 DMRG fcisolver restricted to the CAS.'''

    def __init__(self, bond_dims=None, noises=None, thrds=None, n_sweeps=10,
                 n_threads=None, reorder='fiedler', scratch=None, iprint=0, spin=0,
                 stack_mem_gb=None, nroots=1):
        self.bond_dims = bond_dims if bond_dims is not None else [250] * n_sweeps
        self.noises = noises if noises is not None else [1e-4] * (n_sweeps - 4) + [0.0] * 4
        self.thrds = thrds if thrds is not None else [1e-8] * n_sweeps
        self.n_sweeps = n_sweeps
        self.n_threads = n_threads or int(os.environ.get('OMP_NUM_THREADS', 1))
        self.reorder = reorder
        self.scratch = scratch or os.path.join(os.getcwd(), '.block2_cas_scratch')
        self.iprint = iprint
        self.spin = spin
        # Block2 allocates a fixed stack at driver construction; its default is 1 GB and it does NOT
        # see the SLURM allocation. 66 orbitals needs ~10 GB at M=500 and ~28 GB at M=1000, so the
        # default aborts with 'exceeding allowed memory' (a block2 message, not a pyscf one).
        # Default to 60% of SLURM_MEM_PER_NODE when available.
        # Measured need at 66 orbitals: ~10 GB (M=500), ~28 GB (M=1000). Cap the pre-allocated
        # stack so pyscf/ao2mo keeps headroom -- block2 grabs this upfront at driver construction.
        if stack_mem_gb is None:
            _mb = os.environ.get('SLURM_MEM_PER_NODE')
            stack_mem_gb = min(0.35 * float(_mb) / 1024.0, 128.0) if _mb else 8.0
            stack_mem_gb = max(stack_mem_gb, 4.0)
        self.stack_mem_gb = float(stack_mem_gb)
        self.verbose = 0
        # >1 solves that many roots in one sweep set. pyscf is handed root 0; per-root results come
        # off this object as kets, e_states and compute_entanglement_all; make_rdm* take a ket.
        self.nroots = int(nroots)

        self.driver = None
        self.ket = None
        self.kets = None
        self.e_states = None
        self.e_dmrg = None
        self.discarded_weight = None
        self.orb_entropy_1 = None
        self.orb_entropy_2 = None
        self.reorder_idx = None
        self.bipartite_entanglement = None

    @staticmethod
    def _nelec_tuple(nelec, spin):
        if isinstance(nelec, (tuple, list, np.ndarray)):
            na, nb = int(nelec[0]), int(nelec[1])
        else:
            n = int(nelec)
            na, nb = (n + spin) // 2, (n - spin) // 2
        return na, nb

    def kernel(self, h1e, eri, norb, nelec, ci0=None, ecore=0, **kwargs):
        from pyblock2.driver.core import DMRGDriver, SymmetryTypes
        import gc

        # CASSCF calls kernel() once per macro-iteration, and each call builds a fresh DMRGDriver
        # (a new block2 stack allocation + MPS/MPO state). Explicitly drop the previous one first --
        # a std::bad_alloc was observed on a CASSCF run that a single-solve CASCI at the same M did
        # not hit, consistent with (not yet confirmed as) accumulation across iterations.
        if self.driver is not None:
            self.driver = None
            self.ket = None
            self.kets = None
            gc.collect()

        na, nb = self._nelec_tuple(nelec, self.spin)
        twos = na - nb

        g2e = eri
        if g2e.ndim == 2:                       # mcscf hands 4-fold packed eri
            from pyscf import ao2mo
            g2e = ao2mo.restore(1, np.ascontiguousarray(g2e), norb)

        # SZ, not SU2: get_orbital_entropies_use_npdm raises a pybind11 cast error under SU2 in this
        # block2 build. SZ reproduces exact CASCI energies and RDMs (verified) and supports entropies.
        self.driver = DMRGDriver(scratch=self.scratch, symm_type=SymmetryTypes.SZ,
                                 n_threads=self.n_threads,
                                 stack_mem=int(self.stack_mem_gb * 1024**3))
        self.driver.initialize_system(n_sites=norb, n_elec=na + nb, spin=twos)

        # Fiedler reordering lowers MPS entanglement; block2 reverses it inside get_*pdm.
        mpo = self.driver.get_qc_mpo(h1e=np.ascontiguousarray(h1e), g2e=g2e, ecore=0.0,
                                     iprint=self.iprint, reorder=self.reorder)
        ket = self.driver.get_random_mps(tag='cas', bond_dim=self.bond_dims[0],
                                         nroots=self.nroots)
        energies = self.driver.dmrg(mpo, ket, n_sweeps=self.n_sweeps,
                                    bond_dims=self.bond_dims, noises=self.noises,
                                    thrds=self.thrds, iprint=self.iprint)

        _dw = getattr(self.driver._dmrg, 'discarded_weights', None)
        self.discarded_weight = float(_dw[-1]) if _dw is not None and len(_dw) else None

        self.e_states = np.atleast_1d(np.asarray(energies, dtype=float))
        if self.nroots == 1:
            self.kets = [ket]
        else:
            # dmrg() returns the state-averaged MPS; each root has to be extracted before any
            # per-root RDM or entropy call, since get_*pdm on a MultiMPS is not per-root.
            self.kets = [self.driver.split_mps(ket, k, f'cas-{k}') for k in range(self.nroots)]
        self.ket = self.kets[0]

        # e_dmrg and e_states are block2's own energies, without ecore.
        self.e_dmrg = float(self.e_states[0])
        return self.e_dmrg + ecore, self.ket

    def make_rdm1s(self, fcivec, norb, nelec, **kwargs):
        '''Spin-resolved (dm1a, dm1b).'''
        r1 = np.asarray(self.driver.get_1pdm(fcivec if fcivec is not None else self.ket))
        if r1.ndim == 2:                        # SU2 returns spin-traced
            return r1 / 2.0, r1 / 2.0
        return r1[0], r1[1]

    def make_rdm1(self, fcivec, norb, nelec, **kwargs):
        r1 = np.asarray(self.driver.get_1pdm(fcivec if fcivec is not None else self.ket))
        return r1 if r1.ndim == 2 else r1[0] + r1[1]

    def make_rdm12(self, fcivec, norb, nelec, **kwargs):
        '''Spin-traced 1- and 2-RDM in pyscf convention.

        SZ get_2pdm returns (aa, ab, bb); the spin-traced 2-RDM is aa + bb + 2*ab, and the
        trailing transpose maps block2's index order onto pyscf's. Verified against exact CASCI
        on stretched H2O: rdm1 5e-5, rdm2 1e-4 at M=250.
        '''
        ket = fcivec if fcivec is not None else self.ket
        r1 = np.asarray(self.driver.get_1pdm(ket))
        r2 = np.asarray(self.driver.get_2pdm(ket))
        rdm1 = r1 if r1.ndim == 2 else r1[0] + r1[1]
        rdm2 = r2 if r2.ndim == 4 else r2[0] + r2[2] + 2.0 * r2[1]
        return rdm1, rdm2.transpose(0, 3, 1, 2)

    def spin_square(self, fcivec, norb, nelec):
        na, nb = self._nelec_tuple(nelec, self.spin)
        s = 0.5 * (na - nb)
        return s * (s + 1), 2 * s + 1

    def compute_entanglement(self, ket=None):
        '''Single- and two-orbital entropies and bipartite entanglement from the converged MPS.

        Returned in the ORIGINAL orbital order. get_orbital_entropies_use_npdm reports against
        block2's internal (Fiedler-reordered) sites and does NOT undo the reordering -- unlike
        get_1pdm/get_2pdm, which do. Verified on stretched N2 CAS(6,6): as returned, s1 differs from
        the unreordered run by 0.54 and the largest-I pair is reported as (1,0) instead of (2,4);
        after the inverse permutation below both agree to 1e-4. Order-independent quantities
        (Z_s1, the sorted s1 spectrum, max s1) are unaffected either way.
        '''
        ket = ket if ket is not None else self.ket
        s1 = np.asarray(
            self.driver.get_orbital_entropies_use_npdm(ket, orb_type=1, iprint=self.iprint)).ravel()
        s2 = np.asarray(
            self.driver.get_orbital_entropies_use_npdm(ket, orb_type=2, iprint=self.iprint))
        ridx = getattr(self.driver, 'reorder_idx', None)
        if ridx is not None:
            ridx = np.asarray(ridx)
            _s1 = np.empty_like(s1); _s1[ridx] = s1; s1 = _s1
            _s2 = np.empty_like(s2); _s2[np.ix_(ridx, ridx)] = s2; s2 = _s2
        self.reorder_idx = None if ridx is None else ridx
        self.orb_entropy_1 = s1
        self.orb_entropy_2 = s2
        try:
            self.bipartite_entanglement = np.asarray(
                self.driver.get_bipartite_entanglement(ket))
        except Exception:
            self.bipartite_entanglement = None
        return self.orb_entropy_1, self.orb_entropy_2

    def compute_entanglement_all(self):
        '''(s1, s2) per root, each un-permuted out of Fiedler order.

        Every root is in the orbital basis handed to kernel(), since an MPS cannot be rotated
        afterwards. Comparing roots against a shared anchor means choosing that basis up front.
        '''
        out, bipartite = [], []
        for ket in self.kets:
            out.append(self.compute_entanglement(ket))
            bipartite.append(self.bipartite_entanglement)
        # compute_entanglement caches whichever root it ran on last; put root 0 back.
        self.orb_entropy_1, self.orb_entropy_2 = out[0]
        self.bipartite_entanglement = bipartite[0]
        return [s1 for s1, _ in out], [s2 for _, s2 in out]

    def mutual_information(self, s1=None, s2=None):
        '''I(i,j) = s1_i + s1_j - s2_ij, zero on the diagonal. Defaults to the cached root.'''
        if s1 is None or s2 is None:
            if self.orb_entropy_1 is None or self.orb_entropy_2 is None:
                self.compute_entanglement()
            s1, s2 = self.orb_entropy_1, self.orb_entropy_2
        imat = s1[:, None] + s1[None, :] - s2
        np.fill_diagonal(imat, 0.0)
        return imat

    def results(self):
        return {
            'energy'                  : None if self.e_dmrg is None else float(self.e_dmrg),
            'e_states'                : self.e_states,
            'nroots'                  : self.nroots,
            'discarded_weight'        : self.discarded_weight,
            'bond_dims'               : list(self.bond_dims),
            'noises'                  : list(self.noises),
            'n_sweeps'                : self.n_sweeps,
            'n_threads'               : self.n_threads,
            'stack_mem_gb'            : self.stack_mem_gb,
            'orb_entropy_1'           : self.orb_entropy_1,
            'orb_entropy_2'           : self.orb_entropy_2,
            'bipartite_entanglement'  : self.bipartite_entanglement,
            'reorder_idx'             : self.reorder_idx,
        }
