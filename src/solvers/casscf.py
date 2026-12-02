'''CASSCF solver for DMET embedding clusters using PySCF's mcscf module.'''

import numpy as np
from pyscf import ao2mo, gto, scf, mcscf
from pyscf import fci as pyscf_fci
from ..utils import silent_stdout, nullcontext


def solve(const, oei, fock, tei, norb, nel, nimp, dm_guess_rhf,
          ncas=None, nelecas=None,
          chempot_imp=0.0, printoutput=True,
          sa_nstates=1, sa_weights=None,
          frozen=None,
          mo_guess=None, ci_guess=None,
          oei_s=None, spin=None,
          cas_select='energy', ao_labels=None, ao2eo=None, ao_mol_dumps=None,
          avas_threshold=0.2, spade_gap_tol=0.3, spade_n_fallback=16,
          embed_level_shift=0.0, rohf_stability=False, rohf_stability_max_iter=5,
          rohf_multiseed=False, cas_multiseed=False,
          cas_spin=None, cas_spin_shift=0.2,
          natorb_occ_thresh=0.02, natorb_max_superset=None,
          deg_tol=1e-3, casci_conv_tol=1e-10,
          cas_solver='fci', dmrg_cas_kwargs=None, ref_mo=None,
          **casscf_kwargs):
    '''Solve a DMET impurity problem at the CASSCF level. Returns (impurity_energy, rdm1, cas_results).'''
    if ncas is None:
        ncas = norb
    if nelecas is None:
        nelecas = nel

    _spin = spin if spin is not None else (nel % 2)
    _use_rohf = (_spin != 0)

    if _use_rohf:
        assert ncas <= norb, f"casscf::solve: ncas ({ncas}) cannot exceed norb ({norb})"
        assert nelecas <= nel, f"casscf::solve: nelecas ({nelecas}) cannot exceed nel ({nel})"
    else:
        assert nel % 2 == 0, "casscf::solve: nel must be even (RHF reference required)"
        assert ncas <= norb, f"casscf::solve: ncas ({ncas}) cannot exceed norb ({norb})"
        assert nelecas <= nel, f"casscf::solve: nelecas ({nelecas}) cannot exceed nel ({nel})"
        assert (nel - nelecas) % 2 == 0, \
            "casscf::solve: (nel - nelecas) must be even (frozen core must be closed-shell)"

    if cas_solver == 'dmrg' and sa_nstates > 1:
        raise NotImplementedError(
            "casscf::solve: cas_solver='dmrg' does not support pyscf state averaging "
            "(sa_nstates > 1), which would wrap an MPS solver in state_average_. For multi-root "
            "DMRG pass dmrg_cas_kwargs=dict(nroots=N) with sa_nstates=1: the solver then solves N "
            "roots in one fixed orbital basis and exposes them as e_states / kets.")

    if sa_nstates > 1:
        if sa_weights is None:
            sa_weights = [1.0 / sa_nstates] * sa_nstates
        assert len(sa_weights) == sa_nstates, \
            "casscf::solve: len(sa_weights) must equal sa_nstates"
        sa_weights = np.array(sa_weights, dtype=float)
        sa_weights /= sa_weights.sum()   # normalize
    else:
        sa_weights = np.array([1.0])

    ctx = silent_stdout() if not printoutput else nullcontext()

    fock_copy = fock.copy()
    if chempot_imp != 0.0:
        for orb in range(nimp):
            fock_copy[orb, orb] -= chempot_imp

    with ctx:
        mol = gto.Mole()
        mol.build(verbose=0)
        mol.atom.append(('C', (0, 0, 0)))
        mol.nelectron = nel
        mol.spin = _spin
        mol.incore_anyway = True

        if _use_rohf:
            mf = scf.ROHF(mol)
            print(f"casscf::solve : Using ROHF reference (spin={_spin}, nel={nel})")
        else:
            mf = scf.RHF(mol)

        mf.get_hcore = lambda *args: fock_copy
        mf.get_ovlp  = lambda *args: np.eye(norb)
        mf._eri      = ao2mo.restore(8, tei, norb)
        # Level shift opens the near-degenerate trap gap for a deterministic embedded SCF.
        mf.level_shift = embed_level_shift
        if ref_mo is not None:
            from .qcsolver_utils import use_reference
            use_reference(mf, ref_mo, _spin)
        else:
            mf.scf(dm_guess_rhf)
        dm_loc = np.dot(np.dot(mf.mo_coeff, np.diag(mf.mo_occ)), mf.mo_coeff.T)
        if not mf.converged:
            mf.max_cycle = 300
            mf.diis_space = 12
            mf.scf(dm_loc)
            dm_loc = np.dot(np.dot(mf.mo_coeff, np.diag(mf.mo_occ)), mf.mo_coeff.T)
        if embed_level_shift != 0.0:
            # Verify the shifted fixed point is also stationary for the real Hamiltonian: reconverge with the shift removed and use that as the reference.
            e_shifted = mf.e_tot
            mf.level_shift = 0.0
            mf.scf(dm_loc)
            dm_loc = np.dot(np.dot(mf.mo_coeff, np.diag(mf.mo_occ)), mf.mo_coeff.T)
            print(f"casscf::solve : level-shift verification: E(shift={embed_level_shift})="
                  f"{e_shifted:.10f}  E(shift removed, reconverged)={mf.e_tot:.10f}  "
                  f"dE={abs(mf.e_tot - e_shifted):.2e} Ha")

        if rohf_multiseed and _use_rohf:
            from .qcsolver_utils import multiseed_rohf
            multiseed_rohf(mf, deg_tol=deg_tol, tag='casscf::solve')
        if rohf_stability and _use_rohf:
            from .qcsolver_utils import _stabilize_rohf
            _stabilize_rohf(mf, max_iter=rohf_stability_max_iter, tag='casscf::solve')
            # mf.make_rdm1() is spin-resolved (2,norb,norb) for ROHF; the einsum below needs 2D.
            dm_loc = np.dot(np.dot(mf.mo_coeff, np.diag(mf.mo_occ)), mf.mo_coeff.T)

        numPairs = nel // 2
        _vj, _vk = scf.hf.dot_eri_dm(ao2mo.restore(8, tei, norb), dm_loc, hermi=1)
        fock_loc = fock_copy + _vj - 0.5 * _vk
        eigvals = np.linalg.eigvalsh(fock_loc)
        eigvals.sort()
        print("casscf::solve : RHF homo-lumo gap =", eigvals[numPairs] - eigvals[numPairs - 1])

        # Skip selection when a warm-restart MO guess is supplied: mc.kernel(mo_guess) would overwrite the reordered mo_coeff anyway.
        selected_orbs = None
        mo_natorb = None
        if cas_select != 'energy' and mo_guess is None:
            from .qcsolver_utils import plan_cas_active_space
            selected_orbs, ncas, nelecas, mo_natorb = plan_cas_active_space(
                mf, cas_select, ncas, nelecas, nimp, norb,
                ao2eo=ao2eo, ao_mol_dumps=ao_mol_dumps, ao_labels=ao_labels,
                sa_nstates=sa_nstates, avas_threshold=avas_threshold,
                spade_gap_tol=spade_gap_tol, spade_n_fallback=spade_n_fallback,
                cas_spin=cas_spin, cas_spin_shift=cas_spin_shift,
                natorb_occ_thresh=natorb_occ_thresh, natorb_max_superset=natorb_max_superset,
                deg_tol=deg_tol, casci_conv_tol=casci_conv_tol)

        mc = mcscf.CASSCF(mf, ncas, nelecas)
        mc.verbose = 5 if printoutput else 0
        if frozen is not None:
            mc.frozen = frozen
        for key, val in casscf_kwargs.items():
            setattr(mc, key, val)

        # Block2 DMRG as the CAS solver: mc.ci is then an MPS, so CAS RDMs must come from this
        # solver rather than a pyscf FCI object (see the rdm1_cas/rdm2_cas block below).
        _dmrg_solver = None
        if cas_solver == 'dmrg':
            from .block2_cas import DMRGCASSolver
            _dmrg_solver = DMRGCASSolver(spin=_spin, **(dmrg_cas_kwargs or {}))
            mc.fcisolver = _dmrg_solver
        # For ROHF+oei_s, swap the base FCI solver before state_average_ so the SA wrapper inherits direct_uhf.FCI (direct_spin1.FCI can't accept [h1e_a, h1e_b]).
        elif _use_rohf and oei_s is not None and not np.all(np.abs(oei_s) < 1e-8):
            _uhf_fci = pyscf_fci.direct_uhf.FCI()
            _uhf_fci.verbose = mc.fcisolver.verbose
            mc.fcisolver = _uhf_fci
        elif cas_spin is not None:
            from .qcsolver_utils import fix_cas_spin
            fix_cas_spin(mc.fcisolver, cas_spin, cas_spin_shift)

        if sa_nstates > 1:
            mc = mcscf.state_average_(mc, weights=sa_weights.tolist())

        if oei_s is not None:
            from .qcsolver_utils import fix_casscf_for_nonsinglet_env
            mc = fix_casscf_for_nonsinglet_env(mc, oei_s)

        if mo_natorb is not None:
            mc.mo_coeff = mo_natorb
            if printoutput:
                print(f"casscf::solve : CAS selection by {cas_select}, CAS({nelecas},{ncas})")
        elif selected_orbs is not None:
            mc.mo_coeff = mc.sort_mo(selected_orbs, base=0)
            if printoutput:
                print(f"casscf::solve : CAS selection by {cas_select}, "
                      f"selected {ncas} orbitals: {selected_orbs}")

        _mo0 = mo_guess if mo_guess is not None else None
        _ci0 = ci_guess if ci_guess is not None else None
        if cas_multiseed and _mo0 is None:
            from .qcsolver_utils import multiseed_casscf
            multiseed_casscf(mc, mc.mo_coeff)
        else:
            mc.kernel(_mo0, _ci0)

        ncore = mc.ncore
        if _use_rohf:
            _nelecas_fci = ((nelecas + _spin) // 2, (nelecas - _spin) // 2)
            _used_uhf_fci = oei_s is not None and not np.all(np.abs(oei_s) < 1e-8)
            ci_solver_base = (pyscf_fci.direct_uhf.FCI() if _used_uhf_fci
                              else pyscf_fci.direct_spin1.FCI())
        else:
            _nelecas_fci = nelecas
            ci_solver_base = pyscf_fci.direct_spin0.FCI()

        if sa_nstates > 1:
            # SA-CASSCF: per-state CAS RDMs, then take weighted average
            ci_vecs = mc.ci   # list of CI vectors, one per state
            rdm1_cas = np.zeros((ncas, ncas))
            rdm2_cas = np.zeros((ncas, ncas, ncas, ncas))
            for w, ci_vec in zip(sa_weights, ci_vecs):
                r1, r2 = ci_solver_base.make_rdm12(ci_vec, ncas, _nelecas_fci)
                rdm1_cas += w * r1
                rdm2_cas += w * r2
            e_states = np.array(mc.e_states)
            e_tot    = mc.e_tot   # weighted average
            print(f"\ncasscf::solve : SA-CASSCF state energies:")
            for i, e in enumerate(e_states):
                print(f"  State {i}: {e:.10f} Ha  (weight={sa_weights[i]:.4f})")
            print(f"  Weighted average: {e_tot:.10f} Ha")
        elif _dmrg_solver is not None:
            rdm1_cas, rdm2_cas = _dmrg_solver.make_rdm12(mc.ci, ncas, _nelecas_fci)
            _dmrg_solver.compute_entanglement()
            e_states = None
            e_tot    = mc.e_tot
            print(f"\ncasscf::solve : DMRG-CASSCF energy = {e_tot:.10f} Ha")
            print(f"  ncore={ncore}, ncas={ncas}, nelecas={nelecas}, "
                  f"discarded_weight={_dmrg_solver.discarded_weight}")
        else:
            rdm1_cas, rdm2_cas = ci_solver_base.make_rdm12(mc.ci, ncas, _nelecas_fci)
            e_states = None
            e_tot    = mc.e_tot
            print(f"\ncasscf::solve : CASSCF energy = {e_tot:.10f} Ha")
            print(f"  ncore={ncore}, ncas={ncas}, nelecas={nelecas}")

        nmo = mf.mo_coeff.shape[1]
        dm1_mo = np.zeros((nmo, nmo))
        dm1_mo[np.diag_indices(ncore)] = 2.0
        dm1_mo[ncore:ncore+ncas, ncore:ncore+ncas] = rdm1_cas

        print(f"casscf::solve : Full-space 1-RDM trace = {np.trace(dm1_mo):.6f}")

        # Rotate from MO basis to local dmet orbital basis
        C = mc.mo_coeff
        pyscf_rdm1 = C @ dm1_mo @ C.T

        # Full-space 2-RDM = mean-field product of pyscf_rdm1 + a cumulant confined to the active
        # block. The four impurity projections are equal by symmetry, giving the 0.5 weights.
        eri = ao2mo.restore(8, tei, norb)
        vj, vk = scf.hf.dot_eri_dm(eri, pyscf_rdm1, hermi=1)
        veff = vj - 0.5 * vk

        mo_cas = C[:, ncore:ncore+ncas]
        mo_imp = np.zeros_like(mo_cas)
        mo_imp[:nimp] = mo_cas[:nimp]
        v_cas = ao2mo.incore.general(
            eri, (mo_imp, mo_cas, mo_cas, mo_cas), compact=False).reshape([ncas] * 4)
        j_cas = np.einsum('pqrs,rs->pq', v_cas, rdm1_cas)
        k_cas = np.einsum('pqrs,rq->ps', v_cas, rdm1_cas)
        e_cumulant = (np.einsum('pqrs,pqrs->', rdm2_cas, v_cas)
                      - np.einsum('pq,pq->', rdm1_cas, j_cas)
                      + 0.5 * np.einsum('ps,ps->', rdm1_cas, k_cas))

        impurity_energy = (
            const
            + 0.25 * np.einsum('ij,ij->', pyscf_rdm1[:nimp,:], fock[:nimp,:] + oei[:nimp,:])
            + 0.25 * np.einsum('ij,ij->', pyscf_rdm1[:,:nimp], fock[:,:nimp] + oei[:,:nimp])
            + 0.5  * np.einsum('ij,ij->', pyscf_rdm1[:nimp,:], veff[:nimp,:])
            + 0.5  * e_cumulant
        )

    cas_results = {
        'e_tot'    : e_tot,
        'e_states' : e_states,
        'e_imp'    : impurity_energy,
        'ncas'     : ncas,
        'nelecas'  : nelecas,
        'ncore'    : mc.ncore,
        'nstates'  : sa_nstates,
        'weights'  : sa_weights,
        'ci'       : mc.ci,
        'mo_coeff' : mc.mo_coeff,
        'cas_select'    : cas_select,
        'selected_orbs' : selected_orbs,
    }
    if _dmrg_solver is not None:
        cas_results['dmrg'] = _dmrg_solver.results()

    return impurity_energy, pyscf_rdm1, cas_results


def execute(task):
    """SolverDispatcher entry point for the CASSCF solver."""
    return solve(
        task['const'],
        task['dmet_oei'],
        task['dmet_fock'],
        task['dmet_tei'],
        task['norb'],
        task['nel'],
        task['nimp'],
        task.get('dm_guess_rhf'),
        ncas=task.get('ncas'),
        nelecas=task.get('nelecas'),
        chempot_imp=task.get('chempot_imp', 0.0),
        sa_nstates=task.get('sa_nstates', 1),
        sa_weights=task.get('sa_weights'),
        mo_guess=task.get('mo_guess'),
        ci_guess=task.get('ci_guess'),
        oei_s=task.get('oei_s'),
        spin=task.get('spin'),
        cas_select=task.get('cas_select', 'energy'),
        ao_labels=task.get('ao_labels'),
        ao2eo=task.get('ao2eo'),
        ao_mol_dumps=task.get('ao_mol_dumps'),
        avas_threshold=task.get('avas_threshold', 0.2),
        spade_gap_tol=task.get('spade_gap_tol', 0.3),
        spade_n_fallback=task.get('spade_n_fallback', 16),
        embed_level_shift=task.get('embed_level_shift', 0.0),
        rohf_stability=task.get('rohf_stability', False),
        rohf_stability_max_iter=task.get('rohf_stability_max_iter', 5),
        rohf_multiseed=task.get('rohf_multiseed', False),
        cas_multiseed=task.get('cas_multiseed', False),
        cas_spin=task.get('cas_spin'),
        cas_spin_shift=task.get('cas_spin_shift', 0.2),
        natorb_occ_thresh=task.get('natorb_occ_thresh', 0.02),
        natorb_max_superset=task.get('natorb_max_superset'),
        deg_tol=task.get('deg_tol', 1e-3),
        casci_conv_tol=task.get('casci_conv_tol', 1e-10),
        cas_solver=task.get('cas_solver', 'fci'),
        dmrg_cas_kwargs=task.get('dmrg_cas_kwargs'),
        ref_mo=task.get('ref_mo'),
        **task.get('casscf_kwargs', {}),
    )
